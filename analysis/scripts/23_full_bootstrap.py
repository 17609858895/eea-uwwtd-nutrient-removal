"""Full-pipeline country bootstrap of the overlap-weighted effect and the capacity-scenario totals.

Each replicate resamples countries with replacement and re-estimates every stage on the resampled
registry: cross-fitted nuisances (folds grouped by plant), source offsets, joint support, the
overlap-weighted contrast, the conditional-effect model, the smearing factor and the baseline
discharge. Scenario totals are evaluated on the original target plants (no reported removal,
design capacity >= 10,000 or >= 150,000 p.e.), so the intervals describe estimation uncertainty
for a fixed target population rather than changes in which countries are upgraded.

Usage: python 23_full_bootstrap.py [B]   (default 100 replicates per nutrient)
Outputs: results/23_full_bootstrap_reps.csv, results/23_full_bootstrap.csv
"""
import sys, warnings; warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import lightgbm as lgb
from joblib import Parallel, delayed
from common import load, RES
from causal_core import add_context, prepare, clf, reg, weighted_se, PLANT_X, joint_support, labelled_country

EF = {"N": 1 - (1 - 0.80) / (1 - 0.55), "P": 1 - (1 - 0.90) / (1 - 0.60)}
SCOPES = [(">=10k p.e.", 1e4), (">=150k p.e.", 1.5e5)]


def cate_model(seed=0):
    return lgb.LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=7, min_child_samples=200,
                             subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0,
                             verbose=-1, random_state=seed, n_jobs=4)


def replicate(d, X_cols, orig, b, ef, threads=4):
    rng = np.random.default_rng(1000 + b)
    cs = np.unique(d.country.values)
    parts = [d[d.country == k].assign(cluster=f"{k}#{j}") for j, k in enumerate(rng.choice(cs, len(cs), replace=True))]
    db = pd.concat(parts, ignore_index=True)
    X = db[X_cols].astype(float).to_numpy(); T = db["T"].to_numpy(); R = db["R"].to_numpy(); Y = db["Y"].to_numpy()
    S = db[["sC", "sE"]].to_numpy(); n = len(db)
    ids = db.uwwCode.unique(); fmap = dict(zip(ids, rng.integers(0, 5, len(ids))))
    fold = db.uwwCode.map(fmap).to_numpy()
    e = np.zeros(n); pi1 = np.ones(n); pi0 = np.ones(n); mu1 = np.zeros(n); mu0 = np.zeros(n); off = np.zeros(n)
    for f in range(5):
        tr, te = np.where(fold != f)[0], np.where(fold == f)[0]
        e[te] = clf(b).set_params(n_jobs=threads).fit(X[tr], T[tr]).predict_proba(X[te])[:, 1]
        m = clf(b).set_params(n_jobs=threads).fit(np.c_[X, T][tr], R[tr])
        pi1[te] = m.predict_proba(np.c_[X[te], np.ones(len(te))])[:, 1]
        pi0[te] = m.predict_proba(np.c_[X[te], np.zeros(len(te))])[:, 1]
        for t, store in [(1, mu1), (0, mu0)]:
            idx = tr[(T[tr] == t) & (R[tr] == 1)]
            m = reg(b).set_params(n_jobs=threads).fit(np.c_[X, S][idx], Y[idx])
            store[te] = m.predict(np.c_[X[te], np.zeros((len(te), 2))])
            obs = (T[te] == t) & (R[te] == 1)
            off[te[obs]] = m.predict(np.c_[X[te], S[te]][obs]) - store[te[obs]]
    e = np.clip(e, 0.02, 0.98); pi1 = np.clip(pi1, 0.02, 1); pi0 = np.clip(pi0, 0.02, 1)
    Yt = np.where(R == 1, Y - off, 0.0)
    phi = mu1 - mu0 + T * R / (e * pi1) * (Yt - mu1) - (1 - T) * R / ((1 - e) * pi0) * (Yt - mu0)
    h = e * (1 - e); sup = joint_support(e, pi1, pi0, labelled_country(db))
    theta, _ = weighted_se(phi, h, db.cluster.values, sup)
    # conditional-effect model on the resampled support; fold-averaged prediction for the original targets
    si = np.where(sup)[0]; ph = np.clip(phi, *np.quantile(phi[si], [0.01, 0.99]))
    Xo = orig["X"]; tau = np.zeros(len(Xo))
    for f in range(5):
        tr = si[fold[si] != f]
        tau += cate_model(b).set_params(n_jobs=threads).fit(X[tr], ph[tr], sample_weight=h[tr]).predict(Xo) / 5
    # full-sample nuisances for the original targets: support status, source offset and control mean
    eo = np.clip(clf(b).set_params(n_jobs=threads).fit(X, T).predict_proba(Xo)[:, 1], 0.02, 0.98)
    mr = clf(b).set_params(n_jobs=threads).fit(np.c_[X, T], R)
    p1o = np.clip(mr.predict_proba(np.c_[Xo, np.ones(len(Xo))])[:, 1], 0.02, 1)
    p0o = np.clip(mr.predict_proba(np.c_[Xo, np.zeros(len(Xo))])[:, 1], 0.02, 1)
    idx0 = np.where((T == 0) & (R == 1))[0]
    m0 = reg(b).set_params(n_jobs=threads).fit(np.c_[X, S][idx0], Y[idx0])
    mu0o = m0.predict(np.c_[Xo, np.zeros((len(Xo), 2))])
    offo = m0.predict(np.c_[Xo, orig["S"]]) - mu0o
    smear = np.mean(10 ** (Y[idx0] - off[idx0] - mu0[idx0]))
    q0 = np.where(orig["obs"], 10 ** (orig["Y"] - offo), smear * 10 ** mu0o)
    base = orig["load"] * q0 / 1000
    supo = joint_support(eo, p1o, p0o, orig["labelled"])
    redt = base * (1 - 10 ** tau)
    out = dict(rep=b, theta=theta, n_support=int(sup.sum()), smear=smear)
    for scope, thr in SCOPES:
        m = orig["cap"] >= thr
        out.update({f"{scope}|total": redt[m].sum(), f"{scope}|supported": redt[m & supo].sum(),
                    f"{scope}|transported": redt[m & ~supo].sum(), f"{scope}|EF": ef * base[m].sum(),
                    f"{scope}|supported_share_load": orig["load"][m & supo].sum() / orig["load"][m].sum()})
    # Preserve the original evaluation groups when comparing policy assumptions.
    for name, mask in orig.get("fixed_groups", {}).items():
        out[f"fixed|{name}|baseline"] = base[mask].sum()
        out[f"fixed|{name}|reduction"] = redt[mask].sum()
    return out


if __name__ == "__main__":
    B = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    reps, summ = [], []
    for P in ["N", "P"]:
        treat, other = ("f_NRemoval", "f_PRemoval") if P == "N" else ("f_PRemoval", "f_NRemoval")
        d0, ctx = add_context(load(P))
        X_cols = PLANT_X + [other] + ctx
        d = prepare(d0, treat, X_cols)
        tg = ((d["T"] == 0) & (d.capacity_pe >= 1e4)).to_numpy()
        dt = d[tg]
        orig = dict(X=dt[X_cols].astype(float).to_numpy(), S=dt[["sC", "sE"]].to_numpy(), Y=dt.Y.to_numpy(),
                    obs=(dt.R == 1).to_numpy(), load=dt.load_pe.to_numpy(), cap=dt.capacity_pe.to_numpy(),
                    labelled=labelled_country(d)[tg])
        res = Parallel(n_jobs=8, verbose=5)(delayed(replicate)(d, X_cols, orig, b, EF[P]) for b in range(B))
        r = pd.DataFrame(res).assign(P=P); reps.append(r)
        row = dict(P=P, B=B, theta_red=(1 - 10 ** r.theta.median()) * 100,
                   theta_red_lo=(1 - 10 ** r.theta.quantile(0.975)) * 100, theta_red_hi=(1 - 10 ** r.theta.quantile(0.025)) * 100)
        for scope, _ in SCOPES:
            for k in ["total", "supported", "transported", "EF"]:
                x = r[f"{scope}|{k}"] / 1000
                row.update({f"{scope}|{k}_median_kt": x.median(), f"{scope}|{k}_lo": x.quantile(0.025), f"{scope}|{k}_hi": x.quantile(0.975)})
            ratio = r[f"{scope}|total"] / r[f"{scope}|EF"] * 100
            row.update({f"{scope}|DR_over_EF_lo": ratio.quantile(0.025), f"{scope}|DR_over_EF_hi": ratio.quantile(0.975),
                        f"{scope}|DR_over_EF_median": ratio.median()})
        summ.append(row)
        print(pd.Series(row).round(2).to_string(), flush=True)
    pd.concat(reps).to_csv(RES / "23_full_bootstrap_reps.csv", index=False)
    pd.DataFrame(summ).to_csv(RES / "23_full_bootstrap.csv", index=False)
