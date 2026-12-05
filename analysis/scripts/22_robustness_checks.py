"""Robustness analyses of the primary contrast.

A. From the 10x cross-fitted plant scores (results/11_units_lgbm_{P}_log.parquet), no refitting:
   target-population weights (overlap, all supported, treated, untreated, load-weighted untreated),
   support-threshold sensitivity, drop-one-country influence, wild country-cluster bootstrap,
   and nuisance diagnostics (AUC, Brier score, calibration slope, covariate balance).
B. Refits with five cross-fitting repetitions (median rule): measured discharge labels only;
   plants with a stable removal flag in 2018, 2020 and 2022 (paths 000 and 111); a total-effect
   specification without co-installed treatment stages and the other nutrient flag; and the
   primary specification without each of the three countries carrying most overlap weight.
C. Arm-specific pass-through (influent-reporting sample) by utilisation, latitude, requirement
   status and incoming load.
D. Country-bootstrap intervals for the targeting AUTOC (fixed conditional-effect predictions).
Outputs: results/22_*.csv
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.linear_model import LogisticRegression
from common import load, RES
from causal_core import (add_context, prepare, fit_nuisances, pseudo_outcome, weighted_se, PLANT_X,
                         joint_support, labelled_country)

EF = {"N": np.log10(0.20 / 0.45), "P": np.log10(0.10 / 0.40)}
REPS = 5
CO_INSTALLED = ["f_UV", "f_Chlorination", "f_Ozonation", "f_SandFiltration", "f_MicroFiltration", "f_Other"]
red = lambda x: (1 - 10 ** x) * 100


def summarise(th, se):
    return dict(theta=th, se=se, reduction_pct=red(th), red_lo=red(th + 1.96 * se), red_hi=red(th - 1.96 * se))


# ---------------------------------------------------------------- A. no refitting
def part_a(P):
    u = pd.read_parquet(RES / f"11_units_lgbm_{P}_log.parquet")
    other = "f_PRemoval" if P == "N" else "f_NRemoval"
    e = u.e.to_numpy(); h = e * (1 - e); c = u.country.values; phi = u.phi.to_numpy()
    T = u["T"].to_numpy(); R = u["R"].to_numpy(); lab = labelled_country(u)
    sup = joint_support(e, u.pi1, u.pi0, lab)
    load_pe = u.load_pe.to_numpy()
    rows = []
    # target populations
    target = sup & (T == 0) & (u.capacity_pe.to_numpy() >= 1e4)
    for name, w, m in [("Overlap-weighted (primary)", h, sup), ("Unweighted supported plants", np.ones(len(u)), sup),
                       ("Treated-weighted, e(X)", e, sup), ("Untreated-weighted, 1-e(X)", 1 - e, sup),
                       ("Untreated and load-weighted", (1 - e) * load_pe, sup),
                       ("Untreated scenario targets, load-weighted", load_pe, target)]:
        th, se = weighted_se(phi, w, c, m)
        rows.append(dict(P=P, analysis="target population", variant=name, n=int(m.sum()), **summarise(th, se)))
    # support thresholds
    for a, b in [(0.02, 0.05), (0.05, 0.05), (0.10, 0.05), (0.20, 0.05), (0.05, 0.02), (0.05, 0.10), (0.05, 0.20), (0.10, 0.10)]:
        m = (e > a) & (e < 1 - a) & (u.pi1.to_numpy() > b) & (u.pi0.to_numpy() > b) & lab
        th, se = weighted_se(phi, h, c, m)
        rows.append(dict(P=P, analysis="support threshold", variant=f"{a:.2f} < e < {1 - a:.2f}; pi > {b:.2f}",
                         n=int(m.sum()), **summarise(th, se)))
    # drop-one-country influence (no refit)
    th0, _ = weighted_se(phi, h, c, sup)
    share = pd.Series(h[sup]).groupby(c[sup]).sum() / h[sup].sum()
    for k in share.sort_values(ascending=False).index:
        m = sup & (c != k)
        th, se = weighted_se(phi, h, c, m)
        rows.append(dict(P=P, analysis="drop one country", variant=k, n=int(m.sum()), weight_share=share[k], **summarise(th, se)))
    # wild country-cluster bootstrap (Webb six-point weights, few clusters)
    g = pd.Series(h[sup] * (phi[sup] - th0)).groupby(c[sup]).sum()
    rng = np.random.default_rng(22)
    webb = np.array([-np.sqrt(1.5), -1, -np.sqrt(0.5), np.sqrt(0.5), 1, np.sqrt(1.5)])
    draws = th0 + rng.choice(webb, (9999, len(g))) @ g.to_numpy() / h[sup].sum()
    lo, hi = np.quantile(draws, [0.025, 0.975])
    rows.append(dict(P=P, analysis="wild cluster bootstrap", variant=f"Webb weights, {len(g)} countries, 9,999 draws",
                     n=int(sup.sum()), theta=th0, reduction_pct=red(th0), red_lo=red(hi), red_hi=red(lo)))
    # nuisance diagnostics
    diag = []
    pobs = np.where(T == 1, u.pi1, u.pi0)
    for nm, y, p in [("treatment propensity", T, e), ("reporting probability", R, pobs)]:
        lr = LogisticRegression(C=1e6, max_iter=1000).fit(np.log(p / (1 - p + 1e-12) + 1e-12).reshape(-1, 1), y)
        diag.append(dict(P=P, model=nm, AUC=roc_auc_score(y, p), Brier=brier_score_loss(y, p),
                         mean_predicted=p.mean(), observed_rate=y.mean(), calibration_slope=lr.coef_[0, 0]))
    obs = R == 1
    fit = np.where(T == 1, u.mu1, u.mu0) + u.off.to_numpy()
    yv = u.Y.to_numpy()
    diag.append(dict(P=P, model="outcome regression (reporting plants)",
                     R2=1 - np.sum((yv[obs] - fit[obs]) ** 2) / np.sum((yv[obs] - yv[obs].mean()) ** 2)))
    # covariate balance: unweighted (all plants) and overlap-weighted (support)
    covs = PLANT_X + [other]
    bal = []
    for v in covs:
        x = u[v].astype(float).to_numpy(); ok = np.isfinite(x)
        sd = np.sqrt((np.nanvar(x[T == 1]) + np.nanvar(x[T == 0])) / 2)
        raw = (np.nanmean(x[T == 1]) - np.nanmean(x[T == 0])) / sd if sd > 0 else 0
        m1 = sup & ok & (T == 1); m0 = sup & ok & (T == 0)
        w = np.where(T == 1, 1 - e, e)
        adj = (np.average(x[m1], weights=w[m1]) - np.average(x[m0], weights=w[m0])) / sd if sd > 0 else 0
        bal.append(dict(P=P, covariate=v, smd_unweighted=raw, smd_overlap_support=adj))
    bal = pd.DataFrame(bal)
    diag.append(dict(P=P, model="covariate balance", max_abs_smd_unweighted=bal.smd_unweighted.abs().max(),
                     max_abs_smd_overlap=bal.smd_overlap_support.abs().max(),
                     n_over_0_1_unweighted=int((bal.smd_unweighted.abs() > 0.1).sum()),
                     n_over_0_1_overlap=int((bal.smd_overlap_support.abs() > 0.1).sum())))
    return rows, diag, bal


# ---------------------------------------------------------------- B. refits
def one_fit(d, X_cols, s, use_src=True):
    nu = fit_nuisances(d, X_cols, seed=s, use_src=use_src)
    phi = pseudo_outcome(d, nu); e = nu["e"]; h = e * (1 - e)
    sup = joint_support(e, nu["pi1"], nu["pi0"], labelled_country(d))
    th, se = weighted_se(phi, h, d.country.values, sup)
    return th, se, int(sup.sum())


def median_rule(res):
    th_s = np.array([r[0] for r in res]); se_s = np.array([r[1] for r in res])
    th = np.median(th_s); se = np.median(np.sqrt(se_s ** 2 + (th_s - th) ** 2))
    return th, se, int(np.median([r[2] for r in res]))


def part_b(P, top_countries):
    treat, other = ("f_NRemoval", "f_PRemoval") if P == "N" else ("f_PRemoval", "f_NRemoval")
    d0, ctx = add_context(load(P))
    X_cols = PLANT_X + [other] + ctx
    d = prepare(d0, treat, X_cols)
    pat = pd.read_parquet(RES / "20_panel_plants.parquet")
    pat = pat[pat.P == P].set_index("uwwCode").pattern
    variants = []
    dm = d.copy(); keep = (dm.src_out == "M").to_numpy() & (dm.R == 1).to_numpy()
    dm["R"] = keep.astype(int); dm["Y"] = np.where(keep, dm.Y, np.nan); dm["sC"] = 0.0; dm["sE"] = 0.0
    variants.append(("Measured discharge labels only", dm, X_cols, False))
    p_ = d.uwwCode.map(pat)
    stable = ((d["T"] == 1) & (p_ == "111")) | ((d["T"] == 0) & (p_ == "000"))
    variants.append(("Stable removal flag in 2018-2022 (000 or 111)", d[stable.to_numpy()].reset_index(drop=True), X_cols, True))
    variants.append(("Without co-installed stages and other nutrient flag", d,
                     [x for x in X_cols if x not in CO_INSTALLED + [other]], True))
    for k in top_countries:
        variants.append((f"Primary specification without {k}", d[d.country != k].reset_index(drop=True), X_cols, True))
    rows = []
    for name, dd, xc, src in variants:
        res = Parallel(n_jobs=REPS)(delayed(one_fit)(dd, xc, s, src) for s in range(REPS))
        th, se, n = median_rule(res)
        rows.append(dict(P=P, analysis="refit", variant=name, n=n, plants=len(dd), labels=int(dd.R.sum()), **summarise(th, se)))
        print(P, name, round(red(th), 1), n, flush=True)
    return rows


# ---------------------------------------------------------------- C. pass-through strata
LIM = {"N": (0.5, 30), "P": (0.05, 5)}


def arm_fit(d, X_cols, s):
    nu = fit_nuisances(d, X_cols, seed=s)
    T = d["T"].to_numpy(); R = d["R"].to_numpy()
    Yt = np.where(R == 1, d["Y"].to_numpy() - nu["off"], 0.0)
    psi1 = nu["mu1"] + T * R / (nu["e"] * nu["pi1"]) * (Yt - nu["mu1"])
    psi0 = nu["mu0"] + (1 - T) * R / ((1 - nu["e"]) * nu["pi0"]) * (Yt - nu["mu0"])
    return psi1, psi0, nu["e"], nu["pi1"], nu["pi0"]


def part_c(P):
    treat, other = ("f_NRemoval", "f_PRemoval") if P == "N" else ("f_PRemoval", "f_NRemoval")
    d0, ctx = add_context(load(P))
    lo, hi = LIM[P]
    d0 = d0[np.isfinite(d0.y_logq_in) & (d0.y_logq_in > np.log10(lo)) & (d0.y_logq_in < np.log10(hi))].copy()
    d0["y_pass"] = d0.y_logq_out - d0.y_logq_in
    X_cols = PLANT_X + [other] + ctx + ["y_logq_in"]
    d = prepare(d0, treat, X_cols, y_col="y_pass", lo=1e-4, hi=1.5)
    res = Parallel(n_jobs=REPS)(delayed(arm_fit)(d, X_cols, s) for s in range(REPS))
    psi1, psi0, e, pi1, pi0 = (np.mean([r[i] for r in res], axis=0) for i in range(5))
    h = e * (1 - e); c = d.country.values
    js = joint_support(e, pi1, pi0, labelled_country(d))
    req = d[f"req_{'NTot' if P == 'N' else 'PTot'}"].fillna(0).to_numpy()
    util = d.util.to_numpy(); lat = d.lat.to_numpy(); lp = d.load_pe.to_numpy()
    strata = [("All supported plants", np.ones(len(d), bool)),
              ("Utilisation < 0.7", util < 0.7), ("Utilisation 0.7-1.0", (util >= 0.7) & (util <= 1.0)),
              ("Utilisation > 1.0", util > 1.0),
              ("Latitude < 44°", lat < 44), ("Latitude 44-50°", (lat >= 44) & (lat < 50)), ("Latitude ≥ 50°", lat >= 50),
              ("Requirement in force", req == 1), ("No requirement reported", req != 1),
              ("Incoming load < 2,000 p.e.", lp < 2e3), ("Incoming load 2,000-10,000 p.e.", (lp >= 2e3) & (lp < 1e4)),
              ("Incoming load ≥ 10,000 p.e.", lp >= 1e4)]
    rows = []
    for nm, m in strata:
        mm = js & m
        if mm.sum() < 50:
            continue
        t0, s0 = weighted_se(psi0, h, c, mm); t1, s1 = weighted_se(psi1, h, c, mm)
        rows.append(dict(P=P, stratum=nm, n=int(mm.sum()), untreated_in_stratum=int((mm & (d["T"] == 0).to_numpy()).sum()),
                         pass0=10 ** t0 * 100, pass0_lo=10 ** (t0 - 1.96 * s0) * 100, pass0_hi=10 ** (t0 + 1.96 * s0) * 100,
                         pass1=10 ** t1 * 100, pass1_lo=10 ** (t1 - 1.96 * s1) * 100, pass1_hi=10 ** (t1 + 1.96 * s1) * 100))
    return rows


# ---------------------------------------------------------------- D. AUTOC intervals
def part_d(P, B=1000):
    u = pd.read_parquet(RES / f"11_units_lgbm_{P}_log.parquet")
    pe = pd.read_parquet(RES / f"13_plant_effects_{P}.parquet")
    assert (u.uwwCode.values == pe.uwwCode.values).all()
    e = u.e.to_numpy(); h = e * (1 - e); phi = u.phi.to_numpy(); c = u.country.values
    sup = pe.in_support.to_numpy(); tau = pe.tau.to_numpy(); load_pe = u.load_pe.to_numpy()
    qs = np.linspace(0.05, 1, 20)

    def autoc(idx, r):
        base = np.average(phi[idx], weights=h[idx]); order = idx[np.argsort(-r[idx])]
        return np.mean([np.average(phi[order[:max(1, int(q * len(order)))]], weights=h[order[:max(1, int(q * len(order)))]]) - base
                        for q in qs])
    si = np.where(sup)[0]
    est = {"Predicted effect": autoc(si, -tau), "Plant size": autoc(si, load_pe)}
    rng = np.random.default_rng(23); cs = np.unique(c[si]); bt = []
    for b in range(B):
        idx = np.concatenate([si[c[si] == k] for k in rng.choice(cs, len(cs), replace=True)])
        a1, a2 = autoc(idx, -tau), autoc(idx, load_pe)
        bt.append((a1, a2, a1 - a2))
    bt = np.array(bt); rows = []
    for j, (nm, v) in enumerate(list(est.items()) + [("Predicted effect minus size", est["Predicted effect"] - est["Plant size"])]):
        rows.append(dict(P=P, ranking=nm, AUTOC=-v, lo=-np.quantile(bt[:, j], 0.975), hi=-np.quantile(bt[:, j], 0.025)))
    return rows


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    A, DIAG, BAL, BR, CR, DR = [], [], [], [], [], []
    for P in ["N", "P"]:
        a, dg, bl = part_a(P); A += a; DIAG += dg; BAL.append(bl)
        top = [r["variant"] for r in a if r["analysis"] == "drop one country"][:3]
        DR += part_d(P)
        CR += part_c(P)
        BR += part_b(P, top)
    pd.DataFrame(A + BR).to_csv(RES / "22_robustness.csv", index=False)
    pd.DataFrame(DIAG).to_csv(RES / "22_nuisance_diagnostics.csv", index=False)
    pd.concat(BAL).to_csv(RES / "22_balance.csv", index=False)
    pd.DataFrame(CR).to_csv(RES / "22_passthrough_strata.csv", index=False)
    pd.DataFrame(DR).to_csv(RES / "22_autoc_intervals.csv", index=False)
    print(pd.DataFrame(A + BR).round(3).to_string())
    print(pd.DataFrame(DIAG).round(3).to_string())
    print(pd.DataFrame(CR).round(1).to_string())
    print(pd.DataFrame(DR).round(3).to_string())
