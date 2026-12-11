"""Load-weighted doubly robust treatment-state means on the arithmetic scale.

Class factors multiply each plant's incoming load by a fixed fraction, so they describe total
discharge divided by total incoming load: a load-weighted arithmetic mean. The main analysis
estimates geometric means (log scale), which describe a typical plant. This script re-estimates
both quantities on the arithmetic scale with load weights, using the same cross-fitted treatment
and reporting models, the same label-source offsets (applied multiplicatively) and the same joint
support, so that they can be compared directly with the class factors.

A. Per-capita discharge (kg p.e.^-1 yr^-1): weights h(X) x incoming p.e. load; the reduction
   1 - theta1/theta0 is the change in total discharge if supported plants switched state.
B. Pass-through (discharged / incoming nutrient load): weights h(X) x incoming nutrient load; the
   treatment-state means are total discharged over total incoming load; decomposition of the gap
   from inventory and impact-assessment factors into baseline and removal-state parts.
Outcome values are winsorised at the 99.5th percentile of reporting plants. Arithmetic outcome
regressions are cross-fitted on the same folds as the nuisance models. Country-clustered standard
errors use the influence function of the log ratio of weighted means.
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from common import load, RES
from causal_core import add_context, prepare, fit_nuisances, PLANT_X, joint_support, labelled_country, reg

LIM = {"N": (0.5, 30), "P": (0.05, 5)}
FACTORS = {"inventory": {"N": (0.45, 0.20), "P": (0.40, 0.10)},
           "impact assessment": {"N": (0.50, 0.25), "P": (0.45, 0.15)}}
REPS = 5


def arith_scores(d, X_cols, nu, seed, Q):
    """Arithmetic outcome regressions on source-standardised outcomes, cross-fitted on the same folds."""
    X = d[X_cols].astype(float).to_numpy()
    T = d["T"].to_numpy(); R = d["R"].to_numpy()
    Qt = np.where(R == 1, Q * 10 ** (-nu["off"]), np.nan)
    cap = np.nanpercentile(Qt[R == 1], 99.5)
    Qt = np.minimum(Qt, cap)
    m1 = np.zeros(len(d)); m0 = np.zeros(len(d))
    for tr, te in KFold(5, shuffle=True, random_state=seed).split(X):
        for t, store in [(1, m1), (0, m0)]:
            idx = tr[(T[tr] == t) & (R[tr] == 1)]
            store[te] = np.clip(reg(seed).fit(X[idx], Qt[idx]).predict(X[te]), 0, None)
    Qz = np.where(R == 1, Qt, 0.0)
    psi1 = m1 + T * R / (nu["e"] * nu["pi1"]) * (Qz - m1)
    psi0 = m0 + (1 - T) * R / ((1 - nu["e"]) * nu["pi0"]) * (Qz - m0)
    return psi1, psi0


def ratio_stats(psi1, psi0, w, clusters, mask):
    p1, p0, ww, c = psi1[mask], psi0[mask], w[mask], np.asarray(clusters)[mask]
    W = ww.sum()
    t1, t0 = np.sum(ww * p1) / W, np.sum(ww * p0) / W
    if1 = ww * (p1 - t1) / (t1 * W); if0 = ww * (p0 - t0) / (t0 * W)

    def se(v):
        s = pd.Series(v).groupby(c).sum()
        return np.sqrt((s ** 2).sum())
    s1, s0, sr = se(if1), se(if0), se(if1 - if0)
    lr = np.log(t1 / t0)
    ess = W ** 2 / np.sum(ww ** 2)
    top = pd.Series(ww).groupby(c).sum().sort_values(ascending=False)
    return dict(theta1=t1, theta1_lo=t1 * np.exp(-1.96 * s1), theta1_hi=t1 * np.exp(1.96 * s1),
                theta0=t0, theta0_lo=t0 * np.exp(-1.96 * s0), theta0_hi=t0 * np.exp(1.96 * s0),
                reduction_pct=(1 - np.exp(lr)) * 100, red_lo=(1 - np.exp(lr + 1.96 * sr)) * 100,
                red_hi=(1 - np.exp(lr - 1.96 * sr)) * 100, n=int(mask.sum()), eff_n=ess,
                top_country=top.index[0], top_country_weight_pct=top.iloc[0] / W * 100)


def fit_reps(d, X_cols, Q):
    p1s, p0s, es, pi1s, pi0s = [], [], [], [], []
    for r in range(REPS):
        nu = fit_nuisances(d, X_cols, seed=r)
        p1, p0 = arith_scores(d, X_cols, nu, r, Q)
        p1s.append(p1); p0s.append(p0); es.append(nu["e"]); pi1s.append(nu["pi1"]); pi0s.append(nu["pi0"])
    e, pi1, pi0 = (np.mean(v, axis=0) for v in (es, pi1s, pi0s))
    return np.mean(p1s, axis=0), np.mean(p0s, axis=0), e, joint_support(e, pi1, pi0, labelled_country(d))


rows = []
for P in ["N", "P"]:
    treat, other = ("f_NRemoval", "f_PRemoval") if P == "N" else ("f_PRemoval", "f_NRemoval")
    base, ctx = add_context(load(P))
    # A. per-capita discharge, main sample and covariates
    X_cols = PLANT_X + [other] + ctx
    d = prepare(base, treat, X_cols)
    Q = 10 ** d["Y"].to_numpy()
    psi1, psi0, e, js = fit_reps(d, X_cols, Q)
    h = e * (1 - e); L = d.load_pe.to_numpy()
    cl = d.country.values
    for wname, w in [("overlap x load", h * L), ("overlap only", h)]:
        for pop, m in [("joint support", js), ("joint support, >=10k p.e.", js & (L >= 1e4))]:
            r = ratio_stats(psi1, psi0, w, cl, m)
            rows.append(dict(P=P, analysis="per-capita discharge", sample="all plausible labels", weights=wname,
                             population=pop, **r))
            print(rows[-1], flush=True)
    # B. pass-through, plants with plausible influent
    lo, hi = LIM[P]
    d0 = base[np.isfinite(base.y_logq_in) & (base.y_logq_in > np.log10(lo)) & (base.y_logq_in < np.log10(hi))].copy()
    d0["y_pass"] = d0.y_logq_out - d0.y_logq_in
    Xp = PLANT_X + [other] + ctx + ["y_logq_in"]
    for variant, keep in [("plausible influent", np.ones(len(d0), bool)), ("measured influent", (d0.src_in == "M").to_numpy())]:
        dd = prepare(d0[keep], treat, Xp, y_col="y_pass", lo=1e-4, hi=1.5)
        Q = 10 ** dd["Y"].to_numpy()
        psi1, psi0, e, js = fit_reps(dd, Xp, Q)
        h = e * (1 - e); L = dd.load_pe.to_numpy(); Lin = L * 10 ** dd.y_logq_in.to_numpy()
        cl = dd.country.values
        for wname, w in [("overlap x incoming load", h * Lin), ("overlap only", h)]:
            for pop, m in [("joint support", js), ("joint support, >=10k p.e.", js & (L >= 1e4))]:
                r = ratio_stats(psi1, psi0, w, cl, m)
                row = dict(P=P, analysis="pass-through", sample=variant, weights=wname, population=pop, **r)
                for fname, fac in FACTORS.items():
                    f0, f1 = fac[P]
                    gap = np.log((r["theta1"] / r["theta0"]) / (f1 / f0))
                    row[f"{fname}: factor reduction pct"] = (1 - f1 / f0) * 100
                    row[f"{fname}: baseline share"] = -np.log(r["theta0"] / f0) / gap if gap else np.nan
                    row[f"{fname}: removal share"] = np.log(r["theta1"] / f1) / gap if gap else np.nan
                rows.append(row)
                print(row, flush=True)

res = pd.DataFrame(rows)
res.to_csv(RES / "27_load_weighted.csv", index=False)
pd.set_option("display.width", 300); pd.set_option("display.max_columns", 40)
print(res.round(3).to_string())
