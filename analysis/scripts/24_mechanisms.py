"""Mechanism analyses behind the treatment-state calibration.

1. Effluent and influent concentrations (mg/L) of reporting plants by treatment state and load class,
   compared with the concentration limits and minimum reductions of the 1991 Directive (Annex I,
   Table 2: N 15 mg/L for 10,000-100,000 p.e. and 10 mg/L above, or 70-80% reduction; P 2 and 1 mg/L,
   or 80% reduction).
2. Doubly robust untreated and treated pass-through (overlap-weighted arm means on the joint support of
   the influent-reporting sample, five cross-fitting repetitions) within strata of plant age,
   co-installed filtration, wastewater volume per p.e., influent COD-to-nutrient ratio and country.
3. Variance of log annual reduction among tonnage-ranking candidates explained by incoming load.
4. Discharge reporting rates by treatment state and requirement status.
5. Observed geometric-mean pass-through inside and outside the main joint support and by treatment propensity.
Outputs: results/24_concentrations.csv, 24_passthrough_mechanisms.csv, 24_tonnage_variance.csv, 24_reporting.csv, 24_observed_by_support.csv
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from common import load, RES
from causal_core import add_context, prepare, fit_nuisances, weighted_se, PLANT_X, joint_support, labelled_country

LIM = {"N": (0.5, 30), "P": (0.05, 5)}
CLIM = {"N": (15.0, 10.0), "P": (2.0, 1.0)}          # mg/L for 10k-100k and >100k p.e.
REPS = 5


def concentrations(P):
    treat = "f_NRemoval" if P == "N" else "f_PRemoval"
    d = load(P)
    d = d[(d.trt_secondary == 1) & d[treat].notna() & (d.ww_treated_m3 > 0)].copy()
    vol_pe_day = d.ww_treated_m3 / d.load_pe / 365 * 1000           # L per p.e. per day
    ok = (vol_pe_day > 100) & (vol_pe_day < 2000)
    q_in = 10 ** d.y_logq_in; q_out = 10 ** d.y_logq_out
    ok &= np.isfinite(q_in) & np.isfinite(q_out) & (q_in > LIM[P][0]) & (q_in < LIM[P][1])
    ok &= (q_out / q_in > 1e-4) & (q_out / q_in < 1.5)
    d = d[ok].copy()
    d["c_in"] = d[f"{P}_in_t"] * 1e6 / d.ww_treated_m3                 # t -> g, m3 -> L: mg/L
    d["c_out"] = d[f"{P}_out_t"] * 1e6 / d.ww_treated_m3
    d["removal"] = 1 - d.c_out / d.c_in
    d["cls"] = pd.cut(d.load_pe, [0, 1e4, 1e5, np.inf], labels=["<10,000", "10,000-100,000", ">=100,000"], right=False)
    rows = []
    for (t, c), g in d.groupby([treat, "cls"]):
        lim = CLIM[P][0] if c == "10,000-100,000" else (CLIM[P][1] if c == ">=100,000" else np.nan)
        rows.append(dict(P=P, treated=int(t), load_class=str(c), n=len(g),
                         c_in_median=g.c_in.median(), c_out_median=g.c_out.median(),
                         c_out_q25=g.c_out.quantile(0.25), c_out_q75=g.c_out.quantile(0.75),
                         removal_median=g.removal.median() * 100, limit_mg_l=lim,
                         share_at_or_below_limit=(g.c_out <= lim).mean() * 100 if np.isfinite(lim) else np.nan,
                         share_removal_ge_assumed=(g.removal >= (0.80 if P == "N" else 0.90)).mean() * 100,
                         removal_if_at_limit=(1 - lim / g.c_in.median()) * 100 if np.isfinite(lim) else np.nan))
    # treated plants: removal versus influent concentration (dilution)
    t = d[d[treat] == 1].copy(); t["c_in_tert"] = pd.qcut(t.c_in, 3, labels=["dilute", "middle", "concentrated"])
    for k, g in t.groupby("c_in_tert"):
        rows.append(dict(P=P, treated=1, load_class=f"influent tertile: {k}", n=len(g), c_in_median=g.c_in.median(),
                         c_out_median=g.c_out.median(), removal_median=g.removal.median() * 100))
    return rows


def arm_fit(d, X_cols, s):
    nu = fit_nuisances(d, X_cols, seed=s)
    T = d["T"].to_numpy(); R = d["R"].to_numpy()
    Yt = np.where(R == 1, d["Y"].to_numpy() - nu["off"], 0.0)
    psi1 = nu["mu1"] + T * R / (nu["e"] * nu["pi1"]) * (Yt - nu["mu1"])
    psi0 = nu["mu0"] + (1 - T) * R / ((1 - nu["e"]) * nu["pi0"]) * (Yt - nu["mu0"])
    return psi1, psi0, nu["e"], nu["pi1"], nu["pi0"]


def passthrough(P):
    treat, other = ("f_NRemoval", "f_PRemoval") if P == "N" else ("f_PRemoval", "f_NRemoval")
    d0, ctx = add_context(load(P))
    lo, hi = LIM[P]
    d0 = d0[np.isfinite(d0.y_logq_in) & (d0.y_logq_in > np.log10(lo)) & (d0.y_logq_in < np.log10(hi))].copy()
    d0["y_pass"] = d0.y_logq_out - d0.y_logq_in
    cod_ratio = (d0.COD_in_t / d0[f"{P}_in_t"]).where((d0.COD_in_t > 0) & (d0[f"{P}_in_t"] > 0))
    d0["cod_ratio"] = cod_ratio
    X_cols = PLANT_X + [other] + ctx + ["y_logq_in"]
    d = prepare(d0, treat, X_cols, y_col="y_pass", lo=1e-4, hi=1.5)
    res = Parallel(n_jobs=REPS)(delayed(arm_fit)(d, X_cols, s) for s in range(REPS))
    psi1, psi0, e, pi1, pi0 = (np.mean([r[i] for r in res], axis=0) for i in range(5))
    h = e * (1 - e); c = d.country.values
    js = joint_support(e, pi1, pi0, labelled_country(d))
    filt = ((d.f_SandFiltration == 1) | (d.f_MicroFiltration == 1)).to_numpy()
    by = d.begin_year.to_numpy(); wpe = d.ww_per_pe.to_numpy(); cr = d.cod_ratio.to_numpy()
    q = lambda x, m: np.nanquantile(x[m], [1 / 3, 2 / 3])
    w1, w2 = q(wpe, js); r1, r2 = q(cr, js & np.isfinite(cr))
    strata = [("All supported plants", np.ones(len(d), bool)),
              ("Operating since before 1990", by < 1990), ("Operating since 1990-2004", (by >= 1990) & (by < 2005)),
              ("Operating since 2005 or later", by >= 2005),
              ("Sand or microfiltration installed", filt), ("No filtration stage", ~filt),
              ("Wastewater volume per p.e., lowest third", wpe <= w1), ("Wastewater volume per p.e., middle third", (wpe > w1) & (wpe <= w2)),
              ("Wastewater volume per p.e., highest third", wpe > w2),
              ("Influent COD ratio, lowest third", cr <= r1), ("Influent COD ratio, middle third", (cr > r1) & (cr <= r2)),
              ("Influent COD ratio, highest third", cr > r2)]
    top = pd.Series(h[js]).groupby(c[js]).sum().sort_values(ascending=False).index[:6]
    strata += [(f"Country {k}", c == k) for k in top]
    rows = []
    for nm, m in strata:
        mm = js & m
        if mm.sum() < 50 or (mm & (d["T"] == 0).to_numpy()).sum() < 20:
            continue
        t0, s0 = weighted_se(psi0, h, c, mm); t1, s1 = weighted_se(psi1, h, c, mm)
        rows.append(dict(P=P, stratum=nm, n=int(mm.sum()), untreated=int((mm & (d["T"] == 0).to_numpy()).sum()),
                         pass0=10 ** t0 * 100, pass0_lo=10 ** (t0 - 1.96 * s0) * 100, pass0_hi=10 ** (t0 + 1.96 * s0) * 100,
                         pass1=10 ** t1 * 100, pass1_lo=10 ** (t1 - 1.96 * s1) * 100, pass1_hi=10 ** (t1 + 1.96 * s1) * 100))
    return rows, dict(P=P, wpe_cut=list(10 ** np.array([w1, w2])), cod_cut=[r1, r2])


def observed_by_support(P):
    """Observed geometric-mean pass-through of reporting plants, inside and outside the main joint support."""
    from causal_core import joint_support as js_, labelled_country as lc_
    treat = "f_NRemoval" if P == "N" else "f_PRemoval"
    u = pd.read_parquet(RES / f"11_units_lgbm_{P}_log.parquet")[["uwwCode", "e", "pi1", "pi0", "country", "R"]]
    u["sup"] = js_(u.e, u.pi1, u.pi0, lc_(u))
    d = load(P); d = d[(d.trt_secondary == 1) & d[treat].notna()].copy()
    lo, hi = LIM[P]
    d = d[np.isfinite(d.y_logq_in) & (d.y_logq_in > np.log10(lo)) & (d.y_logq_in < np.log10(hi)) & np.isfinite(d.y_logq_out)].copy()
    d["lp"] = d.y_logq_out - d.y_logq_in
    d = d[(d.lp > -4) & (d.lp < np.log10(1.5))].merge(u[["uwwCode", "sup", "e"]], on="uwwCode", how="left")
    rows = []
    for t in (0, 1):
        g0 = d[d[treat] == t]
        groups = [("All reporting plants", g0), ("Inside joint support", g0[g0.sup == True]),
                  ("Outside joint support", g0[g0.sup != True]), ("Incoming load >= 10,000 p.e.", g0[g0.load_pe >= 1e4])]
        if t == 0:
            for k, v in g0.groupby(pd.cut(g0.e, [0, 0.05, 0.25, 0.5, 0.75, 1.0], include_lowest=True), observed=True):
                groups.append((f"Treatment propensity {k.left:.2f}-{k.right:.2f}", v))
        for nm, g in groups:
            rows.append(dict(P=P, treated=t, group=nm, n=len(g), geo_mean_pass=10 ** g.lp.mean() * 100,
                             median_pass=10 ** g.lp.median() * 100))
    return rows


def tonnage_variance(P):
    pe = pd.read_parquet(RES / f"13_plant_effects_{P}.parquet")
    cand = pe.in_support & (pe["T"] == 0) & (pe.capacity_pe >= 2e3) & (pe.tau_abs < 0)
    x = np.log10(pe.load_pe[cand]); y = np.log10(-pe.tau_abs[cand]); t = x + y
    return dict(P=P, n=int(cand.sum()), sd_log_load=x.std(), sd_log_per_capita=y.std(), sd_log_tonnage=t.std(),
                share_var_from_load=np.cov(x, t)[0, 1] / t.var() * 100,
                load_range_p5_p95=float(10 ** (x.quantile(0.95) - x.quantile(0.05))),
                per_capita_range_p5_p95=float(10 ** (y.quantile(0.95) - y.quantile(0.05))))


def reporting(P):
    treat = "f_NRemoval" if P == "N" else "f_PRemoval"
    d0, ctx = add_context(load(P))
    d = prepare(d0, treat, PLANT_X)
    req = d[f"req_{'NTot' if P == 'N' else 'PTot'}"].fillna(0)
    rows = []
    for (t, r_), g in d.groupby([d["T"], req]):
        rows.append(dict(P=P, treated=int(t), requirement=int(r_), n=len(g), reporting_pct=g.R.mean() * 100))
    return rows


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    C, PT, CUT, TV, RP, OB = [], [], [], [], [], []
    for P in "NP":
        C += concentrations(P); OB += observed_by_support(P)
        a, b = passthrough(P); PT += a; CUT.append(b)
        TV.append(tonnage_variance(P)); RP += reporting(P)
    pd.DataFrame(C).to_csv(RES / "24_concentrations.csv", index=False)
    pd.DataFrame(PT).to_csv(RES / "24_passthrough_mechanisms.csv", index=False)
    pd.DataFrame(TV).to_csv(RES / "24_tonnage_variance.csv", index=False)
    pd.DataFrame(RP).to_csv(RES / "24_reporting.csv", index=False)
    pd.DataFrame(OB).to_csv(RES / "24_observed_by_support.csv", index=False)
    print(pd.DataFrame(OB).round(1).to_string())
    print(pd.DataFrame(C).round(2).to_string())
    print(pd.DataFrame(PT).round(1).to_string())
    print(CUT)
    print(pd.DataFrame(TV).round(3).to_string())
    print(pd.DataFrame(RP).round(1).to_string())
