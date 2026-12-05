"""Checks that restrict earlier mechanism and scenario summaries to the joint support.

A. Effluent and influent concentrations (mg/L) of reporting plants inside and outside the joint support
   of the main analysis, by treatment state and load class, with the 1991 Directive limits.
B. Direct scores versus conditional-effect predictions for supported untreated targets (design capacity
   >= 10,000 p.e.): the same plants summarised with and without score clipping, with overlap, equal and
   load weights, and by incoming-load half, to locate the difference between the two summaries.
C. Untreated and treated pass-through by country restricted to plants whose influent load is measured
   (doubly robust treatment-state means, five cross-fitting repetitions, support re-estimated), and
   observed geometric-mean pass-through of untreated plants with measured influent and discharge.
Outputs: results/26_concentrations_support.csv, 26_direct_vs_predicted.csv, 26_country_measured.csv,
         26_country_observed.csv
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


def support_flags(P):
    u = pd.read_parquet(RES / f"11_units_lgbm_{P}_log.parquet")
    u["sup"] = joint_support(u.e.to_numpy(), u.pi1.to_numpy(), u.pi0.to_numpy(), labelled_country(u))
    return u


# ---------------------------------------------------------------- A. concentrations
def concentrations_support(P):
    treat = "f_NRemoval" if P == "N" else "f_PRemoval"
    sup = support_flags(P).set_index("uwwCode").sup
    d = load(P)
    d = d[(d.trt_secondary == 1) & d[treat].notna() & (d.ww_treated_m3 > 0)].copy()
    vol_pe_day = d.ww_treated_m3 / d.load_pe / 365 * 1000
    ok = (vol_pe_day > 100) & (vol_pe_day < 2000)
    q_in = 10 ** d.y_logq_in; q_out = 10 ** d.y_logq_out
    ok &= np.isfinite(q_in) & np.isfinite(q_out) & (q_in > LIM[P][0]) & (q_in < LIM[P][1])
    ok &= (q_out / q_in > 1e-4) & (q_out / q_in < 1.5)
    d = d[ok].copy()
    d["c_in"] = d[f"{P}_in_t"] * 1e6 / d.ww_treated_m3
    d["c_out"] = d[f"{P}_out_t"] * 1e6 / d.ww_treated_m3
    d["removal"] = 1 - d.c_out / d.c_in
    d["sup"] = d.uwwCode.map(sup).fillna(False).astype(bool)
    d["cls"] = pd.cut(d.load_pe, [0, 1e4, 1e5, np.inf], labels=["<10,000", "10,000-100,000", ">=100,000"], right=False)
    rows = []
    for scope, g0 in [("Inside joint support", d[d.sup]), ("Outside joint support", d[~d.sup])]:
        for (t, c), g in g0.groupby([treat, "cls"], observed=True):
            lim = CLIM[P][0] if c == "10,000-100,000" else (CLIM[P][1] if c == ">=100,000" else np.nan)
            rows.append(dict(P=P, scope=scope, treated=int(t), load_class=str(c), n=len(g),
                             c_in_median=g.c_in.median(), c_out_median=g.c_out.median(),
                             removal_median=g.removal.median() * 100, limit_mg_l=lim,
                             share_at_or_below_limit=(g.c_out <= lim).mean() * 100 if np.isfinite(lim) else np.nan))
        t1 = g0[g0[treat] == 1].copy()
        t1["tert"] = pd.qcut(t1.c_in, 3, labels=["dilute", "middle", "concentrated"])
        for k, g in t1.groupby("tert", observed=True):
            rows.append(dict(P=P, scope=scope, treated=1, load_class=f"influent third: {k}", n=len(g),
                             c_in_median=g.c_in.median(), c_out_median=g.c_out.median(),
                             removal_median=g.removal.median() * 100))
    return rows


# ---------------------------------------------------------------- B. direct scores versus predictions
def direct_vs_predicted(P):
    u = support_flags(P)
    pe = pd.read_parquet(RES / f"13_plant_effects_{P}.parquet")
    assert (u.uwwCode.to_numpy() == pe.uwwCode.to_numpy()).all()
    e = u.e.to_numpy(); h = e * (1 - e); c = u.country.values
    sup = u.sup.to_numpy(); T0 = (u["T"] == 0).to_numpy()
    tgt = sup & T0 & (u.capacity_pe >= 1e4).to_numpy()
    phi = u.phi.to_numpy(); tau = pe.tau.to_numpy(); load_pe = u.load_pe.to_numpy()
    phic = np.clip(phi, *np.quantile(phi[sup], [0.01, 0.99]))
    red = lambda m: (1 - 10 ** m) * 100
    rows = []

    def add(group, summary, x, w, m):
        th, se = weighted_se(x, w, c, m)
        rows.append(dict(P=P, group=group, summary=summary, n=int(m.sum()), log10=th, se=se, red_pct=red(th),
                         red_lo=red(th + 1.96 * se), red_hi=red(th - 1.96 * se)))

    lo_half = tgt & (load_pe <= np.median(load_pe[tgt]))
    hi_half = tgt & (load_pe > np.median(load_pe[tgt]))
    for group, m in [("Supported targets", tgt), ("Supported targets, lower load half", lo_half),
                     ("Supported targets, upper load half", hi_half), ("All supported plants", sup)]:
        add(group, "direct score, overlap weights", phi, h, m)
        add(group, "clipped score, overlap weights", phic, h, m)
        add(group, "prediction, overlap weights", tau, h, m)
        if group == "Supported targets":
            add(group, "direct score, equal weights", phi, np.ones(len(phi)), m)
            add(group, "prediction, equal weights", tau, np.ones(len(phi)), m)
            add(group, "direct score, load weights", phi, load_pe, m)
            add(group, "prediction, load weights", tau, load_pe, m)
    # how far the scores of individual targets spread, relative to the prediction
    rows.append(dict(P=P, group="Supported targets", summary="score SD / prediction SD",
                     n=int(tgt.sum()), log10=np.std(phi[tgt]) / np.std(tau[tgt])))
    return rows


# ---------------------------------------------------------------- C. country pass-through, measured influent
def arm_fit(d, X_cols, s):
    nu = fit_nuisances(d, X_cols, seed=s)
    T = d["T"].to_numpy(); R = d["R"].to_numpy()
    Yt = np.where(R == 1, d["Y"].to_numpy() - nu["off"], 0.0)
    psi1 = nu["mu1"] + T * R / (nu["e"] * nu["pi1"]) * (Yt - nu["mu1"])
    psi0 = nu["mu0"] + (1 - T) * R / ((1 - nu["e"]) * nu["pi0"]) * (Yt - nu["mu0"])
    return psi1, psi0, nu["e"], nu["pi1"], nu["pi0"]


def country_measured(P, countries):
    treat, other = ("f_NRemoval", "f_PRemoval") if P == "N" else ("f_PRemoval", "f_NRemoval")
    d0, ctx = add_context(load(P))
    lo, hi = LIM[P]
    d0 = d0[np.isfinite(d0.y_logq_in) & (d0.y_logq_in > np.log10(lo)) & (d0.y_logq_in < np.log10(hi))
            & (d0.src_in == "M")].copy()
    d0["y_pass"] = d0.y_logq_out - d0.y_logq_in
    X_cols = PLANT_X + [other] + ctx + ["y_logq_in"]
    d = prepare(d0, treat, X_cols, y_col="y_pass", lo=1e-4, hi=1.5)
    res = Parallel(n_jobs=REPS)(delayed(arm_fit)(d, X_cols, s) for s in range(REPS))
    psi1, psi0, e, pi1, pi0 = (np.mean([r[i] for r in res], axis=0) for i in range(5))
    h = e * (1 - e); c = d.country.values
    js = joint_support(e, pi1, pi0, labelled_country(d))
    rows = []
    for nm, m in [("All supported plants", np.ones(len(d), bool))] + [(f"Country {k}", c == k) for k in countries]:
        mm = js & m
        n0 = int((mm & (d["T"] == 0).to_numpy()).sum())
        if mm.sum() < 30 or n0 < 10:
            rows.append(dict(P=P, stratum=nm, n=int(mm.sum()), untreated=n0))
            continue
        t0, s0 = weighted_se(psi0, h, c, mm); t1, s1 = weighted_se(psi1, h, c, mm)
        rows.append(dict(P=P, stratum=nm, n=int(mm.sum()), untreated=n0,
                         pass0=10 ** t0 * 100, pass0_lo=10 ** (t0 - 1.96 * s0) * 100, pass0_hi=10 ** (t0 + 1.96 * s0) * 100,
                         pass1=10 ** t1 * 100, pass1_lo=10 ** (t1 - 1.96 * s1) * 100, pass1_hi=10 ** (t1 + 1.96 * s1) * 100))
    return rows


def country_observed(P, countries):
    """Observed geometric-mean pass-through of untreated plants inside the main support, by label sources."""
    treat = "f_NRemoval" if P == "N" else "f_PRemoval"
    sup = support_flags(P).set_index("uwwCode").sup
    d = load(P); d = d[(d.trt_secondary == 1) & (d[treat] == 0)].copy()
    lo, hi = LIM[P]
    d = d[np.isfinite(d.y_logq_in) & (d.y_logq_in > np.log10(lo)) & (d.y_logq_in < np.log10(hi))
          & np.isfinite(d.y_logq_out)].copy()
    d["lp"] = d.y_logq_out - d.y_logq_in
    d = d[(d.lp > -4) & (d.lp < np.log10(1.5))]
    d = d[d.uwwCode.map(sup).fillna(False).astype(bool)]
    rows = []
    for k in countries:
        g = d[d.country == k]
        for lab, gg in [("all labels", g), ("measured influent and discharge", g[(g.src_in == "M") & (g.src_out == "M")])]:
            rows.append(dict(P=P, country=k, labels=lab, n=len(gg),
                             geo_mean_pass=10 ** gg.lp.mean() * 100 if len(gg) else np.nan))
    return rows


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    prev = pd.read_csv(RES / "24_passthrough_mechanisms.csv")
    A, B, C, O = [], [], [], []
    for P in "NP":
        countries = [s.split()[-1] for s in prev[(prev.P == P) & prev.stratum.str.startswith("Country")].stratum]
        A += concentrations_support(P); B += direct_vs_predicted(P)
        C += country_measured(P, countries); O += country_observed(P, countries)
    for name, rows in [("26_concentrations_support", A), ("26_direct_vs_predicted", B),
                       ("26_country_measured", C), ("26_country_observed", O)]:
        df = pd.DataFrame(rows); df.to_csv(RES / f"{name}.csv", index=False)
        print(name); print(df.round(2).to_string(index=False), flush=True)
