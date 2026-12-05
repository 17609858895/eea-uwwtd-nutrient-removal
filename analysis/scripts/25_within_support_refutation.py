"""Placebo treatment and UV diagnostic exposure, summarised within the joint support.

The whole-registry checks in 04b_causal_stable.py average overlap-weighted scores over every
secondary-treatment plant, including countries without plausible discharge labels, where the
reporting model can only extrapolate. This script repeats the same fits (three cross-fitting
repetitions, MOSAIC-DR nuisances) and summarises the scores both over the registry and over the
joint support D of the main analysis (averaged LightGBM nuisances, 11_units_lgbm_{P}_log.parquet).

Placebo: treatment permuted across plants; the first permutation reproduces the draw used in
04b_causal_stable.py, and two further permutations use independent seeds.
UV diagnostic: UV disinfection as the exposure, with the nutrient-removal flag added to the
covariates, as in 04b_causal_stable.py.

Usage: python 25_within_support_refutation.py [N|P ...]
"""
import sys
import warnings; warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from common import load, RES
from causal_core import (add_context, prepare, repeated_pseudo, weighted_se, cluster_se, PLANT_X,
                         joint_support, labelled_country)

REPS = 3
nutrients = sys.argv[1:] or ["N", "P"]
rows = []
for P in nutrients:
    treat, other = ("f_NRemoval", "f_PRemoval") if P == "N" else ("f_PRemoval", "f_NRemoval")
    d0, ctx = add_context(load(P))
    X_cols = PLANT_X + [other] + ctx
    d = prepare(d0, treat, X_cols)
    u = pd.read_parquet(RES / f"11_units_lgbm_{P}_log.parquet")
    assert (u.uwwCode.to_numpy() == d.uwwCode.to_numpy()).all()
    D = joint_support(u.e.to_numpy(), u.pi1.to_numpy(), u.pi0.to_numpy(), labelled_country(u))
    in_D = dict(zip(u.uwwCode, D))
    print(P, "joint support plants:", int(D.sum()), flush=True)

    def report(check, rep, phi, e, dd):
        m_D = dd.uwwCode.map(in_D).fillna(False).to_numpy(bool)
        h = e * (1 - e)
        for pop, m in [("registry", np.ones(len(dd), bool)), ("joint support", m_D)]:
            th, se = weighted_se(phi, h, dd.country.values, m)
            tm = m & (e > 0.05) & (e < 0.95)
            th2, se2 = cluster_se(phi, dd.country.values, tm)
            rows.append(dict(P=P, check=check, rep=rep, population=pop, n=int(m.sum()),
                             n_exposed=int(dd["T"].to_numpy()[m].sum()),
                             log10=th, se=se, red_pct=(1 - 10 ** th) * 100,
                             red_lo=(1 - 10 ** (th + 1.96 * se)) * 100, red_hi=(1 - 10 ** (th - 1.96 * se)) * 100,
                             trim_log10=th2, trim_se=se2))
            print(P, check, rep, pop, f"n={m.sum()} log10 {th:.3f}±{se:.3f} "
                  f"red {rows[-1]['red_pct']:.1f}% ({rows[-1]['red_lo']:.1f} to {rows[-1]['red_hi']:.1f})", flush=True)

    rng = np.random.default_rng(1)
    perms = [rng.permutation(d["T"].to_numpy())]
    perms += [np.random.default_rng(100 + s).permutation(d["T"].to_numpy()) for s in (2, 3)]
    for k, t in enumerate(perms, 1):
        dp = d.copy(); dp["T"] = t
        phi, e, _ = repeated_pseudo(dp, X_cols, REPS)
        report("placebo", k, phi, e, dp)
    Xn = [c for c in X_cols if c != "f_UV"] + [treat]
    dn = prepare(d0.copy(), "f_UV", Xn)
    phi, e, _ = repeated_pseudo(dn, Xn, REPS)
    report("UV diagnostic", 1, phi, e, dn)

pd.DataFrame(rows).to_csv(RES / f"25_within_support_refutation_{'_'.join(nutrients)}.csv", index=False)
