"""Paired EU capacity scenarios with a fixed set of comparable plants.

Uses the plant predictions from stage 13. Each draw reruns stage 23 on the
30-country registry, then compares estimates on identical original targets.
"""
import argparse
from importlib import import_module
import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from common import RES, load
from causal_core import add_context, PLANT_X, prepare, labelled_country

boot = import_module("23_full_bootstrap")
EU = set("AT BE BG HR CY CZ DK EE FI FR DE EL HU IE IT LV LT LU MT NL PL PT RO SK SI ES SE".split())
# Fractions removed before and after adding the relevant process.
EFF = {"inventory": {"N": (.55, .80), "P": (.60, .90)},
       "assessment": {"N": (.50, .75), "P": (.55, .85)}}


def fraction(pair):
    before, after = pair
    return 1 - (1 - after) / (1 - before)


def inputs(p):
    treat, other = ("f_NRemoval", "f_PRemoval") if p == "N" else ("f_PRemoval", "f_NRemoval")
    raw, ctx = add_context(load(p))
    cols = PLANT_X + [other] + ctx
    d = prepare(raw, treat, cols)
    pe = pd.read_parquet(RES / f"13_plant_effects_{p}.parquet")
    if not np.array_equal(pe.uwwCode.values, d.uwwCode.values):
        raise ValueError("Stage 13 and the prepared registry differ in identity or row order")
    if set(d.country) - EU - {"CH", "IS", "NO"}:
        raise ValueError("Unrecognized country in registry")
    targets = ((d["T"] == 0) & (d.capacity_pe >= 10000)).to_numpy()
    plants = pe.loc[targets].reset_index(drop=True)
    dt = d.loc[targets]
    eu = dt.country.isin(EU).to_numpy()
    support = plants.in_support.to_numpy(dtype=bool)
    groups = {"EU": eu, "EU_supported": eu & support,
              "all30": np.ones_like(eu), "all30_supported": support}
    orig = dict(X=dt[cols].astype(float).to_numpy(), S=dt[["sC", "sE"]].to_numpy(),
                Y=dt.Y.to_numpy(), obs=(dt.R == 1).to_numpy(), load=dt.load_pe.to_numpy(),
                cap=dt.capacity_pe.to_numpy(), labelled=labelled_country(d)[targets],
                fixed_groups=groups)
    return d, cols, orig, plants


def draw(p, d, cols, orig, b):
    values = boot.replicate(d, cols, orig, b, boot.EF[p], threads=1)
    return {"nutrient": p, "rep": b, **{k: v for k, v in values.items() if k.startswith("fixed|")}}


def summary(p, plants, groups, reps):
    items = []
    for name, keep in groups.items():
        g = plants[keep]
        x = g.red_t.sum() / 1000
        a = g.base_t.sum() / 1000
        y = reps[f"fixed|{name}|reduction"].to_numpy() / 1000
        z = reps[f"fixed|{name}|baseline"].to_numpy() / 1000
        if not (np.isfinite(y).all() and np.isfinite(z).all() and (z > 0).all()):
            raise ValueError("Invalid bootstrap totals")
        for key, factors in EFF.items():
            rate = fraction(factors[p])
            fixed = rate * a
            draw_fixed = rate * z
            row = dict(nutrient=p, group=name, benchmark=key,
                       plants=len(g), countries=g.country.nunique(), draws=len(y),
                       baseline_kt=a, model_kt=x, fixed_kt=fixed, fixed_fraction=rate,
                       gap_kt=fixed-x, below_pct=100*(1-x/fixed))
            for metric, vals in [("model_kt", y), ("fixed_kt", draw_fixed),
                                 ("gap_kt", draw_fixed-y), ("below_pct", 100*(1-y/draw_fixed))]:
                row[metric+"_lo"], row[metric+"_hi"] = np.quantile(vals, [.025, .975])
            items.append(row)
    return items


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--draws", type=int, default=100)
    args = ap.parse_args()
    if args.draws < 2 or args.jobs < 1:
        ap.error("Use at least two draws and one worker")
    summaries, draws = [], []
    for p in ("N", "P"):
        d, cols, orig, plants = inputs(p)
        print(p, "target counts", {k: int(v.sum()) for k,v in orig["fixed_groups"].items()}, flush=True)
        with parallel_config(backend="loky", inner_max_num_threads=1):
            results = Parallel(n_jobs=args.jobs, verbose=5)(
                delayed(draw)(p, d, cols, orig, b) for b in range(args.draws))
        reps = pd.DataFrame(results)
        draws.append(reps)
        sub = summary(p, plants, orig["fixed_groups"], reps)
        summaries.extend(sub)
        print(pd.DataFrame(sub).round(3).to_string(index=False), flush=True)
    pd.DataFrame(summaries).to_csv(RES / "28_eu_scenarios.csv", index=False)
    pd.concat(draws).to_csv(RES / "28_eu_draws.csv", index=False)


if __name__ == "__main__":
    main()
