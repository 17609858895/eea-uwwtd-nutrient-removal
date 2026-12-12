"""Point comparisons for the secondary 150,000 p.e. scenario in Section S9."""
from importlib import import_module
import pandas as pd
from common import RES

policy = import_module("28_eu_scenarios")


def main():
    rows = []
    for p in ("N", "P"):
        d = pd.read_parquet(RES / f"13_plant_effects_{p}.parquet")
        target = d[(d["T"] == 0) & (d.capacity_pe >= 150000)]
        for name, group in [("EU", target[target.country.isin(policy.EU)]), ("all30", target)]:
            for suffix, g in [("", group), ("_supported", group[group.in_support])]:
                baseline = g.base_t.sum() / 1000
                model = g.red_t.sum() / 1000
                for key, factors in policy.EFF.items():
                    fixed = baseline * policy.fraction(factors[p])
                    rows.append(dict(nutrient=p, group=name+suffix, benchmark=key, plants=len(g),
                                     baseline_kt=baseline, model_kt=model, fixed_kt=fixed,
                                     below_pct=100 * (fixed-model) / fixed))
    pd.DataFrame(rows).to_csv(RES / "28_large_plants.csv", index=False)


if __name__ == "__main__":
    main()
