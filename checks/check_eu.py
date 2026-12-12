"""Check benchmark arithmetic, paired denominators and the stage 13 input rows."""
import sys
from pathlib import Path
from importlib import import_module
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'analysis/scripts'))
eu = import_module("28_eu_scenarios")
rates = {("inventory", "N"): 5/9, ("assessment", "N"): 1/2,
         ("inventory", "P"): 3/4, ("assessment", "P"): 2/3}
for (key, p), val in rates.items():
    np.testing.assert_allclose(eu.fraction(eu.EFF[key][p]), val)
assert len(eu.EU) == 27 and not eu.EU.intersection({"IS", "CH", "NO"})
assert 'EL' in eu.EU

# With different baselines in each draw and a fixed 1/4 ratio, the paired
# percentage should have no dispersion. Marginal interval subtraction fails.
toy = pd.DataFrame({"base_t": [2000., 8000.], "red_t": [500., 2000.],
                    "country": ["AT", "BE"]})
draws = pd.DataFrame({"fixed|EU|baseline": [2000., 30000., 8000.],
                      "fixed|EU|reduction": [500., 7500., 2000.]})
groups = {"EU": np.array([True, True])}
rows = eu.summary('N', toy, groups, draws)
np.testing.assert_allclose([rows[1][k] for k in ('below_pct', 'below_pct_lo', 'below_pct_hi')], 50.)
print("Benchmark fractions and paired bootstrap denominators: PASS")

if "--results" in sys.argv:
    s = pd.read_csv(eu.RES / '28_eu_scenarios.csv')
    reps = pd.read_csv(eu.RES / '28_eu_draws.csv')
    a = pd.read_csv(eu.RES / '13_country_reductions.csv')
    assert len(s) == 16 and s[['nutrient', 'group', 'benchmark']].drop_duplicates().shape[0] == 16
    for row in s.itertuples():
        g = a[a.P == row.nutrient]
        if row.group.startswith("EU"):
            g = g[~g.country.isin(["CH", "IS", "NO"])]
        if row.group.endswith("_supported"):
            g = g[g.in_support]
        assert len(g) == row.plants and g.country.nunique() == row.countries
        expected = g.base_t.sum() / 1000 * rates[row.benchmark, row.nutrient]
        model = g.red_t.sum() / 1000
        np.testing.assert_allclose([row.model_kt, row.fixed_kt, row.below_pct],
                                   [model, expected, 100*(expected-model)/expected])
        r = reps[reps.nutrient == row.nutrient]
        assert len(r) == r.rep.nunique() == row.draws == 100
        f = r[f"fixed|{row.group}|baseline"] * rates[row.benchmark, row.nutrient]
        y = r[f"fixed|{row.group}|reduction"]
        for metric, values in [('model_kt', y/1000), ('fixed_kt', f/1000),
                               ('below_pct', 100*(f-y)/f), ('gap_kt', (f-y)/1000)]:
            np.testing.assert_allclose([getattr(row, metric+'_lo'), getattr(row, metric+'_hi')],
                                       values.quantile([0.025, 0.975]))
    print("Point estimates and paired intervals for all 16 comparisons: PASS")

    large = pd.read_csv(eu.RES / "28_large_plants.csv")
    assert len(large) == 16
    for row in large.itertuples():
        x = pd.read_parquet(eu.RES / f"13_plant_effects_{row.nutrient}.parquet")
        m = (x.capacity_pe >= 150000) & (x["T"] == 0)
        if row.group.startswith("EU"):
            m &= ~x.country.isin(["CH", "IS", "NO"])
        if row.group.endswith("_supported"):
            m &= x.in_support
        assert m.sum() == row.plants
        model = x.loc[m, "red_t"].sum()/1000
        base = x.loc[m, "base_t"].sum()/1000
        fixed = base*rates[row.benchmark, row.nutrient]
        np.testing.assert_allclose([row.model_kt, row.fixed_kt, row.below_pct],
                                   [model, fixed, 100*(1-model/fixed)])
    print("Secondary capacity threshold, all 16 point comparisons: PASS")
