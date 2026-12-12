# EEA UWWTD nutrient-removal analysis

Analysis code for **Fixed removal efficiencies overstate projected nitrogen and phosphorus reductions from European wastewater upgrades**.

The code uses the public EEA registry of urban wastewater treatment plants to compare nitrogen and phosphorus discharge at secondary-treatment plants with and without nutrient removal, and compares projected reductions under two sets of fixed removal efficiencies. Data, fitted models and manuscript files are not included.

## Setup

Python 3.12, with package versions pinned in `requirements.txt`:

```bash
python -m pip install -r requirements.txt
python checks/check_core.py
```

## Data

Download `EEA_UWWTD_PUBLIC_FINAL_2022-2023_v10_r00.zip` (data call 2023, reference year 2022) from the [European Environment Agency](https://doi.org/10.2909/88b3b08d-3b1b-4a65-9406-365b218e09da) (CC BY 4.0).

The longitudinal analysis also needs the [2018](https://sdi.eea.europa.eu/catalogue/srv/api/records/53f1d42c-6dbb-4515-ae88-32888d0ba03e) and [2020](https://sdi.eea.europa.eu/catalogue/srv/api/records/4972decb-6f56-4bfa-9779-9ffc149686f5) releases, saved as `raw/earlier_releases/dc2019_public/UWWTD_TreatmentPlants.gpkg` and `raw/earlier_releases/dc2021_final_public/UWWTD_TreatmentPlants.gpkg`.

## Run

```bash
python run_analysis.py prepare --input-zip /path/to/EEA_UWWTD_PUBLIC_FINAL_2022-2023_v10_r00.zip
python run_analysis.py main
```

Other stages, in run order:

| Stage | What it does |
|---|---|
| `support` | Reference nuisance models used by the simulation and sensitivity stages |
| `decomposition` | Discharge with and without nutrient removal (pass-through) |
| `load-weighted` | Arithmetic-scale treatment-state means and contrasts for Table S20 |
| `influent` | Influent-based specifications |
| `reporting` | Sensitivity to selective reporting |
| `placebo` | Permuted-treatment checks |
| `confounding` | Sensitivity to unmeasured confounding |
| `scenario` | Plant-level effects and upgrade scenarios |
| `eu-scenarios` | EU and 30-country comparisons with both sets of removal efficiencies (Table S21) |
| `learner` | Super-learner nuisance models |
| `simulation` | Semi-synthetic validation |
| `benchmark` | Prediction benchmark of 24 learners |
| `longitudinal` | Changes across the 2018, 2020 and 2022 rounds |
| `transfer` | Simulation and benchmark summaries |
| `robustness` | Refits, support thresholds and country omission |
| `bootstrap` | Full-pipeline country bootstrap |
| `mechanisms` | Concentrations and pass-through by plant setting |
| `within-support` | Placebo and UV checks within the joint support |
| `support-checks` | Concentrations, direct scores and country pass-through within the joint support |

Add `--dry-run` to print a stage's commands without running them. Results are written to `analysis/results/`.

To reproduce Table S20 from the 2022 release, run the `prepare` command above, then `python run_analysis.py load-weighted`. The 24 estimates, confidence limits and effective sample sizes are written to `analysis/results/27_load_weighted.csv`. The stage fits its own nuisance models.

## Comparing upgrade scenarios on the same discharge baseline

To reproduce Table S21, start with the 2022 registry and run these stages in order.

```bash
python run_analysis.py prepare --input-zip /path/to/EEA_UWWTD_PUBLIC_FINAL_2022-2023_v10_r00.zip
python run_analysis.py main
python run_analysis.py scenario
python run_analysis.py eu-scenarios
python checks/check_eu.py --results
```

The analysis uses the EU-27 and all 30 registry countries. Each nutrient has its own set of plants with design capacity of at least 10,000 population equivalents and no reported removal of that nutrient. The comparison is repeated for the subset meeting the original joint support criteria. Model training uses the 30-country registry in every case.

For each target, multiply its baseline discharge by `1 - (1 - after) / (1 - before)`, where the efficiencies below are fractions of incoming nutrient removed. Both sets of assumptions use the same baseline discharges as the plant model.

| Source | Nitrogen, before / after | Phosphorus, before / after |
|---|---:|---:|
| [European inventory](https://doi.org/10.1038/s41597-020-0367-0), [scenario study](https://doi.org/10.1007/s11270-023-06478-3) | 55% / 80% | 60% / 90% |
| [Commission impact assessment, Table A4.1](https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX:52022SC0541) | 50% / 75% | 55% / 85% |

The percentage below each benchmark is `100 * (fixed - model) / fixed`. The impact assessment supplies the efficiencies only. This calculation uses the 2022 target plants and does not reproduce the Commission's earlier totals or predict compliance with future standards.

Each of 100 country resamples per nutrient refits the models and reconstructs baseline discharges. The training support changes in each draw. The original evaluation groups stay fixed to compare the same plants throughout. The bounds are the 2.5th and 97.5th percentiles of paired comparisons. They describe uncertainty conditional on the evaluation groups and modelling assumptions.

- `analysis/results/28_eu_scenarios.csv` gives annual totals (kilotonnes), absolute differences, percentages and intervals.
- `analysis/results/28_large_plants.csv` gives the corresponding point estimates for the secondary capacity threshold of 150,000 population equivalents in Section S9.
- `analysis/results/28_eu_draws.csv` gives the paired baseline and model totals by draw (tonnes).
- `python analysis/scripts/28_eu_scenarios.py --jobs 4` reduces concurrency. The default uses eight workers and one model thread per worker.
- `python checks/check_eu.py` tests the two sets of efficiencies and pairing arithmetic without fitting models.
