# EEA UWWTD nutrient-removal analysis

Analysis code for **Fixed emission factors overstate projected nitrogen and phosphorus reductions from European wastewater upgrades**.

The code uses the public EEA registry of urban wastewater treatment plants to compare nitrogen and phosphorus discharge at secondary-treatment plants with and without nutrient removal, and compares the results with fixed emission factors. Data, fitted models and manuscript files are not included.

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
| `learner` | Super-learner nuisance models |
| `simulation` | Semi-synthetic validation |
| `benchmark` | Prediction benchmark of 24 learners |
| `longitudinal` | Changes across the 2018, 2020 and 2022 rounds |
| `transfer` | Simulation and benchmark summaries |
| `robustness` | Refits, support thresholds and country omission |
| `bootstrap` | Full-pipeline country bootstrap |
| `mechanisms` | Concentrations and pass-through by plant setting |
| `within-support` | Placebo and UV checks within the joint support |

Add `--dry-run` to print a stage's commands without running them. Results are written to `analysis/results/`.

To reproduce Table S20 from the 2022 release, run the `prepare` command above, then `python run_analysis.py load-weighted`. The 24 estimates, confidence limits and effective sample sizes are written to `analysis/results/27_load_weighted.csv`. The stage fits its own nuisance models.
