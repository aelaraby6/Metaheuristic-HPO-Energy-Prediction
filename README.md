# Metaheuristic HPO for Smart-Building Energy Prediction

Comparative study of five 2023 metaheuristic algorithms (FOX, WaOA, OOA, RIME,
CoatiOA) from [Mealpy](https://github.com/thieu1995/mealpy) for tuning a
`RandomForestRegressor` on a synthetic smart-building energy consumption
dataset. See [proposal.md](proposal.md) for the full experimental design.

## Project structure

```text
project/
├── .github/workflows/ci.yml     # install, import, syntax, dataset + preprocess smoke checks
├── data/
│   ├── raw/building_energy.csv  # generated dataset (3,000 x 14)
│   └── processed/               # optional cached artifacts
├── src/
│   ├── generate_data.py         # synthetic dataset generator
│   ├── preprocess.py            # 80/20 split + train-only median imputation
│   ├── objective.py             # decode() + deterministic CV-RMSE fitness
│   ├── run_experiments.py       # metaheuristic optimization campaign
│   └── evaluate_results.py      # tables, plots, Wilcoxon, test-set evaluation
├── results/                     # experiment outputs (CSV/JSON/PNG)
├── report/                      # final report and figures
├── tasks/                       # task specifications
├── requirements.txt
└── proposal.md
```

## Setup

Python 3.10+ is required (CI uses 3.11).

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -c "import mealpy, sklearn, scipy, pandas, numpy, matplotlib; print('ok')"
```

## Data

```bash
python src/generate_data.py      # writes data/raw/building_energy.csv (and .xlsx)
```

The dataset has 3,000 rows, 13 features, and the target `energy_kwh`; about 1%
of `humidity` and `wind_speed` values are missing by design.

## Preprocessing

```bash
python src/preprocess.py
```

Splits 80/20 (`random_state=42`) and imputes missing values with a median
`SimpleImputer` fitted on the training split only (no leakage).

## Experiments

Settings are controlled by environment variables:

| Variable | Default | Meaning |
|---|---:|---|
| `N_RUNS` | 30 | independent runs per algorithm (seeds 1000..1029) |
| `EPOCHS` | 30 | iterations per run |
| `POP_SIZE` | 20 | population size |
| `CV_FOLDS` | 3 | cross-validation folds for the fitness |

Smoke test (minutes):

```bash
N_RUNS=3 EPOCHS=5 POP_SIZE=8 python src/run_experiments.py
```

Reduced report setting (example):

```bash
N_RUNS=10 EPOCHS=20 POP_SIZE=15 python src/run_experiments.py
```

Full setting (can take hours):

```bash
python src/run_experiments.py
```

Raw outputs are saved incrementally under `results/`:

- `all_runs_fitness.csv` — one row per run (fitness, runtime, decoded hyperparameters)
- `logs/convergence_<algorithm>.json` — per-run convergence curves
- `best_hyperparameters.json`
- `run_metadata.json` — settings, package versions, machine info

## Evaluation

```bash
python src/evaluate_results.py
```

Produces `summary_table.csv`, `convergence.png`, `boxplot.png`,
`wilcoxon_pairwise.csv`, and `test_performance.csv` in `results/`, plus copies
of the figures in `report/figures/`.
