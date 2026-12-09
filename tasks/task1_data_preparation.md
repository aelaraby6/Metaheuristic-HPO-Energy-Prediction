# Task 1: Project Setup, CI, and Data Preparation

## Objective
Set up a reproducible project workspace, add basic CI, install dependencies, and prepare the smart-building energy dataset for modeling.

## Depends On
- None (first task).

## Project Folder Structure
Create/use this structure (existing root files can be kept, but new work should follow this layout):

```text
project/
├── .github/
│   └── workflows/
│       └── ci.yml                    # CI: install, import check, smoke test
├── proposal.md
├── requirements.txt
├── README.md                         # how to run (optional but recommended)
├── data/
│   ├── raw/
│   │   └── building_energy.csv       # generated dataset (copy/move existing CSV here)
│   └── processed/                    # optional cached splits/artifacts
├── src/
│   ├── generate_data.py              # dataset generator (from proposal / existing root script)
│   ├── preprocess.py                 # load, split, impute
│   ├── objective.py                  # decode + CV-RMSE fitness
│   └── run_experiments.py            # main experiment runner
├── results/
│   ├── logs/
│   ├── all_runs_fitness.csv
│   ├── summary_table.csv
│   ├── convergence.png
│   ├── boxplot.png
│   ├── wilcoxon_pairwise.csv
│   ├── test_performance.csv
│   └── best_hyperparameters.json
├── report/
│   ├── figures/                      # copies of plots used in report
│   └── report.md                     # final report
└── tasks/
    ├── task1_data_preparation.md
    ├── task2_model_and_fitness.md
    ├── task3_run_experiments.md
    ├── task4_evaluation_and_statistics.md
    └── task5_report_and_discussion.md
```

> Note: The repo currently contains `generate_data.py`, `building_energy.csv`, and `building_energy.xlsx` at the root. Either move/copy them into `data/raw/` and `src/` or update script paths consistently. Do not duplicate conflicting versions. The CI workflow should be updated to match the final script paths.

## Steps

### 1.1 Environment setup
1. Confirm Python 3.10+ is available:
   - `python --version`
2. Create and activate a virtual environment (Windows PowerShell):
   - `python -m venv .venv`
   - `.\.venv\Scripts\Activate.ps1`
3. Create `requirements.txt` with pinned/minimum versions:
   ```text
   mealpy>=3.0.3
   scikit-learn>=1.3
   scipy>=1.11
   pandas>=2.0
   numpy>=1.24
   matplotlib>=3.7
   openpyxl>=3.1
   ```
4. Install dependencies:
   - `python -m pip install --upgrade pip`
   - `python -m pip install -r requirements.txt`
5. Verify imports:
   - `python -c "import mealpy, sklearn, scipy, pandas, numpy, matplotlib; print('ok')"`

### 1.2 Create working folders
1. Create required directories:
   - `data/raw`, `data/processed`, `src`, `results/logs`, `report/figures`
2. Place/confirm dataset and generator:
   - `src/generate_data.py` exists (copy from root/proposal if needed).
   - `data/raw/building_energy.csv` exists (copy existing root CSV or regenerate).

### 1.3 Generate / validate the dataset
1. (Re)generate dataset if needed:
   - `python src/generate_data.py` (update script output path to `data/raw/building_energy.csv` if you relocate it)
2. Validate dataset spec from proposal:
   - 3,000 rows, 13 input features + `energy_kwh` target
   - columns: `hour, day_of_week, month, outdoor_temp, humidity, solar_radiation, wind_speed, is_weekend, occupancy, building_area, insulation_level, hvac_setpoint, lighting_load, energy_kwh`
   - ~1% missing values in `humidity` and `wind_speed` only
   - numeric ranges are sensible (e.g., month 1-12, hour 0-23, humidity 15-100)
3. Save a quick data-quality check (script/notebook output) noting shape, dtypes, missing counts, and target summary.

### 1.4 Preprocessing (leakage-safe)
1. Implement `src/preprocess.py` with a reusable loader:
   - load `data/raw/building_energy.csv`
   - split `X` (all columns except `energy_kwh`) and `y` (`energy_kwh`)
   - `train_test_split(X, y, test_size=0.2, random_state=42)`
2. Impute missing values:
   - `SimpleImputer(strategy="median")`
   - `fit` on `X_tr` only; `transform` `X_tr` and `X_te`
3. Return/emit: `X_tr, X_te, y_tr, y_te` (and optionally feature names).
4. Add a small self-check:
   - print train/test shapes (expected 2400/600)
   - confirm no NaNs remain after imputation
   - confirm imputer was not fit on test data

### 1.5 Add CI (GitHub Actions)
1. Create workflow file: `.github/workflows/ci.yml`.
2. Trigger CI on `push` and `pull_request`.
3. Use `ubuntu-latest` with Python 3.11 and pip caching.
4. CI steps (fast smoke checks, no long optimization run):
   - checkout code (`actions/checkout@v4`)
   - set up Python (`actions/setup-python@v5`)
   - install deps: `pip install -r requirements.txt`
   - verify imports (`mealpy`, `sklearn`, `scipy`, `pandas`, `numpy`, `matplotlib`)
   - syntax check: `python -m compileall generate_data.py` (expand to `src/` when scripts move)
   - smoke test data generation: run `python generate_data.py` and assert output CSV shape is `(3000, 14)` and expected missing-value columns exist
5. Keep CI green by updating paths/commands when project files move into `src/` and `data/raw/`.
6. (Optional later) add lint/type checks (`ruff`, `mypy`) and a small unit test for `decode()`/preprocess once those modules exist.

## Deliverables
- Working virtual environment and `requirements.txt`.
- Project folder structure created.
- `.github/workflows/ci.yml` with passing smoke checks.
- `data/raw/building_energy.csv` validated.
- `src/preprocess.py` (or equivalent) implementing reproducible split + median imputation.

## Acceptance Criteria
- `python -c "import mealpy, sklearn, scipy, pandas, numpy, matplotlib"` succeeds.
- Dataset matches the proposal specification.
- Split is reproducible (`random_state=42`, 80/20).
- No preprocessing uses test-set statistics (imputer fit on train only).
- CI workflow runs on push/PR and passes install + import + smoke-test steps.
- Paths used by scripts and CI are consistent with the chosen folder structure.
