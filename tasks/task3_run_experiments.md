# Task 3: Run Metaheuristic Optimization Experiments

## Objective
Run a fair, reproducible optimization campaign for all five Mealpy algorithms and collect raw results for analysis.

## Depends On
- Task 1 (data/preprocessing ready).
- Task 2 (search space + deterministic fitness ready).

## Files / Modules
- `src/run_experiments.py` (main runner)
- `src/objective.py` (fitness/problem)
- `src/preprocess.py` (data)
- `results/` (outputs)

## Steps

### 3.1 Configure experiment settings
1. Implement config constants with environment-variable overrides:
   - `N_RUNS = int(os.getenv("N_RUNS", 30))`
   - `EPOCHS = int(os.getenv("EPOCHS", 30))`
   - `POP_SIZE = int(os.getenv("POP_SIZE", 20))`
   - `CV_FOLDS = int(os.getenv("CV_FOLDS", 3))`
   - `SEEDS = [1000 + i for i in range(N_RUNS)]`
2. Create output dirs: `results/`, `results/logs/`.
3. Set `matplotlib` backend to non-interactive (`Agg`) for headless runs.
4. Suppress noisy warnings only after verifying they are non-fatal.

### 3.2 Register algorithms (same budget)
1. Define the algorithm factory map (Mealpy defaults, no per-algorithm tuning):
   ```python
   ALGORITHMS = {
       "FOX":     lambda: FOX.OriginalFOX(epoch=EPOCHS, pop_size=POP_SIZE),
       "WaOA":    lambda: WaOA.OriginalWaOA(epoch=EPOCHS, pop_size=POP_SIZE),
       "OOA":     lambda: OOA.OriginalOOA(epoch=EPOCHS, pop_size=POP_SIZE),
       "RIME":    lambda: RIME.OriginalRIME(epoch=EPOCHS, pop_size=POP_SIZE),
       "CoatiOA": lambda: CoatiOA.OriginalCoatiOA(epoch=EPOCHS, pop_size=POP_SIZE),
   }
   ```
2. Verify class names against the installed Mealpy version before full runs:
   - `python -c "from mealpy.swarm_based import FOX,WaOA,OOA,CoatiOA; from mealpy.physics_based import RIME; print('ok')"`
3. If an algorithm class is unavailable in the local version, document the substitution and keep the rest of the pipeline unchanged.

### 3.3 Implement the run loop
For each algorithm in a fixed order:
1. Initialize containers: final fitness list, convergence curves, best-solution tracker.
2. For each seed in `SEEDS`:
   - build a fresh problem dict (and fresh model instance)
   - start timer
   - run `g = model.solve(problem, seed=seed)`
   - record:
     - `algorithm`, `seed`, `best_fitness` (`g.target.fitness`)
     - `runtime_sec`
     - decoded best hyperparameters (`g.solution`)
     - convergence curve (`model.history.list_global_best_fit`)
   - update global best solution for that algorithm (lowest CV-RMSE)
   - print/log progress line: `name seed=... CV-RMSE=... (Xs)`
3. Save per-algorithm raw curve data (JSON/NPY/CSV) to `results/logs/` to avoid losing long runs.

### 3.4 Persist raw outputs
1. Save `results/all_runs_fitness.csv` with columns at least:
   - `algorithm,seed,cv_rmse,runtime_sec,n_estimators,max_depth,min_samples_split,min_samples_leaf,max_features`
2. Save `results/best_hyperparameters.json` (best decoded params per algorithm).
3. Save convergence histories (e.g., `results/logs/convergence_<algo>.json`) for plotting/reproducibility.
4. Optionally save a run metadata file (`results/run_metadata.json`) with settings, package versions, timestamp, and machine notes.

### 3.5 Smoke test, then full run
1. Smoke test (minutes):
   - `N_RUNS=3 EPOCHS=5 POP_SIZE=8 python src/run_experiments.py`
2. Confirm outputs are created and curves have expected length.
3. Reduced run (if needed):
   - `N_RUNS=10 EPOCHS=20 POP_SIZE=15 python src/run_experiments.py`
4. Full run (report setting):
   - `python src/run_experiments.py` (defaults: 30 runs, 30 epochs, pop 20)
5. Run in a persistent terminal/session; full run may take hours.

## Deliverables
- `src/run_experiments.py` implementing the full experiment loop.
- `results/all_runs_fitness.csv` (raw per-run results).
- `results/best_hyperparameters.json`.
- Convergence logs under `results/logs/`.

## Acceptance Criteria
- All 5 algorithms run with identical data, bounds, fitness, budget, and seed list.
- Each run uses an independent solver instance and recorded seed.
- Raw results are saved incrementally or safely (no data loss on late failure).
- Smoke test passes before full run.
- Final run uses >=10 runs per algorithm (prefer 30) and settings are documented.
