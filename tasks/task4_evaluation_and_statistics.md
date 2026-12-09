# Task 4: Evaluation, Statistics, and Visualization

## Objective
Turn raw experiment outputs into the required tables, plots, and statistical tests, and verify generalization on the held-out test set.

## Depends On
- Task 3 (completed runs and saved raw results).

## Files / Modules
- `src/evaluate_results.py` (recommended) or a final section in `src/run_experiments.py`
- Inputs from `results/` (`all_runs_fitness.csv`, convergence logs, `best_hyperparameters.json`)
- Outputs to `results/`

## Steps

### 4.1 Load and validate raw results
1. Load `results/all_runs_fitness.csv` and convergence logs.
2. Validate integrity:
   - expected algorithms present (FOX, WaOA, OOA, RIME, CoatiOA)
   - expected number of runs per algorithm (`N_RUNS`)
   - no missing fitness values
   - seeds match the configured set
3. If runs are incomplete, report exactly what is missing before analysis.

### 4.2 Fitness summary statistics (CV-RMSE, minimization)
1. Group final fitness by algorithm.
2. Compute per algorithm:
   - `Best = min`
   - `Average = mean`
   - `Worst = max`
   - `Std = sample std (ddof=1)`
3. Sort by `Average` ascending (lower is better). Break ties by `Best`, then `Std`.
4. Add `Rank` (1 = best).
5. Save as `results/summary_table.csv` with columns:
   - `Rank,Algorithm,Best,Average,Worst,Std`
6. Print a rounded table for quick inspection.

### 4.3 Convergence curves
1. For each algorithm, load per-run best-so-far curves (`list_global_best_fit`).
2. Align curve lengths (truncate/pad only if necessary; investigate mismatch first).
3. Compute mean curve across runs per iteration.
4. Plot `results/convergence.png`:
   - x-axis: iteration
   - y-axis: mean best fitness (CV-RMSE)
   - one line per algorithm, legend, grid
   - title includes number of runs
5. Confirm curves are non-increasing (best-so-far should not go up).

### 4.4 Final-fitness distribution plot
1. Create `results/boxplot.png` using final CV-RMSE values per algorithm.
2. Use consistent algorithm order (same as summary/other plots).
3. Include axis labels and title (`Distribution of final fitness (CV-RMSE)`).

### 4.5 Wilcoxon signed-rank test (pairwise)
1. Use paired final fitness vectors (same seed index/run pairing) for each algorithm pair.
2. For every pair in `combinations(algorithms, 2)` (10 pairs):
   - run `scipy.stats.wilcoxon(a, b)`
   - handle identical-sample edge case (`p=1.0`, statistic `0.0`)
   - compute Bonferroni-adjusted p-value: `min(p * n_pairs, 1.0)`
   - mark `significant_0_05 = p_value < 0.05` (and optionally Bonferroni significance)
   - record which algorithm is better by mean fitness
3. Save `results/wilcoxon_pairwise.csv` with columns:
   - `A,B,p_value,p_bonferroni,significant_0_05,better`
4. (Optional but useful) Also compare each algorithm vs. the rank-1 algorithm only and report +/=/-.

### 4.6 Test-set generalization check
1. Load best hyperparameters per algorithm from `results/best_hyperparameters.json`.
2. For each algorithm:
   - train `RandomForestRegressor(**best_params, random_state=42, n_jobs=-1)` on `X_tr, y_tr`
   - predict on held-out `X_te`
   - compute `RMSE` (`mean_squared_error(..., squared=False)` or sqrt), `MAE`, `R2`
3. Evaluate default baseline:
   - `RandomForestRegressor(random_state=42, n_jobs=-1)`
4. Save `results/test_performance.csv` with columns:
   - `Algorithm,RMSE,MAE,R2,n_estimators,max_depth,min_samples_split,min_samples_leaf,max_features`
5. Confirm the test set was not used anywhere in Tasks 2-3.

### 4.7 Consistency checks
1. Best CV-RMSE in summary matches min in raw runs per algorithm.
2. Test-performance rows correspond to the saved best hyperparameters.
3. Plot labels/algorithm names match CSV names exactly.
4. Round only for display; keep raw CSV numeric precision.

## Deliverables
- `results/summary_table.csv`
- `results/convergence.png`
- `results/boxplot.png`
- `results/wilcoxon_pairwise.csv`
- `results/test_performance.csv`
- (optional) `src/evaluate_results.py`

## Acceptance Criteria
- All required result files are generated from the same raw run data.
- Statistics are correct for minimization (lower CV-RMSE is better).
- Wilcoxon is paired and includes Bonferroni correction.
- Test-set evaluation includes all 5 tuned models plus default RF baseline.
- No data leakage (test set used only for final evaluation).
