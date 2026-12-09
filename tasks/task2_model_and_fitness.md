# Task 2: Model and Fitness Function (Objective) Setup

## Objective
Define the Random Forest model, the hyperparameter search space, and a deterministic CV-RMSE fitness function that every optimizer will use.

## Depends On
- Task 1 (environment ready, data split/imputation available).

## Files / Modules
- `src/objective.py` (main)
- `src/preprocess.py` (imported data loader/splitter)
- `src/run_experiments.py` (consumer, built in Task 3)

## Steps

### 2.1 Define the model
1. Use scikit-learn `RandomForestRegressor`.
2. Fix non-tuned settings for fairness/reproducibility:
   - `random_state=42`
   - `n_jobs=-1` (or `1` if parallelism causes issues; keep consistent across all runs)
3. Keep the model definition centralized so all algorithms evaluate the same estimator.

### 2.2 Define the search space (5D)
Implement bounds exactly as in the proposal:

| # | Hyperparameter | Type | Lower | Upper |
|---|---|---:|---:|---:|
| 1 | `n_estimators` | int | 20 | 100 |
| 2 | `max_depth` | int | 3 | 30 |
| 3 | `min_samples_split` | int | 2 | 20 |
| 4 | `min_samples_leaf` | int | 1 | 10 |
| 5 | `max_features` | float | 0.3 | 1.0 |

1. Represent as Mealpy bounds:
   - `LB = [20, 3, 2, 1, 0.3]`
   - `UB = [100, 30, 20, 10, 1.0]`
2. Use `FloatVar(lb=LB, ub=UB)` in the problem definition (Mealpy works on continuous vectors).

### 2.3 Implement solution decoding
1. Create `decode(solution)` that maps a 5-element vector to RF kwargs:
   - round and cast integer params: `n_estimators`, `max_depth`, `min_samples_split`, `min_samples_leaf`
   - cast `max_features` to `float`
2. Clamp/guard values if needed (defensive) so decoded params always fall within valid ranges.
3. Example output:
   ```python
   {"n_estimators": 57, "max_depth": 12, "min_samples_split": 4,
    "min_samples_leaf": 2, "max_features": 0.73}
   ```

### 2.4 Implement the fitness function
1. Create `fitness(solution)` (minimization objective):
   - decode solution -> model hyperparameters
   - build `RandomForestRegressor(**params, random_state=42, n_jobs=-1)`
   - use fixed CV: `KFold(n_splits=CV_FOLDS, shuffle=True, random_state=42)`
   - compute RMSE via `cross_val_score(..., scoring="neg_root_mean_squared_error", cv=cv)`
   - return `float(-scores.mean())` (CV-RMSE)
2. Use only training data (`X_tr`, `y_tr`) inside fitness.
3. Keep CV folds fixed so the function is deterministic for the same solution.
4. Handle invalid/runtime edge cases by returning a large penalty (optional but useful for robustness).

### 2.5 Define the Mealpy problem
1. Build the problem dict:
   ```python
   problem = {
       "obj_func": fitness,
       "bounds": FloatVar(lb=LB, ub=UB),
       "minmax": "min",
       "log_to": None,
   }
   ```
2. Ensure the same `problem`/bounds are reused for every algorithm and every run.

### 2.6 Sanity checks
1. Evaluate a known vector (e.g., midpoints) twice and confirm identical fitness.
2. Evaluate a few random vectors to confirm no exceptions.
3. Time a single fitness call to estimate full-experiment runtime.
4. Confirm decoding rounds integers (print decoded params).

## Deliverables
- `src/objective.py` containing `LB`, `UB`, `decode()`, `fitness()`, and problem builder.
- A logged sanity-check result showing deterministic fitness.

## Acceptance Criteria
- Search space matches the proposal exactly.
- Fitness is CV-RMSE on training data only (3-fold, fixed seed).
- Same input solution returns the same fitness.
- No test-set data is referenced in objective evaluation.
- Decoded hyperparameters are valid for `RandomForestRegressor`.
