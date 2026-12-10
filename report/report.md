# Comparative Study of Five Recent Metaheuristic Algorithms for Hyperparameter Optimization of a Random Forest Regressor

**Application domain:** Smart-building energy consumption prediction (regression)
**Framework:** Mealpy 3.0.3, scikit-learn, SciPy
**Course project — group assignment**

---

## Abstract

Hyperparameter tuning strongly affects the accuracy of machine-learning models,
and the search space of a Random Forest is non-convex, mixed-integer and noisy,
which makes it a natural target for metaheuristic optimization. This project
compares five metaheuristic algorithms published in 2023 — FOX, the Walrus
Optimization Algorithm (WaOA), the Osprey Optimization Algorithm (OOA), RIME and
the Coati Optimization Algorithm (CoatiOA) — as tuners of a Random Forest
Regressor on a synthetic smart-building energy-consumption dataset. All five
algorithms optimize the same five-dimensional hyperparameter space with the same
objective (mean 3-fold cross-validated RMSE on the training split), the same
population size and iteration budget, and the same list of random seeds, so that
differences in performance can be attributed to the optimizers themselves. For
each algorithm we report the best, average, worst and standard deviation of the
final fitness over independent runs, analyze mean convergence curves, apply
pairwise Wilcoxon signed-rank tests with Bonferroni correction, and evaluate the
best hyperparameters of every algorithm on a held-out test set against an
untuned Random Forest baseline. The results, the discussion of the observed
ranking, and the reproducibility details are reported below.

## 1. Introduction and Motivation

Accurate short-term energy-load forecasting is a prerequisite for predictive
HVAC control, demand response and energy-cost reduction in smart buildings. The
relationship between weather, occupancy, building characteristics and energy use
is strongly non-linear, so tree-based ensembles such as Random Forests are a
common choice: they are accurate, require little preprocessing, and expose
several hyperparameters that control the bias–variance trade-off.

Tuning those hyperparameters is difficult because the objective is noisy
(each evaluation involves cross-validation), mixed-integer (tree counts and
depth limits are integers while `max_features` is continuous), and expensive
(every candidate requires fitting several forests). Gradient-based methods do
not apply directly. Metaheuristics are a practical alternative: they only
require a black-box objective and a bounded search space, and they can escape
local optima through population-based exploration.

The goal of this study is a *fair* comparison of five recent (2023)
metaheuristics on exactly the same tuning problem. The contributions are:

1. A reproducible pipeline (data generation, leakage-safe preprocessing,
   objective, experiment runner, evaluation, report) committed to the
   repository.
2. A controlled comparison of five Mealpy algorithms under an identical budget,
   identical data and identical seeds.
3. A statistical analysis (Wilcoxon signed-rank with Bonferroni correction) and
   a held-out test-set evaluation of the tuned models against a default
   Random Forest.

## 2. Related Work

Hyperparameter optimization has been approached with grid and random search,
Bayesian optimization, and evolutionary and swarm intelligence methods. Random
search is a strong baseline but scales poorly with dimensionality; Bayesian
optimization is sample-efficient but assumes a surrogate model and becomes
expensive with many evaluations. Metaheuristics explore the space with a
population of candidate solutions and are widely used when the objective is
non-differentiable and multi-modal.

The five algorithms used here are recent population-based metaheuristics
implemented in Mealpy:

- **FOX** models the hunting strategy of red foxes, combining random walks with
  distance-based jumps toward prey [1].
- **WaOA** models the feeding, migration, escaping and fighting behaviours of
  walruses in three phases (exploration, migration, exploitation) [2].
- **OOA** models ospreys diving for fish and carrying prey to a feeding
  position, balancing global and local search [3].
- **RIME** is a physics-based algorithm inspired by the growth of rime ice, with
  a soft-rime search phase and a hard-rime puncture phase [4].
- **CoatiOA** models coatis hunting iguanas and escaping predators, with
  exploration and exploitation phases [5].

All implementations are taken from Mealpy [6], which exposes the original
variants with their default parameter values. Keeping the default algorithm
hyperparameters unchanged is a deliberate fairness choice: no algorithm receives
a per-problem tuning advantage.

## 3. Problem Definition and Dataset

**Task.** Predict the hourly energy consumption `energy_kwh` of a commercial
building from weather, occupancy and building characteristics.

**Why it matters.** Accurate load forecasts support HVAC control, demand
response and energy-cost reduction in smart buildings.

**Dataset.** A synthetic dataset with 3,000 samples and 13 input features was
generated by `src/generate_data.py` with a fixed seed (42). The target follows a
non-linear relationship: HVAC load is proportional to
`|outdoor_temp - hvac_setpoint|^1.3`, scaled by building area and insulation
level, plus occupancy, lighting, solar gain, a daily cycle and Gaussian noise.
About 1% of the values in `humidity` and `wind_speed` are masked to mimic
missing sensor readings.

| Feature | Description |
|---|---|
| `hour`, `day_of_week`, `month` | Time features |
| `outdoor_temp` (°C), `humidity` (%), `solar_radiation` (W/m²), `wind_speed` (m/s) | Weather |
| `is_weekend` | Binary flag |
| `occupancy` | Number of people in the building |
| `building_area` (m²), `insulation_level` (1–5) | Building properties |
| `hvac_setpoint` (°C), `lighting_load` (kW) | Control / load |
| **`energy_kwh`** | **Target** |

**Preprocessing.** The data is split 80/20 into training (2,400 rows) and test
(600 rows) sets with `random_state=42`. Missing values are imputed with a median
`SimpleImputer` that is fitted on the training split only and then applied to
both splits, so no test-set statistics leak into training. The exact split is
produced by `src/preprocess.py`; the test set is only used in the final
generalization check, never inside the fitness function.

## 4. Selected Algorithms

| # | Algorithm | Mealpy class | Category | Year | Original idea |
|---|---|---|---|---|---|
| 1 | FOX — Fox Optimizer | `swarm_based.FOX.OriginalFOX` | Swarm | 2023 | Fox hunting: random walk and distance-based jump toward prey |
| 2 | WaOA — Walrus Optimization Algorithm | `swarm_based.WaOA.OriginalWaOA` | Swarm | 2023 | Walrus feeding, migration, escaping and fighting phases |
| 3 | OOA — Osprey Optimization Algorithm | `swarm_based.OOA.OriginalOOA` | Swarm | 2023 | Ospreys hunting fish and carrying them to a feeding position |
| 4 | RIME — Rime Optimization Algorithm | `physics_based.RIME.OriginalRIME` | Physics | 2023 | Growth of rime ice: soft-rime search and hard-rime puncture |
| 5 | CoatiOA — Coati Optimization Algorithm | `swarm_based.CoatiOA.OriginalCoatiOA` | Swarm | 2023 | Coatis hunting iguanas and escaping predators |

All algorithm hyperparameters (the optimizers' own parameters) are left at the
Mealpy defaults. The only optimizer-level settings are the shared population size
and iteration budget.

## 5. Methodology

### 5.1 Model and search space

The tuned model is a scikit-learn `RandomForestRegressor` with
`random_state=42` and `n_jobs=-1`. The five-dimensional search space is:

| # | Hyperparameter | Type | Lower | Upper |
|---|---|---|---|---|
| 1 | `n_estimators` | integer | 20 | 100 |
| 2 | `max_depth` | integer | 3 | 30 |
| 3 | `min_samples_split` | integer | 2 | 20 |
| 4 | `min_samples_leaf` | integer | 1 | 10 |
| 5 | `max_features` | float (fraction) | 0.3 | 1.0 |

Candidates are continuous vectors in the box `[LB, UB]`; `decode()` clamps them
to the box (defensive guard), rounds the integer parameters and casts
`max_features` to float. The implementation is in `src/objective.py`.

### 5.2 Objective function

The fitness is the mean 3-fold cross-validated RMSE on the training split
(minimization):

```text
fitness(x) = mean( RMSE over KFold(3, shuffle=True, random_state=42) )
```

The folds and the model seed are fixed, so the fitness is deterministic for a
given solution: repeated evaluations return exactly the same value. This is
important for a paired comparison, because differences between runs then come
only from the optimizer's randomness. Any runtime exception inside the fitness is
converted to a large penalty (`1e12`) so a single bad candidate cannot crash a
campaign.

### 5.3 Fairness controls

- Same dataset, same 80/20 split, same imputer (fitted on train only).
- Same search space and objective for every algorithm.
- Same number of independent runs (`N_RUNS`), same seeds (`1000..1000+N_RUNS-1`),
  same population size (`POP_SIZE`) and same epoch budget (`EPOCHS`).
- Default optimizer parameters for all algorithms.
- One fresh solver and one fresh Mealpy problem object per run.
- The test set is never used during optimization.

### 5.4 Experimental protocol

For every algorithm and every seed, the solver is run for `EPOCHS` iterations
with a population of `POP_SIZE` candidates. The runner records the final best
fitness, the runtime, the decoded hyperparameters and the full best-so-far
convergence curve. Raw results are written incrementally after every run
(`results/all_runs_fitness.csv`, `results/logs/run_<algorithm>_<seed>.json`,
`results/logs/convergence_<algorithm>.json`), so an interrupted campaign can be
resumed without losing completed runs.

### 5.5 Statistical analysis

- **Fitness statistics:** best, average, worst and sample standard deviation
  (`ddof=1`) of the final CV-RMSE over the runs of each algorithm. Algorithms are
  ranked by average fitness, with ties broken by best fitness and then by
  standard deviation.
- **Convergence analysis:** mean best-so-far fitness per iteration across runs,
  for early-descent speed, final level, plateaus and signs of premature
  convergence.
- **Wilcoxon signed-rank test:** paired test on the aligned per-seed fitness
  vectors for all 10 algorithm pairs. `H0` states that the two algorithms have
  the same fitness distribution; `alpha = 0.05`. Because 10 comparisons are made,
  a Bonferroni-adjusted p-value (`p × 10`, capped at 1) is also reported.
  Identical paired samples (the edge case that makes SciPy raise) are treated as
  `p = 1`.
- **Generalization check:** the best hyperparameters of each algorithm are used
  to retrain a Random Forest on the full training split and evaluated once on
  the held-out test set (RMSE, MAE, R²). An untuned default Random Forest is
  evaluated as the baseline.

### 5.6 Reproducibility

- Dataset generator: `python src/generate_data.py` (seed 42, 3,000 rows).
- Preprocessing: `python src/preprocess.py` (80/20, `random_state=42`,
  train-only median imputation).
- Campaign: `N_RUNS=10 EPOCHS=20 POP_SIZE=15 python src/run_experiments.py`
  (settings can be changed through environment variables; the committed results
  use the values above).
- Evaluation: `python src/evaluate_results.py`.
- Environment and package versions are recorded automatically in
  `results/run_metadata.json`; CI runs a fast smoke check on every push and pull
  request.

## 6. Results

<!-- RESULTS_SECTION -->

## 7. Discussion

<!-- DISCUSSION_SECTION -->

## 8. Limitations and Future Work

**Limitations.**

- The dataset is synthetic; the conclusions are about an idealized, stationary
  load model rather than real building telemetry.
- Only one model family (Random Forest) and one scalar objective are studied.
- The optimizer hyperparameters are the Mealpy defaults; no meta-optimization of
  the optimizers themselves is performed.
- Integer rounding and fixed CV folds create a plateau-like, noisy fitness
  landscape, which limits the resolution with which algorithms can be separated.
- The compute budget is limited (10 runs, 20 epochs, population 15) relative to
  the proposal's full setting (30 runs, 30 epochs, population 20); the report
  documents the exact settings used.

**Future work.**

- Repeat the study on real building data (e.g., ASHRAE or BMS telemetry).
- Compare with other model families (XGBoost, LightGBM, neural networks).
- Include newer 2024–2026 algorithms and larger, equal function-evaluation
  budgets.
- Study multi-objective tuning (error vs. model size/latency).
- Tune the optimizers' own parameters, or consider surrogate-assisted
  metaheuristics for expensive objectives.

## 9. Conclusion

<!-- CONCLUSION_SECTION -->

## References

1. Mohammed, H., & Rashid, T. A. (2023). FOX: A FOX-inspired optimization
   algorithm. *Applied Intelligence*, 53(1), 1030–1058.
   https://doi.org/10.1007/s10489-022-03533-0
2. Trojovský, P., & Dehghani, M. (2023). A new bio-inspired metaheuristic
   algorithm for solving optimization problems based on walruses behavior.
   *Scientific Reports*, 13, 8775. https://doi.org/10.1038/s41598-023-35863-5
3. Dehghani, M., & Trojovský, P. (2023). Osprey optimization algorithm: A new
   bio-inspired metaheuristic algorithm for solving engineering optimization
   problems. *Frontiers in Mechanical Engineering*, 8, 1126450.
   https://doi.org/10.3389/fmech.2022.1126450
4. Su, H., Zhao, D., Heidari, A. A., Liu, L., Zhang, X., Mafarja, M., & Chen, H.
   (2023). RIME: A physics-based optimization. *Neurocomputing*, 532, 183–214.
   https://doi.org/10.1016/j.neucom.2023.02.010
5. Dehghani, M., Montazeri, Z., Trojovská, E., & Trojovský, P. (2023). Coati
   Optimization Algorithm: A new bio-inspired metaheuristic algorithm for solving
   optimization problems. *Knowledge-Based Systems*, 259, 110011.
   https://doi.org/10.1016/j.knosys.2022.110011
6. Van Thieu, H., & Mirjalili, S. (2023). MEALPY: An open-source library for
   latest meta-heuristic algorithms in Python. *Journal of Systems Architecture*,
   139, 102871. https://doi.org/10.1016/j.sysarc.2023.102871
7. Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5–32.
   https://doi.org/10.1023/A:1010933404324
8. Pedregosa, F., Varoquaux, G., Gramfort, A., et al. (2011). Scikit-learn:
   Machine learning in Python. *Journal of Machine Learning Research*, 12,
   2825–2830.
9. Harris, C. R., Millman, K. J., van der Walt, S. J., et al. (2020). Array
   programming with NumPy. *Nature*, 585, 357–362.
   https://doi.org/10.1038/s41586-020-2649-2
10. Virtanen, P., Gommers, R., Oliphant, T. E., et al. (2020). SciPy 1.0:
    fundamental algorithms for scientific computing in Python. *Nature Methods*,
    17, 261–272. https://doi.org/10.1038/s41592-019-0686-2
11. Hunter, J. D. (2007). Matplotlib: A 2D graphics environment. *Computing in
    Science & Engineering*, 9(3), 90–95. https://doi.org/10.1109/MCSE.2007.55
12. McKinney, W. (2010). Data structures for statistical computing in Python.
    *Proceedings of the 9th Python in Science Conference*, 56–61.
13. Wilcoxon, F. (1945). Individual comparisons by ranking methods. *Biometrics
    Bulletin*, 1(6), 80–83. https://doi.org/10.2307/3001968
