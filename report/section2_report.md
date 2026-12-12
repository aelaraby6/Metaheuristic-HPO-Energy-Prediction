# Section 2 Report: Related Work, Selected Algorithms, and Experimental Setup

## Related Work

Hyperparameter optimization (HPO) is a critical step in building accurate machine learning models, particularly for non-linear regression tasks such as smart-building energy consumption prediction. Traditional approaches—grid search and random search—either scale poorly with dimensionality or ignore prior evaluations. Bayesian optimization and surrogate-based methods improve sample efficiency, while nature-inspired metaheuristic algorithms have gained wide adoption for mixed-integer, non-convex, and noisy HPO spaces because they require no gradient information and balance global exploration with local exploitation.

Recent comparative studies have applied swarm-intelligence and physics-inspired optimizers to tune ensemble models (such as Random Forest, XGBoost, and LightGBM) for building load forecasting and energy management. Standardized benchmarking frameworks such as Mealpy (Van Thieu & Mirjalili, 2023) enable fair, reproducible comparisons across diverse metaheuristic families under identical objective functions, search spaces, and evaluation budgets.

## Selected Algorithms

Five recent (2023) metaheuristic algorithms from the **Mealpy** library (v3.0.3) are evaluated using their default hyperparameters:

1. **FOX — Fox Optimizer** (`mealpy.swarm_based.FOX.OriginalFOX`): Inspired by the foraging behavior of red foxes, modeling random walks and jumping strategies toward prey based on sound-distance estimation (Mohammed & Rashid, 2023).
2. **WaOA — Walrus Optimization Algorithm** (`mealpy.swarm_based.WaOA.OriginalWaOA`): Models walrus social behaviors across three phases: feeding (guided by the strongest member), migration to rocky coasts, and escaping/fighting predators (Trojovský & Dehghani, 2023).
3. **OOA — Osprey Optimization Algorithm** (`mealpy.swarm_based.OOA.OriginalOOA`): Simulates ospreys hunting fish in water (exploration) and carrying them to a suitable feeding position (exploitation) (Dehghani & Trojovský, 2023).
4. **RIME — Rime Optimization Algorithm** (`mealpy.physics_based.RIME.OriginalRIME`): A physics-based optimizer inspired by the growth of soft-rime and hard-rime ice crystals, combining soft-rime search strategies with a hard-rime puncture mechanism (Su et al., 2023).
5. **CoatiOA — Coati Optimization Algorithm** (`mealpy.swarm_based.CoatiOA.OriginalCoatiOA`): Models coatis' cooperative iguana-hunting strategies (exploration) and predator-escape behavior (exploitation) (Dehghani et al., 2023).

### References

- Van Thieu, N., & Mirjalili, S. (2023). Mealpy: An open-source library for latest meta-heuristic algorithms in Python. *Journal of Systems Architecture*, 139, 102871.
- Mohammed, H., & Rashid, T. (2023). FOX: a FOX-inspired optimization algorithm. *Applied Intelligence*, 53(1), 1030–1050.
- Trojovský, P., & Dehghani, M. (2023). A new bio-inspired metaheuristic algorithm for solving optimization problems based on walruses behavior (WaOA). *Scientific Reports*, 13, 8775.
- Dehghani, M., & Trojovský, P. (2023). Osprey optimization algorithm: A new bio-inspired metaheuristic algorithm for solving engineering optimization problems. *Frontiers in Mechanical Engineering*, 8, 1126450.
- Su, H., Zhao, D., Heidari, A. A., Liu, L., Zhang, X., Mafarja, M., & Chen, H. (2023). RIME: A physics-based optimization. *Neurocomputing*, 532, 183–214.
- Dehghani, M., Montazeri, Z., Trojovská, E., & Trojovský, P. (2023). Coati Optimization Algorithm: A new bio-inspired metaheuristic algorithm for solving optimization problems. *Knowledge-Based Systems*, 259, 110011.

## Experimental Setup

| Parameter | Quick Test | Full Experiment |
|---|---|---|
| Independent runs per algorithm | 3 (seeds `1000..1002`) | 30 (seeds `1000..1029`) |
| Population size (`pop_size`) | 10 | 20 |
| Evaluation budget (`max_fe`) | 40 fitness evaluations | 600 fitness evaluations |
| Objective function | 3-fold CV RMSE (train split only) | 3-fold CV RMSE (train split only) |
| Model & fixed seed | `RandomForestRegressor(random_state=42)` | `RandomForestRegressor(random_state=42)` |
| Algorithm parameters | Mealpy defaults | Mealpy defaults |
| Saved outputs | `results/quick/` | `results/` |

Because multi-phase algorithms (such as WaOA, OOA, and CoatiOA) perform more than one fitness evaluation per agent per iteration, stopping is controlled by **exact fitness evaluation count (`max_fe`)** rather than equal epoch counts. Each run logs its final fitness, best hyperparameters, best-so-far convergence curve per evaluation, and wall-clock runtime, with incremental checkpointing after every run to support seamless resume.
