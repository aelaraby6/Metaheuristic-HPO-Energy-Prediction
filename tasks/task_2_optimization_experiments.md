# Task 2: Optimization Experiments

## File
- Notebook: `energy_hpo.ipynb`
- Notebook section: `Section 2: Optimization Experiments`
- Saves `results/all_runs_fitness.csv`, `results/curves.json`, `results/best_hyperparameters.json`.

## Objective
Run the five algorithms under identical conditions. Depends on Task 1.

## Work
- Set up FOX, WaOA, OOA, RIME, and CoatiOA from Mealpy with default parameters.
- Give every algorithm the same number of fitness evaluations (about 600). Some algorithms evaluate more than once per agent per iteration, so count the evaluations instead of relying on equal epochs.
- Test with a quick run first (3 runs, small budget), then do the full run (30 runs, seeds 1000-1029).
- For each run, store the final fitness, best hyperparameters, best-so-far curve per evaluation, and runtime.
- Save results after every run so an interrupted notebook can resume. Keep quick and full results separate.

## Deliverables
- Fitness of all runs, convergence data, best hyperparameters per algorithm.

## Report section
Related Work, Selected Algorithms (with citations), Experimental Setup.

## Done when
- All algorithms have the same number of runs, seeds, and evaluation budget.
- Results can be reloaded without rerunning the experiments.
