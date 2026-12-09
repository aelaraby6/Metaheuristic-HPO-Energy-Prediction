# Task 5: Report Writing and Critical Discussion

## Objective
Produce the final course-project report with complete results, statistically supported claims, and reproducibility details.

## Depends On
- Tasks 1-4 (all data, runs, metrics, plots, and test evaluation completed).

## Files / Artifacts
- `proposal.md` (source template; Section 9 has placeholders)
- `report/report.md` (or final report document required by course)
- `report/figures/` (copies of plots for submission)
- `results/*.csv`, `results/*.png`, `results/best_hyperparameters.json`

## Steps

### 5.1 Collect and freeze results
1. Confirm the final result set to report (full setting preferred: 30 runs x 30 epochs x 20 pop).
2. Copy final figures into `report/figures/`:
   - `convergence.png`
   - `boxplot.png`
3. Snapshot key numbers from CSVs (do not hand-edit values inconsistently):
   - `results/summary_table.csv`
   - `results/wilcoxon_pairwise.csv`
   - `results/test_performance.csv`
4. Record run metadata: date, machine/OS, Python version, library versions, seeds, budget.

### 5.2 Fill proposal/report result tables
1. Complete Section 9.1 (fitness statistics table) using `summary_table.csv`.
2. Insert Section 9.2 figures (`convergence.png`, `boxplot.png`) with captions.
3. Complete Section 9.3 (Wilcoxon pairwise table) with raw p, Bonferroni p, significance, better algorithm.
4. Complete Section 9.4 (test-set performance table) including default RF baseline and tuned hyperparameters.

### 5.3 Write the discussion (evidence-based)
Use actual numbers from results. Cover:
1. **Best algorithm:** name and justify by Average rank, Best, and (if relevant) Worst/Std.
2. **Quality gap:** absolute and percentage difference vs. next-best and vs. worst/default.
3. **Stability:** interpret Std and boxplot spread/outliers; identify most reliable algorithm.
4. **Convergence behavior:** early descent speed, late improvement, plateaus, signs of premature convergence.
5. **Statistical significance:** which pairs are significant at `alpha=0.05` (raw and Bonferroni). Be honest when top differences are not significant.
6. **Mechanism-based explanation:** link outcomes to algorithm design (exploration/exploitation balance, update phases, selection pressure, greedy replacement, sensitivity to budget/integer rounding).
7. **Practical impact:** test-set RMSE/MAE/R2 improvement over default RF vs. tuning compute cost.

### 5.4 Write limitations and future work
Include at least:
- synthetic dataset (not real building telemetry)
- single model (Random Forest only) and single objective
- Mealpy default algorithm hyperparameters (no meta-optimizer tuning)
- integer rounding + fixed CV folds create a plateau/noisy landscape
- limited budget / compute constraints

Future work:
- real datasets (e.g., ASHRAE/real BMS data)
- other models (XGBoost/LightGBM/LSTM)
- newer 2024-2026 algorithms
- multi-objective tuning (error vs. model size/latency)
- tuning algorithm parameters / larger budgets

### 5.5 Assemble the final report
Follow the suggested structure:
1. Abstract
2. Introduction and motivation
3. Related work (hyperparameter optimization, metaheuristics)
4. Problem and dataset description
5. Selected algorithms (short description + citation for each)
6. Methodology (model, search space, fitness, setup, fairness controls)
7. Results (tables, convergence, boxplot, Wilcoxon)
8. Discussion
9. Conclusion
10. References

### 5.6 Reproducibility and citation checklist
1. State exact settings: dataset size/split, imputation, CV folds, seeds, population, epochs, runs, bounds.
2. State that the test set was held out and used only for final evaluation.
3. Cite:
   - FOX, WaOA, OOA, RIME, CoatiOA original papers
   - Mealpy: Van Thieu & Mirjalili (2023), *Mealpy: An open-source library for latest meta-heuristic algorithms in Python*, Journal of Systems Architecture
   - scikit-learn / Random Forest reference as appropriate
4. Ensure figures/tables are numbered and referenced in text.
5. Proofread for consistency (algorithm names, metrics, decimal formatting).

## Deliverables
- Final report (`report/report.md` or course-required format).
- Completed result tables and embedded/referenced figures.
- Reproducibility section and references.

## Acceptance Criteria
- Every claim is backed by a table/figure/statistical test.
- Report includes all 5 algorithms under identical experimental conditions.
- Wilcoxon results reported with both raw and Bonferroni-corrected p-values.
- Test-set usage is clearly limited to post-optimization evaluation.
- Another group could reproduce the experiment from the report.
