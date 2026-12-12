# Task 4: Test Evaluation and Final Report

## File
- Notebook: `energy_hpo.ipynb`
- Notebook section: `Section 4: Test Evaluation and Report`
- Saves `results/test_performance.csv` and the final report `report.md`.

## Objective
Check generalization and assemble the report. Depends on Tasks 1 to 3.

## Work
- Retrain the Random Forest with each algorithm's best hyperparameters and evaluate on the test set (RMSE, MAE, R2).
- Compare the results with the default Random Forest.
- Write the discussion: best algorithm, solution quality, stability, convergence, statistical significance, and a likely explanation of why it performed best.
- State the limitations (synthetic data, single model, default algorithm parameters, limited budget) and future work.
- Collect the sections from all tasks into one report.

## Deliverables
- Test performance table and the final report.

## Report section
Test Results, Discussion, Conclusion, Abstract, References.

## Done when
- All numbers in the report match the notebook output from the full run.
- Differences that are not statistically significant are described as such.
- Each algorithm's original paper and Mealpy are cited.
