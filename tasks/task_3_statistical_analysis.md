# Task 3: Statistical Analysis

## File
- Notebook: `energy_hpo.ipynb`
- Notebook section: `Section 3: Statistical Analysis`
- Reads the Task 2 results. Saves `results/summary_table.csv`, `results/wilcoxon_pairwise.csv`, `results/convergence.png`, `results/boxplot.png`.

## Objective
Compare the algorithms using the saved results. Depends on Task 2.

## Work
- Build a table with Best, Average, Worst, Standard Deviation, and Rank.
- Plot the mean convergence curves against the number of fitness evaluations.
- Plot a boxplot of the final fitness values.
- Run the pairwise Wilcoxon signed-rank test (alpha = 0.05) on runs paired by seed.
- Report raw and Bonferroni-corrected p-values, with a significance column for each.

## Deliverables
- Summary table, Wilcoxon table, convergence plot, boxplot.

## Report section
Evaluation Methodology, Results.

## Done when
- Every table and figure is produced from the saved results.
- Each figure has a title, axis labels, and a short interpretation.
