# Section 3 Report: Evaluation Methodology and Results

> **Preview only:** generated from the `quick` run (3 runs, 40 evaluations). Re-run with `RUN_MODE=full` and regenerate before submission.

## Evaluation Methodology

All five algorithms were compared on the final fitness of each independent run, defined as the best 3-fold cross-validated RMSE (CV-RMSE, training split only) found within a fixed budget of 40 fitness evaluations (population size 10, 3 runs per algorithm, seeds 1000..1002). Lower CV-RMSE is better. The held-out test set is not used in this analysis.

- **Fitness statistics:** Best (minimum), Average (mean), Worst (maximum) and Std (sample standard deviation, `ddof=1`) of the final fitness over the runs. Algorithms are ranked by Average, with ties broken by Best and then Std.
- **Convergence analysis:** for each algorithm, the best-so-far fitness of every run is recorded after each fitness evaluation, and the mean over the runs is plotted against the number of evaluations.
- **Distribution of final fitness:** a boxplot of the final fitness values per algorithm, ordered by rank, to compare stability across seeds.
- **Statistical significance:** a two-sided Wilcoxon signed-rank test on the final fitness of every algorithm pair (10 pairs), paired by seed, with significance level alpha = 0.05. Because 10 comparisons are made, Bonferroni-corrected p-values (p x 10, capped at 1) are reported next to the raw ones.

## Results

### Fitness statistics

Table 1. Final CV-RMSE over 3 runs (lower is better).

| Rank | Algorithm | Best | Average | Worst | Std |
|---|---|---|---|---|---|
| 1 | RIME | 36.1317 | 36.3172 | 36.5162 | 0.1926 |
| 2 | OOA | 36.9547 | 38.6291 | 40.6282 | 1.8582 |
| 3 | CoatiOA | 36.8376 | 38.8355 | 40.2060 | 1.7697 |
| 4 | WaOA | 36.9547 | 39.1076 | 40.1886 | 1.8645 |
| 5 | FOX | 36.9547 | 39.3563 | 40.8833 | 2.1053 |

For reference, the default Random Forest has a CV-RMSE of 35.0268 on the same folds. The rank-1 algorithm (RIME) has an Average of 36.3172, a difference of +1.2905.

### Convergence

![Mean convergence curves](figures/convergence_quick.png)

Figure 1. Mean best-so-far CV-RMSE against the number of fitness evaluations. RIME reaches the lowest final mean fitness (36.3172). RIME improves the most after the initial population (gain = 3.0391); a gain near 0 means the optimizer added little beyond its random start. Curves never increase because they track the best-so-far value.

### Distribution of final fitness

![Distribution of final fitness](figures/boxplot_quick.png)

Figure 2. Final CV-RMSE per algorithm over 3 runs. RIME is the most stable (smallest Std = 0.1926); FOX has the widest spread (Std = 2.1053). Green triangles mark the mean and dots are individual runs.

### Wilcoxon signed-rank test

Table 2. Pairwise paired Wilcoxon test (alpha = 0.05).

| A | B | p_value | p_bonferroni | Significant (raw) | Significant (Bonferroni) | better |
|---|---|---|---|---|---|---|
| FOX | WaOA | 0.5000 | 1.0000 | No | No | WaOA |
| FOX | OOA | 0.5000 | 1.0000 | No | No | OOA |
| FOX | RIME | 0.2500 | 1.0000 | No | No | RIME |
| FOX | CoatiOA | 0.2500 | 1.0000 | No | No | CoatiOA |
| WaOA | OOA | 1.0000 | 1.0000 | No | No | OOA |
| WaOA | RIME | 0.2500 | 1.0000 | No | No | RIME |
| WaOA | CoatiOA | 0.5000 | 1.0000 | No | No | CoatiOA |
| OOA | RIME | 0.2500 | 1.0000 | No | No | RIME |
| OOA | CoatiOA | 1.0000 | 1.0000 | No | No | OOA |
| RIME | CoatiOA | 0.2500 | 1.0000 | No | No | RIME |

Table 3. Rank-1 algorithm (RIME) against each other algorithm (`+` significantly better, `=` no significant difference, `-` significantly worse, using raw p-values).

| Algorithm | vs RIME | p_value | p_bonferroni |
|---|---|---|---|
| OOA | = | 0.2500 | 1.0000 |
| CoatiOA | = | 0.2500 | 1.0000 |
| WaOA | = | 0.2500 | 1.0000 |
| FOX | = | 0.2500 | 1.0000 |

0/10 pairs are significant at alpha = 0.05 (raw) and 0/10 after Bonferroni correction.
