# Section 3 Report: Evaluation Methodology and Results

## Evaluation Methodology

All five algorithms were compared on the final fitness of each independent run, defined as the best 3-fold cross-validated RMSE (CV-RMSE, training split only) found within a fixed budget of 100 fitness evaluations (population size 10, 5 runs per algorithm, seeds 1000..1004). Lower CV-RMSE is better. The held-out test set is not used in this analysis.

- **Fitness statistics:** Best (minimum), Average (mean), Worst (maximum) and Std (sample standard deviation, `ddof=1`) of the final fitness over the runs. Algorithms are ranked by Average, with ties broken by Best and then Std.
- **Convergence analysis:** for each algorithm, the best-so-far fitness of every run is recorded after each fitness evaluation, and the mean over the runs is plotted against the number of evaluations.
- **Distribution of final fitness:** a boxplot of the final fitness values per algorithm, ordered by rank, to compare stability across seeds.
- **Statistical significance:** a two-sided Wilcoxon signed-rank test on the final fitness of every algorithm pair (10 pairs), paired by seed, with significance level alpha = 0.05. Because 10 comparisons are made, Bonferroni-corrected p-values (p x 10, capped at 1) are reported next to the raw ones.

## Results

### Fitness statistics

Table 1. Final CV-RMSE over 5 runs (lower is better).

| Rank | Algorithm | Best | Average | Worst | Std |
|---|---|---|---|---|---|
| 1 | CoatiOA | 37.5778 | 38.9525 | 41.0718 | 1.5306 |
| 2 | RIME | 37.4987 | 39.0233 | 40.9403 | 1.7439 |
| 3 | WaOA | 38.1676 | 40.0493 | 42.7058 | 1.9135 |
| 4 | OOA | 39.4719 | 41.1856 | 43.1145 | 1.6338 |
| 5 | FOX | 39.7229 | 42.1867 | 44.2983 | 2.0401 |

For reference, the default Random Forest has a CV-RMSE of 37.6403 on the same folds. The rank-1 algorithm (CoatiOA) has an Average of 38.9525, a difference of +1.3122.

### Convergence

![Mean convergence curves](figures/convergence.png)

Figure 1. Mean best-so-far CV-RMSE against the number of fitness evaluations. CoatiOA reaches the lowest final mean fitness (38.9525). CoatiOA improves the most after the initial population (gain = 3.3580); a gain near 0 means the optimizer added little beyond its random start. Curves never increase because they track the best-so-far value.

### Distribution of final fitness

![Distribution of final fitness](figures/boxplot.png)

Figure 2. Final CV-RMSE per algorithm over 5 runs. CoatiOA is the most stable (smallest Std = 1.5306); FOX has the widest spread (Std = 2.0401). Green triangles mark the mean and dots are individual runs.

### Wilcoxon signed-rank test

Table 2. Pairwise paired Wilcoxon test (alpha = 0.05).

| A | B | p_value | p_bonferroni | Significant (raw) | Significant (Bonferroni) | better |
|---|---|---|---|---|---|---|
| FOX | WaOA | 0.0625 | 0.6250 | No | No | WaOA |
| FOX | OOA | 0.3125 | 1.0000 | No | No | OOA |
| FOX | RIME | 0.0625 | 0.6250 | No | No | RIME |
| FOX | CoatiOA | 0.0625 | 0.6250 | No | No | CoatiOA |
| WaOA | OOA | 0.3125 | 1.0000 | No | No | WaOA |
| WaOA | RIME | 0.4375 | 1.0000 | No | No | RIME |
| WaOA | CoatiOA | 0.3125 | 1.0000 | No | No | CoatiOA |
| OOA | RIME | 0.0625 | 0.6250 | No | No | RIME |
| OOA | CoatiOA | 0.0625 | 0.6250 | No | No | CoatiOA |
| RIME | CoatiOA | 1.0000 | 1.0000 | No | No | CoatiOA |

Table 3. Rank-1 algorithm (CoatiOA) against each other algorithm (`+` significantly better, `=` no significant difference, `-` significantly worse, using raw p-values).

| Algorithm | vs CoatiOA | p_value | p_bonferroni |
|---|---|---|---|
| RIME | = | 1.0000 | 1.0000 |
| WaOA | = | 0.3125 | 1.0000 |
| OOA | = | 0.0625 | 0.6250 |
| FOX | = | 0.0625 | 0.6250 |

0/10 pairs are significant at alpha = 0.05 (raw) and 0/10 after Bonferroni correction.
