# Handoff — continuing Tasks 2–5

Status snapshot: **2026-12-10**. This branch (`feat/tasks-3-5-experiments-report`,
PR #3) is stacked on `feat/task1-setup-ci-data` (PR #2, Task 1, ready and green).

## What is already done

- Task 1 (issue #1): repository layout, `requirements.txt`, `README.md`,
  `.gitignore`, `src/generate_data.py`, `src/preprocess.py`, GitHub Actions CI.
  All verified locally and in CI (PR #2).
- Task 2: `src/objective.py` — 5-D search space, defensive `decode()`,
  deterministic CV-RMSE fitness (KFold 3, fixed seed, training data only),
  `build_problem()`, and a self-check. Included in PR #2; `python src/objective.py`
  passes.
- Task 3 (code): `src/run_experiments.py` — env-configurable campaign runner,
  five Mealpy algorithms, resumable, writes raw output incrementally after
  every run.
- Task 4 (code): `src/evaluate_results.py` — integrity checks, fitness summary,
  convergence/boxplot figures, pairwise Wilcoxon with Bonferroni, held-out
  test-set evaluation vs. default RF. Smoke-tested on a 1-run sample; not yet run
  on the full campaign.
- Task 5 (draft): `report/report.md` has the full structure (abstract,
  introduction, related work, dataset, algorithms, methodology, limitations,
  references). Sections marked `<!-- RESULTS_SECTION -->`,
  `<!-- DISCUSSION_SECTION -->` and `<!-- CONCLUSION_SECTION -->` must be filled
  with the final campaign numbers.

## What is NOT done

- The reduced campaign is **partial** (see `results/run_metadata.json` for the
  live `completed_runs / total_runs`). The committed `results/` snapshot only
  contains completed runs and is rewritten as the campaign continues.
- `results/summary_table.csv`, `convergence.png`, `boxplot.png`,
  `wilcoxon_pairwise.csv`, `test_performance.csv` do not exist yet (they are
  produced by the evaluation step).
- `report/report.md` results/discussion/conclusion are placeholders.
- PR #3 is a **draft**.

> Coordination note: the campaign may still be running on the original machine.
> If so, either wait for it to finish and use its `results/` output, or resume
> from the committed snapshot on a different machine. Do not merge two divergent
> result sets: the final commit should come from one completed campaign.

## Environment

Python 3.10+ (CI uses 3.11). From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 1. Finish the campaign (resumable)

The committed results were produced with the **reduced report setting**:

```bash
N_RUNS=10 EPOCHS=20 POP_SIZE=15 python src/run_experiments.py
```

Use exactly these settings if you want to continue from the committed partial
results. The runner validates the settings stored in
`results/logs/run_<algorithm>_<seed>.json`; if they differ it clears the old run
artifacts and starts over. Completed runs are skipped automatically, so the
command can be re-run after any interruption.

Reference: 50 runs total (5 algorithms x 10 seeds = 1000..1009). Runtime is
dominated by how many fitness evaluations each optimizer performs per epoch
(FOX is fast, WaOA is slow; allow several hours on a 4-core laptop). Raw output
is saved after every completed run, so nothing is lost if the process stops.

## 2. Produce the evaluation artifacts

```bash
python src/evaluate_results.py
```

This fails loudly if runs are missing or seeds are inconsistent, and writes:

- `results/summary_table.csv` — Rank / Best / Average / Worst / Std per algorithm
- `results/convergence.png`, `results/boxplot.png`
- `results/wilcoxon_pairwise.csv` — raw and Bonferroni p-values, better algorithm
- `results/test_performance.csv` — test RMSE/MAE/R2 for the 5 tuned models plus
  the default Random Forest baseline
- copies of both figures in `report/figures/`

## 3. Finish the report

Open `report/report.md` and replace the three placeholder markers with:

- **Results**: tables from `results/summary_table.csv`,
  `results/wilcoxon_pairwise.csv`, `results/test_performance.csv`; embed
  `report/figures/convergence.png` and `report/figures/boxplot.png`; report the
  settings and environment recorded in `results/run_metadata.json`.
- **Discussion**: best algorithm by average/rank, quality gap vs. next-best and
  vs. default RF, stability (Std/boxplot), convergence behaviour
  (speed/plateaus/premature convergence), significant pairs (raw and
  Bonferroni), mechanism-based explanation, practical impact.
- **Conclusion**: short evidence-based summary and future work.

Keep the existing methodology/limitations/references sections consistent with
the final settings. If the campaign is later rerun with the full setting
(30 runs / 30 epochs / population 20), update the numbers and the settings stated
in the report (Section 5.6 and Limitations).

## 4. Commit, push, and finish the PR

```bash
git add results report
git commit -m "Add reduced-campaign results, figures, and final report"
git push
```

PR #3 targets `feat/task1-setup-ci-data`. Once PR #2 is merged, retarget PR #3
to `main` (GitHub does this automatically if the base branch is deleted). Then
mark the PR ready for review; CI runs the fast smoke workflow on every push.

## Notes and known findings so far

- With the reduced budget, **FOX stagnates** on this Random Forest landscape:
  all FOX convergence curves are flat after initialization (its multiplicative
  updates are sensitive to the offset/mixed-scale bounds). This is a legitimate
  finding worth explaining in the discussion; it was verified that FOX still
  improves normally on a standard sphere function.
- The default Random Forest is a strong baseline; do not assume tuning beats it
  on the test set — report the actual numbers from `test_performance.csv`.
- Do not change `N_RUNS`/`EPOCHS`/`POP_SIZE`/`CV_FOLDS` in the middle of a
  campaign unless you intend to restart; the runner treats changed settings as a
  new campaign.
- CI only runs fast smoke checks (imports, compile, data generation/validation,
  preprocess and objective self-checks); it does not run the campaign.

## File map

| Path | Purpose |
|---|---|
| `src/generate_data.py` | Synthetic dataset generator -> `data/raw/building_energy.csv` |
| `src/preprocess.py` | 80/20 split + train-only median imputation |
| `src/objective.py` | Search space, `decode()`, deterministic CV-RMSE fitness, problem builder |
| `src/run_experiments.py` | Resumable campaign runner; incremental raw outputs |
| `src/evaluate_results.py` | Tables, plots, Wilcoxon, test-set evaluation |
| `results/all_runs_fitness.csv` | One row per completed run (rewritten as runs complete) |
| `results/best_hyperparameters.json` | Best decoded parameters per algorithm |
| `results/run_metadata.json` | Settings, dataset shapes, environment, run counts |
| `results/logs/run_<algo>_<seed>.json` | Source of truth for resume + convergence |
| `results/logs/convergence_<algo>.json` | Per-algorithm convergence curves |
| `report/report.md` | Final report (results placeholders to fill) |
| `report/figures/` | Copies of the final figures |
