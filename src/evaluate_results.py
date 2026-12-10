"""Turn raw campaign outputs into tables, plots, statistics, and a test check."""
import json
import os
import shutil
import warnings
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from preprocess import prepare_data

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.getenv("RESULTS_DIR", str(ROOT / "results"))).resolve()
FIG_DIR = ROOT / "report" / "figures"
ALGO_ORDER = ["FOX", "WaOA", "OOA", "RIME", "CoatiOA"]
COLORS = dict(zip(ALGO_ORDER, ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]))


def load_inputs():
    metadata_path = OUT / "run_metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(
            f"{metadata_path} not found. Run `python src/run_experiments.py` first."
        )
    metadata = json.loads(metadata_path.read_text())
    settings = metadata["settings"]
    n_runs = settings["n_runs"]
    seeds = settings["seeds"]
    algorithms = settings.get("algorithms", ALGO_ORDER)

    runs = pd.read_csv(OUT / "all_runs_fitness.csv")
    best_params = json.loads((OUT / "best_hyperparameters.json").read_text())
    curves = {}
    for name in algorithms:
        path = OUT / "logs" / f"convergence_{name}.json"
        if not path.exists():
            raise FileNotFoundError(f"missing convergence log: {path}")
        curves[name] = json.loads(path.read_text())

    return metadata, settings, n_runs, seeds, algorithms, runs, best_params, curves


def validate_inputs(n_runs, seeds, algorithms, runs, curves):
    problems = []
    expected_seeds = set(seeds)
    for name in algorithms:
        subset = runs[runs["algorithm"] == name]
        if len(subset) != n_runs:
            problems.append(f"{name}: {len(subset)} runs, expected {n_runs}")
        if set(subset["seed"]) != expected_seeds:
            problems.append(f"{name}: seed set mismatch")
        if subset["cv_rmse"].isna().any():
            problems.append(f"{name}: missing fitness values")
        log = curves[name]
        if len(log["runs"]) != n_runs:
            problems.append(f"{log['algorithm']}: {len(log['runs'])} curves, "
                            f"expected {n_runs}")
        if {r["seed"] for r in log["runs"]} != expected_seeds:
            problems.append(f"{log['algorithm']}: convergence seed mismatch")
    if problems:
        raise ValueError("incomplete or inconsistent results:\n- " + "\n- ".join(problems))


def fitness_summary(runs, algorithms):
    rows = []
    for name in algorithms:
        values = runs.loc[runs["algorithm"] == name, "cv_rmse"].to_numpy()
        rows.append({
            "Algorithm": name,
            "Best": float(values.min()),
            "Average": float(values.mean()),
            "Worst": float(values.max()),
            "Std": float(values.std(ddof=1)),
        })
    summary = pd.DataFrame(rows).sort_values(
        ["Average", "Best", "Std"], kind="stable"
    ).reset_index(drop=True)
    summary.insert(0, "Rank", np.arange(1, len(summary) + 1))
    summary = summary[["Rank", "Algorithm", "Best", "Average", "Worst", "Std"]]
    summary.to_csv(OUT / "summary_table.csv", index=False)
    print(summary.round(4).to_string(index=False))
    return summary


def convergence_figure(curves, algorithms, n_runs):
    fig, ax = plt.subplots(figsize=(8, 5))
    for name in algorithms:
        runs = sorted(curves[name]["runs"], key=lambda r: r["seed"])
        arrays = [np.asarray(r["curve"], dtype=float) for r in runs]
        min_len = min(len(a) for a in arrays)
        if len({len(a) for a in arrays}) > 1:
            warnings.warn(f"{name}: truncating curves to {min_len} points")
            arrays = [a[:min_len] for a in arrays]
        mean_curve = np.vstack(arrays).mean(axis=0)
        if np.any(np.diff(mean_curve) > 1e-9):
            warnings.warn(f"{name}: mean convergence curve is not non-increasing")
        ax.plot(mean_curve, label=name, lw=2, color=COLORS[name])
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Mean best fitness (CV-RMSE)")
    ax.set_title(f"Convergence curves (mean of {n_runs} runs)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "convergence.png", dpi=200)
    plt.close(fig)


def boxplot_figure(runs, algorithms):
    data = [runs.loc[runs["algorithm"] == name, "cv_rmse"].to_numpy()
            for name in algorithms]
    fig, ax = plt.subplots(figsize=(7, 5))
    box = ax.boxplot(data, patch_artist=True)
    for patch, name in zip(box["boxes"], algorithms):
        patch.set_facecolor(COLORS[name])
        patch.set_alpha(0.6)
    ax.set_xticks(range(1, len(algorithms) + 1))
    ax.set_xticklabels(algorithms)
    ax.set_ylabel("Final fitness (CV-RMSE)")
    ax.set_title("Distribution of final fitness (CV-RMSE)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "boxplot.png", dpi=200)
    plt.close(fig)


def wilcoxon_table(runs, algorithms, seeds):
    paired = {}
    for name in algorithms:
        subset = runs[runs["algorithm"] == name].set_index("seed")
        paired[name] = subset.loc[seeds, "cv_rmse"].to_numpy()

    pairs = list(combinations(algorithms, 2))
    rows = []
    for a, b in pairs:
        try:
            stat, p_value = wilcoxon(paired[a], paired[b])
        except ValueError:
            stat, p_value = 0.0, 1.0
        rows.append({
            "A": a,
            "B": b,
            "p_value": float(p_value),
            "p_bonferroni": float(min(p_value * len(pairs), 1.0)),
            "significant_0_05": bool(p_value < 0.05),
            "better": a if paired[a].mean() < paired[b].mean() else b,
        })
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "wilcoxon_pairwise.csv", index=False)
    print(table.round(4).to_string(index=False))
    return table


def test_performance(best_params, algorithms):
    X_tr, X_te, y_tr, y_te, features = prepare_data()
    rows = []
    for name in algorithms:
        params = best_params[name]
        model = RandomForestRegressor(**params, random_state=42, n_jobs=-1)
        model.fit(X_tr, y_tr)
        predictions = model.predict(X_te)
        rows.append({
            "Algorithm": name,
            "RMSE": float(np.sqrt(mean_squared_error(y_te, predictions))),
            "MAE": float(mean_absolute_error(y_te, predictions)),
            "R2": float(r2_score(y_te, predictions)),
            **params,
        })
    baseline = RandomForestRegressor(random_state=42, n_jobs=-1).fit(X_tr, y_tr)
    predictions = baseline.predict(X_te)
    rows.append({
        "Algorithm": "Default RF",
        "RMSE": float(np.sqrt(mean_squared_error(y_te, predictions))),
        "MAE": float(mean_absolute_error(y_te, predictions)),
        "R2": float(r2_score(y_te, predictions)),
    })
    table = pd.DataFrame(rows)
    for column in ["n_estimators", "max_depth", "min_samples_split",
                   "min_samples_leaf"]:
        table[column] = table[column].astype("Int64")
    table.to_csv(OUT / "test_performance.csv", index=False)
    print(table.round(4).to_string(index=False))
    return table


def consistency_checks(summary, runs, test_table, best_params, algorithms):
    for name in algorithms:
        best = summary.loc[summary["Algorithm"] == name, "Best"].iloc[0]
        raw_min = runs.loc[runs["algorithm"] == name, "cv_rmse"].min()
        assert np.isclose(best, raw_min), f"{name}: summary best != raw min"
        tuned = test_table.loc[test_table["Algorithm"] == name].iloc[0]
        for key, value in best_params[name].items():
            assert np.isclose(float(tuned[key]), float(value)), (
                f"{name}: test table uses different hyperparameters"
            )
    assert test_table["Algorithm"].iloc[-1] == "Default RF"
    print("consistency checks passed")


def main():
    warnings.filterwarnings("ignore")
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    metadata, settings, n_runs, seeds, algorithms, runs, best_params, curves = load_inputs()
    validate_inputs(n_runs, seeds, algorithms, runs, curves)
    print(f"validated {len(algorithms)} algorithms x {n_runs} runs")

    summary = fitness_summary(runs, algorithms)
    convergence_figure(curves, algorithms, n_runs)
    boxplot_figure(runs, algorithms)
    wilcoxon_table(runs, algorithms, seeds)
    test_table = test_performance(best_params, algorithms)
    consistency_checks(summary, runs, test_table, best_params, algorithms)

    for figure in ["convergence.png", "boxplot.png"]:
        shutil.copy2(OUT / figure, FIG_DIR / figure)
    print(f"evaluation complete; outputs written to {OUT}")


if __name__ == "__main__":
    main()
