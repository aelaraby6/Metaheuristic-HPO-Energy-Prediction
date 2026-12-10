"""Run the metaheuristic hyperparameter optimization campaign."""
import json
import os
import platform
import sys
import time
import warnings
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import pandas as pd
from mealpy.physics_based import RIME
from mealpy.swarm_based import FOX, CoatiOA, OOA, WaOA

from objective import build_problem, decode, make_fitness
from preprocess import prepare_data

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.getenv("RESULTS_DIR", str(ROOT / "results"))).resolve()
LOGS = OUT / "logs"

N_RUNS = int(os.getenv("N_RUNS", 30))
EPOCHS = int(os.getenv("EPOCHS", 30))
POP_SIZE = int(os.getenv("POP_SIZE", 20))
CV_FOLDS = int(os.getenv("CV_FOLDS", 3))
SEEDS = [1000 + i for i in range(N_RUNS)]

ALGORITHMS = {
    "FOX": lambda: FOX.OriginalFOX(epoch=EPOCHS, pop_size=POP_SIZE),
    "WaOA": lambda: WaOA.OriginalWaOA(epoch=EPOCHS, pop_size=POP_SIZE),
    "OOA": lambda: OOA.OriginalOOA(epoch=EPOCHS, pop_size=POP_SIZE),
    "RIME": lambda: RIME.OriginalRIME(epoch=EPOCHS, pop_size=POP_SIZE),
    "CoatiOA": lambda: CoatiOA.OriginalCoatiOA(epoch=EPOCHS, pop_size=POP_SIZE),
}

SETTINGS = {
    "n_runs": N_RUNS,
    "epochs": EPOCHS,
    "pop_size": POP_SIZE,
    "cv_folds": CV_FOLDS,
    "seeds": SEEDS,
    "algorithms": list(ALGORITHMS),
    "bounds": {"lb": [20, 3, 2, 1, 0.3], "ub": [100, 30, 20, 10, 1.0]},
}


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_json(path, payload):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    tmp.replace(path)


def write_csv(df, path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)


def package_versions(names):
    versions = {}
    for name in names:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    return versions


def environment_info():
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor(),
        "packages": package_versions(
            ["mealpy", "scikit-learn", "scipy", "pandas", "numpy", "matplotlib"]
        ),
    }


def clear_outputs():
    for path in LOGS.glob("run_*.json"):
        path.unlink()
    for path in LOGS.glob("convergence_*.json"):
        path.unlink()
    for name in ["all_runs_fitness.csv", "best_hyperparameters.json"]:
        path = OUT / name
        if path.exists():
            path.unlink()


def load_completed():
    records = {}
    for path in sorted(LOGS.glob("run_*.json")):
        record = json.loads(path.read_text())
        if record.get("settings") != SETTINGS:
            return None
        records[(record["algorithm"], record["seed"])] = record
    return records


def row_from_record(record):
    return {
        "algorithm": record["algorithm"],
        "seed": record["seed"],
        "cv_rmse": record["cv_rmse"],
        "runtime_sec": record["runtime_sec"],
        **record["hyperparameters"],
    }


def write_aggregates(completed, dataset_info, started_at):
    rows = [row_from_record(completed[(name, seed)])
            for name in ALGORITHMS for seed in SEEDS
            if (name, seed) in completed]
    all_runs = pd.DataFrame(rows).sort_values(
        ["algorithm", "seed"], kind="stable"
    ).reset_index(drop=True)
    write_csv(all_runs, OUT / "all_runs_fitness.csv")

    best = {}
    for name in ALGORITHMS:
        name_records = [completed[(name, seed)] for seed in SEEDS
                        if (name, seed) in completed]
        if name_records:
            best_record = min(name_records, key=lambda r: r["cv_rmse"])
            best[name] = best_record["hyperparameters"]
    write_json(OUT / "best_hyperparameters.json", best)

    for name in ALGORITHMS:
        curves = [
            {"seed": seed, "curve": completed[(name, seed)]["curve"]}
            for seed in SEEDS if (name, seed) in completed
        ]
        write_json(LOGS / f"convergence_{name}.json", {
            "algorithm": name,
            "settings": SETTINGS,
            "runs": curves,
        })

    metadata = {
        "settings": SETTINGS,
        "dataset": dataset_info,
        "environment": environment_info(),
        "started_at": started_at,
        "updated_at": utc_now(),
        "completed_runs": len(completed),
        "total_runs": len(ALGORITHMS) * len(SEEDS),
    }
    write_json(OUT / "run_metadata.json", metadata)


def main():
    warnings.filterwarnings("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)

    X_tr, X_te, y_tr, y_te, features = prepare_data()
    dataset_info = {
        "path": "data/raw/building_energy.csv",
        "train_shape": list(X_tr.shape),
        "test_shape": list(X_te.shape),
        "n_features": len(features),
        "features": features,
    }
    fitness = make_fitness(X_tr, y_tr, cv_folds=CV_FOLDS)

    completed = load_completed()
    if completed is None:
        print("settings changed; clearing previous run artifacts", flush=True)
        clear_outputs()
        completed = {}

    started_at = utc_now()
    print(
        f"campaign: {len(ALGORITHMS)} algorithms x {N_RUNS} runs "
        f"(epochs={EPOCHS}, pop={POP_SIZE}, cv_folds={CV_FOLDS})",
        flush=True,
    )

    for name, factory in ALGORITHMS.items():
        for seed in SEEDS:
            if (name, seed) in completed:
                print(f"{name:8s} seed={seed} cached CV-RMSE="
                      f"{completed[(name, seed)]['cv_rmse']:.4f}", flush=True)
                continue

            solver = factory()
            problem = build_problem(fitness)
            start = time.perf_counter()
            g = solver.solve(problem, seed=seed)
            runtime = time.perf_counter() - start

            solution = np.asarray(g.solution, dtype=float).ravel()
            record = {
                "algorithm": name,
                "seed": seed,
                "cv_rmse": float(g.target.fitness),
                "runtime_sec": round(runtime, 3),
                "hyperparameters": decode(solution),
                "solution": solution.tolist(),
                "curve": [float(v) for v in solver.history.list_global_best_fit],
                "settings": SETTINGS,
                "timestamp": utc_now(),
            }
            write_json(LOGS / f"run_{name}_{seed}.json", record)
            completed[(name, seed)] = record
            write_aggregates(completed, dataset_info, started_at)
            print(f"{name:8s} seed={seed} CV-RMSE={record['cv_rmse']:.4f} "
                  f"({runtime:.0f}s)", flush=True)

    expected = {(name, seed) for name in ALGORITHMS for seed in SEEDS}
    missing = expected - set(completed)
    if missing:
        raise RuntimeError(f"missing runs: {sorted(missing)}")

    write_aggregates(completed, dataset_info, started_at)
    print(f"campaign complete; outputs written to {OUT}", flush=True)


if __name__ == "__main__":
    main()
