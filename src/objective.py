"""Random Forest search space and deterministic CV-RMSE fitness function."""
import os
import time

import numpy as np
from mealpy import FloatVar
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, cross_val_score

from preprocess import prepare_data

LB = [20, 3, 2, 1, 0.3]
UB = [100, 30, 20, 10, 1.0]
PARAM_NAMES = [
    "n_estimators",
    "max_depth",
    "min_samples_split",
    "min_samples_leaf",
    "max_features",
]
RANDOM_STATE = 42
DEFAULT_CV_FOLDS = int(os.getenv("CV_FOLDS", 3))
PENALTY = 1e12


def decode(solution):
    """Map a 5-dimensional continuous solution to valid Random Forest kwargs."""
    values = np.clip(np.asarray(solution, dtype=float), LB, UB)
    return {
        "n_estimators": int(round(values[0])),
        "max_depth": int(round(values[1])),
        "min_samples_split": int(round(values[2])),
        "min_samples_leaf": int(round(values[3])),
        "max_features": float(values[4]),
    }


def make_fitness(X_tr, y_tr, cv_folds=DEFAULT_CV_FOLDS, random_state=RANDOM_STATE):
    """Build a deterministic CV-RMSE fitness function on the training data only."""
    cv = KFold(n_splits=cv_folds, shuffle=True, random_state=random_state)

    def fitness(solution):
        params = decode(solution)
        try:
            model = RandomForestRegressor(
                **params, random_state=random_state, n_jobs=-1
            )
            scores = cross_val_score(
                model,
                X_tr,
                y_tr,
                cv=cv,
                scoring="neg_root_mean_squared_error",
            )
            return float(-scores.mean())
        except Exception:
            return PENALTY

    return fitness


def build_problem(fitness):
    """Build the Mealpy problem dictionary shared by every optimizer."""
    return {
        "obj_func": fitness,
        "bounds": FloatVar(lb=LB, ub=UB),
        "minmax": "min",
        "log_to": None,
    }


def main():
    X_tr, X_te, y_tr, y_te, features = prepare_data()
    fitness = make_fitness(X_tr, y_tr)
    print(f"train shape={X_tr.shape} test shape={X_te.shape} features={len(features)}")
    print(f"bounds lb={LB} ub={UB} cv_folds={DEFAULT_CV_FOLDS}")

    midpoint = [(lb + ub) / 2 for lb, ub in zip(LB, UB)]
    print(f"decoded midpoint: {decode(midpoint)}")
    first = fitness(midpoint)
    second = fitness(midpoint)
    print(f"CV-RMSE midpoint run 1={first:.6f} run 2={second:.6f}")
    assert np.isclose(first, second, rtol=0, atol=1e-9), (
        "fitness is not deterministic for the same solution: "
        f"{first!r} vs {second!r}"
    )

    rng = np.random.default_rng(0)
    for _ in range(3):
        candidate = rng.uniform(LB, UB)
        value = fitness(candidate)
        print(f"random candidate decoded={decode(candidate)} CV-RMSE={value:.4f}")
        assert value < PENALTY, "fitness raised and fell back to the penalty"

    start = time.perf_counter()
    fitness(midpoint)
    elapsed = time.perf_counter() - start
    print(f"single fitness evaluation: {elapsed:.2f}s")
    print("objective self-check passed")


if __name__ == "__main__":
    main()
