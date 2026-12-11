"""Load the energy dataset, split it, and apply leakage-safe median imputation."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "raw" / "building_energy.csv"
TARGET = "energy_kwh"
TEST_SIZE = 0.2
RANDOM_STATE = 42


def load_raw(path=RAW_CSV):
    """Load the raw dataset from CSV."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Run `python src/generate_data.py` first."
        )
    return pd.read_csv(path)


def split_features_target(df):
    """Split a dataframe into the feature matrix and the target vector."""
    X = df.drop(columns=[TARGET])
    y = df[TARGET].to_numpy(dtype=float)
    return X, y


def prepare_data(path=RAW_CSV, test_size=TEST_SIZE, random_state=RANDOM_STATE):
    """Return X_tr, X_te, y_tr, y_te and feature names.

    The 80/20 split uses a fixed random_state. The median imputer is fitted on
    the training split only and then applied to both splits.
    """
    df = load_raw(path)
    X, y = split_features_target(df)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    imputer = SimpleImputer(strategy="median")
    X_tr = imputer.fit_transform(X_tr)
    X_te = imputer.transform(X_te)
    return X_tr, X_te, y_tr, y_te, list(X.columns)


def main():
    df = load_raw()
    print(f"rows={len(df)} columns={len(df.columns)}")
    print("missing per column:")
    print(df.isna().sum()[df.isna().sum() > 0].to_string())

    X_tr, X_te, y_tr, y_te, features = prepare_data()
    print(f"features={len(features)}")
    print(f"train shape={X_tr.shape} test shape={X_te.shape}")
    print(f"target train mean={y_tr.mean():.3f} test mean={y_te.mean():.3f}")

    assert X_tr.shape == (2400, 13), X_tr.shape
    assert X_te.shape == (600, 13), X_te.shape
    assert not np.isnan(X_tr).any(), "NaNs remain in the training split"
    assert not np.isnan(X_te).any(), "NaNs remain in the test split"

    X, y = split_features_target(df)
    X_tr_df, _, _, _ = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    train_medians = X_tr_df.median().to_numpy()
    full_medians = X.median().to_numpy()
    imputer = SimpleImputer(strategy="median").fit(X_tr_df)
    assert np.allclose(imputer.statistics_, train_medians)
    if not np.allclose(train_medians, full_medians):
        assert not np.allclose(imputer.statistics_, full_medians)
        print("imputer statistics match the training split (not the full data)")
    else:
        print("imputer statistics match the training split")

    print("preprocess self-check passed")


if __name__ == "__main__":
    main()
