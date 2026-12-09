import pytest
import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from src import train as train_module
from src.config import (
    BINARY_COLS,
    CATEGORICAL_COLS,
    FEATURE_COLS,
    NUMERIC_COLS,
    TARGET,
)
from src.model import build_model
from src.preprocessing import (
    build_preprocessor,
    feature_engineering,
    split_data,
)
from src.train import evaluate_predictions, find_best_threshold
 
 
@pytest.fixture(scope="module")
def raw_df() -> pd.DataFrame:
    """Synthetic data with the same schema as customer_churn.csv."""
    rng = np.random.default_rng(42)
    n = 1000
    df = pd.DataFrame(
        {
            "Tenure": rng.integers(0, 60, n).astype(float),
            "WarehouseToHome": rng.integers(5, 40, n).astype(float),
            "NumberOfDeviceRegistered": rng.integers(1, 7, n),
            "SatisfactionScore": rng.integers(1, 6, n),
            "NumberOfAddress": rng.integers(1, 10, n),
            "DaySinceLastOrder": rng.integers(0, 30, n).astype(float),
            "CashbackAmount": rng.uniform(100, 300, n).round(2),
            "PreferedOrderCat": rng.choice(
                ["Fashion", "Grocery", "Laptop & Accessory", "Mobile Phone", "Others"], n
            ),
            "MaritalStatus": rng.choice(["Single", "Married", "Divorced"], n),
            "Complain": rng.integers(0, 2, n),
        }
    )
    # Make churn depend on features so the model has some signal.
    logit = -2.0 + 0.9 * df["Complain"] - 0.04 * df["Tenure"] + 0.3 * (df["SatisfactionScore"] - 3)
    df[TARGET] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return df


def test_feature_engineering(raw_df):
    base = raw_df.copy()
    base.loc[base.index[:5], "PreferedOrderCat"] = "Mobile"

    # add 10 exact duplicate rows (including some of the "Mobile" rows)
    df = pd.concat([base, base.iloc[:10]], ignore_index=True)
    before = df.copy()

    out = feature_engineering(df)

    # renames "Mobile" -> "Mobile Phone"
    assert "Mobile" not in set(out["PreferedOrderCat"])
    assert "Mobile Phone" in set(out["PreferedOrderCat"])

    # drops duplicates and resets the index
    assert out.duplicated().sum() == 0
    assert len(out) < len(df)
    assert (out.index == np.arange(len(out))).all()

    # does not mutate the input
    pd.testing.assert_frame_equal(df, before)


def test_split_data(raw_df):
    s = split_data(raw_df)
    n = len(raw_df)

    # sizes: 70 / 15 / 15, and nothing lost
    assert len(s.X_train) == pytest.approx(0.70 * n, abs=2)
    assert len(s.X_val) == pytest.approx(0.15 * n, abs=2)
    assert len(s.X_test) == pytest.approx(0.15 * n, abs=2)
    assert len(s.X_train) + len(s.X_val) + len(s.X_test) == n

    # target is not in the features
    for X in (s.X_train, s.X_val, s.X_test):
        assert TARGET not in X.columns

    # no overlap between splits
    train_idx, val_idx, test_idx = set(s.X_train.index), set(s.X_val.index), set(s.X_test.index)
    assert not train_idx & val_idx
    assert not train_idx & test_idx
    assert not val_idx & test_idx

    # stratified: churn rate is preserved in every split
    overall = raw_df[TARGET].mean()
    for y in (s.y_train, s.y_val, s.y_test):
        assert y.mean() == pytest.approx(overall, abs=0.02)

    # deterministic: same input gives the same split
    again = split_data(raw_df)
    pd.testing.assert_index_equal(s.X_test.index, again.X_test.index)


def test_preprocessor(raw_df):
    X = raw_df.drop(columns=[TARGET]).copy()
    X.loc[X.index[:50], "Tenure"] = np.nan
    X.loc[X.index[:50], "DaySinceLastOrder"] = np.nan
    X.loc[X.index[10:30], "MaritalStatus"] = np.nan

    pre = build_preprocessor()
    out = pre.fit_transform(X)

    # output is a clean DataFrame, even with missing input
    assert isinstance(out, pd.DataFrame)
    assert out.isna().sum().sum() == 0
    assert len(out) == len(X)

    # every feature group is present in the output
    for col in NUMERIC_COLS + BINARY_COLS + CATEGORICAL_COLS:
        assert any(col in c for c in out.columns)


def test_threshold_and_metrics():
    # find_best_threshold on separable data
    y = pd.Series([0, 0, 0, 0, 1, 1, 1, 1])
    probs = np.array([0.05, 0.1, 0.2, 0.3, 0.7, 0.8, 0.9, 0.95])
    t = find_best_threshold(y, probs)
    assert 0.3 < t <= 0.7

    # evaluate_predictions on known values
    y = pd.Series([0, 0, 1, 1])
    probs = np.array([0.1, 0.6, 0.4, 0.9])
    m = evaluate_predictions(y, probs, threshold=0.5)
    assert m["confusion_matrix"] == {"tn": 1, "fp": 1, "fn": 1, "tp": 1}
    assert m["precision"] == 0.5
    assert m["recall"] == 0.5
    assert m["f1"] == 0.5
    assert {"pr_auc", "roc_auc"} <= set(m)


def test_pipeline(raw_df):
    s = split_data(feature_engineering(raw_df))
    pipe = Pipeline([("preprocessor", build_preprocessor()), ("model", build_model())])
    pipe.fit(s.X_train, s.y_train)

    # probabilities are valid
    probs = pipe.predict_proba(s.X_test)[:, 1]
    assert probs.shape == (len(s.X_test),)
    assert ((probs >= 0) & (probs <= 1)).all()

    # better than random on the test split
    m = evaluate_predictions(s.y_test, probs, 0.5)
    assert m["roc_auc"] > 0.6

    # single row with missing values still works
    row = s.X_test.iloc[[0]].copy()
    row["Tenure"] = np.nan
    row["DaySinceLastOrder"] = np.nan
    p = pipe.predict_proba(row)[0, 1]
    assert 0 <= p <= 1

    # column order does not matter
    X = s.X_test.iloc[:20]
    shuffled = X[list(reversed(X.columns))]
    np.testing.assert_allclose(pipe.predict_proba(X), pipe.predict_proba(shuffled))


def test_train_end_to_end(raw_df, tmp_path, monkeypatch):
    csv = tmp_path / "customer_churn.csv"
    raw_df.to_csv(csv, index=False)
    artifacts = tmp_path / "artifacts"
    monkeypatch.setattr(train_module, "RAW_DATA", csv)
    monkeypatch.setattr(train_module, "ARTIFACTS_DIR", artifacts)

    metrics = train_module.train()

    assert (artifacts / "model.joblib").exists()
    assert (artifacts / "metrics.json").exists()
    assert metrics["feature_cols"] == FEATURE_COLS
    assert 0 < metrics["best_threshold"] < 1
    for split in ("train", "val", "test"):
        assert 0 <= metrics[split]["pr_auc"] <= 1

    artifact = joblib.load(artifacts / "model.joblib")
    assert set(artifact) == {"pipeline", "threshold"}