import json
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
) 
from sklearn.pipeline import Pipeline

from src.config import RAW_DATA, FEATURE_COLS, ARTIFACTS_DIR, COST_FALSE_NEGATIVE, COST_FALSE_POSITIVE
from src.preprocessing import split_data, build_preprocessor, feature_engineering
from src.model import build_model


def find_best_threshold(y_true: pd.Series, probs: np.ndarray) -> float:
    y = np.asarray(y_true).astype(bool)
    candidates = np.unique(probs)
    preds = probs[None, :] >= candidates[:, None]
    fn = (~preds & y).sum(axis=1)
    fp = (preds & ~y).sum(axis=1)
    cost = fn * COST_FALSE_NEGATIVE + fp * COST_FALSE_POSITIVE
    return float(candidates[int(np.argmin(cost))])


def evaluate_predictions(y_true: pd.Series, probs: np.ndarray, threshold: float) -> dict:
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
    return {
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def plot_learning_curve(model, output_path) -> None:
    results = model.evals_result()
    train_loss = results["validation_0"]["logloss"]
    val_loss = results["validation_1"]["logloss"]
    epochs = range(1, len(train_loss) + 1)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, train_loss, label="Train log-loss")
    ax.plot(epochs, val_loss, label="Validation log-loss")
    ax.set_xlabel("Boosting Round")
    ax.set_ylabel("Log-loss")
    ax.set_title("Learning Curve (XGBClassifier)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def train() -> dict:
    df = pd.read_csv(RAW_DATA)
    df = feature_engineering(df)
    X_train, y_train, X_val, y_val, X_test, y_test = split_data(df)

    preprocessor = build_preprocessor()
    X_train_t = preprocessor.fit_transform(X_train)
    X_val_t = preprocessor.transform(X_val)

    model = build_model()
    model.fit(
        X_train_t,
        y_train,
        eval_set=[(X_train_t, y_train), (X_val_t, y_val)],
        verbose=False,
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )

    train_probs = pipeline.predict_proba(X_train)[:, 1]
    val_probs = pipeline.predict_proba(X_val)[:, 1]
    test_probs = pipeline.predict_proba(X_test)[:, 1]

    best_threshold = find_best_threshold(y_val, val_probs)

    metrics = {
            "model": "XGBClassifier",
            "best_threshold": round(best_threshold, 4),
            "feature_cols": FEATURE_COLS,
            "train": evaluate_predictions(y_train, train_probs, best_threshold),
            "val": evaluate_predictions(y_val, val_probs, best_threshold),
            "test": evaluate_predictions(y_test, test_probs, best_threshold),
    }
    
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": pipeline, "threshold": best_threshold}, ARTIFACTS_DIR / "model.joblib")
    (ARTIFACTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    plot_learning_curve(model, ARTIFACTS_DIR / "learning_curve.png")
     
    print(f"Best threshold: {best_threshold:.4f}")
    for split in ("train", "val", "test"):
        m = metrics[split]
        print(
            f"{split:>5} | PR-AUC: {m['pr_auc']:.4f} | ROC-AUC: {m['roc_auc']:.4f} "
            f"| Precision: {m['precision']:.4f} | Recall: {m['recall']:.4f} | F1: {m['f1']:.4f}"
        )
    print(f"Saved artifacts to: {ARTIFACTS_DIR}")
    return metrics


if __name__ == "__main__":
    train()
