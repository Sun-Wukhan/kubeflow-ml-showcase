"""Train baseline vs LightGBM churn models, evaluate, calibrate check, explain.

Every metric written to results/metrics.json comes from this actual run.
Data source: https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv
"""
import json
import urllib.request
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

from features import (
    FEATURES, TARGET, build_preprocessor, clean_dataframe, encode_target,
)

DATA_URL = ("https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
            "master/data/Telco-Customer-Churn.csv")
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "Telco-Customer-Churn.csv"
RESULTS = ROOT / "results"
MODEL_PATH = ROOT / "results" / "model.joblib"


def load_data() -> pd.DataFrame:
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not DATA_PATH.exists():
        urllib.request.urlretrieve(DATA_URL, DATA_PATH)
    return clean_dataframe(pd.read_csv(DATA_PATH))


def evaluate(y_true, y_pred, y_proba):
    return {
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "pr_auc": float(average_precision_score(y_true, y_proba)),
        "f1": float(f1_score(y_true, y_pred)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    df = load_data()
    assert df.shape[0] > 1000 and TARGET in df.columns
    X, y = df[FEATURES], encode_target(df)
    # Stratified split: the dataset has no timestamp column, so a time-based
    # split is not applicable. Stratification preserves the churn rate.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    pos = int(y_train.sum()); neg = int((y_train == 0).sum())
    scale_pos_weight = neg / pos

    baseline = Pipeline([
        ("prep", build_preprocessor(scale_numeric=True)),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])
    try:
        from lightgbm import LGBMClassifier
        main_clf = LGBMClassifier(
            n_estimators=300, learning_rate=0.05, num_leaves=31,
            scale_pos_weight=scale_pos_weight, random_state=42, verbose=-1)
        main_name = "lightgbm"
    except Exception as exc:  # pragma: no cover - documented fallback
        from sklearn.ensemble import HistGradientBoostingClassifier
        main_clf = HistGradientBoostingClassifier(random_state=42)
        main_name = f"hist_gradient_boosting_fallback ({exc})"
    main_model = Pipeline([
        ("prep", build_preprocessor(scale_numeric=False)),
        ("clf", main_clf),
    ])

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = {"data_source": DATA_URL, "rows": int(df.shape[0]),
               "churn_rate": float(y.mean()), "test_size": int(len(y_test)),
               "train_size": int(len(y_train)), "main_model": main_name,
               "scale_pos_weight": float(scale_pos_weight), "models": {}}

    # Local SQLite backend (MLflow 3.x puts the plain file store in maintenance mode)
    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
    mlflow.set_experiment("telco-churn")
    for name, model in [("logistic_regression", baseline), (main_name.split()[0], main_model)]:
        with mlflow.start_run(run_name=name):
            cv_auc = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc")
            model.fit(X_train, y_train)
            proba = model.predict_proba(X_test)[:, 1]
            pred = (proba >= 0.5).astype(int)
            metrics = evaluate(y_test, pred, proba)
            metrics["cv_roc_auc_mean"] = float(cv_auc.mean())
            metrics["cv_roc_auc_std"] = float(cv_auc.std())
            results["models"][name] = metrics
            mlflow.log_params({"model": name})
            mlflow.log_metrics({k: v for k, v in metrics.items()
                                if isinstance(v, float)})

    # Calibration check on the main model: mean predicted vs observed by decile-ish bins
    proba = main_model.predict_proba(X_test)[:, 1]
    frac_pos, mean_pred = calibration_curve(y_test, proba, n_bins=10)
    results["calibration"] = {
        "mean_predicted": [float(v) for v in mean_pred],
        "fraction_positive": [float(v) for v in frac_pos],
        "brier_score": float(np.mean((proba - y_test.to_numpy()) ** 2)),
    }
    plt.figure(figsize=(6, 5))
    plt.plot(mean_pred, frac_pos, marker="o", label="main model")
    plt.plot([0, 1], [0, 1], linestyle="--", label="perfect")
    plt.xlabel("Mean predicted probability"); plt.ylabel("Fraction positive")
    plt.title("Calibration curve (test set)"); plt.legend(); plt.tight_layout()
    plt.savefig(RESULTS / "calibration_curve.png", dpi=120); plt.close()

    # Permutation importance on the preprocessed feature space
    perm = permutation_importance(main_model, X_test, y_test, n_repeats=5,
                                  random_state=42, scoring="roc_auc")
    # Aggregate one-hot columns back to source features is complex; report the
    # top transformed features honestly by transformed name.
    transformed_names = main_model.named_steps["prep"].get_feature_names_out()
    order = np.argsort(perm.importances_mean)[::-1][:15]
    plt.figure(figsize=(8, 6))
    plt.barh([transformed_names[i] for i in order][::-1],
             perm.importances_mean[order][::-1])
    plt.xlabel("Permutation importance (ROC-AUC drop)")
    plt.title("Top 15 transformed features - permutation importance")
    plt.tight_layout()
    plt.savefig(RESULTS / "permutation_importance.png", dpi=120); plt.close()
    results["top_permutation_features"] = [
        {"feature": str(transformed_names[i]),
         "importance": float(perm.importances_mean[i])} for i in order]

    joblib.dump(main_model, MODEL_PATH)
    (RESULTS / "metrics.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
