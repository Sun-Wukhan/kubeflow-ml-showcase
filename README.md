# Kubeflow ML Showcase: Telco Customer Churn

A complete, locally runnable churn prediction project built around the
Kubeflow ecosystem: Kubeflow Pipelines (kfp v2), Katib hyperparameter tuning,
MLflow experiment tracking, and KServe model serving with a canary rollout.

All metrics in this README come from an actual local run recorded in
`results/metrics.json`. See `BUILD_REPORT.md` for commands and verification.

## Problem and data

Predict which telecom customers will churn, so retention teams can act first.

- Dataset: IBM Telco Customer Churn, 7,043 rows, churn rate 26.54 percent.
- Exact source used: https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv
  (the IBM GitHub repository for this dataset; downloaded successfully on the
  first attempt, no mirror was needed).
- The dataset is not committed to git (see `.gitignore`); `src/train.py`
  downloads it on first run.

## Architecture

```
data source (IBM CSV)
  -> ingest / validate        (KFP component, schema and row-count checks)
  -> preprocess               (stratified split; imputation, scaling and
                               one-hot encoding live INSIDE the sklearn
                               Pipeline, fitted on training data only)
  -> train                    (LogisticRegression baseline vs LightGBM,
                               class-imbalance handling, MLflow tracking)
  -> evaluate                 (ROC-AUC, PR-AUC, F1, accuracy, confusion
                               matrix, 5-fold CV, calibration check)
  -> conditional deploy       (KFP Condition: deploy only if test ROC-AUC
                               meets the threshold, default 0.75)
  -> KServe InferenceService  (canary: 90 percent stable, 10 percent canary)
Katib Experiment YAML tunes LightGBM learning_rate, num_leaves, n_estimators.
A FastAPI app (app/main.py) serves the same model locally without a cluster.
```

## Method notes

- Split: stratified train/test split (80/20, seed 42). A time-based split is
  not applicable because the dataset has no timestamp column; stratification
  preserves the 26.54 percent churn rate in both parts.
- Leakage safety: all preprocessing is inside an sklearn `Pipeline`
  (`src/features.py`), so imputers, the scaler and the one-hot encoder are
  fitted on training folds only, including inside cross-validation.
- Class imbalance: `class_weight="balanced"` for LogisticRegression and
  `scale_pos_weight` (2.7686, computed from the training split) for LightGBM.
- Cross-validation: 5-fold stratified CV ROC-AUC on the training split.
- Calibration: 10-bin calibration curve plus Brier score on the test set
  (`results/calibration_curve.png`). The LightGBM probabilities run hot in
  the upper bins (predicted 0.94 vs observed 0.78 in the top bin), so treat
  raw probabilities as ranking scores, not literal churn rates, or recalibrate
  before using them for expected-value decisions.
- Explainability: permutation importance on the test set
  (`results/permutation_importance.png`). Top transformed features:
  InternetService = Fiber optic (0.0808 ROC-AUC drop) and tenure (0.0711).

## Results (actual run, test set n = 1,409)

| Model | ROC-AUC | PR-AUC | F1 | Accuracy | CV ROC-AUC (mean +/- std) |
|---|---|---|---|---|---|
| LogisticRegression (baseline) | 0.8413 | 0.6326 | 0.6136 | 0.7381 | 0.8459 +/- 0.0124 |
| LightGBM (main) | 0.8324 | 0.6410 | 0.6201 | 0.7608 | 0.8362 +/- 0.0093 |

Confusion matrices (rows: actual no-churn, churn; columns: predicted):

- Baseline: [[747, 288], [81, 293]]
- LightGBM: [[797, 238], [99, 275]]

Honest read: the baseline wins on ROC-AUC; LightGBM wins on PR-AUC, F1 and
accuracy. LightGBM is kept as the served model for its better precision-recall
behaviour on the minority class, and the gap is small. Brier score (LightGBM):
0.1595.

## Run locally without a cluster

```bash
python3 -m venv ~/workspace/ml-showcase-venv
source ~/workspace/ml-showcase-venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
python src/train.py            # downloads data, trains, writes results/
pytest -q                      # 6 tests
python pipeline/pipeline.py    # compiles pipeline/pipeline.yaml
uvicorn app.main:app --port 8123
```

Test the inference endpoint (verified locally against the trained model):

```bash
curl http://127.0.0.1:8123/health
# {"status":"ok","model_loaded":true}

curl -X POST http://127.0.0.1:8123/predict -H 'Content-Type: application/json' -d '{"gender":"Female","SeniorCitizen":0,"Partner":"Yes","Dependents":"No","tenure":1,"PhoneService":"No","MultipleLines":"No phone service","InternetService":"DSL","OnlineSecurity":"No","OnlineBackup":"Yes","DeviceProtection":"No","TechSupport":"No","StreamingTV":"No","StreamingMovies":"No","Contract":"Month-to-month","PaperlessBilling":"Yes","PaymentMethod":"Electronic check","MonthlyCharges":29.85,"TotalCharges":29.85}'
# {"churn_probability":0.8052,"churn_prediction":true}
```

## Run on Kubeflow

1. Compile: `python pipeline/pipeline.py` (produces `pipeline/pipeline.yaml`).
2. Upload `pipeline/pipeline.yaml` in the Kubeflow Pipelines UI or submit it
   with the kfp client against your cluster endpoint, then create a run.
3. Optional tuning: `kubectl apply -f kubeflow/katib/experiment.yaml`.
4. Serving: `kubectl apply -f kubeflow/kserve/inference-service.yaml`
   (90/10 canary split between the stable and canary revisions).

No cluster was used for this build; the pipeline was compiled and every
non-cluster step was executed and verified locally.

## Layout

- `src/features.py` - shared leakage-safe preprocessing
- `src/train.py` - training, evaluation, calibration, MLflow, plots
- `pipeline/pipeline.py` - KFP v2 pipeline; `pipeline/pipeline.yaml` - compiled output
- `kubeflow/katib/experiment.yaml` - Katib Experiment
- `kubeflow/kserve/inference-service.yaml` - KServe InferenceService (canary)
- `app/main.py` - FastAPI inference service
- `tests/test_pipeline.py` - unit tests for preprocessing and inference
- `results/metrics.json` - metrics from the verified run (model artefact is gitignored)
- `MODEL_CARD.md` - intended use, limitations, ethics notes
- `BUILD_REPORT.md` - exact commands, outputs, fallbacks and file inventory

## License

MIT. See `LICENSE`.
