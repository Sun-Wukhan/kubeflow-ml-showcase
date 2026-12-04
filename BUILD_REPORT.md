# Build Report

Status words: completed = ran and verified locally. Not run = not attempted.
Nothing was pushed to GitHub.

## Environment

- Python venv: ~/workspace/ml-showcase-venv (created for this build)
- Key versions from the venv: lightgbm 4.7.0, scikit-learn 1.9.1,
  pandas 3.1.2, numpy 2.5.5, mlflow 3.18.0, kfp 2.18.3, fastapi 0.165.1,
  pytest 9.2.0. CPU only, no GPU used.

## What ran

1. Data download: completed.
   Source: https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv
   Result: 7,044 lines including header (7,043 data rows). First attempt
   succeeded, so no mirror was needed.
2. Training: completed.
   Command: `cd src && ~/workspace/ml-showcase-venv/bin/python train.py`
   Output: results/metrics.json, results/model.joblib (gitignored),
   results/calibration_curve.png, results/permutation_importance.png,
   MLflow runs in a local SQLite store (mlflow.db, gitignored).
3. Unit tests: completed. `pytest -q` result: 6 passed.
   One test failed on the first run (one-hot expansion assertion on a
   low-variety synthetic sample); the test fixture was fixed to vary
   categorical values, then all 6 passed. The model code was not changed.
4. Pipeline compile: completed.
   Command: `~/workspace/ml-showcase-venv/bin/python pipeline/pipeline.py`
   Output: `compiled pipeline/pipeline.yaml` (about 15 KB). First attempt
   failed because a component with two outputs cannot use `.output`; fixed
   to reference the named output, then compilation succeeded. A
   DeprecationWarning for dsl.Condition (use dsl.If in future) is printed
   but does not affect the compiled YAML.
5. Inference test: completed.
   Command: uvicorn on port 8123, then curl.
   - GET /health returned {"status":"ok","model_loaded":true}
   - POST /predict for the sample month-to-month customer returned
     {"churn_probability":0.8051698156089304,"churn_prediction":true}
   - POST /predict for a 60-month two-year-contract customer returned
     {"churn_probability":0.020300667705799778,"churn_prediction":false}
   Server was stopped after the test.

## Real metrics (test set n = 1,409, from results/metrics.json)

| Model | ROC-AUC | PR-AUC | F1 | Accuracy | CV ROC-AUC mean | CV ROC-AUC std |
|---|---|---|---|---|---|---|
| logistic_regression | 0.841298 | 0.632578 | 0.613613 | 0.738112 | 0.845950 | 0.012379 |
| lightgbm | 0.832437 | 0.641015 | 0.620068 | 0.760823 | 0.836249 | 0.009320 |

- Confusion matrix, baseline: [[747, 288], [81, 293]]
- Confusion matrix, LightGBM: [[797, 238], [99, 275]]
- Brier score (LightGBM): 0.159460
- Churn rate: 0.265370. scale_pos_weight used for LightGBM: 2.768562.
- Top permutation feature: cat__InternetService_Fiber optic (0.080766),
  then num__tenure (0.071106).

## Failures and fallbacks

- MLflow file store: the first training run failed because MLflow 3.x puts
  the plain filesystem tracking backend in maintenance mode. Fixed by
  switching the tracking URI in src/train.py to a local SQLite backend
  (sqlite:///mlflow.db). Training then completed.
- LightGBM: installed and used successfully (4.7.0). The XGBoost /
  HistGradientBoosting fallback in src/train.py was not needed.
- KFP compile: one fix needed (named output reference), documented above.
- Tests: one fixture fix needed, documented above.
- Data mirror: not needed.

## Not run

- No Kubeflow cluster run, no Katib trials, no KServe deployment: no cluster
  is available on this machine. The pipeline YAML compiles, and the Katib
  and KServe YAMLs are provided for cluster use.
- GitHub Actions CI: the workflow file is provided; it was not executed on
  GitHub (nothing was pushed).

## File inventory

- README.md, MODEL_CARD.md, BUILD_REPORT.md, LICENSE, .gitignore
- requirements.txt, requirements-dev.txt
- src/features.py, src/train.py
- app/main.py
- pipeline/pipeline.py, pipeline/pipeline.yaml (compiled)
- kubeflow/katib/experiment.yaml
- kubeflow/kserve/inference-service.yaml
- tests/test_pipeline.py
- results/metrics.json, results/calibration_curve.png,
  results/permutation_importance.png (model.joblib is gitignored)
- .github/workflows/ci.yaml
- data/ is gitignored except .gitkeep
