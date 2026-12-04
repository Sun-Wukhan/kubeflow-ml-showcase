# Model Card: Telco Churn Predictor

## Model details

- Task: binary classification, probability that a telecom customer churns.
- Served model: LightGBM (scikit-learn Pipeline with median/most-frequent
  imputation and one-hot encoding) trained by `src/train.py`.
- Baseline compared: LogisticRegression in the same Pipeline pattern.
- Training data: IBM Telco Customer Churn, 7,043 rows, 5,634 train / 1,409
  test after a stratified 80/20 split (seed 42). Churn rate 26.54 percent.
- Version: local showcase build, December 2026. Not deployed to production.

## Intended use

- Prioritising retention outreach: rank customers by churn risk and review
  the top segment manually.
- Teaching and portfolio demonstration of a Kubeflow-style ML workflow.

## Out of scope

- Automated account actions (price changes, contract changes, service
  denial) based on the score alone.
- Use on populations unlike the source data (other countries, enterprise
  accounts, prepaid-only products) without revalidation.

## Performance (test set, actual run in results/metrics.json)

- LightGBM: ROC-AUC 0.8324, PR-AUC 0.6410, F1 0.6201, accuracy 0.7608.
- LogisticRegression baseline: ROC-AUC 0.8413, PR-AUC 0.6326, F1 0.6136,
  accuracy 0.7381. The baseline has the better ROC-AUC; see README.
- Calibration: probabilities are imperfectly calibrated in the upper bins
  (Brier score 0.1595). Use for ranking, not as literal probabilities,
  unless recalibrated (for example with isotonic or Platt scaling).

## Limitations

- Single static snapshot from one provider; no temporal validation is
  possible because the dataset has no timestamps, so drift behaviour is
  unknown.
- Features are account attributes only; no usage, support-ticket or network
  quality signals, which likely caps achievable performance.
- `gender` and `SeniorCitizen` are model inputs. Their permutation importance
  is low but non-zero; check fairness impact before any real deployment and
  consider dropping protected attributes.
- Threshold 0.5 is a default, not a business decision; the right threshold
  depends on retention offer cost versus customer value.

## Ethical considerations

- Churn scores should trigger help (offers, support), not penalties.
- Customers should not be profiled for differential pricing from this score
  without legal and fairness review.
