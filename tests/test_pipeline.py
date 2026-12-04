import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from features import (  # noqa: E402
    CATEGORICAL, FEATURES, NUMERIC, build_preprocessor, clean_dataframe,
    encode_target, make_sample_input,
)


def sample_df(n=20):
    rows = []
    contracts = ["Month-to-month", "One year", "Two year"]
    internet = ["DSL", "Fiber optic", "No"]
    for i in range(n):
        row = make_sample_input()
        row["Contract"] = contracts[i % 3]
        row["InternetService"] = internet[i % 3]
        row["gender"] = "Male" if i % 2 else "Female"
        row["TotalCharges"] = " " if i == 0 else row["TotalCharges"] * (i + 1)
        row["Churn"] = "Yes" if i % 4 == 0 else "No"
        rows.append(row)
    return pd.DataFrame(rows)


def test_clean_coerces_total_charges():
    df = clean_dataframe(sample_df())
    assert df["TotalCharges"].dtype.kind == "f"
    assert np.isnan(df["TotalCharges"].iloc[0])


def test_encode_target():
    y = encode_target(sample_df())
    assert set(y.unique()) == {0, 1}


def test_preprocessor_output_shape_and_no_nan():
    df = clean_dataframe(sample_df())
    out = build_preprocessor().fit_transform(df[FEATURES])
    assert out.shape[0] == len(df)
    assert out.shape[1] > len(FEATURES)  # one-hot expansion
    assert not np.isnan(np.asarray(out, dtype=float)).any()


def test_preprocessor_handles_unknown_category():
    df = clean_dataframe(sample_df())
    prep = build_preprocessor().fit(df[FEATURES])
    row = make_sample_input()
    row["Contract"] = "SomeFutureContract"
    out = prep.transform(pd.DataFrame([row])[FEATURES])
    assert out.shape[0] == 1


def test_feature_lists_cover_sample():
    assert set(make_sample_input().keys()) == set(FEATURES)
    assert set(NUMERIC + CATEGORICAL) == set(FEATURES)


def test_inference_with_trained_model_if_present():
    model_path = Path(__file__).resolve().parents[1] / "results" / "model.joblib"
    if not model_path.exists():
        return  # training artefact is gitignored; unit tests must not depend on it
    import joblib
    model = joblib.load(model_path)
    df = pd.DataFrame([make_sample_input()])[FEATURES]
    proba = model.predict_proba(df)[0, 1]
    assert 0.0 <= proba <= 1.0
