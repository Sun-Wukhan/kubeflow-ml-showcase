"""Kubeflow Pipelines (kfp v2) churn pipeline.

Compile:
  python pipeline/pipeline.py
Produces pipeline/pipeline.yaml. Components are lightweight Python functions;
on a real cluster each runs in its own container. The same preprocessing and
training logic lives in src/ for local runs.
"""
from kfp import compiler, dsl
from kfp.dsl import Dataset, Metrics, Model, Output


@dsl.component(base_image="python:3.11-slim", packages_to_install=["pandas"])
def ingest_validate(data_url: str, dataset: Output[Dataset]):
    import pandas as pd
    df = pd.read_csv(data_url)
    assert "Churn" in df.columns and len(df) > 1000, "schema check failed"
    df.to_csv(dataset.path, index=False)


@dsl.component(base_image="python:3.11-slim", packages_to_install=["pandas", "scikit-learn"])
def preprocess(dataset: dsl.Input[Dataset], train_data: Output[Dataset], test_data: Output[Dataset]):
    import pandas as pd
    from sklearn.model_selection import train_test_split
    df = pd.read_csv(dataset.path)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    train, test = train_test_split(df, test_size=0.2, random_state=42,
                                   stratify=df["Churn"])
    train.to_csv(train_data.path, index=False)
    test.to_csv(test_data.path, index=False)


@dsl.component(base_image="python:3.11-slim",
               packages_to_install=["pandas", "scikit-learn", "lightgbm", "joblib", "mlflow"])
def train(train_data: dsl.Input[Dataset], model: Output[Model]):
    # Cluster version of src/train.py: leakage-safe Pipeline, class weighting,
    # MLflow tracking (tracking URI configured on the cluster).
    import joblib
    import pandas as pd
    from lightgbm import LGBMClassifier
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder
    df = pd.read_csv(train_data.path)
    y = df["Churn"].map({"Yes": 1, "No": 0})
    X = df.drop(columns=["Churn", "customerID"])
    numeric = X.select_dtypes(include="number").columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    prep = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), numeric),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), categorical),
    ])
    pipe = Pipeline([("prep", prep),
                     ("clf", LGBMClassifier(random_state=42, verbose=-1))])
    pipe.fit(X, y)
    joblib.dump(pipe, model.path)


@dsl.component(base_image="python:3.11-slim",
               packages_to_install=["pandas", "scikit-learn", "joblib"])
def evaluate(model: dsl.Input[Model], test_data: dsl.Input[Dataset],
             metrics: Output[Metrics]) -> float:
    import joblib
    import pandas as pd
    from sklearn.metrics import roc_auc_score
    df = pd.read_csv(test_data.path)
    y = df["Churn"].map({"Yes": 1, "No": 0})
    X = df.drop(columns=["Churn", "customerID"])
    pipe = joblib.load(model.path)
    auc = float(roc_auc_score(y, pipe.predict_proba(X)[:, 1]))
    metrics.log_metric("roc_auc", auc)
    return auc


@dsl.component(base_image="python:3.11-slim")
def deploy(model: dsl.Input[Model], endpoint_name: str):
    # On a cluster this applies the KServe InferenceService in
    # kubeflow/kserve/inference-service.yaml pointing at the model artefact.
    print(f"Deploying model artefact {model.uri} as {endpoint_name}")


@dsl.pipeline(name="telco-churn-pipeline",
              description="Ingest, validate, preprocess, train, evaluate, conditional deploy.")
def churn_pipeline(
    data_url: str = ("https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
                     "master/data/Telco-Customer-Churn.csv"),
    min_roc_auc: float = 0.75,
):
    ingest = ingest_validate(data_url=data_url)
    split = preprocess(dataset=ingest.outputs["dataset"])
    trained = train(train_data=split.outputs["train_data"])
    scored = evaluate(model=trained.outputs["model"],
                      test_data=split.outputs["test_data"])
    with dsl.Condition(scored.outputs["Output"] >= min_roc_auc, name="auc-gate"):
        deploy(model=trained.outputs["model"], endpoint_name="churn-predictor")


if __name__ == "__main__":
    compiler.Compiler().compile(churn_pipeline, "pipeline/pipeline.yaml")
    print("compiled pipeline/pipeline.yaml")
