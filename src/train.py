import sys
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed" / "clients_clean.csv"
TRACKING_URI = f"sqlite:///{ROOT / 'mlflow.db'}"
EXPERIENCE = "churn-telecom"
MODEL_NAME = "churn-model"
CIBLE = "churn"
ID_COL = "client_id"


def entrainer(data=None, model="logreg", C=1.0, n_estimators=200, max_depth=None):
    data = str(data or DATA)
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIENCE)

    df = pd.read_csv(data)
    y = df[CIBLE]
    X = df.drop(columns=[CIBLE, ID_COL])

    num = X.select_dtypes("number").columns.tolist()
    cat = X.select_dtypes(exclude="number").columns.tolist()
    prep = ColumnTransformer([
        ("num", StandardScaler(), num),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
    ])

    if model == "logreg":
        clf = LogisticRegression(C=C, max_iter=1000)
        params = {"model": "logreg", "C": C}
    else:
        clf = RandomForestClassifier(
            n_estimators=n_estimators, max_depth=max_depth,
            random_state=42, n_jobs=-1)
        params = {"model": "rf", "n_estimators": n_estimators,
                  "max_depth": str(max_depth)}

    pipe = Pipeline([("prep", prep), ("clf", clf)])
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)

    with mlflow.start_run(run_name=model) as run:
        mlflow.log_params({**params, "data": data, "seed": 42, "test_size": 0.2})
        pipe.fit(X_tr, y_tr)

        proba = pipe.predict_proba(X_te)[:, 1]
        pred = pipe.predict(X_te)
        auc = roc_auc_score(y_te, proba)
        mlflow.log_metrics({
            "auc": auc,
            "auc_train": roc_auc_score(y_tr, pipe.predict_proba(X_tr)[:, 1]),
            "f1": f1_score(y_te, pred),
            "accuracy": accuracy_score(y_te, pred),
        })

        signature = infer_signature(X_te, proba)
        kw = dict(signature=signature, input_example=X_te.head(3),
                  registered_model_name=MODEL_NAME,
                  skops_trusted_types=["sklearn.tree._tree.Tree"])
        try:
            mlflow.sklearn.log_model(pipe, name="model", **kw)            # MLflow 3.x
        except TypeError:
            mlflow.sklearn.log_model(pipe, artifact_path="model", **kw)   # MLflow 2.x
        print(f"run_id={run.info.run_id}  AUC={auc:.4f}")
        return {"run_id": run.info.run_id, "auc": float(auc)}


if __name__ == "__main__":
    m = sys.argv[1] if len(sys.argv) > 1 else "logreg"
    if m == "logreg":
        entrainer(model="logreg", C=float(sys.argv[2]) if len(sys.argv) > 2 else 1.0)
    else:
        d = None if len(sys.argv) <= 3 or sys.argv[3] == "None" else int(sys.argv[3])
        entrainer(model="rf", n_estimators=int(sys.argv[2]), max_depth=d)
