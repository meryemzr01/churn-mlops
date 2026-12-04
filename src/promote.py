from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient

from train import MODEL_NAME, ROOT, TRACKING_URI

ALIAS = "champion"


def promouvoir_meilleur():
    mlflow.set_tracking_uri(TRACKING_URI)
    c = MlflowClient()
    versions = c.search_model_versions(f"name='{MODEL_NAME}'")
    scores = {v.version: c.get_run(v.run_id).data.metrics["auc"] for v in versions}
    best = max(scores, key=lambda v: (scores[v], int(v)))
    c.set_registered_model_alias(MODEL_NAME, ALIAS, best)
    print(f"champion = version {best} (AUC={scores[best]:.4f})")
    return best


def exporter_champion(version):
    mlflow.set_tracking_uri(TRACKING_URI)
    model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@{ALIAS}")
    out = Path(ROOT) / "model" / "model.joblib"
    out.parent.mkdir(exist_ok=True)
    joblib.dump(model, out)
    (out.parent / "VERSION").write_text(str(version))
    print(f"exporté : {out} (version {version})")


if __name__ == "__main__":
    best = promouvoir_meilleur()
    exporter_champion(best)