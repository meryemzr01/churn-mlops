import mlflow
import mlflow.sklearn
import pandas as pd

from train import CIBLE, DATA, ID_COL, TRACKING_URI

mlflow.set_tracking_uri(TRACKING_URI)
model = mlflow.sklearn.load_model("models:/churn-model@champion")

df = pd.read_csv(DATA)
clients = df.sample(3, random_state=0)
X = clients.drop(columns=[CIBLE, ID_COL])
clients["proba_churn"] = model.predict_proba(X)[:, 1]
print(clients[[ID_COL, "proba_churn", CIBLE]])
