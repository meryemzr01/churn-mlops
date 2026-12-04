import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from airflow.exceptions import AirflowFailException
try:
    from airflow.sdk import dag, task          # Airflow 3
except ImportError:
    from airflow.decorators import dag, task   # Airflow 2.x

CONFIGS = [
    {"model": "logreg", "C": 0.1},
    {"model": "logreg", "C": 1.0},
    {"model": "rf", "n_estimators": 200, "max_depth": 6},
    {"model": "rf", "n_estimators": 300, "max_depth": None},
]
SEUIL_AUC = 0.75


@dag(dag_id="mlops_entrainement", schedule=None,
     start_date=datetime(2026, 11, 1), catchup=False, tags=["mlops"])
def mlops_entrainement():

    @task
    def verifier_donnees():
        import pandas as pd
        from train import DATA, CIBLE
        df = pd.read_csv(DATA)
        if df.empty or CIBLE not in df.columns:
            raise AirflowFailException("Données invalides")
        return len(df)

    @task(retries=2)
    def entrainer_modele(config: dict):
        from train import entrainer
        return entrainer(**config)

    @task
    def verifier_qualite(resultats):
        meilleure = max(r["auc"] for r in resultats)
        if meilleure < SEUIL_AUC:
            raise AirflowFailException(f"AUC {meilleure:.3f} < {SEUIL_AUC}")
        return meilleure

    @task
    def promouvoir(_):
        from promote import promouvoir_meilleur
        return promouvoir_meilleur()

    @task
    def exporter(_):
        from promote import exporter_champion
        exporter_champion()

    n = verifier_donnees()
    runs = entrainer_modele.expand(config=CONFIGS)
    n >> runs
    exporter(promouvoir(verifier_qualite(runs)))


mlops_entrainement()
