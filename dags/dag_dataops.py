import sys
from datetime import datetime, timedelta
from pathlib import Path
from airflow.sdk import dag, task

PROJET = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJET))
RAW = PROJET / "data/raw/clients.csv"
TMP = PROJET / "data/tmp"
PROCESSED = PROJET / "data/processed"

@dag(
    dag_id="dataops_preparation",
    schedule="@daily",
    start_date=datetime(2026, 1, 1),
    catchup=False,
    default_args={"retries": 2, "retry_delay": timedelta(seconds=10)},
)
def dataops_preparation():

    @task
    def extraire() -> str:
        import pandas as pd
        TMP.mkdir(parents=True, exist_ok=True)
        chemin = TMP / "brut.csv"
        pd.read_csv(RAW).to_csv(chemin, index=False)
        return str(chemin)

    @task
    def nettoyer_donnees(chemin_brut: str) -> str:
        import pandas as pd
        from src.pipeline import nettoyer
        chemin = TMP / "propre.csv"
        nettoyer(pd.read_csv(chemin_brut)).to_csv(chemin, index=False)
        return str(chemin)

    @task
    def valider_donnees(chemin_propre: str) -> str:
        import pandas as pd
        from src.schema import schema
        schema.validate(pd.read_csv(chemin_propre), lazy=True)
        return chemin_propre

    @task
    def publier(chemin_valide: str) -> str:
        import shutil
        PROCESSED.mkdir(parents=True, exist_ok=True)
        dest = PROCESSED / "clients_clean.csv"
        shutil.copy(chemin_valide, dest)
        return str(dest)

    publier(valider_donnees(nettoyer_donnees(extraire())))

dataops_preparation()
