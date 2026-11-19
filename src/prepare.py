import pandas as pd
from pathlib import Path
from src.pipeline import nettoyer

Path("data/processed").mkdir(parents=True, exist_ok=True)
df = pd.read_csv("data/raw/clients.csv")
nettoyer(df).to_csv("data/processed/clients_clean.csv", index=False)
print("clients_clean.csv écrit")
