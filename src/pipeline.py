import numpy as np
import pandas as pd
from pathlib import Path

RAW = Path("data/raw/clients.csv")

def nettoyer(df: pd.DataFrame) -> pd.DataFrame:
    out = df.drop_duplicates().copy()
    for c in ["charges_mensuelles", "data_go_mois"]:
        out.loc[out[c] < 0, c] = np.nan           # négatifs -> manquants
        out[c] = out[c].fillna(out[c].median())   # imputation par la médiane
    return out.reset_index(drop=True)
