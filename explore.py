import pandas as pd
df = pd.read_csv("data/raw/clients.csv")
print("lignes :", len(df))
print("client_id en double :", df.client_id.duplicated().sum())
print(df.isna().sum())
print("data_go_mois négatifs :", (df.data_go_mois < 0).sum())
print("taux de churn :", df.churn.mean())
