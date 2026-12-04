import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

MODEL_PATH = Path(os.getenv("MODEL_PATH", "model/model.joblib"))
VERSION_FILE = MODEL_PATH.parent / "VERSION"
state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["model"] = joblib.load(MODEL_PATH)
    state["version"] = (VERSION_FILE.read_text().strip()
                        if VERSION_FILE.exists() else "inconnue")
    yield
    state.clear()


app = FastAPI(title="Churn API", version="1.0", lifespan=lifespan)


class Client(BaseModel):
    anciennete_mois: int = Field(..., ge=0, le=120)
    contrat: Literal["Mensuel", "Annuel", "Biennal"]
    forfait: Literal["Prepaye", "Postpaye", "Pro"]
    region: Literal["Centre", "Nord", "Oriental", "Sud"]
    charges_mensuelles: float = Field(..., ge=0, le=1000)
    data_go_mois: float = Field(..., ge=0, le=200)
    nb_appels_service_client: int = Field(..., ge=0, le=50)


class Prediction(BaseModel):
    probabilite: float
    classe: int
    version_modele: str


def _predire(c: Client) -> Prediction:
    X = pd.DataFrame([c.model_dump()])
    p = float(state["model"].predict_proba(X)[0, 1])
    return Prediction(probabilite=round(p, 4), classe=int(p >= 0.5),
                      version_modele=state["version"])


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "model" in state}


@app.post("/predict", response_model=Prediction)
def predict(client: Client):
    return _predire(client)


@app.post("/predict_batch", response_model=list[Prediction])
def predict_batch(clients: list[Client]):
    return [_predire(c) for c in clients]