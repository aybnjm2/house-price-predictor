from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

MODEL_PATH = Path(__file__).parent / "house_price_model.joblib"
state = {"history": []}

@asynccontextmanager
async def lifespan(app: FastAPI):
    artefact = joblib.load(MODEL_PATH)
    state["pipeline"] = artefact["pipeline"]
    state["features"] = artefact["features"]
    yield

app = FastAPI(title="API estimation immobilière", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

class HouseInput(BaseModel):
    MedInc: float = Field(..., gt=0, le=20)
    HouseAge: float = Field(..., ge=1, le=100)
    AveRooms: float = Field(..., gt=0, le=150)
    AveBedrms: float = Field(..., gt=0, le=50)
    Population: float = Field(..., gt=0, le=40000)
    AveOccup: float = Field(..., gt=0, le=1500)
    Latitude: float = Field(..., ge=32, le=42)
    Longitude: float = Field(..., ge=-125, le=-114)

class Prediction(BaseModel):
    predicted_value: float
    price_usd: float

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict", response_model=Prediction)
def predict(house: HouseInput):
    X = pd.DataFrame([house.model_dump()])[state["features"]]
    value = float(state["pipeline"].predict(X)[0])
    result = {"predicted_value": value, "price_usd": round(value * 100_000, 2)}
    state["history"].append({"timestamp": datetime.now().isoformat(timespec="seconds"),
                             **house.model_dump(), **result})
    return result

@app.get("/history")
def history(limit: int = 20):
    return state["history"][-limit:][::-1]