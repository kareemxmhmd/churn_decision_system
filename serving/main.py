from contextlib import asynccontextmanager
from pydantic import BaseModel, Field
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from typing import Literal
import pandas as pd
import joblib

from src.config import MODEL, NUMERIC_COLS

models = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
     artifact = joblib.load(MODEL)
     models["pipeline"] = artifact["pipeline"]
     models["threshold"] = artifact["threshold"]
     yield
     models.clear()

app = FastAPI(title="Churn API", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class FEATURES(BaseModel):
     Tenure: float | None = Field(default=None, ge=0, description="Customer tenure in months.", examples=[15.0])
     WarehouseToHome: float | None = Field(default=None, ge=0, description="Distance between warehouse and customer's home.", examples=[29.0])
     NumberOfDeviceRegistered: int = Field(..., ge=1, description="Total number of devices registered on the customer's account.", examples=[4])
     SatisfactionScore: int = Field(..., ge=1, le=5, description="Customer satisfaction score (1 to 5).", examples=[3])
     NumberOfAddress: int = Field(..., ge=1, description="Total number of addresses registered for the customer.", examples=[3])
     DaySinceLastOrder: float | None = Field(default=None, ge=0, description="Days elapsed since the customer's last order.", examples=[4.0])
     CashbackAmount: float = Field(...,ge=0, description="Average cashback amount earned by the customer.", examples=[163.34])
     PreferedOrderCat: Literal[
          "Fashion", "Grocery", "Laptop & Accessory", "Mobile Phone", "Others",
     ] = Field(..., description="Customer's preferred order category in the last month.", examples=["Laptop & Accessory"])
     MaritalStatus: Literal["Divorced", "Married", "Single"] = Field(..., description="Customer's marital status.", examples=["Single"])
     Complain: Literal[0, 1] = Field(..., description="Whether the customer raised a complaint in the last month (0 = No, 1 = Yes).", examples=[0])

class PREDICTION(BaseModel):
     churn_probability: float = Field(ge=0, le=1)
     churn: bool

def _require_model_loaded() -> None:
     if "pipeline" not in models or "threshold" not in models:
          raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Model is not loaded.")

@app.get("/health")
def health():
     _require_model_loaded()
     return {"status": "ok"}

@app.post("/predict", response_model=PREDICTION)
def predict(data: FEATURES):
     _require_model_loaded()
     df = pd.DataFrame([data.model_dump()])
     df[NUMERIC_COLS] = df[NUMERIC_COLS].astype(float)
     proba = float(models["pipeline"].predict_proba(df)[0, 1])
     return PREDICTION(churn_probability=proba, churn=proba >= models["threshold"])