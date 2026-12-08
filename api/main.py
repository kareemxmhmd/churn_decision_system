from contextlib import asynccontextmanager
from pydantic import BaseModel, Field
from fastapi import FastAPI
from typing import Literal
import pandas as pd
import joblib

from src.config import MODEL, NUMERIC_COLS

models = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
     models["churn"] = joblib.load(MODEL)
     yield
     models.clear()

app = FastAPI(title="Churn API", version="1.0.0", lifespan=lifespan)

class features(BaseModel):
     Tenure: float | None = Field(default=None, ge=0, description="Customer tenure in months.", examples=[15.0])
     WarehouseToHome: float | None = Field(default=None, ge=0, description="Distance between warehouse and customer's home.", examples=[29.0])
     NumberOfDeviceRegistered: int = Field(..., ge=1, description="Total number of devices registered on the customer's account.", examples=[4])
     SatisfactionScore: int = Field(..., ge=1, le=5, description="Customer satisfaction score (1 to 5).")
     NumberOfAddress: int = Field(..., ge=1, description="Total number of addresses registered for the customer.", examples=[3])
     DaySinceLastOrder: float | None = Field(default=None, ge=0, description="Days elapsed since the customer's last order.", examples=[4.0])
     CashbackAmount: float = Field(...,ge=0,description="Average cashback amount earned by the customer.",examples=[163.34])
     PreferedOrderCat: Literal[
          "Fashion", "Grocery", "Laptop & Accessory", "Mobile Phone", "Others",
     ] = Field(..., description="Customer's preferred order category in the last month.", examples=["Laptop & Accessory"])
     MaritalStatus: Literal["Divorced", "Married", "Single"] = Field(..., description="Customer's marital status.", examples=["Single"])
     Complain: Literal[0, 1] = Field(..., description="Whether the customer raised a complaint in the last month (0 = No, 1 = Yes).", examples=[0])

class prediction(BaseModel):
     churn_probability: float = Field(ge=0, le=1)
     churn: bool

@app.get("/health")
def health():
     return {"status": "ok"}

@app.post("/predict", response_model=prediction)
def predict(data: features):
     df = pd.DataFrame([data.model_dump()])
     df[NUMERIC_COLS] = df[NUMERIC_COLS].astype(float)
     proba = float(models["churn"].predict_proba(df)[0, 1])
     return prediction(churn_probability=proba, churn=proba >= 0.5)