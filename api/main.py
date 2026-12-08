from contextlib import asynccontextmanager
from pydantic import BaseModel, Field
from fastapi import FastAPI
import pandas as pd
import joblib

models = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
     models["churn"] = joblib.load("artifacts/model.joblib")
     yield
     models.clear()

app = FastAPI(title="Churn API", version="1.0.0", lifespan=lifespan)

class features(BaseModel):
     Tenure: float = Field()
     WarehouseToHome: float = Field()
     NumberOfDeviceRegistered: int = Field()
     SatisfactionScore: int = Field()
     NumberOfAddress: int = Field()
     DaySinceLastOrder: float = Field()
     CashbackAmount: float = Field()
     PreferedOrderCat: str = Field()
     MaritalStatus: str = Field()
     Complain: int = Field()

class prediction(BaseModel):
     churn_probability: float
     churn: bool