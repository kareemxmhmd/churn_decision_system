import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.pipeline import Pipeline
 
from api import main as api_main
from src.config import TARGET
from src.model import build_model
from src.preprocessing import build_preprocessor
 
VALID_PAYLOAD = {
    "Tenure": 15.0,
    "WarehouseToHome": 29.0,
    "NumberOfDeviceRegistered": 4,
    "SatisfactionScore": 3,
    "NumberOfAddress": 3,
    "DaySinceLastOrder": 4.0,
    "CashbackAmount": 163.34,
    "PreferedOrderCat": "Laptop & Accessory",
    "MaritalStatus": "Single",
    "Complain": 0,
}
 
 
@pytest.fixture(scope="module")
def model_path(tmp_path_factory):
    """Train a tiny model on synthetic data and save it like train.py does."""
    rng = np.random.default_rng(42)
    n = 500
    df = pd.DataFrame(
        {
            "Tenure": rng.integers(0, 60, n).astype(float),
            "WarehouseToHome": rng.integers(5, 40, n).astype(float),
            "NumberOfDeviceRegistered": rng.integers(1, 7, n),
            "SatisfactionScore": rng.integers(1, 6, n),
            "NumberOfAddress": rng.integers(1, 10, n),
            "DaySinceLastOrder": rng.integers(0, 30, n).astype(float),
            "CashbackAmount": rng.uniform(100, 300, n).round(2),
            "PreferedOrderCat": rng.choice(
                ["Fashion", "Grocery", "Laptop & Accessory", "Mobile Phone", "Others"], n
            ),
            "MaritalStatus": rng.choice(["Single", "Married", "Divorced"], n),
            "Complain": rng.integers(0, 2, n),
        }
    )
    logit = -1.5 + 1.0 * df["Complain"] - 0.04 * df["Tenure"]
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
 
    pipe = Pipeline([("preprocessor", build_preprocessor()), ("model", build_model())])
    pipe.fit(df, pd.Series(y, name=TARGET))
 
    path = tmp_path_factory.mktemp("artifacts") / "model.joblib"
    joblib.dump({"pipeline": pipe, "threshold": 0.4}, path)
    return path
 
 
@pytest.fixture
def client(model_path, monkeypatch):
    monkeypatch.setattr(api_main, "MODEL", model_path)
    with TestClient(api_main.app) as c:
        yield c
 
 
def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}
 
 
def test_predict(client):
    r = client.post("/predict", json=VALID_PAYLOAD)
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"churn_probability", "churn"}
    assert 0 <= body["churn_probability"] <= 1
    assert body["churn"] == (body["churn_probability"] >= api_main.models["threshold"])
 
    payload = {k: v for k, v in VALID_PAYLOAD.items() if k not in ("Tenure", "DaySinceLastOrder")}
    assert client.post("/predict", json=payload).status_code == 200
    payload = {**VALID_PAYLOAD, "WarehouseToHome": None}
    assert client.post("/predict", json=payload).status_code == 200
 
    assert client.post("/predict", json=VALID_PAYLOAD).json() == body
 
 
def test_predict_rejects_invalid_input(client):
    bad_payloads = {
        "missing required field": {k: v for k, v in VALID_PAYLOAD.items() if k != "CashbackAmount"},
        "negative tenure": {**VALID_PAYLOAD, "Tenure": -1},
        "satisfaction above 5": {**VALID_PAYLOAD, "SatisfactionScore": 6},
        "satisfaction below 1": {**VALID_PAYLOAD, "SatisfactionScore": 0},
        "unknown category": {**VALID_PAYLOAD, "PreferedOrderCat": "Furniture"},
        "unknown marital status": {**VALID_PAYLOAD, "MaritalStatus": "Widowed"},
        "complain not 0/1": {**VALID_PAYLOAD, "Complain": 2},
        "wrong type": {**VALID_PAYLOAD, "CashbackAmount": "a lot"},
    }
    for name, payload in bad_payloads.items():
        r = client.post("/predict", json=payload)
        assert r.status_code == 422, name
 
 
def test_returns_503_when_model_not_loaded(monkeypatch):
    monkeypatch.setattr(api_main, "models", {})
    c = TestClient(api_main.app)
    assert c.get("/health").status_code == 503
    assert c.post("/predict", json=VALID_PAYLOAD).status_code == 503