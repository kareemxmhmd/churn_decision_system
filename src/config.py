from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA = PROJECT_ROOT / "data" / "raw" / "customer_churn.csv"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODEL = ARTIFACTS_DIR / "model.joblib"

NUMERIC_COLS: list[str] = [
    "Tenure",
    "WarehouseToHome",
    "NumberOfDeviceRegistered",
    "SatisfactionScore",
    "NumberOfAddress",
    "DaySinceLastOrder",
    "CashbackAmount",
]

CATEGORICAL_COLS: list[str] = [
    "PreferedOrderCat",
    "MaritalStatus",
]

BINARY_COLS: list[str] = [
    "Complain",
]

FEATURE_COLS: list[str] = NUMERIC_COLS + CATEGORICAL_COLS + BINARY_COLS

TARGET = "Churn"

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

# Cost Constants (Business Cost Matrix in USD)
COST_FALSE_NEGATIVE = 500  # Cost of missed churning customer (lost customer LTV)
COST_FALSE_POSITIVE = 50   # Cost of unnecessary retention incentive/discount
