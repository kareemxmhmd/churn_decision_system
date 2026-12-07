from typing import NamedTuple 
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from src.config import (
     NUMERIC_COLS,
     CATEGORICAL_COLS,
     BINARY_COLS,
     TARGET
)


class DataSplits(NamedTuple):
    X_train: pd.DataFrame
    y_train: pd.Series
    X_val: pd.DataFrame
    y_val: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series


def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
     df = df.copy()
     df['PreferedOrderCat'] = df['PreferedOrderCat'].replace({'Mobile': 'Mobile Phone'})
     df = df.drop_duplicates().reset_index(drop=True)
     return df


def split_data(df: pd.DataFrame, target: str = TARGET) -> DataSplits:
     X = df.drop(columns=[target])
     y = df[target]

     X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.30, stratify=y, random_state=42)
     X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42)
     return DataSplits(X_train, y_train, X_val, y_val, X_test, y_test)


def build_preprocessor() -> ColumnTransformer:
    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("scaler", StandardScaler()),
    ])

    cat_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    bin_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipeline, NUMERIC_COLS),
            ("cat", cat_pipeline, CATEGORICAL_COLS),
            ("bin", bin_pipeline, BINARY_COLS),
        ],
        remainder="drop",
    )
    return preprocessor.set_output(transform="pandas")
