# Customer Churn Decision System

An end-to-end churn prediction system for an e-commerce retention team. It predicts each customer's churn probability and converts it into a **cost-optimal retention decision** (contact the customer or not), using a business cost matrix instead of a default 0.50 cutoff.

## Demo

- **Live Streamlit app:** https://churndecisionsystem-s98.streamlit.app (it may take about 30 seconds to wake up)
- **REST API:** FastAPI service (`serving/main.py`) exposing `GET /health` and `POST /predict`, with interactive OpenAPI docs at `/docs` when running locally.

The Streamlit app (`app/main.py`) accepts customer attributes, runs inference with the trained pipeline (`artifacts/model.joblib`), and returns the churn probability together with a binary retention decision based on the cost-optimal threshold.

**Quick start**

```bash
pip install -r requirements.txt
python -m src.train
streamlit run app/main.py
```

## Data

The model is trained on the [Kaggle E-Commerce Customer Churn dataset](https://www.kaggle.com/datasets/ankitverma2010/ecommerce-customer-churn-analysis-and-prediction), stored locally at `data/raw/customer_churn.csv` (excluded from Git via `.gitignore`).

| Property | Raw Dataset | After Cleaning |
| --- | --- | --- |
| Rows | 3,941 | 3,269 |
| Columns | 11 (10 features, 1 target) | 11 (10 features, 1 target) |
| Duplicate rows | 672 | 0 |
| Churn rate (`Churn = 1`) | 17.10% (674 / 3,941) | 16.30% (533 / 3,269) |

Missing values appear only in three numeric columns: `Tenure` (194), `WarehouseToHome` (169), and `DaySinceLastOrder` (213). `PreferedOrderCat` also contained `"Mobile"` and `"Mobile Phone"` as separate labels for the same category.

| Feature | Type | Meaning |
| --- | --- | --- |
| `Tenure` | Numeric | How long the customer has been with the company |
| `WarehouseToHome` | Numeric | Distance between the warehouse and the customer's home |
| `NumberOfDeviceRegistered` | Numeric | Devices registered on the customer's account |
| `SatisfactionScore` | Numeric | Customer's satisfaction rating |
| `NumberOfAddress` | Numeric | Addresses saved by the customer |
| `DaySinceLastOrder` | Numeric | Days since the customer's last order |
| `CashbackAmount` | Numeric | Cashback the customer received |
| `PreferedOrderCat` | Categorical | Preferred order category |
| `MaritalStatus` | Categorical | Marital status |
| `Complain` | Binary | Whether the customer has filed a complaint |

## Approach

1. **Data cleaning and splitting (`src/preprocessing.py`):** Normalized `"Mobile"` to `"Mobile Phone"`, dropped exact duplicates, and applied a deterministic 70% / 15% / 15% stratified split (`random_state=42`) into train (2,288), validation (490), and test (491) sets. The test set is used only for final evaluation.
2. **Preprocessing pipeline:** A `ColumnTransformer` inside a scikit-learn `Pipeline` with median imputation, missingness indicators, and `StandardScaler` for numeric features; constant `"missing"` imputation and `OneHotEncoder(handle_unknown="ignore")` for categoricals; and most-frequent imputation for `Complain`.
3. **Model training (`src/model.py`, `notebooks/churn_baseline.ipynb`):** An `XGBClassifier` (`eval_metric="logloss"`). Hyperparameters were explored in the baseline notebook with a 100-iteration, 5-fold stratified `RandomizedSearchCV` optimizing log-loss (best CV log-loss `0.2270 ± 0.0216`). The notebook uses its own 80/20 split, which is different from the 70/15/15 split in step 1, so some rows used for tuning also appear in the final validation and test sets (see Limitations). The values were then copied to `src/model.py` (`n_estimators=938`, `learning_rate=0.0054`, `subsample=0.64`, `colsample_bytree=0.80`), with `max_depth` set to 5 (the search's best value was 7).
4. **Cost-optimal thresholding (`src/train.py`):** Instead of a fixed 0.50 cutoff, `find_best_threshold` sweeps candidate probabilities on the **validation** split to minimize total expected business cost under a 10:1 asymmetric cost matrix: `COST_FALSE_NEGATIVE = 500` USD (a missed churner, i.e. lost customer value) and `COST_FALSE_POSITIVE = 50` USD (an unnecessary retention offer). The selected threshold is **0.1562**.
5. **Serving (`serving/main.py`, `app/main.py`):** The serialized pipeline and threshold are wrapped in a FastAPI service with Pydantic schema validation and a Streamlit web interface.

## Results

All numbers below come from `artifacts/metrics.json`, written by `python -m src.train`, at the validation-tuned threshold of 0.1562. Total cost is `FN × $500 + FP × $50`.

| Split | Rows | PR-AUC | ROC-AUC | Precision | Recall | F1 | TN / FP / FN / TP | Total Cost (USD) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Train | 2,288 | 0.9472 | 0.9876 | 0.6460 | 0.9786 | 0.7783 | 1715 / 200 / 8 / 365 | 14,000 |
| Validation | 490 | 0.8177 | 0.9545 | 0.5725 | 0.9375 | 0.7109 | 354 / 56 / 5 / 75 | 5,300 |
| Test | 491 | 0.8402 | 0.9420 | 0.5785 | 0.8750 | 0.6965 | 360 / 51 / 10 / 70 | 7,550 |

**Business impact on the held-out test set** (491 customers, 80 churners):

| Policy | Threshold | Precision | Recall | FP / FN | Total Cost (USD) |
| --- | --- | --- | --- | --- | --- |
| **Cost-optimal threshold** | 0.1562 | 0.5785 | 0.8750 | 51 / 10 | **7,550** |

At the cost-optimal threshold the test-set cost is **$7,550**: **81%** below doing nothing and **63%** below contacting everyone, while catching 87.5% of churners at 58% precision. The two baseline rows follow directly from the test confusion matrix and the cost matrix. A comparison against the default 0.50 cutoff is not reported because `metrics.json` does not store it.

### Learning Curve

Generated during training (`python -m src.train`) using train vs. validation log-loss across boosting rounds:

![Learning Curve](artifacts/learning_curve.png)

## Engineering Decisions

- **Cost-sensitive thresholding over 0.50:** Optimized directly for a 10:1 business cost ratio (`$500` missed churner vs. `$50` false alarm), reducing test-set cost by 63% vs. contacting everyone and 81% vs. doing nothing.
- **Leakage-safe preprocessing:** Normalized categories and dropped exact duplicates before stratified splitting; all imputation, scaling, and encoding live inside a single scikit-learn `Pipeline`.
- **Production serving & CI:** FastAPI loads the serialized pipeline once at startup via `lifespan`, validates requests with Pydantic, ships in a slim `python:3.11-slim` Docker image, and runs `pytest -v` in GitHub Actions CI.

## Limitations

- **Small evaluation sets:** The validation and test sets each contain only 80 churners, so recall has a wide confidence interval (roughly ±7 points at a 95% interval). Recall fell from 93.8% (validation) to 87.5% (test), which is within that noise but shows the threshold is sensitive to the sample it was tuned on.
- **Uncalibrated probabilities and assumed costs:** `XGBClassifier` probabilities are not calibrated, and the 500 / 50 USD costs are assumptions applied uniformly to every customer. The model does not use customer-specific lifetime value or treatment uplift (whether an offer actually prevents churn).
- **Tuning and evaluation splits overlap:** Hyperparameters were tuned in the notebook on an 80/20 split, while the final model uses a 70/15/15 split. Rows used in the search therefore also appear in the final validation and test sets, so test metrics may be somewhat optimistic. The size of the effect has not been measured.
- **Overfitting and static data:** The gap between train and test ROC-AUC (0.9876 vs 0.9420) shows some overfitting. The dataset has no timestamps or customer IDs, so temporal drift and entity-level leakage cannot be ruled out.

## Next Improvements

- **Probability calibration:** Apply isotonic or sigmoid calibration (`CalibratedClassifierCV`). For a 10:1 cost ratio the theoretical threshold is about 0.091 (50 / 550), well below the 0.1562 selected here, which suggests the raw probabilities are miscalibrated.
- **Tuning on the final training split:** Move the hyperparameter search into `src/` so it runs only on the training rows of the 70/15/15 split, then retrain and re-evaluate.
- **Baseline policies in `metrics.json`:** Store the cost of the default 0.50 cutoff next to the cost-optimal result so the comparison is reproducible.
- **More stable threshold selection:** Choose the threshold from out-of-fold predictions over the full training set instead of a single 80-churner validation split.
- **Uplift and customer-level value:** Replace the single global cost matrix with per-customer lifetime value and estimated retention uplift.
- **Temporal and entity-grouped validation:** Use time-based and customer-ID-grouped splits once those fields are available.
- **Serving integration:** Make the Streamlit app call the FastAPI `/predict` endpoint instead of loading `model.joblib` directly, and show expected cost savings in the response.
- **Explainability and monitoring:** Add SHAP explanations for individual decisions and drift checks on incoming data.

## How to Run

**Requirements:** Python 3.11.

```text
.
├── .github/workflows/ci.yml  GitHub Actions CI (pytest -v)
├── serving/                  FastAPI service
├── app/                      Streamlit app
├── artifacts/                model.joblib, metrics.json, learning_curve.png
├── data/raw/                 customer_churn.csv (not tracked in Git)
├── notebooks/                churn_baseline.ipynb
├── src/                      preprocessing, model, training, config
├── test/                     pytest suite
├── Dockerfile                FastAPI container image
├── .dockerignore
└── requirements.txt
```

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Train the model and generate artifacts** (`artifacts/model.joblib`, `artifacts/metrics.json`, `artifacts/learning_curve.png`):
   ```bash
   python -m src.train
   ```
3. **Run the FastAPI backend:**
   ```bash
   uvicorn serving.main:app --reload
   ```
4. **Run with Docker:**
   ```bash
   docker build -t churn-api .
   docker run -p 8000:8000 churn-api
   ```
5. **Run the Streamlit frontend:**
   ```bash
   streamlit run app/main.py
   ```
6. **Run the test suite:**
   ```bash
   pytest -v
   ```