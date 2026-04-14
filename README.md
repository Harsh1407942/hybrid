# Hybrid Crypto Scam Detection System

A machine learning system for detecting scam wallets on the Bitcoin blockchain. Combines an XGBoost classifier with a hybrid risk engine and a live Streamlit dashboard.

---

## Project Structure

```
hybrid/
├── api/                    # FastAPI prediction server
│   └── main.py
├── dashboard/              # Streamlit UI
│   └── app.py
├── src/                    # Core ML pipeline
│   ├── config.py           # Paths, thresholds, logging
│   ├── data_loader.py      # Load & validate raw datasets
│   ├── preprocessing.py    # Clean & filter data
│   ├── feature_engineering.py  # Shared feature builder + pipeline
│   ├── fusion.py           # Hybrid ML + market risk engine
│   ├── train_model.py      # Train Logistic Regression + XGBoost
│   ├── evaluation.py       # Generate reports & plots
│   └── wallet_analyzer.py  # Live blockchain API integration
├── models/                 # Saved .pkl model files
├── data/
│   ├── raw/                # BitcoinHeistData.csv, first_order_df.csv
│   ├── interim/            # cleaned_data.parquet
│   └── processed/          # feature_dataset.parquet
├── reports/                # Plots: confusion matrix, ROC, PR, feature importance
├── tests/                  # Pytest unit tests
│   └── test_pipeline.py
├── requirements.txt
└── README.md
```

---

## Installation

```bash
# 1. Create and activate virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Linux/macOS

# 2. Install dependencies
pip install -r requirements.txt
```

---

## Dataset Setup

Place the following files in `data/raw/`:
- `BitcoinHeistData.csv` — Bitcoin Heist Ransomware dataset ([Kaggle](https://www.kaggle.com/datasets/nishanthsutrave/bitcoin-heist-ransomware))
- `first_order_df.csv` — Ethereum first-order features

---

## Running the ML Pipeline

Run from the project root (`d:\hybrid`):

```bash
# Step 1 – Preprocess raw data
python -m src.data_loader

# Step 2 – Feature engineering
python -m src.feature_engineering

# Step 3 – Train models (Logistic Regression + XGBoost)
python -m src.train_model

# Step 4 – Evaluate and generate reports
python -m src.evaluation
```

Reports (confusion matrix, ROC curve, PR curve, feature importance) are saved to `reports/`.

---

## Starting the API

```bash
uvicorn api.main:app --reload
```

The API will be available at `http://127.0.0.1:8000`.  
Interactive docs: `http://127.0.0.1:8000/docs`

### Example API call

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "year": 2022, "day": 120, "length": 5, "weight": 2.0,
    "count": 10,  "looped": 2, "neighbors": 8, "income": 3.5
  }'
```

Expected response:
```json
{
  "scam_probability": 0.1234,
  "prediction": 0,
  "risk_level": "LOW"
}
```

---

## Starting the Dashboard

The API must be running first.

```bash
streamlit run dashboard/app.py
```

---

## Running Tests

```bash
pytest tests/ -v
```

---

## Risk Level Thresholds

Thresholds are defined in `src/config.py` and shared across all components:

| Level  | Condition                        |
|--------|----------------------------------|
| HIGH   | probability > 0.7                |
| MEDIUM | 0.4 < probability ≤ 0.7          |
| LOW    | probability ≤ 0.4                |
