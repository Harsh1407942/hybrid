# Hybrid — Crypto Scam Detection System

A machine learning system for detecting fraudulent blockchain wallets on Bitcoin and Ethereum networks. Combines XGBoost classifiers, Graph Neural Networks, risk propagation, and money-flow tracing to produce explainable risk scores via a REST API and an interactive Streamlit dashboard.

---

## Features

- **XGBoost Classifier** trained on the Bitcoin Heist ransomware dataset (30+ engineered features)
- **Graph Risk Propagation** — spreads fraud signals through transaction neighborhoods (5 iterations)
- **Money Flow Tracing** — DFS-based multi-hop laundering path detection
- **Louvain Community Detection** — identifies high-risk wallet clusters
- **Graph Neural Network (GCN)** — 2-layer FraudGNN trained on the Elliptic Bitcoin dataset
- **Explainable Scoring** — returns risk breakdown across behavioral, graph, flow, and cluster dimensions
- **FastAPI backend** with address validation (ETH + BTC) and fast-mode toggle
- **Streamlit dashboard** with risk gauge, flow paths, graph visualization, and multi-currency conversion
- **Multi-chain support** — Bitcoin and Ethereum via Alchemy, Etherscan, and Blockchair APIs

---

## Architecture

```
Blockchain APIs (Alchemy / Etherscan / Blockchair)
        ↓
  Fetch & Normalize transactions
        ↓
  Build Transaction Graph (NetworkX DiGraph)
        ↓
  ┌──────────────────────────────────────────┐
  │  Parallel Risk Scoring                   │
  │  1. XGBoost ML prediction (70% weight)   │
  │  2. Graph risk propagation               │
  │  3. Money flow tracing & scoring         │
  │  4. Louvain cluster detection            │
  │  5. Behavioral thresholds                │
  └──────────────────────────────────────────┘
        ↓
  Explainable score fusion
        ↓
  FastAPI  →  Streamlit Dashboard
```

---

## Project Structure

```
hybrid/
├── api/
│   └── main.py                    # FastAPI /analyze_wallet endpoint
├── backend/
│   └── services/
│       ├── risk_propagation.py    # Graph-based risk propagation
│       ├── flow_tracing.py        # Multi-hop money flow detection
│       ├── flow_scoring.py        # Score flows by timing & direction
│       ├── cluster_detection.py   # Louvain community detection
│       └── explainable_scoring.py # Fuse all risk signals
├── dashboard/
│   └── app.py                     # Streamlit UI
├── src/
│   ├── config.py                  # Centralized thresholds & paths
│   ├── data_loader.py             # Load & validate datasets
│   ├── preprocessing.py           # Clean & filter data
│   ├── feature_engineering.py     # Build 30+ features
│   ├── train_model.py             # Train & select best model
│   ├── evaluation.py              # Generate evaluation plots
│   ├── fusion.py                  # Hybrid ML + market risk engine
│   ├── blockchain/
│   │   ├── alchemy_fetch.py       # Alchemy API integration
│   │   ├── fetch_transactions.py  # Generic multi-chain fetcher
│   │   ├── normalize.py           # Standardize API responses
│   │   ├── build_graph.py         # Graph construction
│   │   ├── graph_features.py      # Graph-level feature extraction
│   │   └── pipeline.py            # Orchestrate blockchain pipeline
│   ├── model/
│   │   ├── gnn_model.py           # FraudGNN (2-layer GCN)
│   │   ├── graph_to_gnn.py        # Convert graph → PyTorch Geometric
│   │   └── gnn_features.py        # Node features for GNN
│   └── training/
│       └── train_gnn.py           # Train GNN on Elliptic dataset
├── data/
│   ├── raw/                       # Raw CSV datasets
│   ├── interim/                   # Cleaned parquet files
│   ├── processed/                 # Feature-engineered parquet
│   └── elliptic/                  # Elliptic dataset for GNN
├── models/                        # Saved .pkl model files
├── reports/                       # Evaluation plots (.png)
├── requirements.txt
└── .env                           # API keys (not committed)
```

---

## Tech Stack

| Category | Libraries / Services |
|---|---|
| ML / Data Science | XGBoost, scikit-learn, pandas, NumPy |
| Deep Learning | PyTorch, PyTorch Geometric (GCN) |
| Graph Analysis | NetworkX, python-louvain |
| API | FastAPI, Uvicorn, Pydantic |
| Dashboard | Streamlit, Plotly, PyVis |
| Blockchain APIs | Alchemy, Etherscan, Blockchair |
| Price Data | CoinGecko (no auth required) |
| Serialization | joblib, pyarrow (parquet) |

---

## Prerequisites

- Python 3.9+
- API key for [Alchemy](https://www.alchemy.com/) (required for live wallet analysis)
- Etherscan and Blockchair keys (optional fallbacks)
- Datasets listed in [Data Setup](#data-setup)

---

## Installation

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/hybrid.git
cd hybrid

# 2. Create and activate a virtual environment
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment variables
# Create a .env file in the project root with the following:
```

`.env` format:
```
PYTHONPATH=./
ALCHEMY_API_KEY=your_alchemy_key
ETHERSCAN_API_KEY=your_etherscan_key
BLOCKCHAIR_API_KEY=your_blockchair_key
```

---

## Data Setup

Place the following files in `data/raw/`:

| File | Source |
|---|---|
| `BitcoinHeistData.csv` | [Kaggle — Bitcoin Heist Ransomware](https://www.kaggle.com/datasets/csathya/bitcoin-heist-ransomeware-address-dataset) |
| `first_order_df.csv` | Ethereum first-order features dataset |
| `exp1_bitcoin_sample_test_dd.csv` | *(optional)* Additional Bitcoin test samples |
| `exp2_ethereum_sample_test_mbal_dd.csv` | *(optional)* Additional Ethereum test samples |

For GNN training, place the Elliptic dataset files in `data/elliptic/`.

---

## Training the ML Pipeline

Run each step from the project root:

```bash
# 1. Load & validate datasets
python -m src.data_loader

# 2. Clean and preprocess
python -m src.preprocessing
# → data/interim/cleaned_data.parquet

# 3. Feature engineering (fetches live crypto prices from CoinGecko)
python -m src.feature_engineering
# → data/processed/feature_dataset.parquet

# 4. Train models (Logistic Regression, Random Forest, XGBoost)
#    Best model is selected automatically by ROC-AUC score
python -m src.train_model
# → models/best_model.pkl

# 5. Generate evaluation plots
python -m src.evaluation
# → reports/{confusion_matrix,roc_curve,pr_curve,feature_importance}.png
```

### Train GNN (optional)

```bash
python -m src.training.train_gnn
# Requires Elliptic dataset in data/elliptic/
```

---

## Running the API

```bash
uvicorn api.main:app --reload
```

- API base URL: `http://127.0.0.1:8000`
- Interactive docs (Swagger UI): `http://127.0.0.1:8000/docs`

### Example request

```bash
curl -X POST http://127.0.0.1:8000/analyze_wallet \
  -H "Content-Type: application/json" \
  -d '{"wallet_address": "0xYourWalletAddress", "fast_mode": false}'
```

### Example response

```json
{
  "wallet_address": "0x...",
  "scam_probability": 0.83,
  "risk_level": "HIGH",
  "explanation": {
    "behavioral_score": 0.75,
    "graph_score": 0.88,
    "cluster_score": 0.71,
    "reasons": ["High incoming flow velocity", "Part of high-risk cluster"]
  },
  "money_flows": [...],
  "top_risky_wallets": [...],
  "transaction_summary": { ... }
}
```

---

## Running the Dashboard

The API must be running before starting the dashboard.

```bash
streamlit run dashboard/app.py
```

Open `http://localhost:8501` in your browser.

**Dashboard includes:**
- Wallet address input with format validation
- Risk gauge (green / yellow / red)
- Risk score breakdown by component
- Money flow paths with direction and timing labels
- Top 10 risky neighboring wallets
- Interactive transaction graph (PyVis)
- Transaction summary with USD / GBP / EUR / CAD / AUD conversion
- 5-minute result caching

---

## Risk Levels

| Level | Scam Probability |
|---|---|
| LOW | < 0.40 |
| MEDIUM | 0.40 – 0.69 |
| HIGH | ≥ 0.70 |

---

## Model Details

### XGBoost Classifier
| Parameter | Value |
|---|---|
| `n_estimators` | 300 |
| `max_depth` | 6 |
| `learning_rate` | 0.05 |
| `subsample` | 0.8 |
| Train / test split | 80 / 20 |

### FraudGNN (Graph Convolutional Network)
| Parameter | Value |
|---|---|
| Architecture | 2-layer GCN |
| Hidden units | 64 |
| Activation | ReLU |
| Dropout | 0.3 |
| Optimizer | Adam (lr = 0.01) |
| Training dataset | Elliptic Bitcoin dataset |

---

## Configuration

All thresholds and hyperparameters are centralized in [src/config.py](src/config.py):

```python
RISK_HIGH_THRESHOLD      = 0.7    # probability ≥ 70% → HIGH
RISK_MEDIUM_THRESHOLD    = 0.4    # probability ≥ 40% → MEDIUM
PROPAGATION_ALPHA        = 0.3    # neighbor influence per iteration
PROPAGATION_ITERATIONS   = 5      # risk propagation rounds
FLOW_TIME_GAP_FAST       = 60     # seconds — rapid transfer threshold
BEHAVIORAL_TX_HIGH       = 50     # tx count ≥ 50 → high activity signal
BEHAVIORAL_VALUE_HIGH    = 5      # ETH/BTC avg value ≥ 5 → high value signal
```

---

## Evaluation Reports

After running `python -m src.evaluation`, plots are saved to `reports/`:

| File | Description |
|---|---|
| `confusion_matrix.png` | TP / TN / FP / FN breakdown |
| `roc_curve.png` | ROC-AUC curve |
| `pr_curve.png` | Precision-Recall curve |
| `feature_importance.png` | Top feature contributions (XGBoost) |

---

## Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/your-feature`
3. Commit your changes: `git commit -m "Add your feature"`
4. Push to the branch: `git push origin feature/your-feature`
5. Open a Pull Request

---

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

---

## Disclaimer

This tool is intended for research and educational purposes. Risk scores are probabilistic estimates based on historical data and graph-based heuristics — they should not be used as the sole basis for financial or legal decisions.
