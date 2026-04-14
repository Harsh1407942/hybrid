"""
Unit tests for the Hybrid Crypto Scam Detection pipeline.
Run from project root: pytest tests/ -v
"""

import sys
import os
import pytest
import pandas as pd
import numpy as np

# Ensure project root is on the path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


# =============================================================================
# 1. Feature Engineering Tests
# =============================================================================

from src.feature_engineering import build_features


SAMPLE_RECORD = {
    "year":      2022,
    "day":       120,
    "length":    5,
    "weight":    2.0,
    "count":     10,
    "looped":    2,
    "neighbors": 8,
    "income":    3.5,
}


def test_build_features_from_dict():
    """build_features() must accept a dict and return a DataFrame."""
    df = build_features(SAMPLE_RECORD)
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 1


def test_build_features_from_dataframe():
    """build_features() must also accept a DataFrame."""
    df_in  = pd.DataFrame([SAMPLE_RECORD])
    df_out = build_features(df_in)
    assert isinstance(df_out, pd.DataFrame)


def test_derived_columns_present():
    """All 7 derived features must be present after build_features()."""
    expected_cols = [
        "activity_intensity",
        "tx_density",
        "loop_ratio",
        "income_per_tx",
        "temporal_index",
        "activity_score",
        "network_score",
    ]
    df = build_features(SAMPLE_RECORD)
    for col in expected_cols:
        assert col in df.columns, f"Missing column: {col}"


def test_feature_values_correct():
    """Spot-check derived feature formulas against manual calculations."""
    df = build_features(SAMPLE_RECORD)

    count     = SAMPLE_RECORD["count"]
    neighbors = SAMPLE_RECORD["neighbors"]
    looped    = SAMPLE_RECORD["looped"]
    income    = SAMPLE_RECORD["income"]
    year      = SAMPLE_RECORD["year"]
    day       = SAMPLE_RECORD["day"]
    length    = SAMPLE_RECORD["length"]
    weight    = SAMPLE_RECORD["weight"]

    assert df["activity_intensity"].iloc[0] == count * neighbors
    assert df["tx_density"].iloc[0]         == pytest.approx(count / (neighbors + 1))
    assert df["loop_ratio"].iloc[0]         == pytest.approx(looped / (count + 1))
    assert df["income_per_tx"].iloc[0]      == pytest.approx(income / (count + 1))
    assert df["temporal_index"].iloc[0]     == year * 365 + day
    assert df["activity_score"].iloc[0]     == pytest.approx(length * weight)
    assert df["network_score"].iloc[0]      == pytest.approx(neighbors * weight)


def test_build_features_zero_neighbors():
    """build_features() must handle neighbors=0 without division errors."""
    record = SAMPLE_RECORD.copy()
    record["neighbors"] = 0
    df = build_features(record)
    assert np.isfinite(df["tx_density"].iloc[0])


def test_build_features_zero_count():
    """build_features() must handle count=0 without division errors."""
    record = SAMPLE_RECORD.copy()
    record["count"] = 0
    df = build_features(record)
    assert np.isfinite(df["loop_ratio"].iloc[0])
    assert np.isfinite(df["income_per_tx"].iloc[0])


# =============================================================================
# 2. Data Loader / Schema Validation Tests
# =============================================================================

from src.data_loader import validate_bitcoin_schema


def test_schema_validation_passes():
    """Schema validation must pass when all required columns are present."""
    df = pd.DataFrame(columns=[
        "address", "year", "day", "length", "weight",
        "count", "looped", "neighbors", "income", "label"
    ])
    assert validate_bitcoin_schema(df) is True


def test_schema_validation_missing_column():
    """Schema validation must raise ValueError when a column is missing."""
    df = pd.DataFrame(columns=["address", "year", "day"])  # Missing most columns
    with pytest.raises(ValueError, match="Missing columns"):
        validate_bitcoin_schema(df)


# =============================================================================
# 3. Config Tests
# =============================================================================

from src.config import (
    RISK_HIGH_THRESHOLD,
    RISK_MEDIUM_THRESHOLD,
    XGB_MODEL_PATH,
    REPORTS_DIR,
    RISK_LOG_FILE,
)


def test_risk_thresholds_order():
    """High threshold must be greater than medium threshold."""
    assert RISK_HIGH_THRESHOLD > RISK_MEDIUM_THRESHOLD


def test_risk_thresholds_in_range():
    """Both thresholds must be valid probabilities between 0 and 1."""
    assert 0.0 < RISK_MEDIUM_THRESHOLD < 1.0
    assert 0.0 < RISK_HIGH_THRESHOLD   < 1.0


def test_paths_are_absolute():
    """Key config paths must be absolute."""
    assert os.path.isabs(XGB_MODEL_PATH)
    assert os.path.isabs(REPORTS_DIR)
    assert os.path.isabs(RISK_LOG_FILE)


# =============================================================================
# 4. FastAPI Endpoint Tests
# =============================================================================

try:
    from fastapi.testclient import TestClient
    import joblib

    # Only run API tests if the model file exists
    _model_exists = os.path.exists(XGB_MODEL_PATH)

    if _model_exists:
        from api.main import app
        client = TestClient(app)

        def test_api_root():
            """GET / must return 200 with a message key."""
            response = client.get("/")
            assert response.status_code == 200
            assert "message" in response.json()

        def test_api_predict_valid():
            """POST /predict with valid data must return scam_probability and risk_level."""
            payload = {
                "year": 2022, "day": 120, "length": 5, "weight": 2.0,
                "count": 10,  "looped": 2, "neighbors": 8, "income": 3.5,
            }
            response = client.post("/predict", json=payload)
            assert response.status_code == 200
            body = response.json()
            assert "scam_probability" in body
            assert "risk_level" in body
            assert body["risk_level"] in ("LOW", "MEDIUM", "HIGH")
            assert 0.0 <= body["scam_probability"] <= 1.0

        def test_api_predict_invalid_year():
            """POST /predict with year < 2008 must return 422 validation error."""
            payload = {
                "year": 1900, "day": 120, "length": 5, "weight": 2.0,
                "count": 10,  "looped": 2, "neighbors": 8, "income": 3.5,
            }
            response = client.post("/predict", json=payload)
            assert response.status_code == 422

        def test_api_predict_negative_count():
            """POST /predict with negative count must return 422 validation error."""
            payload = {
                "year": 2022, "day": 120, "length": 5, "weight": 2.0,
                "count": -5,  "looped": 2, "neighbors": 8, "income": 3.5,
            }
            response = client.post("/predict", json=payload)
            assert response.status_code == 422

    else:
        # Placeholder so pytest still collects something from this section
        def test_api_skipped_model_not_found():
            pytest.skip(
                f"Model not found at {XGB_MODEL_PATH}. "
                "Run `python -m src.train_model` first."
            )

except ImportError:
    def test_api_skipped_missing_deps():
        pytest.skip("FastAPI or httpx not installed — skipping API tests.")
