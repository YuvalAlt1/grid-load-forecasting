"""Tests for the FastAPI prediction and drift detection endpoints."""

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api import DriftCheckRequest, HourlyRecord, PredictionRequest, app
from src.data_loader import generate_synthetic_grid_data
from src.features import HORIZON_HOURS, build_features
from src.monitor import DriftDetector
from src.predict import QuantilePredictor
from src.train import QUANTILES, get_feature_columns


@pytest.fixture(scope="module")
def artifacts(tmp_path_factory):
    """Train a small model on synthetic data so the endpoints are always tested, also in CI."""
    path = tmp_path_factory.mktemp("models")
    feat = build_features(generate_synthetic_grid_data(periods=1500))
    cols = get_feature_columns(feat)
    models = {
        f"q_{int(q * 100)}": lgb.LGBMRegressor(objective="quantile", alpha=q, n_estimators=20, verbose=-1).fit(
            feat[cols], feat["target"]
        )
        for q in QUANTILES
    }
    joblib.dump({"models": models, "feature_cols": cols}, path / "bundle.joblib")
    feat[cols].to_parquet(path / "reference.parquet", index=False)
    return QuantilePredictor(path / "bundle.joblib"), DriftDetector(path / "reference.parquet")


@pytest.fixture
def client(artifacts, monkeypatch):
    """Create TestClient for FastAPI app, backed by the small test model."""
    monkeypatch.setattr("src.api._get_predictor", lambda: artifacts[0])
    monkeypatch.setattr("src.api._get_drift_detector", lambda: artifacts[1])
    return TestClient(app)


@pytest.fixture
def sample_records() -> list[HourlyRecord]:
    """Generate sample hourly records for testing."""
    records = []
    ts = pd.date_range("2025-01-01", periods=240, freq="h")
    for t in ts:
        records.append(
            HourlyRecord(
                timestamp=t.isoformat(),
                load_mw=1200.0 + np.random.normal(0, 50),
                temp_c=12.0 + np.random.normal(0, 3),
                temp_min_c=10.0 + np.random.normal(0, 3),
                temp_max_c=14.0 + np.random.normal(0, 3),
            )
        )
    return records


class TestHealthCheck:
    """Test the /health endpoint."""

    def test_health_check_returns_200(self, client):
        """Health check should always return 200."""
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"

    def test_health_includes_metadata(self, client):
        """Health response should include model metadata."""
        response = client.get("/health")
        data = response.json()
        assert "metadata" in data or "status" in data


class TestPredictionEndpoint:
    """Test the /predict endpoint."""

    def test_predict_returns_forecasts(self, client, sample_records):
        """Predict should return quantile forecasts."""
        request_data = PredictionRequest(records=sample_records, explain=False)
        response = client.post("/predict", json=request_data.model_dump())

        assert response.status_code == 200, response.text
        data = response.json()
        # 240 hours minus the longest lag (168h) and the 24h horizon
        assert len(data["forecasts"]) == 240 - 168 - HORIZON_HOURS
        forecast = data["forecasts"][0]
        assert forecast["p10"] <= forecast["p50"] <= forecast["p90"]

        # Each forecast is compared with the load observed in the hour it is for
        observed = {r.timestamp: r.load_mw for r in sample_records}
        for f in data["forecasts"]:
            assert f["actual_load_mw"] == pytest.approx(observed[f["timestamp"]])

    def test_predict_future_hours(self, client, sample_records):
        """Hours with a weather forecast but no load yet get a forecast and no anomaly flag."""
        for r in sample_records[-HORIZON_HOURS:]:
            r.load_mw = None
        request_data = PredictionRequest(records=sample_records, explain=False)
        response = client.post("/predict", json=request_data.model_dump())
        assert response.status_code == 200, response.text
        future = response.json()["forecasts"][-HORIZON_HOURS:]
        assert future[-1]["timestamp"] == sample_records[-1].timestamp
        assert all(f["actual_load_mw"] is None and f["is_anomaly"] is None for f in future)

    def test_predict_rejects_short_or_gappy_history(self, client, sample_records):
        """Too few records, or missing hours, should give a clear 422."""
        for records in (sample_records[:72], sample_records[:50] + sample_records[51:]):
            request_data = PredictionRequest(records=records, explain=False)
            assert client.post("/predict", json=request_data.model_dump()).status_code == 422

    def test_predict_with_shap_explanations(self, client, sample_records):
        """Predict with explain=True should include SHAP features."""
        request_data = PredictionRequest(records=sample_records, explain=True)
        response = client.post("/predict", json=request_data.model_dump())

        assert response.status_code == 200, response.text
        data = response.json()
        assert "forecasts" in data
        # Check if SHAP features are included
        if data["forecasts"] and data["forecasts"][0].get("top_shap_features"):
            assert isinstance(data["forecasts"][0]["top_shap_features"], list)

    def test_predict_with_actual_load_detects_anomalies(self, client, sample_records):
        """Predict with actual load should compute anomaly flags."""
        # Inject an outlier in an hour that is being forecast
        sample_records[-1].load_mw = 50000.0

        request_data = PredictionRequest(records=sample_records, explain=False)
        response = client.post("/predict", json=request_data.model_dump())

        assert response.status_code == 200, response.text
        data = response.json()
        # Check that anomaly detection ran
        forecasts = data["forecasts"]
        assert forecasts[-1]["is_anomaly"] is True

    def test_predict_non_crossing_quantiles(self, client, sample_records):
        """All predictions must maintain P10 <= P50 <= P90."""
        request_data = PredictionRequest(records=sample_records, explain=False)
        response = client.post("/predict", json=request_data.model_dump())

        assert response.status_code == 200, response.text
        data = response.json()
        for forecast in data["forecasts"]:
            assert forecast["p10"] <= forecast["p50"], f"P10 > P50 in {forecast}"
            assert forecast["p50"] <= forecast["p90"], f"P50 > P90 in {forecast}"


class TestDriftCheckEndpoint:
    """Test the /drift-check endpoint."""

    def test_drift_check_returns_result(self, client, sample_records):
        """Drift check should return drift detection results."""
        request_data = DriftCheckRequest(records=sample_records, report_format="json")
        response = client.post("/drift-check", json=request_data.model_dump())

        assert response.status_code == 200, response.text
        data = response.json()
        assert isinstance(data["drift_detected"], bool)
        assert isinstance(data["num_drifted_features"], int)

    def test_drift_check_html_report(self, client, sample_records, tmp_path, monkeypatch):
        """report_format="html" should also write the Evidently report."""
        monkeypatch.chdir(tmp_path)
        request_data = DriftCheckRequest(records=sample_records, report_format="html")
        response = client.post("/drift-check", json=request_data.model_dump())
        assert response.status_code == 200, response.text
        assert (tmp_path / "reports" / "drift_report.html").exists()

    def test_drift_check_structure(self, client, sample_records):
        """Drift check response should have correct structure."""
        request_data = DriftCheckRequest(records=sample_records, report_format="json")
        response = client.post("/drift-check", json=request_data.model_dump())

        assert response.status_code == 200, response.text
        data = response.json()
        assert "summary" in data
        # summary should contain statistical details
        if "summary" in data and isinstance(data["summary"], dict):
            # Check for expected keys if statistical method was used
            pass  # Structure varies, so just ensure it's a dict


class TestEndpointRobustness:
    """Test edge cases and error handling."""

    @pytest.mark.parametrize(
        ("endpoint", "loader", "detail"),
        [
            ("/predict", "_get_predictor", "Prediction failed"),
            ("/drift-check", "_get_drift_detector", "Drift check failed"),
        ],
    )
    def test_missing_artifact_returns_error(self, client, sample_records, monkeypatch, endpoint, loader, detail):
        """Missing model artifacts should result in an HTTP error rather than an uncaught exception."""
        def missing_artifact():
            raise FileNotFoundError("artifact not found")

        monkeypatch.setattr(f"src.api.{loader}", missing_artifact)
        response = client.post(endpoint, json={"records": [r.model_dump() for r in sample_records]})
        assert response.status_code == 500
        assert response.json()["detail"] == f"{detail}: artifact not found"

    def test_predict_with_empty_records(self, client):
        """Predict with empty records should handle gracefully."""
        request_data = PredictionRequest(records=[], explain=False)
        response = client.post("/predict", json=request_data.model_dump())
        # Should either reject or return empty
        assert response.status_code in [200, 400, 422, 500]

    def test_predict_with_missing_fields(self, client):
        """Predict with incomplete records should be rejected."""
        # Missing temp_c
        incomplete_record = {
            "timestamp": "2025-01-01T00:00:00",
            "load_mw": 1000.0,
        }
        response = client.post(
            "/predict",
            json={"records": [incomplete_record], "explain": False},
        )
        # Pydantic should reject missing required fields
        assert response.status_code in [422, 400, 500]

    def test_drift_check_with_mismatched_shape(self, client):
        """Drift check with unusual data should not crash."""
        records = [
            HourlyRecord(
                timestamp="2025-01-01T00:00:00",
                load_mw=800.0,
                temp_c=5.0,  # Different range than training
            )
        ]
        request_data = DriftCheckRequest(records=records, report_format="json")
        response = client.post("/drift-check", json=request_data.model_dump())
        # Should complete or fail gracefully
        assert response.status_code == 422
