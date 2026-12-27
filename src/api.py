"""FastAPI microservice for load forecasting predictions and drift monitoring."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.features import HORIZON_HOURS, build_features
from src.monitor import DriftDetector
from src.predict import QuantilePredictor, align_actuals, forecast_timestamps

app = FastAPI(
    title="Grid Load Forecasting",
    description="Quantile regression forecasts with anomaly detection and drift monitoring",
    version="1.0.0",
)

MODELS_DIR = Path("models")
MIN_RECORDS = 168 + HORIZON_HOURS + 1  # longest lag + forecast horizon
_predictor: QuantilePredictor | None = None
_drift_detector: DriftDetector | None = None
_model_metadata: dict | None = None


def _load_model_metadata() -> dict:
    """Load model metadata from training report."""
    metrics_path = MODELS_DIR / "metrics.json"
    if not metrics_path.exists():
        return {"status": "no_metadata"}
    with open(metrics_path) as f:
        return json.load(f)


def _get_predictor() -> QuantilePredictor:
    global _predictor
    if _predictor is None:
        _predictor = QuantilePredictor()
    return _predictor


def _get_drift_detector() -> DriftDetector:
    global _drift_detector
    if _drift_detector is None:
        _drift_detector = DriftDetector()
    return _drift_detector


def _get_metadata() -> dict:
    global _model_metadata
    if _model_metadata is None:
        _model_metadata = _load_model_metadata()
    return _model_metadata


# ============================================================================
# Pydantic Models
# ============================================================================


class HourlyRecord(BaseModel):
    """Single hourly load and weather record."""

    timestamp: str = Field(..., description="ISO 8601 timestamp")
    load_mw: float | None = Field(None, description="Observed load (MW); leave out for future hours")
    temp_c: float = Field(..., description="Temperature (°C); use the weather forecast for future hours")
    temp_min_c: float | None = Field(None, description="Min temperature (°C)")
    temp_max_c: float | None = Field(None, description="Max temperature (°C)")


class PredictionRequest(BaseModel):
    """Request for quantile forecasts."""

    records: list[HourlyRecord] = Field(..., description="List of hourly records")
    explain: bool = Field(False, description="If True, return top SHAP features")


class QuantileForecast(BaseModel):
    """Quantile forecast for a single hour."""

    timestamp: str
    p10: float = Field(..., description="10th percentile (lower bound)")
    p50: float = Field(..., description="Median forecast")
    p90: float = Field(..., description="90th percentile (upper bound)")
    actual_load_mw: float | None = None
    is_anomaly: bool | None = None
    anomaly_severity: float | None = None
    top_shap_features: list[tuple[str, float]] | None = None


class PredictionResponse(BaseModel):
    """Response with quantile forecasts and anomaly flags."""

    forecasts: list[QuantileForecast]
    summary: dict = Field(default_factory=dict)


class DriftCheckRequest(BaseModel):
    """Request for drift detection."""

    records: list[HourlyRecord] = Field(..., description="Batch of hourly records")
    report_format: str = Field("json", description="'json' or 'html'")


class DriftCheckResponse(BaseModel):
    """Response with drift detection results."""

    drift_detected: bool
    num_drifted_features: int
    drifted_features: list[str]
    summary: dict


def _records_to_frame(records: list[HourlyRecord]) -> pd.DataFrame:
    """Validate a batch and return it as an hourly DataFrame."""
    df = pd.DataFrame([r.model_dump() for r in records])
    if len(df) < MIN_RECORDS:
        raise HTTPException(422, f"At least {MIN_RECORDS} consecutive hourly records are needed, got {len(df)}")
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    if not (df["timestamp"].diff().iloc[1:] == pd.Timedelta(hours=1)).all():
        raise HTTPException(422, "Records must be hourly with no gaps or duplicates")
    if df[["temp_min_c", "temp_max_c"]].isna().any().any():
        raise HTTPException(422, "temp_min_c and temp_max_c are needed for every record")
    df["load_mw"] = df["load_mw"].astype(float)
    return df


# ============================================================================
# Endpoints
# ============================================================================


@app.get("/health")
async def health_check() -> dict:
    """
    Health check endpoint.

    Returns:
        Status and model metadata
    """
    metadata = _get_metadata()
    return {
        "status": "healthy",
        "model_loaded": (MODELS_DIR / "quantile_lgbm_bundle.joblib").exists(),
        "metadata": metadata,
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest) -> PredictionResponse:
    """
    Generate P10/P50/P90 forecasts with optional anomaly detection and SHAP explanations.

    Args:
        request: PredictionRequest with hourly records

    Returns:
        Quantile forecasts with anomaly flags and optional SHAP values
    """
    try:
        df = _records_to_frame(request.records)
        predictor = _get_predictor()
        feat_df = build_features(df, is_train=False)
        if feat_df.empty:
            raise HTTPException(422, "Not enough observed load history to make a forecast")
        actual_load = align_actuals(df, feat_df, df["load_mw"])
        observed = ~np.isnan(actual_load)
        target_ts = forecast_timestamps(feat_df)
        pred = predictor.predict(feat_df, actual_load=actual_load)
        pred["anomaly_flags"] = pred["anomaly_flags"] & observed

        # Optionally compute SHAP explanations
        shap_values = None
        if request.explain:
            shap_dict = predictor.explain(feat_df, top_k=3)
            shap_values = shap_dict

        # Build response
        forecasts: list[QuantileForecast] = []
        for i in range(len(pred["p10"])):
            forecast = QuantileForecast(
                timestamp=target_ts.iloc[i].isoformat(),
                p10=float(pred["p10"][i]),
                p50=float(pred["p50"][i]),
                p90=float(pred["p90"][i]),
                actual_load_mw=float(actual_load[i]) if observed[i] else None,
                is_anomaly=bool(pred["anomaly_flags"][i]) if observed[i] else None,
                anomaly_severity=float(pred["anomaly_severity"][i]) if observed[i] else None,
                top_shap_features=shap_values.get(str(i), None) if shap_values else None,
            )
            forecasts.append(forecast)

        summary = {
            "num_forecasts": len(forecasts),
            "num_anomalies": int(np.sum(pred["anomaly_flags"])),
        }

        return PredictionResponse(forecasts=forecasts, summary=summary)

    except (ValueError, KeyError, AttributeError, FileNotFoundError) as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {e!s}")


@app.post("/drift-check", response_model=DriftCheckResponse)
async def drift_check(request: DriftCheckRequest) -> DriftCheckResponse:
    """
    Detect data drift in a batch of features against reference distribution.

    Args:
        request: DriftCheckRequest with hourly records

    Returns:
        Drift detection results with feature-level statistics
    """
    try:
        feat_df = build_features(_records_to_frame(request.records), is_train=False)

        # Run drift detection
        detector = _get_drift_detector()
        drift_result = detector.detect_drift_statistical(feat_df)

        # Optionally save HTML report
        html_path = None
        if request.report_format == "html":
            html_path = Path("reports") / "drift_report.html"
            try:
                detector.detect_drift_evidently(feat_df, html_report_path=html_path)
            except RuntimeError:
                pass  # Evidently might not be fully configured

        return DriftCheckResponse(
            drift_detected=drift_result.get("drift_detected", False),
            num_drifted_features=drift_result.get("num_drifted_features", 0),
            drifted_features=drift_result.get("drifted_features", []),
            summary=drift_result,
        )

    except (ValueError, KeyError, AttributeError, FileNotFoundError) as e:
        raise HTTPException(status_code=500, detail=f"Drift check failed: {e!s}")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
