"""Inference module with anomaly detection and SHAP explainability."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

from src.features import HORIZON_HOURS, build_features

MODELS_DIR = Path("models")


def forecast_timestamps(feat_df: pd.DataFrame) -> pd.Series:
    """Hour each forecast is for: a row built at time t forecasts t + HORIZON_HOURS."""
    return pd.to_datetime(feat_df["timestamp"]) + pd.Timedelta(hours=HORIZON_HOURS)


def align_actuals(raw_df: pd.DataFrame, feat_df: pd.DataFrame, actual_load) -> np.ndarray:
    """Match observed load to the hour being forecast (NaN where not yet observed)."""
    observed = pd.Series(
        np.asarray(actual_load, dtype=float), index=pd.to_datetime(raw_df["timestamp"]).to_numpy()
    )
    return observed.reindex(forecast_timestamps(feat_df).to_numpy()).to_numpy()


class QuantilePredictor:
    """Load quantile regression models and perform inference with anomaly detection."""

    def __init__(self, model_bundle_path: Path = MODELS_DIR / "quantile_lgbm_bundle.joblib"):
        """Load pre-trained quantile models and feature metadata."""
        if not model_bundle_path.exists():
            raise FileNotFoundError(f"Model bundle not found at {model_bundle_path}")

        bundle = joblib.load(model_bundle_path)
        self.models = bundle["models"]
        self.feature_cols = bundle["feature_cols"]
        self.p50_model = self.models["q_50"]

    def predict(
        self,
        df: pd.DataFrame,
        actual_load: pd.Series | np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        """
        Generate P10, P50, P90 quantile forecasts.

        Args:
            df: DataFrame with features built via build_features(..., is_train=False)
            actual_load: Optional observed load values for anomaly detection

        Returns:
            Dict with keys: p10, p50, p90, anomaly_flags, anomaly_severity
        """
        X = df[self.feature_cols].fillna(0.0)

        p10 = self.models["q_10"].predict(X)
        p50 = self.models["q_50"].predict(X)
        p90 = self.models["q_90"].predict(X)

        # Enforce non-crossing quantiles
        p10 = np.minimum(p10, p50)
        p90 = np.maximum(p90, p50)

        result = {"p10": p10, "p50": p50, "p90": p90}

        if actual_load is not None:
            actual = np.asarray(actual_load)
            result["anomaly_flags"] = (actual < p10) | (actual > p90)
            result["anomaly_severity"] = self._compute_severity(actual, p10, p50, p90)

        return result

    @staticmethod
    def _compute_severity(actual: np.ndarray, p10: np.ndarray, p50: np.ndarray, p90: np.ndarray) -> np.ndarray:
        """
        Compute normalized anomaly severity (0.0 = within interval, 1.0 = extreme).
        """
        interval_width = p90 - p10
        with np.errstate(divide="ignore", invalid="ignore"):
            below_lower = np.maximum(0.0, p10 - actual) / interval_width
            above_upper = np.maximum(0.0, actual - p90) / interval_width
        severity = np.minimum(1.0, np.maximum(below_lower, above_upper))
        return severity

    def explain(self, df: pd.DataFrame, top_k: int = 3) -> dict[str, list[tuple[str, float]]]:
        """
        Compute SHAP feature attributions for P50 prediction.

        Returns:
            Dict mapping row index to list of (feature_name, shap_value) tuples
        """
        X = df[self.feature_cols].fillna(0.0)
        explainer = shap.TreeExplainer(self.p50_model)
        shap_values = explainer.shap_values(X)

        # For single-output tree model, shap_values is 2D (n_samples, n_features)
        if isinstance(shap_values, list):
            shap_values = shap_values[0] if len(shap_values) > 0 else shap_values

        result = {}
        for idx in range(len(X)):
            abs_shap = np.abs(shap_values[idx])
            top_idx = np.argsort(abs_shap)[-top_k:][::-1]
            result[str(idx)] = [
                (self.feature_cols[i], float(shap_values[idx, i]))
                for i in top_idx
            ]

        return result


def run_inference_pipeline(
    df: pd.DataFrame,
    actual_load: pd.Series | np.ndarray | None = None,
    explain: bool = False,
) -> dict:
    """
    End-to-end inference: features -> predictions -> anomaly detection -> explanations.

    Args:
        df: Raw DataFrame with timestamp, load_mw, temp_c columns
        actual_load: Optional observed load, one value per row of df, for anomaly flagging
        explain: If True, compute SHAP explanations (slower)

    Returns:
        Structured result dict with predictions, anomalies, and optionally SHAP values
    """
    feat_df = build_features(df, is_train=False)
    predictor = QuantilePredictor()
    if actual_load is not None:
        actual_load = align_actuals(df, feat_df, actual_load)
    pred = predictor.predict(feat_df, actual_load=actual_load)

    result = {
        "predictions": {
            "p10": pred["p10"].tolist(),
            "p50": pred["p50"].tolist(),
            "p90": pred["p90"].tolist(),
        },
        "num_predictions": len(pred["p10"]),
    }

    if "anomaly_flags" in pred:
        result["anomalies"] = {
            "flags": pred["anomaly_flags"].tolist(),
            "severity": pred["anomaly_severity"].tolist(),
            "num_anomalies": int(np.sum(pred["anomaly_flags"])),
        }

    if explain:
        explanations = predictor.explain(feat_df, top_k=3)
        result["top_shap_features"] = explanations

    return result
