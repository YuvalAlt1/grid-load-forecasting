"""Data drift detection using Evidently AI and statistical tests."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset
from scipy import stats

MODELS_DIR = Path("models")
REPORTS_DIR = Path("reports")


class DriftDetector:
    """Compare incoming features against reference distribution."""

    def __init__(self, reference_path: Path = MODELS_DIR / "reference_features.parquet"):
        """Load reference feature distribution."""
        if not reference_path.exists():
            raise FileNotFoundError(f"Reference features not found at {reference_path}")
        self.reference_df = pd.read_parquet(reference_path)

    def detect_drift_evidently(
        self,
        current_df: pd.DataFrame,
        html_report_path: Path | None = None,
    ) -> dict:
        """
        Run Evidently AI DataDriftPreset on current batch vs. reference.

        Returns:
            Dict with drift summary and per-feature metrics
        """
        report = Report(metrics=[DataDriftPreset()])
        cols = list(self.reference_df.columns)
        snapshot = report.run(current_data=current_df[cols], reference_data=self.reference_df)

        result = {
            "num_reference_rows": len(self.reference_df),
            "num_current_rows": len(current_df),
            "num_features": len(self.reference_df.columns),
        }

        # Extract drift results (structure depends on Evidently version)
        drift_metrics = snapshot.dict()
        result["raw_metrics"] = drift_metrics

        if html_report_path:
            REPORTS_DIR.mkdir(parents=True, exist_ok=True)
            snapshot.save_html(str(html_report_path))
            result["report_path"] = str(html_report_path)

        return result

    def detect_drift_statistical(
        self,
        current_df: pd.DataFrame,
        threshold_psi: float = 0.1,
        threshold_ks: float = 0.05,
    ) -> dict:
        """
        Statistical drift detection using Kolmogorov-Smirnov and Population Stability Index.

        Args:
            current_df: Current batch features
            threshold_psi: PSI threshold (>0.1 indicates drift)
            threshold_ks: KS p-value threshold (<0.05 indicates drift)

        Returns:
            Dict with feature-level drift flags and test statistics
        """
        result = {
            "num_reference_rows": len(self.reference_df),
            "num_current_rows": len(current_df),
            "drifted_features": [],
            "feature_statistics": {},
        }

        common_cols = set(self.reference_df.columns) & set(current_df.columns)

        for col in common_cols:
            ref_vals = self.reference_df[col].dropna().to_numpy()
            curr_vals = current_df[col].dropna().to_numpy()

            if len(ref_vals) == 0 or len(curr_vals) == 0:
                continue

            # KS test
            ks_stat, ks_pval = stats.ks_2samp(ref_vals, curr_vals)
            is_drifted_ks = ks_pval < threshold_ks

            # PSI
            psi = _compute_psi(ref_vals, curr_vals)
            is_drifted_psi = psi > threshold_psi

            is_drifted = bool(is_drifted_ks or is_drifted_psi)
            if is_drifted:
                result["drifted_features"].append(col)

            result["feature_statistics"][col] = {
                "ks_statistic": float(ks_stat),
                "ks_pvalue": float(ks_pval),
                "psi": float(psi),
                "is_drifted": is_drifted,
            }

        result["num_drifted_features"] = len(result["drifted_features"])
        result["drift_detected"] = len(result["drifted_features"]) > 0

        return result

    def run_full_drift_check(
        self,
        current_df: pd.DataFrame,
        html_report_path: Path | None = None,
        method: str = "statistical",
    ) -> dict:
        """
        Run drift detection and optionally save HTML report.

        Args:
            current_df: Current batch features
            html_report_path: Optional path to save Evidently HTML report
            method: 'evidently', 'statistical', or 'both'

        Returns:
            Comprehensive drift report
        """
        result = {
            "timestamp": pd.Timestamp.now().isoformat(),
            "method": method,
        }

        if method in {"statistical", "both"}:
            stat_result = self.detect_drift_statistical(current_df)
            result["statistical"] = stat_result

        if method in {"evidently", "both"}:
            try:
                evid_result = self.detect_drift_evidently(current_df, html_report_path=html_report_path)
                result["evidently"] = evid_result
            except (RuntimeError, ValueError, AttributeError) as e:
                result["evidently_error"] = str(e)

        return result


def _compute_psi(reference: np.ndarray, current: np.ndarray, n_bins: int = 20) -> float:
    """
    Compute Population Stability Index (PSI).

    PSI = sum((% current - % reference) * ln(% current / % reference))
    """
    # Determine bins from reference
    min_val = min(reference.min(), current.min())
    max_val = max(reference.max(), current.max())
    bins = np.linspace(min_val, max_val, n_bins + 1)

    ref_counts = np.histogram(reference, bins=bins)[0] + 1e-6  # Avoid division by zero
    curr_counts = np.histogram(current, bins=bins)[0] + 1e-6

    ref_pct = ref_counts / ref_counts.sum()
    curr_pct = curr_counts / curr_counts.sum()

    psi = np.sum((curr_pct - ref_pct) * np.log(curr_pct / ref_pct))
    return float(psi)


def save_drift_report_json(drift_result: dict, output_path: Path = REPORTS_DIR / "drift_report.json") -> None:
    """Persist drift detection results as JSON."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(drift_result, f, indent=2, default=str)
