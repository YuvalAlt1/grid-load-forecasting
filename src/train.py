from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_pinball_loss
from sklearn.model_selection import TimeSeriesSplit

from src.data_loader import load_or_create_dataset
from src.features import HORIZON_HOURS, TARGET_COL, build_features

MODELS_DIR = Path("models")
QUANTILES = [0.1, 0.5, 0.9]


def smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    return float(np.mean(np.where(denom == 0, 0.0, np.abs(y_true - y_pred) / denom)) * 100.0)


def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred) / np.abs(y_true)) * 100.0)


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    excluded = {"timestamp", TARGET_COL, "target"}
    return [c for c in df.columns if c not in excluded]


def train_and_evaluate(n_splits: int = 12) -> dict:
    raw_df, data_source = load_or_create_dataset()
    feat_df = build_features(raw_df, is_train=True)
    feature_cols = get_feature_columns(feat_df)

    X = feat_df[feature_cols]
    y = feat_df["target"].to_numpy()

    # Seasonal naive baselines. Row t predicts t+24h, so the same hour one week before
    # the target is load[t-144h], and the same hour one day before it is load[t].
    naive_7d = feat_df[TARGET_COL].shift(7 * 24 - HORIZON_HOURS).to_numpy()
    naive_1d = feat_df[TARGET_COL].to_numpy()

    # Expanding-window walk-forward cross-validation: 12 folds of 30 days cover all seasons.
    # The gap drops training rows whose target falls inside the test period.
    tscv = TimeSeriesSplit(n_splits=n_splits, test_size=24 * 30, gap=HORIZON_HOURS)

    cv_metrics = {
        "naive_7d_mae": [],
        "naive_7d_mape": [],
        "naive_1d_mae": [],
        "naive_1d_mape": [],
        "lgb_p50_mae": [],
        "lgb_p50_mape": [],
        "lgb_p50_smape": [],
        "pinball_p10": [],
        "pinball_p50": [],
        "pinball_p90": [],
        "picp_80": [],
    }

    for fold, (train_idx, test_idx) in enumerate(tscv.split(X), start=1):
        X_train, y_train = X.iloc[train_idx], y[train_idx]
        X_test, y_test = X.iloc[test_idx], y[test_idx]

        for name, naive in (("naive_7d", naive_7d), ("naive_1d", naive_1d)):
            cv_metrics[f"{name}_mae"].append(mean_absolute_error(y_test, naive[test_idx]))
            cv_metrics[f"{name}_mape"].append(mape(y_test, naive[test_idx]))

        preds = {}
        for q in QUANTILES:
            model = lgb.LGBMRegressor(
                objective="quantile",
                alpha=q,
                n_estimators=300,
                learning_rate=0.05,
                num_leaves=31,
                subsample_for_bin=50000,
                random_state=42,
                verbose=-1,
            )
            model.fit(X_train, y_train)
            preds[q] = model.predict(X_test)

        # Enforce non-crossing quantiles
        p10 = np.minimum(preds[0.1], preds[0.5])
        p50 = preds[0.5]
        p90 = np.maximum(preds[0.9], preds[0.5])

        cv_metrics["lgb_p50_mae"].append(mean_absolute_error(y_test, p50))
        cv_metrics["lgb_p50_mape"].append(mape(y_test, p50))
        cv_metrics["lgb_p50_smape"].append(smape(y_test, p50))
        cv_metrics["pinball_p10"].append(mean_pinball_loss(y_test, p10, alpha=0.1))
        cv_metrics["pinball_p50"].append(mean_pinball_loss(y_test, p50, alpha=0.5))
        cv_metrics["pinball_p90"].append(mean_pinball_loss(y_test, p90, alpha=0.9))

        # Prediction Interval Coverage Probability (target = 0.80 for [P10, P90])
        in_interval = (y_test >= p10) & (y_test <= p90)
        cv_metrics["picp_80"].append(float(np.mean(in_interval)))

    summary = {k: round(float(np.mean(v)), 3) for k, v in cv_metrics.items()}

    # Fit final production quantile models on full dataset & measure inference latency
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    final_models = {}
    for q in QUANTILES:
        model = lgb.LGBMRegressor(
            objective="quantile",
            alpha=q,
            n_estimators=350,
            learning_rate=0.05,
            num_leaves=31,
            random_state=42,
            verbose=-1,
        )
        model.fit(X, y)
        final_models[f"q_{int(q * 100)}"] = model

    # Benchmark single-batch (24h) inference latency
    sample_batch = X.tail(24)
    t0 = time.perf_counter()
    for m in final_models.values():
        _ = m.predict(sample_batch)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    artifact_bundle = {
        "models": final_models,
        "feature_cols": feature_cols,
        "metrics": summary,
        "inference_latency_ms_24h": latency_ms,
    }
    joblib.dump(artifact_bundle, MODELS_DIR / "quantile_lgbm_bundle.joblib")

    # Save reference feature distribution for drift monitoring
    X.tail(24 * 60).to_parquet(MODELS_DIR / "reference_features.parquet", index=False)

    report = {
        "data_source": data_source,
        "cv_folds": n_splits,
        "test_period": [str(feat_df["timestamp"].iloc[i] + pd.Timedelta(hours=HORIZON_HOURS)) for i in (-n_splits * 720, -1)],
        "cv_metrics": summary,
        "inference_latency_ms_24h": latency_ms,
        "num_training_rows": len(X),
        "num_features": len(feature_cols),
    }
    (MODELS_DIR / "metrics.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    results = train_and_evaluate()
    print(json.dumps(results, indent=2))