from __future__ import annotations

import numpy as np
import pandas as pd

TARGET_COL = "load_mw"
HORIZON_HOURS = 24  # 24-hour ahead forecast target


def build_features(df: pd.DataFrame, is_train: bool = True) -> pd.DataFrame:
    """
    Generate leakage-free calendar, weather, lag, and rolling features
    for multi-horizon (t + 24h) load forecasting.

    Assumes `df` is sorted ascending by a timezone-aware or naive hourly `timestamp`
    and contains `load_mw` and `temp_c`.
    """
    data = df.sort_values("timestamp").copy()
    ts = pd.to_datetime(data["timestamp"])

    # 1. Cyclical calendar features (known at forecast time t + 24h)
    target_ts = ts + pd.Timedelta(hours=HORIZON_HOURS)
    hour = target_ts.dt.hour
    dow = target_ts.dt.dayofweek
    month = target_ts.dt.month

    data["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    data["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    data["dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
    data["dow_cos"] = np.cos(2 * np.pi * dow / 7.0)
    data["month_sin"] = np.sin(2 * np.pi * month / 12.0)
    data["month_cos"] = np.cos(2 * np.pi * month / 12.0)
    data["is_weekend"] = (dow >= 5).astype(int)

    # 2. Domain-specific thermal load features (Heating & Cooling Degree Hours)
    # Assumes weather forecast for t + 24h is aligned or shifted appropriately
    if "temp_c" in data.columns:
        if "temp_min_c" in data.columns and "temp_max_c" in data.columns:
            data["temp_spatial_spread"] = (
                data["temp_max_c"].shift(-HORIZON_HOURS) - data["temp_min_c"].shift(-HORIZON_HOURS)
            )
        temp_target = data["temp_c"].shift(-HORIZON_HOURS)
        data["hdd_18"] = np.maximum(0.0, 18.0 - temp_target)
        data["cdd_22"] = np.maximum(0.0, temp_target - 22.0)
        data["temp_sq"] = temp_target ** 2

    # 3. Strictly backward-looking lags (available at decision time t)
    for lag in [0, 1, 2, 24, 48, 168]:
        data[f"load_lag_{lag}h"] = data[TARGET_COL].shift(lag)

    # 4. Rolling window statistics up to time t
    data["load_roll_mean_24h"] = data[TARGET_COL].rolling(24, min_periods=24).mean()
    data["load_roll_std_24h"] = data[TARGET_COL].rolling(24, min_periods=24).std()
    data["load_roll_mean_168h"] = data[TARGET_COL].rolling(168, min_periods=168).mean()
    data["load_diff_24h"] = data[TARGET_COL] - data[TARGET_COL].shift(24)

    if is_train:
        # Target is actual load 24 hours ahead
        data["target"] = data[TARGET_COL].shift(-HORIZON_HOURS)
        data = data.dropna().reset_index(drop=True)
    else:
        # During inference, keep the latest rows where features are populated
        feature_cols = [c for c in data.columns if c not in {"timestamp", TARGET_COL}]
        data = data.dropna(subset=feature_cols).reset_index(drop=True)

    return data