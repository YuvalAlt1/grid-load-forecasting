import numpy as np
import pandas as pd
from src.features import build_features


def _make_sample_df(n_hours: int = 300) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    return pd.DataFrame(
        {
            "timestamp": pd.date_range("2025-01-01", periods=n_hours, freq="h"),
            "load_mw": 1000.0 + rng.normal(0, 50, size=n_hours),
            "temp_c": 15.0 + rng.normal(0, 5, size=n_hours),
        }
    )


def test_no_future_load_leakage():
    """Modifying future load after time t must not alter features computed at time t."""
    df_orig = _make_sample_df(300)
    df_perturbed = df_orig.copy()

    # Corrupt load values from index 220 onward
    df_perturbed.loc[220:, "load_mw"] = 999999.0

    feat_orig = build_features(df_orig, is_train=False)
    feat_pert = build_features(df_perturbed, is_train=False)

    feature_cols = [c for c in feat_orig.columns if c not in {"timestamp", "load_mw"}]

    # Rows up to index 219 must have identical features
    pd.testing.assert_frame_equal(
        feat_orig.loc[:219, feature_cols],
        feat_pert.loc[:219, feature_cols],
    )