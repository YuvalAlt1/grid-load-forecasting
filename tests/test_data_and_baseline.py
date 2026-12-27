"""Tests for the GEFCom2014 parser and the seasonal naive baseline."""

import numpy as np
import pandas as pd
import pytest

from src.data_loader import (
    generate_synthetic_grid_data,
    load_or_create_dataset,
    parse_gefcom2014_load,
)
from src.features import HORIZON_HOURS, TARGET_COL, build_features


def _write_gefcom(root, months=16):
    """Write files in the GEFCom2014-L_V2 layout: 15 task files, then the solution."""
    start = pd.Timestamp("2001-01-01 01:00")
    for i in range(1, months + 1):
        end = pd.Timestamp("2001-01-01") + pd.DateOffset(months=i)
        ts = pd.date_range(start, end, freq="h")
        start = end + pd.Timedelta(hours=1)
        df = pd.DataFrame({"ZONEID": 1, "TIMESTAMP": [f"{t.month}{t.day}{t.year} {t.hour}:00" for t in ts], "LOAD": 100.0})
        for w in range(1, 26):
            df[f"w{w}"] = 50
        if i < months:
            (root / f"Task {i}").mkdir(parents=True)
            df.to_csv(root / f"Task {i}" / f"L{i}-train.csv", index=False)
        else:
            out = root / "Solution to Task 15"
            out.mkdir()
            df[["ZONEID", "TIMESTAMP", "LOAD"]].to_csv(out / "solution15_L.csv", index=False)
            df.drop(columns=["ZONEID", "TIMESTAMP"]).to_csv(out / "solution15_L_temperature.csv", index=False)


def test_parser_resolves_ambiguous_dates(tmp_path):
    """"1112001" is both Jan 11 and Nov 1: the result must still be continuous and hourly."""
    _write_gefcom(tmp_path)
    df = parse_gefcom2014_load(tmp_path)
    assert df["timestamp"].iloc[0] == pd.Timestamp("2001-01-01 01:00")
    assert (df["timestamp"].diff().iloc[1:] == pd.Timedelta(hours=1)).all()
    assert df["temp_c"].iloc[0] == pytest.approx(10.0)


def test_parser_rejects_missing_hours(tmp_path):
    _write_gefcom(tmp_path)
    path = tmp_path / "Task 3" / "L3-train.csv"
    pd.read_csv(path).drop(index=5).to_csv(path, index=False)
    with pytest.raises(ValueError, match="missing hours"):
        parse_gefcom2014_load(tmp_path)


def test_synthetic_data_is_labelled_and_not_cached(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _, source = load_or_create_dataset()
    assert source == "synthetic"
    assert not list(tmp_path.rglob("*.parquet"))


def test_weekly_baseline_is_exactly_seven_days_before_target():
    raw = generate_synthetic_grid_data(periods=600)
    raw["load_mw"] = np.arange(600.0)
    feat = build_features(raw)
    baseline = feat[TARGET_COL].shift(7 * 24 - HORIZON_HOURS)
    assert (feat["target"] - baseline).dropna().eq(7 * 24).all()
