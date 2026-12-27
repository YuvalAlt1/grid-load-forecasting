from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_DATA_PATH = Path("data/gefcom2014_load.parquet")
GEFCOM_CANDIDATE_DIRS = [
    Path("data/GEFCom2014 Data/GEFCom2014-L_V2/Load"),
    Path("GEFCom2014 Data/GEFCom2014-L_V2/Load"),
]
GEFCOM_START = "2001-01-01 01:00"
GEFCOM_TASKS = 15


def parse_gefcom2014_load(gefcom_dir: Path) -> pd.DataFrame:
    """
    Read the GEFCom2014 load-track CSVs (Tasks 1-15 plus the Task 15 solution)
    and return one continuous hourly DataFrame.

    The raw timestamps are not zero-padded, so "1112010" can mean Jan 11 or Nov 1.
    The files are consecutive and hourly, so timestamps are rebuilt by position and
    then checked against the raw strings.
    """
    frames = [
        pd.read_csv(gefcom_dir / f"Task {i}" / f"L{i}-train.csv")
        for i in range(1, GEFCOM_TASKS + 1)
    ]
    solution_dir = gefcom_dir / "Solution to Task 15"
    solution = pd.read_csv(solution_dir / "solution15_L_temperature.csv")
    solution["TIMESTAMP"] = pd.read_csv(solution_dir / "solution15_L.csv")["TIMESTAMP"]
    raw = pd.concat([*frames, solution], ignore_index=True)

    ts = pd.Series(pd.date_range(GEFCOM_START, periods=len(raw), freq="h"))
    expected = [f"{t.month}{t.day}{t.year} {t.hour}:00" for t in ts]
    if not raw["TIMESTAMP"].eq(expected).all():
        raise ValueError(f"Unexpected or missing hours in GEFCom2014 files under {gefcom_dir}")

    # 25 weather stations, °F -> °C
    stations = (raw[[f"w{i}" for i in range(1, 26)]] - 32.0) * (5.0 / 9.0)
    data = pd.DataFrame(
        {
            "timestamp": ts,
            "load_mw": raw["LOAD"],
            "temp_c": stations.mean(axis=1),
            "temp_min_c": stations.min(axis=1),
            "temp_max_c": stations.max(axis=1),
        }
    )
    # Load is only published from 2005 onwards
    return data.dropna().reset_index(drop=True)


def generate_synthetic_grid_data(
    start: str = "2023-01-01",
    periods: int = 24 * 365 * 2,
    seed: int = 42,
) -> pd.DataFrame:
    """Fallback synthetic generator for CI environments without local GEFCom files."""
    rng = np.random.default_rng(seed)
    ts = pd.date_range(start=start, periods=periods, freq="h")
    hour = ts.hour.to_numpy()
    dayofyear = ts.dayofyear.to_numpy()
    is_weekend = (ts.dayofweek >= 5).astype(float)

    annual_temp = 18.0 + 11.0 * np.sin(2 * np.pi * (dayofyear - 110) / 365.0)
    diurnal_temp = 4.5 * np.sin(2 * np.pi * (hour - 9) / 24.0)
    weather_noise = pd.Series(rng.normal(0, 1.5, periods)).rolling(12, min_periods=1).mean().to_numpy()
    temp_c = annual_temp + diurnal_temp + weather_noise * 2.5

    hdd = np.maximum(0.0, 18.0 - temp_c)
    cdd = np.maximum(0.0, temp_c - 22.0)
    thermal_load = 22.0 * (hdd ** 1.15) + 32.0 * (cdd ** 1.25)
    diurnal_load = (
        180.0 * np.sin(2 * np.pi * (hour - 7) / 24.0)
        + 95.0 * np.sin(4 * np.pi * (hour - 16) / 24.0)
    )
    load_mw = 1400.0 + thermal_load + diurnal_load - 160.0 * is_weekend + rng.normal(0, 35.0, periods)

    return pd.DataFrame(
        {
            "timestamp": ts,
            "load_mw": np.round(load_mw, 2),
            "temp_c": np.round(temp_c, 2),
            "temp_min_c": np.round(temp_c - 1.5, 2),
            "temp_max_c": np.round(temp_c + 1.5, 2),
        }
    )


def load_or_create_dataset(
    parquet_path: Path = DEFAULT_DATA_PATH,
    gefcom_dir: Path | None = None,
) -> tuple[pd.DataFrame, str]:
    """
    Return (data, source), where source is "GEFCom2014" or "synthetic".

    Only real data is cached, so a synthetic run can never be mistaken for a real one.
    """
    if parquet_path.exists():
        print(f"Loaded cached GEFCom2014 dataset from {parquet_path}")
        return pd.read_parquet(parquet_path), "GEFCom2014"

    target_dir = gefcom_dir or next((p for p in GEFCOM_CANDIDATE_DIRS if p.exists()), None)
    if target_dir is None:
        print("WARNING: GEFCom2014 not found; using SYNTHETIC data. Do not report these metrics.")
        return generate_synthetic_grid_data(), "synthetic"

    print(f"Parsing GEFCom2014 CSV files from {target_dir}...")
    df = parse_gefcom2014_load(target_dir)
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(parquet_path, index=False)
    return df, "GEFCom2014"
