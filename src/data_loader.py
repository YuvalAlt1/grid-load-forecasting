from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_DATA_PATH = Path("data/hourly_load.parquet")
GEFCOM_CANDIDATE_DIRS = [
    Path("data/GEFCom2014 Data/GEFCom2014-L-V2"),
    Path("GEFCom2014 Data/GEFCom2014-L-V2"),
]


def _parse_gefcom_timestamp(series: pd.Series) -> pd.Series:
    """Parse GEFCom2014 timestamps (handles 'MMDDYYYY H:MM' and standard ISO formats)."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return pd.to_datetime(series)
    s = series.astype(str).str.strip()
    parsed = pd.to_datetime(s, format="%m%d%Y %H:%M", errors="coerce")
    if parsed.isna().mean() > 0.1:
        parsed = pd.to_datetime(s, errors="coerce")
    return parsed


def parse_gefcom2014_load(gefcom_dir: Path) -> pd.DataFrame:
    """
    Read Excel workbooks inside GEFCom2014-L-V2, extract hourly LOAD and
    weather station temperatures (w1..w25), deduplicate overlapping task files,
    and return a clean hourly DataFrame.
    """
    xlsx_files = sorted(gefcom_dir.rglob("*.xlsx"))
    if not xlsx_files:
        raise FileNotFoundError(f"No .xlsx files found under {gefcom_dir}")

    frames: list[pd.DataFrame] = []
    for file_path in xlsx_files:
        if file_path.name.startswith("~$"):  # skip temporary Excel lock files
            continue
        xl = pd.ExcelFile(file_path, engine="openpyxl")
        for sheet in xl.sheet_names:
            df_sheet = xl.parse(sheet)
            df_sheet.columns = [str(c).strip() for c in df_sheet.columns]
            if "LOAD" not in df_sheet.columns or "TIMESTAMP" not in df_sheet.columns:
                continue

            weather_cols = [
                c for c in df_sheet.columns
                if c.lower().startswith("w") and c[1:].isdigit()
            ]
            if not weather_cols:
                continue

            sub = pd.DataFrame()
            sub["timestamp"] = _parse_gefcom_timestamp(df_sheet["TIMESTAMP"])
            sub["load_mw"] = pd.to_numeric(df_sheet["LOAD"], errors="coerce")

            # GEFCom2014 temperatures are in °F -> convert to °C
            weather_f = df_sheet[weather_cols].apply(pd.to_numeric, errors="coerce")
            weather_c = (weather_f - 32.0) * (5.0 / 9.0)
            sub["temp_c"] = weather_c.mean(axis=1)
            sub["temp_min_c"] = weather_c.min(axis=1)
            sub["temp_max_c"] = weather_c.max(axis=1)

            # Keep rows where actual historical LOAD is recorded
            sub = sub.dropna(subset=["timestamp", "load_mw", "temp_c"])
            frames.append(sub)

    if not frames:
        raise ValueError(f"No valid LOAD + weather sheets parsed from {gefcom_dir}")

    combined = (
        pd.concat(frames, ignore_index=True)
        .sort_values("timestamp")
        .drop_duplicates(subset=["timestamp"], keep="last")
        .reset_index(drop=True)
    )
    return combined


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
) -> pd.DataFrame:
    """Load cached Parquet, parse raw GEFCom2014-L-V2 Excel files, or fall back to synthetic data."""
    if parquet_path.exists():
        print(f"Loaded cached dataset from {parquet_path}")
        return pd.read_parquet(parquet_path).sort_values("timestamp").reset_index(drop=True)

    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    target_dir = gefcom_dir or next((p for p in GEFCOM_CANDIDATE_DIRS if p.exists()), None)

    if target_dir is not None and target_dir.exists():
        print(f"Parsing GEFCom2014 Excel files from {target_dir}...")
        df = parse_gefcom2014_load(target_dir)
    else:
        print("GEFCom2014 directory not found; generating synthetic dataset...")
        df = generate_synthetic_grid_data()

    df.to_parquet(parquet_path, index=False)
    return df