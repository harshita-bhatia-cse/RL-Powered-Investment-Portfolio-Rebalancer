"""Offline parser for NSE CM-UDiFF equity Bhavcopy CSV files."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.data.india_stock_universe import INDIA_PPO_SYMBOLS


NSE_BHAVCOPY_REQUIRED_COLUMNS = (
    "TradDt",
    "Sgmt",
    "FinInstrmTp",
    "TckrSymb",
    "SctySrs",
    "OpnPric",
    "HghPric",
    "LwPric",
    "ClsPric",
    "TtlTradgVol",
)

NSE_TO_PROJECT_SYMBOL = {
    "RELIANCE": "RELIANCE.NS",
    "TCS": "TCS.NS",
    "INFY": "INFY.NS",
    "HDFCBANK": "HDFCBANK.NS",
    "ICICIBANK": "ICICIBANK.NS",
    "SBIN": "SBIN.NS",
}

OUTPUT_COLUMNS = ("Date", "Symbol", "Open", "High", "Low", "Close", "Volume")
PRICE_COLUMNS = ("Open", "High", "Low", "Close")


def parse_nse_cm_bhavcopy_csv(input_path: str | Path) -> pd.DataFrame:
    """Parse selected NSE CM/STK/EQ rows into the India OHLCV schema."""
    path = Path(input_path)
    try:
        frame = pd.read_csv(path)
    except (OSError, pd.errors.ParserError) as error:
        raise ValueError(f"unable to read NSE Bhavcopy CSV: {path}") from error

    missing_columns = [
        column
        for column in NSE_BHAVCOPY_REQUIRED_COLUMNS
        if column not in frame.columns
    ]
    if missing_columns:
        raise ValueError(
            "unsupported NSE Bhavcopy CSV schema; missing columns: "
            + ", ".join(missing_columns)
        )

    segment = frame["Sgmt"].astype("string").str.strip().str.upper()
    instrument_type = frame["FinInstrmTp"].astype("string").str.strip().str.upper()
    series = frame["SctySrs"].astype("string").str.strip().str.upper()
    symbols = frame["TckrSymb"].astype("string").str.strip().str.upper()
    selected_mask = (
        segment.eq("CM")
        & instrument_type.eq("STK")
        & series.eq("EQ")
        & symbols.isin(NSE_TO_PROJECT_SYMBOL)
    )
    selected = frame.loc[selected_mask].copy()
    if selected.empty:
        raise ValueError(
            "NSE Bhavcopy contains no selected symbols in CM/STK/EQ rows"
        )

    selected["Date"] = pd.to_datetime(
        selected["TradDt"],
        format="%Y-%m-%d",
        errors="coerce",
    )
    selected["Symbol"] = (
        selected["TckrSymb"].astype("string").str.strip().str.upper()
        .map(NSE_TO_PROJECT_SYMBOL)
    )
    source_to_output = {
        "OpnPric": "Open",
        "HghPric": "High",
        "LwPric": "Low",
        "ClsPric": "Close",
        "TtlTradgVol": "Volume",
    }
    for source_column, output_column in source_to_output.items():
        selected[output_column] = pd.to_numeric(
            selected[source_column],
            errors="coerce",
        )

    invalid = selected["Date"].isna()
    for column in PRICE_COLUMNS:
        values = selected[column]
        invalid |= (
            values.isna()
            | ~np.isfinite(values.to_numpy(dtype=np.float64))
            | (values <= 0)
        )
    volume = selected["Volume"]
    invalid |= (
        volume.isna()
        | ~np.isfinite(volume.to_numpy(dtype=np.float64))
        | (volume < 0)
    )
    inconsistent_ohlc = (
        (selected["High"] < selected["Open"])
        | (selected["High"] < selected["Low"])
        | (selected["High"] < selected["Close"])
        | (selected["Low"] > selected["Open"])
        | (selected["Low"] > selected["High"])
        | (selected["Low"] > selected["Close"])
    )
    if invalid.any() or inconsistent_ohlc.any():
        raise ValueError(
            "selected NSE Bhavcopy rows contain invalid dates, OHLC prices or volume"
        )

    selected["Date"] = selected["Date"].dt.strftime("%Y-%m-%d")
    if selected.duplicated(subset=["Date", "Symbol"], keep=False).any():
        raise ValueError("NSE Bhavcopy contains duplicate selected symbol-date rows")

    selected["_symbol_order"] = pd.Categorical(
        selected["Symbol"],
        categories=INDIA_PPO_SYMBOLS,
        ordered=True,
    )
    selected = selected.sort_values(
        ["_symbol_order", "Date"],
        kind="stable",
    )
    return selected.loc[:, list(OUTPUT_COLUMNS)].reset_index(drop=True)
