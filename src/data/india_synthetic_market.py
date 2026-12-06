"""Reproducible, explicitly synthetic daily OHLCV data for the India universe."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
import pandas as pd

from src.data.india_stock_universe import INDIA_PPO_SYMBOLS


GENERATOR_VERSION = "1.0.0"
DEFAULT_OUTPUT_ROOT = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "india_daily"
    / "synthetic"
    / "runs"
)
MARKET_COLUMNS = (
    "Date",
    "Symbol",
    "Open",
    "High",
    "Low",
    "Close",
    "Adjusted Close",
    "Volume",
    "Market Regime",
)

_ASSET_BETAS = np.asarray([1.10, 0.90, 1.00, 0.82, 0.95, 1.08])
_ASSET_VOLATILITIES = np.asarray([0.010, 0.009, 0.011, 0.008, 0.010, 0.012])
_REGIMES = (
    {"name": "bull", "drift": 0.00055, "factor_volatility": 0.008},
    {"name": "sideways", "drift": 0.00005, "factor_volatility": 0.007},
    {"name": "bear", "drift": -0.00045, "factor_volatility": 0.014},
    {"name": "high_volatility", "drift": 0.00002, "factor_volatility": 0.022},
)


@dataclass(frozen=True)
class IndiaSyntheticMarketConfig:
    """Controls a synthetic weekday-session OHLCV generation run."""

    seed: int = 42
    sessions: int = 5 * 252
    end_date: date | str | None = None
    initial_prices: tuple[float, ...] = (
        2500.0,
        3500.0,
        1500.0,
        1600.0,
        1100.0,
        700.0,
    )

    def validate(self) -> None:
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed must be a non-negative integer")
        if isinstance(self.sessions, bool) or not isinstance(self.sessions, int):
            raise ValueError("sessions must be a positive integer")
        if self.sessions < 300:
            raise ValueError("at least 300 sessions are required for chronological splits")
        if len(self.initial_prices) != len(INDIA_PPO_SYMBOLS):
            raise ValueError("initial_prices must match the six-stock universe")
        prices = np.asarray(self.initial_prices, dtype=np.float64)
        if not np.isfinite(prices).all() or np.any(prices <= 0):
            raise ValueError("initial_prices must be finite and positive")
        if self.end_date is not None:
            try:
                date.fromisoformat(self.end_date) if isinstance(self.end_date, str) else self.end_date
            except ValueError as error:
                raise ValueError("end_date must be an ISO calendar date") from error
            if not isinstance(self.end_date, (date, str)):
                raise ValueError("end_date must be a date or ISO calendar date")


def _session_dates(config: IndiaSyntheticMarketConfig) -> pd.DatetimeIndex:
    selected_end = config.end_date
    if selected_end is None:
        end = pd.Timestamp.now(tz="Asia/Kolkata").normalize().tz_localize(None)
    else:
        end = pd.Timestamp(date.fromisoformat(selected_end) if isinstance(selected_end, str) else selected_end)
    return pd.bdate_range(end=end, periods=config.sessions)


def _generate_frame(config: IndiaSyntheticMarketConfig) -> pd.DataFrame:
    rng = np.random.default_rng(config.seed)
    dates = _session_dates(config)
    positions = np.arange(len(dates))
    regime_indexes = np.minimum(
        positions * len(_REGIMES) // len(dates),
        len(_REGIMES) - 1,
    )
    regime_names = np.asarray([_REGIMES[index]["name"] for index in regime_indexes])
    factor = rng.standard_normal(len(dates))
    idiosyncratic = rng.standard_normal((len(dates), len(INDIA_PPO_SYMBOLS)))

    log_returns = np.empty_like(idiosyncratic)
    for position, regime_index in enumerate(regime_indexes):
        regime = _REGIMES[int(regime_index)]
        common_move = (
            float(regime["drift"])
            + float(regime["factor_volatility"]) * factor[position]
        )
        log_returns[position] = (
            _ASSET_BETAS * common_move
            + _ASSET_VOLATILITIES * idiosyncratic[position]
        )

    previous_closes = np.empty_like(log_returns)
    closing_prices = np.empty_like(log_returns)
    previous_closes[0] = np.asarray(config.initial_prices, dtype=np.float64)
    closing_prices[0] = previous_closes[0] * np.exp(log_returns[0])
    for position in range(1, len(dates)):
        previous_closes[position] = closing_prices[position - 1]
        closing_prices[position] = previous_closes[position] * np.exp(
            log_returns[position]
        )
    gap_returns = rng.normal(0.0, 0.0025, size=log_returns.shape)
    opening_prices = previous_closes * np.exp(gap_returns)
    wick_sizes = np.abs(rng.normal(0.004, 0.002, size=log_returns.shape))
    high_prices = np.maximum(opening_prices, closing_prices) * (1.0 + wick_sizes)
    low_prices = np.minimum(opening_prices, closing_prices) * np.exp(-wick_sizes)
    base_volumes = np.asarray([1_500_000, 900_000, 1_200_000, 1_100_000, 1_400_000, 1_700_000])
    volume_noise = rng.lognormal(mean=0.0, sigma=0.25, size=log_returns.shape)
    volumes = np.maximum(
        0,
        np.rint(base_volumes * volume_noise * (1.0 + 20.0 * np.abs(log_returns))),
    ).astype(np.int64)

    records: list[dict[str, Any]] = []
    for symbol_index, symbol in enumerate(INDIA_PPO_SYMBOLS):
        for position, timestamp in enumerate(dates):
            close = float(closing_prices[position, symbol_index])
            records.append({
                "Date": timestamp.strftime("%Y-%m-%d"),
                "Symbol": symbol,
                "Open": float(opening_prices[position, symbol_index]),
                "High": float(high_prices[position, symbol_index]),
                "Low": float(low_prices[position, symbol_index]),
                "Close": close,
                "Adjusted Close": close,
                "Volume": int(volumes[position, symbol_index]),
                "Market Regime": str(regime_names[position]),
            })
    frame = pd.DataFrame(records, columns=MARKET_COLUMNS)
    _validate_frame(frame, expected_sessions=len(dates))
    return frame


def _validate_frame(frame: pd.DataFrame, *, expected_sessions: int) -> None:
    missing_columns = [column for column in MARKET_COLUMNS if column not in frame]
    if missing_columns:
        raise ValueError("synthetic market frame is missing columns: " + ", ".join(missing_columns))
    dates = pd.to_datetime(frame["Date"], errors="coerce")
    if dates.isna().any():
        raise ValueError("synthetic market frame contains invalid dates")
    normalized_dates = dates.dt.strftime("%Y-%m-%d")
    if not np.array_equal(
        normalized_dates.to_numpy(),
        frame["Date"].astype(str).to_numpy(),
    ):
        raise ValueError("synthetic market frame dates must use YYYY-MM-DD format")
    date_symbols = pd.DataFrame({
        "Date": normalized_dates.to_numpy(),
        "Symbol": frame["Symbol"].to_numpy(),
    })
    if date_symbols.duplicated(["Date", "Symbol"]).any():
        raise ValueError("synthetic market frame contains duplicate symbol-date records")
    if tuple(frame["Symbol"].drop_duplicates()) != INDIA_PPO_SYMBOLS:
        raise ValueError("synthetic market frame does not preserve the six-stock order")
    if any(len(group) != expected_sessions for _, group in frame.groupby("Symbol")):
        raise ValueError("synthetic market frame has inconsistent stock-session counts")
    numeric_values: dict[str, np.ndarray] = {}
    for column in ("Open", "High", "Low", "Close", "Adjusted Close", "Volume"):
        values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError(f"synthetic market frame has invalid {column} values")
        numeric_values[column] = values
        if column == "Volume":
            if np.any(values < 0):
                raise ValueError("synthetic market frame has negative volume")
        elif np.any(values <= 0):
            raise ValueError(f"synthetic market frame has non-positive {column} values")
    if (
        (numeric_values["High"] < numeric_values["Open"]).any()
        or (numeric_values["High"] < numeric_values["Close"]).any()
        or (numeric_values["Low"] > numeric_values["Open"]).any()
        or (numeric_values["Low"] > numeric_values["Close"]).any()
    ):
        raise ValueError("synthetic market frame has inconsistent OHLC values")


def generate_india_synthetic_market_data(
    config: IndiaSyntheticMarketConfig | None = None,
    *,
    output_root: str | Path | None = None,
) -> dict[str, Any]:
    """Generate and save one unique, reproducible India synthetic data run."""
    selected = config or IndiaSyntheticMarketConfig()
    selected.validate()
    frame = _generate_frame(selected)
    csv_bytes = frame.to_csv(index=False, float_format="%.8f").encode("utf-8")
    dataset_hash = hashlib.sha256(csv_bytes).hexdigest()
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds").replace(
        "+00:00", "Z"
    )
    end_date = str(frame["Date"].iloc[-1])
    start_date = str(frame["Date"].iloc[0])
    root = Path(output_root) if output_root is not None else DEFAULT_OUTPUT_ROOT
    root = root.expanduser().resolve()
    run_name = (
        f"india_synthetic_{start_date.replace('-', '')}_"
        f"{end_date.replace('-', '')}_seed{selected.seed}_{uuid4().hex[:8]}"
    )
    run_dir = root / run_name
    run_dir.mkdir(parents=True, exist_ok=False)
    csv_path = run_dir / "india_synthetic_ohlcv.csv"
    with csv_path.open("xb") as handle:
        handle.write(csv_bytes)

    manifest = {
        "schema_version": 1,
        "synthetic_data": True,
        "synthetic": True,
        "data_source": "synthetic_generator",
        "source_type": "india_synthetic",
        "dataset_id": dataset_hash,
        "generator_version": GENERATOR_VERSION,
        "generation_timestamp": timestamp,
        "random_seed": selected.seed,
        "generator_config": {
            **asdict(selected),
            "end_date": (
                selected.end_date.isoformat()
                if isinstance(selected.end_date, date)
                else selected.end_date
            ),
        },
        "symbols": list(INDIA_PPO_SYMBOLS),
        "symbol_universe": list(INDIA_PPO_SYMBOLS),
        "date_range": {
            "start_date": start_date,
            "end_date": end_date,
            "sessions": int(frame["Date"].nunique()),
        },
        "session_calendar": (
            "weekday sessions generated with pandas bdate_range; not an NSE holiday calendar"
        ),
        "adjustment_methodology": (
            "synthetic action-free series; Adjusted Close equals generated Close by design"
        ),
        "license_permission_status": "not_applicable_synthetic",
        "training_ready": True,
        "market_data_file": str(csv_path),
        "market_data_sha256": dataset_hash,
        "generated_columns": list(MARKET_COLUMNS),
        "regimes": [dict(regime) for regime in _REGIMES],
    }
    manifest_path = run_dir / "manifest.json"
    with manifest_path.open("x", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return {
        "dataset_id": dataset_hash,
        "data_path": str(csv_path),
        "manifest_path": str(manifest_path),
        "run_directory": str(run_dir),
        "row_count": int(len(frame)),
        "date_range": manifest["date_range"],
        "symbols": list(INDIA_PPO_SYMBOLS),
        "synthetic_data": True,
    }


def load_latest_india_synthetic_market_data(
    *,
    output_root: str | Path | None = None,
    sessions: int = 7,
) -> dict[str, Any]:
    """Load the latest verified generated sessions without contacting providers."""
    if isinstance(sessions, bool) or not isinstance(sessions, int) or sessions <= 0:
        raise ValueError("sessions must be a positive integer")
    root = Path(output_root) if output_root is not None else DEFAULT_OUTPUT_ROOT
    root = root.expanduser().resolve()
    manifests = list(root.glob("*/manifest.json"))
    if not manifests:
        raise FileNotFoundError(
            "No India synthetic data exists; generate the synthetic dataset first."
        )
    selected_manifest_path: Path | None = None
    selected_manifest: dict[str, Any] | None = None
    selected_timestamp: str | None = None
    for manifest_path in manifests:
        try:
            candidate = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(
                f"unable to read synthetic manifest: {manifest_path}"
            ) from error
        if (
            not isinstance(candidate, dict)
            or candidate.get("synthetic_data") is not True
            or candidate.get("data_source") != "synthetic_generator"
            or tuple(candidate.get("symbol_universe", ())) != INDIA_PPO_SYMBOLS
        ):
            raise ValueError(
                f"invalid India synthetic data manifest: {manifest_path}"
            )
        timestamp = str(candidate.get("generation_timestamp", ""))
        if not timestamp:
            raise ValueError(
                f"synthetic manifest has no generation timestamp: {manifest_path}"
            )
        if selected_timestamp is None or timestamp > selected_timestamp:
            selected_manifest_path = manifest_path
            selected_manifest = candidate
            selected_timestamp = timestamp
    if selected_manifest_path is None or selected_manifest is None:
        raise FileNotFoundError("No valid India synthetic dataset is available.")

    csv_path = Path(selected_manifest.get("market_data_file", ""))
    if not csv_path.is_file():
        raise FileNotFoundError(f"synthetic market CSV is missing: {csv_path}")
    digest = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    if digest != selected_manifest.get("market_data_sha256"):
        raise ValueError("synthetic market CSV hash does not match its manifest")
    frame = pd.read_csv(csv_path)
    if frame.empty:
        raise ValueError("synthetic market CSV is empty")
    expected_sessions = selected_manifest.get("date_range", {}).get("sessions")
    if not isinstance(expected_sessions, int) or isinstance(expected_sessions, bool):
        raise ValueError("synthetic manifest has an invalid session count")
    _validate_frame(frame, expected_sessions=expected_sessions)
    date_values = sorted(
        pd.to_datetime(frame["Date"], errors="raise")
        .dt.strftime("%Y-%m-%d")
        .unique()
    )
    selected_dates = date_values[-sessions:]
    selected_frame = frame.loc[frame["Date"].isin(selected_dates)].copy()
    if selected_frame.duplicated(["Date", "Symbol"]).any():
        raise ValueError("synthetic market CSV contains duplicate symbol-date records")
    if selected_frame.groupby("Date")["Symbol"].nunique().ne(len(INDIA_PPO_SYMBOLS)).any():
        raise ValueError("synthetic market CSV is missing stocks in selected sessions")
    selected_frame["_symbol_order"] = pd.Categorical(
        selected_frame["Symbol"],
        categories=INDIA_PPO_SYMBOLS,
        ordered=True,
    )
    selected_frame = selected_frame.sort_values(
        ["Date", "_symbol_order"],
        kind="stable",
    ).drop(columns="_symbol_order")
    return {
        "market": "India",
        "synthetic": True,
        "source_type": "india_synthetic",
        "data_source": "synthetic_generator",
        "disclaimer": (
            "Generated academic simulation data only; these are not actual NSE prices."
        ),
        "symbols": list(INDIA_PPO_SYMBOLS),
        "latest_available_trading_date": selected_dates[-1],
        "date_range": {
            "start_date": selected_dates[0],
            "end_date": selected_dates[-1],
            "trading_sessions": len(selected_dates),
            "session_calendar": (
                "generated synthetic weekday sessions; no exchange holiday calendar"
            ),
        },
        "data": selected_frame.to_dict(orient="records"),
        "provenance": {
            "dataset_id": selected_manifest["dataset_id"],
            "random_seed": selected_manifest["random_seed"],
            "generation_timestamp": selected_manifest["generation_timestamp"],
            "generator_version": selected_manifest["generator_version"],
            "manifest_path": str(selected_manifest_path),
            "synthetic_data": True,
        },
    }
