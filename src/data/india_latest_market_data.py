"""Permission-gated latest-seven-calendar-day India market data retrieval."""

from __future__ import annotations

import hashlib
import json
import math
import uuid
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping
from zoneinfo import ZoneInfo

import pandas as pd

from src.data.india_market_provider import (
    IndiaDailyMarketProvider,
    IndiaMarketRequest,
    IndiaMarketSymbol,
)
from src.data.india_stock_universe import INDIA_PPO_SYMBOLS


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_STORAGE_ROOT = (
    PROJECT_ROOT / "data" / "india_daily" / "latest_7d_runs"
)
INDIA_TIMEZONE = ZoneInfo("Asia/Kolkata")
OHLCV_COLUMNS = ("Date", "Symbol", "Open", "High", "Low", "Close", "Volume")
PRICE_COLUMNS = ("Open", "High", "Low", "Close")


class IndiaLatestMarketDataError(RuntimeError):
    """Raised when a latest-data request cannot safely proceed."""


class IndiaMarketDataPermissionError(IndiaLatestMarketDataError):
    """The data-use permission gate has not been satisfied."""


class IndiaMarketProviderCompatibilityError(IndiaLatestMarketDataError):
    """The configured provider does not implement bounded daily retrieval."""


def latest_seven_calendar_day_window(
    now: datetime | None = None,
) -> tuple[date, date]:
    """Return an inclusive seven-calendar-day window in India local time."""
    current = now or datetime.now(INDIA_TIMEZONE)
    if current.tzinfo is None or current.utcoffset() is None:
        raise ValueError("now must be timezone-aware")
    today = current.astimezone(INDIA_TIMEZONE).date()
    return today - timedelta(days=6), today


def require_india_market_data_permission(
    *,
    permission_status: str,
    permission_evidence_reference: str | None,
    fetch_enabled: bool,
) -> None:
    """Refuse network retrieval unless enabled and permission is explicitly evidenced."""
    if str(permission_status).strip().lower() != "approved":
        raise IndiaMarketDataPermissionError(
            "India market data retrieval is blocked: data-use permission is unverified"
        )
    if not isinstance(fetch_enabled, bool) or not fetch_enabled:
        raise IndiaMarketDataPermissionError(
            "India market data retrieval is disabled"
        )
    if not isinstance(permission_evidence_reference, str) or not permission_evidence_reference.strip():
        raise IndiaMarketDataPermissionError(
            "India market data retrieval requires a permission evidence reference"
        )


def _parse_provider_timestamp(value: object) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    try:
        parsed = datetime.fromisoformat(
            text[:-1] + "+00:00" if text.endswith("Z") else text
        )
    except ValueError:
        return None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        return None
    return parsed.astimezone(timezone.utc).isoformat(
        timespec="seconds"
    ).replace("+00:00", "Z")


def _parse_market_date(value: object) -> date | None:
    try:
        parsed = pd.Timestamp(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if pd.isna(parsed):
        return None
    if parsed.tzinfo is not None:
        parsed = parsed.tz_convert("Asia/Kolkata").tz_localize(None)
    return parsed.date()


def _numeric_value(value: object) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if math.isfinite(numeric) else None


def _run_directory(storage_root: Path) -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    suffix = uuid.uuid4().hex[:8]
    return storage_root / f"india_market_7d_{timestamp}_{suffix}"


def _raw_provider_frame(
    frames: Mapping[str, Any],
    errors: list[str],
) -> pd.DataFrame:
    raw_frames: list[pd.DataFrame] = []
    for frame_symbol, frame in frames.items():
        if not isinstance(frame, pd.DataFrame):
            errors.append(
                f"provider frame for {frame_symbol} is not a pandas DataFrame"
            )
            continue
        if frame.empty:
            continue
        preserved = frame.copy()
        provenance_column = "Provider Frame Symbol"
        if provenance_column in preserved.columns:
            provenance_column = "Provider Frame Key"
        preserved.insert(0, provenance_column, str(frame_symbol))
        raw_frames.append(preserved)
    if not raw_frames:
        return pd.DataFrame(columns=["Provider Frame Symbol", *OHLCV_COLUMNS])
    return pd.concat(raw_frames, ignore_index=True, sort=False)


def _validate_response(
    response: Any,
    *,
    start_date: date,
    end_date: date,
) -> tuple[dict[str, Any], list[dict[str, Any]], pd.DataFrame]:
    errors: list[str] = []
    duplicate_records: list[dict[str, Any]] = []
    observed_dates: set[date] = set()
    observed_pairs: set[tuple[date, str]] = set()
    symbol_dates: dict[str, set[date]] = {
        symbol: set() for symbol in INDIA_PPO_SYMBOLS
    }
    valid_records: list[dict[str, Any]] = []
    seen_pairs: set[tuple[date, str]] = set()

    frames = getattr(response, "frames", None)
    if not isinstance(frames, Mapping):
        frames = {}
        errors.append("provider response has no symbol-to-frame mapping")

    response_symbols = tuple(
        getattr(symbol, "symbol", str(symbol))
        for symbol in getattr(response, "symbols", ())
    )
    if response_symbols != INDIA_PPO_SYMBOLS:
        errors.append(
            "provider response symbols do not match the configured six-stock universe "
            "in the required order"
        )

    frame_symbols = set(str(symbol) for symbol in frames)
    unexpected_frames = sorted(frame_symbols - set(INDIA_PPO_SYMBOLS))
    if unexpected_frames:
        errors.append(
            "provider returned unexpected symbols: " + ", ".join(unexpected_frames)
        )

    provider = str(getattr(response, "provider", "") or "").strip()
    source = str(getattr(response, "source", "") or "").strip()
    if not provider:
        errors.append("provider response is missing provider name")
    if not source:
        errors.append("provider response is missing source metadata")

    retrieved_at = _parse_provider_timestamp(
        getattr(response, "retrieved_at", None)
    )
    if retrieved_at is None:
        errors.append("provider response has a missing or invalid retrieval timestamp")

    response_start = getattr(response, "start_date", None)
    response_end = getattr(response, "end_date", None)
    if response_start != start_date or response_end != end_date:
        errors.append(
            "provider response date range does not match the requested seven-day window"
        )

    for symbol in INDIA_PPO_SYMBOLS:
        frame = frames.get(symbol)
        if not isinstance(frame, pd.DataFrame) or frame.empty:
            continue
        missing_columns = [
            column for column in OHLCV_COLUMNS if column not in frame.columns
        ]
        if missing_columns:
            errors.append(
                f"{symbol} provider frame is missing columns: "
                + ", ".join(missing_columns)
            )
            continue

        for row_number, row in frame.iterrows():
            row_errors: list[str] = []
            row_symbol = str(row["Symbol"]).strip().upper()
            if row_symbol != symbol:
                row_errors.append(
                    f"{symbol} frame contains mismatched symbol {row_symbol!r}"
                )

            session_date = _parse_market_date(row["Date"])
            if session_date is None:
                row_errors.append(f"{symbol} row {row_number} has an invalid date")
            else:
                observed_dates.add(session_date)
                if session_date < start_date or session_date > end_date:
                    row_errors.append(
                        f"{symbol} row {row_number} date {session_date.isoformat()} "
                        "is outside the requested seven-calendar-day range"
                    )
                else:
                    observed_pairs.add((session_date, symbol))
                    symbol_dates[symbol].add(session_date)

            numeric: dict[str, float] = {}
            for column in (*PRICE_COLUMNS, "Volume"):
                value = _numeric_value(row[column])
                if value is None:
                    row_errors.append(
                        f"{symbol} row {row_number} has invalid numeric {column}"
                    )
                    continue
                numeric[column] = value
                if column == "Volume":
                    if value < 0:
                        row_errors.append(
                            f"{symbol} row {row_number} has negative Volume"
                        )
                elif value <= 0:
                    row_errors.append(
                        f"{symbol} row {row_number} has non-positive {column}"
                    )

            if all(column in numeric for column in PRICE_COLUMNS):
                if (
                    numeric["High"] < numeric["Open"]
                    or numeric["High"] < numeric["Close"]
                    or numeric["High"] < numeric["Low"]
                    or numeric["Low"] > numeric["Open"]
                    or numeric["Low"] > numeric["Close"]
                ):
                    row_errors.append(
                        f"{symbol} row {row_number} has inconsistent OHLC values"
                    )

            if session_date is not None and session_date in symbol_dates[symbol]:
                pair = (session_date, symbol)
                if pair in seen_pairs:
                    duplicate_records.append({
                        "symbol": symbol,
                        "date": session_date.isoformat(),
                        "row": str(row_number),
                    })
                    row_errors.append(
                        f"duplicate record for {symbol} on {session_date.isoformat()}"
                    )
                else:
                    seen_pairs.add(pair)

            if row_errors:
                errors.extend(row_errors)
                continue
            valid_records.append({
                "Date": session_date.isoformat(),
                "Symbol": symbol,
                "Open": numeric["Open"],
                "High": numeric["High"],
                "Low": numeric["Low"],
                "Close": numeric["Close"],
                "Volume": numeric["Volume"],
            })

    missing_symbols = [
        symbol for symbol in INDIA_PPO_SYMBOLS if not symbol_dates[symbol]
    ]
    if missing_symbols:
        errors.append("missing stock data: " + ", ".join(missing_symbols))

    trading_dates = sorted(observed_dates)
    in_range_dates = sorted(
        session_date
        for session_date in observed_dates
        if start_date <= session_date <= end_date
    )
    missing_sessions = [
        {
            "date": session_date.isoformat(),
            "symbol": symbol,
        }
        for session_date in in_range_dates
        for symbol in INDIA_PPO_SYMBOLS
        if (session_date, symbol) not in observed_pairs
    ]
    if missing_sessions:
        errors.append(
            f"missing {len(missing_sessions)} stock/session observation(s) "
            "on provider-observed trading dates"
        )

    latest_date = max(trading_dates) if trading_dates else None
    freshness_status = "unavailable"
    stale = True
    if latest_date is not None and latest_date > end_date:
        freshness_status = "invalid_future_date"
        errors.append(
            f"provider returned a future date {latest_date.isoformat()}"
        )
    elif latest_date is not None and latest_date < start_date:
        freshness_status = "stale"
        errors.append(
            "latest provider date is older than the requested seven-calendar-day window"
        )
    elif latest_date is not None:
        freshness_status = "fresh"
        stale = False

    actual_start = min(trading_dates) if trading_dates else None
    actual_end = latest_date
    validation = {
        "status": "valid" if not errors else "invalid",
        "valid": not errors,
        "errors": errors,
        "missing_symbols": missing_symbols,
        "missing_trading_sessions": missing_sessions,
        "duplicate_records": duplicate_records,
        "stale": stale,
        "data_freshness": freshness_status,
    }
    dates_value = lambda value: value.isoformat() if value is not None else None
    details = {
        "provider": provider,
        "source": source,
        "retrieval_timestamp": retrieved_at,
        "requested_date_range": {
            "start_date": start_date.isoformat(),
            "end_date": end_date.isoformat(),
            "calendar_days": 7,
            "inclusive": True,
        },
        "source_date_range": {
            "start_date": dates_value(actual_start),
            "end_date": dates_value(actual_end),
        },
        "latest_available_trading_date": dates_value(latest_date),
        "trading_dates_observed": [
            session_date.isoformat() for session_date in in_range_dates
        ],
        "session_calendar_basis": (
            "dates observed in provider data; no NSE calendar was inferred"
        ),
    }
    normalized = pd.DataFrame(valid_records, columns=OHLCV_COLUMNS)
    if not normalized.empty:
        order = pd.Categorical(
            normalized["Symbol"],
            categories=INDIA_PPO_SYMBOLS,
            ordered=True,
        )
        normalized = (
            normalized.assign(_symbol_order=order)
            .sort_values(["Date", "_symbol_order"], kind="stable")
            .drop(columns="_symbol_order")
            .reset_index(drop=True)
        )
        valid_records = normalized.to_dict(orient="records")
    return {"validation": validation, **details}, valid_records, normalized


def fetch_latest_india_market_data(
    *,
    provider: IndiaDailyMarketProvider,
    permission_status: str = "unverified",
    permission_evidence_reference: str | None = None,
    fetch_enabled: bool = False,
    now: datetime | None = None,
    storage_root: str | Path | None = None,
) -> dict[str, Any]:
    """Fetch, validate and version one India-only seven-calendar-day snapshot."""
    require_india_market_data_permission(
        permission_status=permission_status,
        permission_evidence_reference=permission_evidence_reference,
        fetch_enabled=fetch_enabled,
    )
    start_date, end_date = latest_seven_calendar_day_window(now)
    request = IndiaMarketRequest(
        symbols=tuple(IndiaMarketSymbol(symbol) for symbol in INDIA_PPO_SYMBOLS),
        start_date=start_date,
        end_date=end_date,
    )
    try:
        response = provider.fetch(request)
    except NotImplementedError as error:
        raise IndiaMarketProviderCompatibilityError(
            "The configured India provider does not support bounded daily fetch"
        ) from error

    errors_for_raw: list[str] = []
    response_frames = getattr(response, "frames", {})
    if not isinstance(response_frames, Mapping):
        response_frames = {}
    raw_frame = _raw_provider_frame(response_frames, errors_for_raw)
    validation_and_dates, valid_records, validated_frame = _validate_response(
        response,
        start_date=start_date,
        end_date=end_date,
    )
    if errors_for_raw:
        validation_and_dates["validation"]["errors"].extend(errors_for_raw)
        validation_and_dates["validation"]["status"] = "invalid"
        validation_and_dates["validation"]["valid"] = False

    root = Path(storage_root) if storage_root is not None else DEFAULT_STORAGE_ROOT
    root = root.expanduser().resolve()
    run_dir = _run_directory(root)
    run_dir.mkdir(parents=True, exist_ok=False)
    raw_dir = run_dir / "raw"
    raw_dir.mkdir(exist_ok=False)
    raw_path = raw_dir / "provider_response.csv"
    raw_frame.to_csv(raw_path, index=False, encoding="utf-8")
    raw_sha256 = hashlib.sha256(raw_path.read_bytes()).hexdigest()

    validated_path: Path | None = None
    file_hashes = {"raw_provider_response_sha256": raw_sha256}
    if validation_and_dates["validation"]["valid"]:
        validated_dir = run_dir / "validated"
        validated_dir.mkdir(exist_ok=False)
        validated_path = validated_dir / "india_latest_7_calendar_days.csv"
        validated_frame.to_csv(validated_path, index=False, encoding="utf-8")
        file_hashes["validated_ohlcv_sha256"] = hashlib.sha256(
            validated_path.read_bytes()
        ).hexdigest()

    retrieved_at = validation_and_dates["retrieval_timestamp"]
    permission = str(permission_status).strip().lower()
    manifest = {
        "schema_version": 1,
        "market": "India",
        "symbols": list(INDIA_PPO_SYMBOLS),
        "source": validation_and_dates["source"],
        "provider": validation_and_dates["provider"],
        "retrieval_timestamp": retrieved_at,
        "requested_date_range": validation_and_dates["requested_date_range"],
        "source_date_range": validation_and_dates["source_date_range"],
        "latest_available_trading_date": (
            validation_and_dates["latest_available_trading_date"]
        ),
        "data_freshness": validation_and_dates["validation"]["data_freshness"],
        "permission_status": permission,
        "permission_status_source": "caller-supplied; not independently verified",
        "permission_evidence_reference": permission_evidence_reference.strip(),
        "raw_provider_response": str(raw_path),
        "validated_ohlcv_file": (
            str(validated_path) if validated_path is not None else None
        ),
        "file_hashes": file_hashes,
        "row_count": len(valid_records),
        "validation": validation_and_dates["validation"],
        "adjusted_close_generated": False,
        "provider_frame_representation": (
            "provider-returned normalized frames; no prices are recalculated"
        ),
        "storage_run_directory": str(run_dir),
    }
    manifest_path = run_dir / "manifest.json"
    with manifest_path.open("x", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True, ensure_ascii=False)
        handle.write("\n")

    latest_date = validation_and_dates["latest_available_trading_date"]
    age_days = (
        (end_date - date.fromisoformat(latest_date)).days
        if latest_date is not None
        else None
    )
    return {
        "market": "India",
        "symbols": list(INDIA_PPO_SYMBOLS),
        "market_data": valid_records,
        "latest_available_trading_date": latest_date,
        "date_range": {
            **validation_and_dates["requested_date_range"],
            **validation_and_dates["source_date_range"],
            "trading_dates": validation_and_dates["trading_dates_observed"],
            "session_calendar_basis": validation_and_dates["session_calendar_basis"],
        },
        "data_freshness": {
            "status": validation_and_dates["validation"]["data_freshness"],
            "stale": validation_and_dates["validation"]["stale"],
            "age_calendar_days": age_days,
        },
        "retrieval_timestamp": retrieved_at,
        "validation": validation_and_dates["validation"],
        "missing_symbols": validation_and_dates["validation"]["missing_symbols"],
        "missing_trading_sessions": (
            validation_and_dates["validation"]["missing_trading_sessions"]
        ),
        "source": {
            "provider": validation_and_dates["provider"],
            "name": validation_and_dates["source"],
            "permission_status": permission,
            "permission_evidence_reference": permission_evidence_reference.strip(),
        },
        "storage": {
            "run_directory": str(run_dir),
            "raw_provider_response": str(raw_path),
            "validated_ohlcv_file": (
                str(validated_path) if validated_path is not None else None
            ),
            "manifest": str(manifest_path),
            "file_hashes": file_hashes,
        },
    }
