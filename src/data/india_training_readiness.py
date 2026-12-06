"""Build a read-only readiness manifest for the selected India PPO universe."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd

from src.data.india_stock_universe import INDIA_PPO_SYMBOLS
from src.data.indian_etf_csv import (
    IndianETFIngestionConfig,
    validate_indian_etf_csv,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MARKET_CSV = (
    PROJECT_ROOT
    / "data"
    / "india_daily"
    / "validated"
    / "indian_etf_validated.csv"
)
DEFAULT_MARKET_MANIFEST = (
    PROJECT_ROOT / "data" / "india_daily" / "india_market_data_manifest.json"
)
DEFAULT_READINESS_MANIFEST = (
    PROJECT_ROOT
    / "data"
    / "india_daily"
    / "india_ppo_six_stock_readiness.json"
)
MINIMUM_COMMON_SESSIONS = 252


def build_india_training_readiness_report(
    *,
    market_csv: str | Path = DEFAULT_MARKET_CSV,
    market_manifest: str | Path = DEFAULT_MARKET_MANIFEST,
    minimum_common_sessions: int = MINIMUM_COMMON_SESSIONS,
) -> dict[str, Any]:
    """Validate selected-stock coverage and provenance without modifying source data."""
    csv_path = Path(market_csv)
    manifest_path = Path(market_manifest)
    try:
        source_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise FileNotFoundError(
            f"India market manifest not found: {manifest_path}"
        ) from error
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Unable to read India market manifest: {manifest_path}") from error
    if not isinstance(source_manifest, dict):
        raise ValueError("India market manifest must be a JSON object")
    try:
        frame = pd.read_csv(csv_path)
    except FileNotFoundError as error:
        raise FileNotFoundError(f"India market CSV not found: {csv_path}") from error
    except (OSError, pd.errors.ParserError) as error:
        raise ValueError(f"Unable to read India market CSV: {csv_path}") from error
    if "Symbol" not in frame.columns:
        raise ValueError("India market CSV has no Symbol column")

    frame["Symbol"] = frame["Symbol"].astype("string").str.strip().str.upper()
    selected = frame.loc[frame["Symbol"].isin(INDIA_PPO_SYMBOLS)].copy()
    config = IndianETFIngestionConfig(
        symbols=INDIA_PPO_SYMBOLS,
        provider=str(source_manifest.get("provider", "unknown")),
        retrieval_timestamp=str(source_manifest.get("retrieval_timestamp", "unknown")),
        adjustment_methodology=str(
            source_manifest.get("adjustment_methodology", "unknown")
        ),
        license_permission_status=str(
            source_manifest.get("license_permission_status", "unverified")
        ),
        minimum_common_sessions=minimum_common_sessions,
    )
    with tempfile.TemporaryDirectory(prefix="india-ppo-readiness-") as temp_dir:
        selected_csv = Path(temp_dir) / "selected_india_stocks.csv"
        selected.to_csv(selected_csv, index=False)
        validation = validate_indian_etf_csv(selected_csv, config)

    per_symbol = validation["per_symbol"]
    row_counts = validation["validated_rows_by_symbol"]
    return {
        "schema_version": 1,
        "dataset_name": "india_ppo_six_stock",
        "source_type": "local_historical_csv",
        "source_csv": str(csv_path.resolve()),
        "source_market_manifest": str(manifest_path.resolve()),
        "symbols": list(INDIA_PPO_SYMBOLS),
        "minimum_common_sessions": minimum_common_sessions,
        "date_range": validation["raw_observed_date_range"],
        "row_count": validation["validated_row_count"],
        "rows_by_symbol": row_counts,
        "per_symbol": per_symbol,
        "common_sessions": validation["common_sessions"],
        "valid": validation["valid"],
        "training_ready": validation["training_ready"],
        "training_readiness_reasons": validation["training_readiness_reasons"],
        "provenance": {
            "provider": config.provider,
            "source": source_manifest.get("source"),
            "retrieval_timestamp": config.retrieval_timestamp,
            "adjustment_methodology": config.adjustment_methodology,
            "license_permission_status": config.license_permission_status,
        },
        "source_dataset_training_ready": source_manifest.get("training_ready") is True,
        "source_dataset_symbols": source_manifest.get("symbols", []),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Write a read-only readiness report for the six-stock India PPO universe"
    )
    parser.add_argument("--csv", default=str(DEFAULT_MARKET_CSV))
    parser.add_argument("--market-manifest", default=str(DEFAULT_MARKET_MANIFEST))
    parser.add_argument("--output", default=str(DEFAULT_READINESS_MANIFEST))
    args = parser.parse_args(argv)
    report = build_india_training_readiness_report(
        market_csv=args.csv,
        market_manifest=args.market_manifest,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "output": str(output),
        "symbols": report["symbols"],
        "rows_by_symbol": report["rows_by_symbol"],
        "common_sessions": report["common_sessions"],
        "training_ready": report["training_ready"],
        "training_readiness_reasons": report["training_readiness_reasons"],
    }, indent=2))


if __name__ == "__main__":
    main()
