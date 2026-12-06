"""Offline batch ingestion for local NSE CM-UDiFF Bhavcopy CSV files."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from src.data.india_nse_bhavcopy import (
    OUTPUT_COLUMNS,
    parse_nse_cm_bhavcopy_csv,
)
from src.data.india_stock_universe import INDIA_PPO_SYMBOLS


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT_DIR = (
    PROJECT_ROOT / "data" / "india_daily" / "raw" / "bhavcopy_archive"
)
DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT / "data" / "india_daily" / "processed" / "bhavcopy_batch"
)
OUTPUT_CSV_NAME = "india_nse_bhavcopy_batch.csv"
OUTPUT_REPORT_NAME = "india_nse_bhavcopy_batch_report.json"
PROVENANCE_COLUMNS = ("Source File", "Source SHA256", "Ingested At")


def _utc_timestamp() -> str:
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z")
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _csv_files(input_dir: Path) -> list[Path]:
    if not input_dir.is_dir():
        return []
    return sorted(
        (
            path
            for path in input_dir.iterdir()
            if path.is_file() and path.suffix.lower() == ".csv"
        ),
        key=lambda path: path.name.casefold(),
    )


def _date_coverage(
    records: pd.DataFrame,
) -> tuple[list[str], list[str], list[dict[str, str]]]:
    dates = sorted(records["Date"].astype(str).unique().tolist())
    present = set(zip(records["Date"].astype(str), records["Symbol"].astype(str)))
    common_dates = [
        date
        for date in dates
        if all((date, symbol) in present for symbol in INDIA_PPO_SYMBOLS)
    ]
    missing = [
        {"Date": date, "Symbol": symbol}
        for date in dates
        for symbol in INDIA_PPO_SYMBOLS
        if (date, symbol) not in present
    ]
    return dates, common_dates, missing


def ingest_nse_bhavcopy_batch(
    *,
    input_dir: str | Path = DEFAULT_INPUT_DIR,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
) -> dict[str, Any]:
    """Parse local Bhavcopy files and write a separate, non-overwriting batch output."""
    source_dir = Path(input_dir).resolve()
    destination_dir = Path(output_dir).resolve()
    if (
        destination_dir == source_dir
        or source_dir in destination_dir.parents
    ):
        raise ValueError("batch output directory must be outside the input directory")
    if destination_dir.exists():
        raise FileExistsError(
            f"batch output directory already exists; refusing to overwrite: "
            f"{destination_dir}"
        )

    ingestion_timestamp = _utc_timestamp()
    destination_dir.mkdir(parents=True, exist_ok=False)
    discovered_paths = _csv_files(source_dir)
    discovered_names = [path.name for path in discovered_paths]
    processed_files: list[dict[str, Any]] = []
    rejected_files: list[dict[str, str]] = []
    validation_errors: list[dict[str, Any]] = []
    record_frames: list[pd.DataFrame] = []

    if not source_dir.is_dir():
        validation_errors.append({
            "filename": None,
            "reason": f"input directory does not exist or is not a directory: {source_dir}",
        })

    for path in discovered_paths:
        try:
            parsed = parse_nse_cm_bhavcopy_csv(path)
            source_hash = _sha256(path)
        except (OSError, ValueError) as error:
            reason = str(error)
            rejected_files.append({"filename": path.name, "reason": reason})
            validation_errors.append({
                "filename": path.name,
                "reason": reason,
            })
            continue

        parsed = parsed.copy()
        parsed["Source File"] = path.name
        parsed["Source SHA256"] = source_hash
        parsed["Ingested At"] = ingestion_timestamp
        record_frames.append(parsed)
        processed_files.append({
            "filename": path.name,
            "sha256": source_hash,
            "records_extracted": int(len(parsed)),
        })

    base_columns = list(OUTPUT_COLUMNS) + list(PROVENANCE_COLUMNS)
    records = (
        pd.concat(record_frames, ignore_index=True)
        if record_frames
        else pd.DataFrame(columns=base_columns)
    )
    duplicate_records: list[dict[str, Any]] = []
    if not records.empty:
        duplicate_mask = records.duplicated(
            subset=["Date", "Symbol"],
            keep=False,
        )
        duplicates = records.loc[duplicate_mask]
        for (date, symbol), group in duplicates.groupby(
            ["Date", "Symbol"],
            sort=True,
        ):
            source_files = sorted(group["Source File"].astype(str).unique().tolist())
            if len(source_files) > 1:
                duplicate = {
                    "Date": str(date),
                    "Symbol": str(symbol),
                    "source_files": source_files,
                    "record_count": int(len(group)),
                }
                duplicate_records.append(duplicate)
                validation_errors.append({
                    "type": "duplicate_symbol_date_across_files",
                    **duplicate,
                    "reason": (
                        f"duplicate {symbol} record for {date} appears in multiple files"
                    ),
                })

    unique_dates, common_dates, missing_combinations = _date_coverage(records)
    duplicate_conflict = bool(duplicate_records)
    output_csv: str | None = None
    if not records.empty and not duplicate_conflict:
        symbol_order = pd.Categorical(
            records["Symbol"],
            categories=INDIA_PPO_SYMBOLS,
            ordered=True,
        )
        records = (
            records.assign(_symbol_order=symbol_order)
            .sort_values(["Date", "_symbol_order"], kind="stable")
            .drop(columns="_symbol_order")
            .reset_index(drop=True)
        )
        output_path = destination_dir / OUTPUT_CSV_NAME
        records.to_csv(output_path, index=False, encoding="utf-8")
        output_csv = str(output_path)

    if not discovered_paths:
        status = "empty"
    elif duplicate_conflict:
        status = "duplicate_conflicts"
    elif rejected_files and processed_files:
        status = "partial"
    elif rejected_files:
        status = "rejected"
    else:
        status = "completed"

    report: dict[str, Any] = {
        "schema_version": 1,
        "status": status,
        "source": "local NSE CM-UDiFF Bhavcopy CSV files",
        "input_directory": str(source_dir),
        "output_directory": str(destination_dir),
        "ingestion_timestamp": ingestion_timestamp,
        "license_permission_status": "unverified",
        "adjusted_close_available": False,
        "symbols": list(INDIA_PPO_SYMBOLS),
        "files_discovered": discovered_names,
        "files_discovered_count": len(discovered_names),
        "files_processed": processed_files,
        "files_processed_count": len(processed_files),
        "files_rejected": rejected_files,
        "files_rejected_count": len(rejected_files),
        "records_extracted": int(sum(
            item["records_extracted"] for item in processed_files
        )),
        "unique_trading_dates": {
            "count": len(unique_dates),
            "dates": unique_dates,
        },
        "common_trading_sessions": {
            "count": len(common_dates),
            "dates": common_dates,
        },
        "missing_stock_date_combinations": missing_combinations,
        "duplicate_records": duplicate_records,
        "validation_errors": validation_errors,
        "output_csv": output_csv,
    }
    report_path = destination_dir / OUTPUT_REPORT_NAME
    report["report_path"] = str(report_path)
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return report


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Batch-ingest local NSE CM-UDiFF Bhavcopy CSV files"
    )
    parser.add_argument("--input-dir", default=str(DEFAULT_INPUT_DIR))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    args = parser.parse_args(argv)
    report = ingest_nse_bhavcopy_batch(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
    )
    print(json.dumps({
        "status": report["status"],
        "files_discovered_count": report["files_discovered_count"],
        "files_processed_count": report["files_processed_count"],
        "files_rejected_count": report["files_rejected_count"],
        "records_extracted": report["records_extracted"],
        "common_trading_sessions": report["common_trading_sessions"]["count"],
        "output_csv": report["output_csv"],
        "report_path": report["report_path"],
    }, indent=2))


if __name__ == "__main__":
    main()
