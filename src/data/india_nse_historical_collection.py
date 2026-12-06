"""Offline collection tracking for local NSE CM-UDiFF historical files."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import tempfile
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from src.data.india_nse_bhavcopy import parse_nse_cm_bhavcopy_csv
from src.data.india_nse_bhavcopy_batch import (
    DEFAULT_INPUT_DIR,
    ingest_nse_bhavcopy_batch,
)
from src.data.india_stock_universe import INDIA_PPO_SYMBOLS
from src.data.india_training_readiness import MINIMUM_COMMON_SESSIONS


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_COLLECTION_OUTPUT_DIR = (
    PROJECT_ROOT / "data" / "india_daily" / "collection_reports"
)
BHAVCOPY_FILENAME_TEMPLATE = (
    "BhavCopy_NSE_CM_0_0_0_{date}_F_0000.csv"
)
BHAVCOPY_FILENAME_PATTERN = re.compile(
    r"^BhavCopy_NSE_CM_0_0_0_(?P<date>\d{8})_F_0000\.csv$"
)
PROVENANCE_FILENAME = "provenance.json"
COLLECTION_REPORT_NAME = "india_nse_historical_collection_report.json"


@dataclass(frozen=True)
class IndiaNSECollectionConfig:
    start_date: str
    end_date: str
    expected_trading_dates: Sequence[str]
    permission_status: str = "unverified"
    downloads_enabled: bool = False
    expected_calendar_source: str | None = None


def require_download_permission(config: IndiaNSECollectionConfig) -> None:
    """Gate any future downloader; this module itself only handles local files."""
    permission = str(config.permission_status).strip().lower()
    if permission != "approved":
        raise PermissionError(
            "download refused: data-use permission is not explicitly approved"
        )
    if config.downloads_enabled is not True:
        raise PermissionError("download refused: downloading is disabled")


def _utc_timestamp() -> str:
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z")
    )


def _parse_iso_date(value: object, label: str) -> date:
    text = str(value).strip()
    try:
        parsed = date.fromisoformat(text)
    except ValueError as error:
        raise ValueError(f"{label} must be an ISO date (YYYY-MM-DD): {text}") from error
    if parsed.isoformat() != text:
        raise ValueError(f"{label} must be an ISO date (YYYY-MM-DD): {text}")
    return parsed


def _normalize_expected_dates(
    config: IndiaNSECollectionConfig,
    start: date,
    end: date,
) -> tuple[list[str], list[str], list[dict[str, str]]]:
    dates: list[str] = []
    duplicate_dates: list[str] = []
    validation_errors: list[dict[str, str]] = []
    seen: set[str] = set()
    for raw_date in config.expected_trading_dates:
        try:
            parsed = _parse_iso_date(raw_date, "expected trading date")
        except ValueError as error:
            validation_errors.append({"reason": str(error)})
            continue
        normalized = parsed.isoformat()
        if normalized in seen:
            duplicate_dates.append(normalized)
            validation_errors.append({
                "reason": f"duplicate expected trading date: {normalized}",
            })
            continue
        seen.add(normalized)
        if parsed < start or parsed > end:
            validation_errors.append({
                "reason": (
                    f"expected trading date {normalized} is outside the requested range"
                ),
            })
            continue
        dates.append(normalized)
    if not dates:
        validation_errors.append({
            "reason": "no valid expected trading dates were supplied",
        })
    return sorted(dates), sorted(set(duplicate_dates)), validation_errors


def _load_provenance(
    input_dir: Path,
    provenance_file: str | Path | None,
) -> tuple[dict[str, Mapping[str, Any]], str | None, str | None]:
    path = (
        Path(provenance_file)
        if provenance_file is not None
        else input_dir / PROVENANCE_FILENAME
    )
    if path.name.lower().startswith(".env") or path.suffix.lower() != ".json":
        return (
            {},
            str(path),
            "provenance input must be a JSON file; environment files are not accepted",
        )
    if not path.is_file():
        if provenance_file is not None:
            return {}, str(path), f"provenance file does not exist: {path}"
        return {}, None, None
    try:
        content = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        return {}, str(path), f"unable to read provenance file: {error}"
    if not isinstance(content, dict):
        return {}, str(path), "provenance file must contain a JSON object"
    files = content.get("files", {})
    if not isinstance(files, dict):
        return {}, str(path), "provenance file 'files' entry must be an object"
    return files, str(path), None


def _metadata_for_file(
    file_path: Path,
    input_dir: Path,
    provenance: Mapping[str, Mapping[str, Any]],
) -> Mapping[str, Any]:
    relative_name = file_path.relative_to(input_dir).as_posix()
    entry = provenance.get(relative_name, provenance.get(file_path.name, {}))
    if not isinstance(entry, Mapping):
        raise ValueError("file provenance entry must be a JSON object")
    return entry


def _file_date_from_name(filename: str) -> date:
    match = BHAVCOPY_FILENAME_PATTERN.fullmatch(filename)
    if match is None:
        raise ValueError(
            "filename does not match the observed NSE CM Bhavcopy format "
            f"{BHAVCOPY_FILENAME_TEMPLATE}"
        )
    try:
        return datetime.strptime(match.group("date"), "%Y%m%d").date()
    except ValueError as error:
        raise ValueError(
            f"filename contains an invalid trading date: {match.group('date')}"
        ) from error


def _validate_file_provenance(
    metadata: Mapping[str, Any],
    actual_sha256: str,
) -> dict[str, str | None]:
    result: dict[str, str | None] = {
        "source_url": None,
        "download_date": None,
        "original_filename": None,
    }
    for key in ("source_url", "download_date", "original_filename"):
        value = metadata.get(key)
        if value is not None and not isinstance(value, str):
            raise ValueError(f"provenance field {key!r} must be a string")
        result[key] = value.strip() if isinstance(value, str) else None
    if result["download_date"]:
        _parse_iso_date(result["download_date"], "provenance download_date")
    declared_hash = metadata.get("sha256")
    if declared_hash is not None:
        if not isinstance(declared_hash, str):
            raise ValueError("provenance field 'sha256' must be a string")
        if declared_hash.strip().lower() != actual_sha256.lower():
            raise ValueError("provenance SHA-256 does not match the local file")
    return result


def _discover_csv_files(input_dir: Path) -> list[Path]:
    if not input_dir.is_dir():
        return []
    return sorted(
        (
            path
            for path in input_dir.rglob("*")
            if path.suffix.lower() == ".csv" and path.is_file()
        ),
        key=lambda path: path.relative_to(input_dir).as_posix().casefold(),
    )


def _default_run_directory(
    start_date: date,
    end_date: date,
    timestamp: datetime,
) -> Path:
    run_id = timestamp.strftime("%Y%m%dT%H%M%S%fZ")
    return DEFAULT_COLLECTION_OUTPUT_DIR / (
        f"nse_collection_{start_date.isoformat()}_{end_date.isoformat()}_{run_id}"
    )


def collect_india_nse_history(
    config: IndiaNSECollectionConfig,
    *,
    input_dir: str | Path = DEFAULT_INPUT_DIR,
    output_dir: str | Path | None = None,
    provenance_file: str | Path | None = None,
) -> dict[str, Any]:
    """Track local expected/available Bhavcopy dates and run batch validation."""
    start = _parse_iso_date(config.start_date, "start_date")
    end = _parse_iso_date(config.end_date, "end_date")
    if start > end:
        raise ValueError("start_date must be on or before end_date")
    if not isinstance(config.downloads_enabled, bool):
        raise ValueError("downloads_enabled must be a boolean")
    permission_status = str(config.permission_status).strip().lower()
    if permission_status not in ("unverified", "approved", "denied"):
        raise ValueError(
            "permission_status must be 'unverified', 'approved' or 'denied'"
        )
    if config.downloads_enabled:
        require_download_permission(config)

    expected_dates, duplicate_expected_dates, config_errors = (
        _normalize_expected_dates(config, start, end)
    )
    source_dir = Path(input_dir).resolve()
    created_at = datetime.now(timezone.utc)
    output_path = (
        Path(output_dir).resolve()
        if output_dir is not None
        else _default_run_directory(start, end, created_at).resolve()
    )
    if output_path.exists():
        raise FileExistsError(
            f"collection output already exists; refusing to overwrite: {output_path}"
        )
    if output_path == source_dir or source_dir in output_path.parents:
        raise ValueError("collection output directory must be outside the input directory")

    provenance, provenance_path, provenance_error = _load_provenance(
        source_dir,
        provenance_file,
    )
    validation_errors: list[dict[str, Any]] = list(config_errors)
    if provenance_error:
        validation_errors.append({
            "filename": Path(provenance_path).name if provenance_path else None,
            "reason": provenance_error,
        })
    if not source_dir.is_dir():
        validation_errors.append({
            "filename": None,
            "reason": f"input directory does not exist: {source_dir}",
        })

    discovered_paths = _discover_csv_files(source_dir)
    discovered_names = [
        path.relative_to(source_dir).as_posix()
        for path in discovered_paths
    ]
    expected_set = set(expected_dates)
    candidates: list[dict[str, Any]] = []
    rejected_files: list[dict[str, str]] = []

    for path in discovered_paths:
        relative_name = path.relative_to(source_dir).as_posix()
        try:
            filename_date = _file_date_from_name(path.name)
            date_text = filename_date.isoformat()
            if filename_date < start or filename_date > end:
                raise ValueError(
                    f"file date {date_text} is outside the requested date range"
                )
            if date_text not in expected_set:
                raise ValueError(
                    f"file date {date_text} is not in the supplied expected trading dates"
                )

            parsed = parse_nse_cm_bhavcopy_csv(path)
            parsed_dates = sorted(parsed["Date"].astype(str).unique().tolist())
            if parsed_dates != [date_text]:
                raise ValueError(
                    f"filename date {date_text} does not match parsed file date(s) "
                    f"{parsed_dates}"
                )

            file_hash = hashlib.sha256(path.read_bytes()).hexdigest()
            file_provenance = _validate_file_provenance(
                _metadata_for_file(path, source_dir, provenance),
                file_hash,
            )
        except (OSError, ValueError) as error:
            reason = str(error)
            rejected_files.append({"filename": relative_name, "reason": reason})
            validation_errors.append({
                "filename": relative_name,
                "reason": reason,
            })
            continue

        candidates.append({
            "path": path,
            "filename": relative_name,
            "date": date_text,
            "sha256": file_hash,
            "parsed_rows": int(len(parsed)),
            **file_provenance,
        })

    candidates_by_date: dict[str, list[dict[str, Any]]] = {}
    for candidate in candidates:
        candidates_by_date.setdefault(candidate["date"], []).append(candidate)
    duplicate_file_dates: list[dict[str, Any]] = []
    accepted_candidates: list[dict[str, Any]] = []
    for date_text, date_candidates in sorted(candidates_by_date.items()):
        if len(date_candidates) > 1:
            filenames = sorted(
                candidate["filename"] for candidate in date_candidates
            )
            duplicate = {"date": date_text, "filenames": filenames}
            duplicate_file_dates.append(duplicate)
            reason = f"multiple local Bhavcopy files have the same date {date_text}"
            for filename in filenames:
                rejected_files.append({"filename": filename, "reason": reason})
                validation_errors.append({
                    "filename": filename,
                    "reason": reason,
                    "type": "duplicate_file_date",
                })
        else:
            accepted_candidates.extend(date_candidates)

    available_dates = sorted(
        {candidate["date"] for candidate in accepted_candidates}
    )
    missing_dates = [
        value for value in expected_dates if value not in set(available_dates)
    ]
    missing_files = [
        {
            "date": value,
            "expected_filename": BHAVCOPY_FILENAME_TEMPLATE.format(
                date=value.replace("-", "")
            ),
        }
        for value in missing_dates
    ]
    available_files = [
        {
            "filename": candidate["filename"],
            "file_date": candidate["date"],
            "original_filename": candidate["original_filename"],
            "source_url": candidate["source_url"],
            "download_date": candidate["download_date"],
            "sha256": candidate["sha256"],
            "records_extracted": candidate["parsed_rows"],
        }
        for candidate in accepted_candidates
    ]

    with tempfile.TemporaryDirectory(prefix="india-nse-collection-") as temp_dir:
        staging_dir = Path(temp_dir)
        for candidate in accepted_candidates:
            shutil.copy2(
                candidate["path"],
                staging_dir / candidate["path"].name,
            )
        batch_report = ingest_nse_bhavcopy_batch(
            input_dir=staging_dir,
            output_dir=output_path / "batch",
        )
    validation_errors.extend(
        {
            "stage": "batch_ingestion",
            **error,
        }
        for error in batch_report["validation_errors"]
    )

    if not discovered_paths:
        status = "empty"
    elif rejected_files or validation_errors or missing_dates:
        status = "incomplete"
    else:
        status = "complete"
    common_sessions_sufficient = (
        batch_report["common_trading_sessions"]["count"]
        >= MINIMUM_COMMON_SESSIONS
    )

    report: dict[str, Any] = {
        "schema_version": 1,
        "status": status,
        "requested_date_range": {
            "start_date": start.isoformat(),
            "end_date": end.isoformat(),
        },
        "expected_trading_dates": expected_dates,
        "expected_calendar_source": config.expected_calendar_source,
        "duplicate_expected_dates": duplicate_expected_dates,
        "expected_dates_source_status": (
            "caller-supplied; not independently verified"
        ),
        "permission_status": permission_status,
        "permission_status_source": "caller-supplied; not independently verified",
        "downloads_enabled": config.downloads_enabled,
        "downloads_performed": False,
        "adjusted_close_available": False,
        "input_directory": str(source_dir),
        "provenance_file": provenance_path,
        "files_discovered": discovered_names,
        "files_discovered_count": len(discovered_names),
        "files_available": available_files,
        "files_available_count": len(available_files),
        "files_processed": batch_report["files_processed"],
        "files_processed_count": batch_report["files_processed_count"],
        "files_rejected": rejected_files,
        "files_rejected_count": len(rejected_files),
        "records_extracted": batch_report["records_extracted"],
        "unique_trading_dates": batch_report["unique_trading_dates"],
        "missing_dates": missing_dates,
        "missing_files": missing_files,
        "duplicate_file_dates": duplicate_file_dates,
        "minimum_common_sessions": MINIMUM_COMMON_SESSIONS,
        "common_sessions_sufficient": common_sessions_sufficient,
        "missing_stock_date_combinations": (
            batch_report["missing_stock_date_combinations"]
        ),
        "validation_errors": validation_errors,
        "common_trading_sessions": batch_report["common_trading_sessions"],
        "batch_ingestion": {
            "status": batch_report["status"],
            "output_directory": batch_report["output_directory"],
            "output_csv": batch_report["output_csv"],
            "report_path": batch_report["report_path"],
            "records_extracted": batch_report["records_extracted"],
            "unique_trading_dates": batch_report["unique_trading_dates"],
            "common_trading_sessions": batch_report["common_trading_sessions"],
            "missing_stock_date_combinations": (
                batch_report["missing_stock_date_combinations"]
            ),
            "duplicate_records": batch_report["duplicate_records"],
            "validation_errors": batch_report["validation_errors"],
        },
    }
    report_path = output_path / COLLECTION_REPORT_NAME
    report["report_path"] = str(report_path)
    with report_path.open("x", encoding="utf-8") as handle:
        handle.write(
            json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
        )
    return report


def _read_expected_dates(path: str | Path) -> tuple[list[str], str | None]:
    expected_path = Path(path)
    if (
        expected_path.name.lower().startswith(".env")
        or expected_path.suffix.lower() != ".json"
    ):
        raise ValueError(
            "expected dates must come from a JSON file; "
            "environment files are not accepted"
        )
    try:
        content = json.loads(expected_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"unable to read expected dates file: {expected_path}") from error
    if isinstance(content, list):
        return [str(value) for value in content], None
    if isinstance(content, dict):
        values = content.get("expected_trading_dates")
        if isinstance(values, list):
            source = content.get("source")
            return [str(value) for value in values], (
                str(source) if source is not None else None
            )
    raise ValueError(
        "expected dates JSON must be a list or an object with "
        "'expected_trading_dates'"
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Track local NSE Bhavcopy coverage without network access"
    )
    parser.add_argument("--start-date", required=True)
    parser.add_argument("--end-date", required=True)
    parser.add_argument(
        "--expected-dates-file",
        required=True,
        help="Local JSON array of ISO dates, or object with expected_trading_dates",
    )
    parser.add_argument("--input-dir", default=str(DEFAULT_INPUT_DIR))
    parser.add_argument("--output-dir")
    parser.add_argument(
        "--permission-status",
        choices=("unverified", "approved", "denied"),
        default="unverified",
    )
    parser.add_argument("--provenance-file")
    args = parser.parse_args(argv)
    expected_dates, calendar_source = _read_expected_dates(
        args.expected_dates_file
    )
    config = IndiaNSECollectionConfig(
        start_date=args.start_date,
        end_date=args.end_date,
        expected_trading_dates=expected_dates,
        permission_status=args.permission_status,
        expected_calendar_source=calendar_source,
    )
    report = collect_india_nse_history(
        config,
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        provenance_file=args.provenance_file,
    )
    print(json.dumps({
        "report_path": report["report_path"],
        "files_available_count": report["files_available_count"],
        "files_rejected_count": report["files_rejected_count"],
        "missing_dates": report["missing_dates"],
        "common_trading_sessions": report["common_trading_sessions"]["count"],
        "permission_status": report["permission_status"],
        "downloads_performed": report["downloads_performed"],
    }, indent=2))


if __name__ == "__main__":
    main()
