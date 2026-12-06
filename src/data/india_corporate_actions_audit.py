"""Offline audit of locally supplied India corporate-action event records.

CSV columns or JSON event keys are ``Symbol``, ``Effective date``, ``Action
type``, ``Split or bonus ratio``, ``Dividend amount``, ``Source``, ``Source
URL``, ``Retrieval date`` and ``Verification status``. ``Action details`` is
also accepted and required for ``other`` events. Ratios mean new shares per
one pre-event share (for example, 2.0 for a 2-for-1 split); dividend amounts
remain in the units reported by the source. Verification is caller-declared,
not independently authenticated by this offline module.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence
from urllib.parse import urlparse

from src.data.india_stock_universe import INDIA_PPO_SYMBOLS


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REPORT_DIR = (
    PROJECT_ROOT / "data" / "india_daily" / "reports" / "corporate_actions"
)
ACTION_TYPES = ("split", "bonus", "cash_dividend", "other")
VERIFICATION_STATUSES = ("verified", "unverified")
REQUIRED_FIELDS = ("Symbol", "Effective date", "Action type")
RATIO_FIELD = "Split or bonus ratio"
DIVIDEND_FIELD = "Dividend amount"


def _clean_text(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _parse_iso_date(value: object, field: str) -> str:
    text = str(value).strip()
    try:
        parsed = date.fromisoformat(text)
    except ValueError as error:
        raise ValueError(f"{field} must be an ISO date (YYYY-MM-DD)") from error
    if parsed.isoformat() != text:
        raise ValueError(f"{field} must be an ISO date (YYYY-MM-DD)")
    return parsed.isoformat()


def _parse_number(
    value: object,
    field: str,
    *,
    required: bool,
    minimum: float,
) -> float | None:
    text = _clean_text(value)
    if text is None:
        if required:
            raise ValueError(f"{field} is required")
        return None
    if isinstance(value, bool):
        raise ValueError(f"{field} must be numeric")
    try:
        number = float(text)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{field} must be numeric") from error
    if not math.isfinite(number) or number < minimum:
        comparison = "positive" if minimum > 0 else "nonnegative"
        raise ValueError(f"{field} must be finite and {comparison}")
    return number


def _read_input(path: Path) -> tuple[list[dict[str, Any]], str, list[dict[str, Any]]]:
    suffix = path.suffix.lower()
    if suffix not in (".csv", ".json"):
        raise ValueError("corporate-action input must be a local CSV or JSON file")
    if not path.is_file():
        raise FileNotFoundError(f"corporate-action input file not found: {path}")

    input_errors: list[dict[str, Any]] = []
    if suffix == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                return [], "csv", [{
                    "row": None,
                    "reason": "CSV has no header; no event history can be inferred",
                }]
            missing = [field for field in REQUIRED_FIELDS if field not in reader.fieldnames]
            if missing:
                input_errors.append({
                    "row": None,
                    "reason": "CSV is missing required columns: " + ", ".join(missing),
                })
            rows = [
                {**row, "_input_row": row_number}
                for row_number, row in enumerate(reader, start=2)
            ]
        return rows, "csv", input_errors

    try:
        content = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as error:
        return [], "json", [{
            "row": None,
            "reason": f"unable to read valid JSON input: {error}",
        }]
    if isinstance(content, list):
        raw_rows = content
    elif isinstance(content, dict) and isinstance(content.get("events"), list):
        raw_rows = content["events"]
    else:
        return [], "json", [{
            "row": None,
            "reason": "JSON must be an event array or an object containing an 'events' array",
        }]

    rows = []
    for row_number, row in enumerate(raw_rows, start=1):
        if isinstance(row, dict):
            rows.append({**row, "_input_row": row_number})
        else:
            rows.append({"_input_row": row_number, "_invalid_row": row})
    return rows, "json", input_errors


def _source_url_issue(value: str | None) -> str | None:
    if value is None:
        return None
    parsed = urlparse(value)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return "Source URL must be an absolute HTTP or HTTPS URL"
    return None


def _normalize_event(
    row: Mapping[str, Any],
    input_row: int,
) -> tuple[dict[str, Any] | None, list[str], list[dict[str, Any]]]:
    errors: list[str] = []
    provenance_issues: list[dict[str, Any]] = []
    if "_invalid_row" in row:
        return None, ["JSON event must be an object"], provenance_issues

    symbol = (_clean_text(row.get("Symbol")) or "").upper()
    if symbol not in INDIA_PPO_SYMBOLS:
        errors.append("Symbol must be one of the configured six India stocks")

    try:
        effective_date = _parse_iso_date(row.get("Effective date"), "Effective date")
    except (TypeError, ValueError) as error:
        effective_date = None
        errors.append(str(error))

    action_type = (_clean_text(row.get("Action type")) or "").lower()
    if action_type not in ACTION_TYPES:
        errors.append(
            "Action type must be one of: " + ", ".join(ACTION_TYPES)
        )

    ratio: float | None = None
    dividend: float | None = None
    try:
        ratio = _parse_number(
            row.get(RATIO_FIELD),
            RATIO_FIELD,
            required=action_type in ("split", "bonus"),
            minimum=0.0,
        )
        if action_type in ("split", "bonus") and ratio == 0:
            raise ValueError(f"{RATIO_FIELD} must be finite and positive")
        if action_type not in ("split", "bonus") and _clean_text(row.get(RATIO_FIELD)):
            raise ValueError(f"{RATIO_FIELD} is only applicable to split or bonus")
    except ValueError as error:
        errors.append(str(error))

    try:
        dividend = _parse_number(
            row.get(DIVIDEND_FIELD),
            DIVIDEND_FIELD,
            required=action_type == "cash_dividend",
            minimum=0.0,
        )
        if action_type != "cash_dividend" and _clean_text(row.get(DIVIDEND_FIELD)):
            raise ValueError(f"{DIVIDEND_FIELD} is only applicable to cash_dividend")
    except ValueError as error:
        errors.append(str(error))

    details = _clean_text(row.get("Action details"))
    if action_type == "other" and details is None:
        errors.append("Action details is required for action type 'other'")

    source = _clean_text(row.get("Source"))
    if source is None:
        provenance_issues.append({
            "row": input_row,
            "symbol": symbol or None,
            "field": "Source",
            "reason": "source reference is missing",
        })

    source_url = _clean_text(row.get("Source URL"))
    source_url_issue = _source_url_issue(source_url)
    if source_url_issue:
        provenance_issues.append({
            "row": input_row,
            "symbol": symbol or None,
            "field": "Source URL",
            "reason": source_url_issue,
        })
        source_url = None

    retrieval_date: str | None = None
    raw_retrieval_date = _clean_text(row.get("Retrieval date"))
    if raw_retrieval_date is not None:
        try:
            retrieval_date = _parse_iso_date(raw_retrieval_date, "Retrieval date")
        except ValueError as error:
            errors.append(str(error))

    declared_status = (_clean_text(row.get("Verification status")) or "").lower()
    if not declared_status:
        provenance_issues.append({
            "row": input_row,
            "symbol": symbol or None,
            "field": "Verification status",
            "reason": "verification status is missing; treated as unverified",
        })
        verification_status = "unverified"
    elif declared_status not in VERIFICATION_STATUSES:
        errors.append(
            "Verification status must be one of: "
            + ", ".join(VERIFICATION_STATUSES)
        )
        verification_status = "unverified"
    else:
        verification_status = declared_status

    if verification_status == "verified" and source is None:
        verification_status = "unverified"
        provenance_issues.append({
            "row": input_row,
            "symbol": symbol or None,
            "field": "Verification status",
            "reason": "verified claim lacks a source reference; treated as unverified",
        })

    if errors:
        return None, errors, provenance_issues

    return {
        "Symbol": symbol,
        "Effective date": effective_date,
        "Action type": action_type,
        RATIO_FIELD: ratio,
        DIVIDEND_FIELD: dividend,
        "Action details": details,
        "Source": source,
        "Source URL": source_url,
        "Retrieval date": retrieval_date,
        "Verification status": verification_status,
        "Verification status basis": (
            "caller-supplied; source not independently authenticated"
        ),
        "Input row": input_row,
    }, [], provenance_issues


def _event_key(event: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        event["Symbol"],
        event["Effective date"],
        event["Action type"],
        event[RATIO_FIELD],
        event[DIVIDEND_FIELD],
        event["Action details"],
    )


def audit_india_corporate_actions(
    input_path: str | Path,
) -> dict[str, Any]:
    """Audit local corporate-action records without asserting complete history."""
    path = Path(input_path).expanduser().resolve()
    rows, input_format, input_errors = _read_input(path)
    valid_events: list[dict[str, Any]] = []
    validation_errors = list(input_errors)
    provenance_issues: list[dict[str, Any]] = []
    duplicate_events: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()

    for fallback_row, row in enumerate(rows, start=1):
        input_row = int(row.get("_input_row", fallback_row))
        event, errors, event_provenance_issues = _normalize_event(row, input_row)
        provenance_issues.extend(event_provenance_issues)
        if errors:
            validation_errors.append({
                "row": input_row,
                "reason": "; ".join(errors),
            })
            continue
        if event is None:
            continue
        key = _event_key(event)
        if key in seen:
            duplicate_events.append({
                "row": input_row,
                "symbol": event["Symbol"],
                "effective_date": event["Effective date"],
                "action_type": event["Action type"],
                "reason": "duplicate event with the same symbol, date, type and terms",
            })
            continue
        seen.add(key)
        valid_events.append(event)

    events_by_symbol: dict[str, dict[str, Any]] = {
        symbol: {"count": 0, "events": []}
        for symbol in INDIA_PPO_SYMBOLS
    }
    events_by_action_type = {action_type: 0 for action_type in ACTION_TYPES}
    for event in valid_events:
        events_by_symbol[event["Symbol"]]["count"] += 1
        events_by_symbol[event["Symbol"]]["events"].append(event)
        events_by_action_type[event["Action type"]] += 1

    missing_symbols = [
        symbol
        for symbol in INDIA_PPO_SYMBOLS
        if events_by_symbol[symbol]["count"] == 0
    ]
    missing_history = [
        {
            "symbol": symbol,
            "reason": (
                "no event records supplied; this does not establish that no "
                "corporate actions occurred"
            ),
        }
        for symbol in missing_symbols
    ]
    unverified_events = [
        {
            "symbol": event["Symbol"],
            "effective_date": event["Effective date"],
            "action_type": event["Action type"],
            "source": event["Source"],
            "input_row": event["Input row"],
        }
        for event in valid_events
        if event["Verification status"] != "verified"
    ]
    source_present = sum(event["Source"] is not None for event in valid_events)
    invalid_source_url_rows = {
        issue["row"]
        for issue in provenance_issues
        if issue["field"] == "Source URL"
    }
    status_present = sum(
        not any(
            issue["row"] == event["Input row"]
            and issue["field"] == "Verification status"
            for issue in provenance_issues
        )
        for event in valid_events
    )
    provenance_complete = bool(valid_events) and (
        source_present == len(valid_events)
        and status_present == len(valid_events)
        and not invalid_source_url_rows
    )

    sufficiency_reasons: list[str] = []
    if not valid_events:
        sufficiency_reasons.append("no valid event records were supplied")
    if missing_symbols:
        sufficiency_reasons.append(
            "no event records were supplied for: " + ", ".join(missing_symbols)
        )
    if validation_errors:
        sufficiency_reasons.append("one or more input rows failed validation")
    if duplicate_events:
        sufficiency_reasons.append("duplicate events were found")
    if not provenance_complete:
        sufficiency_reasons.append(
            "event source and verification provenance is incomplete"
        )
    sufficient_for_review = not sufficiency_reasons

    if not rows and not validation_errors:
        status = "empty"
    elif validation_errors or duplicate_events:
        status = "invalid"
    elif sufficient_for_review:
        status = "sufficient_for_further_review"
    else:
        status = "incomplete"

    report = {
        "schema_version": 1,
        "status": status,
        "input_file": str(path),
        "input_format": input_format,
        "input_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "symbols": list(INDIA_PPO_SYMBOLS),
        "action_types": list(ACTION_TYPES),
        "records_received": len(rows),
        "unique_valid_events": len(valid_events),
        "events_by_symbol": events_by_symbol,
        "events_by_action_type": events_by_action_type,
        "missing_corporate_action_history": missing_history,
        "history_completeness": {
            "established": False,
            "status": "not_established",
            "reason": (
                "event records alone do not declare date-range coverage or prove "
                "that all corporate actions were reported"
            ),
        },
        "unverified_events": unverified_events,
        "provenance_completeness": {
            "complete": provenance_complete,
            "event_count": len(valid_events),
            "source_present_count": source_present,
            "source_url_present_count": sum(
                event["Source URL"] is not None for event in valid_events
            ),
            "source_url_invalid_count": len(invalid_source_url_rows),
            "retrieval_date_present_count": sum(
                event["Retrieval date"] is not None for event in valid_events
            ),
            "verification_status_present_count": status_present,
            "source_url_and_retrieval_date_are_optional": True,
            "verification_independently_performed": False,
        },
        "sufficient_for_further_review": sufficient_for_review,
        "further_review_scope": (
            "supplied event records only; not evidence of complete history or "
            "adjusted-price readiness"
        ),
        "sufficiency_reasons": sufficiency_reasons,
        "validation_errors": validation_errors,
        "provenance_issues": provenance_issues,
        "duplicate_events": duplicate_events,
        "adjusted_prices_generated": False,
        "adjusted_price_readiness": "not_established",
    }
    return report


def default_report_path() -> Path:
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    return DEFAULT_REPORT_DIR / f"india_corporate_actions_audit_{run_id}.json"


def write_india_corporate_actions_audit_report(
    report: Mapping[str, Any],
    output_path: str | Path,
) -> Path:
    """Write a separate report without replacing any existing file."""
    destination = Path(output_path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True, ensure_ascii=False)
        handle.write("\n")
    return destination


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Audit local India corporate-action CSV or JSON records"
    )
    parser.add_argument("--input", required=True, help="Local CSV or JSON event file")
    parser.add_argument(
        "--output",
        help="New report path; defaults to a unique file under data/india_daily/reports",
    )
    args = parser.parse_args(argv)
    report = audit_india_corporate_actions(args.input)
    report_path = write_india_corporate_actions_audit_report(
        report,
        args.output or default_report_path(),
    )
    print(json.dumps({
        "status": report["status"],
        "records_received": report["records_received"],
        "unique_valid_events": report["unique_valid_events"],
        "sufficient_for_further_review": report["sufficient_for_further_review"],
        "report_path": str(report_path),
    }, indent=2))


if __name__ == "__main__":
    main()
