"""Read-only access to the locally validated Indian market datasets."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from src.data.indian_etf_csv import (
    IndianETFIngestionConfig,
    validate_indian_etf_csv,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class IndiaMarketDataError(Exception):
    """Base error for unavailable or invalid local India market data."""


class IndiaMarketSymbolError(IndiaMarketDataError):
    """The requested symbol is not present in the local dataset."""


class IndiaMarketRangeError(IndiaMarketDataError):
    """The requested dates are outside the observations in the local dataset."""


class IndiaMarketDataService:
    """Load and validate local India CSVs without accessing external providers."""

    def __init__(
        self,
        *,
        validated_csv: str | Path | None = None,
        market_manifest: str | Path | None = None,
        fundamentals_csv: str | Path | None = None,
        fundamentals_manifest: str | Path | None = None,
    ) -> None:
        india_daily = PROJECT_ROOT / "data" / "india_daily"
        india_fundamentals = PROJECT_ROOT / "data" / "india_fundamentals"
        self.validated_csv = Path(
            validated_csv
            or india_daily / "validated" / "indian_etf_validated.csv"
        )
        self.market_manifest = Path(
            market_manifest or india_daily / "india_market_data_manifest.json"
        )
        self.fundamentals_csv = Path(
            fundamentals_csv
            or india_fundamentals / "normalized" / "india_fundamentals_normalized.csv"
        )
        self.fundamentals_manifest = Path(
            fundamentals_manifest
            or india_fundamentals / "india_fundamentals_manifest.json"
        )

    @staticmethod
    def _read_manifest(path: Path, label: str) -> dict[str, Any]:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError as error:
            raise IndiaMarketDataError(f"{label} manifest is missing: {path.name}") from error
        except (OSError, json.JSONDecodeError) as error:
            raise IndiaMarketDataError(f"{label} manifest could not be read") from error
        if not isinstance(data, dict):
            raise IndiaMarketDataError(f"{label} manifest must be a JSON object")
        return data

    def _read_market_data(
        self,
        *,
        allow_invalid: bool = False,
    ) -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any]]:
        manifest = self._read_manifest(self.market_manifest, "India market data")
        symbols = manifest.get("symbols")
        if not isinstance(symbols, list) or not symbols:
            raise IndiaMarketDataError("India market manifest has no configured symbols")
        config = IndianETFIngestionConfig(
            symbols=tuple(str(symbol) for symbol in symbols),
            provider=str(manifest.get("provider", "unknown")),
            retrieval_timestamp=str(manifest.get("retrieval_timestamp", "unknown")),
            adjustment_methodology=str(
                manifest.get("adjustment_methodology", "unknown")
            ),
            license_permission_status=str(
                manifest.get("license_permission_status", "unverified")
            ),
        )
        try:
            validation = validate_indian_etf_csv(self.validated_csv, config)
            frame = pd.read_csv(self.validated_csv)
        except FileNotFoundError as error:
            raise IndiaMarketDataError(
                f"Validated India market CSV is missing: {self.validated_csv.name}"
            ) from error
        except (OSError, ValueError, pd.errors.ParserError) as error:
            raise IndiaMarketDataError(
                f"Validated India market CSV could not be loaded: {error}"
            ) from error

        if not validation["valid"] and not allow_invalid:
            issues = "; ".join(str(issue) for issue in validation["issues"])
            raise IndiaMarketDataError(
                f"Validated India market CSV failed validation: {issues}"
            )
        frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce")
        frame["Symbol"] = frame["Symbol"].astype(str).str.strip().str.upper()
        return frame.sort_values(["Symbol", "Date"]), manifest, validation

    @staticmethod
    def _symbol_catalog(frame: pd.DataFrame) -> list[dict[str, Any]]:
        catalog = []
        for symbol, rows in frame.groupby("Symbol", sort=True):
            dates = rows["Date"]
            catalog.append({
                "symbol": str(symbol),
                "row_count": int(len(rows)),
                "start_date": dates.min().strftime("%Y-%m-%d"),
                "end_date": dates.max().strftime("%Y-%m-%d"),
            })
        return catalog

    @staticmethod
    def _validation_summary(validation: dict[str, Any]) -> dict[str, Any]:
        return {
            "valid": bool(validation["valid"]),
            "training_ready": bool(validation["training_ready"]),
            "issues": validation["issues"],
            "missing_columns": validation["missing_columns"],
            "missing_symbols": validation["missing_symbols"],
            "unexpected_symbols": validation["unexpected_symbols"],
            "duplicate_rows": validation["duplicate_rows"],
            "per_symbol": validation["per_symbol"],
            "common_sessions": validation["common_sessions"],
            "training_readiness_reasons": validation[
                "training_readiness_reasons"
            ],
            "quality": validation["quality"],
            "validated_row_count": validation["validated_row_count"],
            "provenance_status": validation["provenance_status"],
        }

    def market_status(self) -> dict[str, Any]:
        frame, manifest, validation = self._read_market_data(allow_invalid=True)
        valid = bool(validation["valid"])
        if valid:
            catalog = self._symbol_catalog(frame)
            row_count = int(len(frame))
            date_range = {
                "start_date": frame["Date"].min().strftime("%Y-%m-%d"),
                "end_date": frame["Date"].max().strftime("%Y-%m-%d"),
            }
        else:
            catalog = [
                {"symbol": symbol, **details}
                for symbol, details in validation["per_symbol"].items()
                if details["row_count"] > 0
            ]
            row_count = int(validation["validated_row_count"])
            observed_ranges = [
                (item["start_date"], item["end_date"])
                for item in catalog
                if item["start_date"] and item["end_date"]
            ]
            date_range = {
                "start_date": min((item[0] for item in observed_ranges), default=None),
                "end_date": max((item[1] for item in observed_ranges), default=None),
            }
        return {
            "market": "India",
            "source_type": "local_validated_csv",
            "available": valid and bool(catalog),
            "row_count": row_count,
            "date_range": date_range,
            "symbols": catalog,
            "provenance": {
                "provider": manifest.get("provider"),
                "source": manifest.get("source"),
                "retrieval_timestamp": manifest.get("retrieval_timestamp"),
                "adjustment_methodology": manifest.get("adjustment_methodology"),
                "license_permission_status": manifest.get(
                    "license_permission_status", "unverified"
                ),
            },
            "validation": self._validation_summary(validation),
            "training_ready": bool(
                manifest.get("training_ready") is True
                and validation.get("training_ready") is True
            ),
        }

    def list_symbols(self) -> list[dict[str, Any]]:
        frame, _, _ = self._read_market_data()
        return self._symbol_catalog(frame)

    @staticmethod
    def _select_symbol(
        frame: pd.DataFrame,
        symbol: str,
        start_date: date,
        end_date: date,
    ) -> pd.DataFrame:
        normalized = symbol.strip().upper()
        if start_date > end_date:
            raise IndiaMarketRangeError("start_date must be on or before end_date")
        available = frame.loc[frame["Symbol"] == normalized]
        if available.empty:
            raise IndiaMarketSymbolError(
                f"Indian symbol '{normalized}' is not available in the local dataset"
            )
        minimum = available["Date"].min().date()
        maximum = available["Date"].max().date()
        if start_date < minimum or end_date > maximum:
            raise IndiaMarketRangeError(
                f"Requested dates are outside {normalized}'s available range "
                f"({minimum.isoformat()} to {maximum.isoformat()})"
            )
        selected = available.loc[
            available["Date"].dt.date.between(start_date, end_date)
        ]
        if selected.empty:
            raise IndiaMarketRangeError(
                f"No {normalized} prices exist between the requested dates"
            )
        return selected

    def historical_prices(
        self,
        symbol: str,
        start_date: date,
        end_date: date,
    ) -> list[dict[str, Any]]:
        frame, _, _ = self._read_market_data()
        selected = self._select_symbol(frame, symbol, start_date, end_date)
        result = selected.copy()
        result["Date"] = result["Date"].dt.strftime("%Y-%m-%d")
        return result.to_dict(orient="records")

    def portfolio_prices(
        self,
        symbols: Sequence[str],
        start_date: date,
        end_date: date,
    ) -> pd.DataFrame:
        frame, _, _ = self._read_market_data()
        selected = []
        for symbol in symbols:
            selected.append(
                self._select_symbol(frame, symbol, start_date, end_date)
            )
        combined = pd.concat(selected, ignore_index=True)
        prices = combined.pivot(
            index="Date",
            columns="Symbol",
            values="Adjusted Close",
        ).sort_index()
        return prices.dropna(how="any")

    def fundamentals(self, symbol: str | None = None) -> dict[str, Any]:
        try:
            frame = pd.read_csv(self.fundamentals_csv)
        except FileNotFoundError as error:
            raise IndiaMarketDataError(
                f"India fundamentals CSV is missing: {self.fundamentals_csv.name}"
            ) from error
        except (OSError, ValueError, pd.errors.ParserError) as error:
            raise IndiaMarketDataError(
                f"India fundamentals CSV could not be loaded: {error}"
            ) from error
        if "Symbol" not in frame.columns:
            raise IndiaMarketDataError("India fundamentals CSV has no Symbol column")

        if symbol:
            normalized = symbol.strip().upper()
            symbol_columns = [
                column
                for column in ("Symbol", "NSE Symbol", "BSE Symbol")
                if column in frame.columns
            ]
            mask = pd.Series(False, index=frame.index)
            for column in symbol_columns:
                mask |= frame[column].astype("string").str.upper().eq(normalized)
            frame = frame.loc[mask]
            if frame.empty:
                raise IndiaMarketSymbolError(
                    f"No India fundamentals are available for '{normalized}'"
                )

        manifest = None
        if self.fundamentals_manifest.is_file():
            manifest = self._read_manifest(
                self.fundamentals_manifest,
                "India fundamentals",
            )
        clean = frame.astype(object).where(pd.notna(frame), None)
        return {
            "market": "India",
            "source_type": "local_normalized_csv",
            "record_count": int(len(clean)),
            "symbols": sorted(
                str(value).upper()
                for value in clean["Symbol"].dropna().unique()
            ),
            "manifest": manifest,
            "records": clean.to_dict(orient="records"),
        }
