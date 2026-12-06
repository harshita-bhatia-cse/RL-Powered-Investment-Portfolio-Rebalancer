import hashlib
import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.data.india_latest_market_data import (
    IndiaMarketDataPermissionError,
    fetch_latest_india_market_data,
    latest_seven_calendar_day_window,
)
from src.data.india_market_provider import (
    IndiaMarketProviderResponse,
    IndiaMarketRequest,
    IndiaMarketSymbol,
)
from src.data.india_stock_universe import INDIA_PPO_SYMBOLS


FIXED_NOW = datetime(2026, 1, 10, 12, 0, tzinfo=timezone.utc)
TRADING_DATES = ("2026-01-08", "2026-01-09")


class FixtureIndiaProvider:
    def __init__(
        self,
        *,
        missing_pair=None,
        duplicate_pair=None,
        empty_symbol=None,
        invalid_ohlc_symbol=None,
        stale=False,
    ):
        self.requests = []
        self.missing_pair = missing_pair
        self.duplicate_pair = duplicate_pair
        self.empty_symbol = empty_symbol
        self.invalid_ohlc_symbol = invalid_ohlc_symbol
        self.stale = stale

    def fetch(self, request: IndiaMarketRequest) -> IndiaMarketProviderResponse:
        self.requests.append(request)
        dates = ("2025-12-20",) if self.stale else TRADING_DATES
        frames = {}
        for symbol in INDIA_PPO_SYMBOLS:
            rows = []
            for index, session_date in enumerate(dates):
                if symbol == self.empty_symbol:
                    continue
                if self.missing_pair == (symbol, session_date):
                    continue
                close = 100.0 + index
                rows.append({
                    "Date": session_date,
                    "Symbol": symbol,
                    "Open": close + 2.0 if symbol == self.invalid_ohlc_symbol else close - 1.0,
                    "High": close + 1.0,
                    "Low": close - 2.0,
                    "Close": close,
                    "Volume": 1000 + index,
                })
            if self.duplicate_pair == (symbol, dates[-1]):
                rows.append(dict(rows[-1]))
            frames[symbol] = pd.DataFrame(rows, columns=[
                "Date",
                "Symbol",
                "Open",
                "High",
                "Low",
                "Close",
                "Volume",
            ])
        return IndiaMarketProviderResponse(
            provider="Offline fixture",
            source="Synthetic test data",
            symbols=request.symbols,
            start_date=request.start_date,
            end_date=request.end_date,
            retrieved_at=FIXED_NOW.isoformat(),
            frames=frames,
            action_frames={},
        )


class IndiaLatestMarketDataTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.storage_root = Path(self.temp.name) / "runs"

    def tearDown(self):
        self.temp.cleanup()

    def fetch(self, provider, **kwargs):
        return fetch_latest_india_market_data(
            provider=provider,
            permission_status="approved",
            permission_evidence_reference="offline-test-permission-reference",
            fetch_enabled=True,
            now=FIXED_NOW,
            storage_root=self.storage_root,
            **kwargs,
        )

    def test_calendar_window_is_seven_inclusive_india_dates(self):
        start, end = latest_seven_calendar_day_window(FIXED_NOW)

        self.assertEqual(start.isoformat(), "2026-01-04")
        self.assertEqual(end.isoformat(), "2026-01-10")
        self.assertEqual((end - start).days + 1, 7)

    def test_fetch_validates_six_symbols_sorts_and_preserves_a_hashed_snapshot(self):
        provider = FixtureIndiaProvider()
        self.storage_root.mkdir()
        sentinel = self.storage_root / "existing-report.json"
        sentinel.write_text('{"keep": true}', encoding="utf-8")

        result = self.fetch(provider)

        self.assertEqual(len(provider.requests), 1)
        self.assertEqual(
            tuple(symbol.symbol for symbol in provider.requests[0].symbols),
            INDIA_PPO_SYMBOLS,
        )
        self.assertEqual(provider.requests[0].start_date.isoformat(), "2026-01-04")
        self.assertEqual(provider.requests[0].end_date.isoformat(), "2026-01-10")
        self.assertEqual(result["validation"]["status"], "valid")
        self.assertEqual(result["latest_available_trading_date"], "2026-01-09")
        self.assertEqual(len(result["market_data"]), 12)
        expected_pairs = [
            (session_date, symbol)
            for session_date in TRADING_DATES
            for symbol in INDIA_PPO_SYMBOLS
        ]
        actual_pairs = [
            (row["Date"], row["Symbol"]) for row in result["market_data"]
        ]
        self.assertEqual(actual_pairs, expected_pairs)
        self.assertEqual(result["validation"]["missing_symbols"], [])
        self.assertEqual(result["validation"]["missing_trading_sessions"], [])
        self.assertEqual(result["storage"]["file_hashes"]["raw_provider_response_sha256"],
                         hashlib.sha256(
                             Path(result["storage"]["raw_provider_response"]).read_bytes()
                         ).hexdigest())
        self.assertTrue(Path(result["storage"]["validated_ohlcv_file"]).is_file())
        validated_columns = pd.read_csv(
            result["storage"]["validated_ohlcv_file"]
        ).columns.tolist()
        self.assertEqual(
            validated_columns,
            ["Date", "Symbol", "Open", "High", "Low", "Close", "Volume"],
        )
        manifest = json.loads(
            Path(result["storage"]["manifest"]).read_text(encoding="utf-8")
        )
        self.assertFalse(manifest["adjusted_close_generated"])
        self.assertEqual(sentinel.read_text(encoding="utf-8"), '{"keep": true}')

    def test_missing_symbol_date_is_reported_without_validated_output(self):
        missing_symbol = INDIA_PPO_SYMBOLS[2]
        provider = FixtureIndiaProvider(
            missing_pair=(missing_symbol, TRADING_DATES[0])
        )

        result = self.fetch(provider)

        self.assertEqual(result["validation"]["status"], "invalid")
        self.assertEqual(
            result["missing_trading_sessions"],
            [{"date": TRADING_DATES[0], "symbol": missing_symbol}],
        )
        self.assertIsNone(result["storage"]["validated_ohlcv_file"])

    def test_entirely_missing_stock_is_reported(self):
        missing_symbol = INDIA_PPO_SYMBOLS[-1]
        provider = FixtureIndiaProvider(empty_symbol=missing_symbol)

        result = self.fetch(provider)

        self.assertEqual(result["validation"]["status"], "invalid")
        self.assertEqual(result["missing_symbols"], [missing_symbol])
        self.assertIsNone(result["storage"]["validated_ohlcv_file"])

    def test_inconsistent_ohlc_is_reported(self):
        invalid_symbol = INDIA_PPO_SYMBOLS[0]
        provider = FixtureIndiaProvider(invalid_ohlc_symbol=invalid_symbol)

        result = self.fetch(provider)

        self.assertEqual(result["validation"]["status"], "invalid")
        self.assertTrue(any(
            "inconsistent OHLC" in error
            for error in result["validation"]["errors"]
        ))
        self.assertIsNone(result["storage"]["validated_ohlcv_file"])

    def test_duplicate_symbol_date_records_are_rejected(self):
        symbol = INDIA_PPO_SYMBOLS[0]
        provider = FixtureIndiaProvider(
            duplicate_pair=(symbol, TRADING_DATES[-1])
        )

        result = self.fetch(provider)

        self.assertEqual(result["validation"]["status"], "invalid")
        self.assertEqual(
            result["validation"]["duplicate_records"],
            [{"symbol": symbol, "date": TRADING_DATES[-1], "row": "2"}],
        )
        self.assertIsNone(result["storage"]["validated_ohlcv_file"])

    def test_stale_data_is_marked_invalid_and_never_filled_forward(self):
        provider = FixtureIndiaProvider(stale=True)

        result = self.fetch(provider)

        self.assertEqual(result["data_freshness"]["status"], "stale")
        self.assertTrue(result["data_freshness"]["stale"])
        self.assertEqual(result["market_data"], [])
        self.assertEqual(result["validation"]["status"], "invalid")
        self.assertIsNone(result["storage"]["validated_ohlcv_file"])

    def test_unverified_permission_blocks_provider_and_storage(self):
        provider = FixtureIndiaProvider()

        with self.assertRaises(IndiaMarketDataPermissionError):
            fetch_latest_india_market_data(
                provider=provider,
                permission_status="unverified",
                permission_evidence_reference=None,
                fetch_enabled=False,
                now=FIXED_NOW,
                storage_root=self.storage_root,
            )

        self.assertEqual(provider.requests, [])
        self.assertFalse(self.storage_root.exists())

    def test_each_call_uses_a_new_run_directory(self):
        provider = FixtureIndiaProvider()

        first = self.fetch(provider)
        second = self.fetch(provider)

        self.assertNotEqual(
            first["storage"]["run_directory"],
            second["storage"]["run_directory"],
        )
        self.assertEqual(len(list(self.storage_root.iterdir())), 2)


if __name__ == "__main__":
    unittest.main()
