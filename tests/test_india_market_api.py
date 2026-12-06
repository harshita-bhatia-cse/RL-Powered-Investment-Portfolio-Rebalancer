import json
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.analytics_api import app as dashboard_app
from src.api.india_market_api import router
from src.data.india_market_data_service import IndiaMarketDataService
from src.data.india_stock_universe import INDIA_PPO_SYMBOLS


class IndiaMarketAPITests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.market_csv = self.root / "validated.csv"
        self.market_manifest = self.root / "market_manifest.json"
        self.fundamentals_csv = self.root / "fundamentals.csv"
        self.fundamentals_manifest = self.root / "fundamentals_manifest.json"
        dates = pd.bdate_range("2024-01-02", periods=8)
        rows = []
        for index, timestamp in enumerate(dates):
            for offset, symbol in enumerate(("AAA.NS", "BBB.NS")):
                close = 100.0 + index + offset * 10
                rows.append({
                    "Date": timestamp.strftime("%Y-%m-%d"),
                    "Symbol": symbol,
                    "Open": close - 1,
                    "High": close + 2,
                    "Low": close - 2,
                    "Close": close,
                    "Adjusted Close": close,
                    "Volume": 1000 + index,
                })
        pd.DataFrame(rows).to_csv(self.market_csv, index=False)
        self.market_manifest.write_text(
            """{
              "symbols": ["AAA.NS", "BBB.NS"],
              "provider": "Fixture provider",
              "source": "Fixture CSV",
              "retrieval_timestamp": "2024-01-11T00:00:00Z",
              "adjustment_methodology": "provider-adjusted-close",
              "license_permission_status": "approved",
              "training_ready": true
            }""",
            encoding="utf-8",
        )
        pd.DataFrame([{
            "Symbol": "AAA.NS",
            "NSE Symbol": "AAA.NS",
            "BSE Symbol": None,
            "Reporting Period": "FY2024",
            "Revenue": 123.0,
            "Source": "Fixture",
            "Provenance Status": "unverified",
        }]).to_csv(self.fundamentals_csv, index=False)
        self.fundamentals_manifest.write_text(
            '{"limitations": ["Fixture provenance is unverified"]}',
            encoding="utf-8",
        )
        self.service = IndiaMarketDataService(
            validated_csv=self.market_csv,
            market_manifest=self.market_manifest,
            fundamentals_csv=self.fundamentals_csv,
            fundamentals_manifest=self.fundamentals_manifest,
        )
        app = FastAPI()
        app.include_router(router)
        self.client = TestClient(app)
        self.service_patch = patch(
            "src.api.india_market_api.get_india_market_service",
            return_value=self.service,
        )
        self.service_patch.start()
        self.addCleanup(self.service_patch.stop)

    def tearDown(self):
        self.temp.cleanup()

    def test_status_and_symbol_list_are_derived_from_validated_csv(self):
        status = self.client.get("/api/india/status")
        symbols = self.client.get("/api/india/symbols")

        self.assertEqual(status.status_code, 200, status.text)
        self.assertFalse(status.json()["training_ready"])
        self.assertIn(
            "insufficient common trading sessions: 8 available, 252 required",
            status.json()["validation"]["training_readiness_reasons"],
        )
        self.assertEqual(status.json()["row_count"], 16)
        self.assertEqual(
            [(item["symbol"], item["row_count"]) for item in symbols.json()["symbols"]],
            [("AAA.NS", 8), ("BBB.NS", 8)],
        )

    def test_routes_are_mounted_in_the_dashboard_application(self):
        """Exercise the India router through the application that serves the UI."""
        client = TestClient(dashboard_app)

        status = client.get("/api/india/status")
        prices = client.get(
            "/api/india/prices",
            params={
                "symbol": "AAA.NS",
                "start_date": "2024-01-02",
                "end_date": "2024-01-03",
            },
        )

        self.assertEqual(status.status_code, 200, status.text)
        self.assertEqual(status.json()["market"], "India")
        self.assertEqual(prices.status_code, 200, prices.text)
        self.assertEqual(prices.json()["prices"][0]["Symbol"], "AAA.NS")

    def test_prices_return_real_csv_values_and_reject_invalid_symbol_or_range(self):
        response = self.client.get(
            "/api/india/prices",
            params={
                "symbol": "aaa.ns",
                "start_date": "2024-01-02",
                "end_date": "2024-01-03",
            },
        )

        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["currency"], "INR")
        self.assertEqual(response.json()["prices"][0]["Close"], 100.0)
        invalid_symbol = self.client.get(
            "/api/india/prices",
            params={
                "symbol": "SPY",
                "start_date": "2024-01-02",
                "end_date": "2024-01-03",
            },
        )
        unsupported_range = self.client.get(
            "/api/india/prices",
            params={
                "symbol": "AAA.NS",
                "start_date": "2023-12-01",
                "end_date": "2024-01-03",
            },
        )
        self.assertEqual(invalid_symbol.status_code, 404)
        self.assertIn("not available", invalid_symbol.json()["detail"])
        self.assertEqual(unsupported_range.status_code, 422)
        self.assertIn("available range", unsupported_range.json()["detail"])

    def test_analytics_use_overlapping_adjusted_prices_and_reject_sparse_history(self):
        response = self.client.post(
            "/api/india/portfolio/analytics",
            json={
                "symbols": ["AAA.NS", "BBB.NS"],
                "weights": {"AAA.NS": 0.5, "BBB.NS": 0.5},
                "start_date": "2024-01-02",
                "end_date": "2024-01-11",
            },
        )

        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertEqual(data["source_type"], "local_validated_csv")
        self.assertEqual(data["observation_count"], 8)
        self.assertEqual(data["price_basis"], "Adjusted Close")
        self.assertEqual(data["currency"], "INR")
        self.assertEqual(len(data["portfolio_values"]), 7)

        sparse = self.client.post(
            "/api/india/portfolio/analytics",
            json={
                "symbols": ["AAA.NS"],
                "weights": {"AAA.NS": 1.0},
                "start_date": "2024-01-02",
                "end_date": "2024-01-02",
            },
        )
        self.assertEqual(sparse.status_code, 422)
        self.assertIn("start_date", str(sparse.json()["detail"]))

    def test_fundamentals_return_existing_values_and_manifest_limitations(self):
        response = self.client.get(
            "/api/india/fundamentals",
            params={"symbol": "AAA.NS"},
        )

        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["record_count"], 1)
        self.assertEqual(response.json()["records"][0]["Revenue"], 123.0)
        self.assertEqual(
            response.json()["manifest"]["limitations"],
            ["Fixture provenance is unverified"],
        )

    def test_not_ready_manifest_blocks_india_backtest(self):
        manifest = self.market_manifest.read_text(encoding="utf-8")
        self.market_manifest.write_text(
            manifest.replace('"license_permission_status": "approved"', '"license_permission_status": "unverified"'),
            encoding="utf-8",
        )

        response = self.client.post(
            "/api/india/portfolio/backtest",
            json={"initial_capital": 50000},
        )

        self.assertEqual(response.status_code, 409)
        self.assertIn("not training-ready", response.json()["detail"])

    def test_missing_local_csvs_return_clear_unavailable_errors(self):
        self.market_csv.unlink()
        self.fundamentals_csv.unlink()

        market = self.client.get("/api/india/status")
        fundamentals = self.client.get("/api/india/fundamentals")

        self.assertEqual(market.status_code, 503)
        self.assertIn("CSV is missing", market.json()["detail"])
        self.assertEqual(fundamentals.status_code, 503)
        self.assertIn("CSV is missing", fundamentals.json()["detail"])

    def test_ready_india_backtest_uses_environment_and_no_trained_agent(self):
        dates = pd.bdate_range("2023-01-02", periods=300)
        rows = []
        for index, timestamp in enumerate(dates):
            for offset, symbol in enumerate(INDIA_PPO_SYMBOLS):
                close = 100.0 + index * 0.3 + offset * 10
                rows.append({
                    "Date": timestamp.strftime("%Y-%m-%d"),
                    "Symbol": symbol,
                    "Open": close - 0.5,
                    "High": close + 1,
                    "Low": close - 1,
                    "Close": close,
                    "Adjusted Close": close,
                    "Volume": 1000 + index,
                })
        pd.DataFrame(rows).to_csv(self.market_csv, index=False)
        self.market_manifest.write_text(
            json.dumps({
                "symbols": list(INDIA_PPO_SYMBOLS),
                "provider": "Fixture provider",
                "source": "Fixture CSV",
                "retrieval_timestamp": "2024-01-11T00:00:00Z",
                "adjustment_methodology": "provider-adjusted-close",
                "license_permission_status": "approved",
                "training_ready": True,
            }),
            encoding="utf-8",
        )

        response = self.client.post(
            "/api/india/portfolio/backtest",
            json={"initial_capital": 50000},
        )

        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertEqual(data["source_type"], "india_historical_csv")
        self.assertFalse(data["synthetic"])
        self.assertFalse(data["trained_agent_used"])
        self.assertFalse(data["training_performed"])
        self.assertEqual(data["partition"], "test")
        self.assertEqual(data["initial_capital"], 50000)
        self.assertGreater(data["steps"], 0)
        self.assertEqual(len(data["portfolio_values"]), data["steps"] + 1)

    def test_failed_runtime_validation_is_reported_without_serving_prices(self):
        frame = pd.read_csv(self.market_csv)
        frame.loc[0, "High"] = 1
        frame.to_csv(self.market_csv, index=False)

        response = self.client.get("/api/india/status")
        symbols = self.client.get("/api/india/symbols")
        prices = self.client.get(
            "/api/india/prices",
            params={
                "symbol": "AAA.NS",
                "start_date": "2024-01-02",
                "end_date": "2024-01-03",
            },
        )

        self.assertEqual(response.status_code, 200, response.text)
        self.assertFalse(response.json()["validation"]["valid"])
        self.assertIn(
            "inconsistent OHLC values detected",
            response.json()["validation"]["issues"],
        )
        self.assertEqual(symbols.json()["symbols"], [])
        self.assertEqual(prices.status_code, 503)


if __name__ == "__main__":
    unittest.main()
