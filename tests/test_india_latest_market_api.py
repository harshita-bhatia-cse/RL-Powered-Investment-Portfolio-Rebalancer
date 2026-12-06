import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.india_market_api import router
from src.data.india_market_provider import (
    IndiaMarketProviderResponse,
    IndiaMarketRequest,
    IndiaProviderResponseError,
)
from src.data.india_stock_universe import INDIA_PPO_SYMBOLS


class FixtureIndiaProvider:
    def fetch(self, request: IndiaMarketRequest) -> IndiaMarketProviderResponse:
        session_date = request.end_date - timedelta(days=1)
        frames = {}
        for symbol in INDIA_PPO_SYMBOLS:
            frames[symbol] = pd.DataFrame([{
                "Date": session_date.isoformat(),
                "Symbol": symbol,
                "Open": 100.0,
                "High": 102.0,
                "Low": 99.0,
                "Close": 101.0,
                "Volume": 1000,
            }])
        return IndiaMarketProviderResponse(
            provider="Offline fixture",
            source="Synthetic API test data",
            symbols=request.symbols,
            start_date=request.start_date,
            end_date=request.end_date,
            retrieved_at=datetime.now(timezone.utc).isoformat(),
            frames=frames,
            action_frames={},
        )


class FailingIndiaProvider:
    def fetch(self, request: IndiaMarketRequest) -> IndiaMarketProviderResponse:
        raise IndiaProviderResponseError("fixture provider failure")


class UnsupportedIndiaProvider:
    def fetch(self, request: IndiaMarketRequest) -> IndiaMarketProviderResponse:
        raise NotImplementedError("fixture provider has no bounded daily fetch")


class IndiaLatestMarketAPITests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.app = FastAPI()
        self.app.include_router(router)
        self.client = TestClient(self.app)

    def tearDown(self):
        self.temp.cleanup()

    def test_endpoint_is_blocked_by_default_without_provider_creation(self):
        self.app.state.india_latest_market_storage_root = (
            Path(self.temp.name) / "runs"
        )
        with patch.dict(
            os.environ,
            {
                "INDIA_DATA_LICENSE_STATUS": "unverified",
                "INDIA_LATEST_DATA_FETCH_ENABLED": "false",
                "INDIA_DATA_PERMISSION_EVIDENCE_REFERENCE": "",
            },
        ), patch(
            "src.api.india_market_api.create_india_market_provider"
        ) as create_provider:
            response = self.client.get("/api/india/market-data/provider-latest")

        self.assertEqual(response.status_code, 503)
        self.assertEqual(
            response.json()["detail"]["code"],
            "india_market_data_permission_required",
        )
        create_provider.assert_not_called()
        self.assertFalse((Path(self.temp.name) / "runs").exists())

    def test_endpoint_returns_snapshot_from_an_injected_offline_provider(self):
        self.app.state.india_latest_market_permission_status = "approved"
        self.app.state.india_latest_market_permission_evidence_reference = (
            "offline-test-reference"
        )
        self.app.state.india_latest_market_fetch_enabled = True
        self.app.state.india_daily_market_provider = FixtureIndiaProvider()
        self.app.state.india_latest_market_storage_root = (
            Path(self.temp.name) / "runs"
        )
        with patch(
            "src.api.india_market_api.create_india_market_provider"
        ) as create_provider:
            response = self.client.get("/api/india/market-data/provider-latest")

        self.assertEqual(response.status_code, 200, response.text)
        payload = response.json()
        self.assertEqual(payload["symbols"], list(INDIA_PPO_SYMBOLS))
        self.assertEqual(payload["validation"]["status"], "valid")
        self.assertEqual(len(payload["market_data"]), 6)
        self.assertEqual(payload["source"]["permission_status"], "approved")
        self.assertEqual(payload["storage"]["file_hashes"].keys(), {
            "raw_provider_response_sha256",
            "validated_ohlcv_sha256",
        })
        create_provider.assert_not_called()

    def test_provider_errors_are_reported_without_exposing_provider_details(self):
        self.app.state.india_latest_market_permission_status = "approved"
        self.app.state.india_latest_market_permission_evidence_reference = (
            "offline-test-reference"
        )
        self.app.state.india_latest_market_fetch_enabled = True
        self.app.state.india_daily_market_provider = FailingIndiaProvider()

        response = self.client.get("/api/india/market-data/provider-latest")

        self.assertEqual(response.status_code, 502)
        self.assertEqual(
            response.json()["detail"]["code"],
            "india_market_provider_error",
        )
        self.assertNotIn("fixture provider failure", response.text)

    def test_unsupported_provider_is_rejected_without_fetching_wider_history(self):
        self.app.state.india_latest_market_permission_status = "approved"
        self.app.state.india_latest_market_permission_evidence_reference = (
            "offline-test-reference"
        )
        self.app.state.india_latest_market_fetch_enabled = True
        self.app.state.india_daily_market_provider = UnsupportedIndiaProvider()

        response = self.client.get("/api/india/market-data/provider-latest")

        self.assertEqual(response.status_code, 503)
        self.assertEqual(
            response.json()["detail"]["code"],
            "india_market_provider_unsupported",
        )


if __name__ == "__main__":
    unittest.main()
