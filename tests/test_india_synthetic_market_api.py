import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.india_market_api import router
from src.data.india_stock_universe import INDIA_PPO_SYMBOLS
from src.data.india_synthetic_market import (
    IndiaSyntheticMarketConfig,
    generate_india_synthetic_market_data,
)


class IndiaSyntheticMarketAPITests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.app = FastAPI()
        self.app.include_router(router)
        self.app.state.india_synthetic_data_root = self.root / "synthetic-data"
        self.app.state.india_synthetic_ppo_artifact_root = self.root / "missing-models"
        self.app.state.india_synthetic_simulation_root = self.root / "simulations"
        self.client = TestClient(self.app)

    def tearDown(self):
        self.temp.cleanup()

    def test_latest_market_data_is_generated_and_explicitly_synthetic(self):
        generate_india_synthetic_market_data(
            IndiaSyntheticMarketConfig(
                seed=29,
                sessions=320,
                end_date="2026-12-04",
            ),
            output_root=self.app.state.india_synthetic_data_root,
        )

        with patch(
            "src.api.india_market_api.create_india_market_provider",
            side_effect=AssertionError("synthetic latest must not call a provider"),
        ):
            response = self.client.get("/api/india/market-data/latest")

        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertTrue(data["synthetic"])
        self.assertEqual(data["source_type"], "india_synthetic")
        self.assertEqual(data["symbols"], list(INDIA_PPO_SYMBOLS))
        self.assertEqual(data["date_range"]["trading_sessions"], 7)
        self.assertEqual(len(data["data"]), 7 * len(INDIA_PPO_SYMBOLS))
        self.assertIn("not actual NSE prices", data["disclaimer"])

    def test_latest_market_data_returns_unavailable_without_generated_data(self):
        response = self.client.get("/api/india/market-data/latest")

        self.assertEqual(response.status_code, 503)
        self.assertIn("generate the synthetic dataset first", response.json()["detail"])

    def test_portfolio_endpoints_fail_clearly_when_model_artifact_is_missing(self):
        response = self.client.get("/api/india/portfolio")

        self.assertEqual(response.status_code, 503)
        self.assertIn("No trained India synthetic PPO artifact", response.json()["detail"])

    def test_simulation_rejects_non_positive_initial_capital(self):
        response = self.client.post(
            "/api/india/simulation/run",
            json={"initial_capital": -1},
        )

        self.assertEqual(response.status_code, 422)


if __name__ == "__main__":
    unittest.main()
