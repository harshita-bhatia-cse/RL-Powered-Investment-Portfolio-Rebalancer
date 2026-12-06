import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.api.india_market_api import IndiaSyntheticSimulationResponse
from src.data.india_stock_universe import INDIA_PPO_SYMBOLS
from src.data.india_synthetic_market import (
    IndiaSyntheticMarketConfig,
    generate_india_synthetic_market_data,
)
from src.rl.india_synthetic_training import prepare_india_synthetic_training
from src.services.india_synthetic_portfolio import (
    IndiaSyntheticPortfolioService,
)


class FixtureModel:
    def predict(self, observation, deterministic=True):
        return np.ones(len(INDIA_PPO_SYMBOLS) + 1, dtype=np.float32), None


class IndiaSyntheticPortfolioTests(unittest.TestCase):
    def test_seven_sessions_are_idempotent_and_include_comparable_benchmarks(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            data_run = generate_india_synthetic_market_data(
                IndiaSyntheticMarketConfig(
                    seed=11,
                    sessions=360,
                    end_date="2026-12-04",
                ),
                output_root=root / "data",
            )
            preparation = prepare_india_synthetic_training(
                data_csv=data_run["data_path"],
                data_manifest=data_run["manifest_path"],
            )
            artifact_run = root / "artifacts" / "test-run"
            artifact_run.mkdir(parents=True)
            model_path = artifact_run / "model.zip"
            model_path.write_bytes(b"synthetic PPO test model")
            model_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()
            market_manifest = json.loads(
                Path(data_run["manifest_path"]).read_text(encoding="utf-8")
            )
            training_manifest = {
                "run_id": "test-run",
                "training_timestamp": "2026-12-06T00:00:00Z",
                "synthetic_data": True,
                "data_source": "synthetic_generator",
                "synthetic_dataset_id": data_run["dataset_id"],
                "synthetic_dataset_manifest": data_run["manifest_path"],
                "synthetic_dataset_csv": data_run["data_path"],
                "random_seed": 11,
                "symbol_universe": list(INDIA_PPO_SYMBOLS),
                "feature_names": list(preparation.scaler.feature_names),
                "feature_scaler": {
                    "means": list(preparation.scaler.means),
                    "scales": list(preparation.scaler.scales),
                },
                "environment_configuration": {
                    "initial_capital": 100_000.0,
                    "transaction_cost_rate": 0.001,
                    "slippage_bps": 5.0,
                    "max_asset_weight": 0.35,
                    "min_cash_weight": 0.02,
                },
                "model_path": str(model_path),
                "model_sha256": model_hash,
            }
            manifest_path = artifact_run / "model.manifest.json"
            manifest_path.write_text(
                json.dumps(training_manifest),
                encoding="utf-8",
            )
            self.assertTrue(market_manifest["synthetic_data"])

            service = IndiaSyntheticPortfolioService(
                artifact_root=root / "artifacts",
                simulation_root=root / "simulations",
            )
            with patch(
                "stable_baselines3.PPO.load",
                return_value=FixtureModel(),
            ) as load_model:
                first = service.run_seven_session_simulation()
                second = service.run_seven_session_simulation()
            simulation_reports = list((root / "simulations").glob("*.json"))
            self.assertEqual(len(simulation_reports), 1)

        self.assertEqual(len(first["sessions"]), 7)
        self.assertEqual(first["simulation_id"], second["simulation_id"])
        self.assertEqual(first["sessions"], second["sessions"])
        self.assertEqual(
            IndiaSyntheticSimulationResponse.model_validate(first).simulation_id,
            first["simulation_id"],
        )
        self.assertEqual(first["initial_capital"], 100_000.0)
        self.assertEqual(
            first["performance"]["comparison_period"]["transaction_cost_rate"],
            0.001,
        )
        self.assertEqual(
            set(first["performance"]["benchmarks"]),
            {"equal_weight", "buy_and_hold"},
        )
        self.assertEqual(first["simulation_date_range"]["trading_sessions"], 7)
        self.assertEqual(first["sessions"][-1]["date"],
                         first["latest_portfolio"]["date"])
        self.assertTrue(first["synthetic"])
        self.assertEqual(first["source_type"], "india_synthetic")
        self.assertEqual(load_model.call_count, 1)


if __name__ == "__main__":
    unittest.main()
