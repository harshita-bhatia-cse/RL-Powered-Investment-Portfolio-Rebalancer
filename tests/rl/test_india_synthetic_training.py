import tempfile
import unittest
from pathlib import Path

from src.data.india_stock_universe import INDIA_PPO_SYMBOLS
from src.data.india_synthetic_market import (
    IndiaSyntheticMarketConfig,
    generate_india_synthetic_market_data,
)
from src.rl.india_synthetic_training import (
    prepare_india_synthetic_training,
)


class IndiaSyntheticTrainingPreparationTests(unittest.TestCase):
    def test_synthetic_provenance_builds_independent_chronological_envs(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            data_run = generate_india_synthetic_market_data(
                IndiaSyntheticMarketConfig(
                    seed=12,
                    sessions=360,
                    end_date="2026-12-04",
                ),
                output_root=Path(temp_dir) / "data",
            )

            preparation = prepare_india_synthetic_training(
                data_csv=data_run["data_path"],
                data_manifest=data_run["manifest_path"],
            )

        dataset = preparation.dataset
        self.assertEqual(dataset.symbols, INDIA_PPO_SYMBOLS)
        self.assertGreater(len(dataset.features.columns), 12)
        self.assertLess(dataset.splits.train[1], dataset.splits.validation[0])
        self.assertLess(dataset.splits.validation[1], dataset.splits.test[0])
        self.assertTrue(preparation.bundle.train_env.metadata["synthetic"])
        self.assertTrue(preparation.bundle.validation_env.metadata["synthetic"])
        self.assertTrue(preparation.bundle.test_env.metadata["synthetic"])
        self.assertEqual(
            preparation.bundle.test_env.metadata["source_type"],
            "india_synthetic",
        )

    def test_non_synthetic_manifest_is_rejected_by_synthetic_path(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            data_run = generate_india_synthetic_market_data(
                IndiaSyntheticMarketConfig(
                    seed=3,
                    sessions=320,
                    end_date="2026-12-04",
                ),
                output_root=Path(temp_dir) / "data",
            )
            manifest_path = Path(data_run["manifest_path"])
            manifest_path.write_text(
                manifest_path.read_text(encoding="utf-8").replace(
                    '"synthetic_data": true',
                    '"synthetic_data": false',
                ),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "only accepts generated synthetic data"):
                prepare_india_synthetic_training(
                    data_csv=data_run["data_path"],
                    data_manifest=manifest_path,
                )


if __name__ == "__main__":
    unittest.main()
