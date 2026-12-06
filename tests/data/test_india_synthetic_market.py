import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.india_daily_preprocessing import load_indian_daily_dataset
from src.data.india_stock_universe import INDIA_PPO_SYMBOLS
from src.data.india_synthetic_features import add_india_synthetic_features
from src.data.india_synthetic_market import (
    IndiaSyntheticMarketConfig,
    generate_india_synthetic_market_data,
    load_latest_india_synthetic_market_data,
)


class IndiaSyntheticMarketTests(unittest.TestCase):
    def test_seed_reproduces_ohlcv_and_manifest_is_explicitly_synthetic(self):
        config = IndiaSyntheticMarketConfig(
            seed=23,
            sessions=320,
            end_date="2026-12-04",
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            first = generate_india_synthetic_market_data(
                config,
                output_root=root / "first",
            )
            second = generate_india_synthetic_market_data(
                config,
                output_root=root / "second",
            )

            first_bytes = Path(first["data_path"]).read_bytes()
            second_bytes = Path(second["data_path"]).read_bytes()
            manifest = json.loads(
                Path(first["manifest_path"]).read_text(encoding="utf-8")
            )

        self.assertEqual(first_bytes, second_bytes)
        self.assertEqual(first["dataset_id"], second["dataset_id"])
        self.assertTrue(manifest["synthetic_data"])
        self.assertEqual(manifest["data_source"], "synthetic_generator")
        self.assertEqual(manifest["random_seed"], 23)
        self.assertEqual(manifest["symbol_universe"], list(INDIA_PPO_SYMBOLS))
        self.assertEqual(manifest["date_range"]["sessions"], 320)
        self.assertIn("not an NSE holiday calendar", manifest["session_calendar"])

    def test_six_stock_ohlcv_is_valid_and_adjusted_close_is_labeled_synthetic(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            result = generate_india_synthetic_market_data(
                IndiaSyntheticMarketConfig(
                    seed=9,
                    sessions=320,
                    end_date="2026-12-04",
                ),
                output_root=temp_dir,
            )
            frame = pd.read_csv(result["data_path"])

        self.assertEqual(frame["Symbol"].drop_duplicates().tolist(), list(INDIA_PPO_SYMBOLS))
        self.assertEqual(frame.groupby("Date")["Symbol"].nunique().min(), 6)
        self.assertTrue((frame["Open"] > 0).all())
        self.assertTrue((frame["High"] >= frame["Open"]).all())
        self.assertTrue((frame["High"] >= frame["Close"]).all())
        self.assertTrue((frame["Low"] <= frame["Open"]).all())
        self.assertTrue((frame["Low"] <= frame["Close"]).all())
        self.assertTrue((frame["Volume"] >= 0).all())
        self.assertTrue(np.allclose(frame["Adjusted Close"], frame["Close"]))
        self.assertFalse(frame.duplicated(["Date", "Symbol"]).any())

    def test_generator_refuses_an_existing_run_directory(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            result = generate_india_synthetic_market_data(
                IndiaSyntheticMarketConfig(
                    seed=17,
                    sessions=320,
                    end_date="2026-12-04",
                ),
                output_root=temp_dir,
            )
            original = Path(result["data_path"]).read_bytes()
            Path(result["data_path"]).write_bytes(original + b"sentinel")
            another = generate_india_synthetic_market_data(
                IndiaSyntheticMarketConfig(
                    seed=17,
                    sessions=320,
                    end_date="2026-12-04",
                ),
                output_root=temp_dir,
            )

            self.assertNotEqual(result["run_directory"], another["run_directory"])
            self.assertEqual(
                Path(result["data_path"]).read_bytes(),
                original + b"sentinel",
            )

    def test_latest_loader_rejects_missing_stock_sessions(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            result = generate_india_synthetic_market_data(
                IndiaSyntheticMarketConfig(
                    seed=17,
                    sessions=320,
                    end_date="2026-12-04",
                ),
                output_root=temp_dir,
            )
            csv_path = Path(result["data_path"])
            frame = pd.read_csv(csv_path).iloc[:-1]
            frame.to_csv(csv_path, index=False, float_format="%.8f")
            manifest_path = Path(result["manifest_path"])
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["market_data_sha256"] = hashlib.sha256(
                csv_path.read_bytes()
            ).hexdigest()
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "inconsistent stock-session counts"):
                load_latest_india_synthetic_market_data(output_root=temp_dir)

    def test_synthetic_features_are_causal_and_keep_chronological_splits(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            generated = generate_india_synthetic_market_data(
                IndiaSyntheticMarketConfig(
                    seed=4,
                    sessions=360,
                    end_date="2026-12-04",
                ),
                output_root=temp_dir,
            )
            dataset = load_indian_daily_dataset(
                generated["data_path"],
                manifest_json=generated["manifest_path"],
                symbols=INDIA_PPO_SYMBOLS,
            )
            features = add_india_synthetic_features(dataset)

            changed_frame = pd.read_csv(generated["data_path"])
            last_date = changed_frame["Date"].max()
            changed_frame.loc[changed_frame["Date"] == last_date, "Close"] *= 1.5
            changed_frame.loc[changed_frame["Date"] == last_date, "High"] *= 2.0
            changed_frame.loc[
                changed_frame["Date"] == last_date, "Adjusted Close"
            ] *= 1.5
            changed_csv = Path(temp_dir) / "changed.csv"
            changed_frame.to_csv(changed_csv, index=False)
            changed_dataset = load_indian_daily_dataset(
                changed_csv,
                manifest_json=generated["manifest_path"],
                symbols=INDIA_PPO_SYMBOLS,
            )
            changed_features = add_india_synthetic_features(changed_dataset)

        self.assertGreater(len(features.features.columns), 12)
        self.assertTrue(features.features.index.equals(changed_features.features.index))
        self.assertTrue(np.allclose(
            features.features.iloc[:-1].to_numpy(),
            changed_features.features.iloc[:-1].to_numpy(),
        ))
        self.assertLess(features.splits.train[1], features.splits.validation[0])
        self.assertLess(features.splits.validation[1], features.splits.test[0])


if __name__ == "__main__":
    unittest.main()
