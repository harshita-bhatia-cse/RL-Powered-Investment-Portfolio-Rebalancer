import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.data.india_stock_universe import INDIA_PPO_SYMBOLS
from src.data.india_training_readiness import (
    build_india_training_readiness_report,
)


class IndiaTrainingReadinessReportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.csv_path = self.root / "source.csv"
        self.manifest_path = self.root / "market_manifest.json"
        dates = pd.bdate_range("2024-01-02", periods=4)
        rows = []
        for index, timestamp in enumerate(dates):
            for offset, symbol in enumerate(INDIA_PPO_SYMBOLS):
                close = 100.0 + index + offset
                rows.append({
                    "Date": timestamp.strftime("%Y-%m-%d"),
                    "Symbol": symbol,
                    "Open": close - 1,
                    "High": close + 2,
                    "Low": close - 2,
                    "Close": close,
                    "Adjusted Close": close,
                    "Volume": 1000,
                })
        pd.DataFrame(rows).to_csv(self.csv_path, index=False)
        self.manifest_path.write_text(json.dumps({
            "symbols": list(INDIA_PPO_SYMBOLS),
            "provider": "Fixture provider",
            "source": "Fixture",
            "retrieval_timestamp": "2024-01-08T00:00:00Z",
            "adjustment_methodology": "provider-adjusted-close",
            "license_permission_status": "unverified",
            "training_ready": False,
        }), encoding="utf-8")

    def tearDown(self):
        self.temp.cleanup()

    def test_report_contains_six_symbol_history_and_permission_blocker(self):
        source_before = self.csv_path.read_bytes()

        report = build_india_training_readiness_report(
            market_csv=self.csv_path,
            market_manifest=self.manifest_path,
            minimum_common_sessions=4,
        )

        self.assertEqual(report["symbols"], list(INDIA_PPO_SYMBOLS))
        self.assertEqual(report["row_count"], 24)
        self.assertEqual(
            report["rows_by_symbol"],
            {symbol: 4 for symbol in INDIA_PPO_SYMBOLS},
        )
        self.assertEqual(report["common_sessions"]["count"], 4)
        self.assertFalse(report["training_ready"])
        self.assertIn(
            "data usage permission is not explicitly approved",
            report["training_readiness_reasons"],
        )
        self.assertEqual(source_before, self.csv_path.read_bytes())


if __name__ == "__main__":
    unittest.main()
