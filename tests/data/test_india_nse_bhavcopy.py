import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.data.india_nse_bhavcopy import parse_nse_cm_bhavcopy_csv
from src.data.india_stock_universe import INDIA_PPO_SYMBOLS
from src.data.indian_etf_csv import (
    IndianETFIngestionConfig,
    ingest_indian_etf_csv,
)


SAMPLE_PATH = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "india_daily"
    / "raw"
    / "samples"
    / "BhavCopy_NSE_CM_0_0_0_20261030_F_0000.csv"
)


class IndiaNSEBhavcopyTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_parses_supplied_cm_udiff_sample(self):
        parsed = parse_nse_cm_bhavcopy_csv(SAMPLE_PATH)

        self.assertEqual(tuple(parsed["Symbol"]), INDIA_PPO_SYMBOLS)
        self.assertEqual(parsed["Date"].unique().tolist(), ["2026-10-30"])
        self.assertEqual(
            list(parsed.columns),
            ["Date", "Symbol", "Open", "High", "Low", "Close", "Volume"],
        )
        self.assertNotIn("Adjusted Close", parsed.columns)
        self.assertEqual(
            parsed.set_index("Symbol")["Close"].to_dict(),
            {
                "RELIANCE.NS": 1164.90,
                "TCS.NS": 2502.60,
                "INFY.NS": 1185.00,
                "HDFCBANK.NS": 692.80,
                "ICICIBANK.NS": 1398.00,
                "SBIN.NS": 961.85,
            },
        )

    def test_filters_non_cm_non_stock_and_non_eq_rows(self):
        source = pd.read_csv(SAMPLE_PATH)
        reliance = source.loc[source["TckrSymb"] == "RELIANCE"].iloc[[0]].copy()
        other_rows = []
        for column, value in (
            ("Sgmt", "FO"),
            ("FinInstrmTp", "OPT"),
            ("SctySrs", "BE"),
        ):
            row = reliance.copy()
            row[column] = value
            other_rows.append(row)
        fixture = pd.concat([reliance, *other_rows], ignore_index=True)
        fixture_path = self.root / "filter_rows.csv"
        fixture.to_csv(fixture_path, index=False)

        parsed = parse_nse_cm_bhavcopy_csv(fixture_path)

        self.assertEqual(parsed["Symbol"].tolist(), ["RELIANCE.NS"])

    def test_rejects_missing_udiff_columns(self):
        source = pd.read_csv(SAMPLE_PATH).drop(columns=["TtlTradgVol"])
        fixture_path = self.root / "missing_volume.csv"
        source.to_csv(fixture_path, index=False)

        with self.assertRaisesRegex(ValueError, "missing columns: TtlTradgVol"):
            parse_nse_cm_bhavcopy_csv(fixture_path)

    def test_rejects_invalid_selected_ohlc(self):
        source = pd.read_csv(SAMPLE_PATH)
        row = source.loc[source["TckrSymb"] == "RELIANCE"].iloc[[0]].copy()
        row.loc[:, "HghPric"] = 100
        fixture_path = self.root / "invalid_ohlc.csv"
        row.to_csv(fixture_path, index=False)

        with self.assertRaisesRegex(ValueError, "invalid dates, OHLC prices or volume"):
            parse_nse_cm_bhavcopy_csv(fixture_path)

    def test_parser_output_passes_ingestion_but_is_not_training_ready(self):
        parsed = parse_nse_cm_bhavcopy_csv(SAMPLE_PATH)
        csv_path = self.root / "parsed_bhavcopy.csv"
        parsed.to_csv(csv_path, index=False)
        config = IndianETFIngestionConfig(
            symbols=INDIA_PPO_SYMBOLS,
            provider="NSE CM-UDiFF Bhavcopy",
            retrieval_timestamp="2026-11-01T00:00:00Z",
            adjustment_methodology="not supplied by source",
            license_permission_status="unverified",
        )

        report = ingest_indian_etf_csv(
            csv_path,
            config,
            output_dir=self.root / "ingestion",
        )

        self.assertTrue(report["valid"])
        self.assertFalse(report["training_ready"])
        self.assertEqual(report["validated_row_count"], len(INDIA_PPO_SYMBOLS))
        self.assertEqual(report["common_sessions"]["count"], 1)
        self.assertFalse(report["adjusted_close_available"])
        self.assertEqual(report["license_permission_status"], "unverified")
        self.assertIn(
            "data usage permission is not explicitly approved",
            report["training_readiness_reasons"],
        )


if __name__ == "__main__":
    unittest.main()
