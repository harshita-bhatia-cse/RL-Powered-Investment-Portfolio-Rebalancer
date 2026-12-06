import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import pandas as pd

from src.data.india_nse_bhavcopy_batch import (
    DEFAULT_OUTPUT_DIR,
    OUTPUT_CSV_NAME,
    OUTPUT_REPORT_NAME,
    ingest_nse_bhavcopy_batch,
    main,
)
from src.data.india_stock_universe import INDIA_PPO_SYMBOLS


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROTECTED_PROJECT_FILES = (
    Path("data/india_daily/validated/indian_etf_validated.csv"),
    Path("data/india_daily/india_market_data_manifest.json"),
    Path("data/india_daily/india_ppo_six_stock_readiness.json"),
    Path(
        "data/india_daily/raw/samples/"
        "BhavCopy_NSE_CM_0_0_0_20261030_F_0000.csv"
    ),
)


def udiff_row(date: str, symbol: str, price: float) -> dict[str, object]:
    return {
        "TradDt": date,
        "BizDt": date,
        "Sgmt": "CM",
        "Src": "NSE",
        "FinInstrmTp": "STK",
        "FinInstrmId": "1234",
        "ISIN": "IN0000000000",
        "TckrSymb": symbol.removesuffix(".NS"),
        "SctySrs": "EQ",
        "FinInstrmNm": "TEST FIXTURE",
        "OpnPric": price,
        "HghPric": price + 2,
        "LwPric": price - 2,
        "ClsPric": price + 1,
        "PrvsClsgPric": 9999,
        "TtlTradgVol": 1000,
    }


class IndiaNSEBhavcopyBatchTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.input_dir = self.root / "input"
        self.output_dir = self.root / "output"
        self.input_dir.mkdir()

    def tearDown(self):
        self.temp_dir.cleanup()

    def write_bhavcopy(
        self,
        filename: str,
        rows: list[dict[str, object]],
    ) -> Path:
        path = self.input_dir / filename
        pd.DataFrame(rows).to_csv(path, index=False)
        return path

    def rows_for_date(
        self,
        date: str,
        *,
        missing_symbols: tuple[str, ...] = (),
        price_offset: float = 100,
    ) -> list[dict[str, object]]:
        return [
            udiff_row(date, symbol, price_offset + index)
            for index, symbol in enumerate(INDIA_PPO_SYMBOLS)
            if symbol not in missing_symbols
        ]

    def test_combines_files_sorts_by_date_and_universe_and_keeps_provenance(self):
        self.write_bhavcopy(
            "later.csv",
            self.rows_for_date("2026-11-02", price_offset=200),
        )
        self.write_bhavcopy(
            "earlier.csv",
            self.rows_for_date("2026-10-30", price_offset=100),
        )

        report = ingest_nse_bhavcopy_batch(
            input_dir=self.input_dir,
            output_dir=self.output_dir,
        )

        self.assertEqual(report["status"], "completed")
        self.assertEqual(report["files_discovered_count"], 2)
        self.assertEqual(report["files_processed_count"], 2)
        self.assertEqual(report["files_rejected_count"], 0)
        self.assertEqual(report["records_extracted"], 12)
        self.assertEqual(report["unique_trading_dates"]["count"], 2)
        self.assertEqual(report["common_trading_sessions"]["count"], 2)
        self.assertEqual(report["missing_stock_date_combinations"], [])
        self.assertTrue(Path(report["report_path"]).is_file())
        self.assertTrue(Path(report["output_csv"]).is_file())

        records = pd.read_csv(report["output_csv"])
        expected_pairs = [
            (date, symbol)
            for date in ("2026-10-30", "2026-11-02")
            for symbol in INDIA_PPO_SYMBOLS
        ]
        self.assertEqual(list(zip(records["Date"], records["Symbol"])), expected_pairs)
        self.assertEqual(
            list(records.columns),
            [
                "Date",
                "Symbol",
                "Open",
                "High",
                "Low",
                "Close",
                "Volume",
                "Source File",
                "Source SHA256",
                "Ingested At",
            ],
        )
        self.assertNotIn("Adjusted Close", records.columns)
        self.assertEqual(records.loc[0, "Close"], 101)
        self.assertNotEqual(records.loc[0, "Close"], 9999)
        self.assertEqual(
            set(records["Source File"]),
            {"earlier.csv", "later.csv"},
        )
        self.assertTrue(records["Source SHA256"].str.len().eq(64).all())
        self.assertTrue(records["Ingested At"].notna().all())
        self.assertEqual(report["license_permission_status"], "unverified")
        saved_report = json.loads(Path(report["report_path"]).read_text(encoding="utf-8"))
        self.assertEqual(saved_report["report_path"], report["report_path"])

    def test_duplicate_symbol_date_across_files_blocks_combined_csv(self):
        self.write_bhavcopy(
            "first.csv",
            self.rows_for_date("2026-10-30"),
        )
        self.write_bhavcopy(
            "second.csv",
            [udiff_row("2026-10-30", "RELIANCE.NS", 150)],
        )

        report = ingest_nse_bhavcopy_batch(
            input_dir=self.input_dir,
            output_dir=self.output_dir,
        )

        self.assertEqual(report["status"], "duplicate_conflicts")
        self.assertEqual(len(report["duplicate_records"]), 1)
        self.assertEqual(report["duplicate_records"][0]["Symbol"], "RELIANCE.NS")
        self.assertEqual(
            report["duplicate_records"][0]["source_files"],
            ["first.csv", "second.csv"],
        )
        self.assertIsNone(report["output_csv"])
        self.assertFalse((self.output_dir / OUTPUT_CSV_NAME).exists())
        self.assertTrue((self.output_dir / OUTPUT_REPORT_NAME).is_file())
        self.assertTrue(any(
            error.get("type") == "duplicate_symbol_date_across_files"
            for error in report["validation_errors"]
        ))

    def test_invalid_file_is_rejected_and_valid_file_is_reported_as_partial(self):
        self.write_bhavcopy("valid.csv", self.rows_for_date("2026-10-30"))
        bad_path = self.input_dir / "malformed.csv"
        pd.DataFrame([{"WrongColumn": "bad"}]).to_csv(bad_path, index=False)

        report = ingest_nse_bhavcopy_batch(
            input_dir=self.input_dir,
            output_dir=self.output_dir,
        )

        self.assertEqual(report["status"], "partial")
        self.assertEqual(report["files_processed_count"], 1)
        self.assertEqual(report["files_rejected_count"], 1)
        self.assertEqual(report["files_rejected"][0]["filename"], "malformed.csv")
        self.assertIn("unsupported NSE Bhavcopy CSV schema", report["files_rejected"][0]["reason"])
        self.assertEqual(report["records_extracted"], 6)
        self.assertTrue(Path(report["output_csv"]).is_file())

    def test_reports_missing_stock_date_combinations(self):
        self.write_bhavcopy(
            "two_sessions.csv",
            self.rows_for_date("2026-10-30")
            + self.rows_for_date(
                "2026-11-02",
                missing_symbols=("SBIN.NS",),
                price_offset=200,
            ),
        )

        report = ingest_nse_bhavcopy_batch(
            input_dir=self.input_dir,
            output_dir=self.output_dir,
        )

        self.assertEqual(report["records_extracted"], 11)
        self.assertEqual(report["unique_trading_dates"]["count"], 2)
        self.assertEqual(report["common_trading_sessions"], {
            "count": 1,
            "dates": ["2026-10-30"],
        })
        self.assertEqual(
            report["missing_stock_date_combinations"],
            [{"Date": "2026-11-02", "Symbol": "SBIN.NS"}],
        )

    def test_empty_input_writes_only_an_empty_batch_report(self):
        report = ingest_nse_bhavcopy_batch(
            input_dir=self.input_dir,
            output_dir=self.output_dir,
        )

        self.assertEqual(report["status"], "empty")
        self.assertEqual(report["files_discovered"], [])
        self.assertEqual(report["files_processed"], [])
        self.assertEqual(report["files_rejected"], [])
        self.assertEqual(report["records_extracted"], 0)
        self.assertIsNone(report["output_csv"])
        self.assertTrue((self.output_dir / OUTPUT_REPORT_NAME).is_file())
        self.assertFalse((self.output_dir / OUTPUT_CSV_NAME).exists())

    def test_existing_project_datasets_and_manifests_remain_unchanged(self):
        protected = [PROJECT_ROOT / path for path in PROTECTED_PROJECT_FILES]
        self.assertTrue(all(path.is_file() for path in protected))
        hashes_before = {
            path: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in protected
        }
        self.write_bhavcopy("one_session.csv", self.rows_for_date("2026-10-30"))

        ingest_nse_bhavcopy_batch(
            input_dir=self.input_dir,
            output_dir=self.output_dir,
        )

        hashes_after = {
            path: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in protected
        }
        self.assertEqual(hashes_after, hashes_before)

    def test_refuses_to_overwrite_an_existing_batch_output_directory(self):
        self.write_bhavcopy("one_session.csv", self.rows_for_date("2026-10-30"))
        self.output_dir.mkdir()
        marker = self.output_dir / "keep.txt"
        marker.write_text("unchanged", encoding="utf-8")

        with self.assertRaisesRegex(FileExistsError, "refusing to overwrite"):
            ingest_nse_bhavcopy_batch(
                input_dir=self.input_dir,
                output_dir=self.output_dir,
            )

        self.assertEqual(marker.read_text(encoding="utf-8"), "unchanged")

    def test_cli_selects_custom_output_directory_and_keeps_default(self):
        self.write_bhavcopy("one_session.csv", self.rows_for_date("2026-10-30"))
        custom_output = (
            self.root
            / "data"
            / "india_daily"
            / "processed"
            / "bhavcopy_batch_test"
        )
        self.assertEqual(
            DEFAULT_OUTPUT_DIR,
            PROJECT_ROOT
            / "data"
            / "india_daily"
            / "processed"
            / "bhavcopy_batch",
        )
        stdout = io.StringIO()

        with redirect_stdout(stdout):
            main([
                "--input-dir",
                str(self.input_dir),
                "--output-dir",
                str(custom_output),
            ])

        summary = json.loads(stdout.getvalue())
        self.assertEqual(summary["status"], "completed")
        self.assertTrue((custom_output / OUTPUT_CSV_NAME).is_file())
        self.assertTrue((custom_output / OUTPUT_REPORT_NAME).is_file())
        self.assertEqual(
            Path(summary["report_path"]).parent.resolve(),
            custom_output.resolve(),
        )


if __name__ == "__main__":
    unittest.main()
