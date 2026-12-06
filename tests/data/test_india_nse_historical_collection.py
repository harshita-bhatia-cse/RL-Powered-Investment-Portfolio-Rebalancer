import hashlib
import io
import json
import shutil
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import pandas as pd

from src.data.india_nse_historical_collection import (
    COLLECTION_REPORT_NAME,
    IndiaNSECollectionConfig,
    collect_india_nse_history,
    main,
    require_download_permission,
)
from src.data.india_stock_universe import INDIA_PPO_SYMBOLS


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SAMPLE_PATH = (
    PROJECT_ROOT
    / "data"
    / "india_daily"
    / "raw"
    / "samples"
    / "BhavCopy_NSE_CM_0_0_0_20261030_F_0000.csv"
)
PROTECTED_PROJECT_FILES = (
    Path("data/india_daily/validated/indian_etf_validated.csv"),
    Path("data/india_daily/india_market_data_manifest.json"),
    Path("data/india_daily/india_ppo_six_stock_readiness.json"),
    Path("data/india_daily/processed/bhavcopy_batch_test/india_nse_bhavcopy_batch.csv"),
    Path("data/india_daily/processed/bhavcopy_batch_test/india_nse_bhavcopy_batch_report.json"),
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


class IndiaNSEHistoricalCollectionTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.input_dir = self.root / "archive"
        self.output_dir = self.root / "collection"
        self.input_dir.mkdir()

    def tearDown(self):
        self.temp_dir.cleanup()

    def config(
        self,
        expected_dates=("2026-10-30",),
        *,
        permission_status="unverified",
        downloads_enabled=False,
    ):
        return IndiaNSECollectionConfig(
            start_date="2026-10-01",
            end_date="2026-11-30",
            expected_trading_dates=expected_dates,
            permission_status=permission_status,
            downloads_enabled=downloads_enabled,
            expected_calendar_source="local test fixture",
        )

    @staticmethod
    def filename(date: str) -> str:
        return f"BhavCopy_NSE_CM_0_0_0_{date.replace('-', '')}_F_0000.csv"

    def rows_for_date(self, date: str, *, missing_symbols=()):
        return [
            udiff_row(date, symbol, 100 + index)
            for index, symbol in enumerate(INDIA_PPO_SYMBOLS)
            if symbol not in missing_symbols
        ]

    def write_file(self, date: str, *, rows=None, filename=None, folder=None):
        destination = self.input_dir
        if folder:
            destination = destination / folder
            destination.mkdir(parents=True, exist_ok=True)
        destination.mkdir(parents=True, exist_ok=True)
        path = destination / (filename or self.filename(date))
        pd.DataFrame(rows or self.rows_for_date(date)).to_csv(path, index=False)
        return path

    def collect(self, config=None, **kwargs):
        return collect_india_nse_history(
            config or self.config(),
            input_dir=self.input_dir,
            output_dir=self.output_dir,
            **kwargs,
        )

    def test_missing_expected_dates_and_filenames_are_reported(self):
        self.write_file("2026-10-30")

        report = self.collect(self.config(
            expected_dates=("2026-10-30", "2026-11-02"),
        ))

        self.assertEqual(report["files_available_count"], 1)
        self.assertEqual(report["missing_dates"], ["2026-11-02"])
        self.assertEqual(report["missing_files"], [{
            "date": "2026-11-02",
            "expected_filename": self.filename("2026-11-02"),
        }])
        self.assertEqual(report["status"], "incomplete")

    def test_already_available_file_and_optional_provenance_are_tracked(self):
        path = self.write_file("2026-10-30")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        (self.input_dir / "provenance.json").write_text(
            json.dumps({
                "files": {
                    path.name: {
                        "source_url": "https://example.invalid/nse",
                        "download_date": "2026-11-01",
                        "original_filename": path.name,
                        "sha256": digest,
                    },
                },
            }),
            encoding="utf-8",
        )

        report = self.collect()

        self.assertEqual(report["missing_dates"], [])
        self.assertEqual(report["files_available_count"], 1)
        self.assertEqual(report["files_available"][0]["source_url"],
                         "https://example.invalid/nse")
        self.assertEqual(report["files_available"][0]["download_date"], "2026-11-01")
        self.assertEqual(report["files_available"][0]["original_filename"], path.name)
        self.assertEqual(report["files_available"][0]["sha256"], digest)
        self.assertEqual(report["permission_status"], "unverified")
        self.assertFalse(report["downloads_performed"])

    def test_duplicate_local_file_dates_are_rejected(self):
        self.write_file("2026-10-30", folder="copy_a")
        self.write_file("2026-10-30", folder="copy_b")

        report = self.collect()

        self.assertEqual(report["duplicate_file_dates"], [{
            "date": "2026-10-30",
            "filenames": [
                "copy_a/" + self.filename("2026-10-30"),
                "copy_b/" + self.filename("2026-10-30"),
            ],
        }])
        self.assertEqual(report["files_available_count"], 0)
        self.assertEqual(report["files_rejected_count"], 2)
        self.assertEqual(report["missing_dates"], ["2026-10-30"])

    def test_duplicate_expected_dates_are_reported(self):
        self.write_file("2026-10-30")

        report = self.collect(self.config(
            expected_dates=("2026-10-30", "2026-10-30"),
        ))

        self.assertEqual(report["duplicate_expected_dates"], ["2026-10-30"])
        self.assertTrue(any(
            "duplicate expected trading date" in error["reason"]
            for error in report["validation_errors"]
        ))
        self.assertEqual(report["status"], "incomplete")

    def test_invalid_filenames_and_invalid_filename_dates_are_rejected(self):
        self.write_file(
            "2026-10-30",
            filename="not_a_bhavcopy.csv",
        )
        self.write_file(
            "2026-10-30",
            filename="BhavCopy_NSE_CM_0_0_0_20260230_F_0000.csv",
        )

        report = self.collect()

        self.assertEqual(report["files_rejected_count"], 2)
        reasons = {item["filename"]: item["reason"] for item in report["files_rejected"]}
        self.assertIn("does not match the observed NSE CM Bhavcopy format",
                      reasons["not_a_bhavcopy.csv"])
        self.assertIn("invalid trading date", reasons[
            "BhavCopy_NSE_CM_0_0_0_20260230_F_0000.csv"
        ])

    def test_file_content_date_must_match_filename_date(self):
        self.write_file(
            "2026-10-30",
            rows=self.rows_for_date("2026-11-02"),
        )

        report = self.collect()

        self.assertEqual(report["files_available_count"], 0)
        self.assertIn("does not match parsed file date(s)",
                      report["files_rejected"][0]["reason"])
        self.assertEqual(report["missing_dates"], ["2026-10-30"])

    def test_common_sessions_are_counted_across_all_six_stocks(self):
        self.write_file("2026-10-30")
        self.write_file("2026-11-02")

        report = self.collect(self.config(
            expected_dates=("2026-10-30", "2026-11-02"),
        ))

        self.assertEqual(report["common_trading_sessions"], {
            "count": 2,
            "dates": ["2026-10-30", "2026-11-02"],
        })
        self.assertFalse(report["common_sessions_sufficient"])
        self.assertEqual(report["minimum_common_sessions"], 252)

    def test_unverified_permission_blocks_download_gate(self):
        config = self.config(downloads_enabled=True)

        with self.assertRaisesRegex(PermissionError, "permission is not explicitly approved"):
            require_download_permission(config)
        with self.assertRaisesRegex(PermissionError, "permission is not explicitly approved"):
            self.collect(config)
        self.assertFalse(self.output_dir.exists())

    def test_collection_output_does_not_overwrite_existing_reports(self):
        self.write_file("2026-10-30")
        self.output_dir.mkdir()
        marker = self.output_dir / COLLECTION_REPORT_NAME
        marker.write_text("preserve", encoding="utf-8")

        with self.assertRaisesRegex(FileExistsError, "refusing to overwrite"):
            self.collect()

        self.assertEqual(marker.read_text(encoding="utf-8"), "preserve")

    def test_existing_project_data_and_manifests_remain_unchanged(self):
        protected = [PROJECT_ROOT / relative for relative in PROTECTED_PROJECT_FILES]
        self.assertTrue(all(path.is_file() for path in protected))
        hashes_before = {
            path: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in protected
        }
        shutil.copy2(
            SAMPLE_PATH,
            self.input_dir / SAMPLE_PATH.name,
        )

        report = self.collect()

        hashes_after = {
            path: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in protected
        }
        self.assertEqual(hashes_after, hashes_before)
        self.assertEqual(report["files_available_count"], 1)
        self.assertEqual(report["common_trading_sessions"]["count"], 1)

    def test_cli_loads_caller_supplied_expected_dates(self):
        self.write_file("2026-10-30")
        expected_path = self.root / "expected_dates.json"
        expected_path.write_text(
            json.dumps({
                "source": "local test calendar",
                "expected_trading_dates": ["2026-10-30", "2026-11-02"],
            }),
            encoding="utf-8",
        )
        cli_output = self.root / "cli_collection"
        stdout = io.StringIO()

        with redirect_stdout(stdout):
            main([
                "--start-date",
                "2026-10-01",
                "--end-date",
                "2026-11-30",
                "--expected-dates-file",
                str(expected_path),
                "--input-dir",
                str(self.input_dir),
                "--output-dir",
                str(cli_output),
            ])

        summary = json.loads(stdout.getvalue())
        report = json.loads(Path(summary["report_path"]).read_text(encoding="utf-8"))
        self.assertEqual(report["expected_calendar_source"], "local test calendar")
        self.assertEqual(report["missing_dates"], ["2026-11-02"])
        self.assertEqual(report["permission_status"], "unverified")
        self.assertFalse(report["downloads_performed"])


if __name__ == "__main__":
    unittest.main()
