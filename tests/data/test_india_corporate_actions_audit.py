import csv
import json
import tempfile
import unittest
from pathlib import Path

from src.data.india_corporate_actions_audit import (
    ACTION_TYPES,
    audit_india_corporate_actions,
    write_india_corporate_actions_audit_report,
)
from src.data.india_stock_universe import INDIA_PPO_SYMBOLS


def event(
    symbol,
    action_type="cash_dividend",
    *,
    effective_date="2026-01-15",
    ratio="",
    dividend="1.25",
    details="",
    source="Local fixture source reference",
    source_url="",
    retrieval_date="",
    verification_status="unverified",
):
    return {
        "Symbol": symbol,
        "Effective date": effective_date,
        "Action type": action_type,
        "Split or bonus ratio": ratio,
        "Dividend amount": dividend,
        "Action details": details,
        "Source": source,
        "Source URL": source_url,
        "Retrieval date": retrieval_date,
        "Verification status": verification_status,
    }


class IndiaCorporateActionsAuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.input_path = self.root / "events.json"

    def tearDown(self):
        self.temp.cleanup()

    def write_json(self, records):
        self.input_path.write_text(
            json.dumps(records),
            encoding="utf-8",
        )
        return self.input_path

    def test_audits_action_types_and_all_six_symbols(self):
        records = [
            event(INDIA_PPO_SYMBOLS[0], "split", ratio="2", dividend=""),
            event(INDIA_PPO_SYMBOLS[1], "bonus", ratio="0.25", dividend=""),
            event(INDIA_PPO_SYMBOLS[2], "cash_dividend", dividend="3.5"),
            event(
                INDIA_PPO_SYMBOLS[3],
                "other",
                dividend="",
                details="Rights issue; see cited source",
            ),
            event(INDIA_PPO_SYMBOLS[4], "cash_dividend", dividend="0"),
            event(INDIA_PPO_SYMBOLS[5], "split", ratio="0.5", dividend=""),
        ]

        report = audit_india_corporate_actions(self.write_json({"events": records}))

        self.assertEqual(report["symbols"], list(INDIA_PPO_SYMBOLS))
        self.assertEqual(list(report["events_by_symbol"]), list(INDIA_PPO_SYMBOLS))
        self.assertEqual(
            report["events_by_action_type"],
            {"split": 2, "bonus": 1, "cash_dividend": 2, "other": 1},
        )
        self.assertEqual(ACTION_TYPES, ("split", "bonus", "cash_dividend", "other"))
        self.assertEqual(report["unique_valid_events"], 6)
        self.assertTrue(report["sufficient_for_further_review"])
        self.assertFalse(report["history_completeness"]["established"])
        self.assertFalse(report["adjusted_prices_generated"])
        self.assertEqual(report["adjusted_price_readiness"], "not_established")

    def test_csv_input_is_supported(self):
        path = self.root / "events.csv"
        columns = list(event(INDIA_PPO_SYMBOLS[0]).keys())
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            writer.writerow(event(INDIA_PPO_SYMBOLS[0]))

        report = audit_india_corporate_actions(path)

        self.assertEqual(report["input_format"], "csv")
        self.assertEqual(report["records_received"], 1)
        self.assertEqual(
            report["missing_corporate_action_history"][0]["symbol"],
            INDIA_PPO_SYMBOLS[1],
        )

    def test_invalid_dates_are_reported(self):
        record = event(INDIA_PPO_SYMBOLS[0], effective_date="2026-02-30")

        report = audit_india_corporate_actions(self.write_json([record]))

        self.assertEqual(report["unique_valid_events"], 0)
        self.assertIn("Effective date must be an ISO date", report["validation_errors"][0]["reason"])

    def test_symbols_and_action_types_are_restricted(self):
        records = [
            event("UNKNOWN.NS"),
            event(INDIA_PPO_SYMBOLS[0], "merger"),
        ]

        report = audit_india_corporate_actions(self.write_json(records))

        self.assertEqual(report["unique_valid_events"], 0)
        self.assertEqual(len(report["validation_errors"]), 2)
        self.assertIn("configured six India stocks", report["validation_errors"][0]["reason"])
        self.assertIn("Action type", report["validation_errors"][1]["reason"])

    def test_split_and_bonus_ratios_must_be_positive(self):
        for action_type in ("split", "bonus"):
            for ratio in ("0", "-1", ""):
                with self.subTest(action_type=action_type, ratio=ratio):
                    record = event(
                        INDIA_PPO_SYMBOLS[0],
                        action_type,
                        ratio=ratio,
                        dividend="",
                    )
                    report = audit_india_corporate_actions(self.write_json([record]))
                    self.assertEqual(report["unique_valid_events"], 0)
                    self.assertIn("ratio", report["validation_errors"][0]["reason"].lower())

    def test_negative_dividends_are_rejected(self):
        record = event(INDIA_PPO_SYMBOLS[0], dividend="-0.01")

        report = audit_india_corporate_actions(self.write_json([record]))

        self.assertEqual(report["unique_valid_events"], 0)
        self.assertIn("nonnegative", report["validation_errors"][0]["reason"])

    def test_duplicate_events_are_counted_once_and_reported(self):
        record = event(INDIA_PPO_SYMBOLS[0])

        report = audit_india_corporate_actions(self.write_json([record, record]))

        self.assertEqual(report["records_received"], 2)
        self.assertEqual(report["unique_valid_events"], 1)
        self.assertEqual(len(report["duplicate_events"]), 1)
        self.assertFalse(report["sufficient_for_further_review"])

    def test_missing_provenance_is_reported_and_cannot_be_verified(self):
        record = event(
            INDIA_PPO_SYMBOLS[0],
            source="",
            verification_status="verified",
        )

        report = audit_india_corporate_actions(self.write_json([record]))

        self.assertEqual(report["unique_valid_events"], 1)
        self.assertEqual(
            report["events_by_symbol"][INDIA_PPO_SYMBOLS[0]]["events"][0][
                "Verification status"
            ],
            "unverified",
        )
        self.assertFalse(report["provenance_completeness"]["complete"])
        self.assertTrue(report["provenance_issues"])
        self.assertFalse(report["sufficient_for_further_review"])

    def test_unverified_events_are_explicit_and_never_independently_verified(self):
        record = event(INDIA_PPO_SYMBOLS[0], verification_status="unverified")

        report = audit_india_corporate_actions(self.write_json([record]))

        self.assertEqual(len(report["unverified_events"]), 1)
        self.assertFalse(
            report["provenance_completeness"]["verification_independently_performed"]
        )

    def test_invalid_source_url_is_reported_as_incomplete_provenance(self):
        record = event(
            INDIA_PPO_SYMBOLS[0],
            source_url="not-a-url",
        )

        report = audit_india_corporate_actions(self.write_json([record]))

        self.assertEqual(report["unique_valid_events"], 1)
        self.assertEqual(
            report["provenance_completeness"]["source_url_invalid_count"],
            1,
        )
        self.assertFalse(report["provenance_completeness"]["complete"])

    def test_empty_input_does_not_mean_no_corporate_actions(self):
        path = self.root / "empty.csv"
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=list(event(INDIA_PPO_SYMBOLS[0]).keys()),
            )
            writer.writeheader()

        report = audit_india_corporate_actions(path)

        self.assertEqual(report["status"], "empty")
        self.assertEqual(
            [item["symbol"] for item in report["missing_corporate_action_history"]],
            list(INDIA_PPO_SYMBOLS),
        )
        self.assertFalse(report["history_completeness"]["established"])
        self.assertFalse(report["sufficient_for_further_review"])

    def test_report_writer_refuses_to_overwrite(self):
        report = {"status": "test"}
        output_path = self.root / "audit.json"
        write_india_corporate_actions_audit_report(report, output_path)

        with self.assertRaises(FileExistsError):
            write_india_corporate_actions_audit_report(report, output_path)

        self.assertEqual(json.loads(output_path.read_text(encoding="utf-8")), report)


if __name__ == "__main__":
    unittest.main()
