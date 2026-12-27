"""Offline regression tests for the released trial table and its audit."""

import csv
import json
import unittest

from tools.verify_results import RESULTS, verify


class AuditTest(unittest.TestCase):
    def setUp(self):
        self.summary = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
        with (RESULTS / "blind300.csv").open(newline="", encoding="utf-8") as source:
            self.rows = list(csv.DictReader(source))

    def test_published_results(self):
        counts, by_seed, clearance = verify(self.rows, self.summary)
        self.assertEqual((counts["passed"], counts["total"]), (1362, 1500))
        self.assertEqual(sorted(by_seed.values()), [267, 273, 273, 274, 275])
        self.assertAlmostEqual(clearance, 165.15, places=2)

    def test_repeated_trial(self):
        with self.assertRaisesRegex(ValueError, "duplicate trial"):
            verify(self.rows + self.rows[:1], self.summary)

    def test_missing_mirror(self):
        with self.assertRaisesRegex(ValueError, "Missing trials"):
            verify(self.rows[1:], self.summary)

    def test_two_outcomes(self):
        self.rows[0].update(collision="1", safe_completed="1")
        with self.assertRaisesRegex(ValueError, "exactly one"):
            verify(self.rows, self.summary)

    def test_changed_summary(self):
        self.summary["suites"]["blind300"]["passed"] += 1
        with self.assertRaisesRegex(ValueError, "passed: counted"):
            verify(self.rows, self.summary)

    def test_invalid_clearance(self):
        self.rows[0]["min_clearance_m"] = "nan"
        with self.assertRaisesRegex(ValueError, "clearance mismatch"):
            verify(self.rows, self.summary)
