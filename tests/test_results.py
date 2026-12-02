import csv
import json
from collections import Counter
from pathlib import Path
import unittest

from drosonav import PUBLISHED_SEEDS
from drosonav.evaluate import evaluation_cases


class PublishedResultsTest(unittest.TestCase):
    def test_blind_layouts_and_outcomes(self):
        results = Path(__file__).resolve().parents[1] / "results"
        with (results / "blind300.csv").open() as source:
            rows = list(csv.DictReader(source))
        summary = json.loads((results / "summary.json").read_text())["suites"]["blind300"]
        cases = evaluation_cases("blind300")
        expected = {(str(case["layout_seed"]), case["spec"]["name"].split("_", 1)[1], str(seed))
                    for case in cases for seed in PUBLISHED_SEEDS}
        observed = {(row["layout_seed"], row["case"], row["training_seed"]) for row in rows}
        self.assertEqual(len(expected), 1500)
        self.assertEqual(observed, expected)
        self.assertEqual(len(rows), len(observed))
        counts = Counter((row["layout_seed"], row["layout_pair"]) for row in rows)
        self.assertEqual(set(counts.values()), {10})
        for field, total in (("safe_completed", "passed"), ("collision", "collisions"),
                             ("timeout", "timeouts"), ("fallen", "fallen"), ("boundary", "boundary")):
            self.assertEqual(sum(int(row[field]) for row in rows), summary[total])
