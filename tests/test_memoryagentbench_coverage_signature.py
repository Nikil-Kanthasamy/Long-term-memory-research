import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from compare_memoryagentbench_reports import (
    IncompatibleReportsError,
    _coverage_signature,
)


def make_report():
    coverage = {
        "questions": 3,
        "contexts": 2,
        "by_source": {"eventqa_full": {"questions": 3, "contexts": 2}},
        "by_split": {"Accurate_Retrieval": {"questions": 3, "contexts": 2}},
    }
    return {"conditions": {"memory": coverage}}


class MemoryAgentBenchCoverageSignatureTests(unittest.TestCase):
    def test_accepts_consistent_nonnegative_integer_coverage(self):
        result = _coverage_signature(make_report())
        self.assertEqual(result["questions"], 3)
        self.assertEqual(result["contexts"], 2)

    def test_rejects_boolean_negative_and_noninteger_coverage_counts(self):
        mutations = (
            (("questions",), True),
            (("contexts",), -1),
            (("by_source", "eventqa_full", "questions"), 3.0),
            (("by_split", "Accurate_Retrieval", "contexts"), None),
        )
        for path, value in mutations:
            report = make_report()
            target = report["conditions"]["memory"]
            for key in path[:-1]:
                target = target[key]
            target[path[-1]] = value
            with self.subTest(path=path, value=value):
                with self.assertRaises(IncompatibleReportsError):
                    _coverage_signature(report)

    def test_rejects_source_or_split_totals_that_do_not_match_aggregate(self):
        report = make_report()
        report["conditions"]["memory"]["by_source"]["eventqa_full"]["questions"] = 2
        with self.assertRaisesRegex(IncompatibleReportsError, "do not sum"):
            _coverage_signature(report)

        report = make_report()
        report["conditions"]["memory"]["by_split"]["Accurate_Retrieval"]["contexts"] = 1
        with self.assertRaisesRegex(IncompatibleReportsError, "do not sum"):
            _coverage_signature(report)


if __name__ == "__main__":
    unittest.main()
