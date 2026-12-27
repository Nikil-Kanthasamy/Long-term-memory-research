import tempfile
import unittest
from pathlib import Path

from scripts import run_tiny_lm_joint_span_key_ablation as ablation
from scripts import run_tiny_lm_joint_span_seeds as seeds


class TinyLMSweepFingerprintTests(unittest.TestCase):
    def test_fingerprint_size_matches_hashed_byte_snapshot(self):
        for module in (ablation, seeds):
            with self.subTest(module=module.__name__), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "input.bin"
                payload = b"first\\x00snapshot"
                path.write_bytes(payload)
                fingerprint = module._input_fingerprint(path)
                self.assertEqual(fingerprint["size_bytes"], len(payload))
                self.assertEqual(
                    fingerprint["sha256"],
                    __import__("hashlib").sha256(payload).hexdigest(),
                )

    def test_child_snapshot_provenance_must_match_sweep_inputs(self):
        expected = {
            "training_data": {"sha256": "a", "size_bytes": 1},
            "base_checkpoint": {"sha256": "b", "size_bytes": 2},
            "evaluation_cases": {"sha256": "c", "size_bytes": 3},
        }
        matching = {"training_metadata": dict(expected)}
        mismatching = {
            "training_metadata": {
                **expected,
                "base_checkpoint": {"sha256": "changed", "size_bytes": 2},
            }
        }
        for module in (ablation, seeds):
            with self.subTest(module=module.__name__):
                self.assertEqual(module._verify_child_input_snapshots(matching, expected), [])
                self.assertEqual(
                    module._verify_child_input_snapshots(mismatching, expected),
                    ["base_checkpoint"],
                )
                self.assertEqual(
                    module._verify_child_input_snapshots({}, expected),
                    ["training_metadata"],
                )

    def test_sweep_treats_disappeared_inputs_as_changed(self):
        for module in (ablation, seeds):
            with self.subTest(module=module.__name__), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "input.bin"
                path.write_bytes(b"original")
                inputs = {"training_data": path}
                expected = module._fingerprint_inputs(inputs)
                path.unlink()
                self.assertEqual(
                    module._changed_inputs(inputs, expected),
                    ["training_data"],
                )

    def test_sweep_detects_input_changes_after_fingerprinting(self):
        for module in (ablation, seeds):
            with self.subTest(module=module.__name__), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "input.bin"
                path.write_bytes(b"original")
                inputs = {"training_data": path}
                expected = module._fingerprint_inputs(inputs)
                self.assertEqual(module._changed_inputs(inputs, expected), [])
                path.write_bytes(b"changed")
                self.assertEqual(
                    module._changed_inputs(inputs, expected),
                    ["training_data"],
                )


if __name__ == "__main__":
    unittest.main()
