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
