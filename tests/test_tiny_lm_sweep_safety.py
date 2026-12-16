import ast
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.run_tiny_lm_joint_span_seeds import (
    _input_fingerprint, main as run_seed_sweep,
)
from scripts.run_tiny_lm_joint_span_key_ablation import main as run_key_ablation
from scripts.train_tiny_lm import runtime_provenance


class TinyLMSweepOutputSafetyTests(unittest.TestCase):
    def test_tiny_lm_training_scripts_parse_after_output_safety_changes(self):
        root = Path(__file__).resolve().parents[1]
        paths = [
            "scripts/train_tiny_lm.py",
            "scripts/train_tiny_lm_sft.py",
            "scripts/train_tiny_lm_joint_span.py",
            "scripts/train_tiny_lm_boundary_span.py",
            "scripts/train_tiny_lm_span_copy.py",
            "scripts/run_tiny_lm_joint_span_seeds.py",
            "scripts/run_tiny_lm_joint_span_key_ablation.py",
        ]
        for relative in paths:
            with self.subTest(path=relative):
                ast.parse((root / relative).read_text(encoding="utf-8"), filename=relative)

    def test_training_runtime_provenance_records_framework_and_execution_settings(self):
        import torch
        runtime = runtime_provenance("cpu")
        self.assertEqual(runtime["device"], "cpu")
        self.assertEqual(runtime["torch"], torch.__version__)
        self.assertEqual(runtime["torch_cuda_runtime"], torch.version.cuda)
        self.assertTrue(runtime["python"])
        self.assertTrue(runtime["python_implementation"])
        self.assertIn("deterministic_algorithms", runtime)
        self.assertIn("cudnn_deterministic", runtime)
        self.assertIn("cudnn_benchmark", runtime)
        self.assertGreater(runtime["torch_num_threads"], 0)
        self.assertIsNone(runtime["device_name"])

    def test_input_fingerprint_records_hash_and_size_without_copying_content(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "train.txt"
            source.write_bytes(b"synthetic training data")
            fingerprint = _input_fingerprint(source)
            self.assertEqual(
                fingerprint,
                {
                    "sha256": hashlib.sha256(b"synthetic training data").hexdigest(),
                    "size_bytes": len(b"synthetic training data"),
                },
            )
            self.assertNotIn("synthetic training data", str(fingerprint))

    def test_seed_sweep_rejects_duplicate_seeds_before_creating_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "sweep"
            with patch("sys.argv", [
                "run_tiny_lm_joint_span_seeds",
                "--input", str(Path(directory) / "train.txt"),
                "--checkpoint", str(Path(directory) / "base.pt"),
                "--eval-cases", str(Path(directory) / "eval.json"),
                "--output-dir", str(output),
                "--seeds", "13", "13",
            ]):
                with self.assertRaises(SystemExit):
                    run_seed_sweep()
            self.assertFalse(output.exists())

    def test_seed_sweep_refuses_to_overwrite_existing_artifacts_by_default(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "sweep"
            output.mkdir()
            artifact = output / "joint-span-seed-13.pt"
            artifact.write_bytes(b"preserve")
            with patch("sys.argv", [
                "run_tiny_lm_joint_span_seeds",
                "--input", str(Path(directory) / "train.txt"),
                "--checkpoint", str(Path(directory) / "base.pt"),
                "--eval-cases", str(Path(directory) / "eval.json"),
                "--output-dir", str(output),
                "--seeds", "13",
            ]):
                with self.assertRaises(SystemExit):
                    run_seed_sweep()
            self.assertEqual(artifact.read_bytes(), b"preserve")

    def test_key_ablation_refuses_to_overwrite_existing_artifacts_by_default(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "ablation"
            output.mkdir()
            artifact = output / "seed-13-contextual.pt"
            artifact.write_bytes(b"preserve")
            with patch("sys.argv", [
                "run_tiny_lm_joint_span_key_ablation",
                "--input", str(Path(directory) / "train.txt"),
                "--checkpoint", str(Path(directory) / "base.pt"),
                "--eval-cases", str(Path(directory) / "eval.json"),
                "--output-dir", str(output),
                "--seeds", "13",
            ]):
                with self.assertRaises(SystemExit):
                    run_key_ablation()
            self.assertEqual(artifact.read_bytes(), b"preserve")

    def test_seed_sweep_rejects_output_alias_to_input(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "sweep"
            output.mkdir()
            source = output / "joint-span-seed-13.pt"
            source.write_text("source", encoding="utf-8")
            with patch("sys.argv", [
                "run_tiny_lm_joint_span_seeds",
                "--input", str(Path(directory) / "train.txt"),
                "--checkpoint", str(Path(directory) / "base.pt"),
                "--eval-cases", str(Path(directory) / "eval.json"),
                "--output-dir", str(output),
                "--seeds", "13",
            ]):
                with self.assertRaises(SystemExit):
                    run_seed_sweep()
            self.assertEqual(source.read_text(encoding="utf-8"), "source")


if __name__ == "__main__":
    unittest.main()
