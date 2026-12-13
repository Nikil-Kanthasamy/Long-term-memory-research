import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.run_tiny_lm_joint_span_seeds import main as run_seed_sweep
from scripts.run_tiny_lm_joint_span_key_ablation import main as run_key_ablation


class TinyLMSweepOutputSafetyTests(unittest.TestCase):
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
