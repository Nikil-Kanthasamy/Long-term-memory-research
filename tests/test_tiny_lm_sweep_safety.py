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
from types import SimpleNamespace

from src.ltm.runtime_provenance import runtime_provenance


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

    def test_finetuning_scripts_record_runtime_and_source_provenance(self):
        root = Path(__file__).resolve().parents[1]
        paths = [
            "scripts/train_tiny_lm_sft.py",
            "scripts/train_tiny_lm_joint_span.py",
            "scripts/train_tiny_lm_boundary_span.py",
            "scripts/train_tiny_lm_span_copy.py",
        ]
        for relative in paths:
            with self.subTest(path=relative):
                tree = ast.parse(
                    (root / relative).read_text(encoding="utf-8"),
                    filename=relative,
                )
                metadata_dicts = [
                    node for node in ast.walk(tree)
                    if isinstance(node, ast.Dict)
                    and "device" in {
                        key.value for key in node.keys
                        if isinstance(key, ast.Constant) and isinstance(key.value, str)
                    }
                ]
                self.assertTrue(metadata_dicts, "training metadata dictionary not found")
                keys = {
                    key.value for node in metadata_dicts for key in node.keys
                    if isinstance(key, ast.Constant) and isinstance(key.value, str)
                }
                self.assertIn("runtime", keys)
                self.assertIn("training_script_sha256", keys)

    def test_training_runtime_provenance_records_framework_and_execution_settings(self):
        cudnn = SimpleNamespace(
            deterministic=True, benchmark=False, is_available=lambda: True
        )
        torch_module = SimpleNamespace(
            __version__="2.test",
            version=SimpleNamespace(cuda="test-cuda"),
            cuda=SimpleNamespace(is_available=lambda: False),
            backends=SimpleNamespace(cudnn=cudnn),
            are_deterministic_algorithms_enabled=lambda: True,
            get_num_threads=lambda: 2,
        )
        runtime = runtime_provenance(
            torch_module, "Python test", "CPython", "cpu"
        )
        self.assertEqual(runtime["device"], "cpu")
        self.assertEqual(runtime["torch"], "2.test")
        self.assertEqual(runtime["torch_cuda_runtime"], "test-cuda")
        self.assertEqual(runtime["python"], "Python test")
        self.assertEqual(runtime["python_implementation"], "CPython")
        self.assertTrue(runtime["deterministic_algorithms"])
        self.assertTrue(runtime["cudnn_deterministic"])
        self.assertFalse(runtime["cudnn_benchmark"])
        self.assertEqual(runtime["torch_num_threads"], 2)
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

    def test_seed_sweep_rejects_nonfinite_learning_rate_before_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "sweep"
            with patch("sys.argv", [
                "run_tiny_lm_joint_span_seeds",
                "--input", str(Path(directory) / "train.txt"),
                "--checkpoint", str(Path(directory) / "base.pt"),
                "--eval-cases", str(Path(directory) / "eval.json"),
                "--output-dir", str(output),
                "--learning-rate", "nan",
            ]):
                with self.assertRaises(SystemExit):
                    run_seed_sweep()
            self.assertFalse(output.exists())

    def test_seed_sweep_records_learning_rate_and_passes_it_to_child(self):
        root = Path(__file__).resolve().parents[1]
        source = (root / "scripts/run_tiny_lm_joint_span_seeds.py").read_text(
            encoding="utf-8"
        )
        self.assertIn('parser.add_argument("--learning-rate", type=float, default=1e-4)', source)
        self.assertIn('"--learning-rate", str(args.learning_rate)', source)
        self.assertIn('"learning_rate": args.learning_rate', source)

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
