import ast
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PRIVATE_OUTPUT_SCRIPTS = (
    "scripts/analyze_content_eval.py",
    "scripts/analyze_tiny_lm_joint_span_errors.py",
    "scripts/audit_memoryagentbench.py",
    "scripts/build_locomo_turn_retrieval_eval.py",
    "scripts/build_longmemeval_retrieval_eval.py",
    "scripts/build_longmemeval_span_eval.py",
    "scripts/build_longmemeval_turn_retrieval_eval.py",
    "scripts/build_pragma_session_retrieval_eval.py",
    "scripts/evaluate_grouped_retriever_selection.py",
    "scripts/evaluate_memoryagentbench_evidence.py",
    "scripts/evaluate_memoryagentbench_lexical_coverage.py",
    "scripts/evaluate_tiny_lm_joint_span_penalties.py",
    "scripts/evaluate_tiny_lm_memory_qa.py",
)


class PrivateArtifactWriterSourceTests(unittest.TestCase):
    def test_tiny_lm_trainers_use_private_checkpoint_and_report_writers(self):
        checkpoint_scripts = (
            "scripts/train_tiny_lm.py",
            "scripts/train_tiny_lm_sft.py",
            "scripts/train_tiny_lm_span_copy.py",
            "scripts/train_tiny_lm_boundary_span.py",
            "scripts/train_tiny_lm_joint_span.py",
        )
        for relative_path in checkpoint_scripts:
            with self.subTest(path=relative_path):
                source = (ROOT / relative_path).read_text(encoding="utf-8")
                tree = ast.parse(source, filename=relative_path)
                direct_saves = [
                    node for node in ast.walk(tree)
                    if isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "save"
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "torch"
                ]
                self.assertEqual(direct_saves, [])
                self.assertIn("write_private_torch_checkpoint(", source)
        for relative_path in (
            "scripts/train_tiny_lm_span_copy.py",
            "scripts/train_tiny_lm_boundary_span.py",
            "scripts/train_tiny_lm_joint_span.py",
        ):
            with self.subTest(report_path=relative_path):
                source = (ROOT / relative_path).read_text(encoding="utf-8")
                tree = ast.parse(source, filename=relative_path)
                direct_writes = [
                    node for node in ast.walk(tree)
                    if isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "write_text"
                ]
                self.assertEqual(direct_writes, [])
                self.assertIn("write_private_json(", source)


    def test_sensitive_evaluation_outputs_do_not_use_direct_write_text(self):
        for relative_path in PRIVATE_OUTPUT_SCRIPTS:
            with self.subTest(path=relative_path):
                source = (ROOT / relative_path).read_text(encoding="utf-8")
                tree = ast.parse(source, filename=relative_path)
                direct_writes = [
                    node for node in ast.walk(tree)
                    if isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "write_text"
                ]
                self.assertEqual(direct_writes, [], f"{relative_path} must use secure_io writers")
                self.assertTrue(
                    "write_private_text(" in source or "write_private_json(" in source,
                    f"{relative_path} must use a private output helper",
                )


if __name__ == "__main__":
    unittest.main()
