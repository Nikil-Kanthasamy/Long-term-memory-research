import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_memoryagentbench_reader import rank_chunks, select_condition_context, build_reader_prompt


class MemoryAgentBenchReaderTests(unittest.TestCase):
    def test_bm25_chunk_ranking_is_stable(self):
        chunks = ["Paris is in France.", "London is in England.", "Rome is in Italy."]
        ranked = rank_chunks("capital city Paris France", chunks, top_k=2)
        self.assertEqual([row[0] for row in ranked], [0, 1])

    def test_oracle_preserves_all_chunks_in_order(self):
        chunks = ["first", "second", "third"]
        selected = select_condition_context("oracle", "question", chunks)
        self.assertEqual([row[0] for row in selected], [0, 1, 2])

    def test_bm25_selects_top_k(self):
        chunks = ["Paris France capital", "London England", "Paris travel guide"]
        selected = select_condition_context("bm25", "Paris France", chunks, top_k=1)
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0][0], 0)

    def test_prompt_contains_question_and_chunk_evidence(self):
        prompt = build_reader_prompt("Where is Paris?", [(2, "Paris is in France.", 1.2)])
        self.assertIn("Where is Paris?", prompt)
        self.assertIn("Paris is in France.", prompt)
        self.assertIn("original chunk 2", prompt)


if __name__ == "__main__":
    unittest.main()
