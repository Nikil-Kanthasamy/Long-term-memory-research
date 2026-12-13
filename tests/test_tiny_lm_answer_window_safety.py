import importlib.util
import unittest
from types import SimpleNamespace


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional PyTorch dependency is not installed")
class TinyLMAnswerWindowSafetyTests(unittest.TestCase):
    def test_gold_answer_scoring_rejects_overlong_response(self):
        from scripts.evaluate_tiny_lm_memory_qa import score_expected_response
        from src.ltm.tiny_lm import ByteTokenizer

        model = SimpleNamespace(config=SimpleNamespace(block_size=4))
        with self.assertRaisesRegex(ValueError, "truncated answer suffix"):
            score_expected_response(
                model, ByteTokenizer(), "Q:?", "answer too long", "cpu"
            )

    def test_sft_rejects_overlong_response_instead_of_training_on_suffix(self):
        from scripts.train_tiny_lm_sft import encode_example
        from src.ltm.tiny_lm import ByteTokenizer

        with self.assertRaisesRegex(ValueError, "answer suffix"):
            encode_example("Q:?", "answer too long", 4, ByteTokenizer())


if __name__ == "__main__":
    unittest.main()
