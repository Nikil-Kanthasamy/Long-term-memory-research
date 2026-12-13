import unittest

from src.ltm.tiny_lm_eval_utils import (
    byte_cross_entropy_metric,
    iter_next_token_windows,
)


class TinyLMEvaluationUtilityTests(unittest.TestCase):
    def test_next_token_windows_cover_every_target_including_final_partial_window(self):
        token_count = 513
        block_size = 256
        windows = list(iter_next_token_windows(token_count, block_size))
        self.assertEqual(windows, [(0, 256), (256, 512), (512, 512)])
        self.assertEqual(sum(end - start for start, end in windows), token_count - 1)

    def test_next_token_windows_cover_shorter_than_block_sequences(self):
        self.assertEqual(list(iter_next_token_windows(5, 256)), [(0, 4)])

    def test_window_helper_rejects_invalid_lengths(self):
        for token_count, block_size in ((1, 8), (8, 0), (True, 8), (8, True)):
            with self.subTest(token_count=token_count, block_size=block_size):
                with self.assertRaises(ValueError):
                    list(iter_next_token_windows(token_count, block_size))

    def test_per_byte_metric_is_only_defined_for_byte_tokenizer(self):
        self.assertEqual(
            byte_cross_entropy_metric(1.25, 100, 100, "utf8-byte-v1"), 1.25
        )
        self.assertIsNone(
            byte_cross_entropy_metric(1.25, 80, 100, {"type": "byte-bpe-v1"})
        )
        self.assertIsNone(
            byte_cross_entropy_metric(1.25, 99, 100, "utf8-byte-v1")
        )


if __name__ == "__main__":
    unittest.main()
