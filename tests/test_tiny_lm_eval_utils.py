import unittest

from src.ltm.tiny_lm_eval_utils import (
    byte_cross_entropy_metric, deterministic_window_starts,
    iter_next_token_windows, training_window_count,
)


class TinyLMEvaluationUtilityTests(unittest.TestCase):
    def test_bytes_fingerprint_matches_the_exact_snapshot(self):
        import hashlib
        from src.ltm.tiny_lm_eval_utils import bytes_fingerprint

        payload = b"snapshot contents"
        self.assertEqual(
            bytes_fingerprint(payload),
            {"sha256": hashlib.sha256(payload).hexdigest(), "size_bytes": len(payload)},
        )
        with self.assertRaisesRegex(ValueError, "must be bytes"):
            bytes_fingerprint("not bytes")

    def test_file_fingerprint_records_content_hash_and_byte_count(self):
        import hashlib
        import tempfile
        from pathlib import Path
        from src.ltm.tiny_lm_eval_utils import file_fingerprint

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dataset.jsonl"
            path.write_bytes(b'{"id":1}\n')
            self.assertEqual(
                file_fingerprint(path),
                {
                    "sha256": hashlib.sha256(b'{"id":1}\n').hexdigest(),
                    "size_bytes": 9,
                },
            )

    def test_file_fingerprint_rejects_symlink_input(self):
        import tempfile
        from pathlib import Path
        from src.ltm.tiny_lm_eval_utils import file_fingerprint

        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "dataset.jsonl"
            target.write_bytes(b'{"id":1}\\n')
            alias = Path(directory) / "dataset-link.jsonl"
            try:
                alias.symlink_to(target)
            except (NotImplementedError, OSError) as exc:
                self.skipTest(f"symlinks are unavailable: {exc}")
            with self.assertRaises(OSError):
                file_fingerprint(alias)

    def test_next_token_windows_cover_every_target_including_final_partial_window(self):
        token_count = 513
        block_size = 256
        windows = list(iter_next_token_windows(token_count, block_size))
        self.assertEqual(windows, [(0, 256), (256, 512)])
        self.assertEqual(sum(end - start for start, end in windows), token_count - 1)

    def test_next_token_windows_cover_shorter_than_block_sequences(self):
        self.assertEqual(list(iter_next_token_windows(5, 256)), [(0, 4)])

    def test_window_helper_rejects_invalid_lengths(self):
        for token_count, block_size in ((1, 8), (8, 0), (True, 8), (8, True)):
            with self.subTest(token_count=token_count, block_size=block_size):
                with self.assertRaises(ValueError):
                    list(iter_next_token_windows(token_count, block_size))

    def test_validation_window_starts_are_deterministic_and_cover_the_range(self):
        starts = deterministic_window_starts(1000, 100, max_windows=5)
        self.assertEqual(starts, [0, 225, 450, 674, 899])
        self.assertEqual(
            starts, deterministic_window_starts(1000, 100, max_windows=5)
        )
        self.assertEqual(deterministic_window_starts(101, 100, 20), [0])

    def test_training_window_count_includes_the_final_valid_start(self):
        self.assertEqual(training_window_count(257, 256), 1)
        self.assertEqual(training_window_count(258, 256), 2)
        self.assertEqual(training_window_count(512, 256), 256)

    def test_training_window_count_rejects_short_or_invalid_corpora(self):
        for token_count, block_size in ((256, 256), (True, 8), (9, True)):
            with self.subTest(token_count=token_count, block_size=block_size):
                with self.assertRaises(ValueError):
                    training_window_count(token_count, block_size)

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
        for mean_loss in (float("nan"), float("inf"), float("-inf"), -0.01, True, "1.25"):
            with self.subTest(mean_loss=mean_loss):
                self.assertIsNone(
                    byte_cross_entropy_metric(mean_loss, 100, 100, "utf8-byte-v1")
                )
        for token_count, byte_count in ((True, 1), (100, True), (100.0, 100), (100, 100.0)):
            with self.subTest(token_count=token_count, byte_count=byte_count):
                self.assertIsNone(
                    byte_cross_entropy_metric(1.25, token_count, byte_count, "utf8-byte-v1")
                )


if __name__ == "__main__":
    unittest.main()
