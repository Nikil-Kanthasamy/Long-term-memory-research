import unittest

from src.ltm.bpe_tokenizer import ByteBPETokenizer


class ByteBPETokenizerValidationTests(unittest.TestCase):
    def test_train_rejects_invalid_text_and_hyperparameters(self):
        invalid = (
            (None, 300, 2, "training text must be a string"),
            ("text", True, 2, "vocab_size must be an integer"),
            ("text", 255, 2, "vocab_size must be an integer"),
            ("text", 256.5, 2, "vocab_size must be an integer"),
            ("text", 300, True, "min_pair_frequency must be a positive integer"),
            ("text", 300, 0, "min_pair_frequency must be a positive integer"),
            ("text", 300, 1.5, "min_pair_frequency must be a positive integer"),
        )
        for text, vocab_size, min_pair_frequency, message in invalid:
            with self.subTest(
                text=text, vocab_size=vocab_size,
                min_pair_frequency=min_pair_frequency,
            ):
                with self.assertRaisesRegex(ValueError, message):
                    ByteBPETokenizer.train(
                        text, vocab_size=vocab_size,
                        min_pair_frequency=min_pair_frequency,
                    )

    def test_valid_metadata_round_trips(self):
        tokenizer = ByteBPETokenizer.train("banana bandana", vocab_size=270, min_pair_frequency=1)
        restored = ByteBPETokenizer.from_dict(tokenizer.to_dict())
        self.assertEqual(restored.to_dict(), tokenizer.to_dict())
        self.assertEqual(restored.decode(restored.encode("banana")), "banana")

    def test_rejects_malformed_merge_structures(self):
        invalid_merges = (
            "not-a-list",
            [[1]],
            [[1, 2, 3]],
            [[True, 2]],
            [[1.5, 2]],
            [[-1, 2]],
            [[256, 1]],
            [[1, 1], [1, 1]],
        )
        for merges in invalid_merges:
            with self.subTest(merges=merges):
                with self.assertRaises(ValueError):
                    ByteBPETokenizer(merges)

    def test_from_dict_requires_complete_typed_metadata(self):
        invalid_payloads = (
            None,
            [],
            {"type": "unknown", "vocab_size": 256, "merges": []},
            {"type": "byte-bpe-v1", "vocab_size": 256},
            {"type": "byte-bpe-v1", "vocab_size": True, "merges": []},
            {"type": "byte-bpe-v1", "vocab_size": "256", "merges": []},
            {"type": "byte-bpe-v1", "vocab_size": 257, "merges": []},
        )
        for payload in invalid_payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError):
                    ByteBPETokenizer.from_dict(payload)

    def test_decode_handles_deep_valid_merge_chains_without_recursion(self):
        merges = [(0, 1)]
        merges.extend((256 + index - 1, 1) for index in range(1, 1500))
        tokenizer = ByteBPETokenizer(merges)
        self.assertEqual(tokenizer.decode([tokenizer.vocab_size - 1]), "\x00" + "\x01" * 1500)

    def test_decode_rejects_invalid_token_ids(self):
        tokenizer = ByteBPETokenizer()
        for token_ids in ([True], [1.0], [-1], [256], ["1"]):
            with self.subTest(token_ids=token_ids):
                with self.assertRaises(ValueError):
                    tokenizer.decode(token_ids)


if __name__ == "__main__":
    unittest.main()
