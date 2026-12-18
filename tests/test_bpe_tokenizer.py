import unittest

from src.ltm.bpe_tokenizer import ByteBPETokenizer


class ByteBPETokenizerValidationTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
