import json
import os
import urllib.error
import unittest
from unittest.mock import patch

from src.ltm.llm import (
    MAX_PROVIDER_RESPONSE_BYTES, GeminiError, _post, embed, generate,
)


class GeminiGenerationTests(unittest.TestCase):
    def test_provider_response_body_is_read_with_a_strict_size_bound(self):
        chunks = [b"x" * (1024 * 1024)] * 16 + [b"x"]
        with patch("src.ltm.llm.urllib.request.urlopen") as open_url:
            open_url.return_value.__enter__.return_value.read.side_effect = chunks
            with self.assertRaisesRegex(GeminiError, "exceeded the maximum permitted size"):
                _post("https://example.invalid", {}, "test-key")
        reads = open_url.return_value.__enter__.return_value.read
        self.assertEqual(reads.call_count, 17)
        self.assertEqual(reads.call_args_list[-1].args, (1,))

    def test_generation_rejects_invalid_prompt_and_system_before_provider_call(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}):
            with patch("src.ltm.llm._post") as post:
                for prompt, system in (
                    (None, "system"),
                    (1, "system"),
                    ("", "system"),
                    ("   ", "system"),
                    ("prompt", None),
                    ("prompt", 1),
                    ("prompt", ""),
                    ("prompt", "   "),
                ):
                    with self.subTest(prompt=prompt, system=system):
                        with self.assertRaises(ValueError):
                            generate(prompt, system=system)
        post.assert_not_called()

    def test_generation_uses_requested_output_token_budget(self):
        response = {
            "candidates": [{
                "finishReason": "STOP",
                "content": {"parts": [{"text": "A complete draft"}]},
            }]
        }
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}):
            with patch("src.ltm.llm.setting", return_value="gemini-test"):
                with patch("src.ltm.llm._post", return_value=response) as post:
                    self.assertEqual(generate("Write a draft", max_output_tokens=3000, temperature=0.7), "A complete draft")
        payload = post.call_args.args[1]
        self.assertEqual(payload["generationConfig"]["maxOutputTokens"], 3000)
        self.assertEqual(payload["generationConfig"]["temperature"], 0.7)

    def test_embedding_rejects_oversized_input_instead_of_truncating(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}):
            with patch("src.ltm.llm._post") as post:
                with self.assertRaisesRegex(ValueError, "exceeds the 8000-character"):
                    embed("x" * 8001)
        post.assert_not_called()

    def test_embedding_sends_complete_input_at_supported_limit(self):
        response = {"embedding": {"values": [0.1, 0.2]}}
        text_value = "x" * 8000
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}):
            with patch("src.ltm.llm.setting", return_value="gemini-test"):
                with patch("src.ltm.llm._post", return_value=response) as post:
                    self.assertEqual(embed(text_value), [0.1, 0.2])
        self.assertEqual(
            post.call_args.args[1]["content"]["parts"][0]["text"],
            text_value,
        )

    def test_http_error_body_is_not_exposed_in_exception(self):
        secret_key = "test-secret-key"
        private_prompt = "private user conversation body"
        error = urllib.error.HTTPError(
            "https://example.invalid", 403, "forbidden", {},
            __import__("io").BytesIO(
                f"provider echoed {secret_key} and {private_prompt}".encode()
            ),
        )
        with patch.dict(os.environ, {"GEMINI_API_KEY": secret_key}):
            with patch("src.ltm.llm.setting", return_value="gemini-test"):
                with patch("src.ltm.llm.urllib.request.urlopen", side_effect=error):
                    with self.assertRaises(GeminiError) as captured:
                        generate(private_prompt)
        message = str(captured.exception)
        self.assertIn("HTTP 403", message)
        self.assertNotIn(secret_key, message)
        self.assertNotIn(private_prompt, message)
        self.assertNotIn("provider echoed", message)
        self.assertTrue(error.fp is None or error.fp.closed)

    def test_invalid_utf8_provider_response_raises_sanitized_error(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}):
            with patch("src.ltm.llm.setting", return_value="gemini-test"):
                with patch("src.ltm.llm.urllib.request.urlopen") as urlopen:
                    urlopen.return_value.__enter__.return_value.read.side_effect = [bytes([255]), b""]
                    with self.assertRaisesRegex(GeminiError, "invalid JSON response"):
                        generate("A private prompt")

    def test_unexpected_provider_payload_is_not_exposed(self):
        private_output = "private generated response text"
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}):
            with patch("src.ltm.llm.setting", return_value="gemini-test"):
                with patch("src.ltm.llm._post", return_value={"private": private_output}):
                    with self.assertRaises(GeminiError) as captured:
                        generate("A private prompt")
        self.assertNotIn(private_output, str(captured.exception))

    def test_malformed_candidate_content_shapes_raise_sanitized_errors(self):
        malformed = (
            {"candidates": [None]},
            {"candidates": [{"content": None}]},
            {"candidates": [{"content": {"parts": "not-a-list"}}]},
            {"candidates": [{"content": {"parts": ["private malformed part"]}}]},
            {"candidates": [{"content": {"parts": [{"text": 42}]}}]},
            {"candidates": [{"content": {"parts": []}}]},
            {"candidates": [{"content": {"parts": [{"text": ""}]}}]},
        )
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}):
            with patch("src.ltm.llm.setting", return_value="gemini-test"):
                for response in malformed:
                    with self.subTest(response=response):
                        with patch("src.ltm.llm._post", return_value=response):
                            with self.assertRaises(GeminiError) as captured:
                                generate("A private prompt")
                        self.assertNotIn("private malformed part", str(captured.exception))

    def test_max_tokens_finish_reason_is_reported_as_incomplete(self):
        response = {
            "candidates": [{
                "finishReason": "MAX_TOKENS",
                "content": {"parts": [{"text": "Partial draft"}]},
            }]
        }
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}):
            with patch("src.ltm.llm.setting", return_value="gemini-test"):
                with patch("src.ltm.llm._post", return_value=response):
                    with self.assertRaisesRegex(GeminiError, "stopped at the output token limit"):
                        generate("Write a long draft", max_output_tokens=100)


if __name__ == "__main__":
    unittest.main()
