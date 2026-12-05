import json
import os
import urllib.error
import unittest
from unittest.mock import patch

from src.ltm.llm import GeminiError, generate


class GeminiGenerationTests(unittest.TestCase):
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

    def test_unexpected_provider_payload_is_not_exposed(self):
        private_output = "private generated response text"
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}):
            with patch("src.ltm.llm.setting", return_value="gemini-test"):
                with patch("src.ltm.llm._post", return_value={"private": private_output}):
                    with self.assertRaises(GeminiError) as captured:
                        generate("A private prompt")
        self.assertNotIn(private_output, str(captured.exception))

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
