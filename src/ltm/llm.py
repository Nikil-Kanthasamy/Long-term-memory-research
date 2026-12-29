"""Minimal Gemini REST client using urllib; no SDK dependency required."""
import json
import os
import urllib.error
import urllib.request
from .config import setting

GEMINI_REQUEST_TIMEOUT_SECONDS = 60
MAX_PROVIDER_RESPONSE_BYTES = 16 * 1024 * 1024


class GeminiError(RuntimeError):
    pass


def _post(url, payload, api_key):
    request = urllib.request.Request(url, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "x-goog-api-key": api_key}, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=GEMINI_REQUEST_TIMEOUT_SECONDS) as response:
            chunks = []
            response_size = 0
            while True:
                chunk = response.read(min(1024 * 1024, MAX_PROVIDER_RESPONSE_BYTES + 1 - response_size))
                if not chunk:
                    break
                chunks.append(chunk)
                response_size += len(chunk)
                if response_size > MAX_PROVIDER_RESPONSE_BYTES:
                    raise GeminiError(
                        "Gemini API response exceeded the maximum permitted size."
                    )
            return json.loads(b"".join(chunks).decode())
    except urllib.error.HTTPError as exc:
        # Provider error bodies may echo submitted prompts or other private data.
        # Close the response without reading it so repeated failures do not
        # retain the underlying connection/file resources.
        status = exc.code
        exc.close()
        raise GeminiError(
            f"Gemini API request failed (HTTP {status}); check model access and quota."
        ) from None
    except urllib.error.URLError:
        raise GeminiError("Could not reach the Gemini API; check network connectivity.") from None
    except TimeoutError:
        raise GeminiError("Gemini API request timed out.") from None
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise GeminiError("Gemini API returned an invalid JSON response.") from None


def generate(prompt, system="You are a careful, concise assistant.", max_output_tokens=1200, temperature=0.3):
    """Generate text; callers may set a task-appropriate output token budget."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")
    if not isinstance(system, str) or not system.strip():
        raise ValueError("system instruction must be a non-empty string")
    if not isinstance(max_output_tokens, int) or isinstance(max_output_tokens, bool) or max_output_tokens < 1:
        raise ValueError("max_output_tokens must be a positive integer")
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or not 0 <= temperature <= 2:
        raise ValueError("temperature must be a number between 0 and 2")
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise GeminiError("GEMINI_API_KEY is not set. Add it to .env or the environment.")
    model = setting("GEMINI_MODEL", "gemini-2.5-flash")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    data = _post(url, {"system_instruction":{"parts":[{"text":system}]},
        "contents":[{"role":"user","parts":[{"text":prompt}]}],
        "generationConfig":{"temperature":temperature,"maxOutputTokens":max_output_tokens}}, key)
    candidates = data.get("candidates") if isinstance(data, dict) else None
    if (
        not isinstance(candidates, list)
        or not candidates
        or not isinstance(candidates[0], dict)
    ):
        raise GeminiError("Gemini API response was missing expected candidate content.")
    candidate = candidates[0]
    if candidate.get("finishReason") == "MAX_TOKENS":
        raise GeminiError("Gemini stopped at the output token limit; increase the budget or request a shorter draft.")
    content = candidate.get("content")
    parts = content.get("parts") if isinstance(content, dict) else None
    if (
        not isinstance(parts, list)
        or not parts
        or any(
            not isinstance(part, dict) or not isinstance(part.get("text"), str)
            for part in parts
        )
    ):
        raise GeminiError("Gemini API response was missing expected text content.")
    generated = "".join(part["text"] for part in parts).strip()
    if not generated:
        raise GeminiError("Gemini API response contained no generated text.")
    return generated


def embed(text):
    if not isinstance(text, str):
        raise TypeError("embedding input must be text")
    if len(text) > 8000:
        raise ValueError(
            "embedding input exceeds the 8000-character request limit; "
            "split the text or use lexical retrieval instead of silently truncating it"
        )
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        return None
    model = setting("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:embedContent"
    data = _post(url, {"model":f"models/{model}","content":{"parts":[{"text":text}]}}, key)
    try:
        return data["embedding"]["values"]
    except (KeyError, TypeError) as exc:
        raise GeminiError("Gemini embedding response was missing expected vector data.") from None
