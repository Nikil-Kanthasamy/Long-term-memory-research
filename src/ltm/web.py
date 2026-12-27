"""Loopback-only local web interface for the local memory research store.

This is a single-operator development interface, not an internet-facing service.
The user partition is supplied by the server process environment and is never
accepted from browser requests. Bind only to a numeric loopback address.
"""
import ipaddress
import json
import os
import socket
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .config import db_path, load_env_file
from .memory import answer
from .store import MemoryStore

MAX_BODY_BYTES = 16 * 1024
MAX_MEMORY_CHARS = 10_000
MAX_QUESTION_CHARS = 4_000
STATIC_DIR = Path(__file__).with_name("web_static")


def _loopback_address(value):
    """Return a normalized loopback IP, rejecting all network interfaces."""
    try:
        address = ipaddress.ip_address(value)
    except ValueError:
        raise ValueError("LTM_WEB_HOST must be a numeric loopback IP address") from None
    if not address.is_loopback:
        raise ValueError("The web interface may bind only to a loopback address")
    return str(address)


def _public_memory(item):
    """Expose only fields needed by the local UI; never return embeddings or partition IDs."""
    allowed = (
        "id", "content", "category", "importance", "confidence", "status",
        "created_at", "updated_at", "valid_from", "valid_until",
    )
    return {
        key: (str(item[key]) if key == "id" else item[key])
        for key in allowed if key in item
    }


def _is_valid_unicode_text(value):
    """Reject lone surrogate code points that cannot be stored as UTF-8."""
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _provider_enabled():
    return os.getenv("LTM_WEB_ENABLE_GEMINI", "").strip().lower() in {
        "1", "true", "yes", "on"
    }


def _handler_for(store, user_id):
    class Handler(BaseHTTPRequestHandler):
        server_version = "LTM-Local/0.1"
        sys_version = ""

        def log_message(self, _format, *_args):
            # Request paths and query strings may contain private user text.
            return

        def _headers(self, content_type="application/json; charset=utf-8"):
            self.send_header("Content-Type", content_type)
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Cache-Control", "no-store")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; script-src 'self'; style-src 'self'; "
                "connect-src 'self'; img-src 'self' data:; object-src 'none'; "
                "base-uri 'none'; frame-ancestors 'none'",
            )

        def _json(self, status, payload):
            body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self.send_response(status)
            self._headers()
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _local_request(self):
            try:
                remote_is_local = ipaddress.ip_address(self.client_address[0]).is_loopback
            except ValueError:
                return False
            raw_host = self.headers.get("Host", "").strip().lower()
            port = str(self.server.server_port)
            expected_hosts = {
                "127.0.0.1:" + port,
                "localhost:" + port,
                "[::1]:" + port,
            }
            if not remote_is_local or raw_host not in expected_hosts:
                return False
            if self.headers.get("Sec-Fetch-Site", "").lower() == "cross-site":
                return False
            origin = self.headers.get("Origin")
            if origin:
                expected = {
                    "http://127.0.0.1:" + str(self.server.server_port),
                    "http://localhost:" + str(self.server.server_port),
                    "http://[::1]:" + str(self.server.server_port),
                }
                if origin not in expected:
                    return False
            return True

        def _require_local(self):
            if not self._local_request():
                self._json(403, {"error": "Local browser access only"})
                return False
            return True

        def _read_json(self):
            content_type = self.headers.get("Content-Type", "").split(";", 1)[0].strip()
            if content_type != "application/json":
                raise ValueError("Content-Type must be application/json")
            raw_length = self.headers.get("Content-Length", "")
            if not raw_length.isdigit():
                raise ValueError("A valid Content-Length is required")
            length = int(raw_length)
            if length < 1 or length > MAX_BODY_BYTES:
                raise ValueError("Request body is empty or exceeds the size limit")
            value = json.loads(self.rfile.read(length).decode("utf-8"))
            if not isinstance(value, dict):
                raise ValueError("Request body must be a JSON object")
            return value

        def do_GET(self):
            if not self._require_local():
                return
            parsed = urlsplit(self.path)
            if parsed.path == "/api/status":
                return self._json(200, {
                    "ok": True,
                    "mode": "loopback-only",
                    "provider_enabled": _provider_enabled(),
                })
            if parsed.path == "/api/memories":
                items = store.active_memories(user_id, limit=100)
                return self._json(200, {"memories": [_public_memory(item) for item in items]})
            if parsed.path == "/api/search":
                try:
                    params = parse_qs(
                        parsed.query, keep_blank_values=True, max_num_fields=10
                    )
                except ValueError:
                    return self._json(400, {"error": "The search request has too many parameters"})
                if set(params) != {"q"} or len(params["q"]) != 1:
                    return self._json(400, {"error": "Provide exactly one search query"})
                query = params["q"][0]
                if not query.strip() or len(query) > MAX_QUESTION_CHARS:
                    return self._json(400, {"error": "Enter a search query of up to 4,000 characters"})
                try:
                    results = store.search(user_id, query, limit=20, mode="lexical")
                except ValueError:
                    return self._json(400, {"error": "The search request is invalid"})
                return self._json(200, {"results": [_public_memory(item) for item in results]})
            static_files = {
                "/": ("index.html", "text/html; charset=utf-8"),
                "/index.html": ("index.html", "text/html; charset=utf-8"),
                "/app.js": ("app.js", "text/javascript; charset=utf-8"),
                "/styles.css": ("styles.css", "text/css; charset=utf-8"),
            }
            target = static_files.get(parsed.path)
            if target:
                filename, content_type = target
                try:
                    body = (STATIC_DIR / filename).read_bytes()
                except OSError:
                    return self._json(500, {"error": "The local web assets are unavailable"})
                self.send_response(200)
                self._headers(content_type)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self._json(404, {"error": "Not found"})

        def do_POST(self):
            if not self._require_local():
                return
            if self.headers.get("X-LTM-Request") != "1":
                return self._json(403, {"error": "Missing local request protection header"})
            try:
                payload = self._read_json()
            except (ValueError, UnicodeDecodeError, RecursionError):
                return self._json(400, {"error": "Invalid JSON request"})
            parsed = urlsplit(self.path)
            if parsed.path == "/api/memories":
                content = payload.get("content")
                category = payload.get("category", "fact")
                if (not isinstance(content, str) or not content.strip()
                        or len(content) > MAX_MEMORY_CHARS
                        or not _is_valid_unicode_text(content)):
                    return self._json(400, {"error": "Memory text must contain 1–10,000 characters"})
                if not isinstance(category, str) or category not in {
                    "fact", "preference", "goal", "relationship", "event", "other"
                }:
                    return self._json(400, {"error": "Choose a supported memory category"})
                try:
                    memory_id = store.add_memory(user_id, content.strip(), category=category)
                except (ValueError, OSError):
                    return self._json(400, {"error": "The memory could not be saved"})
                return self._json(201, {"id": str(memory_id), "saved": True})
            if parsed.path == "/api/ask":
                question = payload.get("question")
                if (not isinstance(question, str) or not question.strip()
                        or len(question) > MAX_QUESTION_CHARS
                        or not _is_valid_unicode_text(question)):
                    return self._json(400, {"error": "Question must contain 1–4,000 characters"})
                if payload.get("allow_external_provider") is not True:
                    return self._json(400, {"error": "Explicit provider consent is required for this request"})
                if not _provider_enabled():
                    return self._json(403, {
                        "error": "AI provider use is disabled. Set LTM_WEB_ENABLE_GEMINI=1 to enable it."
                    })
                try:
                    response = answer(store, user_id, question.strip())
                except Exception as exc:
                    # Do not return provider response bodies, prompts, or secrets.
                    return self._json(503, {
                        "error": "The AI provider request failed",
                        "detail": type(exc).__name__,
                    })
                return self._json(200, {"answer": response})
            self._json(404, {"error": "Not found"})

        def do_DELETE(self):
            if not self._require_local():
                return
            if self.headers.get("X-LTM-Request") != "1":
                return self._json(403, {"error": "Missing local request protection header"})
            path = urlsplit(self.path).path
            prefix = "/api/memories/"
            if not path.startswith(prefix):
                return self._json(404, {"error": "Not found"})
            raw_id = path[len(prefix):]
            if not raw_id.isdigit() or len(raw_id) > 19:
                return self._json(400, {"error": "Invalid memory ID"})
            memory_id = int(raw_id)
            if not 1 <= memory_id <= 9_223_372_036_854_775_807:
                return self._json(400, {"error": "Invalid memory ID"})
            try:
                deleted = store.delete_memory(user_id, memory_id)
            except (ValueError, OSError, OverflowError):
                return self._json(400, {"error": "The memory could not be deleted"})
            self._json(200, {"deleted": bool(deleted)})

    return Handler


def main():
    """Start the private, single-user local web interface."""
    load_env_file()
    user_id = os.getenv("LTM_WEB_USER_ID", "").strip()
    if not user_id:
        raise SystemExit(
            "Set LTM_WEB_USER_ID to the local memory partition you own before starting ltm-web."
        )
    try:
        host = _loopback_address(os.getenv("LTM_WEB_HOST", "127.0.0.1"))
        port = int(os.getenv("LTM_WEB_PORT", "8765"))
        if not 1024 <= port <= 65535:
            raise ValueError("LTM_WEB_PORT must be between 1024 and 65535")
    except ValueError as exc:
        raise SystemExit(str(exc)) from None

    store = MemoryStore(db_path())
    server_class = HTTPServer
    if ":" in host:
        class IPv6LoopbackHTTPServer(HTTPServer):
            address_family = socket.AF_INET6
        server_class = IPv6LoopbackHTTPServer
    server = server_class((host, port), _handler_for(store, user_id))
    display_host = "[" + host + "]" if ":" in host else host
    print("Local memory interface: http://" + display_host + ":" + str(port))
    print("Loopback-only mode. Do not expose this development server to a network.")
    print("AI provider use is disabled unless LTM_WEB_ENABLE_GEMINI=1 and each request is consented to.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping local memory interface.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
