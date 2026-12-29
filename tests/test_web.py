import json
import tempfile
import threading
import unittest
from http.server import HTTPServer
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from unittest.mock import patch

from src.ltm.store import MemoryStore
from src.ltm.web import _handler_for, _loopback_address, _public_memory


class WebServerBoundaryTests(unittest.TestCase):
    def test_public_memory_serializes_large_ids_without_precision_loss(self):
        item = _public_memory({"id": 9007199254740993, "content": "note"})
        self.assertEqual(item["id"], "9007199254740993")
        self.assertIsInstance(item["id"], str)

    def test_ipv4_loopback_is_accepted(self):
        self.assertEqual(_loopback_address("127.0.0.1"), "127.0.0.1")

    def test_ipv6_loopback_is_accepted(self):
        self.assertEqual(_loopback_address("::1"), "::1")

    def test_non_loopback_interfaces_are_rejected(self):
        for address in ("0.0.0.0", "192.168.1.10", "8.8.8.8"):
            with self.subTest(address=address):
                with self.assertRaises(ValueError):
                    _loopback_address(address)

    def test_hostnames_are_rejected_to_avoid_ambiguous_binding(self):
        with self.assertRaises(ValueError):
            _loopback_address("localhost")


class WebHandlerIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.store = MemoryStore(self.temp_dir.name + "/memory.sqlite3")
        self.server = HTTPServer(("127.0.0.1", 0), _handler_for(self.store, "account-a"))
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base_url = "http://127.0.0.1:" + str(self.server.server_port)

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        self.temp_dir.cleanup()

    def request(self, path, method="GET", payload=None, extra_headers=None):
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        headers = dict(extra_headers or {})
        if data is not None:
            headers["Content-Type"] = "application/json"
        request = Request(self.base_url + path, data=data, headers=headers, method=method)
        try:
            with urlopen(request, timeout=3) as response:
                return response.status, json.loads(response.read().decode("utf-8"))
        except HTTPError as error:
            return error.code, json.loads(error.read().decode("utf-8"))

    def test_memory_list_is_partition_scoped_and_redacted(self):
        self.store.add_memory(
            "account-a", "Private note for A", embedding=[0.1, 0.2],
            embedding_model="test-model",
        )
        self.store.add_memory("account-b", "Secret note for B")
        status, body = self.request("/api/memories?user_id=account-b")
        self.assertEqual(status, 200)
        self.assertEqual([item["content"] for item in body["memories"]], ["Private note for A"])
        self.assertNotIn("embedding", body["memories"][0])
        self.assertNotIn("user_id", body["memories"][0])


    def test_memory_list_is_bounded_at_the_database_query(self):
        for index in range(105):
            self.store.add_memory("account-a", "Memory " + str(index))
        status, body = self.request("/api/memories")
        self.assertEqual(status, 200)
        self.assertEqual(len(body["memories"]), 100)

    def test_search_rejects_excessive_query_parameters(self):
        query = "&".join("x" + str(index) + "=1" for index in range(11))
        status, body = self.request("/api/search?" + query)
        self.assertEqual(status, 400)
        self.assertIn("parameters", body["error"])
        self.assertEqual(self.store.active_memories("account-a"), [])

    def test_search_rejects_duplicate_and_unknown_parameters(self):
        for query in ("q=first&q=second", "q=first&extra=ignored"):
            with self.subTest(query=query):
                status, body = self.request("/api/search?" + query)
                self.assertEqual(status, 400)
                self.assertIn("search query", body["error"].lower())
        self.assertEqual(self.store.active_memories("account-a"), [])

    def test_search_is_partition_scoped(self):
        self.store.add_memory("account-a", "Likes quiet coffee shops")
        self.store.add_memory("account-b", "Likes quiet coffee shops and private travel")
        status, body = self.request("/api/search?q=coffee")
        self.assertEqual(status, 200)
        self.assertEqual(
            [item["content"] for item in body["results"]],
            ["Likes quiet coffee shops"],
        )

    def test_api_responses_include_security_and_no_store_headers(self):
        request = Request(self.base_url + "/api/status")
        with urlopen(request, timeout=3) as response:
            self.assertEqual(response.status, 200)
            self.assertEqual(response.headers.get("X-Content-Type-Options"), "nosniff")
            self.assertEqual(response.headers.get("X-Frame-Options"), "DENY")
            self.assertEqual(response.headers.get("Cache-Control"), "no-store")
            self.assertIn("default-src 'self'", response.headers.get("Content-Security-Policy", ""))

    def test_search_input_enforces_server_query_length_limit(self):
        request = Request(self.base_url + "/index.html")
        with urlopen(request, timeout=3) as response:
            self.assertEqual(response.status, 200)
            html = response.read().decode("utf-8")
        self.assertIn('id="search-input" type="search" maxlength="4000" aria-label="Search memories"', html)

    def test_search_field_has_visible_keyboard_focus_style(self):
        request = Request(self.base_url + "/styles.css")
        with urlopen(request, timeout=3) as response:
            css = response.read().decode("utf-8")
        self.assertIn(
            ".searchbox:focus-within{border-color:#7db398;box-shadow:0 0 0 3px #eaf4ee}",
            css,
        )

    def test_interactive_controls_have_visible_keyboard_focus(self):
        request = Request(self.base_url + "/styles.css")
        with urlopen(request, timeout=3) as response:
            css = response.read().decode("utf-8")
        self.assertIn(":focus-visible{outline:3px solid #7db398;outline-offset:2px}", css)
        self.assertIn(".searchbox input:focus-visible{outline:none}", css)

    def test_delete_buttons_have_contextual_accessible_names(self):
        request = Request(self.base_url + "/app.js")
        with urlopen(request, timeout=3) as response:
            script = response.read().decode("utf-8")
        self.assertIn('aria-label="Delete memory: ', script)
        self.assertIn("item.content.slice(0, 80)", script)

    def test_add_form_supports_submission_without_explicit_submitter(self):
        request = Request(self.base_url + "/app.js")
        with urlopen(request, timeout=3) as response:
            script = response.read().decode("utf-8")
        self.assertIn('const form = $("#add-form");', script)
        self.assertIn(
            'const button = event.submitter || form.querySelector(\'button[type="submit"]\');',
            script,
        )

    def test_navigation_invalidates_pending_search_responses(self):
        request = Request(self.base_url + "/app.js")
        with urlopen(request, timeout=3) as response:
            script = response.read().decode("utf-8")
        self.assertIn("function showView(name) {", script)
        self.assertIn("// Invalidate pending list/search responses when navigation changes views.", script)
        self.assertIn("++viewRequest;\n  clearTimeout(searchTimer);\n  document.querySelectorAll(\".view\")", script)

    def test_navigation_exposes_current_page_and_view_relationship(self):
        request = Request(self.base_url + "/index.html")
        with urlopen(request, timeout=3) as response:
            html = response.read().decode("utf-8")
        self.assertIn('data-view="memories" aria-current="page" aria-controls="view-memories"', html)
        self.assertIn('data-view="ask" aria-controls="view-ask"', html)
        request = Request(self.base_url + "/app.js")
        with urlopen(request, timeout=3) as response:
            script = response.read().decode("utf-8")
        self.assertIn('button.setAttribute("aria-current", "page")', script)
        self.assertIn('button.removeAttribute("aria-current")', script)


    def test_keyboard_skip_link_targets_main_content(self):
        request = Request(self.base_url + "/index.html")
        with urlopen(request, timeout=3) as response:
            html = response.read().decode("utf-8")
        self.assertIn('<a class="skip-link" href="#main-content">Skip to main content</a>', html)
        self.assertIn('<main class="main" id="main-content" tabindex="-1">', html)
        request = Request(self.base_url + "/styles.css")
        with urlopen(request, timeout=3) as response:
            css = response.read().decode("utf-8")
        self.assertIn(".skip-link:focus{top:12px}", css)

    def test_memory_list_announces_dynamic_updates_to_assistive_technology(self):
        request = Request(self.base_url + "/index.html")
        with urlopen(request, timeout=3) as response:
            html = response.read().decode("utf-8")
        self.assertIn(
            'id="memory-list" class="memory-list" aria-live="polite" aria-relevant="additions text"',
            html,
        )

    def test_manual_memory_creation_does_not_need_provider(self):
        status, body = self.request(
            "/api/memories", method="POST",
            payload={
                "content": "A manually saved preference",
                "category": "preference",
                "user_id": "account-b",
            },
            extra_headers={"X-LTM-Request": "1"},
        )
        self.assertEqual(status, 201)
        self.assertTrue(body["saved"])
        self.assertIsInstance(body["id"], str)
        self.assertEqual(len(self.store.active_memories("account-a")), 1)
        self.assertEqual(len(self.store.active_memories("account-b")), 0)

    def test_manual_memory_creation_rejects_lone_unicode_surrogates(self):
        status, body = self.request(
            "/api/memories", method="POST",
            payload={"content": "invalid \ud800 text"},
            extra_headers={"X-LTM-Request": "1"},
        )
        self.assertEqual(status, 400)
        self.assertIn("1–10,000", body["error"])
        self.assertEqual(self.store.active_memories("account-a"), [])

    def test_ask_rejects_lone_unicode_surrogates_before_provider_use(self):
        with patch.dict("os.environ", {"LTM_WEB_ENABLE_GEMINI": "1"}):
            status, body = self.request(
                "/api/ask", method="POST",
                payload={"question": "invalid \ud800 text", "allow_external_provider": True},
                extra_headers={"X-LTM-Request": "1"},
            )
        self.assertEqual(status, 400)
        self.assertIn("1–4,000", body["error"])

    def test_manual_memory_creation_rejects_unsupported_category(self):
        status, body = self.request(
            "/api/memories", method="POST",
            payload={"content": "A note with an invalid category", "category": "secret"},
            extra_headers={"X-LTM-Request": "1"},
        )
        self.assertEqual(status, 400)
        self.assertIn("category", body["error"].lower())
        self.assertEqual(self.store.active_memories("account-a"), [])

    def test_oversized_request_body_is_rejected_without_mutation(self):
        status, body = self.request(
            "/api/memories", method="POST",
            payload={"content": "x" * 17_000},
            extra_headers={"X-LTM-Request": "1"},
        )
        self.assertEqual(status, 400)
        self.assertEqual(body["error"], "Invalid JSON request")
        self.assertEqual(self.store.active_memories("account-a"), [])

    def test_deeply_nested_json_is_rejected_without_server_error(self):
        nested = b"[" * 2_000 + b'{"content":"nested"}' + b"]" * 2_000
        request = Request(
            self.base_url + "/api/memories",
            data=nested,
            headers={
                "Content-Type": "application/json",
                "X-LTM-Request": "1",
            },
            method="POST",
        )
        try:
            with urlopen(request, timeout=3) as response:
                status = response.status
                body = json.loads(response.read().decode("utf-8"))
        except HTTPError as error:
            status = error.code
            body = json.loads(error.read().decode("utf-8"))
        self.assertEqual(status, 400)
        self.assertEqual(body["error"], "Invalid JSON request")
        self.assertEqual(self.store.active_memories("account-a"), [])

    def test_mutations_require_custom_request_header(self):
        status, _ = self.request(
            "/api/memories", method="POST",
            payload={"content": "Should not be saved"},
        )
        self.assertEqual(status, 403)
        self.assertEqual(self.store.active_memories("account-a"), [])

    def test_unexpected_host_header_is_rejected(self):
        status, _ = self.request(
            "/api/memories",
            extra_headers={"Host": "attacker.example:" + str(self.server.server_port)},
        )
        self.assertEqual(status, 403)


    def test_cross_site_fetch_metadata_is_rejected(self):
        status, _ = self.request(
            "/api/memories",
            extra_headers={"Sec-Fetch-Site": "cross-site"},
        )
        self.assertEqual(status, 403)

    def test_foreign_origin_is_rejected(self):
        status, _ = self.request(
            "/api/memories", method="POST",
            payload={"content": "Cross-origin write"},
            extra_headers={
                "X-LTM-Request": "1",
                "Origin": "https://attacker.example",
            },
        )
        self.assertEqual(status, 403)
        self.assertEqual(self.store.active_memories("account-a"), [])

    def test_ask_requires_consent_and_server_side_enablement(self):
        with patch.dict("os.environ", {"LTM_WEB_ENABLE_GEMINI": ""}):
            status, _ = self.request(
                "/api/ask", method="POST",
                payload={"question": "What do I like?", "allow_external_provider": False},
                extra_headers={"X-LTM-Request": "1"},
            )
            self.assertEqual(status, 400)
            status, _ = self.request(
                "/api/ask", method="POST",
                payload={"question": "What do I like?", "allow_external_provider": True},
                extra_headers={"X-LTM-Request": "1"},
            )
            self.assertEqual(status, 403)

    def test_external_provider_consent_is_reset_after_each_submission(self):
        request = Request(self.base_url + "/app.js")
        with urlopen(request, timeout=3) as response:
            script = response.read().decode("utf-8")
        consent_check = script.index('if (!$("#provider-consent").checked)')
        consent_reset = script.index('$("#provider-consent").checked = false;', consent_check)
        provider_request = script.index('allow_external_provider: true', consent_reset)
        self.assertLess(consent_check, consent_reset)
        self.assertLess(consent_reset, provider_request)

    def test_delete_rejects_ids_outside_sqlite_integer_range(self):
        status, body = self.request(
            "/api/memories/9223372036854775808", method="DELETE",
            extra_headers={"X-LTM-Request": "1"},
        )
        self.assertEqual(status, 400)
        self.assertEqual(body["error"], "Invalid memory ID")
        self.assertEqual(self.store.active_memories("account-a"), [])

    def test_delete_removes_only_selected_account_memory(self):
        memory_id = self.store.add_memory("account-a", "Remove this")
        self.store.add_memory("account-b", "Keep this")
        status, body = self.request(
            "/api/memories/" + str(memory_id), method="DELETE",
            extra_headers={"X-LTM-Request": "1"},
        )
        self.assertEqual(status, 200)
        self.assertTrue(body["deleted"])
        self.assertEqual(self.store.active_memories("account-a"), [])
        self.assertEqual(
            [item["content"] for item in self.store.active_memories("account-b")],
            ["Keep this"],
        )


if __name__ == "__main__":
    unittest.main()
