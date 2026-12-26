import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import httpx
from fastapi.testclient import TestClient

from privacy_gateway import route_check
from privacy_gateway.app import create_app
from privacy_gateway.config import Settings
from privacy_gateway.detection import DetectionEngine
from privacy_gateway.errors import GatewayError
from privacy_gateway.selection import mask_selection
from privacy_gateway.vault import TOKEN


class DesktopRoutes(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.upstream = []
        self.forwarded_bodies = []
        self.settings = Settings(
            runtime_dir=Path(folder),
            detector="rules",
            openai_key="",
            anthropic_key="",
            private_literals=["Example Orchid"],
        )

        def upstream(request):
            self.upstream.append(request.url.path)
            self.forwarded_bodies.append(request.content)
            return httpx.Response(200, json={"output": [], "content": []})

        self.app = create_app(
            self.settings,
            engine=DetectionEngine(None, self.settings.private_literals),
            transport=httpx.MockTransport(upstream),
            admin_token="local-test",
        )
        self.client = self.enterContext(TestClient(self.app, base_url=self.settings.base_url))
        self.admin = {"x-gateway-token": "local-test"}

    def connection(self, provider):
        record = self.app.state.connections.create(
            {
                "name": "test",
                "client": "codex" if provider == "openai" else "claude_desktop",
                "provider": provider,
                "model": "test-model",
            }
        )
        return record, {"authorization": "Bearer " + record["token"]}

    def issue(self, record):
        url = f"/api/connections/{record['id']}/route-check"
        self.assertEqual(self.client.post(url).status_code, 401)
        return self.client.post(url, headers=self.admin).json()["prompt"]

    def test_model_checks_use_each_wire_format_without_upstream(self):
        for provider, path in (("openai", "/v1/responses"), ("anthropic", "/v1/messages")):
            record, headers = self.connection(provider)
            for stream in (False, True):
                with self.subTest(provider=provider, stream=stream):
                    prompt = self.issue(record)
                    payload = {"model": "test-model", "stream": stream}
                    if provider == "openai":
                        payload["input"] = [
                            {"role": "user", "content": [{"type": "input_text", "text": prompt}]}
                        ]
                    else:
                        payload.update(
                            max_tokens=100,
                            messages=[
                                {
                                    "role": "user",
                                    "content": [
                                        {
                                            "type": "text",
                                            "text": "<system-reminder>Context</system-reminder>",
                                        },
                                        {"type": "text", "text": prompt},
                                    ],
                                }
                            ],
                        )
                        count = {
                            k: v for k, v in payload.items() if k not in {"stream", "max_tokens"}
                        }
                        self.assertEqual(
                            self.client.post(
                                path + "/count_tokens", headers=headers, json=count
                            ).json(),
                            {"input_tokens": 0},
                        )
                    check = self.app.state.connections.route_checks[record["id"]]
                    self.client.get("/v1/models", headers=headers).raise_for_status()
                    self.assertIsNone(check.received_at)
                    reply = self.client.post(path, headers=headers, json=payload)
                    self.assertEqual(reply.status_code, 200, reply.text)
                    self.assertIn(route_check.REPLY, reply.text)
                    self.assertNotIn(route_check.SAMPLE, reply.text)
                    self.assertIn(
                        "text/event-stream" if stream else "application/json",
                        reply.headers["content-type"],
                    )
                    self.assertIsNotNone(check.received_at)
                    self.assertNotIn(record["id"], self.app.state.connections.last_reply)
                    self.assertEqual(
                        self.client.post(path, headers=headers, json=payload).status_code, 409
                    )
        self.assertEqual(self.upstream, [])

    def test_check_is_tied_to_connection_deadline_and_current_user_message(self):
        record, headers = self.connection("openai")
        _, other = self.connection("openai")
        prompt = self.issue(record)
        payload = {"model": "test-model", "input": prompt}
        self.assertEqual(
            self.client.post("/v1/responses", headers=other, json=payload).status_code, 409
        )
        self.settings.openai_key = "synthetic-upstream-api-key"
        history = [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": "Done"},
            {"role": "user", "content": "Continue the conversation"},
        ]
        reply = self.client.post(
            "/v1/responses", headers=headers, json=payload | {"input": history}
        )
        self.assertEqual(reply.status_code, 200, reply.text)
        check = self.app.state.connections.route_checks[record["id"]]
        self.assertIsNone(check.received_at)
        check.deadline = 0
        self.assertEqual(
            self.client.post("/v1/responses", headers=headers, json=payload).status_code, 409
        )
        self.assertEqual(len(self.upstream), 1)

    def test_codex_parent_and_child_model_requests_reuse_the_scoped_email_placeholder(self):
        _, auth = self.connection("openai")
        self.settings.openai_key = "synthetic-upstream-api-key"
        root, child = str(uuid4()), str(uuid4())
        email = "parent-child@example.invalid"
        for thread, model in ((root, "fixture-parent"), (child, "fixture-child")):
            headers = auth | {"session-id": root, "thread-id": thread}
            if thread == child:
                headers["x-codex-parent-thread-id"] = root
            reply = self.client.post(
                "/v1/responses", headers=headers, json={"model": model, "input": "Email " + email}
            )
            self.assertEqual(reply.status_code, 200, reply.text)
        self.assertEqual(len(self.forwarded_bodies), 2)
        self.assertEqual([json.loads(v)["model"] for v in self.forwarded_bodies],
                         ["fixture-parent", "fixture-child"])
        placeholders = []
        for body in self.forwarded_bodies:
            self.assertNotIn(email.encode(), body)
            found = TOKEN.findall(body.decode())
            self.assertEqual(len(found), 1)
            placeholders.append(found[0])
        self.assertEqual(placeholders[0], placeholders[1])

    def test_failed_mask_never_acknowledges_or_forwards_a_probe(self):
        record, headers = self.connection("openai")
        self.app.state.engine.detect = lambda text, profile: []
        payload = {"model": "test-model", "input": self.issue(record)}
        reply = self.client.post("/v1/responses", headers=headers, json=payload)
        self.assertEqual(reply.json()["error"]["code"], "route_check_mask_failed")
        self.assertIsNone(self.app.state.connections.route_checks[record["id"]].received_at)
        self.assertEqual(self.upstream, [])

    def test_selection_requires_model_and_admin_and_uses_no_session(self):
        payload = {"text": "Example Orchid and Example Orchid"}
        self.assertEqual(self.client.post("/api/selection", json=payload).status_code, 401)
        reply = self.client.post("/api/selection", headers=self.admin, json=payload)
        self.assertEqual(reply.json()["error"]["code"], "selection_requires_model")
        # The injected detector stands in for the worker in this binding/format test.
        self.settings.detector = "gliner"
        reply = self.client.post("/api/selection", headers=self.admin, json=payload)
        self.assertEqual(reply.json(), {"masked": "[CLIENT_ID 1] and [CLIENT_ID 1]"})
        self.assertFalse(self.app.state.store.sessions)
        self.assertEqual(self.upstream, [])

    def test_selection_verifies_listener_before_transferring_text_or_credentials(self):
        observed = []

        class Listener(BaseHTTPRequestHandler):
            def do_GET(self):
                observed.append((self.command, self.path, self.headers))
                self.send_response(307)
                self.send_header("Location", "/another-endpoint")
                self.end_headers()

            def log_message(self, *_):
                pass

        server = self.enterContext(HTTPServer(("127.0.0.1", 0), Listener))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            self.settings.port = server.server_port
            (self.settings.runtime_dir / "admin-token").write_text("private-local-test-token")
            with self.assertRaisesRegex(GatewayError, "gateway_identity_unverified"):
                mask_selection(self.settings, "A private selection")
        finally:
            server.shutdown()
            thread.join()
        self.assertEqual(len(observed), 1)
        method, path, headers = observed[0]
        self.assertEqual((method, path), ("GET", "/health"))
        self.assertNotIn("X-Gateway-Token", headers)
        self.assertNotIn("private-local-test-token", str(headers))

    def test_codex_running_before_installation_requires_restart_before_project_picker(self):
        record, _ = self.connection("openai")
        integrations = self.app.state.integrations
        integrations.home = self.settings.runtime_dir / "home"
        integrations.install(record)
        with (
            patch("privacy_gateway.integrations.platform.system", return_value="Darwin"),
            patch.object(integrations, "desktop_path", return_value=Path("/Example/ChatGPT.app")),
            patch("privacy_gateway.integrations.codex_running_before", return_value=True),
            patch("privacy_gateway.integrations.subprocess.run") as launch,
        ):
            with self.assertRaisesRegex(GatewayError, "codex_restart_required"):
                integrations.launch(record, desktop=True)
            launch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
