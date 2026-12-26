import json
import os
import shlex
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

from privacy_gateway.app import create_app
from privacy_gateway.config import Settings


class DesktopLogin(unittest.TestCase):
    def setUp(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.home = folder / "profile"
        self.home.mkdir()
        self.finish = self.home / "finish"
        self.binary = folder / "client"
        script = folder / "client.py"
        self.binary.write_text(
            '#!/bin/sh\nexec ' + shlex.join([sys.executable, "-I", "-B", str(script)]) + ' "$@"\n'
        )
        script.write_text(
            "import json, os, sys, time\n"
            "from pathlib import Path\n"
            "keys = ['OPENAI_API_KEY', 'CODEX_API_KEY', 'ANTHROPIC_API_KEY', "
            "'ANTHROPIC_AUTH_TOKEN', 'CLAUDE_CODE_OAUTH_TOKEN']\n"
            "with open('starts', 'a') as f:\n"
            "    print(json.dumps([sys.argv[1:], any(k in os.environ for k in keys), "
            "any(os.isatty(i) for i in (0, 1, 2))]), file=f)\n"
            "while not Path('finish').exists(): time.sleep(0.02)\n"
            "sys.exit(int(Path('finish').read_text()))\n"
        )
        self.binary.chmod(0o700)
        settings = Settings(
            runtime_dir=folder / "runtime", detector="rules", openai_key="", anthropic_key=""
        )

        def unexpected_request(request):
            self.fail("Login reached the model upstream")

        self.app = create_app(
            settings,
            transport=httpx.MockTransport(unexpected_request),
            admin_token="local-test",
            integration_home=self.home,
        )
        self.http = self.enterContext(TestClient(self.app, base_url=settings.base_url))
        self.admin = {"x-gateway-token": "local-test"}
        self.integrations = self.app.state.integrations
        self.enterContext(
            patch("privacy_gateway.integrations.platform.system", return_value="Darwin")
        )
        self.find_executable = self.enterContext(
            patch.object(self.integrations, "login_executable", return_value=str(self.binary))
        )

    def connection(self, client="codex_desktop", auth="subscription"):
        record = self.http.post(
            "/api/connections",
            headers=self.admin,
            json={
                "name": "Local fixture",
                "client": client,
                "provider": "anthropic" if client == "claude" else "openai",
                "auth_mode": auth,
                "model": "test-model",
            },
        )
        record.raise_for_status()
        return "/api/connections/" + record.json()["id"]

    def wait_for_state(self, base, expected):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            rows = self.http.get("/api/status", headers=self.admin).json()["connections"]
            state = next(c["login_state"] for c in rows if base.endswith(c["id"]))
            if state == expected:
                return
            time.sleep(0.02)
        self.fail(f"Expected {expected}, last state was {state}")

    def test_official_commands_run_without_a_terminal_and_completed_state_is_visible(self):
        with patch.dict(
            os.environ,
            dict.fromkeys(
                [
                    "OPENAI_API_KEY",
                    "CODEX_API_KEY",
                    "ANTHROPIC_API_KEY",
                    "ANTHROPIC_AUTH_TOKEN",
                    "CLAUDE_CODE_OAUTH_TOKEN",
                ],
                "synthetic-test-only",
            ),
        ):
            for client, args in (
                ("codex_desktop", ["login"]),
                ("claude", ["auth", "login", "--claudeai"]),
            ):
                with self.subTest(client=client):
                    base = self.connection(client)
                    self.http.post(base + "/install", headers=self.admin).raise_for_status()
                    self.wait_for_state(base, "idle")
                    for _ in range(2):
                        result = self.http.post(base + "/login", headers=self.admin)
                        self.assertEqual(result.json(), {"opened": True, "state": "pending"})
                    self.wait_for_state(base, "pending")
                    self.finish.write_text("0")
                    self.wait_for_state(base, "completed")
                    starts = self.home / "starts"
                    self.assertEqual(
                        [json.loads(s) for s in starts.read_text().splitlines()],
                        [[args, False, False]],
                    )
                    starts.unlink()
                    self.finish.unlink()

    def test_cancel_retry_failure_timeout_and_uninstall(self):
        base = self.connection()
        self.http.post(base + "/install", headers=self.admin).raise_for_status()
        login = base + "/login"
        self.http.post(login, headers=self.admin).raise_for_status()
        process, _ = self.integrations.logins[base.rsplit("/", 1)[1]]
        self.assertEqual(self.http.delete(login, headers=self.admin).json(), {"state": "idle"})
        self.assertIsNotNone(process.returncode)
        self.wait_for_state(base, "idle")
        self.finish.write_text("1")
        self.http.post(login, headers=self.admin).raise_for_status()
        self.wait_for_state(base, "failed")
        self.finish.unlink()
        with patch("privacy_gateway.integrations.LOGIN_TIMEOUT", 0.15):
            self.http.post(login, headers=self.admin).raise_for_status()
            self.wait_for_state(base, "expired")
        self.http.post(login, headers=self.admin).raise_for_status()
        self.http.post(base + "/uninstall", headers=self.admin).raise_for_status()
        self.wait_for_state(base, "idle")
        self.assertFalse(self.integrations.logins)

    def test_login_requires_local_admin_and_configured_subscription(self):
        base = self.connection()
        login = base + "/login"
        self.assertEqual(self.http.post(login).status_code, 401)
        self.assertEqual(self.http.delete(login).status_code, 401)
        reply = self.http.post(login, headers=self.admin)
        self.assertEqual(reply.json()["error"]["code"], "client_not_configured")
        api = self.connection(auth="api_key")
        reply = self.http.post(api + "/login", headers=self.admin)
        self.assertEqual(reply.json()["error"]["code"], "subscription_required")
        self.find_executable.assert_not_called()
        self.http.post(base + "/install", headers=self.admin).raise_for_status()
        self.find_executable.return_value = None
        reply = self.http.post(login, headers=self.admin)
        self.assertEqual(reply.json()["error"]["code"], "client_not_installed")
        self.binary.unlink()
        self.find_executable.return_value = str(self.binary)
        reply = self.http.post(login, headers=self.admin)
        self.assertEqual(reply.json()["error"]["code"], "login_start_failed")
        self.wait_for_state(base, "idle")
