import asyncio
import base64
import hashlib
import json
import os
import platform
import plistlib
import shlex
import shutil
import subprocess
import time
from pathlib import Path
from urllib.parse import urlencode

import json5
import tomlkit

from .errors import GatewayError, require
from .storage import atomic_write

LOGIN_TIMEOUT = 300
OPENCODE_SCHEMA = "https://opencode.ai/config.json"


def login_environment():
    env = os.environ.copy()
    for name in (
        "OPENAI_API_KEY", "CODEX_API_KEY", "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN", "CLAUDE_CODE_OAUTH_TOKEN",
    ):
        env.pop(name, None)
    env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] = "1"
    return env


def kill_login(process):
    if process.returncode is None:
        try:
            process.kill()
        except ProcessLookupError:
            pass


async def login_result(process):
    try:
        code = await asyncio.wait_for(process.wait(), LOGIN_TIMEOUT)
        return "completed" if code == 0 else "failed"
    except TimeoutError:
        kill_login(process)
        await process.wait()
        return "expired"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def executable(name):
    found = shutil.which(name)
    if found:
        return found
    for folder in ("/opt/homebrew/bin", "/usr/local/bin", str(Path.home() / ".local/bin")):
        candidate = Path(folder) / name
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return None


def codex_running_before(timestamp):
    # LaunchServices would reuse an already-open desktop process for the project URL.
    script = """
        ObjC.import('AppKit');
        function run() {
            const apps = $.NSRunningApplication.runningApplicationsWithBundleIdentifier('com.openai.codex');
            const started = [];
            for (let i = 0; i < apps.count; i++) {
                const date = apps.objectAtIndex(i).launchDate;
                if (!date.isNil()) started.push(date.timeIntervalSince1970);
            }
            return JSON.stringify(started);
        }
    """
    try:
        result = subprocess.run(
            ["/usr/bin/osascript", "-l", "JavaScript", "-e", script],
            capture_output=True, text=True, timeout=5, check=True,
        )
        return any(start <= timestamp for start in json.loads(result.stdout))
    except (OSError, ValueError, TypeError, subprocess.SubprocessError):
        return False  # The in-chat check remains available when launch times cannot be read.


class Integrations:
    def __init__(self, settings, state, home=None):
        self.settings = settings
        self.state = state
        self.home = Path(home) if home else Path.home()
        self.cached = None
        self.cached_at = 0
        self.logins = {}
        self.login_lock = asyncio.Lock()

    def desktop_path(self, client):
        names = ("Claude.app",) if client.startswith("claude") else ("Codex.app", "ChatGPT.app")
        for name in names:
            for directory in (Path("/Applications"), self.home / "Applications"):
                app = directory / name
                if not app.is_dir():
                    continue
                if name == "ChatGPT.app":
                    try:
                        info = plistlib.loads((app / "Contents/Info.plist").read_bytes())
                    except (OSError, plistlib.InvalidFileException, ValueError):
                        continue
                    if (
                        info.get("CFBundleIdentifier") != "com.openai.codex"
                        or not (app / "Contents/Resources/codex-cli/bin/codex").is_file()
                    ):
                        continue
                return app
        return None

    def inventory(self):
        if self.cached and time.monotonic() - self.cached_at < 60:
            return self.cached
        result = {}
        for name in ("codex", "claude", "opencode"):
            path = executable(name)
            version = None
            if path:
                try:
                    process = subprocess.run(
                        [path, "--version"], capture_output=True, text=True, timeout=5
                    )
                    version = process.stdout.strip()[:80] if process.returncode == 0 else None
                except (OSError, subprocess.TimeoutExpired):
                    pass
            result[name] = {"installed": bool(path), "version": version}
        for name in ("codex_desktop", "claude_desktop"):
            found = self.desktop_path(name)
            result[name] = {"installed": found is not None, "path": str(found) if found else None}
        result["platform"] = platform.system()
        self.cached, self.cached_at = result, time.monotonic()
        return result

    def target(self, client):
        if client in {"codex", "codex_desktop"}:
            return self.home / ".codex/config.toml"
        if client == "claude":
            return self.home / ".claude/settings.json"
        if client == "opencode":
            root = self.home / ".config/opencode"
            return next(
                (
                    root / name
                    for name in ("opencode.jsonc", "opencode.json")
                    if (root / name).exists()
                ),
                root / "opencode.json",
            )
        raise GatewayError("manual_import_required", 409)

    def render(self, connection, original):
        client, model, token = (connection[k] for k in ("client", "model", "token"))
        url = self.settings.base_url
        subscription = connection.get("auth_mode") == "subscription"
        if client in {"codex", "codex_desktop"}:
            value = tomlkit.parse(original.decode()) if original else tomlkit.document()
            value["model_provider"] = "local_privacy"
            profile = value.pop("profile", None)
            if model != "auto":
                value["model"] = model
            elif profile:
                profiles = value.get("profiles", {})
                require(
                    isinstance(profile, str) and isinstance(profiles, dict),
                    "invalid_client_configuration",
                    409,
                )
                selected = profiles.get(profile, {})
                require(isinstance(selected, dict), "invalid_client_configuration", 409)
                for key in ("model", "model_reasoning_effort", "service_tier"):
                    if key in selected:
                        value[key] = selected[key]
            value["web_search"] = "disabled"
            value.setdefault("model_providers", {})["local_privacy"] = {
                "name": "Local Privacy",
                "base_url": url + "/v1",
                "wire_api": "responses",
                "experimental_bearer_token": token,
                "requires_openai_auth": False,
                "supports_websockets": False,
                "request_max_retries": 0,
                "stream_max_retries": 0,
            }
            if subscription:
                provider = value["model_providers"]["local_privacy"]
                provider.pop("experimental_bearer_token", None)
                provider.update(
                    {
                        "base_url": url + "/subscription/codex",
                        "requires_openai_auth": True,
                        "http_headers": {"X-Privacy-Token": token},
                    }
                )
                value["forced_login_method"] = "chatgpt"
                value.setdefault("features", {})["enable_request_compression"] = False
                value["features"]["remote_compaction_v2"] = False
                value["features"]["apps"] = False
                value["features"]["image_generation"] = False
            return tomlkit.dumps(value).encode()
        value = json5.loads(original.decode()) if original else {}
        require(isinstance(value, dict), "invalid_client_configuration", 409)
        if client == "claude":
            env = value.setdefault("env", {})
            require(isinstance(env, dict), "invalid_client_configuration", 409)
            for name in (
                "ANTHROPIC_API_KEY",
                "CLAUDE_CODE_USE_BEDROCK",
                "CLAUDE_CODE_USE_VERTEX",
                "CLAUDE_CODE_USE_FOUNDRY",
            ):
                env.pop(name, None)
            env.update(
                {
                    "ANTHROPIC_BASE_URL": url,
                    "ANTHROPIC_AUTH_TOKEN": token,
                    "ANTHROPIC_MODEL": model,
                    "ANTHROPIC_DEFAULT_SONNET_MODEL": model,
                    "ANTHROPIC_DEFAULT_OPUS_MODEL": model,
                    "ANTHROPIC_DEFAULT_HAIKU_MODEL": model,
                    "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
                    "ENABLE_TOOL_SEARCH": "false",
                    "CLAUDE_CODE_GZIP_REQUEST_BODIES": "0",
                }
            )
            value.pop("apiKeyHelper", None)
            value["model"] = model
            custom = env.get("ANTHROPIC_CUSTOM_HEADERS", "")
            require(
                isinstance(custom, str) and len(custom) <= 16384,
                "invalid_client_configuration",
                409,
            )
            lines = [
                line
                for line in custom.splitlines()
                if line.partition(":")[0].strip().lower()
                not in {"x-privacy-token", "authorization", "x-api-key"}
            ]
            if subscription:
                value["forceLoginMethod"] = "claudeai"
                env.pop("ANTHROPIC_AUTH_TOKEN", None)
                env.pop("CLAUDE_CODE_OAUTH_TOKEN", None)
                env["ANTHROPIC_BASE_URL"] = url + "/subscription/claude"
                env["CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS"] = "1"
                lines.append("X-Privacy-Token: " + token)
                if model == "auto":
                    value.pop("model", None)
                    for name in (
                        "ANTHROPIC_MODEL",
                        "ANTHROPIC_DEFAULT_SONNET_MODEL",
                        "ANTHROPIC_DEFAULT_OPUS_MODEL",
                        "ANTHROPIC_DEFAULT_HAIKU_MODEL",
                        "ANTHROPIC_SMALL_FAST_MODEL",
                    ):
                        env.pop(name, None)
            if lines:
                env["ANTHROPIC_CUSTOM_HEADERS"] = "\n".join(lines)
            else:
                env.pop("ANTHROPIC_CUSTOM_HEADERS", None)
        elif client == "opencode":
            version = self.inventory()["opencode"]["version"] or "1.0.0"
            major = int(version.split(".")[0]) if version[0].isdigit() else 1
            provider = connection["provider"]
            options = {"baseURL": url + "/v1", "apiKey": token}
            entry = {"name": "Local Privacy", "models": {model: {"name": model}}}
            if major >= 2:
                entry["package"] = "@opencode/ai/providers/" + (
                    "openai/responses" if provider == "openai" else "anthropic"
                )
                entry["settings"] = options | {"encoding": "none"}
                value.setdefault("providers", {})["local_privacy"] = entry
            else:
                value.setdefault("$schema", OPENCODE_SCHEMA)
                entry["npm"] = "@ai-sdk/" + provider
                entry["options"] = options
                value.setdefault("provider", {})["local_privacy"] = entry
            value["model"] = "local_privacy/" + model
            value["small_model"] = "local_privacy/" + model
            value["enabled_providers"] = ["local_privacy"]
        else:
            raise GatewayError("unsupported_client")
        return (json.dumps(value, indent=2, ensure_ascii=False) + "\n").encode()

    def plan(self, connection):
        if connection["client"] == "api":
            return {"kind": "api", "base_url": self.settings.base_url + "/v1"}
        if connection["client"] == "claude_desktop":
            return {
                "kind": "import",
                "restart_required": True,
                "affects": "Claude Desktop: Code, Chat, Cowork",
            }
        path = self.target(connection["client"])
        require(not path.is_symlink(), "client_config_symlink", 409)
        old = path.read_bytes() if path.exists() else b""
        require(len(old) <= 2 * 1024 * 1024, "client_config_limit", 409)
        try:
            rendered = self.render(connection, old)
        except (ValueError, TypeError, KeyError):
            raise GatewayError("invalid_client_configuration", 409) from None
        return {
            "kind": "automatic",
            "path": str(path),
            "existed": path.exists(),
            "sha256": digest(rendered),
            "restart_required": True,
        }

    def install(self, connection):
        identity = connection["id"]
        require(self.state.get("installations", identity) is None, "already_connected", 409)
        plan = self.plan(connection)
        require(plan["kind"] == "automatic", "manual_import_required", 409)
        path = Path(plan["path"])
        for saved in self.state.get("installations").values():
            require(saved["path"] != str(path), "client_already_connected", 409)
        old = path.read_bytes() if path.exists() else b""
        rendered = self.render(connection, old)
        saved = {
            "path": str(path),
            "existed": path.exists(),
            "original": base64.b64encode(old).decode(),
            "original_mode": path.stat().st_mode & 0o777 if path.exists() else 0o600,
            "installed_sha256": digest(rendered),
            "status": "pending",
        }
        self.state.set("installations", identity, saved)
        atomic_write(path, rendered)
        saved["installed_at"] = time.time()
        saved["status"] = "installed"
        self.state.set("installations", identity, saved)
        return plan | {"installed": True}

    def matches_installation(self, identity, saved, current):
        if digest(current) == saved["installed_sha256"]:
            return True
        # OpenCode 1.x inserts precisely this prefix when reading a schema-less
        # file installed by older Local Privacy versions. Verify every other byte.
        prefix = ('{\n  "$schema": "' + OPENCODE_SCHEMA + '",').encode()
        if not current.startswith(prefix):
            return False
        record = self.state.get("connections", identity, {})
        return record.get("client") == "opencode" and (
            digest(b"{" + current[len(prefix):]) == saved["installed_sha256"]
        )

    def uninstall(self, identity):
        saved = self.state.get("installations", identity)
        require(saved is not None, "installation_not_found", 404)
        path = Path(saved["path"])
        require(not path.is_symlink(), "client_config_symlink", 409)
        current = path.read_bytes() if path.exists() else b""
        if saved["status"] == "pending" and current == base64.b64decode(saved["original"]):
            self.state.set("installations", identity, None)
            return {"restored": True}
        require(
            self.matches_installation(identity, saved, current),
            "configuration_changed_restore_blocked",
            409,
        )
        if saved["existed"]:
            atomic_write(path, base64.b64decode(saved["original"]), saved["original_mode"])
        else:
            path.unlink(missing_ok=True)
        self.state.set("installations", identity, None)
        return {"restored": True}

    def status(self, identity):
        saved = self.state.get("installations", identity)
        if not saved:
            return "not_installed"
        path = Path(saved["path"])
        if path.is_symlink() or not path.exists():
            return "configuration_changed"
        return (
            "installed"
            if self.matches_installation(identity, saved, path.read_bytes())
            else "configuration_changed"
        )

    def desktop_config(self, connection):
        require(connection["client"] == "claude_desktop", "invalid_client")
        return {
            "$schemaVersion": 2,
            "inference": {
                "provider": "gateway",
                "baseUrl": self.settings.base_url,
                "credential": {"kind": "static", "apiKey": connection["token"]},
            },
        }

    def export_desktop(self, connection):
        value = self.desktop_config(connection)
        directory = self.home / "Downloads" / ("Local Privacy " + connection["id"])
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        directory.chmod(0o700)
        path = directory / "Local-Privacy.json"
        atomic_write(path, (json.dumps(value, indent=2) + "\n").encode())
        if platform.system() == "Darwin":
            subprocess.run(["/usr/bin/open", "-R", str(path)], timeout=10, capture_output=True)
        return {"path": str(path)}

    def login_executable(self, client):
        path = executable(client)
        if path is None and client == "codex":
            app = self.desktop_path(client)
            if app:
                bundled = app / "Contents/Resources/codex-cli/bin/codex"
                if bundled.is_file() and os.access(bundled, os.X_OK):
                    return str(bundled)
        return path

    def login_state(self, identity):
        attempt = self.logins.get(identity)
        if attempt is None:
            return "idle"
        _, result = attempt
        return result.result() if result.done() else "pending"

    async def start_login(self, connection):
        require(platform.system() == "Darwin", "launch_requires_macos", 409)
        require(connection.get("auth_mode") == "subscription", "subscription_required", 409)
        identity = connection["id"]
        async with self.login_lock:
            require(self.status(identity) == "installed", "client_not_configured", 409)
            if self.login_state(identity) == "pending":
                return {"opened": True, "state": "pending"}
            client = "codex" if connection["client"].startswith("codex") else "claude"
            path = self.login_executable(client)
            require(path is not None, "client_not_installed", 404)
            args = ["login"] if client == "codex" else ["auth", "login", "--claudeai"]
            try:
                process = await asyncio.create_subprocess_exec(
                    path, *args, cwd=self.home, env=login_environment(),
                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    start_new_session=True,
                )
            except OSError:
                raise GatewayError("login_start_failed", 503) from None
            self.logins[identity] = (process, asyncio.create_task(login_result(process)))
            return {"opened": True, "state": "pending"}

    async def stop_login(self, identity):
        async with self.login_lock:
            attempt = self.logins.pop(identity, None)
            if attempt is not None:
                process, result = attempt
                kill_login(process)
                await result

    async def close_logins(self):
        for identity in list(self.logins):
            await self.stop_login(identity)

    def account_status(self, connection):
        require(connection.get("auth_mode") == "subscription", "subscription_required", 409)
        client = "codex" if connection["client"].startswith("codex") else "claude"
        path = self.login_executable(client)
        require(path is not None, "client_not_installed", 404)
        require(platform.system() == "Darwin", "account_check_requires_macos", 409)
        command = (
            [path, "login", "status"] if client == "codex" else [path, "auth", "status", "--json"]
        )
        try:
            process = subprocess.run(
                ["/usr/bin/sandbox-exec", "-p", "(version 1) (allow default) (deny network*)"]
                + command,
                capture_output=True,
                text=True,
                timeout=15,
                env=login_environment(),
                cwd=self.home,
            )
            if client == "codex":
                native = process.returncode == 0 and "Logged in using ChatGPT" in (
                    process.stdout + process.stderr
                )
            else:
                result = json.loads(process.stdout)
                native = result.get("loggedIn") is True and result.get("authMethod") == "claude.ai"
        except (OSError, ValueError, subprocess.TimeoutExpired):
            raise GatewayError("account_check_failed", 503) from None
        return {"native_login": native, "cloud_checked": False, "subscription_verified": False}

    def launch(self, connection, desktop=False):
        require(platform.system() == "Darwin", "launch_requires_macos", 409)
        client = connection["client"]
        if client in {"claude_desktop", "codex_desktop"} or desktop:
            found = self.desktop_path(client)
            require(found is not None, "client_not_installed", 404)
            if client in {"codex", "codex_desktop"}:
                require(self.status(connection["id"]) == "installed", "client_not_configured", 409)
                installation = self.state.get("installations", connection["id"])
                configured_at = installation.get("installed_at") or Path(installation["path"]).stat().st_mtime
                require(not codex_running_before(configured_at), "codex_restart_required", 409)
                selected = subprocess.run(
                    [
                        "/usr/bin/osascript",
                        "-e",
                        'POSIX path of (choose folder with prompt "Выберите локальный проект для Codex")',
                    ],
                    capture_output=True,
                    text=True,
                    timeout=180,
                    check=False,
                )
                if selected.returncode and "(-128)" in selected.stderr:
                    return {"opened": False}
                require(selected.returncode == 0, "project_selection_failed", 409)
                project = Path(selected.stdout.removesuffix("\n"))
                require(project.is_absolute() and project.is_dir(), "project_selection_failed", 409)
                url = "codex://threads/new?" + urlencode({"path": str(project)})
                command = ["/usr/bin/open", "-a", str(found), url]
            else:
                require(client == "claude_desktop", "invalid_client")
                command = ["/usr/bin/open", str(found)]
            subprocess.run(command, timeout=10, capture_output=True, check=True)
        else:
            require(client in {"codex", "claude", "opencode"}, "invalid_client")
            require(self.status(connection["id"]) == "installed", "client_not_configured", 409)
            path = executable(client)
            require(path is not None, "client_not_installed", 404)
            launcher = self.settings.runtime_dir / "launchers" / (connection["id"] + ".command")
            command = [
                "/usr/bin/env",
                "-u",
                "OPENAI_API_KEY",
                "-u",
                "ANTHROPIC_API_KEY",
                "-u",
                "ANTHROPIC_AUTH_TOKEN",
                "-u",
                "CODEX_API_KEY",
                "-u",
                "CLAUDE_CODE_OAUTH_TOKEN",
                path,
            ]
            content = (
                "#!/bin/zsh\ncd "
                + shlex.quote(str(self.home))
                + "\nexec "
                + shlex.join(command)
                + "\n"
            )
            atomic_write(launcher, content.encode(), 0o700)
            subprocess.run(
                ["/usr/bin/open", "-a", "Terminal", str(launcher.resolve())],
                timeout=10,
                capture_output=True,
                check=True,
            )
        return {"opened": True}
