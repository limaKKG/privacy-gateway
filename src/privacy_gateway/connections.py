import hashlib
import json
import re
import secrets
import time

from .errors import require
from .vault import Binding, Session, Vault

CLIENTS = {"api", "codex", "codex_desktop", "claude", "claude_desktop", "opencode"}
MODEL_ID = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._:/-]{0,127}$")
THREAD_ID = re.compile(r"[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}")


def client_models(record):
    return record["model"] == "auto" or record.get("client_models", False)


def codex_branch(request, record):
    if not record or record["client"] not in {"codex", "codex_desktop"}:
        return None
    headers = request.headers
    if headers.get("x-privacy-session"):
        return None
    root, thread = headers.get("session-id", ""), headers.get("thread-id", "")
    parent = headers.get("x-codex-parent-thread-id", "")
    if not parent and (root != thread or not THREAD_ID.fullmatch(root)):
        return None
    require(THREAD_ID.fullmatch(root) and THREAD_ID.fullmatch(thread), "invalid_agent_scope", 422)
    if parent:
        require(THREAD_ID.fullmatch(parent) and thread not in {parent, root}, "invalid_agent_scope", 422)
    return root, thread, parent


class Connections:
    def __init__(self, state, store, settings):
        self.state = state
        self.store = store
        self.settings = settings
        self.last_seen = {}
        self.last_reply = {}
        self.route_checks = {}

    def create(self, value):
        require(value.get("client") != "chatgpt_chat", "native_chat_unavailable", 422)
        require(value.get("client") in CLIENTS, "invalid_client")
        require(value.get("provider") in {"openai", "anthropic"}, "invalid_provider")
        if value["client"] in {"codex", "codex_desktop"}:
            require(value["provider"] == "openai", "client_provider_mismatch")
        if value["client"] in {"claude", "claude_desktop"}:
            require(value["provider"] == "anthropic", "client_provider_mismatch")
        auth_mode = value.get("auth_mode", "api_key")
        require(auth_mode in {"api_key", "subscription"}, "invalid_auth_mode")
        require(
            auth_mode != "subscription" or value["client"] in {"codex", "codex_desktop", "claude"},
            "subscription_client_unsupported",
        )
        model = value.get("model") or ("auto" if auth_mode == "subscription" else "")
        require(value.get("profile", "contacts") in {"contacts", "project"}, "invalid_profile")
        require(
            isinstance(value.get("name"), str) and 0 < len(value["name"].strip()) <= 80,
            "invalid_name",
        )
        require(
            isinstance(model, str)
            and MODEL_ID.fullmatch(model)
            and (model != "auto" or auth_mode == "subscription"),
            "invalid_model",
        )
        require(len(self.state.get("connections")) < 64, "connection_limit", 429)
        identity = secrets.token_hex(8)
        record = {
            "id": identity,
            "name": value["name"].strip(),
            "client": value["client"],
            "provider": value["provider"],
            "profile": value.get("profile", "contacts"),
            "model": model,
            "client_models": value["client"] in {"codex", "codex_desktop"},
            "auth_mode": auth_mode,
            "token": "lpg_" + secrets.token_urlsafe(32),
            "created_at": int(time.time()),
        }
        self.state.set("connections", identity, record)
        return record

    def list(self):
        return [
            {k: v for k, v in record.items() if k != "token"}
            | {
                "last_seen": self.last_seen.get(record["id"]),
                "last_reply": self.last_reply.get(record["id"]),
                "route_check": (
                    {"id": check.code, "received_at": check.received_at}
                    if (check := self.route_checks.get(record["id"])) else None
                ),
            }
            for record in self.state.get("connections").values()
        ]

    def get(self, identity):
        record = self.state.get("connections", identity)
        require(record is not None, "connection_not_found", 404)
        return record

    def authenticate(self, token, provider=None):
        require(isinstance(token, str) and len(token) <= 256, "invalid_session", 401)
        for record in self.state.get("connections").values():
            if secrets.compare_digest(token, record["token"]):
                require(
                    provider is None or record["provider"] == provider, "provider_not_allowed", 403
                )
                self.last_seen[record["id"]] = int(time.time())
                return record
        require(False, "invalid_session", 401)

    def scope(self, request, payload, only_explicit=False, root=None):
        value = root or request.headers.get("x-privacy-session") or request.headers.get("session_id")
        value = (
            value
            or request.headers.get("thread-id")
            or request.headers.get("session-id")
            or request.headers.get("x-codex-session-id")
            or request.headers.get("x-opencode-session-id")
            or request.headers.get("x-claude-code-session-id")
        )
        user_id = (
            payload.get("metadata", {}).get("user_id")
            if isinstance(payload.get("metadata", {}), dict)
            else None
        )
        if not value and isinstance(user_id, str):
            try:
                parsed = json.loads(user_id)
                if isinstance(parsed, dict):
                    value = parsed.get("session_id")
            except ValueError:
                match = re.search(r"_session_([a-zA-Z0-9-]{16,80})$", user_id)
                if match:
                    value = match.group(1)
        require(
            value is None or (isinstance(value, str) and len(value) <= 256), "invalid_session_scope"
        )
        if only_explicit and not value:
            return ""
        account = request.headers.get("chatgpt-account-id", "")
        scope = (account + ":" if account else "") + (value or "connection")
        return hashlib.sha256(scope.encode()).hexdigest()[:32]

    def branch_session(self, record, scope, branch):
        if branch and branch[2]:
            identity = record["id"] + ":" + scope
            require(
                identity in self.store.sessions or self.state.get("sessions", identity),
                "unknown_agent_parent",
                422,
            )
        session = self.session(record, scope)
        if branch:
            _, thread, parent = branch
            require(not parent or ("codex-thread", parent) in session.opaque, "unknown_agent_parent", 422)
            session.remember("codex-thread", thread)
        return session

    def session(self, record, scope):
        identity = record["id"] + ":" + scope
        self.store.prune()
        if identity in self.store.sessions:
            return self.store.get(identity)
        require(len(self.store.sessions) < self.settings.max_sessions, "session_limit", 429)
        vault = Vault(self.settings.max_bindings, self.settings.max_binding_chars)
        session = Session(identity, record["profile"], vault)
        saved = self.state.get("sessions", identity)
        if saved and time.time() - saved["saved_at"] <= self.settings.session_ttl:
            for token, item in saved["bindings"].items():
                binding = Binding(item["original"], item["label"], item.get("source", "known"))
                vault.bindings[token] = binding
                if binding.original not in vault.reverse or binding.label == "SECRET":
                    vault.reverse[binding.original] = token
                vault.chars += len(binding.original)
            for binding in vault.bindings.values():
                if vault.bindings[vault.reverse[binding.original]].label == "SECRET":
                    binding.label = "SECRET"
            session.opaque = {tuple(item) for item in saved["opaque"]}
        self.store.sessions[identity] = session
        return session

    def save_session(self, session):
        if ":" not in session.token or not self.settings.persist_sessions:
            return
        self.state.set(
            "sessions",
            session.token,
            {
                "saved_at": time.time(),
                "bindings": {
                    k: {"original": v.original, "label": v.label, "source": v.source}
                    for k, v in session.vault.bindings.items()
                },
                "opaque": sorted(session.opaque),
            },
        )

    def prune(self):
        for identity, record in self.state.get("sessions").items():
            if time.time() - record["saved_at"] > self.settings.session_ttl:
                self.state.set("sessions", identity, None)

    def delete(self, identity):
        self.get(identity)
        require(not self.state.get("installations", identity), "disconnect_client_first", 409)
        active = [s for key, s in self.store.sessions.items() if key.startswith(identity + ":")]
        require(not any(s.active for s in active), "session_busy", 409)
        for session in active:
            session.vault.wipe()
            del self.store.sessions[session.token]
        for key in self.state.get("sessions"):
            if key.startswith(identity + ":"):
                self.state.set("sessions", key, None)
        self.state.set("connections", identity, None)
        self.last_seen.pop(identity, None)
        self.last_reply.pop(identity, None)
        self.route_checks.pop(identity, None)
