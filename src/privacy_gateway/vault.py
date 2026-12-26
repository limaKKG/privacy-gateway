import asyncio
import re
import secrets
import time
from dataclasses import dataclass, field

from .detection import RuleDetector, Span, merge_spans
from .errors import require
from .personal import PersonalPolicy

TOKEN = re.compile(r"__LP_[A-Z_]+_[0-9a-f]{24}__")


@dataclass
class Binding:
    original: str
    label: str
    source: str = "known"

    def pattern(self):
        escaped = re.escape(self.original)
        if self.source == "model":
            if self.original[0].isalnum():
                escaped = r"(?<!\w)" + escaped
            if self.original[-1].isalnum():
                escaped += r"(?!\w)"
        return re.compile(escaped)

    @property
    def contextual_number(self):
        return self.label in {"BODY_HEIGHT", "BODY_WEIGHT"} and bool(
            re.fullmatch(r"[+-]?\d+(?:[.,]\d+)?", self.original)
        )


@dataclass
class Vault:
    max_bindings: int = 4096
    max_chars: int = 1_000_000
    bindings: dict[str, Binding] = field(default_factory=dict)
    reverse: dict[str, str] = field(default_factory=dict)
    chars: int = 0

    def bind(self, value, label, source="known"):
        existing = self.reverse.get(value)
        if existing and (label != "SECRET" or self.bindings[existing].label == "SECRET"):
            if source != "model":
                self.bindings[existing].source = source
            return existing
        if existing:
            for binding in self.bindings.values():
                if binding.original == value:
                    binding.label = "SECRET"
                    binding.source = source
        require(
            len(self.bindings) < self.max_bindings and self.chars + len(value) <= self.max_chars,
            "vault_limit",
            413,
        )
        token = f"__LP_{label}_{secrets.token_hex(12)}__"
        while token in self.bindings:
            token = f"__LP_{label}_{secrets.token_hex(12)}__"
        self.bindings[token] = Binding(value, label, source)
        self.reverse[value] = token
        self.chars += len(value)
        return token

    def restore(self, text, allowed=True):
        def replace(match):
            binding = self.bindings.get(match.group())
            if allowed and binding and binding.label != "SECRET":
                return binding.original
            return match.group()

        return TOKEN.sub(replace, text)

    def wipe(self):
        self.bindings.clear()
        self.reverse.clear()
        self.chars = 0


class Masker:
    def __init__(
        self, engine, vault, profile="contacts", max_chars=100_000, policy=None, private_literals=()
    ):
        self.engine = engine
        self.policy = policy or PersonalPolicy()
        self.private_literals = tuple(private_literals) or tuple(
            getattr(engine, "private_literals", ())
        )
        self.rules = RuleDetector()
        self.vault = vault
        self.profile = profile
        self.max_chars = max_chars
        self.total_chars = 0
        self.count = 0
        self.cache = {}
        self.originals = set()
        self.deadline = time.monotonic() + 120

    def text(self, text, definition=False):
        require(isinstance(text, str), "expected_text")
        require(time.monotonic() < self.deadline, "analysis_timeout", 503)
        self.total_chars += len(text)
        require(self.total_chars <= self.max_chars, "text_limit", 413)
        if text in self.cache:
            return self.cache[text]
        detect = (
            getattr(self.engine, "definition", self.engine.detect)
            if definition
            else self.engine.detect
        )
        spans = list(detect(text, self.profile)) + self.policy.spans(text)
        for binding in self.vault.bindings.values():
            if binding.contextual_number:
                continue
            spans.extend(
                Span(m.start(), m.end(), binding.label, source=binding.source)
                for m in binding.pattern().finditer(text)
            )
        tokens = list(TOKEN.finditer(text))
        for token in tokens:
            require(token.group() in self.vault.bindings, "unknown_placeholder", 422)
        spans = [
            span
            for span in spans
            if not any(m.start() <= span.start and span.end <= m.end() for m in tokens)
        ]
        spans = merge_spans(spans, len(text))
        out = text
        for span in reversed(spans):
            original = text[span.start : span.end]
            token = self.vault.bind(original, span.label, span.source)
            if not self.vault.bindings[token].contextual_number:
                self.originals.add(original)
            out = out[: span.start] + token + out[span.end :]
            self.count += 1
        self.cache[text] = out
        return out

    def field(self, value, label):
        require(
            isinstance(value, str)
            or label in {"BODY_HEIGHT", "BODY_WEIGHT"}
            and type(value) in {float, int},
            "sensitive_numeric_field",
            422,
        )
        text = str(value)
        self.total_chars += len(text)
        require(self.total_chars <= self.max_chars, "text_limit", 413)
        prefix = ""
        if label == "SECRET":
            scheme = re.match(r"(?i)^(Bearer|Basic|Token)([ \t]+)(.+)$", text)
            if scheme:
                prefix, text = text[: scheme.start(3)], scheme.group(3)
        if TOKEN.fullmatch(text):
            require(text in self.vault.bindings, "unknown_placeholder", 422)
            binding = self.vault.bindings[text]
            if label == "SECRET" and binding.label != label:
                return prefix + self.vault.bind(binding.original, label)
            return prefix + text
        require(not TOKEN.search(text), "mixed_sensitive_placeholder", 422)
        token = self.vault.bind(text, label)
        if not self.vault.bindings[token].contextual_number:
            self.originals.add(text)
        self.count += 1
        return prefix + token

    def nearby(self, original, masked):
        if not self.policy.suggests_area(original):
            return masked
        area = self.policy.nearby_area
        private = (
            set(self.private_literals)
            | self.originals
            | {b.original for b in self.vault.bindings.values() if not b.contextual_number}
        )
        if not area or any(v.casefold() in area.casefold() for v in private):
            if "__LP_ADDRESS_" in masked or re.search(
                r"(?i)\b(?:мой адрес|my address)\b", original
            ):
                return (
                    masked
                    + "\n\nТочный адрес скрыт. Для поиска поблизости запроси город, район или станцию метро."
                )
            return masked
        return masked + "\n\nРайон поиска / Search area: " + area

    def structural(self, text, *, protocol_literal=None):
        require(isinstance(text, str), "invalid_structure")
        if text == protocol_literal or re.fullmatch(r"[a-zA-Z0-9_.$:/-]{1,192}", text):
            sensitive = self.rules.predict(text, self.profile) or self.policy.spans(text)
            require(
                not sensitive
                and "__LP_" not in text
                and not any(lit in text for lit in self.private_literals),
                "sensitive_structure",
                422,
            )
            return text
        masked = self.text(text)
        require(masked == text and "__LP_" not in text, "sensitive_structure", 422)
        return text


@dataclass
class Session:
    token: str
    profile: str
    vault: Vault
    created: float = field(default_factory=time.monotonic)
    touched: float = field(default_factory=time.monotonic)
    active: bool = False
    revoked: bool = False
    opaque: set[tuple[str, str]] = field(default_factory=set)
    branches: set[str] = field(default_factory=set)
    preparation: asyncio.Lock = field(default_factory=asyncio.Lock)

    def remember(self, kind, digest):
        entry = (kind, digest)
        require(entry in self.opaque or len(self.opaque) < 2048, "opaque_state_limit", 413)
        self.opaque.add(entry)


class SessionStore:
    def __init__(self, settings):
        self.settings = settings
        self.sessions = {}

    def prune(self):
        now = time.monotonic()
        for key, session in list(self.sessions.items()):
            if not session.active and now - session.touched > self.settings.session_ttl:
                session.vault.wipe()
                del self.sessions[key]

    def create(self, profile="contacts"):
        require(profile in {"contacts", "project"}, "invalid_profile")
        self.prune()
        require(len(self.sessions) < self.settings.max_sessions, "session_limit", 429)
        token = "pg_" + secrets.token_urlsafe(32)
        session = Session(
            token, profile, Vault(self.settings.max_bindings, self.settings.max_binding_chars)
        )
        self.sessions[token] = session
        return session

    def get(self, token):
        self.prune()
        session = self.sessions.get(token)
        require(session is not None and not session.revoked, "invalid_session", 401)
        session.touched = time.monotonic()
        return session

    def delete(self, token):
        session = self.get(token)
        require(not session.active, "session_busy", 409)
        session.revoked = True
        session.vault.wipe()
        del self.sessions[token]
