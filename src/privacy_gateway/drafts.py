import secrets
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

from .address_access import AddressChoice
from .errors import GatewayError, require
from .vault import TOKEN, Vault

TARGETS = {"chat": "claude.ai", "code": "code", "cowork": "cowork"}
LINK_LIMIT = 12_000
DRAFT_TTL = 3600
MAX_DRAFTS = 16
TEXT_LIMIT = 100_000
RESTORED_LIMIT = 500_000


def validate_text(text, limit):
    require(isinstance(text, str) and bool(text.strip()), "draft_text_required", 422)
    require(len(text) <= limit, "text_limit", 413)
    require("\0" not in text, "invalid_draft_text", 422)
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        raise GatewayError("invalid_draft_text", 422) from None


@dataclass
class Draft:
    identity: str
    vault: Vault
    masked: str
    replacements: int
    created: float
    deadline: float
    revision: int = 0
    opening: bool = False
    location: AddressChoice | None = None

    def metadata(self):
        return {
            "id": self.identity,
            "revision": self.revision,
            "created_at": self.created,
            "expires_at": self.created + DRAFT_TTL,
        }

    def can_open(self):
        return len(self.masked.encode("utf-16-le")) <= 2 * LINK_LIMIT

    def review(self):
        return {
            **self.metadata(),
            "masked": self.masked,
            "replacements": self.replacements,
            "fits_link": self.can_open(),
            "may_share_address": self.location is not None,
        }

    def url(self, target, address_token=None, literals=()):
        require(isinstance(target, str) and target in TARGETS, "invalid_draft_target", 422)
        text = self.masked
        if address_token is not None:
            require(self.location is not None, "invalid_address_choice", 422)
            text = self.location.reveal(text, address_token, literals)
        require(len(text.encode("utf-16-le")) <= 2 * LINK_LIMIT, "draft_link_limit", 413)
        return f"claude://{TARGETS[target]}/new?q={quote(text, safe='')}"

    def check_revision(self, revision):
        require(type(revision) is int and revision == self.revision, "draft_changed", 409)

    def hide_selection(self, start, end):
        require(not self.opening, "draft_opening", 409)
        require(
            type(start) is int
            and type(end) is int
            and 0 <= start < end <= len(self.masked)
            and end - start <= 2048,
            "draft_selection_required",
            422,
        )
        value = self.masked[start:end]
        require(bool(value.strip()), "draft_selection_required", 422)
        parts = []
        cursor = 0
        for match in TOKEN.finditer(self.masked):
            require(end <= match.start() or start >= match.end(), "draft_select_plain_text", 422)
            parts.extend((self.masked[cursor : match.start()], match.group()))
            cursor = match.end()
        parts.append(self.masked[cursor:])
        count = sum(part.count(value) for part in parts[::2])
        label = "PRIVATE_TERM"
        token_length = len(f"__LP_{label}_") + 24 + 2
        require(
            len(self.masked) + count * (token_length - len(value)) <= RESTORED_LIMIT,
            "draft_edit_limit",
            413,
        )
        token = self.vault.bind(value, label)
        parts[::2] = [part.replace(value, token) for part in parts[::2]]
        self.masked = "".join(parts)
        self.replacements += count
        self.revision += 1
        return self.review()

    def restore(self, text):
        validate_text(text, TEXT_LIMIT)
        length = len(text)
        restored = 0
        unresolved = 0
        protected = 0
        for match in TOKEN.finditer(text):
            binding = self.vault.bindings.get(match.group())
            if binding is None:
                unresolved += 1
            elif binding.label == "SECRET":
                protected += 1
            else:
                length += len(binding.original) - len(match.group())
                require(length <= RESTORED_LIMIT, "draft_restore_limit", 413)
                restored += 1
        return {
            "text": self.vault.restore(text),
            "restored": restored,
            "unresolved": unresolved,
            "protected": protected,
        }


class DesktopDrafts:
    def __init__(self):
        self.records = {}

    def delete(self, identity):
        draft = self.records.get(identity)
        if draft:
            require(not draft.opening, "draft_opening", 409)
            del self.records[identity]
            draft.vault.wipe()
            draft.masked = ""
            draft.location = None

    def prune(self):
        now = time.monotonic()
        for draft in list(self.records.values()):
            if not draft.opening and draft.deadline <= now:
                self.delete(draft.identity)

    def clear(self):
        for identity in list(self.records):
            self.delete(identity)

    def get(self, identity):
        self.prune()
        draft = self.records.get(identity)
        require(draft is not None, "draft_expired", 404)
        return draft

    def ensure_capacity(self):
        self.prune()
        require(len(self.records) < MAX_DRAFTS, "draft_capacity", 429)

    def add(self, vault, masked, count, location=None):
        self.ensure_capacity()
        identity = secrets.token_urlsafe(24)
        draft = Draft(identity, vault, masked, count, time.time(), time.monotonic() + DRAFT_TTL)
        draft.location = location
        self.records[identity] = draft
        return draft


def open_claude(url):
    require(sys.platform == "darwin", "draft_desktop_unavailable", 409)
    package = Path(__file__).resolve().parent
    runtime = Path(sys.prefix)
    if runtime.parent.name == "Resources" and runtime.parent.parent.name == "Contents":
        helper = runtime.parent.parent / "Helpers/OpenClaudeDraft"
        require(helper.is_file(), "draft_desktop_unavailable", 409)
        command = [str(helper)]
    else:
        command = ["/usr/bin/swift", str(package / "native/OpenClaudeDraft.swift")]
    try:
        result = subprocess.run(
            command,
            input=url.encode("ascii"),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=35,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        raise GatewayError("draft_launch_failed", 503) from None
    if result.returncode == 3:
        raise GatewayError("client_not_installed", 409)
    if result.returncode == 4:
        raise GatewayError("draft_unverified_app", 409)
    require(result.returncode == 0, "draft_launch_failed", 503)
