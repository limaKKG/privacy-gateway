import hashlib
import hmac
import re
import secrets
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from email import policy
from email.message import Message
from email.parser import BytesHeaderParser

from .attachments import MAX_BYTES, format_for
from .errors import require

TTL = 3600


def multipart(content_type, raw, provider):
    header = Message()
    header["Content-Type"] = content_type
    boundary = header.get_boundary()
    require(
        header.get_content_type() == "multipart/form-data"
        and boundary
        and re.fullmatch(r"[0-9A-Za-z'()+_,./:=? -]{1,70}", boundary),
        "multipart_required",
        415,
    )
    delimiter = rb"(?:\A|\r\n)--" + re.escape(boundary.encode()) + rb"(--)?(?:\r\n|\Z)"
    markers = []
    for marker in re.finditer(delimiter, raw):
        markers.append(marker)
        require(len(markers) <= 3, "invalid_multipart", 422)
    require(
        len(markers) >= 2
        and markers[0].start() == 0
        and markers[-1].end() == len(raw)
        and markers[-1][1]
        and not any(m[1] for m in markers[:-1]),
        "invalid_multipart",
        422,
    )
    result = {}
    for first, last in zip(markers, markers[1:]):
        start, end = first.end(), last.start()
        split = raw.find(b"\r\n\r\n", start, min(start + 8192, end))
        require(split > start, "invalid_multipart", 422)
        part = BytesHeaderParser(policy=policy.default).parsebytes(raw[start:split] + b"\r\n\r\n")
        names = [k.lower() for k in part.keys()]
        require(
            not part.defects
            and len(names) == len(set(names))
            and set(names) <= {"content-disposition", "content-type"}
            and part.get_content_disposition() == "form-data",
            "invalid_multipart",
            422,
        )
        name = part.get_param("name", header="content-disposition")
        require(name in {"purpose", "file"} and name not in result, "invalid_multipart", 422)
        value = bytes(raw[split + 4 : end])
        if name == "file":
            filename = part.get_filename() or ""
            mime = part.get_content_type() if "content-type" in names else ""
            require(0 < len(value) <= MAX_BYTES, "attachment_limit", 413)
            result[name] = (value, filename, mime, format_for(mime, filename))
        else:
            require(
                provider == "openai" and value in {b"user_data", b"vision"},
                "unsupported_file_purpose",
                422,
            )
            result[name] = value.decode()
    require("file" in result, "invalid_multipart", 422)
    require(provider != "openai" or "purpose" in result, "unsupported_file_purpose", 422)
    return result["file"], result.get("purpose", "")


@dataclass
class Upload:
    owner: tuple
    scope: str
    kind: str
    text: str
    expires: float
    info: dict


class LocalUploads:
    def __init__(self):
        self.items = {}
        self.lock = threading.Lock()
        self.salt = secrets.token_bytes(32)

    def owner(self, connection, provider, authorization):
        account = hmac.new(self.salt, authorization.encode(), hashlib.sha256).digest()
        return connection, provider, account

    def put(self, owner, scope, kind, text, filename, mime, size, purpose):
        with self.lock:
            self._prune()
            require(len(self.items) < 48, "upload_capacity", 429)
            now = int(time.time())
            if owner[1] == "openai":
                identity = "file-lpg-" + secrets.token_urlsafe(24)
                info = {
                    "id": identity,
                    "object": "file",
                    "bytes": size,
                    "created_at": now,
                    "expires_at": now + TTL,
                    "filename": filename,
                    "purpose": purpose,
                }
            else:
                identity = "file_lpg_" + secrets.token_hex(24)
                info = {
                    "id": identity,
                    "type": "file",
                    "mime_type": mime or "application/octet-stream",
                    "size_bytes": size,
                    "filename": filename,
                    "downloadable": False,
                    "created_at": datetime.fromtimestamp(now, timezone.utc).strftime(
                        "%Y-%m-%dT%H:%M:%SZ"
                    ),
                }
            self.items[identity] = Upload(owner, scope, kind, text, time.monotonic() + TTL, info)
            return info

    def get(self, identity, owner, scope, delete=False):
        require(isinstance(identity, str) and len(identity) <= 128, "local_file_not_found", 404)
        with self.lock:
            self._prune()
            item = self.items.get(identity)
            require(
                item and item.owner == owner and (not item.scope or item.scope == scope),
                "local_file_not_found",
                404,
            )
            if delete:
                del self.items[identity]
            return item

    def _prune(self):
        now = time.monotonic()
        for key in [k for k, item in self.items.items() if item.expires <= now]:
            del self.items[key]

    def prune(self):
        with self.lock:
            self._prune()

    def clear(self, connection=None):
        with self.lock:
            if connection is None:
                self.items.clear()
            else:
                for key in [k for k, item in self.items.items() if item.owner[0] == connection]:
                    del self.items[key]
