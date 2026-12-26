import hmac
import json
import secrets
import sys
from contextlib import contextmanager
from http.client import HTTPConnection, HTTPException

from .config import Settings
from .drafts import TEXT_LIMIT, validate_text
from .errors import GatewayError, require


def gateway_proof(token, nonce):
    return hmac.digest(
        token.encode(), ("local-privacy-desktop-v1/" + nonce).encode(), "sha256"
    ).hex()


@contextmanager
def desktop_connection(settings, token, timeout):
    # Prove possession of the local token before sending credentials or selected text.
    # Use the same socket for the POST and disallow transparent reconnects or redirects.
    nonce = secrets.token_hex(32)
    connection = HTTPConnection(settings.host, settings.port, timeout=timeout)
    try:
        connection.request("GET", "/health", headers={"X-Privacy-Challenge": nonce})
        response = connection.getresponse()
        proof = response.getheader("X-Privacy-Proof", "")
        require(
            response.status == 200
            and hmac.compare_digest(proof.encode(), gateway_proof(token, nonce).encode()),
            "gateway_identity_unverified",
            503,
        )
        require(
            len(response.read(1025)) <= 1024 and connection.sock is not None,
            "gateway_identity_unverified",
            503,
        )
        connection.auto_open = False
        yield connection
    finally:
        connection.close()


def mask_selection(settings, text):
    validate_text(text, min(TEXT_LIMIT, settings.max_text_chars))
    token = (settings.runtime_dir / "admin-token").read_text().strip()
    require(bool(token), "gateway_unavailable", 503)
    with desktop_connection(settings, token, timeout=50) as connection:
        connection.request(
            "POST",
            "/api/selection",
            body=json.dumps({"text": text}, ensure_ascii=False).encode(),
            headers={"Content-Type": "application/json", "X-Gateway-Token": token},
        )
        response = connection.getresponse()
        limit = 2_097_152
        raw = response.read(limit + 1)
        require(len(raw) <= limit, "selection_response_limit", 413)
        require(response.status == 200, "selection_check_failed", 503)
        masked = json.loads(raw)["masked"]
        require(isinstance(masked, str) and bool(masked), "selection_check_failed", 503)
        return masked


def main():
    from .desktop import data_directory

    try:
        raw = sys.stdin.buffer.read(TEXT_LIMIT * 4 + 1)
        require(len(raw) <= TEXT_LIMIT * 4, "text_limit", 413)
        settings = Settings.from_file(data_directory() / "settings.json")
        masked = mask_selection(settings, raw.decode("utf-8"))
        sys.stdout.buffer.write(masked.encode("utf-8"))
    except (GatewayError, OSError, HTTPException, TypeError, KeyError, ValueError):
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
