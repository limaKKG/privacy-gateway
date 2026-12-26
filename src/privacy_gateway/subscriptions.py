import hashlib
import re

from .errors import require

UPSTREAMS = {
    "openai": "https://chatgpt.com/backend-api/codex",
    "anthropic": "https://api.anthropic.com/v1",
}


def headers(request, provider):
    bearer = request.headers.get("authorization", "")
    require(
        re.fullmatch(r"Bearer [A-Za-z0-9._~+/=-]{20,16384}", bearer),
        "native_login_required",
        401,
    )
    require(not request.headers.get("x-api-key"), "subscription_api_key_conflict", 403)
    output = {"authorization": bearer}
    if provider == "openai":
        require(not bearer[7:].startswith(("sk-", "lpg_")), "native_login_required", 401)
        account = request.headers.get("chatgpt-account-id", "")
        require(re.fullmatch(r"[A-Za-z0-9_-]{8,128}", account), "native_account_required", 401)
        output["chatgpt-account-id"] = account
        attestation = request.headers.get("x-oai-attestation")
        if attestation:
            require(
                len(attestation) <= 32768 and re.fullmatch(r"[\x20-\x7e]+", attestation),
                "invalid_attestation_header",
            )
            output["x-oai-attestation"] = attestation
        for name in ("originator", "version", "openai-beta", "x-codex-beta-features"):
            value = request.headers.get(name)
            if value:
                require(
                    len(value) <= 512 and re.fullmatch(r"[A-Za-z0-9._=,; /-]+", value),
                    "invalid_client_header",
                )
                output[name] = value
    else:
        token = bearer[7:]
        require(
            not token.startswith("lpg_")
            and (not token.startswith("sk-") or token.startswith("sk-ant-oat")),
            "native_login_required",
            401,
        )
        version = request.headers.get("anthropic-version", "")
        require(re.fullmatch(r"\d{4}-\d{2}-\d{2}", version), "invalid_api_version")
        beta = request.headers.get("anthropic-beta", "")
        require(
            len(beta) <= 2048 and re.fullmatch(r"[a-z0-9-]+(?:, ?[a-z0-9-]+)*", beta),
            "invalid_beta_header",
        )
        require(
            any(part.strip().startswith("oauth-") for part in beta.split(",")),
            "native_login_required",
            401,
        )
        output.update({"anthropic-version": version, "anthropic-beta": beta})
    return output


def turn_request(request, session, branch=""):
    value = request.headers.get("x-codex-turn-state")
    if not value:
        return {}
    require(
        len(value) <= 4096
        and ("openai-header" + branch, hashlib.sha256(value.encode()).hexdigest()) in session.opaque,
        "unknown_routing_state",
        422,
    )
    return {"x-codex-turn-state": value}


def turn_response(response, session, branch=""):
    value = response.headers.get("x-codex-turn-state")
    if not value:
        return {}
    require(
        len(value) <= 4096 and re.fullmatch(r"[\x20-\x7e]+", value), "invalid_routing_state", 502
    )
    session.remember("openai-header" + branch, hashlib.sha256(value.encode()).hexdigest())
    return {"x-codex-turn-state": value}


def response_headers(response):
    result = {}
    for name, value in response.headers.items():
        if name == "retry-after" and re.fullmatch(r"[0-9]{1,8}", value):
            result[name] = value
        elif name == "x-should-retry" and value in {"true", "false"}:
            result[name] = value
        elif name.startswith(
            ("anthropic-ratelimit-unified-", "x-codex-primary-", "x-codex-secondary-")
        ):
            if (
                len(name) <= 128
                and len(value) <= 256
                and re.fullmatch(r"[A-Za-z0-9._:/ -]+", value)
            ):
                result[name] = value
    return result


def upstream_error(status):
    kind = {401: "authentication_error", 403: "permission_error", 429: "rate_limit_error"}.get(
        status, "api_error"
    )
    return {
        "type": "error",
        "error": {
            "type": kind,
            "code": "upstream_http_" + str(status),
            "message": "upstream_http_" + str(status),
        },
    }
