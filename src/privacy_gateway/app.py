import asyncio
import copy
import json
import re
import secrets
import time
from contextlib import asynccontextmanager, suppress
from dataclasses import replace
from pathlib import Path

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

from . import __version__, route_check, subscriptions
from .address_access import AddressChoice, AddressRequests
from .attachments import ATTACHMENT_MESSAGES, MAX_BYTES, extract
from .config import Settings
from .connections import MODEL_ID, Connections, client_models, codex_branch
from .detection import DetectionEngine
from .drafts import TEXT_LIMIT, DesktopDrafts, open_claude, validate_text
from .errors import GatewayError, require
from .integrations import Integrations
from .model_manager import ModelManager
from .personal import PersonalPolicy
from .protocols import RequestAdapter, ResponseAdapter, dump, shape, strict_json, strings
from .selection import gateway_proof
from .storage import MemoryState, RuntimeLock, SecureState
from .streaming import StreamTransformer, encode_event, sse_events
from .uploads import LocalUploads, multipart
from .vault import TOKEN, Masker, SessionStore, Vault
from .worker import DetectorWorker

UPSTREAMS = {"openai": "https://api.openai.com/v1", "anthropic": "https://api.anthropic.com/v1"}


def suggested_mmbert_path(model_path):
    path = Path(model_path).resolve().parent / "mmbert-small"
    if (path / "checkpoint-manifest.json").is_file() and (path / "model.safetensors").is_file():
        return str(path)
    return None


async def bounded_bytes(response, deadline):
    iterator = response.aiter_bytes().__aiter__()
    while True:
        remaining = deadline - time.monotonic()
        require(remaining > 0, "request_timeout", 504)
        try:
            async with asyncio.timeout(remaining):
                chunk = await anext(iterator)
        except StopAsyncIteration:
            return
        except TimeoutError:
            raise GatewayError("request_timeout", 504) from None
        yield chunk


def error_response(error):
    return JSONResponse(
        {
            "type": "error",
            "error": {
                "type": "gateway_error",
                "code": error.code,
                "message": ATTACHMENT_MESSAGES.get(error.code, error.code),
            },
        },
        status_code=error.status,
    )


class LocalSecurity:
    def __init__(self, app, settings):
        self.app = app
        self.settings = settings

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        headers = dict(scope["headers"])
        hosts = {
            f"127.0.0.1:{self.settings.port}",
            f"localhost:{self.settings.port}",
            f"[::1]:{self.settings.port}",
        }
        host = headers.get(b"host", b"").decode("latin1")
        origin = headers.get(b"origin", b"").decode("latin1")
        if host not in hosts or (origin and origin not in {"http://" + h for h in hosts}):
            return await error_response(GatewayError("local_origin_required", 403))(
                scope, receive, send
            )

        response_started = False

        async def safe_send(message):
            nonlocal response_started
            if message["type"] == "http.response.start":
                response_started = True
                message["headers"] = list(message.get("headers", [])) + [
                    (b"cache-control", b"no-store"),
                    (b"x-content-type-options", b"nosniff"),
                    (b"referrer-policy", b"no-referrer"),
                    (
                        b"content-security-policy",
                        b"default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'; form-action 'self'",
                    ),
                ]
            await send(message)

        try:
            await self.app(scope, receive, safe_send)
        except Exception:
            if not response_started:
                await error_response(GatewayError("internal_error", 500))(scope, receive, safe_send)


def load_admin_token(runtime):
    runtime.mkdir(parents=True, exist_ok=True, mode=0o700)
    runtime.chmod(0o700)
    path = runtime / "admin-token"
    if path.exists():
        require(not path.is_symlink(), "invalid_token_file", 500)
        path.chmod(0o600)
        return path.read_text().strip()
    import os

    token = secrets.token_urlsafe(32)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w") as output:
        output.write(token)
    return token


def create_app(
    settings=None,
    engine=None,
    transport=None,
    admin_token=None,
    state=None,
    integration_home=None,
    *,
    background_model=False,
):
    settings = settings or Settings()
    store = SessionStore(settings)
    drafts = DesktopDrafts()
    uploads = LocalUploads()
    address_requests = AddressRequests()

    @asynccontextmanager
    async def initialize(app):
        nonlocal state
        app.state.admin_token = admin_token or load_admin_token(settings.runtime_dir)
        state = state or (
            MemoryState() if transport is not None else SecureState(settings.runtime_dir)
        )
        app.state.secure = state
        app.state.personal = PersonalPolicy.parse(
            state.get("preferences", "personal_policy", PersonalPolicy().values())
        )
        app.state.connections = Connections(state, store, settings)
        app.state.integrations = Integrations(settings, state, integration_home)
        app.state.connections.prune()
        saved_model = state.get("preferences", "model")
        if saved_model and engine is None:
            saved_path = Path(saved_model["path"])
            configured = Path(settings.model_path)
            bundle = "*.app/Contents/Resources/models/gliner-pii"
            if background_model and configured.match(bundle):
                previous = Path(settings.runtime_dir).parent / "models/gliner-pii"
                use_configured = saved_path == previous or saved_path.match(bundle)
            else:
                use_configured = (
                    saved_path.match("Local Privacy.app/Contents/Resources/models/gliner-pii")
                    and not saved_path.exists()
                    and configured.is_dir()
                )
            if not use_configured:
                settings.model_path = saved_model["path"]
            settings.threshold = saved_model["threshold"]
        settings.private_literals = state.get(
            "preferences", "private_literals", settings.private_literals
        )
        app.state.models = ModelManager(app.state, settings)
        app.state.engine = engine
        if engine is None and settings.detector != "gliner":
            app.state.engine = DetectionEngine(None, settings.private_literals)
        elif engine is None and not background_model:
            await app.state.models.restore(saved_model)

        async def cleanup():
            while True:
                await asyncio.sleep(60)
                store.prune()
                drafts.prune()
                uploads.prune()
                app.state.connections.prune()

        cleanup_task = asyncio.create_task(cleanup())
        async with httpx.AsyncClient(
            transport=transport,
            trust_env=False,
            follow_redirects=False,
            timeout=httpx.Timeout(settings.request_timeout, connect=15),
            limits=httpx.Limits(max_connections=settings.queue_size, max_keepalive_connections=2),
        ) as client:
            app.state.client = client
            try:
                if app.state.engine is None:
                    app.state.models.start(saved_model)
                yield
            finally:
                cleanup_task.cancel()
                await app.state.models.close()
                await app.state.integrations.close_logins()
                try:
                    await cleanup_task
                except asyncio.CancelledError:
                    pass

    @asynccontextmanager
    async def lifespan(app):
        runtime_lock = (
            RuntimeLock(settings.runtime_dir)
            if transport is None or isinstance(state, SecureState)
            else None
        )
        try:
            async with initialize(app):
                yield
        finally:
            address_requests.dismiss()
            drafts.clear()
            uploads.clear()
            for session in store.sessions.values():
                session.vault.wipe()
                session.opaque.clear()
            if isinstance(app.state.engine, DetectorWorker):
                app.state.engine.stop()
            if runtime_lock:
                runtime_lock.close()

    app = FastAPI(
        title="Local Privacy Gateway",
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.add_middleware(LocalSecurity, settings=settings)
    app.state.store = store
    app.state.inflight = 0
    app.state.recent = []
    app.state.engine = engine
    app.state.maintenance = False
    app.state.started_at = time.monotonic()
    assets = Path(__file__).parent / "static"

    @app.exception_handler(GatewayError)
    async def gateway_error(_, exc):
        return error_response(exc)

    @app.exception_handler(Exception)
    async def unexpected_error(_, exc):
        return error_response(GatewayError("internal_error", 500))

    def provider_key(provider):
        saved = state.get("providers", provider)
        if saved is not None:
            return saved.get("key", "")
        return settings.openai_key if provider == "openai" else settings.anthropic_key

    def access_token(request):
        bearer = request.headers.get("authorization", "")
        return bearer[7:] if bearer.startswith("Bearer ") else request.headers.get("x-api-key", "")

    def admin(request):
        token = request.headers.get("x-gateway-token", "")
        require(
            bool(token) and secrets.compare_digest(token, app.state.admin_token),
            "unauthorized",
            401,
        )

    def complete_onboarding():
        if state.get("preferences", "onboarding_complete") is not True:
            state.set("preferences", "onboarding_complete", True)

    def remember_connection():
        with suppress(OSError, GatewayError):
            complete_onboarding()

    async def read_bytes(request, limit):
        require(not request.headers.get("content-encoding"), "compressed_body_unsupported", 415)
        raw = bytearray()
        async for chunk in request.stream():
            require(len(raw) + len(chunk) <= limit, "request_limit", 413)
            raw.extend(chunk)
        return raw

    async def body(request):
        require(
            request.headers.get("content-type", "").split(";")[0].strip() == "application/json",
            "json_required",
            415,
        )
        parsed = strict_json(await read_bytes(request, settings.max_body_bytes))
        require(isinstance(parsed, dict), "expected_object")
        return parsed

    @app.get("/")
    async def home():
        return FileResponse(assets / "index.html")

    @app.get("/assets/{name}")
    async def asset(name: str):
        require(name in {"app.js", "drafts.js", "style.css"}, "not_found", 404)
        return FileResponse(assets / name)

    @app.get("/health")
    async def health(request: Request):
        value = {
            "status": "maintenance" if app.state.maintenance else app.state.models.model_state,
            "version": __version__,
        }
        nonce = request.headers.get("x-privacy-challenge")
        if nonce is None:
            return value
        require(re.fullmatch("[0-9a-f]{64}", nonce), "invalid_challenge")
        return JSONResponse(value, headers={"x-privacy-proof": gateway_proof(app.state.admin_token, nonce)})

    @app.get("/api/status")
    async def status(request: Request):
        admin(request)
        store.prune()
        connections = app.state.connections.list()
        for item in connections:
            item["installation"] = app.state.integrations.status(item["id"])
            if item.get("auth_mode") == "subscription":
                item["login_state"] = app.state.integrations.login_state(item["id"])
        return {
            "detector": settings.detector,
            "active_model_id": app.state.models.active_id,
            "model": settings.model_path if settings.detector == "gliner" else None,
            "mmbert_path": getattr(app.state.engine, "options", {}).get("mmbert_path"),
            "mmbert_suggestion": suggested_mmbert_path(settings.model_path)
            if settings.detector == "gliner"
            else None,
            "threshold": settings.threshold,
            "device": settings.device,
            "sessions": len(store.sessions),
            "inflight": app.state.inflight,
            "address_requests": len(address_requests.list()),
            "providers": {
                provider: {
                    "configured": bool(provider_key(provider)),
                    "verified_at": state.get("providers", provider, {}).get("verified_at"),
                    "models": state.get("providers", provider, {}).get("models", []),
                }
                for provider in UPSTREAMS
            },
            "coverage": "model_text_and_local_attachment_text",
            "recent": app.state.recent[-20:],
            "connections": connections,
            "onboarding_complete": bool(connections)
            or state.get("preferences", "onboarding_complete") is True,
            "key_storage": state.backend,
            "maintenance": app.state.maintenance,
            "uptime_seconds": int(time.monotonic() - app.state.started_at),
            "base_url": settings.base_url,
            "model_state": app.state.models.model_state,
            "startup_error": app.state.models.startup_error,
            "private_literals_count": len(settings.private_literals),
        }

    @app.put("/api/onboarding")
    async def finish_onboarding(request: Request):
        admin(request)
        shape(await body(request), set())
        complete_onboarding()
        return {"onboarding_complete": True}

    @app.get("/api/models")
    async def model_list(request: Request):
        admin(request)
        return app.state.models.snapshot()

    @app.post("/api/models/retry")
    async def retry_model(request: Request):
        admin(request)
        shape(await body(request), set())
        require(app.state.models.startup_error, "model_busy", 409)
        app.state.models.start(state.get("preferences", "model"))
        return {"model_state": "loading"}

    @app.post("/api/models/{model_id}/{action}")
    async def model_action(model_id: str, action: str, request: Request):
        admin(request)
        value = await body(request)
        shape(value, {"activate": {"confirm"}, "install": {"source"}}.get(action, set()))
        if "source" in value:
            require(value["source"] in ("local", "remote"), "unsupported_model_source")
        return await app.state.models.perform(model_id, action, **value)

    @app.get("/api/integrations")
    async def integrations_inventory(request: Request):
        admin(request)
        return await asyncio.to_thread(app.state.integrations.inventory)

    @app.put("/api/providers/{provider}")
    async def provider_save(provider: str, request: Request):
        admin(request)
        require(provider in UPSTREAMS, "invalid_provider")
        value = await body(request)
        shape(value, {"key"}, {"key"})
        key = value["key"]
        require(
            isinstance(key, str) and 20 <= len(key) <= 512 and re.fullmatch(r"[!-~]+", key),
            "invalid_api_key",
        )
        state.set("providers", provider, {"key": key, "models": [], "verified_at": None})
        return {"saved": True, "verified": False}

    @app.delete("/api/providers/{provider}")
    async def provider_delete(provider: str, request: Request):
        admin(request)
        require(provider in UPSTREAMS, "invalid_provider")
        state.set("providers", provider, {"models": [], "verified_at": None})
        return {"deleted": True}

    @app.post("/api/providers/{provider}/check")
    async def provider_check(provider: str, request: Request):
        admin(request)
        app.state.models.require_ready()
        require(provider in UPSTREAMS, "invalid_provider")
        key = provider_key(provider)
        require(bool(key), "provider_not_configured", 503)
        headers = (
            {"authorization": "Bearer " + key}
            if provider == "openai"
            else {"x-api-key": key, "anthropic-version": "2023-06-01"}
        )
        try:
            async with app.state.client.stream(
                "GET", UPSTREAMS[provider] + "/models", headers=headers
            ) as response:
                require(response.status_code == 200, "provider_check_failed", 502)
                raw = bytearray()
                async for chunk in response.aiter_bytes():
                    raw.extend(chunk)
                    require(len(raw) <= 1_048_576, "response_limit", 502)
                value = strict_json(raw)
                models = sorted(
                    {
                        x["id"]
                        for x in value.get("data", [])
                        if isinstance(x, dict)
                        and isinstance(x.get("id"), str)
                        and MODEL_ID.fullmatch(x["id"])
                    }
                )
                require(bool(models), "empty_model_catalog", 502)
        except httpx.HTTPError:
            raise GatewayError("provider_unreachable", 502) from None
        state.set(
            "providers", provider, {"key": key, "models": models, "verified_at": int(time.time())}
        )
        return {"verified": True, "models": models, "generation_requests": 0}

    @app.post("/api/connections")
    async def connection_create(request: Request):
        admin(request)
        value = await body(request)
        shape(value, {"name", "client", "provider", "model", "profile", "auth_mode"})
        record = app.state.connections.create(value)
        remember_connection()
        return {k: v for k, v in record.items() if k != "token"}

    @app.get("/api/connections/{identity}/credentials")
    async def connection_credentials(identity: str, request: Request):
        admin(request)
        record = app.state.connections.get(identity)
        require(
            record.get("auth_mode", "api_key") == "api_key", "subscription_native_client_only", 409
        )
        return {
            "api_key": record["token"],
            "base_url": settings.base_url + "/v1",
            "model": record["model"],
        }

    @app.get("/api/connections/{identity}/plan")
    async def connection_plan(identity: str, request: Request):
        admin(request)
        record = app.state.connections.get(identity)
        return await asyncio.to_thread(app.state.integrations.plan, record)

    @app.post("/api/connections/{identity}/install")
    async def connection_install(identity: str, request: Request):
        admin(request)
        record = app.state.connections.get(identity)
        return await asyncio.to_thread(app.state.integrations.install, record)

    @app.post("/api/connections/{identity}/uninstall")
    async def connection_uninstall(identity: str, request: Request):
        admin(request)
        result = await asyncio.to_thread(app.state.integrations.uninstall, identity)
        await app.state.integrations.stop_login(identity)
        return result

    @app.get("/api/connections/{identity}/desktop-config")
    async def desktop_config(identity: str, request: Request):
        admin(request)
        record = app.state.connections.get(identity)
        return JSONResponse(
            app.state.integrations.desktop_config(record),
            headers={"content-disposition": 'attachment; filename="Local-Privacy.json"'},
        )

    @app.post("/api/connections/{identity}/desktop-export")
    async def desktop_export(identity: str, request: Request):
        admin(request)
        record = app.state.connections.get(identity)
        return await asyncio.to_thread(app.state.integrations.export_desktop, record)

    @app.post("/api/connections/{identity}/launch")
    async def launch_client(identity: str, request: Request):
        admin(request)
        app.state.models.require_ready()
        record = app.state.connections.get(identity)
        value = await body(request) if request.headers.get("content-type") else {}
        shape(value, {"desktop"})
        require(isinstance(value.get("desktop", False), bool), "invalid_option")
        return await asyncio.to_thread(
            app.state.integrations.launch, record, value.get("desktop", False)
        )

    @app.get("/api/benchmark")
    async def benchmark_report(request: Request):
        admin(request)
        report = assets / "benchmark.json"
        return {
            "available": report.exists(),
            "report": json.loads(report.read_text()) if report.exists() else None,
        }

    @app.get("/api/connections/{identity}/account")
    async def account_status(identity: str, request: Request):
        admin(request)
        return await asyncio.to_thread(
            app.state.integrations.account_status, app.state.connections.get(identity)
        )

    @app.post("/api/connections/{identity}/login")
    async def account_login(identity: str, request: Request):
        admin(request)
        return await app.state.integrations.start_login(app.state.connections.get(identity))

    @app.delete("/api/connections/{identity}/login")
    async def account_cancel_login(identity: str, request: Request):
        admin(request)
        app.state.connections.get(identity)
        await app.state.integrations.stop_login(identity)
        return {"state": "idle"}

    @app.get("/api/service")
    async def background_service(request: Request):
        admin(request)
        from .desktop import service_status

        return service_status()

    @app.put("/api/service")
    async def background_service_save(request: Request):
        admin(request)
        value = await body(request)
        shape(value, {"autostart"}, {"autostart"})
        require(isinstance(value["autostart"], bool), "invalid_option")
        from .desktop import autostart

        return autostart(value["autostart"])

    @app.post("/api/connections/{identity}/check")
    async def connection_check(identity: str, request: Request):
        admin(request)
        record = app.state.connections.get(identity)
        async with httpx.AsyncClient(trust_env=False, timeout=5) as local:
            try:
                response = await local.get(
                    settings.base_url + "/v1/models",
                    headers=(
                        {"x-privacy-token": record["token"]}
                        if record.get("auth_mode") == "subscription"
                        else {"authorization": "Bearer " + record["token"]}
                    ),
                )
                require(
                    response.status_code == 200
                    and (
                        record["model"] == "auto"
                        or any(x["id"] == record["model"] for x in response.json()["data"])
                    ),
                    "local_connection_failed",
                    503,
                )
            except (httpx.HTTPError, ValueError, KeyError):
                raise GatewayError("local_connection_failed", 503) from None
        return {
            "local_connection": True,
            "configuration": app.state.integrations.status(identity),
            "cloud_checked": False,
            "generation_requests": 0,
        }

    @app.post("/api/connections/{identity}/route-check")
    async def start_route_check(identity: str, request: Request):
        admin(request)
        app.state.models.require_ready()
        app.state.connections.get(identity)
        check = route_check.RouteCheck.new()
        app.state.connections.route_checks[identity] = check
        return {"id": check.code, "prompt": check.prompt, "expires_in": route_check.TTL}

    @app.delete("/api/connections/{identity}")
    async def connection_delete(identity: str, request: Request):
        admin(request)
        app.state.connections.get(identity)
        remember_connection()
        app.state.connections.delete(identity)
        uploads.clear(identity)
        return {"deleted": True}

    @app.get("/v1/models")
    async def model_catalog(request: Request):
        record = app.state.connections.authenticate(
            request.headers.get("x-privacy-token") or access_token(request)
        )
        model = record["model"]
        if model == "auto":
            return {"data": [], "object": "list"}
        if record["provider"] == "anthropic":
            return {
                "data": [
                    {
                        "id": model,
                        "type": "model",
                        "display_name": model,
                        "created_at": "2026-01-01T00:00:00Z",
                    }
                ],
                "has_more": False,
                "first_id": model,
                "last_id": model,
            }
        return {
            "object": "list",
            "data": [{"id": model, "object": "model", "created": 0, "owned_by": "configured"}],
        }

    @app.get("/api/privacy")
    async def privacy_preferences(request: Request):
        admin(request)
        return {
            "private_literals": settings.private_literals,
            "personal_policy": app.state.personal.values(),
            "persist_sessions": settings.persist_sessions,
            "session_ttl": settings.session_ttl,
        }

    @app.put("/api/privacy/personal")
    async def save_personal_policy(request: Request):
        admin(request)
        policy = PersonalPolicy.parse(await body(request))
        require(
            not any(
                lit.casefold() in policy.nearby_area.casefold() for lit in settings.private_literals
            ),
            "private_search_area",
            422,
        )
        state.set("preferences", "personal_policy", policy.values())
        app.state.personal = policy
        address_requests.dismiss()
        for draft in drafts.records.values():
            draft.location = None
        return policy.values()

    @app.get("/api/privacy/address-requests")
    async def address_pending(request: Request):
        admin(request)
        return {"requests": address_requests.list()}

    @app.post("/api/privacy/address-requests/{identity}")
    async def address_decide(identity: str, request: Request):
        admin(request)
        value = await body(request)
        shape(value, {"choice"}, {"choice"})
        address_requests.resolve(identity, value["choice"])
        return {"saved": True}

    @app.put("/api/privacy")
    async def privacy_preferences_save(request: Request):
        admin(request)
        value = await body(request)
        shape(value, {"private_literals"}, {"private_literals"})
        values = value["private_literals"]
        require(
            isinstance(values, list)
            and len(values) <= 200
            and all(isinstance(x, str) and 2 <= len(x) <= 256 for x in values),
            "invalid_private_literals",
        )
        app.state.models.idle()
        app.state.models.require_started()
        require(app.state.inflight == 0, "gateway_busy", 409)
        literals = list(dict.fromkeys(values))
        if isinstance(app.state.engine, DetectorWorker):
            app.state.maintenance = True
            previous = app.state.engine
            replacement = None
            try:
                options = previous.options
                replacement = await asyncio.to_thread(
                    DetectorWorker,
                    replace(settings, private_literals=literals),
                    options.get("mmbert_path"),
                    model_id=options.get("model_id", "gliner"),
                    checkpoint_path=options.get("checkpoint_path"),
                )
                state.set("preferences", "private_literals", literals)
                settings.private_literals = literals
                app.state.engine = replacement
                replacement = None
                await asyncio.to_thread(previous.stop)
            finally:
                if replacement is not None:
                    replacement.stop()
                app.state.maintenance = False
        else:
            state.set("preferences", "private_literals", literals)
            settings.private_literals = literals
            app.state.engine.private_literals = tuple(settings.private_literals)
            if isinstance(app.state.engine, DetectionEngine):
                app.state.engine.definitions.clear()
        return {"saved": True}

    @app.put("/api/model")
    async def model_replace(request: Request):
        admin(request)
        value = await body(request)
        mode_only = value.keys() == {"mmbert_path"}
        if mode_only:
            require(settings.detector == "gliner", "model_not_found", 404)
            value["path"] = settings.model_path
        shape(value, {"path", "threshold", "mmbert_path"}, {"path"})
        require(isinstance(value["path"], str) and len(value["path"]) < 1024, "invalid_model_path")
        path = Path(value["path"]).expanduser().resolve()
        require(path.is_dir(), "model_not_found", 404)
        threshold = value.get("threshold", settings.threshold)
        require(isinstance(threshold, (int, float)) and 0 < threshold < 1, "invalid_threshold")
        mmbert_path = value.get(
            "mmbert_path", getattr(app.state.engine, "options", {}).get("mmbert_path")
        )
        if mmbert_path is not None:
            require(
                isinstance(mmbert_path, str)
                and 0 < len(mmbert_path) < 1024
                and "\x00" not in mmbert_path
                and Path(mmbert_path).is_absolute(),
                "invalid_model_path",
            )
            extra = Path(mmbert_path)
            require(not extra.is_symlink() and extra.is_dir(), "model_not_found", 404)
        app.state.models.idle()
        require(app.state.inflight == 0, "gateway_busy", 409)
        app.state.maintenance = True
        replacement = None
        try:
            candidate = replace(settings, model_path=str(path), threshold=threshold)
            replacement = await asyncio.to_thread(DetectorWorker, candidate, mmbert_path)
            if not mode_only or app.state.models.active_id != "gliner":
                state.set("preferences", "model", {"path": str(path), "threshold": threshold})
            app.state.models.use_default()
            previous = app.state.engine
            app.state.engine = replacement
            if not mode_only:
                settings.model_path, settings.threshold, settings.detector = (
                    str(path),
                    threshold,
                    "gliner",
                )
            replacement = None
            if isinstance(previous, DetectorWorker):
                await asyncio.to_thread(previous.stop)
        finally:
            if replacement is not None:
                replacement.stop()
            app.state.maintenance = False
        return {"loaded": True}

    @app.delete("/api/privacy/sessions")
    async def erase_sessions(request: Request):
        admin(request)
        require(app.state.inflight == 0, "gateway_busy", 409)
        for session in store.sessions.values():
            session.vault.wipe()
            session.opaque.clear()
        store.sessions.clear()
        drafts.clear()
        uploads.clear()
        for identity in state.get("sessions"):
            state.set("sessions", identity, None)
        return {"deleted": True}

    @app.post("/api/sessions")
    async def session_create(request: Request):
        admin(request)
        value = await body(request)
        shape(value, {"profile"})
        session = store.create(value.get("profile", "contacts"))
        return {
            "token": session.token,
            "profile": session.profile,
            "expires_after_idle_seconds": settings.session_ttl,
        }

    @app.delete("/api/session")
    async def session_delete(request: Request):
        admin(request)
        token = request.headers.get("x-session-token", "")
        store.delete(token)
        uploads.clear(token)
        return {"deleted": True}

    async def analyze_text(value, vault, *, nearby=True):
        app.state.models.require_started()
        profile = value.get("profile", "contacts")
        require(isinstance(profile, str) and profile in {"contacts", "project"}, "invalid_profile")
        require(not app.state.maintenance, "gateway_busy", 409)
        require(app.state.inflight < settings.queue_size, "queue_full", 429)
        masker = Masker(
            app.state.engine,
            vault,
            profile,
            settings.max_text_chars,
            app.state.personal,
            settings.private_literals,
        )
        app.state.inflight += 1
        task = asyncio.create_task(asyncio.to_thread(masker.text, value["text"]))
        try:
            masked = await asyncio.shield(task)
            require(app.state.personal is masker.policy, "personal_policy_changed", 409)
            if not nearby:
                return masked, masker.count, None
            outgoing = masker.nearby(value["text"], masked)
            return (
                outgoing,
                masker.count,
                AddressChoice.from_message(masker, value["text"], masked, outgoing),
            )
        except asyncio.CancelledError:
            await task
            raise
        finally:
            app.state.inflight -= 1

    @app.post("/api/selection")
    async def selection(request: Request):
        admin(request)
        value = await body(request)
        shape(value, {"text"}, {"text"})
        validate_text(value["text"], min(TEXT_LIMIT, settings.max_text_chars))
        require(settings.detector == "gliner", "selection_requires_model", 503)
        vault = Vault(settings.max_bindings, settings.max_binding_chars)
        try:
            masked, _, _ = await analyze_text(value | {"profile": "project"}, vault, nearby=False)
            # Human-readable labels can be sent through a second, independent gateway session.
            labels = {}
            def label(match):
                token = match.group()
                if token not in labels:
                    labels[token] = f"[{vault.bindings[token].label} {len(labels) + 1}]"
                return labels[token]
            return {"masked": TOKEN.sub(label, masked)}
        finally:
            vault.wipe()

    @app.post("/api/preview")
    async def preview(request: Request):
        admin(request)
        value = await body(request)
        shape(value, {"text", "profile"}, {"text"})
        started = time.monotonic()
        vault = Vault(settings.max_bindings, settings.max_binding_chars)
        try:
            masked, count, _ = await analyze_text(value, vault)
            return {
                "masked": masked,
                "restored": vault.restore(masked),
                "counts": {
                    label: sum(b.label == label for b in vault.bindings.values())
                    for label in sorted({b.label for b in vault.bindings.values()})
                },
                "replacements": count,
                "elapsed_ms": round((time.monotonic() - started) * 1000),
                "detector": settings.detector,
            }
        finally:
            vault.wipe()

    @app.get("/api/desktop-drafts")
    async def draft_list(request: Request):
        admin(request)
        drafts.prune()
        return {"drafts": [d.metadata() for d in reversed(drafts.records.values())]}

    @app.post("/api/desktop-drafts", status_code=201)
    async def draft_create(request: Request):
        admin(request)
        value = await body(request)
        shape(value, {"text", "profile"}, {"text"})
        validate_text(value["text"], min(TEXT_LIMIT, settings.max_text_chars))
        drafts.ensure_capacity()
        vault = Vault(settings.max_bindings, settings.max_binding_chars)
        try:
            masked, count, location = await analyze_text(value, vault)
            draft = drafts.add(vault, masked, count, location)
        except BaseException:
            vault.wipe()
            raise
        return draft.review()

    @app.get("/api/desktop-drafts/{identity}")
    async def draft_review(identity: str, request: Request):
        admin(request)
        return drafts.get(identity).review()

    @app.get("/api/desktop-drafts/{identity}/address-options")
    async def draft_addresses(identity: str, request: Request):
        admin(request)
        draft = drafts.get(identity)
        require(
            draft.location is not None and app.state.personal.ask_address,
            "address_policy_changed",
            409,
        )
        return {
            "revision": draft.revision,
            "options": draft.location.options,
            "suffix": draft.location.suffix,
        }

    @app.post("/api/desktop-drafts/{identity}/open")
    async def draft_open(identity: str, request: Request):
        admin(request)
        app.state.models.require_ready()
        value = await body(request)
        shape(value, {"target", "revision", "address_token"}, {"target", "revision"})
        draft = drafts.get(identity)
        draft.check_revision(value["revision"])
        if "address_token" in value:
            require(app.state.personal.ask_address, "address_policy_changed", 409)
        url = draft.url(value["target"], value.get("address_token"), settings.private_literals)
        require(not draft.opening, "draft_opening", 409)
        require(app.state.inflight < settings.queue_size, "queue_full", 429)
        draft.opening = True
        app.state.inflight += 1
        task = asyncio.create_task(asyncio.to_thread(open_claude, url))
        try:
            await asyncio.shield(task)
            return {"opened": True}
        except asyncio.CancelledError:
            await task
            raise
        finally:
            draft.opening = False
            app.state.inflight -= 1

    @app.post("/api/desktop-drafts/{identity}/hide")
    async def draft_hide(identity: str, request: Request):
        admin(request)
        value = await body(request)
        shape(value, {"revision", "start", "end"}, {"revision", "start", "end"})
        draft = drafts.get(identity)
        draft.check_revision(value["revision"])
        return draft.hide_selection(value["start"], value["end"])

    @app.post("/api/desktop-drafts/{identity}/restore")
    async def draft_restore(identity: str, request: Request):
        admin(request)
        value = await body(request)
        shape(value, {"text"}, {"text"})
        return drafts.get(identity).restore(value["text"])

    @app.delete("/api/desktop-drafts/{identity}")
    async def draft_delete(identity: str, request: Request):
        admin(request)
        drafts.delete(identity)
        return {"deleted": True}

    def access(request, provider, subscription):
        token = (
            request.headers.get("x-privacy-token", "") if subscription else access_token(request)
        )
        record = (
            app.state.connections.authenticate(token, provider)
            if subscription or token.startswith("lpg_")
            else None
        )
        require(
            (record.get("auth_mode", "api_key") == "subscription" if record else False)
            == subscription,
            "authentication_mode_mismatch",
            403,
        )
        if provider is None:
            provider = (
                record["provider"]
                if record
                else ("anthropic" if "anthropic-version" in request.headers else "openai")
            )
        native_headers = subscriptions.headers(request, provider) if subscription else {}
        return token, record, provider, native_headers

    def file_owner(token, record, provider, native_headers):
        credential = (
            native_headers.get("authorization", "")
            + "|"
            + native_headers.get("chatgpt-account-id", "")
        )
        return uploads.owner(record["id"] if record else token, provider, credential)

    def file_access(request):
        path = request.url.path
        if path.startswith("/subscription/codex/"):
            provider = "openai"
        elif path.startswith("/subscription/claude/"):
            provider = "anthropic"
        else:
            provider = None
        token, record, provider, native_headers = access(request, provider, provider is not None)
        if record is None:
            store.get(token)
        require(
            not request.query_params
            or (
                provider == "anthropic"
                and list(request.query_params.multi_items()) == [("beta", "true")]
            ),
            "unsupported_query",
            422,
        )
        owner = file_owner(token, record, provider, native_headers)
        branch = codex_branch(request, record)
        scope = app.state.connections.scope(request, {}, only_explicit=True, root=branch[0] if branch else None)
        if branch:
            app.state.connections.branch_session(record, scope, branch)
        return owner, scope, record

    @app.post("/v1/files")
    @app.post("/subscription/codex/files")
    @app.post("/subscription/claude/v1/files")
    async def upload_file(request: Request):
        app.state.models.require_ready()
        require(not app.state.maintenance, "gateway_maintenance", 503)
        owner, scope, record = file_access(request)
        content_type = request.headers.get("content-type", "")
        require(
            len(content_type) <= 512
            and content_type.split(";", 1)[0].strip().lower() == "multipart/form-data",
            "multipart_required",
            415,
        )
        require(app.state.inflight < settings.queue_size, "queue_full", 429)
        app.state.inflight += 1
        try:
            async with asyncio.timeout(settings.request_timeout):
                raw = await read_bytes(request, min(MAX_BYTES + 32_768, settings.max_body_bytes))
                (data, filename, mime, kind), purpose = multipart(content_type, raw, owner[1])
                value = await asyncio.to_thread(extract, data, kind)
            if record is None:
                store.get(owner[0])
            else:
                app.state.connections.get(owner[0])
            return uploads.put(owner, scope, kind, value, filename, mime, len(data), purpose)
        except TimeoutError:
            raise GatewayError("request_timeout", 504) from None
        finally:
            app.state.inflight -= 1

    @app.api_route("/v1/files/{identity}", methods=["GET", "DELETE"])
    @app.api_route("/subscription/codex/files/{identity}", methods=["GET", "DELETE"])
    @app.api_route("/subscription/claude/v1/files/{identity}", methods=["GET", "DELETE"])
    async def file_details(identity: str, request: Request):
        owner, scope, _ = file_access(request)
        delete = request.method == "DELETE"
        item = uploads.get(identity, owner, scope, delete=delete)
        if not delete:
            return item.info
        if owner[1] == "openai":
            return {"id": identity, "object": "file", "deleted": True}
        return {"id": identity, "type": "file_deleted"}

    async def proxy(request, provider, path, count_tokens=False, subscription=False):
        app.state.models.require_started()
        require(not app.state.maintenance, "gateway_maintenance", 503)
        token, record, _, native_headers = access(request, provider, subscription)
        require(
            not request.query_params
            or (
                provider == "anthropic"
                and list(request.query_params.multi_items()) == [("beta", "true")]
            ),
            "unsupported_query",
            422,
        )
        branch = codex_branch(request, record)
        root = branch[0] if branch else None
        thread = branch[1] if branch else ""
        header_scope = ":" + thread if branch and branch[2] else ""
        probe = None
        prompt = None
        if record is None:
            session = store.get(token)
            payload = None
        else:
            payload = await body(request)
            require(
                client_models(record) or payload.get("model") == record["model"],
                "model_not_allowed",
                403,
            )
            prompt = route_check.current_prompt(payload, provider)
            if prompt and route_check.PROMPT.fullmatch(prompt):
                probe = app.state.connections.route_checks.get(record["id"])
                require(probe is not None, "route_check_inactive", 409)
                probe.verify(prompt)
            session = app.state.connections.branch_session(
                record, app.state.connections.scope(request, payload, root=root), branch
            )
        if subscription and provider == "openai":
            native_headers.update(subscriptions.turn_request(request, session, header_scope))
        require(
            not session.active or (thread and thread not in session.branches and "" not in session.branches),
            "session_busy",
            409,
        )
        require(app.state.inflight < settings.queue_size, "queue_full", 429)
        key = "" if subscription else provider_key(provider)
        require(probe or subscription or bool(key), "provider_not_configured", 503)
        require(not app.state.maintenance, "gateway_maintenance", 503)
        session.active = True
        session.branches.add(thread)
        app.state.inflight += 1
        request_id = secrets.token_hex(8)
        start = time.monotonic()
        masker = Masker(
            app.state.engine,
            session.vault,
            session.profile,
            settings.max_text_chars,
            app.state.personal,
            settings.private_literals,
        )
        released = False
        response = None

        def release(code):
            nonlocal released
            if not released:
                released = True
                session.branches.discard(thread)
                session.active = bool(session.branches)
                session.touched = time.monotonic()
                app.state.inflight -= 1
                if record and code == "completed" and not count_tokens:
                    app.state.connections.last_reply[record["id"]] = int(time.time())
                app.state.recent.append(
                    {
                        "request_id": request_id,
                        "provider": provider,
                        "replacements": masker.count,
                        "elapsed_ms": round((time.monotonic() - start) * 1000),
                        "result": code,
                    }
                )
                app.state.recent = app.state.recent[-20:]
                app.state.connections.save_session(session)

        try:
            payload = payload if payload is not None else await body(request)
            credentials = [
                token,
                native_headers.get("authorization", "").removeprefix("Bearer "),
                key,
            ]
            sensitive = [secret for secret in credentials if len(secret) >= 12]
            require(
                not any(secret in field for field in strings(payload) for secret in sensitive),
                "transport_credential_in_payload",
                422,
            )
            owner = file_owner(token, record, provider, native_headers)
            file_scope = app.state.connections.scope(request, payload, only_explicit=True, root=root)

            def resolve_file(identity):
                return uploads.get(identity, owner, file_scope)

            async with session.preparation:
                snapshot = replace(session, vault=copy.deepcopy(session.vault), opaque=session.opaque.copy())
                masker.vault = snapshot.vault
                task = asyncio.create_task(
                    asyncio.to_thread(
                        RequestAdapter(masker, snapshot, resolve_file, sensitive).prepare,
                        provider,
                        payload,
                        count_tokens,
                    )
                )
                try:
                    prepared = await asyncio.shield(task)
                except asyncio.CancelledError:
                    await task
                    raise
                session.vault = snapshot.vault
            if probe is not None:
                require(
                    app.state.connections.route_checks.get(record["id"]) is probe,
                    "route_check_inactive",
                    409,
                )
                probe.verify(prompt)
                checked = route_check.current_prompt(prepared.payload, provider)
                require(
                    checked and route_check.SAMPLE not in dump(prepared.payload)
                    and any(
                        route_check.SAMPLE in binding.original and placeholder in checked
                        for placeholder, binding in masker.vault.bindings.items()
                    ),
                    "route_check_mask_failed",
                    422,
                )
                if count_tokens:
                    release("route_check_count")
                    return {"input_tokens": 0}
                result = route_check.local_reply(provider, prepared.payload["model"], prepared.payload.get("stream"), request_id)
                probe.received_at = int(time.time())
                release("route_check")
                return result
            if prepared.location and not count_tokens and app.state.personal is masker.policy:
                target, field, choice = prepared.location
                permission = await address_requests.ask(
                    choice,
                    target[field],
                    record["name"] if record else "Local API",
                    provider,
                    settings.request_timeout - (time.monotonic() - start) - 2,
                )
                if permission and app.state.personal is masker.policy:
                    target[field] = choice.reveal(
                        target[field], permission, settings.private_literals
                    )
            require(
                masker.policy.categories == app.state.personal.categories
                and masker.policy.nearby_area == app.state.personal.nearby_area,
                "personal_policy_changed",
                409,
            )
            headers = {
                "content-type": "application/json",
                "accept": "text/event-stream" if payload.get("stream") else "application/json",
            }
            if subscription:
                headers.update(native_headers)
            elif provider == "openai":
                headers["authorization"] = "Bearer " + key
            else:
                headers.update({"x-api-key": key, "anthropic-version": "2023-06-01"})
                betas = request.headers.get("anthropic-beta", "")
                if betas:
                    require(
                        len(betas) <= 1024 and re.fullmatch(r"[a-z0-9,-]+", betas),
                        "invalid_beta_header",
                    )
                    require("oauth-" not in betas, "subscription_auth_unsupported", 422)
                    headers["anthropic-beta"] = betas
            remaining = settings.request_timeout - (time.monotonic() - start)
            require(remaining > 0, "request_timeout", 504)
            app.state.models.require_ready()
            try:
                async with asyncio.timeout(remaining):
                    response = await app.state.client.send(
                        app.state.client.build_request(
                            "POST",
                            (subscriptions.UPSTREAMS if subscription else UPSTREAMS)[provider]
                            + path
                            + (
                                "?beta=true"
                                if provider == "anthropic" and request.query_params
                                else ""
                            ),
                            headers=headers,
                            content=dump(prepared.payload).encode(),
                        ),
                        stream=True,
                    )
            except TimeoutError:
                raise GatewayError("request_timeout", 504) from None
            forwarded_headers = subscriptions.response_headers(response) if subscription else {}
            if subscription and not 200 <= response.status_code < 300:
                status = response.status_code if 400 <= response.status_code <= 599 else 502
                await response.aclose()
                release("upstream_http_" + str(status))
                return JSONResponse(
                    subscriptions.upstream_error(status),
                    status_code=status,
                    headers=forwarded_headers | {"x-gateway-request-id": request_id},
                )
            require(
                200 <= response.status_code < 300,
                "upstream_http_" + str(response.status_code),
                502 if response.status_code != 429 else 429,
            )
            if subscription and provider == "openai":
                forwarded_headers.update(subscriptions.turn_response(response, session, header_scope))
            adapter = ResponseAdapter(prepared, session, settings.tool_restoration)
            app.state.connections.save_session(session)
            if prepared.payload.get("stream"):
                require(
                    "text/event-stream" in response.headers.get("content-type", ""),
                    "invalid_stream_content_type",
                    502,
                )

                async def stream():
                    code = "completed"
                    transformer = StreamTransformer(adapter, settings.max_tool_bytes)
                    try:
                        async for event, raw in sse_events(
                            bounded_bytes(response, start + settings.request_timeout),
                            max_total=settings.max_response_bytes,
                        ):
                            for item in transformer.process(event, raw):
                                yield encode_event(item)
                        transformer.finish()
                    except GatewayError as exc:
                        code = exc.code
                        yield encode_event(
                            {
                                "type": "error",
                                "error": {"type": "gateway_error", "message": exc.code},
                            }
                        )
                    except (httpx.HTTPError, ValueError, KeyError, TypeError):
                        code = "upstream_stream_error"
                        yield encode_event(
                            {"type": "error", "error": {"type": "gateway_error", "message": code}}
                        )
                    except asyncio.CancelledError:
                        code = "cancelled"
                        raise
                    finally:
                        await response.aclose()
                        release(code)

                return StreamingResponse(
                    stream(),
                    media_type="text/event-stream",
                    headers=forwarded_headers
                    | {"x-gateway-request-id": request_id, "x-accel-buffering": "no"},
                )
            raw = bytearray()
            async for chunk in bounded_bytes(response, start + settings.request_timeout):
                raw.extend(chunk)
                require(len(raw) <= settings.max_response_bytes, "response_limit", 502)
            value = strict_json(raw)
            if count_tokens:
                shape(value, {"input_tokens"}, {"input_tokens"})
                require(isinstance(value["input_tokens"], int), "invalid_token_count", 502)
                output = value
            else:
                output = adapter.full(value)
            await response.aclose()
            release("completed")
            return JSONResponse(
                output, headers=forwarded_headers | {"x-gateway-request-id": request_id}
            )
        except BaseException as exc:
            if response is not None:
                await response.aclose()
            release(exc.code if isinstance(exc, GatewayError) else "request_failed")
            if isinstance(exc, (httpx.HTTPError, KeyError, TypeError, ValueError, RecursionError)):
                raise GatewayError("upstream_or_payload_error", 502) from None
            raise

    @app.post("/v1/responses")
    async def responses(request: Request):
        return await proxy(request, "openai", "/responses")

    @app.post("/v1/messages")
    async def messages(request: Request):
        return await proxy(request, "anthropic", "/messages")

    @app.post("/v1/messages/count_tokens")
    async def count_tokens(request: Request):
        return await proxy(request, "anthropic", "/messages/count_tokens", True)

    @app.post("/subscription/codex/responses")
    async def codex_subscription(request: Request):
        return await proxy(request, "openai", "/responses", subscription=True)

    @app.post("/subscription/claude/v1/messages")
    async def claude_subscription(request: Request):
        return await proxy(request, "anthropic", "/messages", subscription=True)

    @app.post("/subscription/claude/v1/messages/count_tokens")
    async def claude_subscription_count(request: Request):
        return await proxy(request, "anthropic", "/messages/count_tokens", True, subscription=True)

    @app.get("/subscription/codex/models")
    async def codex_subscription_models(request: Request):
        app.state.models.require_ready()
        record = app.state.connections.authenticate(
            request.headers.get("x-privacy-token", ""), "openai"
        )
        require(record.get("auth_mode") == "subscription", "authentication_mode_mismatch", 403)
        headers = subscriptions.headers(request, "openai")
        version = request.query_params.get("client_version", "")
        require(
            len(request.query_params.multi_items()) == 1
            and re.fullmatch(r"[0-9.\-a-zA-Z]{1,64}", version),
            "invalid_client_version",
        )
        require(app.state.inflight < settings.queue_size, "queue_full", 429)
        app.state.inflight += 1
        try:
            async with app.state.client.stream(
                "GET",
                subscriptions.UPSTREAMS["openai"] + "/models",
                params={"client_version": version},
                headers=headers,
            ) as response:
                if response.status_code != 200:
                    status = response.status_code if 400 <= response.status_code <= 599 else 502
                    return JSONResponse(
                        subscriptions.upstream_error(status),
                        status_code=status,
                        headers=subscriptions.response_headers(response),
                    )
                raw = bytearray()
                async for chunk in bounded_bytes(response, time.monotonic() + 15):
                    raw.extend(chunk)
                    require(len(raw) <= 2_097_152, "response_limit", 502)
                value = strict_json(raw)
                require(
                    isinstance(value, dict) and isinstance(value.get("models"), list),
                    "invalid_model_catalog",
                    502,
                )
                if not client_models(record):
                    value["models"] = [
                        item
                        for item in value["models"]
                        if isinstance(item, dict) and item.get("slug") == record["model"]
                    ]
                return JSONResponse(value)
        except httpx.HTTPError:
            raise GatewayError("provider_unreachable", 502) from None
        finally:
            app.state.inflight -= 1

    return app
