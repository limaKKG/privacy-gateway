import asyncio
import threading
from contextlib import suppress
from pathlib import Path

from . import model_store
from .errors import GatewayError, require
from .model_catalog import MODELS, PACKAGES, comparison, describe
from .worker import DetectorWorker


class ModelManager:
    def __init__(self, runtime, settings):
        self.runtime = runtime
        self.settings = settings
        self.root = Path(settings.runtime_dir).absolute() / "detectors"
        self.hub = model_store.model_source(self.root)
        self.active_id = settings.detector
        self.startup_error = False
        self.notice = None
        self.task = None
        self.job = None
        self.cancel = threading.Event()

    def _load(self, key):
        if key == "gliner":
            return DetectorWorker(self.settings)
        path = model_store.package_path(self.root, key)
        return DetectorWorker(self.settings, model_id=key, checkpoint_path=str(path))

    def _save(self, key):
        preference = {
            "id": key,
            "path": str(self.settings.model_path),
            "threshold": self.settings.threshold,
        }
        try:
            self.runtime.secure.set("preferences", "model", preference)
        except (OSError, GatewayError):
            raise GatewayError("model_activation_failed", 503) from None

    @property
    def model_state(self):
        if self.runtime.engine is None:
            return "unavailable" if self.startup_error else "loading"
        return "ready" if getattr(self.runtime.engine, "ready", True) else "unavailable"

    def require_started(self):
        require(not self.startup_error, "detector_unavailable", 503)
        require(self.runtime.engine is not None, "detector_loading", 503)

    def require_ready(self):
        self.require_started()
        require(self.model_state == "ready", "detector_unavailable", 503)

    def start(self, saved):
        self.idle()
        require(self.runtime.engine is None and not self.runtime.inflight, "model_busy", 409)
        self.cancel.clear()
        self.startup_error = False
        self.job = None
        self.task = asyncio.create_task(self._start(saved))

    async def _start(self, saved):
        try:
            await self.restore(saved)
        except Exception:
            self.startup_error = True

    async def restore(self, saved):
        key = (saved or {}).get("id", "gliner")
        self.active_id = key if key in MODELS else "gliner"
        try:
            await self._activate(key, save=False)
        except (GatewayError, OSError, ValueError):
            if key == "gliner" or self.cancel.is_set():
                raise
            await self._activate("gliner")
            self.notice = "Модель не загрузилась. Включена стандартная проверка."

    def snapshot(self):
        report = comparison(self.root)
        items = []
        enabled = self.settings.detector == "gliner"
        notice = self.notice
        if not enabled:
            notice = "Включён режим «Только правила». Модели отключены."
        elif self.hub.invalid:
            warning = "Проверьте настройки Hugging Face. Импорт из папки по-прежнему доступен."
            notice = f"{notice} {warning}" if notice else warning
        for key in MODELS:
            base = key == "gliner"
            local = enabled and not base and model_store.import_available(self.root, key)
            remote = enabled and not base and not self.hub.invalid and bool(self.hub.release)
            installed = enabled if base else model_store.installed(self.root, key)
            item = describe(key, report)
            item.update(
                active=self.active_id == key,
                installed=installed,
                incomplete=not base and not installed and model_store.incomplete(self.root, key),
                available=enabled and (installed or local or remote),
                local_available=local,
                remote_available=remote,
                private=remote and self.hub.private,
                source="local" if local else "remote" if remote else None,
            )
            items.append(item)
        return {
            "active_id": self.active_id,
            "models": items,
            "job": self.job.copy() if self.job else None,
            "notice": notice,
        }

    def idle(self):
        require(not self.task or self.task.done(), "model_busy", 409)
        require(not self.runtime.maintenance, "gateway_busy", 409)

    def use_default(self):
        self.active_id = "gliner"
        self.startup_error = False
        self.notice = None
        self.job = None

    async def perform(self, key, action, confirm=None, source=None):
        require(key in MODELS, "model_not_found", 404)
        require(self.settings.detector == "gliner", "model_unavailable", 409)
        if action == "cancel":
            require(
                self.job
                and self.job["id"] == key
                and self.job["state"] in {"downloading", "cancelling"},
                "model_busy",
                409,
            )
            self.cancel.set()
            self.job["state"] = "cancelling"
            return self.snapshot()
        self.idle()
        if action == "activate":
            require(key == "gliner" or confirm is True, "model_confirmation_required", 409)
            require(
                key == "gliner" or model_store.installed(self.root, key),
                "model_not_installed",
                409,
            )
            require(not self.runtime.inflight, "gateway_busy", 409)
            if self.active_id == key and self.model_state == "ready":
                if key == "gliner":
                    self._save(key)
                    self.use_default()
                return self.snapshot()
            stage = "activating"
        else:
            require(action in {"install", "remove"}, "not_found", 404)
            require(key != "gliner" and key != self.active_id, "active_model", 409)
            if action == "remove":
                model_store.remove(self.root, key)
                self.job = None
                return self.snapshot()
            if source == "remote":
                require(not self.hub.invalid, "model_source_invalid", 409)
                require(self.hub.release, "model_unavailable", 409)
            stage = "downloading"
        self.cancel.clear()
        total = sum(v[0] for v in PACKAGES[key].values()) if action == "install" else 0
        self.job = dict(id=key, state=stage, received=0, total=total, error=None)
        if source is not None:
            self.job["source"] = source
        self.task = asyncio.create_task(self._run(key, action, self.job))
        return self.snapshot()

    async def _run(self, key, action, job):
        def progress(received, total):
            job["received"] = received

        try:
            if action == "install":
                await asyncio.to_thread(
                    model_store.install,
                    self.root,
                    key,
                    progress,
                    self.cancel,
                    hub=self.hub,
                    source=job.get("source"),
                )
            else:
                await self._activate(key)
            job["state"] = "complete"
        except GatewayError as exc:
            if exc.code == "model_install_cancelled":
                job["state"] = "cancelled"
            else:
                job.update(state="failed", error=exc.code)
        except Exception:
            code = "model_activation_failed" if action == "activate" else "model_install_failed"
            job.update(state="failed", error=code)

    async def _activate(self, key, *, save=True):
        candidate = None
        try:
            task = asyncio.create_task(asyncio.to_thread(self._load, key))
            try:
                candidate = await asyncio.shield(task)
            except asyncio.CancelledError:
                candidate = await task
                raise
            require(not self.cancel.is_set(), "model_install_cancelled", 409)
            require(not self.runtime.inflight and not self.runtime.maintenance, "gateway_busy", 409)
            require(
                candidate is not None and getattr(candidate, "ready", True),
                "model_activation_failed",
                503,
            )
            if save:
                self._save(key)
            previous = self.runtime.engine
            self.runtime.engine = candidate
            candidate = None
            self.active_id = key
            self.startup_error = False
            self.notice = None
            if isinstance(previous, DetectorWorker):
                with suppress(Exception):
                    await asyncio.to_thread(previous.stop)
        except GatewayError as exc:
            if not save or exc.code in {
                "model_install_cancelled", "gateway_busy", "model_integrity_failed"
            }:
                raise
            raise GatewayError("model_activation_failed", 503) from None
        finally:
            if candidate is not None:
                await asyncio.to_thread(candidate.stop)

    async def close(self):
        self.cancel.set()
        if self.task:
            await self.task
