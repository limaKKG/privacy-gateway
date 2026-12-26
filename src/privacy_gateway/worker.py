import multiprocessing
import socket
import threading
import time
from pathlib import Path

from .errors import GatewayError


def worker_main(pipe, options):
    try:
        from .detection import DetectionEngine, GLiNERDetector, MMbertDetector

        def deny_network(*args, **kwargs):
            raise OSError("Detector network disabled")

        socket.socket.connect = deny_network
        socket.socket.connect_ex = deny_network
        socket.create_connection = deny_network
        model_id = options.get("model_id", "gliner")
        checkpoint_path = options.get("checkpoint_path")
        extra = None
        if model_id == "gliner" and checkpoint_path is None:
            model = GLiNERDetector(
                options["model_path"], options["threshold"], options["device"], options["threads"]
            )
            if options.get("mmbert_path"):
                extra = MMbertDetector(options["mmbert_path"], options["device"])
        elif (
            model_id in {"s04", "r05", "t01"} and checkpoint_path and not options.get("mmbert_path")
        ):
            from .checkpoint_detector import CheckpointDetector
            from .model_store import verify_package

            root = Path(checkpoint_path)
            verify_package(root, model_id)
            model = CheckpointDetector(root, model_id, options["device"], options["threads"])
        else:
            raise ValueError("Invalid detector selection")
        engine = DetectionEngine(model, options["private_literals"], extra)
        engine.detect("Local text processing is ready.", "project")
        pipe.send((True, {"parameters": model.parameters + (extra.parameters if extra else 0)}))
        while True:
            request = pipe.recv()
            if request is None:
                break
            try:
                text, profile, definition = request
                detect = engine.definition if definition else engine.detect
                pipe.send((True, detect(text, profile)))
            except Exception:
                pipe.send((False, "detector_failed"))
    except (EOFError, KeyboardInterrupt):
        pass
    except Exception:
        try:
            pipe.send((False, "detector_start_failed"))
        except (OSError, EOFError):
            pass
    finally:
        pipe.close()


class DetectorWorker:
    def __init__(self, settings, mmbert_path=None, *, model_id="gliner", checkpoint_path=None):
        self.options = {
            key: getattr(settings, key)
            for key in ("model_path", "threshold", "device", "threads", "private_literals")
        }
        self.options["mmbert_path"] = mmbert_path
        self.options["model_id"] = model_id
        self.options["checkpoint_path"] = checkpoint_path
        self.timeout = settings.detector_timeout
        self.lock = threading.Lock()
        self.process = None
        self.pipe = None
        self.restarts = 0
        self.ready = False
        self.start()

    def start(self):
        context = multiprocessing.get_context("spawn")
        self.pipe, child = context.Pipe()
        self.process = context.Process(target=worker_main, args=(child, self.options), daemon=True)
        self.process.start()
        child.close()
        if not self.pipe.poll(90):
            self.stop()
            raise GatewayError("detector_start_timeout", 503)
        try:
            ok, result = self.pipe.recv()
        except (OSError, EOFError):
            self.stop()
            raise GatewayError("detector_start_failed", 503) from None
        if not ok:
            self.stop()
            raise GatewayError(result, 503)
        self.ready = True
        self.parameters = result["parameters"]

    def definition(self, text, profile):
        return self.detect(text, profile, True)

    def detect(self, text, profile, definition=False):
        deadline = time.monotonic() + self.timeout
        if not self.lock.acquire(timeout=self.timeout):
            raise GatewayError("detector_queue_timeout", 503)
        try:
            if not self.ready or not self.process.is_alive():
                self.stop()
                self.restarts += 1
                self.start()
            self.pipe.send((text, profile, definition))
            if not self.pipe.poll(max(0, deadline - time.monotonic())):
                self.stop()
                raise GatewayError("detector_timeout", 503)
            ok, value = self.pipe.recv()
            if not ok:
                raise GatewayError(value, 503)
            return value
        except (OSError, EOFError, BrokenPipeError):
            self.stop()
            raise GatewayError("detector_unavailable", 503) from None
        finally:
            self.lock.release()

    def stop(self):
        self.ready = False
        if self.process is not None:
            if self.process.is_alive():
                self.process.terminate()
                self.process.join(timeout=2)
                if self.process.is_alive():
                    self.process.kill()
                    self.process.join(timeout=2)
            self.process.close()
            self.process = None
        if self.pipe is not None:
            self.pipe.close()
            self.pipe = None
