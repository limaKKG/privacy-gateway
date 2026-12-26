import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

from .assets import ENCODER_REVISION, MODEL_REVISION, download_model, verify_model
from .errors import GatewayError

WEIGHT_SHA = "cd7aa7a88fe1cdc03ac8e3c2940708d245a9744f4b7102d758e4d0618abb6829"


def validate_default(root):
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Invalid default model directory")
    manifest = verify_model(root)
    if (
        manifest["revision"] != MODEL_REVISION
        or manifest["encoder_revision"] != ENCODER_REVISION
        or manifest["files"]["model.safetensors"] != WEIGHT_SHA
        or any(
            p.is_symlink() or p.name not in {*manifest["files"], "manifest.json", ".DS_Store"}
            for p in root.iterdir()
        )
    ):
        raise ValueError("Unexpected default model")


@contextmanager
def install_environment(workspace):
    settings = {"HF_HUB_DISABLE_IMPLICIT_TOKEN": "1"}
    if not os.environ.get("HF_HUB_OFFLINE"):
        settings["HF_HUB_CACHE"] = str(workspace / "hub")
    previous = {k: os.environ.get(k) for k in settings}
    try:
        os.environ.update(settings)
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def ensure_default(directory, install=False):
    root = directory / "models/gliner-pii"
    if root.exists() or root.is_symlink():
        try:
            validate_default(root)
        except (ValueError, KeyError, TypeError, OSError) as exc:
            raise GatewayError("model_integrity_failed", 503) from exc
        return root
    if not install:
        raise GatewayError("model_install_required", 503)
    try:
        root.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root.parent) as stage:
            workspace = Path(stage)
            candidate = workspace / "gliner-pii"
            with install_environment(workspace):
                download_model(candidate)
            validate_default(candidate)
            if root.exists() or root.is_symlink():
                validate_default(root)
            else:
                candidate.rename(root)
    except Exception as exc:
        raise GatewayError("model_install_failed", 503) from exc
    return root
