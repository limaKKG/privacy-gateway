import argparse
import json
import os
import plistlib
import subprocess
import sys
import time
from http.client import HTTPException
from pathlib import Path

from . import __version__
from .config import Settings
from .desktop_models import ensure_default
from .errors import GatewayError, require
from .selection import desktop_connection
from .storage import atomic_write

LABEL = "app.localprivacy.gateway"


def data_directory():
    return Path(
        os.environ.get(
            "LPG_DATA_DIR", str(Path.home() / "Library/Application Support/Local Privacy")
        )
    )


def service_file():
    return Path.home() / "Library/LaunchAgents" / (LABEL + ".plist")


def prepare(resources, install=False):
    directory = data_directory()
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    directory.chmod(0o700)
    path = directory / "settings.json"
    value = json.loads(path.read_text()) if path.exists() else {}
    value.setdefault("host", "127.0.0.1")
    value.setdefault("port", 8765)
    value.setdefault("detector", "gliner")
    value.setdefault("session_ttl", 86400)
    value.setdefault("max_body_bytes", 4_194_304)
    value.setdefault("max_text_chars", 500_000)
    if value["detector"] == "gliner":
        value["model_path"] = str(ensure_default(directory, install))
    value["runtime_dir"] = str(directory / "secure")
    atomic_write(path, (json.dumps(value, indent=2) + "\n").encode())
    return path


def register(config):
    settings = Settings.from_file(config)
    path = service_file()
    value = {
        "Label": LABEL,
        "ProgramArguments": [
            sys.executable,
            "-B",
            "-m",
            "privacy_gateway.cli",
            "--config",
            str(config),
            "serve",
        ],
        "RunAtLoad": True,
        "KeepAlive": {"SuccessfulExit": False},
        "ThrottleInterval": 10,
        "ProcessType": "Standard",
        "WorkingDirectory": str(config.parent),
        "EnvironmentVariables": {
            "LOCAL_PRIVACY_VERSION": __version__,
            "LOCAL_PRIVACY_MODEL_STORAGE": "external-v1",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "PYTHONDONTWRITEBYTECODE": "1",
        },
        "StandardOutPath": "/dev/null",
        "StandardErrorPath": "/dev/null",
    }
    content = plistlib.dumps(value)
    if path.exists() and not path.is_symlink():
        previous = plistlib.loads(path.read_bytes())
        if not previous.get("RunAtLoad", True):
            value["RunAtLoad"] = False
            value["KeepAlive"] = False
            content = plistlib.dumps(value)
    changed = not path.exists() or path.read_bytes() != content
    domain = f"gui/{os.getuid()}"
    target = f"{domain}/{LABEL}"

    def control(*arguments):
        return subprocess.run(
            ["/bin/launchctl", *arguments],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=25,
        ).returncode

    if changed:
        control("bootout", target)
        deadline = time.monotonic() + 15
        while control("print", target) == 0:
            require(time.monotonic() < deadline, "service_install_failed", 503)
            time.sleep(0.15)
        atomic_write(path, content)
    if control("print", target) != 0:
        deadline = time.monotonic() + 15
        while control("bootstrap", domain, str(path)) != 0 and control("print", target) != 0:
            require(time.monotonic() < deadline, "service_install_failed", 503)
            time.sleep(0.15)
    require(control("kickstart", target) == 0, "service_install_failed", 503)
    return settings


def autostart(enabled):
    path = service_file()
    require(path.is_file() and not path.is_symlink(), "service_not_installed", 409)
    value = plistlib.loads(path.read_bytes())
    value["RunAtLoad"] = enabled
    value["KeepAlive"] = {"SuccessfulExit": False} if enabled else False
    atomic_write(path, plistlib.dumps(value))
    return {"enabled": enabled, "applies_after_login": True}


def service_status():
    path = service_file()
    if not path.is_file() or path.is_symlink():
        return {"installed": False, "autostart": False}
    try:
        value = plistlib.loads(path.read_bytes())
        return {"installed": True, "autostart": value.get("RunAtLoad", False)}
    except (ValueError, OSError):
        return {"installed": False, "autostart": False}


def start(resources, install=False):
    config = prepare(resources, install)
    settings = register(config)
    deadline = time.monotonic() + 100
    while time.monotonic() < deadline:
        try:
            token = (settings.runtime_dir / "admin-token").read_text().strip()
            with desktop_connection(settings, token, timeout=2):
                return settings.base_url + "/#token=" + token
        except (HTTPException, OSError):
            time.sleep(0.3)
    raise GatewayError("service_start_timeout", 503)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resources", type=Path, required=True)
    parser.add_argument("--install-model", action="store_true")
    args = parser.parse_args()
    try:
        print(json.dumps({"url": start(args.resources.resolve(), args.install_model)}))
    except GatewayError as exc:
        print(json.dumps({"error": exc.code}))
        raise SystemExit(1) from None
    except Exception:
        print(json.dumps({"error": "desktop_start_failed"}))
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
