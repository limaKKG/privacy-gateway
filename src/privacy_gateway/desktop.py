import argparse
import hashlib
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
from .model_catalog import HUB_RELEASE, RELEASE_PIN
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
    require(not path.is_symlink(), "unsafe_storage_path", 409)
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


def agent(label, directory, config=None):
    arguments = [sys.executable, "-I", "-B", "-m", "privacy_gateway.cli"]
    if config is not None:
        arguments.extend(["--config", str(config)])
    value = {
        "Label": label,
        "ProgramArguments": [*arguments, "serve"],
        "RunAtLoad": True,
        "KeepAlive": False,
        "ThrottleInterval": 10,
        "ProcessType": "Standard",
        "WorkingDirectory": str(directory),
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
    if RELEASE_PIN.fullmatch(HUB_RELEASE):
        value["EnvironmentVariables"]["LPG_MODEL_RELEASE"] = HUB_RELEASE
    if label == LABEL:
        status = registered_service()
        enabled = not status["installed"] or status["autostart"]
        value["RunAtLoad"] = enabled
        value["KeepAlive"] = {"SuccessfulExit": False} if enabled else False
    else:
        value["EnvironmentVariables"]["LOCAL_PRIVACY_SOURCE"] = "1"
    return value


def control(*arguments):
    return subprocess.run(
        ["/bin/launchctl", *arguments],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=25,
    ).returncode


def unload(target):
    if control("print", target) != 0:
        return False
    control("bootout", target)
    deadline = time.monotonic() + 15
    while control("print", target) == 0:
        require(time.monotonic() < deadline, "service_install_failed", 503)
        time.sleep(0.15)
    return True


def load_agent(path, value):
    require(not path.is_symlink(), "unsafe_storage_path", 409)
    domain = f"gui/{os.getuid()}"
    target = f"{domain}/{value['Label']}"
    content = plistlib.dumps(value)
    if not path.exists() or path.read_bytes() != content:
        unload(target)
        atomic_write(path, content)
    if control("print", target) != 0:
        deadline = time.monotonic() + 15
        while control("bootstrap", domain, str(path)) != 0 and control("print", target) != 0:
            require(time.monotonic() < deadline, "service_install_failed", 503)
            time.sleep(0.15)
        if value["RunAtLoad"]:
            return
    require(control("kickstart", target) == 0, "service_install_failed", 503)


def register(config):
    settings = Settings.from_file(config)
    load_agent(service_file(), agent(LABEL, config.parent, config))
    return settings


def autostart(enabled):
    path = service_file()
    require(service_status()["installed"], "service_not_installed", 409)
    value = plistlib.loads(path.read_bytes())
    value["RunAtLoad"] = enabled
    value["KeepAlive"] = {"SuccessfulExit": False} if enabled else False
    atomic_write(path, plistlib.dumps(value))
    return {"enabled": enabled, "applies_after_login": True}


def service_status():
    if os.getenv("LOCAL_PRIVACY_SOURCE") or not os.getenv("LOCAL_PRIVACY_VERSION"):
        return {"installed": False, "autostart": False}
    return registered_service()


def registered_service():
    path = service_file()
    if path.is_file() and not path.is_symlink():
        try:
            value = plistlib.loads(path.read_bytes())
            if isinstance(value, dict) and value.get("Label") == LABEL:
                args = value.get("ProgramArguments")
                if (
                    isinstance(args, list)
                    and len(args) >= 7
                    and args[-6:-2] == ["-B", "-m", "privacy_gateway.cli", "--config"]
                    and args[-1] == "serve"
                    and isinstance(args[-2], str)
                    and Path(args[-2]).name == "settings.json"
                ):
                    return {"installed": True, "autostart": bool(value.get("RunAtLoad", False))}
        except (ValueError, OSError):
            pass
    return {"installed": False, "autostart": False}


def panel_url(settings):
    try:
        path = settings.runtime_dir / "admin-token"
        require(not path.is_symlink(), "invalid_token_file", 503)
        token = path.read_text().strip()
        if not token:
            return None
        with desktop_connection(settings, token, timeout=2):
            return settings.base_url + "/#token=" + token
    except (HTTPException, OSError):
        return None


def wait_for_panel(settings):
    deadline = time.monotonic() + 100
    while time.monotonic() < deadline:
        if url := panel_url(settings):
            return url
        time.sleep(0.3)
    raise GatewayError("service_start_timeout", 503)


def existing_panel():
    config = data_directory() / "settings.json"
    path = service_file()
    if not config.is_file() or config.is_symlink() or not path.is_file() or path.is_symlink():
        return None
    if path.read_bytes() != plistlib.dumps(agent(LABEL, config.parent, config)):
        return None
    settings = Settings.from_file(config)
    if settings.runtime_dir != config.parent / "secure":
        return None
    return panel_url(settings)


def start(resources, install=False):
    if url := existing_panel():
        return url
    config = prepare(resources, install)
    return wait_for_panel(register(config))


def source(action):
    import webbrowser

    settings = Settings()
    label = "app.localprivacy.source." + hashlib.sha256(os.fsencode(Path.cwd())).hexdigest()[:16]
    target = f"gui/{os.getuid()}/{label}"
    if action in {"stop", "restart"}:
        unload(target)
        if panel_url(settings):
            raise GatewayError("source_unmanaged", 409)
        if action == "stop":
            print("Фоновая служба этого проекта остановлена.")
            return
    url = None if action == "restart" else panel_url(settings)
    if action == "status":
        require(url, "source_unavailable", 503)
        print("Шлюз отвечает на " + settings.base_url)
        return
    if not url:
        require(Path(settings.model_path, "manifest.json").is_file(), "model_install_required")
        path = settings.runtime_dir.resolve() / (label + ".plist")
        load_agent(path, agent(label, Path.cwd()))
        url = wait_for_panel(settings)
    if control("print", target) == 0:
        print("Остановить фоновую службу проекта можно командой ./start.command --source stop")
    else:
        print("Открываем панель шлюза, запущенного вручную.")
    require(webbrowser.open(url), "browser_unavailable", 503)


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--resources", type=Path)
    mode.add_argument("--source", choices=("start", "status", "stop", "restart"))
    parser.add_argument("--install-model", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    try:
        if args.source:
            source(args.source)
            return
        if args.check:
            url = existing_panel()
            require(url, "service_unavailable", 503)
        else:
            url = start(args.resources.resolve(), args.install_model)
        print(json.dumps({"url": url}))
    except GatewayError as exc:
        if args.source:
            messages = {
                "model_install_required": "Установите GLiNER командой .venv/bin/privacy-gateway download-model",
                "gateway_identity_unverified": "На порту 8765 отвечает другая служба. Проверьте запущенные копии шлюза.",
                "source_unmanaged": "Остановите вручную запущенный шлюз в его терминале.",
                "source_unavailable": "Шлюз проекта не отвечает.",
                "browser_unavailable": "Откройте панель командой .venv/bin/privacy-gateway ui",
            }
            print(messages.get(exc.code, "Ошибка запуска шлюза. " + exc.code), file=sys.stderr)
        else:
            print(json.dumps({"error": exc.code}))
        raise SystemExit(1) from None
    except Exception:
        print(json.dumps({"error": "desktop_start_failed"}))
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
