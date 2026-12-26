import argparse
import base64
import json
import os
import subprocess
import sys
import webbrowser
from pathlib import Path

import httpx

from .config import Settings


def local_client(settings):
    token = (settings.runtime_dir / "admin-token").read_text().strip()
    return httpx.Client(
        base_url=settings.base_url,
        headers={"x-gateway-token": token},
        trust_env=False,
        timeout=30,
    )


def main():
    parser = argparse.ArgumentParser(prog="privacy-gateway")
    parser.add_argument("--config")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("serve")
    commands.add_parser("ui")
    commands.add_parser("status")
    commands.add_parser("doctor")
    commands.add_parser("download-model")
    session = commands.add_parser("session")
    session.add_argument("--profile", choices=["contacts", "project"], default="contacts")
    launch = commands.add_parser("launch")
    launch.add_argument("client", choices=["codex", "claude", "opencode"])
    launch.add_argument("--model", required=True)
    launch.add_argument("--profile", choices=["contacts", "project"], default="contacts")
    backup = commands.add_parser("restore-backup")
    backup.add_argument("connection_id")
    backup.add_argument("--output", type=Path, required=True)
    argv = sys.argv[1:]
    separator = argv.index("--") if "--" in argv else len(argv)
    args = parser.parse_args(argv[:separator])
    client_args = argv[separator + 1 :]
    if client_args and args.command != "launch":
        parser.error("Extra client arguments apply only to launch")
    settings = Settings.from_file(args.config)
    if args.command == "restore-backup":
        from .storage import SecureState, atomic_write

        state = SecureState(settings.runtime_dir)
        saved = state.get("installations", args.connection_id)
        if saved is None or args.output.exists():
            parser.error("Saved backup is missing or the output already exists")
        atomic_write(args.output, base64.b64decode(saved["original"]))
        print(str(args.output.resolve()))
        return
    if args.command == "serve":
        import uvicorn

        from .app import create_app

        print("Local Privacy Gateway: " + settings.base_url)
        print("Open the panel with: privacy-gateway ui")
        desktop = bool(os.getenv("LOCAL_PRIVACY_VERSION")) and not os.getenv("LOCAL_PRIVACY_SOURCE")
        uvicorn.run(
            create_app(settings, background_model=desktop and settings.detector == "gliner"),
            host=settings.host,
            port=settings.port,
            access_log=False,
            log_level="warning",
        )
    elif args.command == "download-model":
        from .assets import download_model

        print(json.dumps(download_model(settings.model_path), indent=2))
    elif args.command == "ui":
        token = (settings.runtime_dir / "admin-token").read_text().strip()
        webbrowser.open(settings.base_url + "/#token=" + token)
    else:
        with local_client(settings) as client:
            if args.command in {"status", "doctor"}:
                response = client.get("/api/status")
                response.raise_for_status()
                report = response.json()
                if args.command == "doctor":
                    report["installed_clients"] = client.get("/api/integrations").json()
                    report["cloud_requests_sent"] = False
                print(json.dumps(report, indent=2, ensure_ascii=False))
                return
            response = client.post("/api/sessions", json={"profile": args.profile})
            response.raise_for_status()
            value = response.json()
            if args.command == "session":
                print(json.dumps(value, indent=2))
                return
            env = dict(os.environ)
            for key in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
                env.pop(key, None)
            address = settings.base_url
            if args.client == "codex":
                env["PRIVACY_GATEWAY_SESSION"] = value["token"]
                options = {
                    "model_provider": "privacy_gateway",
                    "model": args.model,
                    "model_providers.privacy_gateway.name": "Local Privacy Gateway",
                    "model_providers.privacy_gateway.base_url": address + "/v1",
                    "model_providers.privacy_gateway.env_key": "PRIVACY_GATEWAY_SESSION",
                    "model_providers.privacy_gateway.wire_api": "responses",
                    "model_providers.privacy_gateway.requires_openai_auth": False,
                    "model_providers.privacy_gateway.supports_websockets": False,
                    "web_search": "disabled",
                }
                command = ["codex"]
                for key, setting in options.items():
                    command.extend(["-c", key + "=" + json.dumps(setting)])
            elif args.client == "claude":
                env.update(
                    ANTHROPIC_BASE_URL=address,
                    ANTHROPIC_AUTH_TOKEN=value["token"],
                    CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1",
                    ENABLE_TOOL_SEARCH="false",
                )
                command = ["claude", "--model", args.model]
            else:
                env["OPENCODE_CONFIG_CONTENT"] = json.dumps(
                    {
                        "provider": {
                            "local_privacy": {
                                "npm": "@ai-sdk/openai",
                                "name": "Local Privacy",
                                "options": {"baseURL": address + "/v1", "apiKey": value["token"]},
                                "models": {args.model: {"name": args.model}},
                            }
                        },
                        "model": "local_privacy/" + args.model,
                        "small_model": "local_privacy/" + args.model,
                        "enabled_providers": ["local_privacy"],
                    }
                )
                command = ["opencode"]
            rest = client_args
            print(
                "API text filtering is active. Shell, MCP and other client network traffic are outside this gateway.",
                file=sys.stderr,
            )
            try:
                result = subprocess.run(command + rest, env=env)
            finally:
                client.delete("/api/session", headers={"x-session-token": value["token"]})
            raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
