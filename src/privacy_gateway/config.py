import json
import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Settings:
    host: str = "127.0.0.1"
    port: int = 8765
    detector: str = "gliner"
    model_path: str = "models/gliner-pii"
    threshold: float = 0.5
    device: str = "cpu"
    threads: int = 4
    max_body_bytes: int = 4_194_304
    max_text_chars: int = 500_000
    max_response_bytes: int = 8_388_608
    max_tool_bytes: int = 262_144
    session_ttl: int = 86400
    max_sessions: int = 32
    max_bindings: int = 4096
    max_binding_chars: int = 1_000_000
    queue_size: int = 4
    request_timeout: float = 120.0
    detector_timeout: float = 45.0
    persist_sessions: bool = True
    runtime_dir: Path = field(default_factory=lambda: Path(".runtime"))
    openai_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    anthropic_key: str = field(default_factory=lambda: os.getenv("ANTHROPIC_API_KEY", ""))
    private_literals: list[str] = field(default_factory=list)
    tool_restoration: dict[str, list[str]] = field(default_factory=dict)

    @property
    def base_url(self):
        host = "[::1]" if self.host == "::1" else self.host
        return f"http://{host}:{self.port}"

    @classmethod
    def from_file(cls, path=None):
        data = json.loads(Path(path).read_text()) if path else {}
        allowed = set(cls.__dataclass_fields__) - {"openai_key", "anthropic_key"}
        if set(data) - allowed:
            raise ValueError("Unknown configuration keys")
        if "runtime_dir" in data:
            data["runtime_dir"] = Path(data["runtime_dir"])
        result = cls(**data)
        if result.host not in {"127.0.0.1", "::1"}:
            raise ValueError("Only a loopback listener is supported")
        if result.detector not in {"gliner", "rules"}:
            raise ValueError("Unknown detector")
        if not 0 < result.threshold < 1:
            raise ValueError("Invalid threshold")
        if not isinstance(result.port, int) or not 1 <= result.port <= 65535:
            raise ValueError("Invalid port")
        if (
            result.device not in {"cpu", "cuda", "mps"}
            or result.request_timeout <= 0
            or result.detector_timeout <= 0
            or not isinstance(result.persist_sessions, bool)
        ):
            raise ValueError("Invalid runtime configuration")
        if not isinstance(result.private_literals, list) or any(
            not isinstance(x, str) or not x for x in result.private_literals
        ):
            raise ValueError("Private literals must be nonempty strings")
        if not isinstance(result.tool_restoration, dict) or any(
            not isinstance(name, str)
            or not isinstance(paths, list)
            or any(not isinstance(path, str) or not path.startswith("/") for path in paths)
            for name, paths in result.tool_restoration.items()
        ):
            raise ValueError("Tool restoration requires named JSON pointers")
        for name in (
            "max_body_bytes",
            "max_text_chars",
            "max_response_bytes",
            "max_tool_bytes",
            "session_ttl",
            "max_sessions",
            "max_bindings",
            "max_binding_chars",
            "queue_size",
            "threads",
        ):
            if not isinstance(getattr(result, name), int) or getattr(result, name) < 1:
                raise ValueError("Limits must be positive integers")
        return result
