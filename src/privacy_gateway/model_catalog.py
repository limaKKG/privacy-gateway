import json
import math
import os
import re
from dataclasses import dataclass

HUB_RELEASE = os.environ.get("LPG_MODEL_RELEASE", "")
ENCODER = (
    "https://huggingface.co/jhu-clsp/mmBERT-small/resolve/abc32620dd4f6ab06f5fbe905dc25f310618e09f"
)
SHARED = {
    "config.json": (1187, "3b0eea47c4734682370b66dbd73d655f1100387f683d7c69015f33aa1bac1be9"),
    "special_tokens_map.json": (
        636,
        "baec30ea10906f16adb8c18af7a34023002c1746542612b8b41c9f09e1351351",
    ),
    "tokenizer.json": (
        17525329,
        "197d4cc5406ee12cc50c8b5511f2393cc32d9db321545979ce041c1199178356",
    ),
    "tokenizer_config.json": (
        46440,
        "ea349495764b24570b4560fe2e4a557e5c0a47e6bce782c2409b1d6445cf8633",
    ),
}
WEIGHTS = {
    "s04": (562735724, "c5e9e73b2ae3dc57cf57e20446a42488fc04d71706de11cdcfb48153fe8cf1a6"),
    "r05": (562735724, "2091498cce6ef920e8913a3dbe297eb96cabdb4876a6d1caa69af49c5956d3e2"),
    "t01": (648036, "817b8eea0760ba62d687a818ab669c0bf88bd903bad07d27b5e796b8b06d7abc"),
}


RELEASE_PIN = re.compile(r"([\w-]+/[\w-]+(?:\.[\w-]+)*)@([0-9a-f]{40})", re.ASCII)


@dataclass(frozen=True)
class ModelSource:
    release: str = ""
    private: bool = False
    invalid: bool = False


def packages(release):
    target = RELEASE_PIN.fullmatch(release)
    base = f"https://huggingface.co/{target[1]}/resolve/{target[2]}" if target else None
    shared = {file: (*pin, f"{ENCODER}/{file}") for file, pin in SHARED.items()}
    return {
        key: {
            "weights.safetensors": (*pin, f"{base}/{key}/weights.safetensors" if base else None),
            **(shared if key != "t01" else {}),
        }
        for key, pin in WEIGHTS.items()
    }


PACKAGES = packages(HUB_RELEASE)
MODELS = {
    "gliner": (
        "Стандартная",
        "GLiNER",
        "По умолчанию",
        "Для переписки и повседневных задач.",
        None,
    ),
    "s04": (
        "Тщательная",
        "Gateway Cover · S04",
        "Меньше пропусков",
        "Лучше находит секреты в коде.",
        "Может скрыть лишнее, особенно в русском тексте.",
    ),
    "r05": (
        "Бережная",
        "Gateway Select · R05",
        "Меньше замен",
        "Реже меняет код, где нет секретов.",
        "Часто пропускает личные данные в русском тексте.",
    ),
    "t01": (
        "Быстрая",
        "Gateway Flash · T01",
        "Минимум задержки",
        "Для быстрых проб на тестовых текстах.",
        "Часто пропускает секреты. Не используйте для личных данных.",
    ),
}


def comparison(root):
    path = root / "comparison.json"
    try:
        if path.is_file() and not path.is_symlink() and path.stat().st_size <= 4096:
            with path.open("rb") as source:
                data = json.loads(source.read(4097))
            if isinstance(data, dict):
                return data
    except (OSError, ValueError, RecursionError):
        pass
    return {}


def describe(model_id, report):
    name, technical_name, tag, description, warning = MODELS[model_id]
    metrics = report.get(model_id)
    metrics = metrics if isinstance(metrics, dict) else {}
    latency = metrics.get("latency_ms")
    valid = type(latency) in (float, int) and 0 < latency <= 60000 and math.isfinite(latency)
    size = sum(item[0] for item in PACKAGES.get(model_id, {}).values())
    row = {
        "id": model_id,
        "name": name,
        "technical_name": technical_name,
        "tag": tag,
        "description": description,
        "warning": warning,
        "experimental": model_id != "gliner",
        "caution": "Часто пропускает секреты." if model_id == "t01" else None,
        "size_bytes": size or 1176513655,
        "latency_ms": latency if valid else None,
    }
    for count, total in (("missed", "total"), ("clean_changed", "clean_total")):
        n, m = metrics.get(count), metrics.get(total)
        valid = type(n) is int and type(m) is int and 0 <= n <= m <= 10_000_000 and m > 0
        row[count], row[total] = (n, m) if valid else (None, None)
    return row
