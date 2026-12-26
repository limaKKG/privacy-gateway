import json
import re
import unicodedata

from .representation import exact_occurrences, unique_object
from .sources import TRAIN_LABELS

PATH = "PRIVATE_LOCATION_OR_PATH"
MODES = ("items", "reconcile", "fallback", "corroborated", "combined")
_CANDIDATE = re.compile(r"""(?:^|[\s"'=([{<])(?P<path>/(?!/)[^\s"'<>\[\](){},;:|\\`?#]+)""")
_PRIVATE = frozenset(
    {
        "private",
        "client",
        "clients",
        "customer",
        "customers",
        "confidential",
        "secret",
        "secrets",
        "internal",
        "клиенты",
        "личное",
        "закрытые",
        "персональные",
    }
)
_PUBLIC = frozenset({"public", "static", "examples", "sample", "samples", "docs", "общедоступные"})


_PUBLICATION = re.compile(
    r"\b(?:public\w*|publish\w*|опубликован\w*|общедоступн\w*|публичн\w*)\b", re.I
)
_EXAMPLE = re.compile(
    r"\b(?:tutorial|demo\w*|sample|example|учебн\w*|пример\w*|демонстрац\w*)\b", re.I
)


def public_example(text, start):
    context = re.split(r"[\n.!?;]", text[max(0, start - 96) : start])[-1]
    return bool(_PUBLICATION.search(context) and _EXAMPLE.search(context))


def private_paths(text, guarded=True):
    for match in _CANDIDATE.finditer(text):
        value = match["path"].rstrip(".!…")
        parts = value.casefold().strip("/").split("/")
        if len(parts) < 3 or any(s in {"", ".", ".."} for s in parts):
            continue
        folders = set(parts[:-1])
        if folders & _PUBLIC:
            continue
        home = parts[0] in {"users", "home"} and parts[1] not in {"shared", "guest"}
        if home or folders & _PRIVATE:
            start = match.start("path")
            if not guarded or not public_example(text, start):
                yield start, start + len(value)


def reconcile(surface, label, occurrence, candidates):
    if occurrence != 1:
        return None
    hint = unicodedata.normalize("NFC", surface)
    if len(hint) < 5 or (label != PATH and "/" not in hint):
        return None
    matches = [
        interval
        for interval, path in candidates.items()
        if path == hint
        or path.endswith("/" + hint.lstrip("/"))
        or (label == PATH and hint in path.split("/")[1:])
    ]
    return matches[0] if len(matches) == 1 else None


def rescue(text, prediction, mode="combined"):
    if mode not in MODES:
        raise ValueError("unknown rescue mode")
    raw = prediction.get("completion")
    error = prediction.get("parse_error")
    if (
        not isinstance(raw, str)
        or prediction.get("generation_hit_limit")
        or (error and not str(error).startswith("invalid_completion:"))
    ):
        return prediction.copy()
    if len(raw) > max(4096, len(text) * 128):
        return prediction.copy()
    try:
        items = json.loads(raw, object_pairs_hook=unique_object)
    except (ValueError, RecursionError):
        return prediction.copy()
    if not isinstance(items, list) or len(items) > max(32, len(text) * 2):
        return prediction.copy()
    candidates = (
        {
            (a, b): unicodedata.normalize("NFC", text[a:b])
            for a, b in private_paths(text, guarded=mode == "combined")
        }
        if mode != "items"
        else {}
    )
    selected, paths = set(), set()
    unresolved = 0
    for item in items:
        if not isinstance(item, dict) or set(item) != {"text", "occurrence", "label"}:
            return prediction.copy()
        surface, label, index = item["text"], item["label"], item["occurrence"]
        if (
            not isinstance(surface, str)
            or not surface
            or not isinstance(label, str)
            or (label not in TRAIN_LABELS or type(index) is not int or index < 1)
        ):
            return prediction.copy()
        positions = exact_occurrences(text, surface)
        if index <= len(positions):
            a = positions[index - 1]
            b = a + len(surface)
            selected.add((a, b, label))
            if mode in {"reconcile", "corroborated", "combined"} and label == PATH:
                paths.update((x, y) for x, y in candidates if x <= a < b <= y)
        else:
            match = (
                reconcile(surface, label, index, candidates)
                if mode in {"reconcile", "corroborated", "combined"}
                else None
            )
            if match:
                paths.add(match)
            else:
                unresolved += 1
    if mode in {"fallback", "combined"} or (
        mode == "corroborated"
        and any(
            label != PATH and all(b <= x or a >= y for x, y in candidates)
            for a, b, label in selected
        )
    ):
        paths.update(candidates)
    if error and not (selected or paths):
        return prediction.copy()
    selected = {
        (a, b, label)
        for a, b, label in selected
        if label != PATH or not any(x <= a < b <= y for x, y in paths)
    }
    selected.update((a, b, PATH) for a, b in paths)
    spans = [dict(start=a, end=b, label=label) for a, b, label in sorted(selected)]
    return dict(
        prediction,
        spans=spans,
        parse_error=None,
        original_parse_error=error,
        unresolved_items=unresolved,
        rescue_mode=mode,
    )
