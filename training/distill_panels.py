import re
import sys
from collections import Counter
from pathlib import Path

from training.distill_data import (
    BASE,
    EXTRACTION,
    OUT,
    POLICY,
    SECOND,
    THIRD,
    V1,
    checked,
    key,
    mixture,
    norm,
    order,
    read,
    rows,
    sha,
    train,
    write,
)

EXTERNAL = {
    "nemotron": "ablation/nemotron-dev.jsonl.gz",
    "gretel": "canonical/dev.jsonl.gz",
    "alrosait": "auxiliary/alrosait-dev.jsonl.gz",
}


def skeleton(r):
    text = list(r["text"])
    for s in r["spans"]:
        text[s["start"] : s["end"]] = ["\x01"] * (s["end"] - s["start"])
    return re.sub(r"\d+", "#", re.sub("\x01+", "@", norm("".join(text))))


def surfaces(r):
    return {norm(r["text"][s["start"] : s["end"]]) for s in r["spans"] + r.get("entity_spans", [])}


def panels(second=False, third=False):
    past = [
        V1 / "review/samples.jsonl.gz",
        Path("data/research-common-pilot/canonical/dev.jsonl.gz"),
    ]
    exposed = [r for p in past for r in rows(p)]
    for name in ("gliner", "rules"):
        p = Path(f"runs/baseline-{name}-dev-120.json")
        past.append(p)
        exposed.extend(read(p)["cases"])
    old = {r[k] for r in exposed for k in ("id", "group_id")}
    fitting = train()
    target = mixture() if second else fitting
    external = {"nemotron": EXTERNAL["nemotron"]} if second else EXTERNAL
    if second:
        past.extend([OUT / "ids.json", EXTRACTION / "canonical/train.jsonl.gz"])
        if third:
            past.append(SECOND / "ids.json")
        for stage in (OUT, SECOND) if third else (OUT,):
            earlier = set(read(stage / "ids.json")["nemotron"])
            prior = [r for r in checked(V1, EXTERNAL["nemotron"], "dev") if r["id"] in earlier]
            if (
                len(prior) != 1024
                or order(sorted(prior, key=key))
                != read(stage / "panels.json")["sources"]["nemotron"]["order"]
            ):
                raise ValueError("Prior groups changed")
            old.update(r[k] for r in prior for k in ("id", "group_id"))
        fitting = fitting + target[4080:]
    seen = {r[k] for r in fitting for k in ("id", "group_id")}
    raw = {norm(r["text"]) for r in fitting}
    templates = {skeleton(r) for r in fitting}
    values = set().union(*(surfaces(r) for r in fitting))
    inputs = past + [
        BASE / "data/train.jsonl",
        POLICY / "canonical/train.jsonl.gz",
        BASE / "data/dev.jsonl",
        POLICY / "subsets/balanced-dev.jsonl.gz",
        *(V1 / p for p in external.values()),
    ]
    stats = dict(inputs={str(p): sha(p) for p in inputs}, train_order=order(target), sources={})
    result = {}
    for name, path in external.items():
        valid = []
        counts = Counter()
        for r in checked(V1, path, "dev"):
            if name == "gretel" and r["source"] != "gretelai/gretel-pii-masking-en-v1":
                continue
            counts["initial"] += 1
            if {r["id"], r["group_id"]} & old:
                counts["history"] += 1
            elif {r["id"], r["group_id"]} & seen or norm(r["text"]) in raw:
                counts["seen"] += 1
            elif skeleton(r) in templates:
                counts["template"] += 1
            elif surfaces(r) & values:
                counts["surface"] += 1
            else:
                valid.append(r)
        counts["eligible"] = len(valid)
        result[name] = sorted(valid, key=key)[:1024]
        stats["sources"][name] = dict(counts)
    result["code"] = list(checked(BASE, "data/dev.jsonl", "dev"))
    result["policy"] = list(checked(POLICY, "subsets/balanced-dev.jsonl.gz", "dev"))
    for name, group in result.items():
        if not group or len(set(r["id"] for r in group)) != len(group):
            raise ValueError(name)
        stats["sources"].setdefault(name, {}).update(
            docs=len(group),
            positive=sum(bool(r["spans"]) for r in group),
            groups=len(set(r["group_id"] for r in group)),
            order=order(group),
            sources=dict(Counter(r["source"] for r in group)),
            labels=dict(Counter(r["label_scope"] for r in group)),
            languages=dict(Counter(r["language"] for r in group)),
            max_length=max(len(r["text"]) for r in group),
        )
    return result, stats


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["d1"], ["d2"], ["d3"]):
        raise ValueError("use d1, d2 or d3")
    third = sys.argv[1:] == ["d3"]
    second = third or sys.argv[1:] == ["d2"]
    dest = THIRD if third else SECOND if second else OUT
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "panels.json").exists():
        raise FileExistsError("choose a fresh DISTILL_ROOT")
    data, meta = panels(second, third)
    write(dest / "panels.json", meta)
    write(dest / "ids.json", {name: [r["id"] for r in group] for name, group in data.items()})
    print(meta["sources"])
