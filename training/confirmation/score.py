import gzip
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
from panel import digest, norm

ARMS = ("hard", "one", "dual", "one_shuffle", "one_pair", "dual_shuffle", "dual_pair")
SEEDS = (42, 43, 44)
FIXED = "dual_pair-42"


def read(p):
    return json.loads(p.read_text())


def verify(p, h):
    if digest(p.read_bytes()) != h:
        raise ValueError(p)


def masks(r, p):
    x = bytearray(len(r["text"]))
    for a, b in p["bounds"]:
        if not 0 <= a < b <= len(x):
            raise ValueError("bad interval")
        x[a:b] = b"1" * (b - a)
    return x


def event(r, p):
    mask = masks(r, p)
    gold = bytearray(len(mask))
    bad = "error" in p
    common = secret = miss = leak = anymiss = 0
    for s in r["spans"]:
        a, b = s["start"], s["end"]
        gold[a:b] = b"1" * (b - a)
        fail = int(bad or 0 in mask[a:b])
        anymiss |= fail
        if s["label"] != "OTHER":
            common = 1
            miss |= fail
        if s["label"] == "SECRET":
            secret = 1
            leak |= fail
    unmarked = gold.count(0)
    extra = sum(1 for m, g in zip(mask, gold, strict=True) if m and not g)
    return dict(
        n=1,
        positive=common,
        miss=miss,
        secret=secret,
        leak=leak,
        errors=int(bad),
        unmarked=unmarked,
        extra=extra,
        clean=int(not r["spans"]),
        touched=int(not r["spans"] and any(mask)),
        all_positive=int(bool(r["spans"])),
        all_miss=anymiss,
        calls=int(p.get("called", False)),
    )


def summary(rows, pred):
    totals = defaultdict(int)
    times = []
    for r in rows:
        p = pred[r["id"]]
        times.append(p["ms"])
        for k, v in event(r, p).items():
            totals[k] += v
    for k, n, d in [
        ("miss_rate", "miss", "positive"),
        ("excess", "extra", "unmarked"),
        ("secret_rate", "leak", "secret"),
        ("all_rate", "all_miss", "all_positive"),
    ]:
        totals[k] = totals[n] / totals[d] if totals[d] else None
    totals["p50_ms"], totals["p95_ms"] = map(float, np.percentile(times, [50, 95]))
    return dict(totals)


def col(r):
    return r.get("scenario_family") or r["group"]


def pairs(rows, pred):
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["pair_id"]].append(r)
    result = {}
    for k, v in grouped.items():
        a, b = sorted(v, key=lambda x: -len(x["spans"]))
        left, right = pred[a["id"]], pred[b["id"]]
        hit = not any("error" in p for p in (left, right))
        for r, p in ((a, left), (b, right)):
            mask = masks(r, p)
            hit &= all(0 not in mask[s["start"] : s["end"]] for s in r["spans"])
        public = masks(b, right)
        surfaces = {a["text"][s["start"] : s["end"]] for s in a["spans"] if s["label"] != "SECRET"}
        for value in surfaces:
            matches = list(re.finditer(re.escape(value), b["text"]))
            if not matches:
                raise ValueError("unmatched changed entity")
            hit &= not any(any(public[m.start() : m.end()]) for m in matches)
        result[k] = (col(a), int(hit))
    return result


def interval(samples):
    return [float(v) for v in np.quantile(samples, [0.025, 0.975])]


def bootstrap(groups):
    v = np.array([groups[k] for k in sorted(groups)], dtype=float)
    rng = np.random.default_rng(42)
    return np.concatenate([v[rng.integers(len(v), size=(50, len(v)))].sum(1) for _ in range(40)])


def compare(rows, a, b):
    groups = defaultdict(lambda: np.zeros(9))
    wins = losses = 0
    for r in rows:
        x, y = [event(r, p[r["id"]]) for p in (a, b)]
        wins += x["miss"] < y["miss"]
        losses += x["miss"] > y["miss"]
        groups[col(r)] += np.array(
            [
                x["positive"],
                x["miss"] - y["miss"],
                x["unmarked"],
                x["extra"] - y["extra"],
                x["secret"],
                x["leak"] - y["leak"],
                x["miss"],
                y["miss"],
                x["errors"] + y["errors"],
            ]
        )
    t = np.sum(list(groups.values()), axis=0)
    res = bootstrap(groups)
    out = dict(
        clusters=len(groups),
        wins=wins,
        losses=losses,
        positive_clusters=sum(bool(v[0] > 0) for v in groups.values()),
        max_cluster_positives=int(max(v[0] for v in groups.values())),
    )
    for tag, i in [("miss", 0), ("excess", 2), ("secret", 4)]:
        valid = res[:, i] > 0
        if t[i]:
            out[tag] = dict(
                delta_pp=100 * t[i + 1] / t[i],
                ci_pp=interval(100 * res[valid, i + 1] / res[valid, i]),
                draws=int(valid.sum()),
            )
    out["conditions"] = dict(
        relative=bool(t[7] > 0 and t[6] <= 0.9 * t[7]),
        interval=out["miss"]["ci_pp"][1] < 0,
        excess=bool(out["excess"]["delta_pp"] <= 0.5),
        credentials=bool(t[4] > 0 and t[5] <= 0),
        valid=not bool(t[8]),
    )
    out["passed"] = all(out["conditions"].values())
    return out


def factorial(rows, cache):
    scores = {}
    joint = {}
    for tag, p in cache.items():
        joint[tag] = pairs(rows, p)
        scores[tag] = dict(
            summary(rows, p), paired=sum(v[1] for v in joint[tag].values()), pairs=len(joint[tag])
        )
    avg = {
        arm: {
            k: mean(scores[f"{arm}-{s}"][k] for s in SEEDS)
            for k in ("paired", "excess", "leak", "miss", "touched")
        }
        for arm in ARMS
    }
    control = max(ARMS[:-1], key=lambda arm: avg[arm]["paired"])
    g = defaultdict(lambda: np.zeros(7))
    for k, (cluster, _) in joint[FIXED].items():

        def diff(t, s):
            return joint[f"{t}_pair-{s}"][k][1] - joint[f"{t}_shuffle-{s}"][k][1]

        g[cluster] += np.array(
            [1]
            + [diff("dual", s) - diff("one", s) for s in SEEDS]
            + [diff("dual", s) for s in SEEDS]
        )
    boot = bootstrap(g)
    t = np.sum(list(g.values()), axis=0)
    out = dict(control=control, clusters=len(g), pairs=int(t[0]), by_seed=scores, means=avg)
    for name, i in (("interaction", 1), ("direct", 4)):
        rate = t[i : i + 3] * 100 / t[0]
        out[name] = dict(
            seed_pp=rate.tolist(),
            mean_pp=float(rate.mean()),
            ci_pp=interval(100 * boot[:, i : i + 3].mean(1) / boot[:, 0]),
        )
    out["conditions"] = dict(
        positive=out["interaction"]["ci_pp"][0] > 0,
        consistent=min(out["interaction"]["seed_pp"]) > 0,
        direct=out["direct"]["mean_pp"] > 0,
        secret=avg["dual_pair"]["leak"] <= avg[control]["leak"],
        excess=avg["dual_pair"]["excess"] <= avg[control]["excess"] + 0.005,
    )
    out["passed"] = all(out["conditions"].values())
    return out


def main(base, dev):
    lock = read(Path(__file__).with_name("lock.json"))
    panel = read(Path(__file__).with_name("panel.json"))
    verify(base / "gold.jsonl", panel["gold"])
    verify(dev, "80615224e591bcf0cf8a2cb824ee7a5270543d4d5c114ad7bb87c35d112c3d40")
    evidence = base / "evidence"
    weights = base / "artifacts"
    verify(weights / "trained.json", lock["set"])
    verify(weights / f"{FIXED}.safetensors", lock["weights"])
    probe = read(evidence / "probe.json")
    verify(weights / "vocab.json", probe["vocab"])
    verify(Path(__file__).with_name("infer.py"), lock["published_infer"])
    if (
        probe["opf"] != lock["opf"]
        or probe["snapshot"] != lock["set"]
        or read(weights / "trained.json")[FIXED + ".safetensors"] != lock["weights"]
    ):
        raise ValueError("unlocked model")
    final = read(evidence / "blind-complete.json")
    if (
        final["inputs"] != panel["blind"]
        or probe["source"] not in (lock["infer"], lock["published_infer"])
    ):
        raise ValueError("freeze")
    for name, h in final["predictions"].items():
        verify(evidence / name, h)

    def pred(name, rows):
        f = evidence / f"{name}.jsonl.gz"
        meta = read(evidence / f"{name}.json")
        if meta["digest"] != final["predictions"][f.name]:
            raise ValueError(name)
        with gzip.open(f, "rt") as stream:
            outputs = list(map(json.loads, stream))
        d = {p["id"]: p for p in outputs}
        if len(d) != len(rows) or len(outputs) != len(rows) or d.keys() != {r["id"] for r in rows}:
            raise ValueError(name)
        return d

    development = list(map(json.loads, dev.read_text().splitlines()))
    gold = list(map(json.loads, (base / "gold.jsonl").read_text().splitlines()))
    java = [r for r in gold if r["language"] == "java" and not r["excluded"]]
    mapping = {}
    for r in java:
        if mapping.setdefault(norm(r["text"]), r["group"]) != r["group"]:
            raise ValueError("normalized duplicate crosses cluster")
    twins = [r for r in gold if "pair_id" in r]
    challenger = pred("blind-" + FIXED, gold)
    reference = pred("blind-opf", gold)
    result = dict(
        java=dict(
            student=summary(java, challenger),
            opf=summary(java, reference),
            contrast=compare(java, challenger, reference),
        )
    )
    tags = [f"{a}-{s}" for a in ARMS for s in SEEDS]
    devout = {tag: pred("dev-" + tag, development) for tag in tags}
    extra = {tag: pred("stress-" + tag, twins) if tag != FIXED else challenger for tag in tags}
    result["dev"] = factorial(development, devout)
    result["stress"] = factorial(twins, extra)
    result["languages"] = {}
    for lang in ("en", "ru", "mixed"):
        subset = [r for r in twins if r["language"] == lang]
        result["languages"][lang] = {
            n: dict(summary(subset, d), paired=sum(v[1] for v in pairs(subset, d).values()))
            for n, d in [("student", challenger), ("opf", reference)]
        }
    routing = {k: pred(k, development) for k in ("route", "matched", "always", "edges")}
    routing["never"] = devout[FIXED]
    valid = all(
        "called" in r and "error" not in r
        for k in ("route", "matched")
        for r in routing[k].values()
    )
    result["routing_valid"] = valid and sum(r["called"] for r in routing["route"].values()) == sum(
        r["called"] for r in routing["matched"].values()
    )
    result["route"] = {
        k: dict(summary(development, d), paired=sum(v[1] for v in pairs(development, d).values()))
        for k, d in routing.items()
    }
    result["route_contrast"] = (
        compare(development, routing["route"], routing["matched"])
        if result["routing_valid"]
        else None
    )
    (base / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(result["java"])
    print([(k, result[k]["interaction"], result[k]["passed"]) for k in ("dev", "stress")])


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
