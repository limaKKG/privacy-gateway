import gzip
import json
import random
import sys
import time

import numpy as np
import torch
from safetensors.torch import load_file

from training.distill_cpu import ARMS, SEEDS, Student, encode
from training.distill_data import OUT, SECOND, THIRD, read, sha, write
from training.distill_panels import EXTERNAL, panels


def predict(model, vocab, text):
    z = model(encode(text, vocab).unsqueeze(0))[0].numpy()
    if not np.isfinite(z).all():
        raise ValueError("invalid logit")
    return np.flatnonzero(np.diff(z >= 0, prepend=False, append=False)).reshape(-1, 2).tolist()


def measure(r, bounds):
    n = len(r["text"])
    gold = np.zeros(n, dtype=bool)
    mask = np.zeros(n, dtype=bool)
    for a, b in bounds:
        mask[a:b] = True
    missed = secret = leak = 0
    for s in r["spans"]:
        a, b = s["start"], s["end"]
        gold[a:b] = True
        bad = not mask[a:b].all()
        missed += bad
        if s["label"] == "SECRET":
            secret = 1
            leak |= bad
    return dict(
        chars=n,
        marked=int(gold.sum()),
        hidden=int(mask.sum()),
        extra=int((mask & ~gold).sum()),
        uncovered=int((gold & ~mask).sum()),
        positive=int(bool(r["spans"])),
        miss=int(missed > 0),
        secrets=secret,
        secret_miss=leak,
        clean_hit=int(not r["spans"] and mask.any()),
    )


def summary(scores, partial):
    total = {k: sum(r[k] for r in scores) for k in scores[0]}
    total.update(
        docs=len(scores),
        miss_rate=total["miss"] / total["positive"],
        recall=1 - total["uncovered"] / total["marked"],
        mask_rate=total["hidden"] / total["chars"],
        secret_rate=total["secret_miss"] / total["secrets"] if total["secrets"] else None,
        excess=None if partial else total["extra"] / total["chars"],
        excess_unmarked=None if partial else total["extra"] / (total["chars"] - total["marked"]),
    )
    if partial:
        for k in ("extra", "clean_hit", "secret_miss", "secrets"):
            del total[k]
    return total


def compare(data, by_arm, arms, sources, refs):
    rng = np.random.default_rng(42)
    boot = np.zeros((2000, len(arms)))
    point = np.zeros(len(arms))
    for source in sources:
        groups = {}
        for i, r in enumerate(data[source]):
            if r["spans"]:
                v = groups.setdefault(r["group_id"], np.zeros(len(arms) + 1))
                v[0] += 1
                for j, arm in enumerate(arms, 1):
                    v[j] += sum(by_arm[f"{arm}-{s}"][source][i]["miss"] for s in SEEDS) / len(SEEDS)
        values = np.stack(list(groups.values()))
        point += values[:, 1:].sum(0) / values[:, 0].sum() / len(sources)
        for start in range(0, len(boot), 100):
            batch = values[rng.integers(len(values), size=(100, len(values)))].sum(1)
            boot[start : start + 100] += batch[:, 1:] / batch[:, :1] / len(sources)
    return {
        arm: dict(
            control=arms[refs[j]],
            macro=float(point[j]),
            delta_pp=float(100 * (point[j] - point[refs[j]])),
            ci_pp=np.quantile(100 * (boot[:, j] - boot[:, refs[j]]), [0.025, 0.975]).tolist(),
        )
        for j, arm in enumerate(arms)
    }


def aggregate(data, by_arm, arms, second, third=False):
    per_run = {
        tag: {k: summary(v, k == "alrosait") for k, v in scores.items()}
        for tag, scores in by_arm.items()
    }
    avg = {}
    for arm in arms:
        avg[arm] = {}
        for source in data:
            metrics = [per_run[f"{arm}-{s}"][source] for s in SEEDS]
            avg[arm][source] = {
                k: sum(m[k] for m in metrics) / len(SEEDS) if v is not None else None
                for k, v in metrics[0].items()
            }
    refs = (0, 0) if third else (0, 0, 1) if second else (0, 0, 0)
    primary = compare(data, by_arm, arms, ("nemotron",) if second else EXTERNAL, refs)
    for arm in arms[1:]:

        def delta(name, metric):
            return 100 * (avg[arm][name][metric] - avg[primary[arm]["control"]][name][metric])

        gates = {
            "upper": primary[arm]["ci_pp"][1] < 0,
            "code": delta("code", "miss_rate") <= 1,
        }
        if not second:
            gates["ru_volume"] = delta("alrosait", "mask_rate") <= 0.5
        for name in ("nemotron",) if second else ("gretel", "nemotron"):
            gates[name + "_secret"] = delta(name, "secret_rate") <= 0
            gates[name + "_excess"] = delta(name, "excess") <= 0.5
        if third:
            code = avg[arm]["code"]
            rate = delta("code", "clean_hit") / (code["docs"] - code["positive"])
            primary[arm]["clean_delta_pp"] = rate
            gates.update(
                upper=primary[arm]["ci_pp"][1] < 1,
                clean=rate <= -10,
                code_secret=delta("code", "secret_rate") <= 0,
            )
        primary[arm].update(gates=gates, promising=all(gates.values()))
    return dict(primary=primary, avg=avg, runs=per_run)


@torch.inference_mode()
def run(second=False, third=False):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    dest = THIRD if third else SECOND if second else OUT
    arms = ("margin", "context") if third else ("hard", "mix", "margin") if second else ARMS
    data, meta = panels(second, third)
    if (
        meta != read(dest / "panels.json")
        or meta["train_order"] != read((SECOND if second else OUT) / "cache.json")["order"]
    ):
        raise ValueError("panels changed")
    if (dest / "results.json").exists():
        raise FileExistsError("choose a fresh DISTILL_ROOT")
    vocab = read(dest / "vocab.json")
    by_arm, timings = {}, {}
    for seed in SEEDS:
        matched = set()
        initial = read(OUT / f"hard-{seed}.json")["initial"]
        for arm in arms:
            tag = f"{arm}-{seed}"
            location = OUT if arm == "hard" else SECOND if arm in ("mix", "margin") else dest
            path = location / f"{tag}.safetensors"
            receipt = read(path.with_suffix(".json"))
            if (
                receipt.get("shared", receipt["initial"]) != initial
                or read(location / "vocab.json") != vocab
            ):
                raise ValueError(tag)
            if not (second and arm == "hard"):
                matched.add(receipt["plan"])
            if (
                sha(path) != receipt["sha256"]
                or receipt["train_order"]
                != read((OUT if arm == "hard" or not second else SECOND) / "cache.json")["order"]
                or len(matched) > 1
            ):
                raise ValueError(tag)
            model = Student(len(vocab) + 2, arm == "context").eval()
            model.load_state_dict(load_file(path))
            by_arm[tag], timings[tag] = {}, {}
            for r in data["code"][:5]:
                predict(model, vocab, r["text"])
            with gzip.open(dest / f"{tag}.jsonl.gz", "wt") as f:
                for source, group in data.items():
                    seq = list(range(len(group)))
                    random.Random(42).shuffle(seq)
                    scores = [None] * len(seq)
                    times = []
                    for i in seq:
                        r = group[i]
                        start = time.perf_counter_ns()
                        bounds = predict(model, vocab, r["text"])
                        times.append((time.perf_counter_ns() - start) / 1e6)
                        scores[i] = measure(r, bounds)
                        f.write(json.dumps([source, r["id"], bounds]) + "\n")
                    by_arm[tag][source] = scores
                    timings[tag][source] = np.percentile(times, [50, 95]).tolist()
            print(tag, timings[tag]["code"], flush=True)
    results = aggregate(data, by_arm, arms, second, third)
    results["timings_ms"] = timings
    results["predictions"] = {tag: sha(dest / f"{tag}.jsonl.gz") for tag in by_arm}
    write(dest / "results.json", results)
    print(results["primary"])


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["d1"], ["d2"], ["d3"]):
        raise ValueError("use d1, d2 or d3")
    third = sys.argv[1:] == ["d3"]
    run(third or sys.argv[1:] == ["d2"], third)
