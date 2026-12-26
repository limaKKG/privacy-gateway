import argparse
import hashlib
import importlib
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path
from statistics import median

RELEASE = "6d6858602f2cc86bfc14a196791657f691631bc1fa9b19caa2439d626fa3392d"
SETTINGS = ("H0", "H4")
MODES = (("before", SETTINGS), ("pair", SETTINGS), ("after", SETTINGS[::-1]))


def hardware():
    row = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=memory.free,temperature.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=5,
    )
    free, temp = map(int, row.strip().split(","))
    return free, temp


def ready(root):
    free, temp = hardware()
    return free >= 20480 and temp < 78 and shutil.disk_usage(root).free >= 25 * 2**30


def series(folder):
    with (folder / "steps.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def compare_prefix(original, replay, n):
    left = series(original)
    right = series(replay)
    delta = {"loss": None, "gradient": None}
    for i in range(1, n + 1):
        a, b = next(left), next(right)
        keys = ("ids", "rates", "windows", "encoder_tokens", "codepoints", "step")
        if b["step"] != i or any(a[k] != b[k] for k in keys):
            raise ValueError("Unmatched prefix")
        for key in delta:
            if delta[key] is None and a[key] != b[key]:
                delta[key] = i
    if next(right, None) is not None:
        raise ValueError("Extra update")
    return delta


def probe(driver, folder, keys, fold):
    c = driver.lib
    if not ready(folder.parent):
        raise RuntimeError("Insufficient headroom for timing")
    folder.mkdir()
    configs = {}
    workers = []
    limit = time.time() + 480
    start = time.monotonic()
    try:
        for key in keys:
            original = driver.done[f"screen-{key}-f{fold}"]
            source = c.load(original / "receipt.json")
            cfg = driver.screens[f"screen-{key}-f{fold}"].copy()
            cfg["steps"] = cfg["eval_every"]
            out = folder / key
            argv = c.arguments(cfg, out, None, limit)
            configs[key] = original, source, out, argv
            with (folder / f"{key}.log").open("x") as log:
                workers.append(
                    subprocess.Popen(
                        [sys.executable, "-B", str(c.HERE / "adaptive.py"), *argv],
                        env=dict(os.environ, HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false"),
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    )
                )
        low, high = 2**20, 0
        while any(p.poll() is None for p in workers):
            free, temp = hardware()
            low, high = min(low, free), max(high, temp)
            if free < 4096 or temp >= 82 or time.time() > limit:
                raise RuntimeError("Timing safety stop")
            if any(p.poll() not in (None, 0) for p in workers):
                raise RuntimeError("Failed timing subprocess")
            time.sleep(1)
        if any(p.returncode for p in workers):
            raise RuntimeError("Failed timing subprocess")
        elapsed = time.monotonic() - start
    finally:
        for p in workers:
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()
    outcome = {}
    for key, (original, source, out, argv) in configs.items():
        r = c.validate(out, argv, driver.config, None)
        if (
            r["initial"] != source["initial"]
            or r["steps"] != r["args"]["eval_every"]
            or r["evaluations"] != 1
            or r["reload_delta"] > 1e-5
        ):
            raise ValueError("Invalid timing receipt")
        outcome[key] = dict(
            receipt_sha256=c.methods.sha(out / "receipt.json"),
            first_difference=compare_prefix(original, out, r["steps"]),
            metrics=r["best_metrics"],
            order=r["order_sha256"],
            reserved=r["peak_reserved"],
        )
    evidence = dict(seconds=elapsed, min_free_mib=low, max_c=high, runs=outcome)
    c.methods.dump(folder / "timing.json", evidence)
    return evidence


def assess(records):
    paired = records["pair"]
    times = [sum(x["seconds"] for x in records[mode]) for mode in ("before", "after")]
    speed = median(times) / paired["seconds"]
    reasons = []
    if min(times) / paired["seconds"] < 1.15:
        reasons.append("throughput")
    for key in SETTINGS:
        solo = [
            data["runs"][key]
            for mode in ("before", "after")
            for data in records[mode]
            if key in data["runs"]
        ]
        current = paired["runs"][key]
        runs = [*solo, current]
        if len(solo) != 2 or len({r["order"] for r in runs}) != 1:
            raise ValueError("Mismatched timing inputs")
        if max(r["reserved"] for r in runs) > 8 * 2**30:
            reasons.append(f"{key} memory")
        for field in ("score", "leak", "exact", "clean"):
            sign = 1 if field in ("score", "exact") else -1
            if sign * current["metrics"][field] < min(sign * s["metrics"][field] for s in solo):
                reasons.append(f"{key} {field}")
    return dict(passed=not reasons, reasons=reasons, speed=speed, serial_seconds=times)


def controls(driver, target):
    c = driver.lib
    target.mkdir()
    decisions = []
    for fold in (0, 1):
        records = {}
        for mode, keys in MODES:
            print(f"Timing fold {fold} {mode}", flush=True)
            if mode == "pair":
                records[mode] = probe(driver, target / f"f{fold}-pair", keys, fold)
            else:
                records[mode] = [
                    probe(driver, target / f"f{fold}-{mode}-{k}", (k,), fold) for k in keys
                ]
        decision = assess(records)
        decisions.append(decision)
        c.methods.dump(target / f"f{fold}.json", dict(records=records, decision=decision))
        if not decision["passed"]:
            break
    allowed = len(decisions) == 2 and all(r["passed"] for r in decisions)
    report = dict(
        release=driver.release,
        controller_sha256=c.methods.sha(Path(__file__)),
        screen_sha256=c.methods.sha(driver.root / "screen.json"),
        folds=decisions,
        paired=allowed,
    )
    c.methods.dump(target / "decision.json", report)
    print(json.dumps(report), flush=True)
    return allowed


def controller(c):
    class Promotion(c.Campaign):
        def __init__(self, args, config, release):
            super().__init__(args, config, release)
            self.lib = c
            self.screens = {}
            self.history = {}
            self.paired = False
            self.leaders = None
            self.timing = self.root.parent / "pair-controls"

        def begin(self):
            d = c.design
            screen = c.load(self.root / "screen.json")
            actual = {
                k: d.summary([self.history[f"screen-{k}-f{f}"] for f in d.FOLDS])
                for k in (*d.SFT, *d.SCRATCH)
            }
            if (
                len(self.history) != 30
                or actual != screen["screen"]
                or any(p.is_dir() and p.name not in self.history for p in self.root.iterdir())
            ):
                raise ValueError("Requires a clean, completed screen")
            self.leaders = d.rank({k: actual[k] for k in d.SFT})[:2]
            if len(self.leaders) != 2:
                raise ValueError("Missing encoder finalists")
            self.paired = controls(self, self.timing)

        def duo(self, name, config):
            other = f"promote-{self.leaders[1]}-f{config['fold']}"
            job = dict(config, **c.design.settings("S01", h=self.leaders[1]))
            if any((self.root / key).exists() for key in (name, other)):
                raise ValueError("Existing promotion")
            peer = c.Campaign(self.args, self.config, self.release)
            peer.orders.update(self.orders)
            free_min, max_temp = 2**20, 0
            started = time.monotonic()
            with ThreadPoolExecutor(max_workers=2) as pool:
                a = pool.submit(super().submit, name, config, None)
                b = pool.submit(peer.submit, other, job, None)
                while wait((a, b), timeout=2).not_done:
                    free, temp = hardware()
                    free_min, max_temp = min(free_min, free), max(max_temp, temp)
                    if free < 4096 or temp >= 82:
                        self.paired = False
                left, right = a.result(), b.result()
            self.started += peer.started
            if left["steps"] == right["steps"] and left["order_sha256"] != right["order_sha256"]:
                raise ValueError("Pair order mismatch")
            if max(left["peak_reserved"], right["peak_reserved"]) > 8 * 2**30:
                self.paired = False
            outcome = dict(
                jobs=[name, other],
                seconds=time.monotonic() - started,
                min_free_mib=free_min,
                max_c=max_temp,
                allow_next_pair=self.paired,
            )
            c.methods.dump(self.timing / (name + ".json"), outcome)
            print(json.dumps(outcome), flush=True)
            return left

        def submit(self, name, config, parent):
            if name.startswith("screen-"):
                if not (self.root / name / "verified.json").is_file():
                    raise ValueError("Screen must finish before timing")
                r = super().submit(name, config, parent)
                self.history[name] = r
                self.screens[name] = config
                return r
            if parent or not name.startswith("promote-"):
                raise ValueError("Only promotion jobs are allowed")
            if self.leaders is None:
                self.begin()
            if self.paired and name == f"promote-{self.leaders[0]}-f{config['fold']}":
                if ready(self.root):
                    return self.duo(name, config)
                self.paired = False
            return super().submit(name, config, parent)

    return Promotion


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    base = args.release.resolve(strict=True)
    root = args.output.resolve(strict=True)
    if base.parent != root.parent or root == base or not (root / "screen.json").is_file():
        raise ValueError("Missing completed sibling campaign")
    sums = (base / "SHA256SUMS").read_bytes()
    if hashlib.sha256(sums).hexdigest() != RELEASE:
        raise ValueError("Unrecognized release")
    for line in sums.decode().splitlines():
        digest, name = line.split("  ", 1)
        if (
            name.endswith(".py")
            and hashlib.sha256((base / name).read_bytes()).hexdigest() != digest
        ):
            raise ValueError("Changed source")
    sys.path.insert(0, str(base))
    c = importlib.import_module("campaign")
    cfg, release = c.verify_bundle()
    if c.HERE != base or release != RELEASE:
        raise ValueError("Wrong campaign module")
    opts = argparse.Namespace(
        output=root,
        through="promote",
        max_new=None,
        deadline=None,
        contrast=None,
        compact=False,
        retry_failed=False,
    )
    result = controller(c)(opts, cfg, release).execute()
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
