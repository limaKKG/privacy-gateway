import argparse
import fcntl
import json
import os
import subprocess
import sys
import unicodedata
from pathlib import Path

if __package__:
    from . import adaptive, design, methods
else:
    import adaptive
    import design
    import methods

HERE = Path(__file__).resolve().parent
TRAIN = "c89824096b4d48d78792ec83332d46d9f22464c1a2253f83b852b2979068a580"
MANIFEST = "10b39fb393cd3c8352a0236cd1dfa15104aca4506f77301f7aa70660628b687e"
CODE = ("methods.py", "signals.py", "risks.py", "adaptive.py", "design.py", "campaign.py")


def load(path):
    return json.loads(path.read_bytes())


def contract(data):
    methods.verify(data / "train.jsonl", TRAIN)
    methods.verify(data / "manifest.json", MANIFEST)
    m = load(data / "manifest.json")
    if m["sha256"] != TRAIN:
        raise ValueError("Wrong training input")
    rows = []
    with (data / "train.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["split"] != "train" or row["fold"] not in design.FOLDS:
                raise ValueError("Requires assigned training rows")
            rows.append({k: row.get(k) for k in ("id", "fold", "supervision", "spans", "pair_id")})
    counts = [f["supervision"]["complete"] for f in m["folds"]]
    inputs = {}
    for fold in (-1, *design.FOLDS):
        held = [r for r in rows if r["fold"] == fold and r["supervision"] == "complete"]
        if fold >= 0 and len(held) != counts[fold]:
            raise ValueError("Unverified partition counts")
        for mix in ("complete", "all"):
            fit = [
                r["id"]
                for r in rows
                if r["fold"] != fold and (mix == "all" or r["supervision"] == mix)
            ]
            for limit in (None,) if fold == -1 else (768, 3072, None):
                ids = [r["id"] for r in adaptive.subset(held, limit)]
                inputs[f"{fold}/{mix}/{limit}"] = dict(
                    fit_id_sha256=adaptive.digest(fit),
                    selected=len(fit),
                    validation_id_sha256=adaptive.digest(ids),
                    validation=len(ids),
                )
    return dict(
        version=2,
        train_sha256=TRAIN,
        manifest_sha256=MANIFEST,
        rows=len(rows),
        complete=counts,
        unicode=unicodedata.unidata_version,
        inputs=inputs,
        design=json.loads(json.dumps(design.specification())),
    )


def verify_bundle():
    lock = HERE / "SHA256SUMS"
    files = {}
    for line in lock.read_text().splitlines():
        digest, name = line.split("  ", 1)
        if (
            name in files
            or name
            not in {
                *CODE,
                "manifest.json",
                "campaign.json",
                "train.jsonl",
                "uv.lock",
                "pyproject.toml",
            }
            and not name.startswith(("encoder/", "notices/"))
        ):
            raise ValueError("Unexpected package entry")
        path = HERE / name
        if not path.resolve().is_relative_to(HERE) or path.is_symlink() or ".." in Path(name).parts:
            raise ValueError("Invalid package path")
        methods.verify(path, digest)
        files[name] = digest
    required = {
        *CODE,
        "manifest.json",
        "campaign.json",
        "train.jsonl",
        "uv.lock",
        "pyproject.toml",
        "notices/credits.json",
    }
    if not required <= files.keys() or any(
        files.get("encoder/" + k) != v for k, v in methods.FILES.items()
    ):
        raise ValueError("Missing or unpinned package input")
    cfg = load(HERE / "campaign.json")
    if cfg != contract(HERE):
        raise ValueError("Campaign differs from the frozen design")
    return cfg, methods.sha(lock)


def arguments(config, folder, parent, deadline):
    argv = [
        "train",
        "--input",
        str(HERE / "train.jsonl"),
        "--sha256",
        TRAIN,
        "--output",
        str(folder),
    ]
    if config["arch"] != "scratch":
        argv.extend(["--encoder", str(HERE / "encoder")])
    for key, val in config.items():
        flag = "--" + key.replace("_", "-")
        if isinstance(val, bool):
            if val:
                argv.append(flag)
        elif val is not None:
            argv.extend([flag, str(val)])
    if parent is not None:
        argv.extend(
            ["--parent", str(parent), "--parent-sha256", methods.sha(parent / "receipt.json")]
        )
    if deadline is not None:
        argv.extend(["--deadline", str(deadline)])
    return argv


def expected(argv):
    return {k: str(v) if isinstance(v, Path) else v for k, v in vars(adaptive.parse(argv)).items()}


def validate(folder, argv, cfg, parent, omitted=False):
    req = expected(argv)
    r = load(folder / "receipt.json")
    actual = dict(r["args"])
    actual["deadline"] = req["deadline"]
    if r["command"] != "train" or r["status"] != "complete" or actual != req:
        raise ValueError(f"Unmatched job receipt in {folder}")
    index = f"{req['fold']}/{req['mix']}/{req['eval_limit']}"
    inputs = cfg["inputs"][index]
    if r["input"]["sha256"] != TRAIN or any(r["input"][k] != v for k, v in inputs.items()):
        raise ValueError("Wrong validation or fitting cohort")
    if (
        r["sources"] != adaptive.sources()
        or r["initial"] == r["final"]
        or not 1 <= r["best_step"] <= r["steps"] <= req["steps"]
    ):
        raise ValueError("Unverified code or checkpoint")
    if parent is not None:
        p = load(parent / "receipt.json")
        if p["weights_sha256"] != r["parent_weights_sha256"] or r["initial"] != p["final"]:
            raise ValueError("Parent model mismatch")
    if not omitted:
        methods.verify(folder / "weights.safetensors", r["weights_sha256"])
    methods.verify(folder / "steps.jsonl", r["steps_sha256"])
    methods.verify(folder / "validation.jsonl", r["validation_sha256"])
    events = [json.loads(line) for line in (folder / "validation.jsonl").read_text().splitlines()]
    if req["fold"] == -1:
        if events or r["best_metrics"] is not None or r["best_step"] != req["steps"]:
            raise ValueError("Invalid full fit")
    else:
        best = max(events, key=lambda e: e["metrics"]["score"])
        if best["metrics"] != r["best_metrics"] or best["step"] != r["best_step"]:
            raise ValueError("Validation selection mismatch")
    return r


class Pause(Exception):
    pass


class Campaign:
    def __init__(self, args, config, release):
        self.args = args
        self.root = args.output.resolve()
        self.config = config
        self.release = release
        self.done = {}
        self.started = 0
        self.orders = {}

    def submit(self, name, config, parent):
        dest = self.root / name
        source = self.done[parent] if parent else None
        keep = name.startswith(("compare-S01-", "compare-S06-", "refit-"))
        seal = dest / "verified.json"
        fresh = not seal.exists()
        if not fresh:
            record = load(seal)
            attempt = record["attempt"]
            if type(attempt) is not int or attempt < 1 or record["release"] != self.release:
                raise ValueError("Job identity mismatch")
            folder = dest / f"trial-{attempt}"
            methods.verify(folder / "receipt.json", record["receipt_sha256"])
            omit = record["temporary"]
            if type(omit) is not bool or (omit and keep):
                raise ValueError("Needed checkpoint was omitted")
            argv = arguments(config, folder, source, self.args.deadline)
            result = validate(folder, argv, self.config, source, omit)
        else:
            if self.args.max_new is not None and self.started >= self.args.max_new:
                raise Pause(name)
            adaptive.guard(self.args)
            dest.mkdir(exist_ok=True)
            attempt = 1
            while (dest / f"trial-{attempt}").exists() or (dest / f"log-{attempt}.txt").exists():
                attempt += 1
            if attempt > 1 and not self.args.retry_failed:
                raise ValueError(
                    f"Unsealed trial in {dest}. Inspect it before using --retry-failed"
                )
            folder = dest / f"trial-{attempt}"
            argv = arguments(config, folder, source, self.args.deadline)
            expected(argv)
            self.started += 1
            print(f"Starting {name} up to {config['steps']} updates. Logs in {dest}", flush=True)
            with (dest / f"log-{attempt}.txt").open("x") as stream:
                subprocess.run(
                    [sys.executable, "-B", str(HERE / "adaptive.py"), *argv],
                    env=dict(os.environ, HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false"),
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
            result = validate(folder, argv, self.config, source)
            omit = self.args.compact and not keep
            record = dict(
                release=self.release,
                attempt=attempt,
                temporary=omit,
                receipt_sha256=methods.sha(folder / "receipt.json"),
            )
        key = (config["seed"], config["fold"], config["mix"], config["batch"], result["steps"])
        if self.orders.setdefault(key, result["order_sha256"]) != result["order_sha256"]:
            raise ValueError("Equal-length comparison used a different input order")
        if fresh:
            methods.dump(seal, record)
            if omit:
                (folder / "weights.safetensors").unlink()
        self.done[name] = folder
        return result

    def execute(self):
        self.root.mkdir(parents=True, exist_ok=True)
        with (self.root / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            pinned = self.root / "release.json"
            if not pinned.exists():
                if any(p.name != ".lock" for p in self.root.iterdir()):
                    raise ValueError("Choose a new campaign directory")
                methods.dump(pinned, dict(sha256=self.release))
            if load(pinned)["sha256"] != self.release:
                raise ValueError("Release changed")
            if self.args.through == "replicate":
                choice = self.root / "contrast.json"
                if not self.args.contrast:
                    raise ValueError("Specify the contrast locked on development")
                if not choice.exists():
                    if not (self.root / "refit.json").exists():
                        raise ValueError("Run refit before locking a contrast")
                    refits = load(self.root / "refit.json")["refit"]
                    if not refits[f"refit-{self.args.contrast}-s42"]["eligible"]:
                        raise ValueError("An ineligible comparison cannot be locked")
                    methods.dump(choice, dict(contrast=self.args.contrast))
                if load(choice)["contrast"] != self.args.contrast:
                    raise ValueError("Contrast is locked")
            try:
                result = design.stages(
                    dict(enumerate(self.config["complete"])),
                    self.submit,
                    self.args.through,
                    self.args.contrast,
                )
            except Pause as pause:
                return dict(
                    status="paused", verified=len(self.done), launched=self.started, next=str(pause)
                )
            path = self.root / (self.args.through + ".json")
            methods.dump(path, result)
            return dict(
                status="complete", verified=len(self.done), launched=self.started, report=str(path)
            )


def main():
    cli = argparse.ArgumentParser()
    sub = cli.add_subparsers(dest="command", required=True)
    sub.add_parser("plan")
    run = sub.add_parser("run")
    run.add_argument("--through", choices=design.PHASES, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--max-new", type=int)
    run.add_argument("--deadline", type=methods.finite)
    run.add_argument("--contrast", choices=tuple(design.CONTROL))
    run.add_argument("--compact", action="store_true")
    run.add_argument("--retry-failed", action="store_true")
    args = cli.parse_args()
    cfg, release = verify_bundle()
    if args.command == "plan":
        print(
            json.dumps(
                dict(
                    package=release,
                    rows=cfg["rows"],
                    complete_per_fold=cfg["complete"],
                    phases=design.PHASES,
                    maximum_jobs=cfg["design"]["jobs"],
                    first_ceiling=design.horizon(sum(cfg["complete"][1:]), False, "short"),
                    launched=0,
                ),
                indent=2,
            )
        )
    else:
        if args.max_new is not None and args.max_new < 1:
            cli.error("--max-new counts whole new jobs and must be positive")
        if (args.through == "replicate") != (args.contrast is not None):
            cli.error("--contrast is required only for replication")
        print(json.dumps(Campaign(args, cfg, release).execute(), indent=2))


if __name__ == "__main__":
    main()
