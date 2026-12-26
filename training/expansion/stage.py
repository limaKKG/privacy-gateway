import argparse
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

import methods

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
META = ROOT / "research/expansion"
ARMS = {
    "S01": ("encoder", "ce", "complete"),
    "S02": ("encoder", "edge", "complete"),
    "S03": ("encoder", "ce", "all"),
    "S04": ("encoder", "edge", "all"),
    "T01": ("scratch", "ce", "complete"),
    "T02": ("random", "ce", "complete"),
    "R00": ("encoder", "continue", "complete"),
    "R01": ("encoder", "rl-coverage", "complete"),
    "R02": ("encoder", "rl-boundary", "complete"),
    "R03": ("encoder", "expected-coverage", "complete"),
}


def checksums(root):
    return {
        p.relative_to(root).as_posix(): methods.sha(p)
        for p in sorted(root.rglob("*"))
        if p.is_file() and p != root / "SHA256SUMS"
    }


def notices(raw, output):
    lock = json.loads((META / "data.lock.json").read_text())
    credit = {}
    output.mkdir()
    for name, spec in lock.items():
        fields = spec["files"]
        if spec.get("platform") == "github":
            methods.verify(raw / name / "source.zip", fields["source.zip"]["sha256"])
            with zipfile.ZipFile(raw / name / "source.zip") as z:
                (output / f"{name}.txt").write_bytes(z.read(spec["notice"]))
        elif name in ("mbpp", "mozilla", "ru", "rulog"):
            for file in ("README.md", "LICENSE", "NOTICE"):
                if file in fields:
                    path = raw / name / file
                    methods.verify(path, fields[file]["sha256"])
                    shutil.copyfile(path, output / f"{name}-{file}")
        else:
            continue
        site = (
            "https://github.com/"
            if spec.get("platform") == "github"
            else "https://huggingface.co/datasets/"
        )
        credit[name] = dict(
            url=site + spec["repo"] + "/tree/" + spec["revision"], license=spec["license"]
        )
    credit["openpii"] = dict(
        license="CC BY 4.0",
        url="https://huggingface.co/datasets/ai4privacy/pii-masking-openpii-1.5m",
        attribution="Ai Suisse SA 2026 via Mozilla",
    )
    credit["changes"] = (
        "Selected programming tasks with new fictional prompts and credential controls. Filtered and mapped partial annotations. Original source identities and licenses retained. https://creativecommons.org/licenses/by/4.0/"
    )
    methods.dump(output / "credits.json", credit)


def pack(args, study):
    out = args.output
    archive = out.with_name(out.name + ".tar.gz")
    if archive.exists():
        raise FileExistsError(archive)
    out.mkdir(parents=True, exist_ok=False)
    train = args.data / "train.jsonl"
    digest = study["files"]["train.jsonl"]
    _, info = methods.rows(train, digest, "all")
    if info["selected"] != study["splits"]["train"]["rows"]:
        raise ValueError("unexpected training count")
    for src in (
        train,
        HERE / "methods.py",
        ROOT / "training/pyproject.toml",
        ROOT / "training/uv.lock",
    ):
        shutil.copyfile(src, out / src.name)
    methods.verify(out / train.name, digest)
    notices(args.raw, out / "notices")
    (out / "encoder").mkdir()
    for name, expected in methods.FILES.items():
        shutil.copyfile(args.encoder / name, out / "encoder" / name)
        methods.verify(out / "encoder" / name, expected)
    schedule = {}
    for arm, (arch, objective, mix) in ARMS.items():
        schedule[arm] = dict(
            arch=arch,
            objective=objective,
            mix=mix,
            batch=4,
            screen_seed=42,
            screen_steps=256 if arm.startswith("R") else 1024,
            parent="S01" if arm.startswith("R") else None,
        )
    methods.dump(
        out / "study.json",
        dict(
            train=info,
            arms=schedule,
            encoder=methods.REVISION,
            smoke_steps=20,
            selection="Use the local protocol. No automatic launch or budget authorization.",
        ),
    )
    sums = checksums(out)
    (out / "SHA256SUMS").write_text("".join(f"{h}  {name}\n" for name, h in sums.items()))
    with (
        archive.open("xb") as file,
        gzip.GzipFile(filename="", fileobj=file, mode="wb", mtime=0, compresslevel=2) as compressed,
        tarfile.open(fileobj=compressed, mode="w|") as tar,
    ):
        for name in sorted([*sums, "SHA256SUMS"]):
            f = out / name
            entry = tarfile.TarInfo(name)
            entry.size = f.stat().st_size
            with f.open("rb") as stream:
                tar.addfile(entry, stream)
    seen = set()
    with tarfile.open(archive, mode="r|gz") as tar:
        for entry in tar:
            if entry.name in seen or not entry.isfile():
                raise ValueError("invalid package member")
            expected = (
                sums.get(entry.name)
                if entry.name != "SHA256SUMS"
                else methods.sha(out / "SHA256SUMS")
            )
            with tar.extractfile(entry) as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                    raise ValueError("package differs")
            seen.add(entry.name)
    if seen != set(sums) | {"SHA256SUMS"}:
        raise ValueError("incomplete package")
    print(
        json.dumps(
            dict(
                package=archive.name,
                bytes=archive.stat().st_size,
                sha256=methods.sha(archive),
                documents=info["selected"],
                files=len(seen),
                sums=sums,
            ),
            indent=2,
        )
    )


def preflight(args, study):
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    train = args.data / "train.jsonl"
    _, info = methods.rows(train, study["files"]["train.jsonl"], "all")
    methods.dump(out / "training-input.json", info)
    for arch, path in (("scratch", None), ("encoder", args.encoder)):
        check = methods.smoke(path)
        if check["optimizer_steps"] or check["backward_calls"]:
            raise ValueError("preflight mutated weights")
        methods.dump(out / (arch + ".json"), check)
    base = [sys.executable, "-B", str(HERE / "score.py")]
    common = ["--data", str(args.data)]
    subprocess.run(base + ["baseline", *common, "--output", str(out / "rules")], check=True)
    subprocess.run(
        base
        + [
            "score",
            *common,
            "--predictions",
            str(out / "rules/predictions.jsonl"),
            "--output",
            str(out / "results.json"),
        ],
        check=True,
    )
    metrics = json.loads((out / "results.json").read_text())["candidate"]["sources"]["challenge"]
    receipt = json.loads((out / "rules/receipt.json").read_text())
    if receipt["invalid"] or receipt["documents"] != study["splits"]["dev"]["rows"]:
        raise ValueError("baseline incomplete")
    print(
        "::orx:: "
        + json.dumps(
            dict(
                phase="dev",
                m=dict(
                    train=info["selected"],
                    dev=receipt["documents"],
                    optimizer_steps=0,
                    **metrics["rates"],
                ),
            )
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["pack", "preflight"])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--raw", type=Path, default=ROOT / "runs/expansion/raw")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study = json.loads((META / "evidence.json").read_text())
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    if args.command == "pack":
        pack(args, study)
    else:
        preflight(args, study)


if __name__ == "__main__":
    main()
