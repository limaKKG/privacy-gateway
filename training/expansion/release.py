import argparse
import gzip
import hashlib
import json
import shutil
import tarfile
from pathlib import Path

if __package__:
    from . import campaign, methods, stage
else:
    import campaign
    import methods
    import stage

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CONFIG = ROOT / "research/expansion/campaign.json"


def pack(data, encoder, raw, out):
    archive = out.with_name(out.name + ".tar.gz")
    if archive.exists() or out.exists():
        raise FileExistsError("Choose a fresh package path")
    lock = campaign.contract(data)
    if campaign.load(CONFIG) != lock:
        raise ValueError("Training contract changed")
    out.mkdir(parents=True)
    for name in campaign.CODE:
        shutil.copyfile(HERE / name, out / name)
    shutil.copyfile(CONFIG, out / CONFIG.name)
    for name in ("pyproject.toml", "uv.lock"):
        shutil.copyfile(HERE.parent / name, out / name)
    for name, digest in (("train.jsonl", campaign.TRAIN), ("manifest.json", campaign.MANIFEST)):
        shutil.copyfile(data / name, out / name)
        methods.verify(out / name, digest)
    stage.notices(raw, out / "notices")
    (out / "encoder").mkdir()
    for name, digest in methods.FILES.items():
        shutil.copyfile(encoder / name, out / "encoder" / name)
        methods.verify(out / "encoder" / name, digest)
    entries = stage.checksums(out)
    (out / "SHA256SUMS").write_text("".join(f"{h}  {name}\n" for name, h in entries.items()))
    entries["SHA256SUMS"] = methods.sha(out / "SHA256SUMS")
    with (
        archive.open("xb") as file,
        gzip.GzipFile(filename="", fileobj=file, mode="wb", mtime=0, compresslevel=2) as compressed,
        tarfile.open(fileobj=compressed, mode="w|") as tar,
    ):
        for name in sorted(entries):
            item = tarfile.TarInfo(name)
            item.size = (out / name).stat().st_size
            with (out / name).open("rb") as stream:
                tar.addfile(item, stream)
    seen = {}
    with tarfile.open(archive, mode="r|gz") as tar:
        for item in tar:
            if not item.isfile() or item.name in seen or item.name not in entries:
                raise ValueError("Unexpected archive member")
            with tar.extractfile(item) as stream:
                seen[item.name] = hashlib.file_digest(stream, "sha256").hexdigest()
    if seen != entries:
        raise ValueError("Archive content mismatch")
    return dict(
        name=archive.name,
        bytes=archive.stat().st_size,
        sha256=methods.sha(archive),
        files=len(seen),
        sums=entries,
        rows=lock["rows"],
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--encoder", type=Path, required=True)
    cli.add_argument("--raw", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    print(json.dumps(pack(args.data, args.encoder, args.raw, args.output), indent=2))
