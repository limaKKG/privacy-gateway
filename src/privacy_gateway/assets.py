import hashlib
import json
import os
import stat
from pathlib import Path

MODEL_ID = "urchade/gliner_multi_pii-v1"
MODEL_REVISION = "1fcf13e85f4eef5394e1fcd406cf2ca9ea82351d"
ENCODER_ID = "microsoft/mdeberta-v3-base"
ENCODER_REVISION = "a0484667b22365f84929a935b5e50a51f71f159d"
STOCK_FILES = {
    "UPSTREAM_MODEL_CARD.md": (
        3040,
        "5922e242558f1608f734dd23bb4a26fd2986254202131aa1d86153692181953e",
    ),
    "added_tokens.json": (86, "030e747c4ca7992a3ac794c6fda9919352c88ae722e85178217cd083b450078d"),
    "gliner_config.json": (
        3466,
        "22279874af96a907539f2d9ee623f034a495d996d83ffd60560041a0ee763f5e",
    ),
    "model.safetensors": (
        1155830112,
        "cd7aa7a88fe1cdc03ac8e3c2940708d245a9744f4b7102d758e4d0618abb6829",
    ),
    "special_tokens_map.json": (
        286,
        "9463f61e1b109a8eb4688b829260d7c6b1e6dff04c98ff7269bb89e2b92369b9",
    ),
    "spm.model": (4305025, "13c8d666d62a7bc4ac8f040aab68e942c861f93303156cc28f5c7e885d86d6e3"),
    "tokenizer.json": (
        16351316,
        "deb8c80067fb15f9e37f96b8e3a8f8d125f6d6d98a2d3445dac99dc6085adca9",
    ),
    "tokenizer_config.json": (
        20227,
        "ec50aa121a963ca8fbed5f0dd95cc5275b3ade17eaf4a1d28478aa548c767243",
    ),
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1_048_576), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_files(root, files):
    for name, expected in files.items():
        if Path(name).name != name or sha256(root / name) != expected:
            raise ValueError("Model integrity check failed")


def verify_model(path):
    root = Path(path)
    if root.parts[-4:] == ("Contents", "Resources", "models", "gliner-pii"):
        return verify_stock_model(root, bundled=True)
    manifest = json.loads((root / "manifest.json").read_text())
    if not isinstance(manifest, dict) or not isinstance(manifest.get("files"), dict):
        raise ValueError("Invalid model manifest")
    files = manifest["files"]
    if not {"model.safetensors", "gliner_config.json", "tokenizer_config.json"} <= files.keys():
        raise ValueError("Incomplete model manifest")
    _verify_files(root, files)
    return manifest


def _manifest(files, parameters):
    return {
        "repo_id": MODEL_ID,
        "revision": MODEL_REVISION,
        "license": "Apache-2.0",
        "encoder": ENCODER_ID,
        "encoder_revision": ENCODER_REVISION,
        "parameters": parameters,
        "trained_here": False,
        "format": "safetensors",
        "files": files,
    }


def stock_config(path):
    config = json.loads((Path(path) / "gliner_config.json").read_bytes())
    if not isinstance(config, dict) or not isinstance(config.get("encoder_config"), dict):
        raise ValueError("Invalid default model configuration")
    config["encoder_config"]["_name_or_path"] = ENCODER_ID
    data = (json.dumps(config, indent=2, sort_keys=True) + "\n").encode()
    if hashlib.sha256(data).hexdigest() != STOCK_FILES["gliner_config.json"][1]:
        raise ValueError("Unexpected default model configuration")
    return data


def verify_stock_model(path, *, bundled=False, metadata_only=False):
    root = Path(path)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Invalid default model directory")
    if bundled and (
        root.name != "gliner-pii"
        or root.parent.is_symlink()
        or set(root.parent.iterdir()) != {root}
    ):
        raise ValueError("Expected only the default model in the bundle")
    entries = {p.name: p.lstat() for p in root.iterdir()}
    if any(not stat.S_ISREG(s.st_mode) or s.st_nlink != 1 for s in entries.values()):
        raise ValueError("Expected regular default model files")
    if not bundled:
        entries.pop(".DS_Store", None)
    if entries.keys() != {*STOCK_FILES, "manifest.json"}:
        raise ValueError("Unexpected default model files")
    files = {}
    for name, (size, digest) in STOCK_FILES.items():
        actual = entries[name].st_size
        if not bundled and name == "gliner_config.json" and 0 < actual <= 16384:
            stock_config(root)
            digest = sha256(root / name)
        elif actual != size:
            raise ValueError("Unexpected default model file size")
        files[name] = digest
    manifest = _manifest(files, 288949504)
    expected = (json.dumps(manifest, indent=2) + "\n").encode()
    if (
        entries["manifest.json"].st_size != len(expected)
        or (root / "manifest.json").read_bytes() != expected
    ):
        raise ValueError("Unexpected default model manifest")
    if not metadata_only:
        _verify_files(root, files)
    return manifest


def download_model(destination="models/gliner-pii"):
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    from gliner import GLiNER
    from huggingface_hub import snapshot_download
    from transformers import AutoConfig

    root = Path(destination)
    if root.exists():
        raise ValueError("Destination already exists; choose a new model directory")
    encoder_revision = ENCODER_REVISION
    encoder = snapshot_download(
        ENCODER_ID,
        revision=encoder_revision,
        allow_patterns=["config.json", "tokenizer_config.json", "spm.model"],
    )
    snapshot = snapshot_download(
        MODEL_ID,
        revision=MODEL_REVISION,
        allow_patterns=["gliner_config.json", "pytorch_model.bin", "README.md"],
    )
    for directory, expected in (
        (
            encoder,
            {
                "config.json": "bcffcd343dc5efa5ef2d5a58d2b405eed108f01cc45b48d0a907b333ec41801f",
                "tokenizer_config.json": "3f3978e0c036f2c2588cac34a6047cbb0af0b0dc1814254e291028529805496d",
                "spm.model": STOCK_FILES["spm.model"][1],
            },
        ),
        (
            snapshot,
            {
                "gliner_config.json": "2088bee85f50849dea2ab4cf411ab5cf3aaaf7c8a45c23412035978b2bc02801",
                "README.md": STOCK_FILES["UPSTREAM_MODEL_CARD.md"][1],
                "pytorch_model.bin": "3003753fba99e40645cf088c7367a2c6211fc174897dc64f1f9c147c29d18d2d",
            },
        ),
    ):
        for name, digest in expected.items():
            if sha256(Path(directory) / name) != digest:
                raise ValueError("Unexpected upstream model file")
    import shutil
    import tempfile

    with tempfile.TemporaryDirectory() as staging:
        config = json.loads((Path(snapshot) / "gliner_config.json").read_text())
        config["model_name"] = encoder
        config["encoder_config"] = AutoConfig.from_pretrained(
            encoder, local_files_only=True
        ).to_dict()
        Path(staging, "gliner_config.json").write_text(json.dumps(config))
        os.symlink(Path(snapshot) / "pytorch_model.bin", Path(staging, "pytorch_model.bin"))
        model = GLiNER.from_pretrained(staging, local_files_only=True, strict=True)
        model.config.model_name = ENCODER_ID
        model.config.encoder_config.name_or_path = ENCODER_ID
        model.save_pretrained(root, safe_serialization=True)
        shutil.copy(Path(snapshot) / "README.md", root / "UPSTREAM_MODEL_CARD.md")
    manifest = _manifest(
        {p.name: sha256(p) for p in sorted(root.iterdir()) if p.is_file()},
        sum(p.numel() for p in model.parameters()),
    )
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (root.parent / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
