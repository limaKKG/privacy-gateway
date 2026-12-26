import hashlib
import json
import os
from pathlib import Path

MODEL_ID = "urchade/gliner_multi_pii-v1"
MODEL_REVISION = "1fcf13e85f4eef5394e1fcd406cf2ca9ea82351d"
ENCODER_ID = "microsoft/mdeberta-v3-base"
ENCODER_REVISION = "a0484667b22365f84929a935b5e50a51f71f159d"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1_048_576), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_model(path):
    root = Path(path)
    manifest = json.loads((root / "manifest.json").read_text())
    if not isinstance(manifest, dict) or not isinstance(manifest.get("files"), dict):
        raise ValueError("Invalid model manifest")
    files = manifest["files"]
    if not {"model.safetensors", "gliner_config.json", "tokenizer_config.json"} <= files.keys():
        raise ValueError("Incomplete model manifest")
    for name, expected in files.items():
        if Path(name).name != name or sha256(root / name) != expected:
            raise ValueError("Model integrity check failed")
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
                "spm.model": "13c8d666d62a7bc4ac8f040aab68e942c861f93303156cc28f5c7e885d86d6e3",
            },
        ),
        (
            snapshot,
            {
                "gliner_config.json": "2088bee85f50849dea2ab4cf411ab5cf3aaaf7c8a45c23412035978b2bc02801",
                "README.md": "5922e242558f1608f734dd23bb4a26fd2986254202131aa1d86153692181953e",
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
        model.save_pretrained(root, safe_serialization=True)
        shutil.copy(Path(snapshot) / "README.md", root / "UPSTREAM_MODEL_CARD.md")
    manifest = {
        "repo_id": MODEL_ID,
        "revision": MODEL_REVISION,
        "license": "Apache-2.0",
        "encoder": ENCODER_ID,
        "encoder_revision": encoder_revision,
        "parameters": sum(p.numel() for p in model.parameters()),
        "trained_here": False,
        "format": "safetensors",
        "files": {p.name: sha256(p) for p in sorted(root.iterdir()) if p.is_file()},
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (root.parent / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
