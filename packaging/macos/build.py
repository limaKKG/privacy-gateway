import argparse
import json
import os
import platform
import plistlib
import shutil
import subprocess
import sys
from pathlib import Path

from privacy_gateway import __version__


def build(destination):
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise ValueError("Build on Apple Silicon macOS")
    if sys.version_info[:2] != (3, 12):
        raise ValueError("Packaging requires Python 3.12")
    root = Path(__file__).resolve().parents[2]
    if destination.exists():
        raise ValueError("Output exists; choose a fresh build directory")
    app = destination / "Local Privacy.app"
    contents = app / "Contents"
    resources = contents / "Resources"
    (contents / "MacOS").mkdir(parents=True)
    resources.mkdir()
    subprocess.run(
        [
            "/usr/bin/swiftc",
            str(Path(__file__).with_name("LocalPrivacy.swift")),
            str(Path(__file__).with_name("SelectionService.swift")),
            "-o",
            str(contents / "MacOS/LocalPrivacy"),
            "-O",
            "-target",
            "arm64-apple-macosx14.0",
            "-framework",
            "AppKit",
            "-framework",
            "WebKit",
        ],
        check=True,
    )
    helpers = contents / "Helpers"
    helpers.mkdir()
    for name in ("OpenClaudeDraft", "ReadAttachment"):
        subprocess.run(
            [
                "/usr/bin/swiftc",
                str(root / "src/privacy_gateway/native" / (name + ".swift")),
                "-o",
                str(helpers / name),
                "-O",
                "-target",
                "arm64-apple-macosx14.0",
            ],
            check=True,
        )
    runtime = resources / "runtime"
    original_runtime = Path(sys.base_prefix)
    shutil.copytree(
        original_runtime,
        runtime,
        symlinks=True,
        ignore=shutil.ignore_patterns(
            "site-packages", "__pycache__", "test", "tests", "idlelib", "tkinter"
        ),
    )
    packages = runtime / "lib/python3.12/site-packages"
    source_packages = Path(sys.prefix) / "lib/python3.12/site-packages"
    shutil.copytree(
        source_packages,
        packages,
        symlinks=True,
        ignore=shutil.ignore_patterns(
            "__pycache__",
            "test",
            "tests",
            "pyarrow*",
            "ruff*",
            "uv",
            "uv-*",
            "accelerate*",
            "pip*",
            "setuptools*",
            "_distutils_hack",
            "pkg_resources",
            "*.pth",
            "*.onnx",
            "*.safetensors",
            "*.pt",
            "*.ckpt",
            "*.gguf",
        ),
    )
    shutil.copytree(
        root / "src/privacy_gateway",
        packages / "privacy_gateway",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    for path in packages.glob("local_privacy_gateway-*.dist-info/direct_url.json"):
        path.unlink()
    banned = {".safetensors", ".ckpt", ".onnx", ".pt", ".pth", ".gguf"}
    for path in resources.rglob("*"):
        if path.suffix in banned or path.name in {"pytorch_model.bin", "adapter_model.bin"}:
            raise ValueError("Unexpected bundled model artifact: " + str(path))
    (resources / "BUILD.json").write_text(
        json.dumps(
            {
                "version": __version__,
                "architecture": "arm64",
                "python": platform.python_version(),
                "platform": platform.platform(),
                "network_model_download_on_launch": False,
                "model_installation": "explicit-download",
                "bundled_weights": False,
            },
            indent=2,
        )
        + "\n"
    )
    value = {
        "CFBundleIdentifier": "app.localprivacy.desktop",
        "CFBundleName": "Local Privacy",
        "CFBundleDisplayName": "Local Privacy",
        "CFBundleExecutable": "LocalPrivacy",
        "CFBundlePackageType": "APPL",
        "CFBundleShortVersionString": __version__,
        "CFBundleVersion": "12",
        "LSMinimumSystemVersion": "14.0",
        "NSHighResolutionCapable": True,
        "NSAppTransportSecurity": {"NSAllowsLocalNetworking": True},
        "NSServices": [
            {
                "NSMenuItem": {"default": "Скрыть данные в выделении"},
                "NSMessage": "maskSelection",
                "NSPortName": "Local Privacy",
                "NSSendTypes": ["public.utf8-plain-text", "NSStringPboardType"],
                "NSReturnTypes": ["public.utf8-plain-text", "NSStringPboardType"],
                "NSRequiredContext": {},
                "NSTimeout": "60000",
            }
        ],
    }
    (contents / "Info.plist").write_bytes(plistlib.dumps(value))
    for path in runtime.rglob("*"):
        if path.is_symlink() and str(path.readlink()).startswith(str(original_runtime)):
            resolved = runtime / path.readlink().relative_to(original_runtime)
            path.unlink()
            path.symlink_to(os.path.relpath(resolved, path.parent))
        elif path.is_symlink() and not path.exists():
            candidate = path.parent / path.readlink().name
            if candidate.exists():
                path.unlink()
                path.symlink_to(candidate.name)
            else:
                raise ValueError("Broken runtime symlink: " + str(path))
    subprocess.run(
        [
            str(runtime / "bin/python3.12"),
            "-B",
            "-I",
            "-c",
            "import privacy_gateway,fastapi,torch,gliner,keyring,cryptography; print('Bundled runtime imports verified')",
        ],
        check=True,
        cwd=destination,
    )
    subprocess.run(["/usr/bin/codesign", "--force", "--deep", "--sign", "-", str(app)], check=True)
    subprocess.run(["/usr/bin/codesign", "--verify", "--deep", "--strict", str(app)], check=True)
    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(build(args.output.resolve()))
