import argparse
import json
import os
import platform
import plistlib
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from privacy_gateway import __version__
from privacy_gateway.assets import sha256, stock_config, verify_stock_model

LICENSES = ("Apache-2.0.txt", "MIT.txt", "NOTICE.txt")


def model_source(root, explicit):
    if explicit is not None:
        return Path(explicit).expanduser().absolute()
    for base in (Path.home() / "Library/Application Support/Local Privacy", root):
        candidate = base / "models/gliner-pii"
        if candidate.exists() or candidate.is_symlink():
            return candidate
    raise ValueError("Provide --default-model PATH or run privacy-gateway download-model first")


def bundle_default_model(source, resources):
    manifest = verify_stock_model(source)
    target = resources / "models/gliner-pii"
    target.mkdir(parents=True)
    for name in manifest["files"]:
        if name == "gliner_config.json":
            (target / name).write_bytes(stock_config(source))
            manifest["files"][name] = sha256(target / name)
        else:
            shutil.copyfile(source / name, target / name)
    (target / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    verify_stock_model(target, bundled=True)
    return target


def bundle_licenses(root, resources):
    source = root / "packaging/macos/licenses"
    target = resources / "licenses"
    target.mkdir()
    for name in LICENSES:
        path = source / name
        if (
            source.is_symlink()
            or path.is_symlink()
            or not path.is_file()
            or not path.stat().st_size
        ):
            raise ValueError("Invalid license file: " + name)
        shutil.copyfile(path, target / name)
    return {name: sha256(target / name) for name in LICENSES}


def build(destination, default_model=None):
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise ValueError("Build on Apple Silicon macOS")
    if sys.version_info[:2] != (3, 12):
        raise ValueError("Packaging requires Python 3.12")
    root = Path(__file__).resolve().parents[2]
    if destination.exists():
        raise ValueError("Output exists; choose a fresh build directory")
    source_model = model_source(root, default_model)
    app = destination / "Local Privacy.app"
    contents = app / "Contents"
    resources = contents / "Resources"
    (contents / "MacOS").mkdir(parents=True)
    resources.mkdir()
    licenses = bundle_licenses(root, resources)
    model = bundle_default_model(source_model, resources)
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
            "privacy_gateway",
            "local_privacy_gateway-*.dist-info",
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
    source = root / "src/privacy_gateway"
    for path in source.rglob("*"):
        relative = path.relative_to(source)
        if path.is_symlink() or not path.is_file() or path.name.endswith("_local.py"):
            continue
        if not (
            path.suffix == ".py"
            or relative.parts[0] == "native" and path.suffix == ".swift"
            or relative.parts[0] == "static" and path.suffix in {".js", ".css", ".html"}
            or relative == Path("static/benchmark.json")
        ):
            continue
        target = packages / "privacy_gateway" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    banned = {
        ".safetensors", ".ckpt", ".onnx", ".pt", ".pth", ".gguf", ".tflite",
        ".h5", ".mlmodel", ".mlmodelc", ".mlpackage", ".bin", ".model", ".weights",
    }
    tables = {
        packages / "sentencepiece/package_data" / (name + ".bin")
        for name in ("nfkc", "nfkc_cf", "nmt_nfkc", "nmt_nfkc_cf")
    }
    allowed = tables | {model / "model.safetensors", model / "spm.model"}
    for path in resources.rglob("*"):
        if path not in allowed and any(ext.lower() in banned for ext in path.suffixes):
            raise ValueError("Unexpected bundled model artifact: " + str(path))
    (resources / "BUILD.json").write_text(
        json.dumps(
            {
                "version": __version__,
                "architecture": "arm64",
                "python": platform.python_version(),
                "platform": platform.platform(),
                "network_model_download_on_launch": False,
                "model_installation": "bundled",
                "default_model": "gliner-pii",
                "default_model_manifest_sha256": sha256(model / "manifest.json"),
                "bundled_weights": True,
                "licenses": licenses,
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
        "CFBundleVersion": "15",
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
    runtime_root = runtime.resolve()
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
        if path.is_symlink() and (
            path.readlink().is_absolute()
            or not path.resolve(strict=True).is_relative_to(runtime_root)
        ):
            raise ValueError("External runtime symlink: " + str(path))
    subprocess.run(
        [
            str(runtime / "bin/python3.12"),
            "-B",
            "-I",
            "-c",
            "import fastapi,torch,gliner,keyring,cryptography;"
            "from privacy_gateway import desktop,model_manager,model_catalog,model_store,checkpoint_detector;"
            "print('Bundled runtime imports verified')",
        ],
        check=True,
        cwd=destination,
    )
    subprocess.run(["/usr/bin/codesign", "--force", "--deep", "--sign", "-", str(app)], check=True)
    subprocess.run(["/usr/bin/codesign", "--verify", "--deep", "--strict", str(app)], check=True)
    return app


def rename_bundle(source, target, flag):
    import ctypes

    rename = ctypes.CDLL(None, use_errno=True).renamex_np
    rename.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
    rename.restype = ctypes.c_int
    if rename(os.fsencode(source), os.fsencode(target), flag):
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))


def installed_bundle(target):
    try:
        identity = target.lstat()
    except FileNotFoundError:
        return None
    if target.is_symlink() or not target.is_dir():
        raise ValueError("Unexpected application destination")
    info = plistlib.loads((target / "Contents" / "Info.plist").read_bytes())
    if info.get("CFBundleIdentifier") != "app.localprivacy.desktop":
        raise ValueError("Unexpected application at destination")
    return identity


def install(default_model=None):
    applications = Path.home() / "Applications"
    applications.mkdir(mode=0o755, exist_ok=True)
    target = applications / "Local Privacy.app"
    original = installed_bundle(target)
    temporary = Path(tempfile.mkdtemp(prefix=".privacy-", dir=applications))
    cleanup = True
    try:
        candidate = build(temporary / "product", default_model)
        if original is None:
            rename_excl = 0x00000004
            rename_bundle(candidate, target, rename_excl)
        else:
            current = installed_bundle(target)
            if current is None or not os.path.samestat(original, current):
                raise ValueError("Application changed during build")
            rename_swap = 0x00000002
            rename_bundle(candidate, target, rename_swap)
            cleanup = False
            if not os.path.samestat(original, candidate.lstat()):
                raise ValueError(f"Unexpected previous application preserved at {candidate}")
            cleanup = True
    finally:
        if cleanup:
            shutil.rmtree(temporary)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--output", type=Path)
    target.add_argument("--install", action="store_true")
    parser.add_argument(
        "--default-model", type=Path, metavar="PATH", help="Verified stock GLiNER directory"
    )
    args = parser.parse_args()
    print(
        install(args.default_model)
        if args.install
        else build(args.output.resolve(), args.default_model)
    )
