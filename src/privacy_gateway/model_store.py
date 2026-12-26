import errno
import hashlib
import os
import re
import secrets
import ssl
import stat
import sys
from contextlib import closing, contextmanager, suppress
from http.client import HTTPException, HTTPSConnection
from pathlib import Path
from urllib.parse import urljoin, urlsplit

import certifi

from .errors import GatewayError, require
from .model_catalog import PACKAGES

_CHUNK = 256 * 1024
_HUB = {
    "huggingface.co",
    "cdn-lfs.huggingface.co",
    "cdn-lfs.hf.co",
    "cdn-lfs-us-1.hf.co",
    "cdn-lfs-eu-1.hf.co",
    "cas-bridge.xethub.hf.co",
    "us.aws.cdn.hf.co",
    "eu.aws.cdn.hf.co",
}


def _valid(condition):
    require(condition, "model_integrity_failed", 409)


def _files(model_id):
    require(model_id in PACKAGES, "model_not_found", 404)
    files = PACKAGES[model_id]
    _valid(files and all(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", name) for name in files))
    return files


def package_path(root, model_id):
    _files(model_id)
    return Path(root) / model_id


@contextmanager
def _errors(code):
    try:
        yield
    except OSError as exc:
        if exc.errno in {errno.ENOSPC, errno.EDQUOT}:
            raise GatewayError("model_disk_full", 507) from None
        if (
            exc.errno in {errno.ELOOP, errno.ENOTDIR, errno.EMLINK}
            or code == "model_integrity_failed"
        ):
            raise GatewayError("model_integrity_failed", 409) from None
        raise GatewayError(code, 503) from None


@contextmanager
def _directory(path, parent=None, create=False):
    path = Path(path)
    if parent is None:
        path = path.absolute()
        if sys.platform == "darwin" and path.parts[:2] in {("/", "var"), ("/", "tmp")}:
            path = Path("/private", *path.parts[1:])
    _valid(".." not in path.parts)
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    descriptor = None
    try:
        for part in path.parts:
            try:
                child = os.open(part, flags, dir_fd=parent)
            except FileNotFoundError:
                if not create:
                    yield None
                    return
                with suppress(FileExistsError):
                    os.mkdir(part, 0o700, dir_fd=parent)
                child = os.open(part, flags, dir_fd=parent)
            if descriptor is not None:
                os.close(descriptor)
            descriptor = parent = child
        yield descriptor
    finally:
        if descriptor is not None:
            os.close(descriptor)


def _check(directory, files, removing=False):
    _valid(directory is not None)
    with os.scandir(directory) as entries:
        count = 0
        for entry in entries:
            _valid(entry.name in files)
            info = entry.stat(follow_symlinks=False)
            _valid(stat.S_ISREG(info.st_mode) and info.st_nlink == 1)
            _valid(removing or info.st_size == files[entry.name][0])
            count += 1
        _valid(removing or count == len(files))


def _available(path, model_id):
    try:
        with _directory(path) as directory:
            _check(directory, _files(model_id))
        return True
    except (GatewayError, OSError):
        return False


def installed(root, model_id):
    return _available(package_path(root, model_id), model_id)


def incomplete(root, model_id):
    try:
        with _directory(package_path(root, model_id)) as directory:
            if directory is not None:
                _check(directory, _files(model_id), removing=True)
                return True
    except (GatewayError, OSError):
        pass
    return False


def import_available(root, model_id):
    return _available(package_path(Path(root) / "inbox", model_id), model_id)


def _cancelled(cancel):
    if cancel is not None and cancel.is_set():
        raise GatewayError("model_install_cancelled", 409)


def _local(directory, name, size):
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    with os.fdopen(os.open(name, flags, dir_fd=directory), "rb") as source:
        info = os.fstat(source.fileno())
        _valid(stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and info.st_size == size)
        while chunk := source.read(_CHUNK):
            size -= len(chunk)
            _valid(size >= 0)
            yield chunk
        _valid(size == 0)


def _verify(directory, files, cancel=None):
    _check(directory, files)
    for name, (size, expected, _) in files.items():
        digest = hashlib.sha256()
        for chunk in _local(directory, name, size):
            _cancelled(cancel)
            digest.update(chunk)
        _valid(digest.hexdigest() == expected)


def verify_package(path, model_id):
    files = _files(model_id)
    with _errors("model_integrity_failed"), _directory(path) as directory:
        _verify(directory, files)


def _download(url, size, cancel):
    try:
        initial = urlsplit(url)
        require(
            initial.netloc == "huggingface.co"
            and re.fullmatch(r"/[^/]+/[^/]+/resolve/[a-f0-9]{40}/.+", initial.path),
            "model_download_failed",
            502,
        )
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        context.load_verify_locations(cafile=certifi.where())
        for _ in range(6):
            _cancelled(cancel)
            target = urlsplit(url)
            require(
                target.scheme == "https" and target.netloc in _HUB and not target.fragment,
                "model_download_failed",
                502,
            )
            with closing(HTTPSConnection(target.netloc, timeout=15, context=context)) as connection:
                uri = target.path + ("?" + target.query if target.query else "")
                headers = {"Accept-Encoding": "identity", "User-Agent": "Local-Privacy"}
                connection.request("GET", uri, headers=headers)
                _cancelled(cancel)
                with connection.getresponse() as response:
                    if response.status in {301, 302, 303, 307, 308}:
                        location = response.getheader("Location")
                        require(location, "model_download_failed", 502)
                        url = urljoin(url, location)
                        continue
                    require(response.status == 200, "model_download_failed", 502)
                    _valid(response.getheader("Content-Encoding", "identity") == "identity")
                    _valid(response.getheader("Content-Length") in (None, str(size)))
                    while True:
                        _cancelled(cancel)
                        chunk = response.read1(_CHUNK)
                        if not chunk:
                            return
                        yield chunk
    except (HTTPException, OSError, ValueError):
        _cancelled(cancel)
    raise GatewayError("model_download_failed", 502)


def _copy(stage, files, source, progress, cancel, total):
    received = 0
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
    for name, (size, _, url) in files.items():
        _cancelled(cancel)
        chunks = _local(source, name, size) if source is not None else _download(url, size, cancel)
        with closing(chunks), os.fdopen(os.open(name, flags, 0o600, dir_fd=stage), "wb") as out:
            for chunk in chunks:
                _cancelled(cancel)
                size -= len(chunk)
                _valid(size >= 0)
                out.write(chunk)
                received += len(chunk)
                progress(received, total)
                _cancelled(cancel)
            _valid(size == 0)
            out.flush()
            os.fsync(out.fileno())


def _clear(directory, files):
    for name in files:
        with suppress(FileNotFoundError):
            os.unlink(name, dir_fd=directory)


def _same(store, name, directory):
    return os.path.samestat(os.stat(name, dir_fd=store, follow_symlinks=False), os.fstat(directory))


def install(root, model_id, progress, cancel):
    path = package_path(root, model_id)
    files = _files(model_id)
    total = sum(size for size, _, _ in files.values())
    _cancelled(cancel)
    progress(0, total)
    _cancelled(cancel)
    with _errors("model_install_failed"), _directory(root, create=True) as store:
        with _directory(model_id, store) as existing:
            if existing is not None:
                _verify(existing, files, cancel)
                progress(total, total)
                return path
        with _directory(Path("inbox") / model_id, store) as source:
            if source is not None:
                _check(source, files)
            else:
                require(all(url for _, _, url in files.values()), "model_import_required", 409)
            disk = os.fstatvfs(store)
            require(disk.f_bavail * disk.f_frsize >= total + 64 * 1024**2, "model_disk_full", 507)
            temporary = f".{model_id}-{secrets.token_hex(12)}"
            os.mkdir(temporary, 0o700, dir_fd=store)
            with _directory(temporary, store) as stage:
                _valid(stage is not None)
                try:
                    _copy(stage, files, source, progress, cancel, total)
                    _verify(stage, files, cancel)
                    _valid(_same(store, temporary, stage))
                    _cancelled(cancel)
                    os.rename(temporary, model_id, src_dir_fd=store, dst_dir_fd=store)
                except BaseException:
                    if _same(store, temporary, stage):
                        _clear(stage, files)
                        os.rmdir(temporary, dir_fd=store)
                    raise
    return path


def remove(root, model_id):
    files = _files(model_id)
    with _errors("model_remove_failed"), _directory(root) as store:
        if store is None:
            return
        with _directory(model_id, store) as directory:
            if directory is not None:
                _check(directory, files, removing=True)
                _valid(_same(store, model_id, directory))
                _clear(directory, files)
                os.rmdir(model_id, dir_fd=store)
