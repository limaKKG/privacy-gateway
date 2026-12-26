import base64
import copy
import hashlib
import json
import os
import secrets
import threading
from pathlib import Path

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from .errors import GatewayError, require


class RuntimeLock:
    def __init__(self, directory):
        import fcntl

        path = Path(directory) / "service.lock"
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        require(not path.is_symlink(), "unsafe_storage_path", 409)
        self.descriptor = os.open(path, os.O_WRONLY | os.O_CREAT, 0o600)
        try:
            fcntl.flock(self.descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(self.descriptor)
            raise GatewayError("runtime_already_in_use", 409) from None

    def close(self):
        if self.descriptor is not None:
            os.close(self.descriptor)
            self.descriptor = None


def atomic_write(path, data, mode=0o600):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    require(not path.is_symlink(), "unsafe_storage_path", 409)
    temporary = path.with_name(path.name + "." + secrets.token_hex(6) + ".tmp")
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
    try:
        with os.fdopen(descriptor, "wb") as output:
            output.write(data)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
        path.chmod(mode)
    finally:
        temporary.unlink(missing_ok=True)


class SecureState:
    def __init__(self, directory, key=None):
        self.directory = Path(directory).resolve()
        self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.directory.chmod(0o700)
        self.path = self.directory / "state.enc"
        self.lock = threading.RLock()
        self.backend = "injected" if key else "system_keychain"
        if key is None:
            import keyring

            account = hashlib.sha256(str(self.directory).encode()).hexdigest()[:24]
            try:
                saved = keyring.get_password("LocalPrivacyGateway", account)
                if saved is None:
                    require(not self.path.exists(), "keychain_key_missing", 503)
                    saved = base64.b64encode(AESGCM.generate_key(bit_length=256)).decode()
                    keyring.set_password("LocalPrivacyGateway", account, saved)
                key = base64.b64decode(saved, validate=True)
            except GatewayError:
                raise
            except Exception:
                raise GatewayError("keychain_unavailable", 503) from None
        self.cipher = AESGCM(key)
        self.data = {"providers": {}, "connections": {}, "sessions": {}, "installations": {}}
        if self.path.exists():
            require(not self.path.is_symlink(), "unsafe_storage_path", 503)
            try:
                raw = self.path.read_bytes()
                self.data = json.loads(self.cipher.decrypt(raw[:12], raw[12:], b"LPG-state-v1"))
                require(isinstance(self.data, dict), "invalid_secure_state", 503)
            except Exception:
                raise GatewayError("secure_state_unreadable", 503) from None

    def get(self, section, key=None, default=None):
        with self.lock:
            value = self.data.get(section, {})
            return copy.deepcopy(value if key is None else value.get(key, default))

    def set(self, section, key, value):
        with self.lock:
            previous = copy.deepcopy(self.data)
            if value is None:
                self.data.setdefault(section, {}).pop(key, None)
            else:
                self.data.setdefault(section, {})[key] = copy.deepcopy(value)
            try:
                nonce = secrets.token_bytes(12)
                content = json.dumps(self.data, ensure_ascii=False, separators=(",", ":")).encode()
                require(len(content) <= 128 * 1024 * 1024, "secure_state_limit", 507)
                atomic_write(
                    self.path, nonce + self.cipher.encrypt(nonce, content, b"LPG-state-v1")
                )
            except BaseException:
                self.data = previous
                raise


class MemoryState:
    backend = "memory"

    def __init__(self):
        self.data = {}

    def get(self, section, key=None, default=None):
        value = self.data.get(section, {})
        return copy.deepcopy(value if key is None else value.get(key, default))

    def set(self, section, key, value):
        if value is None:
            self.data.setdefault(section, {}).pop(key, None)
        else:
            self.data.setdefault(section, {})[key] = copy.deepcopy(value)
