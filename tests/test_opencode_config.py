import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from privacy_gateway.config import Settings
from privacy_gateway.errors import GatewayError
from privacy_gateway.integrations import OPENCODE_SCHEMA, Integrations, digest
from privacy_gateway.storage import MemoryState


class OpenCodeConfig(unittest.TestCase):
    def setUp(self):
        home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.state = MemoryState()
        self.integrations = Integrations(Settings(runtime_dir=home / "runtime"), self.state, home)
        self.enterContext(
            patch.object(
                self.integrations, "inventory", return_value={"opencode": {"version": "1.18.31"}}
            )
        )
        self.record = {
            "id": "sample",
            "client": "opencode",
            "provider": "openai",
            "model": "sample-model",
            "token": "fixture",
        }
        self.state.set("connections", "sample", self.record)
        self.path = self.integrations.target("opencode")

    def test_fresh_and_preexisting_schema_are_preserved_on_rollback(self):
        self.integrations.install(self.record)
        self.assertEqual(json.loads(self.path.read_bytes())["$schema"], OPENCODE_SCHEMA)
        self.integrations.uninstall("sample")
        self.assertFalse(self.path.exists())
        source = b'{\n // local comment\n "$schema": "https://example.invalid/custom"\n}\n'
        self.path.write_bytes(source)
        self.integrations.install(self.record)
        self.assertEqual(
            json.loads(self.path.read_bytes())["$schema"], "https://example.invalid/custom"
        )
        self.integrations.uninstall("sample")
        self.assertEqual(self.path.read_bytes(), source)

    def test_legacy_schema_insertion_is_the_only_allowed_byte_change(self):
        original = b'{"theme": "original"}\n'
        self.path.parent.mkdir(parents=True)
        self.path.write_bytes(original)
        self.integrations.install(self.record)
        installed = json.loads(self.path.read_bytes())
        del installed["$schema"]
        legacy = (json.dumps(installed, indent=2) + "\n").encode()
        saved = self.state.get("installations", "sample")
        saved["installed_sha256"] = digest(legacy)
        self.state.set("installations", "sample", saved)
        rewritten = b'{\n  "$schema": "https://opencode.ai/config.json",' + legacy[1:]
        self.path.write_bytes(rewritten)
        self.assertEqual(self.integrations.status("sample"), "installed")
        for changed in (rewritten.replace(b'"original"', b'"custom"'), rewritten + b"\n"):
            self.path.write_bytes(changed)
            self.assertEqual(self.integrations.status("sample"), "configuration_changed")
            with self.assertRaisesRegex(GatewayError, "configuration_changed_restore_blocked"):
                self.integrations.uninstall("sample")
            self.assertEqual(self.path.read_bytes(), changed)
        self.path.write_bytes(rewritten)
        self.integrations.uninstall("sample")
        self.assertEqual(self.path.read_bytes(), original)
