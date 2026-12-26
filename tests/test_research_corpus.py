import json
import re
import tempfile
import unittest
from collections import Counter
from itertools import permutations
from pathlib import Path

from privacy_gateway.assets import sha256
from privacy_gateway.research.corpus import (
    audit,
    decoder,
    enrich_legacy,
    filtered,
    nemotron_rows,
    prepare,
    validate_row,
)
from privacy_gateway.research.data import read_rows, write_rows
from privacy_gateway.research.sources import SOURCES
from privacy_gateway.research.synthetic import (
    CONTEXTS,
    LABELS,
    digest,
    generate,
    normalized,
    render,
)


class ResearchCorpus(unittest.TestCase):
    def test_exact_unicode_and_repeated_construction(self):
        value = "Елена café🧩"
        text, spans = render("🚀 {PERSON}; повтор {PERSON}.", {"PERSON": value})
        self.assertEqual(len(spans), 2)
        self.assertEqual(spans[0]["start"], 2)
        self.assertNotEqual(len(text.encode()), len(text))
        for span in spans:
            self.assertEqual(text[span["start"]:span["end"]], value)

    def test_generator_context_and_identity_disjointness(self):
        rows = list(generate())
        self.assertEqual(len(CONTEXTS), 30)
        self.assertEqual(Counter(r["split"] for r in rows), {"train": 9600, "dev": 1560})
        self.assertEqual(rows, list(generate()))
        groups, identities, values, identity_families, value_families = {}, {}, {}, {}, {}
        for row in rows:
            validate_row(row)
            self.assertNotIn("train", row["text"])
            self.assertNotIn("dev", row["text"])
            for mapping, value in ((groups, row["group_id"]),
                                   (identities, row["identity_group"])):
                self.assertEqual(mapping.setdefault(value, row["split"]), row["split"])
            for span in row["spans"]:
                key = (span["label"], normalized(span["text"]))
                self.assertEqual(values.setdefault(key, row["split"]), row["split"])
                self.assertEqual(value_families.setdefault(key, row["scenario_family"]),
                                 row["scenario_family"])
            self.assertEqual(identity_families.setdefault(row["identity_group"], row["scenario_family"]),
                             row["scenario_family"])
        for split in ("train", "dev"):
            part = [r for r in rows if r["split"] == split]
            self.assertEqual({s["label"] for r in part for s in r["spans"]}, set(LABELS))
            self.assertGreaterEqual(sum(not r["spans"] for r in part) / len(part), .15)
            self.assertLessEqual(sum(not r["spans"] for r in part) / len(part), .25)

    def test_alrosait_cannot_be_all_class_negative(self):
        row = dict(next(generate()))
        row["source"] = SOURCES["ru"]["repo_id"]
        row["spans"] = []
        with self.assertRaisesRegex(ValueError, "alrosait"):
            validate_row(row)
        partial = enrich_legacy(row)
        self.assertEqual(partial["annotated_labels"], ["PERSON", "ADDRESS"])
        self.assertEqual(partial["label_scope"], "partial_target_labels")

    def test_conflicting_duplicates_are_quarantined(self):
        first = next(generate())
        second = {**first, "id": first["id"] + ":conflict", "spans": []}
        exclusions = []
        self.assertEqual(filtered([first, second], exclusions), [])
        self.assertEqual(len(exclusions), 2)
        self.assertEqual({e["reason"] for e in exclusions}, {"conflicting_duplicate_annotations"})

    def test_conflicting_bucket_quarantines_all_orders_and_splits(self):
        first = {**next(generate()), "id": "first", "split": "train"}
        second = {**first, "id": "second", "split": "dev", "spans": []}
        third = {**first, "id": "third", "split": "train"}
        for rows in permutations((first, second, third)):
            exclusions = []
            self.assertEqual(filtered(list(rows), exclusions), [])
            self.assertEqual({e["id"] for e in exclusions}, {"first", "second", "third"})
            self.assertEqual({e["reason"] for e in exclusions}, {"conflicting_duplicate_annotations"})

    def test_width12_core_paths_and_explicit_long_path_stress(self):
        from privacy_gateway.research.train import convert

        pattern = re.compile(r"\w+(?:[-_]\w+)*|\S")

        def splitter(text):
            return ((m.group(), m.start(), m.end()) for m in pattern.finditer(text))

        for row in generate(per_template=1):
            convert(row, splitter, max_width=12, max_words=192, overlap=48)
        value = "/srv/projects/internal/accounts/reports/отчёты/café🧩.txt"
        text, spans = render("Архив: {PRIVATE_LOCATION_OR_PATH}", {"PRIVATE_LOCATION_OR_PATH": value})
        stress = {**next(generate()), "text": text, "spans": spans,
                  "text_hash": digest(normalized(text))}
        validate_row(stress)
        with self.assertRaisesRegex(ValueError, "entity_exceeds_model_span_width"):
            convert(stress, splitter, max_width=12, max_words=192, overlap=48)

    def test_family_leak_and_bad_offsets_are_quarantined(self):
        first = next(generate())
        other = {**first, "id": "other", "split": "dev", "text": first["text"] + " "}
        other["text_hash"] = digest(normalized(other["text"]))
        exclusions = []
        self.assertEqual(len(filtered([first, other], exclusions)), 1)
        broken = {**first, "spans": [{**first["spans"][0], "start": True}]}
        with self.assertRaisesRegex(ValueError, "non_integer_offset"):
            validate_row(broken)

    def test_nfkc_equivalent_text_does_not_cross_splits(self):
        first = dict(next(generate()))
        first.update(text="ＡＢＣ １２３", spans=[], split="train",
                     text_hash=digest(normalized("ＡＢＣ １２３")))
        second = {**first, "id": "second", "split": "dev", "group_id": "different",
                  "scenario_family": "different", "identity_group": "different",
                  "text": "ABC 123", "text_hash": digest(normalized("ABC 123"))}
        exclusions = []
        self.assertEqual(len(filtered([first, second], exclusions)), 1)
        self.assertEqual(exclusions[0]["reason"], "cross_split_normalized")

    def test_nemotron_offsets_repairs_unknown_labels_and_uid_groups(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fixture.parquet"
            source = [
                {"uid": "paired", "text": "123 abc", "locale": "US", "domain": "test",
                 "document_format": "text", "spans": str([
                     {"start": 0, "end": 3, "text": 123, "label": "id"},
                     {"start": 4, "end": 7, "text": "ABC", "label": "secret"}])},
                {"uid": "paired", "text": "xyz", "locale": "international", "domain": "test",
                 "document_format": "text", "spans": str([
                     {"start": 0, "end": 3, "text": "xyz", "label": "secret"}])},
                {"uid": "wrong", "text": "abc abc", "locale": "US", "domain": "test",
                 "document_format": "text", "spans": str([
                     {"start": 1, "end": 4, "text": "abc", "label": "secret"}])},
                {"uid": "unknown", "text": "xyz", "locale": "US", "domain": "test",
                 "document_format": "text", "spans": str([
                     {"start": 0, "end": 3, "text": "xyz", "label": "new_label"}])},
            ]
            pq.write_table(pa.Table.from_pylist(source), path)
            pin = {"sha256": sha256(path), "rows": 4, "repo_id": "nvidia/Nemotron-PII",
                   "revision": "fixture", "license": "CC-BY-4.0",
                   "label_map": {"id": "CLIENT_ID", "secret": "SECRET"}}
            exclusions, counters = [], Counter()
            rows = list(nemotron_rows(path, {"optional_nemotron": pin}, exclusions, counters))
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["group_id"], rows[1]["group_id"])
            self.assertEqual(rows[0]["split"], rows[1]["split"])
            self.assertNotEqual(rows[0]["id"], rows[1]["id"])
            self.assertEqual(rows[0]["language"], "en")
            self.assertEqual(len(rows[0]["annotation_repairs"]), 2)
            self.assertEqual(counters["numeric_string_value_repairs"], 1)
            self.assertEqual(counters["case_equivalent_value_repairs"], 1)
            self.assertEqual({e["reason"] for e in exclusions}, {
                "nemotron_offset_text_mismatch", "nemotron_unmapped_label:new_label"})

    def fixture(self, root):
        data = root / "legacy"
        data.mkdir()
        lock = {"legacy_sources": {}, "legacy_prepared": {}}
        for name, source in SOURCES.items():
            path = data / f"raw/{name}/fixture.txt"
            path.parent.mkdir(parents=True)
            path.write_text("public synthetic fixture\n")
            lock["legacy_sources"][name] = {**source, "files": [
                {"path": f"raw/{name}/fixture.txt", "sha256": sha256(path)}]}
        (data / "sources.lock.json").write_text(json.dumps({"sources": lock["legacy_sources"]}))
        for split in ("train", "dev", "calibration", "public_eval"):
            # Holdout records deliberately remain unique and never get exported.
            row = dict(next(generate()))
            row.update(id=f"legacy:{split}", text=f"A public fixture unique to {split}.",
                       spans=[], split=split, source=SOURCES["en"]["repo_id"],
                       source_split="validation" if split == "dev" else "train",
                       group_id=digest(split), text_hash=digest(f"a public fixture unique to {split}."),
                       ignored_labels={})
            if split == "train":
                # This known missing CLIENT_ID mapping cannot silently become O labels.
                omitted = {**row, "id": "missing-health-id", "ignored_labels": {
                    "health_plan_beneficiary_number": 1}}
                rows = [row, omitted]
            else:
                rows = [row]
            path = data / f"prepared/{split}.jsonl.gz"
            write_rows(path, rows)
            lock["legacy_prepared"][split] = {"path": f"prepared/{split}.jsonl.gz",
                                              "sha256": sha256(path), "rows": len(rows)}
        (data / "prepared/manifest.json").write_text(json.dumps({"splits": lock["legacy_prepared"]}))
        lock_path = root / "lock.json"
        lock_path.write_text(json.dumps(lock))
        return data, lock_path

    def test_prepare_repeats_integrity_and_decoder_contract(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data, lock = self.fixture(root)
            outputs = [root / "one", root / "two"]
            for output in outputs:
                result = prepare(data, output, lock_path=lock, per_template=1)
                self.assertTrue(result["audit"]["valid"])
            manifests = [json.loads((p / "manifest.json").read_text()) for p in outputs]
            self.assertEqual(manifests[0], manifests[1])
            manifest = manifests[0]
            self.assertEqual(manifest["files"]["review/samples.jsonl.gz"]["rows"], 150)
            review = list(read_rows(outputs[0] / "review/samples.jsonl.gz"))
            self.assertGreaterEqual(sum(r["split"] == "dev" for r in review), 100)
            self.assertIn("src/privacy_gateway/research/synthetic.py",
                          manifest["provenance"]["preparation_code_sha256"])
            self.assertEqual(manifest["provenance"]["generator"]["per_template"], 1)
            self.assertIn("unmapped_target_labels:health_plan_beneficiary_number",
                          manifest["quality"]["exclusions"])
            self.assertFalse(any("calibration" in p or "public_eval" in p
                                 for p in manifest["files"]))
            rows = list(read_rows(outputs[0] / "canonical/train.jsonl.gz"))
            self.assertFalse(any(r["id"] == "missing-health-id" for r in rows))
            self.assertEqual(json.loads(decoder(rows[0])["messages"][-1]["content"]),
                             decoder(rows[0])["gold_spans"])
            (outputs[0] / "qwen/train.jsonl.gz").write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "checksum"):
                audit(outputs[0])
            raw = data / "raw/en/fixture.txt"
            raw.write_text("changed")
            with self.assertRaisesRegex(ValueError, "raw_checksum"):
                prepare(data, root / "three", lock_path=lock)
            self.assertFalse((root / "three").exists())


if __name__ == "__main__":
    unittest.main()
