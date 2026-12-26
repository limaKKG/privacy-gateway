"""Deterministic unit/contract fixtures; these are not model benchmark measurements."""

import gzip
import importlib.util
import io
import json
import math
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path

from privacy_gateway.research.metrics import (
    evaluate_predictions,
    paired_cluster_bootstrap,
    plot_output_paths,
    read_jsonl,
)


def gold(identifier="a", text="Alice says hi", spans=None, **extra):
    return {"id": identifier, "text": text, "spans": spans if spans is not None else [
        {"start": 0, "end": 5, "label": "PERSON", "text": "Alice"}],
        "language": "en", "source": "unit-fixture", "group_id": identifier, **extra}


def prediction(identifier="a", spans=None, **extra):
    return {"id": identifier, "spans": spans if spans is not None else [
        {"start": 0, "end": 5, "label": "PERSON"}], **extra}


def load_cli():
    spec = importlib.util.spec_from_file_location(
        "evaluate_predictions_script", Path(__file__).resolve().parents[1]
        / "scripts/evaluate_predictions.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def directory_snapshot(root):
    return {str(path.relative_to(root)): (
        ("symlink", str(path.readlink())) if path.is_symlink() else
        ("directory", None) if path.is_dir() else ("file", path.read_bytes()))
        for path in root.rglob("*")}


class ResearchMetrics(unittest.TestCase):
    def evaluate(self, rows, predictions):
        return evaluate_predictions(rows, predictions)

    def test_exact_unicode_half_open(self):
        row = gold(text="🗝️ Иван!", spans=[{"start": 3, "end": 7, "label": "PERSON", "text": "Иван"}])
        report, docs = self.evaluate([row], [prediction(spans=[{
            "start": 3, "end": 7, "label": "PERSON"}])])
        self.assertEqual(report["overall"]["metrics"]["exact_f1"], 1)
        self.assertEqual(report["overall"]["counts"]["gold_chars"], 4)
        self.assertEqual(docs[0]["characters"], 8)

    def test_all_negative_zero_denominators(self):
        report, _ = self.evaluate([gold(text="", spans=[])], [prediction(spans=[])])
        metrics = report["overall"]["metrics"]
        for key in ("exact_precision", "exact_recall", "exact_f1", "full_span_coverage",
                    "gold_character_coverage", "extra_masked_char_fraction"):
            self.assertIsNone(metrics[key])
        self.assertEqual(metrics["document_any_uncovered_rate"], 0)
        self.assertEqual(metrics["annotated_negative_false_positive_document_rate"], 0)

    def test_all_negative_false_positive(self):
        report, _ = self.evaluate([gold(spans=[])], [prediction()])
        metrics = report["overall"]["metrics"]
        self.assertIsNone(metrics["exact_recall"])
        self.assertEqual(metrics["exact_precision"], 0)
        self.assertEqual(metrics["exact_f1"], 0)
        self.assertEqual(metrics["annotated_negative_false_positive_document_rate"], 1)

    def test_missing_extra_duplicate_ids_rejected(self):
        for rows in ([], [prediction("x")], [prediction(), prediction()]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                self.evaluate([gold()], rows)
        with self.assertRaisesRegex(ValueError, "duplicate id"):
            self.evaluate([gold(), gold()], [prediction()])

    def test_overlapping_masks_union_and_wrong_label_coverage(self):
        report, _ = self.evaluate([gold(text="abcdefghij", spans=[
            {"start": 2, "end": 7, "label": "PERSON"},
            {"start": 5, "end": 9, "label": "SECRET"}])], [prediction(spans=[
                {"start": 0, "end": 6, "label": "ADDRESS"},
                {"start": 4, "end": 8, "label": "ADDRESS"}])])
        counts = report["overall"]["counts"]
        self.assertEqual(counts["gold_chars"], 7)
        self.assertEqual(counts["covered_gold_chars"], 6)
        self.assertEqual(counts["predicted_chars"], 8)
        self.assertEqual(counts["extra_masked_chars"], 2)
        self.assertEqual(counts["non_gold_chars"], 3)
        self.assertEqual(counts["fully_covered_spans"], 1)
        self.assertEqual(counts["exact_tp"], 0)
        self.assertEqual(report["by_label"]["PERSON"]["metrics"]["full_span_coverage"], 1)

    def test_duplicate_invalid_spans_are_penalized_and_reported(self):
        report, docs = self.evaluate([gold()], [prediction(spans=[
            {"start": 0, "end": 5, "label": "PERSON"},
            {"start": 0, "end": 5, "label": "PERSON"},
            {"start": -1, "end": 100, "label": "PERSON"},
            {"start": 0, "end": 5, "label": "UNKNOWN"},
            {"start": True, "end": 5, "label": "PERSON"},
            {"start": 0, "end": 5, "label": "PERSON", "text": "Bob"},
        ])])
        counts = report["overall"]["counts"]
        self.assertEqual(counts["predicted_spans"], 6)
        self.assertEqual(counts["exact_tp"], 1)
        self.assertEqual(counts["duplicate_spans"], 1)
        self.assertEqual(counts["invalid_spans"], 4)
        self.assertEqual(report["overall"]["metrics"]["exact_precision"], 1 / 6)
        self.assertEqual(len(docs[0]["span_errors"]), 5)

    def test_parse_failure_zero_effective_predictions_no_drop(self):
        report, docs = self.evaluate([gold()], [prediction(parse_error="timeout")])
        counts, metrics = report["overall"]["counts"], report["overall"]["metrics"]
        self.assertEqual(counts["submitted_spans"], 1)
        self.assertEqual(counts["predicted_spans"], 0)
        self.assertEqual(metrics["document_any_uncovered_rate"], 1)
        self.assertEqual(metrics["parse_failure_rate"], 1)
        self.assertEqual(docs[0]["parse_error"], "timeout")

    def test_invalid_gold_and_implicit_parse_failure_rejected(self):
        bad = gold(spans=[{"start": 0, "end": 999, "label": "PERSON"}])
        with self.assertRaisesRegex(ValueError, "gold a"):
            self.evaluate([bad], [prediction()])
        with self.assertRaisesRegex(ValueError, "explicit parse_error"):
            self.evaluate([gold()], [{"id": "a", "spans": "invalid"}])

    def test_latency_only_supplied_measurements_and_finite_values(self):
        report, _ = self.evaluate([gold("a"), gold("b"), gold("c")],
                                 [prediction("a", latency_ms=10), prediction("b", latency_ms=30),
                                  prediction("c")])
        self.assertEqual(report["latency_ms"]["n"], 2)
        self.assertEqual(report["latency_ms"]["missing"], 1)
        self.assertEqual(report["latency_ms"]["p50"], 20)
        self.assertEqual(report["latency_ms"]["p95"], 29)
        for value in (True, -1, math.nan, math.inf, "2"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.evaluate([gold()], [prediction(latency_ms=value)])

    def test_paired_bootstrap_seeded_recomputed_and_same_clusters(self):
        rows = [gold(str(i), group_id=f"group-{i // 2}") for i in range(8)]
        _, base = self.evaluate(rows, [prediction(str(i), spans=[]) for i in range(8)])
        _, candidate = self.evaluate(rows, [prediction(str(i)) for i in range(8)])
        first = paired_cluster_bootstrap(base, candidate, replicates=100)
        self.assertEqual(first, paired_cluster_bootstrap(base, candidate, replicates=100))
        self.assertEqual(first["clusters"], 4)
        self.assertEqual(first["cluster_sizes"], [2, 2, 2, 2])
        delta = first["contrasts"]["document_any_uncovered_rate"]
        self.assertEqual(delta["candidate_minus_baseline"], -1)
        self.assertEqual(delta["ci95"], [-1, -1])
        self.assertEqual(first["denominators"]["baseline"]["documents"], 8)

    def test_template_connections_never_split_and_one_cluster_no_ci(self):
        rows = [gold("a", group_id="a", template_id="shared"),
                gold("b", group_id="b", template_id="shared")]
        _, docs = self.evaluate(rows, [prediction("a"), prediction("b")])
        result = paired_cluster_bootstrap(docs, docs, replicates=20)
        self.assertEqual(result["clusters"], 1)
        self.assertEqual(result["status"], "insufficient_clusters")
        self.assertIsNone(result["contrasts"]["exact_f1"]["ci95"])
        cross_source = [dict(doc, source="other") if doc["id"] == "b" else doc for doc in docs]
        with self.assertRaisesRegex(ValueError, "crosses source"):
            paired_cluster_bootstrap(cross_source, cross_source)

    def test_identity_cluster_connections_and_undefined_bootstrap_replicates(self):
        rows = [gold("a", group_id="one", identity_group="shared"),
                gold("b", group_id="two", identity_group="shared"),
                gold("c", group_id="three", spans=[])]
        _, docs = self.evaluate(rows, [prediction("a"), prediction("b"), prediction("c", spans=[])])
        result = paired_cluster_bootstrap(docs, docs, replicates=100)
        self.assertEqual(result["clusters"], 2)
        self.assertEqual(result["cluster_sizes"], [1, 2])
        self.assertTrue(result["few_cluster_warning"])
        contrast = result["contrasts"]["exact_recall"]
        self.assertGreater(contrast["undefined_replicates"], 0)
        self.assertLess(contrast["defined_replicates"], 100)
        self.assertEqual(contrast["ci95"], [0, 0])

    def test_pairing_missing_group_and_mismatch_rejected(self):
        _, docs = self.evaluate([gold()], [prediction()])
        with self.assertRaisesRegex(ValueError, "identical"):
            paired_cluster_bootstrap(docs, [])
        changed = [dict(docs[0], group_id=None)]
        with self.assertRaisesRegex(ValueError, "requires group_id"):
            paired_cluster_bootstrap(changed, changed)
        with self.assertRaisesRegex(ValueError, "metadata mismatch"):
            paired_cluster_bootstrap(docs, [dict(docs[0], language="ru")])

    def test_jsonl_gzip_and_cli_are_deterministic_fixture_contract(self):
        module = load_cli()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gold_path, pred_path, output = root / "gold.jsonl.gz", root / "pred.jsonl", root / "out.json"
            with gzip.open(gold_path, "wt", encoding="utf-8") as destination:
                destination.write(json.dumps(gold()) + "\n")
            pred_path.write_text(json.dumps(prediction()) + "\n")
            self.assertEqual(len(read_jsonl(gold_path)), 1)
            argv = ["--gold", str(gold_path), "--predictions", str(pred_path), "--output", str(output)]
            self.assertEqual(module.main(argv), 0)
            original = output.read_bytes()
            output.unlink()
            output.with_suffix(".documents.jsonl").unlink()
            self.assertEqual(module.main(argv), 0)
            self.assertEqual(output.read_bytes(), original)
            summary = json.loads(original)
            self.assertEqual(summary["figures"], [])
            self.assertTrue(output.with_suffix(".documents.jsonl").is_file())
            self.assertEqual(len(summary["inputs"]["gold"]["sha256"]), 64)

    def assert_cli_rejects_without_writes(self, root, argv, message):
        before, stderr = directory_snapshot(root), io.StringIO()
        with redirect_stderr(stderr), self.assertRaises(SystemExit) as raised:
            load_cli().main(argv)
        self.assertEqual(raised.exception.code, 2)
        self.assertIn(message, stderr.getvalue())
        self.assertEqual(directory_snapshot(root), before)

    def cli_fixture(self, root):
        gold_path, pred_path = root / "gold.jsonl", root / "pred.jsonl"
        gold_path.write_text(json.dumps(gold()) + "\n")
        pred_path.write_text(json.dumps(prediction()) + "\n")
        return ["--gold", str(gold_path), "--predictions", str(pred_path),
                "--output", str(root / "new-results" / "metrics.json"),
                "--plots-dir", str(root / "plots")]

    def test_cli_reserved_figures_never_overwrite_any_input(self):
        for input_flag in ("--gold", "--predictions", "--baseline"):
            for name in (path.name for path in plot_output_paths("unused")):
                with self.subTest(input=input_flag, figure=name), tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    argv = self.cli_fixture(root)
                    plots = root / "plots"
                    plots.mkdir()
                    collision = plots / name
                    collision.write_text(json.dumps(gold() if input_flag == "--gold"
                                                    else prediction()) + "\n")
                    if input_flag == "--baseline":
                        argv.extend([input_flag, str(collision)])
                    else:
                        argv[argv.index(input_flag) + 1] = str(collision)
                    self.assert_cli_rejects_without_writes(root, argv, "must not overwrite input")

    def test_cli_rejects_cross_output_and_ancestor_collisions(self):
        for name in (path.name for path in plot_output_paths("unused")):
            with self.subTest(figure=name), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                argv = self.cli_fixture(root)
                argv[argv.index("--output") + 1] = str(root / "plots" / name)
                self.assert_cli_rejects_without_writes(root, argv, "must be distinct")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            argv = self.cli_fixture(root)
            output = root / "same.jsonl"
            argv[argv.index("--output") + 1] = str(output)
            argv.extend(["--per-document", str(output)])
            self.assert_cli_rejects_without_writes(root, argv, "must be distinct")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            argv = self.cli_fixture(root)
            argv[argv.index("--output") + 1] = str(root / "plots")
            self.assert_cli_rejects_without_writes(root, argv, "must not contain other output")

    def test_cli_rejects_existing_output_before_any_write(self):
        for kind in ("summary", "documents", *[path.name for path in plot_output_paths("unused")]):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                argv = self.cli_fixture(root)
                if kind in ("summary", "documents"):
                    path = root / "new-results" / ("metrics.json" if kind == "summary"
                                                   else "metrics.documents.jsonl")
                else:
                    path = root / "plots" / kind
                path.parent.mkdir(parents=True)
                path.write_bytes(b"existing result must survive\n")
                self.assert_cli_rejects_without_writes(root, argv, "output already exists")

    def test_cli_rejects_file_directory_and_dangling_symlinks(self):
        for kind in ("input-link", "unrelated-link", "dangling-link", "directory-link"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                argv = self.cli_fixture(root)
                plots = root / "plots"
                if kind == "directory-link":
                    target = root / "actual-plots"
                    target.mkdir()
                    plots.symlink_to(target, target_is_directory=True)
                else:
                    plots.mkdir()
                    target = root / ("gold.jsonl" if kind == "input-link" else "other")
                    if kind == "unrelated-link":
                        target.write_text("unrelated content\n")
                    (plots / "length-vs-coverage.svg").symlink_to(target)
                self.assert_cli_rejects_without_writes(
                    root, argv, "must not overwrite input" if kind == "input-link" else "symbolic link")


if __name__ == "__main__":
    unittest.main()
