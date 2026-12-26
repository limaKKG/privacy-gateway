import gzip
import importlib.util
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from privacy_gateway.assets import sha256
from privacy_gateway.research.sources import TRAIN_LABELS
from privacy_gateway.research.training_runtime import (
    DATA_SELECTION_SEED,
    ROOT,
    audit_corpus,
    encode_sft,
    estimated_budget,
    evaluate_loss,
    fit,
    gpu_job_lock,
    load_config,
    main,
    padded_batch,
    prepare_frozen_qwen_base,
    run_watchdog,
    safe_path,
    select_rows,
)


def prediction_module():
    specification = importlib.util.spec_from_file_location("prediction_fixture", ROOT / "training/predict.py")
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


class CharacterTokenizer:
    eos_token = "!"

    def apply_chat_template(self, messages, **options):
        assert options["enable_thinking"] is False
        return "SYSTEM:" + messages[0]["content"] + " USER:" + messages[1]["content"] + " ASSISTANT:"

    def __call__(self, value, **options):
        assert options["truncation"] is False
        return {"input_ids": [ord(x) for x in value],
                "offset_mapping": [(i, i + 1) for i in range(len(value))]}


def example(identifier="id"):
    text = "😀 Анна " + identifier
    gold = [{"start": 2, "end": 6, "label": "PERSON"}]
    return {"id": identifier, "text": text, "gold_spans": gold, "group_id": identifier,
            "identity_group": identifier, "split": identifier,
            "label_scope": "all_target_labels", "annotated_labels": list(TRAIN_LABELS),
            "messages": [{"role": "system", "content": "Return spans."},
                         {"role": "user", "content": text},
                         {"role": "assistant", "content": json.dumps(gold)}]}


def make_corpus(root):
    root.mkdir()
    (root / "qwen").mkdir()
    manifest = {"schema_version": 1, "labels": list(TRAIN_LABELS), "files": {}}
    for split in ("train", "dev"):
        name = f"qwen/{split}.jsonl.gz"
        path = root / name
        with gzip.open(path, "wt") as stream:
            stream.write(json.dumps(example(split)) + "\n")
        manifest["files"][name] = {"sha256": sha256(path), "rows": 1,
                                    "split": split, "format": "qwen_sft"}
    (root / "manifest.json").write_text(json.dumps(manifest))
    return manifest


class RuntimeTests(unittest.TestCase):
    def test_selection_is_fixed_across_optimizer_seeds(self):
        rows = [{"id": f"row-{number:04d}"} for number in range(500)]
        selections = {}
        for seed in (42, 43, 44):
            config = {"seed": seed, "train_rows": 128, "dev_rows": 256}
            selections[seed] = {split: [row["id"] for row in select_rows(rows, config, split)]
                                for split in ("train", "dev")}
        self.assertEqual(DATA_SELECTION_SEED, 42)
        self.assertEqual(selections[42], selections[43])
        self.assertEqual(selections[42], selections[44])

    def test_watchdog_kills_term_ignoring_descendant_after_leader_exit(self):
        for mode in ("timeout", "failure", "success", "interrupt"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "child.pid"
                child_code = (
                    "import os,signal,sys,time;from pathlib import Path;"
                    "signal.signal(signal.SIGTERM,signal.SIG_IGN);"
                    "Path(sys.argv[1]).write_text(str(os.getpid()));time.sleep(60)"
                )
                parent_code = "\n".join([
                    "import subprocess,sys,time", "from pathlib import Path",
                    f"subprocess.Popen([sys.executable, '-c', {child_code!r}, {str(path)!r}])",
                    f"while not Path({str(path)!r}).exists(): time.sleep(0.01)",
                    "sys.exit(7)" if mode == "failure" else "sys.exit(0)" if mode == "success"
                    else "time.sleep(60)",
                ])
                command = [sys.executable, "-c", parent_code]
                real_popen = subprocess.Popen

                def interrupted_popen(*args, **kwargs):
                    process = real_popen(*args, **kwargs)
                    original_wait = process.wait
                    interrupted = False

                    def wait(timeout=None):
                        nonlocal interrupted
                        if not interrupted:
                            deadline = time.monotonic() + 3
                            while not path.exists() and time.monotonic() < deadline:
                                time.sleep(0.01)
                            interrupted = True
                            raise KeyboardInterrupt("fixture interruption")
                        return original_wait(timeout=timeout)

                    process.wait = wait
                    return process

                try:
                    if mode == "timeout":
                        with self.assertRaises(TimeoutError):
                            run_watchdog(command, directory, 1)
                    elif mode == "failure":
                        with self.assertRaises(RuntimeError):
                            run_watchdog(command, directory, 3)
                    elif mode == "interrupt":
                        with patch("privacy_gateway.research.training_runtime.subprocess.Popen",
                                   side_effect=interrupted_popen), self.assertRaises(KeyboardInterrupt):
                            run_watchdog(command, directory, 3)
                    else:
                        run_watchdog(command, directory, 3)
                    self.assertTrue(path.exists(), "descendant fixture did not start")
                    child_pid = int(path.read_text())
                    deadline = time.monotonic() + 3
                    while time.monotonic() < deadline:
                        try:
                            os.kill(child_pid, 0)
                        except ProcessLookupError:
                            break
                        time.sleep(0.01)
                    with self.assertRaises(ProcessLookupError):
                        os.kill(child_pid, 0)
                finally:
                    if path.exists():
                        try:
                            os.kill(int(path.read_text()), signal.SIGKILL)
                        except ProcessLookupError:
                            pass

    def test_frozen_base_precision_policy_matches_train_reload_inference(self):
        try:
            import peft  # noqa: F401
            import torch
            from transformers import GPT2Config, GPT2LMHeadModel
        except ImportError:
            self.skipTest("isolated PEFT training API dependencies absent")
        config = GPT2Config(vocab_size=32, n_positions=32, n_embd=16, n_layer=1, n_head=2)

        def fresh():
            model = GPT2LMHeadModel(GPT2Config(**config.to_dict())).to(dtype=torch.bfloat16)
            # Exercise PEFT's k-bit hook branch without loading pretrained/quantized weights.
            model.is_loaded_in_4bit = True
            return model

        trained = prepare_frozen_qwen_base(fresh(), training=True)
        reload_base = prepare_frozen_qwen_base(fresh(), training=False)
        baseline_base = prepare_frozen_qwen_base(fresh(), training=False)
        expected = {name: torch.float32 for name, _ in trained.named_parameters()}
        for model in (trained, reload_base, baseline_base):
            self.assertEqual({name: p.dtype for name, p in model.named_parameters()}, expected)
            self.assertTrue(all(not p.requires_grad for p in model.parameters()))
        self.assertTrue(trained.is_gradient_checkpointing)
        self.assertFalse(trained.config.use_cache)
        for model in (reload_base, baseline_base):
            self.assertFalse(model.is_gradient_checkpointing)
            self.assertEqual(len(model.get_input_embeddings()._forward_hooks), 0)
            self.assertTrue(model.config.use_cache)
        prepare_frozen_qwen_base(trained, training=False)
        self.assertFalse(trained.is_gradient_checkpointing)
        self.assertEqual(len(trained.get_input_embeddings()._forward_hooks), 0)

    def test_assistant_only_mask_and_no_truncation(self):
        row = example()
        tokens = encode_sft(row, CharacterTokenizer(), 2048)
        supervised = "".join(chr(v) for v in tokens["labels"] if v != -100)
        self.assertEqual(supervised, row["messages"][-1]["content"] + "!")
        self.assertGreater(tokens["labels"].count(-100), len(row["text"]))
        with self.assertRaisesRegex(ValueError, "no_truncation"):
            encode_sft(row, CharacterTokenizer(), 5)
        row["messages"][1]["content"] = "normalized text"
        with self.assertRaisesRegex(ValueError, "original Unicode"):
            encode_sft(row, CharacterTokenizer(), 2048)

    def test_manifest_tamper_and_forbidden_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "corpus"
            manifest = make_corpus(root)
            rows, _ = audit_corpus(root, "qwen_sft")
            self.assertEqual(len(rows["train"]), 1)
            with (root / "qwen/train.jsonl.gz").open("ab") as stream:
                stream.write(b"tamper")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                audit_corpus(root, "qwen_sft")
            for name in ("../outside", "/etc/passwd", "qwen/../../outside", "public_eval/x",
                         "qwen//train.jsonl.gz", "qwen\\train.jsonl.gz"):
                with self.assertRaises(ValueError):
                    safe_path(root, name)
            (root / "escape").symlink_to(Path(directory))
            with self.assertRaisesRegex(ValueError, "symlink"):
                safe_path(root, "escape/secret")
            manifest["files"]["holdout/secret"] = dict(next(iter(manifest["files"].values())))
            (root / "manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "held-out"):
                audit_corpus(root, "qwen_sft")

    def test_budget_and_all_configs(self):
        for path in (ROOT / "training/configs").glob("*.json"):
            config, _ = load_config(path)
            self.assertLess(estimated_budget(config, 0.5)["total_with_spent_and_reserve_usd"], 100)
            with self.assertRaises(ValueError):
                estimated_budget(config, 1000)
            for rate in (None, float("nan"), float("inf"), -1, 0):
                with self.assertRaises(ValueError):
                    estimated_budget(config, rate)

    def test_group_scope_and_normalized_text_leakage(self):
        for mutation, error in (
            ({"group_id": "train"}, "group_id leakage"),
            ({"identity_group": "train"}, "identity_group leakage"),
            ({"label_scope": "partial_target_labels"}, "all target labels"),
            ({"identity_group": None, "source": "local-fictional-v2"}, "must be declared"),
        ):
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory) / "corpus"
                manifest = make_corpus(root)
                row = example("dev")
                row.update(mutation)
                path = root / "qwen/dev.jsonl.gz"
                with gzip.open(path, "wt") as stream:
                    stream.write(json.dumps(row) + "\n")
                manifest["files"]["qwen/dev.jsonl.gz"]["sha256"] = sha256(path)
                (root / "manifest.json").write_text(json.dumps(manifest))
                with self.assertRaisesRegex(ValueError, error):
                    audit_corpus(root, "qwen_sft")

    def test_padding_is_never_supervised(self):
        try:
            import torch
        except ImportError:
            self.skipTest("optional torch dependency absent")
        first = {"input_ids": [1, 2, 3], "attention_mask": [1, 1, 1], "labels": [-100, 2, 3]}
        second = {"input_ids": [1, 2], "attention_mask": [1, 1], "labels": [-100, 2]}
        result = padded_batch([first, second], 0, "cpu")
        self.assertEqual(int(result["labels"][1, 2]), -100)
        self.assertEqual(int(result["attention_mask"][1, 2]), 0)
        self.assertEqual(result["labels"].dtype, torch.long)

    def test_lock_timeout_and_startup_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lock"
            with gpu_job_lock(path), self.assertRaisesRegex(RuntimeError, "another"):
                with gpu_job_lock(path):
                    pass
            with gpu_job_lock(path):
                pass
            with self.assertRaisesRegex(TimeoutError, "wall-clock"):
                run_watchdog([sys.executable, "-c", "import time; time.sleep(20)"], directory, 0.05)
            with self.assertRaisesRegex(RuntimeError, "exit code"):
                run_watchdog([sys.executable, "-c", "raise RuntimeError('fixture')"], directory, 5)

    def test_dry_run_output_reuse_and_cpu_failure_receipt(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            make_corpus(root / "corpus")
            args = ["--config", str(ROOT / "training/configs/qwen-0.6b-smoke-seed42.json"),
                    "--corpus-root", str(root / "corpus"), "--output", str(root / "run")]
            with patch("builtins.print"):
                main(args + ["--dry-run"])
            with self.assertRaises(FileExistsError):
                main(args + ["--dry-run"])
            args[-1] = str(root / "cpu")
            with patch("privacy_gateway.research.training_runtime.check_cuda",
                       side_effect=RuntimeError("CUDA required")):
                with self.assertRaisesRegex(RuntimeError, "CUDA required"):
                    main(args + ["--execute", "--hourly-rate-usd", "0.5"])
            receipt = json.loads((root / "cpu/run.json").read_text())
            self.assertEqual(receipt["status"], "failed")
            self.assertFalse(receipt["training_executed"])
            self.assertEqual(receipt["optimizer_steps"], 0)

    def test_cpu_random_fixture_twenty_step_save_reload(self):
        try:
            import torch
            from transformers import GPT2Config, GPT2LMHeadModel
        except ImportError:
            self.skipTest("optional model dependencies absent")
        torch.set_num_threads(1)
        torch.manual_seed(42)
        model = GPT2LMHeadModel(GPT2Config(vocab_size=32, n_positions=32, n_embd=16,
                                         n_layer=1, n_head=2, resid_pdrop=0, embd_pdrop=0,
                                         attn_pdrop=0, bos_token_id=1, eos_token_id=2))
        row = {"input_ids": [1, 4, 7, 9, 2], "attention_mask": [1] * 5,
               "labels": [-100, -100, 7, 9, 2]}
        data = {"train": [row], "dev": [row]}
        config, _ = load_config(ROOT / "training/configs/qwen-0.6b-smoke-seed42.json")
        config.update(gradient_accumulation=1, learning_rate=0.005)

        def collate(examples):
            return padded_batch(examples, 0, "cpu")

        with tempfile.TemporaryDirectory() as directory, patch("builtins.print"):
            result = fit(model, data, config, directory, collate,
                         lambda m, p: m.save_pretrained(p, safe_serialization=True))
            loaded = GPT2LMHeadModel.from_pretrained(result["checkpoint"], local_files_only=True)
            reloaded_loss = evaluate_loss(loaded, data["dev"], collate)
            self.assertAlmostEqual(result["final_dev_loss"], reloaded_loss, places=6)
            self.assertLess(result["final_dev_loss"], result["initial_dev_loss"])
            self.assertEqual(result["steps"], 20)
            events = [json.loads(line) for line in (Path(directory) / "metrics.jsonl").read_text().splitlines()]
            self.assertEqual(len([x for x in events if x.get("gradient_norm", 0) > 0]), 20)


class PredictionBridgeTests(unittest.TestCase):
    def test_strict_json_and_duplicates_remain_visible(self):
        module = prediction_module()
        row = example("dev")
        encoded = json.dumps(row["gold_spans"] * 2)
        result = module.decode_completion(row["text"], encoded)
        self.assertIsNone(result["parse_error"])
        self.assertEqual(len(result["spans"]), 2)
        for completion in ("```json\n[]\n```", "reasoning []", "null", "[{bad json]",
                           '[{"start":0,"end":9999,"label":"PERSON"}]'):
            result = module.decode_completion(row["text"], completion)
            self.assertTrue(result["parse_error"])
            self.assertEqual(result["spans"], [])

    def test_inference_failures_do_not_drop_gold_ids(self):
        module = prediction_module()
        rows = [{"id": "ok", "text": "clean", "spans": [{"secret": "never passed"}]},
                {"id": "length", "text": "too long"}, {"id": "format", "text": "bad format"}]
        seen = []

        def infer(text):
            self.assertIsInstance(text, str)
            seen.append(text)
            if text == "too long":
                raise ValueError("input_exceeds_limit_no_truncation")
            return module.decode_completion(text, "no JSON" if text == "bad format" else "[]")

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "partial.jsonl"
            result = module.predict_rows(rows, infer, lambda: None, path, 1)
            predictions = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual([x["id"] for x in predictions], [x["id"] for x in rows])
            self.assertEqual(result["parse_failures"], 2)
            self.assertTrue(all(x["latency_ms"] >= 0 for x in predictions))
            self.assertEqual(len(seen), 4)
            with self.assertRaises(FileExistsError):
                module.predict_rows(rows, infer, lambda: None, path, 0)

    def test_timeout_completion_has_all_ids_without_fake_latency(self):
        module = prediction_module()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            partial = root / "partial.jsonl"
            partial.write_text(json.dumps({"id": "a", "spans": [], "parse_error": None,
                                          "latency_ms": 1.0}) + "\n" + '{"id":"b"')
            result = module.finalize_predictions([{"id": "a"}, {"id": "b"}], partial,
                                                   root / "predictions.jsonl", "wall timeout")
            rows = [json.loads(line) for line in (root / "predictions.jsonl").read_text().splitlines()]
            self.assertEqual(result["missing_worker_records"], 1)
            self.assertEqual(result["malformed_worker_lines"], 1)
            self.assertEqual(rows[1]["parse_error"], "wall timeout")
            self.assertIsNone(rows[1]["latency_ms"])

    def test_standalone_hashed_canonical_dev(self):
        module = prediction_module()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "original-dev.jsonl"
            row = example("dev")
            row["spans"] = row.pop("gold_spans")
            path.write_text(json.dumps(row) + "\n")
            rows, proof = module.load_dev(None, 0, 42, gold=path, gold_sha256=sha256(path))
            self.assertEqual(rows[0]["id"], "dev")
            self.assertEqual(proof["origin"], "explicit_dev_gold")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                module.load_dev(None, 0, 42, gold=path, gold_sha256="0" * 64)
            row["split"] = "train"
            path.write_text(json.dumps(row) + "\n")
            with self.assertRaisesRegex(ValueError, "dev rows"):
                module.load_dev(None, 0, 42, gold=path, gold_sha256=sha256(path))

    def test_qwen_input_limit_does_not_truncate(self):
        module = prediction_module()

        class FakeTokenizer:
            def apply_chat_template(self, messages, **options):
                self.options = options
                self.messages = messages
                return "prefix"

            def __call__(self, value, **options):
                self.token_options = options

                class TokenIds:
                    shape = (1, 100)

                return {"input_ids": TokenIds()}

        tokenizer = FakeTokenizer()
        with self.assertRaisesRegex(ValueError, "no_truncation"):
            module.qwen_inputs(tokenizer, "original", "system", 99)
        self.assertFalse(tokenizer.options["enable_thinking"])
        self.assertFalse(tokenizer.token_options["truncation"])
        self.assertEqual([m["role"] for m in tokenizer.messages], ["system", "user"])
