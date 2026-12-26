import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from privacy_gateway.research import training_runtime as rt


def collate(rows):
    return rt.padded_batch(rows, 0, "cpu")


class ToyHead(torch.nn.Module):
    def __init__(self, causal):
        super().__init__()
        self.model = torch.nn.Embedding(8, 4)
        self.head = torch.nn.Linear(4, 8)
        self.causal = causal
        self.fail_train = False

    def forward(self, input_ids, labels, attention_mask):
        logits = self.head(self.model(input_ids))
        if self.causal:
            logits, labels = logits[:, :-1], labels[:, 1:]
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, 8), labels.reshape(-1))
        if self.fail_train and self.training:
            loss = loss + float("nan")
        return SimpleNamespace(loss=loss)


class FastTrainTest(unittest.TestCase):
    def setUp(self):
        self.rows = [
            {
                "id": str(i),
                "input_ids": ids,
                "labels": [ids[0], -100] + ids[2:],
                "attention_mask": [1] * len(ids),
            }
            for i, ids in enumerate(([1, 2, 3], [4, 5, 6, 1, 7], [5, 2, 6, 3]))
        ]

    def train(self, causal, fast, fail=False):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            model = ToyHead(causal)
        model.fail_train = fail
        config = dict(
            method="qwen_sft" if causal else "mmbert",
            schema_version=2,
            learning_rate=0.01,
            encoder_learning_rate=0.01,
            head_learning_rate=0.02,
            max_steps=2,
            seed=42,
            batch_size=2,
            gradient_accumulation=2,
            eval_steps=1,
            save_steps=2,
        )
        with (
            tempfile.TemporaryDirectory() as output,
            patch.dict(os.environ, PRIVACY_FAST_TRAIN=str(fast)),
            patch("builtins.print"),
        ):
            receipt = rt.fit(
                model,
                dict(train=self.rows, dev=self.rows),
                config,
                output,
                collate,
                lambda *_: None,
                causal=causal,
            )
        return model, receipt

    def test_both_heads(self):
        for causal in (True, False):
            with self.subTest(causal=causal):
                original, base = self.train(causal, 0)
                accelerated, fast = self.train(causal, 1)
                self.assertFalse(base["fast_train"])
                self.assertTrue(fast["fast_train"])
                self.assertFalse(fast["fused_adamw"])
                self.assertEqual(fast["eval_batch_size"], 2 if causal else 8)
                for key in (
                    "input_tokens",
                    "supervised_tokens",
                    "seen_document_ids_sha256",
                    "examples_processed",
                ):
                    self.assertEqual(base[key], fast[key])
                self.assertEqual(fast["supervised_tokens"], 12 if causal else 18)
                for key in ("initial_dev_loss", "final_dev_loss"):
                    self.assertAlmostEqual(base[key], fast[key], places=5)
                for x, y in zip(original.parameters(), accelerated.parameters(), strict=True):
                    self.assertTrue(torch.equal(x, y))

    def test_guards(self):
        with patch.dict(os.environ, PRIVACY_FAST_TRAIN="1"):
            self.assertEqual(rt.eval_batch_size({"method": "gliner"}), 1)
        with self.assertRaisesRegex(RuntimeError, "nonfinite train"):
            self.train(True, 1, fail=True)
        self.rows[0]["labels"] = [-100] * 3
        with self.assertRaisesRegex(ValueError, "no supervised"):
            self.train(False, 1)
