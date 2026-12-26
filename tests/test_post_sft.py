import copy
import json
import random
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "training"), *sys.path]):
    from training import post_sft


class TinyLM(torch.nn.Module):
    """The input token indexes a learnable row of next-token logits."""

    def __init__(self):
        super().__init__()
        self.table = torch.nn.Parameter(torch.eye(5))

    @property
    def device(self):
        return self.table.device

    def forward(self, input_ids, use_cache):
        return SimpleNamespace(logits=self.table[input_ids])


class PostSFTTest(unittest.TestCase):
    def test_pair(self):
        gold = '[{"text":"Маша","label":"PERSON","occurrence":1}]'
        row = dict(
            text="Маша here",
            gold_spans=[dict(start=0, end=4, label="PERSON")],
            messages=[{}, {}, dict(content=gold)],
        )
        rng = random.Random(42)
        negatives = set()
        for _ in range(10):
            chosen, rejected = post_sft.pair(row, rng)
            self.assertEqual(chosen, gold)
            self.assertEqual(post_sft.score(row, chosen), 1)
            self.assertTrue(-1 < post_sft.score(row, rejected) < 1)
            items = json.loads(rejected)
            negatives.add(items[0]["label"] if items else "missing")
        self.assertEqual(negatives, {"missing", "PRIVATE_ORG"})
        row["messages"][2]["content"] = "[]"
        row["gold_spans"] = []
        self.assertIsNone(post_sft.pair(row, rng))

    def test_shift_mask_and_preference_update(self):
        for method in ("dpo", "grpo"):
            with self.subTest(method=method):
                policy = TinyLM()
                reference = copy.deepcopy(policy).requires_grad_(False)
                optimizer = torch.optim.SGD(policy.parameters(), lr=0.1)
                args = ([1, 2], [[2, 3, 0], [4, 0]], 0)
                ref, _ = post_sft.logps(reference, *args)
                current, mask = post_sft.logps(policy, *args)
                self.assertEqual(mask.tolist(), [[True, True, True], [True, True, False]])
                logits = reference.table.log_softmax(-1)
                expected = torch.tensor(
                    [
                        [logits[2, 2], logits[2, 3], logits[3, 0]],
                        [logits[2, 4], logits[4, 0], 0.0],
                    ]
                )
                torch.testing.assert_close(current, expected)
                torch.testing.assert_close(current, ref)
                if method == "dpo":
                    loss = post_sft.dpo(*current.sum(1).chunk(2), *ref.sum(1).chunk(2))
                else:
                    loss = post_sft.grpo(
                        current, current.detach(), ref, mask, torch.tensor([1.0, 0.0])
                    )
                loss.backward()
                self.assertIsNone(reference.table.grad)
                optimizer.step()
                after, _ = post_sft.logps(policy, *args)
                change = (after - ref).sum(1)
                self.assertGreater(change[0].item(), 0)
                self.assertLess(change[1].item(), 0)
                torch.testing.assert_close(reference.table, torch.eye(5))
                torch.testing.assert_close(policy.table[1], reference.table[1])
