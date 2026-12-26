import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from training import predict


class Tokenizer:
    eos_token_id = 9

    def decode(self, ids, **kwargs):
        return "[]" if ids in ([1], [1, 1, 1]) else "invalid"


class Model:
    def generate(self, input_ids, attention_mask, **kwargs):
        assert torch.equal(input_ids.ne(9), attention_mask.bool())
        if len(input_ids) > 2:
            raise RuntimeError("simulate OOM")
        extra = torch.tensor([[1, 9, 9] if row[-1] == 2 else [1, 1, 1] for row in input_ids])
        return torch.cat([input_ids, extra], dim=1)


class TestBatch(unittest.TestCase):
    def test_padding_order_limits_and_fallback(self):
        def inputs(tok, text, system, limit):
            if len(text) > limit:
                raise ValueError("too long")
            return {"input_ids": torch.tensor([[int(x) for x in text]])}

        rows = [dict(id=str(i), text=t) for i, t in enumerate(["122", "1", "12", "11111"])]
        with tempfile.TemporaryDirectory() as d, patch.object(predict, "qwen_inputs", inputs):
            out = Path(d) / "rows"
            stats = predict.batch_extract(
                rows,
                Tokenizer(),
                Model(),
                "",
                dict(batch_size=8, max_input_tokens=4, max_new_tokens=3, representation="grounded"),
                out,
                "cpu",
            )
            self.assertEqual(stats["retries"], 1)
            final = Path(d) / "final"
            predict.finalize_predictions(rows, out, final)
            records = list(map(json.loads, final.read_text().splitlines()))
            self.assertEqual([r["id"] for r in records], ["0", "1", "2", "3"])
            self.assertEqual(records[0]["output_tokens"], 2)
            self.assertTrue(records[1]["generation_hit_limit"])
            self.assertEqual(records[2]["input_tokens"], 2)
            self.assertIn("too long", records[3]["parse_error"])
            self.assertEqual(stats["parse_failures"], 1)
