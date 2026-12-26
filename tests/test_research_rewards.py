import json
import unittest

from privacy_gateway.research.rewards import grpo_rewards, span_reward


class RewardTests(unittest.TestCase):
    def setUp(self):
        self.text = "😀 Привет, Анна!"
        start = self.text.index("Анна")
        self.gold = [{"start": start, "end": start + 4, "label": "PERSON"}]

    def test_exact_unicode_and_empty(self):
        self.assertEqual(span_reward(self.text, self.gold, json.dumps(self.gold))["reward"], 1)
        self.assertEqual(span_reward("нет PII", [], "[]")["reward"], 1)
        self.assertEqual(span_reward(self.text, self.gold, "[]")["reward"], 0)

    def test_reward_hacking(self):
        completion = json.dumps(self.gold * 5)
        result = span_reward(self.text, self.gold, completion)
        self.assertLess(result["reward"], 1)
        whole = [{"start": 0, "end": len(self.text), "label": "PERSON"}]
        result = span_reward(self.text, self.gold, json.dumps(whole))
        self.assertLess(result["reward"], 0)
        for completion in ("```json\n[]\n```", "reasoning: []", "null", "{}", "[NaN]",
                           '[{"start":0,"start":1,"end":2,"label":"PERSON"}]',
                           '[{"start":true,"end":2,"label":"PERSON"}]',
                           '[{"start":-1,"end":2,"label":"PERSON"}]',
                           '[{"start":0,"end":9999,"label":"PERSON"}]',
                           '[{"start":0,"end":2,"label":"OTHER"}]'):
            self.assertEqual(span_reward(self.text, self.gold, completion)["reward"], -1)

    def test_wrong_label_and_utf16_offset_not_exact(self):
        wrong = [dict(self.gold[0], label="ADDRESS")]
        self.assertLess(span_reward(self.text, self.gold, json.dumps(wrong))["reward"], 1)
        utf16 = [dict(self.gold[0], start=self.gold[0]["start"] + 1,
                      end=self.gold[0]["end"] + 1)]
        self.assertLess(span_reward(self.text, self.gold, json.dumps(utf16))["reward"], 1)

    def test_bounded_and_invalid_gold(self):
        for size in range(1, len(self.text) + 1):
            prediction = [{"start": 0, "end": size, "label": "PERSON"}]
            reward = span_reward(self.text, self.gold, json.dumps(prediction))["reward"]
            self.assertTrue(-1 <= reward <= 1)
        with self.assertRaises(ValueError):
            span_reward("x", [{"start": 0, "end": 9, "label": "PERSON"}], "[]")

    def test_grpo_batch_contract(self):
        self.assertEqual(grpo_rewards([[{"content": "[]"}]], ["hello"], [[]]), [1])
        with self.assertRaises(ValueError):
            grpo_rewards(["[]"], [], [])
