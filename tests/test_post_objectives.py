import math
import unittest

import torch

from training.post_objectives import dpo, grpo


class PostObjectivesTest(unittest.TestCase):
    def test_dpo_reference_and_direction(self):
        chosen = torch.tensor([-1.0, -3.0], requires_grad=True)
        rejected = torch.tensor([-2.0, -2.0], requires_grad=True)
        ref = chosen.detach().clone().requires_grad_()
        loss = dpo(chosen, rejected, ref, rejected)
        self.assertAlmostEqual(loss.item(), math.log(2))
        loss.backward()
        self.assertTrue((chosen.grad < 0).all() and (rejected.grad > 0).all())
        self.assertIsNone(ref.grad)

    def test_grpo_padding_and_completion_weight(self):
        current = torch.tensor([[-2.0, -math.inf], [-1.0, -3.0]], requires_grad=True)
        old = current.detach().clone().requires_grad_()
        mask = torch.tensor([[1, 0], [1, 1]])
        loss = grpo(current, old, old, mask, torch.tensor([1.0, 0.0]))
        self.assertEqual(loss.item(), 0)
        loss.backward()
        self.assertIsNone(old.grad)
        self.assertLess(current.grad[0, 0].item(), 0)
        self.assertEqual(current.grad[0, 1].item(), 0)
        self.assertAlmostEqual(current.grad.sum().item(), 0)

    def test_grpo_clipping_and_kl(self):
        current = torch.tensor([[-1.0], [-3.0]], requires_grad=True)
        old = torch.full_like(current, -2.0)
        mask = torch.ones_like(current)
        grpo(current, old, current, mask, torch.tensor([1.0, 0.0])).backward()
        self.assertEqual(current.grad.abs().sum().item(), 0)
        loss = grpo(current, current, old, mask, torch.ones(2))
        self.assertAlmostEqual(loss.item(), 0.04 * (math.cosh(1) - 1))

    def test_invalid_inputs(self):
        x = torch.zeros(2, 1)
        with self.assertRaises(ValueError):
            grpo(x, x, x, x, torch.ones(2))
        with self.assertRaises(ValueError):
            dpo(x, x, x, x)
