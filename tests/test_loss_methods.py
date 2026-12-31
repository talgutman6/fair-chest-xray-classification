"""Image-free checks of the registered loss methods."""
import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from methods import get_method
from methods.base import bce_per_sample


class LossMethodsTest(unittest.TestCase):
    def setUp(self):
        self.logits = torch.tensor([-2.0, -1.0, 2.0]).repeat(14, 1).T.contiguous()
        self.logits.requires_grad_()
        self.outputs = {"logits": self.logits}
        self.batch = {"sex": torch.tensor([0, 0, 1]), "label": torch.zeros_like(self.logits)}
        self.dataset = SimpleNamespace(sex=torch.tensor([0, 0, 0, 1]).numpy())

    def loss(self, name, args=None, dataset=None):
        method = get_method(name, args)
        method.setup(self.dataset if dataset is None else dataset)
        return method.loss(self.batch, self.outputs, None, 0)

    def baselines(self):
        costs = bce_per_sample(self.logits, self.batch["label"])
        baseline = get_method("baseline").loss(self.batch, self.outputs, None, 0)
        return costs, baseline

    def assert_finite_gradients(self, loss):
        self.assertTrue(torch.isfinite(loss).item())
        gradient, = torch.autograd.grad(loss, self.logits)
        self.assertTrue(torch.isfinite(gradient).all().item())
        self.assertTrue(gradient.ne(0).all().item())

    def test_alpha_zero_matches_baseline_exactly(self):
        costs, baseline = self.baselines()
        loss, extras = self.loss("group_weighted", {"alpha": 0})
        self.assertTrue(torch.equal(loss, baseline))
        torch.testing.assert_close(extras["bce_male"], costs[:2].mean())
        torch.testing.assert_close(extras["bce_female"], costs[2])

    def test_equal_training_counts_match_baseline(self):
        _, baseline = self.baselines()
        balanced = SimpleNamespace(sex=[0, 1])
        loss, _ = self.loss("group_weighted", {"alpha": 1}, balanced)
        self.assertTrue(torch.equal(loss, baseline))

    def test_weights_use_training_counts_without_batch_renormalization(self):
        costs, _ = self.baselines()
        loss, extras = self.loss("group_weighted", {"alpha": 1})
        torch.testing.assert_close(extras["w_male"], costs.new_tensor(2 / 3))
        torch.testing.assert_close(extras["w_female"], costs.new_tensor(2))
        torch.testing.assert_close(loss, (costs[:2].sum() * (2 / 3) + costs[2] * 2) / 3)
        self.assert_finite_gradients(loss)

    def test_eta_zero_is_group_mean_not_baseline(self):
        costs, baseline = self.baselines()
        loss, extras = self.loss("group_dro", {"eta": 0})
        self.assertTrue(torch.equal(loss, 0.5 * (costs[:2].mean() + costs[2])))
        self.assertFalse(torch.equal(loss, baseline))
        self.assertEqual(extras["q_female"].item(), 0.5)

    def test_dro_updates_toward_higher_loss_and_detaches_weights(self):
        costs, _ = self.baselines()
        method = get_method("group_dro", {"eta": 0.1})
        method.setup(self.dataset)
        logit = 0.1 * (costs[2] - costs[:2].mean()).item()
        for step in (1, 2):
            loss, extras = method.loss(self.batch, self.outputs, None, 0)
            q_female = extras["q_female"]
            self.assertAlmostEqual(q_female.item(), 1 / (1 + math.exp(-step * logit)), places=6)
            self.assertFalse(q_female.requires_grad)
            torch.testing.assert_close(loss, q_female * costs[2] + (1 - q_female) * costs[:2].mean())
            self.assert_finite_gradients(loss)

    def test_single_group_batches(self):
        costs, _ = self.baselines()
        mean = costs.mean().detach()
        for present in (0, 1):
            with self.subTest(present=present):
                self.batch["sex"] = torch.full((3,), present)
                missing = "female" if present == 0 else "male"
                weighted, weighted_extras = self.loss("group_weighted", {"alpha": 1})
                dro, dro_extras = self.loss("group_dro", {"eta": 0.1})
                q_present = 1 / (1 + math.exp(-0.1 * mean.item()))
                torch.testing.assert_close(weighted, mean * (2 / 3 if present == 0 else 2))
                torch.testing.assert_close(dro, mean * q_present)
                self.assertAlmostEqual(dro_extras["q_female"].item(), q_present if present else 1 - q_present)
                self.assertNotIn(f"bce_{missing}", weighted_extras)
                self.assertNotIn(f"bce_{missing}", dro_extras)
                self.assert_finite_gradients(weighted)
                self.assert_finite_gradients(dro)


if __name__ == "__main__":
    unittest.main()