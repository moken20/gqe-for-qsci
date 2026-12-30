import unittest

import torch

from gqe_qsci.gqe.loss import GRPOLoss


def context(log_probs, energies):
    return {
        "gate_seqs": torch.zeros_like(log_probs, dtype=torch.long),
        "energies": energies,
        "old_log_probs": log_probs.detach().clone(),
    }


class GRPOLossTest(unittest.TestCase):
    def test_top_three_weighted_nll_added_to_existing_clipped_objective(self):
        log_probs = torch.tensor(
            [[-1.0, -2.0], [-4.0, -5.0], [-2.0, -3.0], [-3.0, -4.0]],
            dtype=torch.float64,
        )
        energies = torch.tensor([2.0, 3.0, 0.0, 1.0], dtype=torch.float64)
        batch = context(log_probs, energies)
        ratio = torch.tensor(
            [[1.0, 0.5], [0.5, 0.5], [1.5, 1.5], [0.5, 1.0]],
            dtype=torch.float64,
        )
        batch["old_log_probs"] = log_probs - ratio.log()
        weights = torch.softmax(torch.tensor([0.0, -1.0, -2.0], dtype=torch.float64), dim=0)
        nll = torch.dot(weights, torch.tensor([2.5, 3.5, 1.5], dtype=torch.float64)) / 3
        advantage = ((energies.mean() - energies) / (energies.std() + 1e-8))[:, None]
        objective = torch.minimum(
            (ratio * advantage).mean(), (ratio.clamp(0.8, 1.28) * advantage).mean()
        )
        torch.testing.assert_close(GRPOLoss()(log_probs, batch), nll - objective)

    def test_equal_energies_in_small_batch_use_only_nll(self):
        log_probs = torch.tensor([[-2.0, -4.0], [-6.0, -8.0]], requires_grad=True)
        energies = torch.zeros(2, requires_grad=True)
        loss = GRPOLoss()(log_probs, context(log_probs, energies))
        torch.testing.assert_close(loss, torch.tensor(2.5))
        loss.backward()
        torch.testing.assert_close(log_probs.grad, torch.full_like(log_probs, -0.125))
        self.assertIsNone(energies.grad)

    def test_singleton_batch(self):
        log_probs = torch.tensor([[-2.0, -4.0]])
        loss = GRPOLoss()(log_probs, context(log_probs, torch.zeros(1)))
        torch.testing.assert_close(loss, torch.tensor(3.0))

    def test_top_one_preserves_legacy_tie_break(self):
        log_probs = torch.tensor([[-2.0], [-4.0], [-6.0]])
        loss = GRPOLoss(nll_topk=1)(log_probs, context(log_probs, torch.zeros(3)))
        torch.testing.assert_close(loss, torch.tensor(2.0))

    def test_invalid_nll_topk(self):
        with self.assertRaisesRegex(ValueError, "nll_topk"):
            GRPOLoss(nll_topk=0)
