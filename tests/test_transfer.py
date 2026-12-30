import math
from io import BytesIO
import unittest

import torch

from gqe_qsci.gqe.models.rotary import RotaryTransformerPolicy
from gqe_qsci.gqe.loss import GRPOLoss
from gqe_qsci.gqe.transfer import initialize_new_embeddings, initialize_transferred_policy


def token(*indices):
    return {"excitation": list(indices) or None, "pauli": str(indices), "parameter": None}


def policy_update(model, circuit_length):
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    optimizer.zero_grad()
    state = {"idx": torch.zeros((2, 1), dtype=torch.long)}
    with torch.no_grad():
        for _ in range(circuit_length):
            token_ids = model.act(state, temperature=1.0)
            state["idx"] = torch.cat((state["idx"], token_ids[:, None]), dim=1)
        old_log_probs = model.log_prob(state["idx"], temperature=1.0)
    current_log_probs = model.log_prob(state["idx"], temperature=1.0)
    loss = GRPOLoss()(current_log_probs, {
        "gate_seqs": state["idx"][:, 1:],
        "energies": torch.tensor([-1.0, -0.5]),
        "old_log_probs": old_log_probs,
    })
    loss.backward()
    optimizer.step()
    return loss


class TransferTest(unittest.TestCase):
    def test_strict_matching_and_ranked_similarity(self):
        source = [token(), token(0, 6, 2, 8), token(0, 6, 2, 10), token(0, 6, 4, 10)]
        target = [token(0, 6, 2, 12)]
        energies = [-5, -4, -3, 0, 0.1, 0.3, 0.4]
        vocabulary_rows = torch.eye(4, dtype=torch.float64)
        options = dict(energies=energies, occupied_orbitals=3, source_orbitals=6, orbital_energy_scale=0.2)
        strict, fallback = initialize_new_embeddings(vocabulary_rows, source, target, **options)
        self.assertEqual(fallback, 0)
        expected = torch.tensor([0.0, -1.5, -0.5], dtype=torch.float64)[1:].softmax(dim=0)
        torch.testing.assert_close(strict[0, 1:3], expected)
        self.assertEqual(strict[0, 3].item(), 0)

        ranked, fallback = initialize_new_embeddings(
            vocabulary_rows, source, target, initialization="ranked_excitation_similarity", **options
        )
        self.assertEqual(fallback, 0)
        scores = torch.tensor([3 + math.exp(-1.5), 3 + math.exp(-0.5), 2 + math.exp(-0.5)], dtype=torch.float64)
        torch.testing.assert_close(ranked[0, 1:], scores.softmax(dim=0))

    def test_replaces_two_virtuals_without_crossing_spin(self):
        source = [token(), token(0, 6, 3, 9), token(0, 8, 3, 7)]
        target = [token(0, 10, 3, 13)]
        rows, fallback = initialize_new_embeddings(
            torch.eye(3, dtype=torch.float64), source, target, energies=[-2, -1, 0, 0.1, 0.3, 0.2, 0.4],
            occupied_orbitals=3, source_orbitals=5, orbital_energy_scale=0.2,
        )
        self.assertEqual(fallback, 0)
        torch.testing.assert_close(rows[0, 1:], torch.tensor([-1.0, -2.0], dtype=torch.float64).softmax(dim=0))

    def test_fallback_is_seeded(self):
        source = [token(), token(0, 6)]
        target = [token(2, 8)]
        options = dict(energies=[-2, -1, 0, 1, 2], occupied_orbitals=3, source_orbitals=4, seed=7)
        embeddings = torch.eye(2)
        strict, fallback = initialize_new_embeddings(embeddings, source, target, **options)
        random, _ = initialize_new_embeddings(embeddings, source, target, initialization="random", **options)
        self.assertEqual(fallback, 1)
        torch.testing.assert_close(strict, random)

    def test_checkpoint_expansion_preserves_logits_and_tied_embeddings(self):
        options = dict(hidden_size=16, layers=1, attention_heads=2, intermediate_size=32, max_positions=8)
        source = RotaryTransformerPolicy(2, 2, **options).eval()
        target = RotaryTransformerPolicy(3, 6, **options).eval()
        self.assertTrue(torch.isfinite(policy_update(source, 2)))
        source_tokens = [token(), token(0, 2)]
        checkpoint = {
            "state_dict": {f"model.{key}": value for key, value in source.state_dict().items()},
            "active_space_transfer": {
                "architecture": source.transfer_architecture(),
                "operator_pool": {"tokens": source_tokens, "orbitals": {"indices": [0, 1], "electrons": [1, 1]}},
            },
        }
        buffer = BytesIO()
        torch.save(checkpoint, buffer)
        buffer.seek(0)
        checkpoint = torch.load(buffer, weights_only=True)
        inputs = torch.tensor([[0, 1, 0]])
        for method in ("new_virtual_orbital_matching", "ranked_excitation_similarity", "random"):
            with self.subTest(method=method):
                initialize_transferred_policy(
                    target, checkpoint, {"tokens": source_tokens + [token(0, 4)]},
                    [-1.0, 0.1, 0.3], initialization=method,
                )
                with torch.no_grad():
                    torch.testing.assert_close(source(inputs).logits, target(inputs).logits[..., :2])
                    self.assertEqual(target(inputs.repeat(1, 2)).logits.shape, (1, 6, 3))
                self.assertIs(target.get_input_embeddings().weight, target.get_output_embeddings().weight)
                self.assertTrue(torch.isfinite(policy_update(target, 6)))
