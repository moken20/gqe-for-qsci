import math

import torch

from gqe_qsci.gqe.models.random import RandomModel


def test_random_policy_samples_all_tokens_without_using_prefix_or_temperature():
    model = RandomModel(vocab_size=7, ngates=2)
    with torch.random.fork_rng():
        torch.manual_seed(32)
        first = model.act({"idx": torch.zeros((1024, 1), dtype=torch.long)}, 0.1)
        torch.manual_seed(32)
        second = model.act({"idx": torch.ones((1024, 2), dtype=torch.long)}, 2.0)
    torch.testing.assert_close(first, second)
    assert first.shape == (1024,)
    assert first.unique().tolist() == list(range(7))


def test_random_policy_returns_uniform_scores_compatible_with_training():
    model = RandomModel(vocab_size=7, ngates=2)
    indices = torch.tensor([[0, 3, 5], [0, 0, 1]])
    log_prob, entropy = model.log_prob(indices, torch.tensor([0.1, 2.0]), return_entropy=True)
    torch.testing.assert_close(log_prob, torch.full((2, 2), -math.log(7)))
    torch.testing.assert_close(entropy, -log_prob)
    log_prob.mean().backward()
    torch.testing.assert_close(model._dummy_param.grad, torch.zeros(1))
