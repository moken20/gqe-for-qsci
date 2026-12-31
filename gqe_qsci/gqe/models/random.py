import math

import torch
from torch import nn
from torch.distributions import Categorical

from gqe_qsci.gqe.models.policy import Policy


class RandomModel(Policy):
    """Sample each operator independently and uniformly from the vocabulary."""

    def __init__(self, vocab_size: int, ngates: int):
        super().__init__()
        if vocab_size < 1:
            raise ValueError("vocab_size must be positive")
        self.vocab_size = vocab_size
        self.ngates = ngates
        # Keep the shared training loop differentiable without changing the policy.
        self._dummy_param = nn.Parameter(torch.zeros(1))

    def act(self, state, temperature):
        indices = state["idx"]
        logits = torch.zeros(self.vocab_size, device=indices.device, dtype=torch.float32)
        return Categorical(logits=logits).sample((indices.shape[0],))

    def log_prob(self, indices, temperature, return_entropy=False):
        log_prob = torch.full(
            indices[:, 1:].shape, -math.log(self.vocab_size),
            device=indices.device, dtype=torch.float32,
        ) + 0.0 * self._dummy_param
        if return_entropy:
            return log_prob, -log_prob
        return log_prob
