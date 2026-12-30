# ============================================================================ #
# Copyright (c) 2025 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
# Modifications Copyright (c) 2026 Ryota Kemmoku
# Modified from the original file in NVIDIA CUDA-QX.
# Changes made: store `log_prob` in the replay buffer.


from collections import deque
import logging
import pickle
import sys
from torch.utils.data import Dataset


logger = logging.getLogger(__name__)


class ReplayBuffer:
    def __init__(self, size=sys.maxsize, capacity=1000000):
        self.size = size
        self.buf = deque(maxlen=capacity)

    def push(self, seq, energy, old_log_probs, inverse_temperature):
        self.buf.append((seq, energy, old_log_probs, float(inverse_temperature)))
        if len(self.buf) > self.size:
            self.buf.popleft()
            
    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self.buf, f)
            
    def load(self, path):
        with open(path, "rb") as f:
            saved = pickle.load(f)
        self.buf = deque((item for item in saved if len(item) == 4), maxlen=saved.maxlen)
        dropped = len(saved) - len(self.buf)
        if dropped:
            logger.warning("Discarded %d replay samples without a recorded inverse temperature.", dropped)
            
    def __getitem__(self, idx):
        seq, energy, old_log_probs, inverse_temperature = self.buf[idx]
        return {
            "idx": seq,
            "energy": energy,
            "old_log_probs": old_log_probs,
            "inverse_temperature": inverse_temperature,
        }

    def __len__(self):
        return len(self.buf)


class BufferDataset(Dataset):
    def __init__(self, buffer: ReplayBuffer, repetition):
        self.buffer = buffer
        self.repetition = repetition

    def __getitem__(self, idx):
        return self.buffer[idx % len(self.buffer)]
    
    def __len__(self):
        return len(self.buffer) * self.repetition