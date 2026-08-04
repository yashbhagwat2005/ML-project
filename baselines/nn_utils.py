"""
Small neural-network utilities shared by the graph-based baselines.

Plain SGD is a poor fit for these models: the BPR / InfoNCE losses are averaged
over a large batch, so a single parameter's gradient is O(1/batch_size) while
the embeddings themselves are O(0.1). With a fixed step size the updates are
several orders of magnitude too small and the embeddings never leave their
initialisation. Both LightGCN and BPR-MF are trained with Adam in their
reference implementations for exactly this reason.
"""

from __future__ import annotations

import numpy as np


class Adam:
    """Adam (Kingma & Ba, 2015) for a single dense parameter array."""

    def __init__(
        self,
        shape: tuple,
        lr: float = 1e-2,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        dtype=np.float32,
    ):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.m = np.zeros(shape, dtype=dtype)
        self.v = np.zeros(shape, dtype=dtype)
        self.t = 0

    def step(self, param: np.ndarray, grad: np.ndarray) -> None:
        """In-place Adam update of ``param`` given ``grad``."""
        self.t += 1
        self.m *= self.beta1
        self.m += (1.0 - self.beta1) * grad
        self.v *= self.beta2
        self.v += (1.0 - self.beta2) * (grad * grad)

        m_hat = self.m / (1.0 - self.beta1 ** self.t)
        v_hat = self.v / (1.0 - self.beta2 ** self.t)
        param -= (self.lr * m_hat / (np.sqrt(v_hat) + self.eps)).astype(param.dtype)
