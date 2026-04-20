"""Linear contextual bandit with Thompson Sampling.

One arm per (skill, difficulty-tier) pair. For each arm we maintain a
Bayesian linear regression posterior over a weight vector theta_a so that

        E[reward | context x, arm a] ~ N(x^T theta_a, sigma^2).

Posterior (conjugate with Gaussian noise):
        A_a = lambda * I + sum_i x_i x_i^T
        b_a = sum_i x_i r_i
        mu_a    = A_a^{-1} b_a
        Sigma_a = sigma^2 * A_a^{-1}

At decision time we draw theta_tilde_a ~ N(mu_a, v^2 * Sigma_a) for every arm
and pick argmax_a x^T theta_tilde_a. This is the Agrawal-Goyal formulation.
"""

from __future__ import annotations

from typing import List

import numpy as np


class LinearThompsonBandit:
    def __init__(
        self,
        num_arms: int,
        context_dim: int,
        reg_lambda: float = 1.0,
        noise_sigma: float = 0.3,
        posterior_scale: float = 0.5,
        seed: int = 0,
    ) -> None:
        self.num_arms = num_arms
        self.d = context_dim
        self.sigma = noise_sigma
        self.v = posterior_scale
        self.rng = np.random.default_rng(seed)
        # Per-arm sufficient statistics.
        self.A: List[np.ndarray] = [
            reg_lambda * np.eye(context_dim) for _ in range(num_arms)
        ]
        self.b: List[np.ndarray] = [np.zeros(context_dim) for _ in range(num_arms)]
        self._A_inv: List[np.ndarray] = [
            np.linalg.inv(self.A[a]) for a in range(num_arms)
        ]
        self._mu: List[np.ndarray] = [np.zeros(context_dim) for _ in range(num_arms)]

    # --------------------------------------------------------------- inference
    def _refresh(self, arm: int) -> None:
        self._A_inv[arm] = np.linalg.inv(self.A[arm])
        self._mu[arm] = self._A_inv[arm] @ self.b[arm]

    def select(self, context: np.ndarray, greedy: bool = False) -> int:
        """Pick an arm via Thompson Sampling (or greedy mean at eval time)."""
        x = context.astype(np.float64)
        scores = np.zeros(self.num_arms)
        for a in range(self.num_arms):
            if greedy:
                theta = self._mu[a]
            else:
                cov = (self.v ** 2) * (self.sigma ** 2) * self._A_inv[a]
                # Jitter for numerical stability.
                cov = cov + 1e-8 * np.eye(self.d)
                theta = self.rng.multivariate_normal(self._mu[a], cov)
            scores[a] = float(x @ theta)
        return int(np.argmax(scores))

    # ------------------------------------------------------------------ update
    def update(self, arm: int, context: np.ndarray, reward: float) -> None:
        x = context.astype(np.float64)
        self.A[arm] += np.outer(x, x)
        self.b[arm] += reward * x
        self._refresh(arm)

    # ------------------------------------------------------------------ saving
    def snapshot(self) -> dict:
        return {
            "A": [A.copy() for A in self.A],
            "b": [b.copy() for b in self.b],
        }

    def load(self, snap: dict) -> None:
        self.A = [A.copy() for A in snap["A"]]
        self.b = [b.copy() for b in snap["b"]]
        for a in range(self.num_arms):
            self._refresh(a)
