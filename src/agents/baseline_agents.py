"""Baseline agents used as comparison points for learned policies."""

from __future__ import annotations

from typing import Tuple

import numpy as np


NUM_SKILLS = 4
NUM_TIERS = 5


class RandomAgent:
    """Picks a uniformly random (skill, tier) each step."""

    def __init__(self, num_arms: int = NUM_SKILLS * NUM_TIERS, seed: int = 0) -> None:
        self.num_arms = num_arms
        self.rng = np.random.default_rng(seed)

    def select(self, state: np.ndarray, greedy: bool = False) -> int:
        return int(self.rng.integers(0, self.num_arms))

    def update(self, *args, **kwargs) -> float:  # no-op
        return 0.0


class GreedyDifficultyAgent:
    """Hand-coded baseline that loops over skills and tries to keep the
    student at the tier closest to their current estimated ability.

    This is the naive "adaptive" policy a non-ML tutorial might ship with.
    Its existence lets us check that the learned agents beat a reasonable
    human-written heuristic, not just random play.
    """

    TIER_CENTERS = np.linspace(-2.0, 2.0, NUM_TIERS)

    def __init__(self, num_skills: int = NUM_SKILLS, num_tiers: int = NUM_TIERS) -> None:
        self.num_skills = num_skills
        self.num_tiers = num_tiers
        self._cursor = 0

    def _state_to_belief(self, state: np.ndarray) -> np.ndarray:
        # The env packs belief_ability as the first NUM_SKILLS entries of obs.
        return np.asarray(state[: self.num_skills], dtype=np.float32)

    def select(self, state: np.ndarray, greedy: bool = True) -> int:
        skill = self._cursor % self.num_skills
        self._cursor += 1
        belief = self._state_to_belief(state)
        # Aim for tier slightly below belief so the student succeeds ~70%.
        target = belief[skill] - 0.2
        tier = int(np.argmin(np.abs(self.TIER_CENTERS - target)))
        return skill * self.num_tiers + tier

    def update(self, *args, **kwargs) -> float:
        return 0.0
