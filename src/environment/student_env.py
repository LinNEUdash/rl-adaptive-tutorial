"""Simulated student environment based on Item Response Theory (IRT).

The environment models a learner who:
  * has a latent ability per skill domain that grows when they're challenged
    at the right level (zone of proximal development).
  * has engagement that drops when questions are way too easy (boredom) or
    way too hard (frustration).
  * answers questions probabilistically per the 2-parameter logistic IRT model:
        P(correct | ability theta, difficulty b, discrimination a)
          = sigmoid(a * (theta - b)).

Agents interact by picking (skill, difficulty-tier) pairs. The environment
returns an observation summarising the student's recent state plus a reward
that captures learning gain and engagement.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np


NUM_SKILLS = 4
NUM_DIFFICULTY_TIERS = 5  # 0..4 (easy .. very hard)
QUESTIONS_PER_TIER_PER_SKILL = 6


def sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-x))


@dataclass
class Question:
    qid: int
    skill: int
    tier: int
    difficulty: float  # IRT b parameter
    discrimination: float  # IRT a parameter


class QuestionBank:
    """Pool of questions drawn per skill and difficulty tier."""

    def __init__(
        self,
        num_skills: int = NUM_SKILLS,
        num_tiers: int = NUM_DIFFICULTY_TIERS,
        per_bucket: int = QUESTIONS_PER_TIER_PER_SKILL,
        seed: int = 0,
    ) -> None:
        self.num_skills = num_skills
        self.num_tiers = num_tiers
        rng = np.random.default_rng(seed)
        self._questions: List[Question] = []
        qid = 0
        # Tier midpoints roughly at -2, -1, 0, 1, 2 of ability scale.
        tier_centers = np.linspace(-2.0, 2.0, num_tiers)
        for skill in range(num_skills):
            for tier in range(num_tiers):
                for _ in range(per_bucket):
                    b = float(tier_centers[tier] + rng.normal(0, 0.15))
                    a = float(np.clip(rng.normal(1.2, 0.25), 0.5, 2.5))
                    self._questions.append(Question(qid, skill, tier, b, a))
                    qid += 1

    @property
    def all(self) -> List[Question]:
        return self._questions

    def sample(self, skill: int, tier: int, rng: np.random.Generator) -> Question:
        candidates = [q for q in self._questions if q.skill == skill and q.tier == tier]
        return candidates[int(rng.integers(0, len(candidates)))]


@dataclass
class SimulatedStudent:
    """A probabilistic student with per-skill ability and engagement."""

    num_skills: int = NUM_SKILLS
    # Initial ability per skill on logit scale (mean 0, sd 1 across students).
    ability: np.ndarray = field(default_factory=lambda: np.zeros(NUM_SKILLS))
    # How quickly the student learns (personal learning rate).
    learning_rate: float = 0.08
    # Per-step decay towards ability_drift_target (forgetting).
    forget_rate: float = 0.002
    # Engagement on [0, 1]. Drops when sessions are too easy/hard.
    engagement: float = 0.9
    # Target ability this student would drift towards if ignored.
    _drift_target: np.ndarray = field(default_factory=lambda: np.zeros(NUM_SKILLS))

    def copy(self) -> "SimulatedStudent":
        return SimulatedStudent(
            num_skills=self.num_skills,
            ability=self.ability.copy(),
            learning_rate=self.learning_rate,
            forget_rate=self.forget_rate,
            engagement=self.engagement,
            _drift_target=self._drift_target.copy(),
        )

    def answer(self, q: Question, rng: np.random.Generator) -> bool:
        """Return True iff student answers correctly."""
        logit = q.discrimination * (self.ability[q.skill] - q.difficulty)
        # Disengaged students perform worse (they guess).
        logit *= 0.6 + 0.4 * self.engagement
        p_correct = float(sigmoid(logit))
        return bool(rng.random() < p_correct)

    def learn(self, q: Question, correct: bool) -> float:
        """Update ability after attempting q; return learning gain on that skill."""
        prior = self.ability[q.skill]
        # Zone-of-proximal-development: max gain when p_correct ~ 0.7.
        logit = q.discrimination * (prior - q.difficulty)
        p = float(sigmoid(logit))
        zpd = np.exp(-((p - 0.7) ** 2) / (2 * 0.15 ** 2))  # bell around 0.7
        # Students learn more from struggle-then-succeed than easy wins.
        outcome_factor = 1.0 if correct else 0.5
        gain = self.learning_rate * zpd * outcome_factor
        self.ability[q.skill] = prior + gain
        # Slow forgetting of other skills.
        for s in range(self.num_skills):
            if s != q.skill:
                self.ability[s] += self.forget_rate * (self._drift_target[s] - self.ability[s])
        return float(gain)

    def update_engagement(self, q: Question, correct: bool) -> None:
        """Update engagement based on how appropriate the question felt."""
        logit = q.discrimination * (self.ability[q.skill] - q.difficulty)
        p = float(sigmoid(logit))
        # Engagement rises in the sweet spot, falls at extremes.
        delta = 0.04 * np.exp(-((p - 0.7) ** 2) / (2 * 0.2 ** 2)) - 0.02
        if correct and p < 0.3:
            delta += 0.02  # unexpected success feels good
        if not correct and p > 0.9:
            delta -= 0.03  # failing something "easy" hurts
        self.engagement = float(np.clip(self.engagement + delta, 0.0, 1.0))


class StudentEnv:
    """Gym-like interface for tutorial-agent RL.

    Action: (skill_id, difficulty_tier). Internally we sample a concrete
    question from the bank. Observation: compact feature vector.
    """

    OBS_DIM = NUM_SKILLS * 2 + 4  # ability estimates, correct-rate per skill, + globals
    ACTION_DIM = NUM_SKILLS * NUM_DIFFICULTY_TIERS

    def __init__(
        self,
        bank: Optional[QuestionBank] = None,
        episode_length: int = 40,
        seed: int = 0,
        student_ability_mean: float = 0.0,
        student_ability_std: float = 1.0,
    ) -> None:
        self.bank = bank or QuestionBank(seed=seed)
        self.episode_length = episode_length
        self.rng = np.random.default_rng(seed)
        self.student_ability_mean = student_ability_mean
        self.student_ability_std = student_ability_std
        self._reset_state()

    # ------------------------------------------------------------------ gym API
    def _reset_state(self) -> None:
        ability = self.rng.normal(
            self.student_ability_mean,
            self.student_ability_std,
            size=NUM_SKILLS,
        ).astype(np.float32)
        drift = ability.copy()
        self.student = SimulatedStudent(
            ability=ability,
            learning_rate=float(self.rng.uniform(0.05, 0.12)),
            forget_rate=float(self.rng.uniform(0.001, 0.004)),
            engagement=float(self.rng.uniform(0.7, 1.0)),
            _drift_target=drift,
        )
        self._initial_ability = ability.copy()
        self._step = 0
        # Running estimates the agent is allowed to "see".
        self._belief_ability = np.zeros(NUM_SKILLS, dtype=np.float32)
        self._belief_counts = np.zeros(NUM_SKILLS, dtype=np.int32)
        self._recent_correct: Dict[int, List[int]] = {s: [] for s in range(NUM_SKILLS)}

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self._reset_state()
        return self._obs()

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict]:
        skill = action // NUM_DIFFICULTY_TIERS
        tier = action % NUM_DIFFICULTY_TIERS
        return self._step_skill_tier(skill, tier)

    def step_skill_tier(self, skill: int, tier: int) -> Tuple[np.ndarray, float, bool, Dict]:
        return self._step_skill_tier(skill, tier)

    def _step_skill_tier(self, skill: int, tier: int) -> Tuple[np.ndarray, float, bool, Dict]:
        q = self.bank.sample(skill, tier, self.rng)
        pre_engagement = self.student.engagement
        correct = self.student.answer(q, self.rng)
        gain = self.student.learn(q, correct)
        self.student.update_engagement(q, correct)

        # Update agent-visible belief (running mean of ability, simple BKT-ish).
        self._belief_counts[skill] += 1
        n = self._belief_counts[skill]
        observed = q.difficulty + (1 if correct else -1) * 1.0  # rough signal
        self._belief_ability[skill] += (observed - self._belief_ability[skill]) / n
        log = self._recent_correct[skill]
        log.append(int(correct))
        if len(log) > 5:
            log.pop(0)

        self._step += 1
        done = self._step >= self.episode_length

        # Reward: learning gain, plus engagement delta, small penalty for boredom.
        eng_delta = self.student.engagement - pre_engagement
        reward = 10.0 * gain + 0.5 * eng_delta
        if self.student.engagement < 0.3:
            reward -= 0.2

        info = {
            "skill": skill,
            "tier": tier,
            "correct": correct,
            "gain": gain,
            "engagement": self.student.engagement,
            "ability": self.student.ability.copy(),
            "question": q,
        }
        return self._obs(), float(reward), done, info

    def _obs(self) -> np.ndarray:
        correct_rates = np.array(
            [np.mean(self._recent_correct[s]) if self._recent_correct[s] else 0.5
             for s in range(NUM_SKILLS)],
            dtype=np.float32,
        )
        globals_vec = np.array([
            self.student.engagement,
            self._step / self.episode_length,
            float(self._belief_counts.sum()) / max(self.episode_length, 1),
            float(np.mean(self._belief_ability)),
        ], dtype=np.float32)
        return np.concatenate([self._belief_ability, correct_rates, globals_vec])

    # ------------------------------------------------------------------ metrics
    def total_learning_gain(self) -> float:
        return float(np.sum(self.student.ability - self._initial_ability))

    def min_skill_gain(self) -> float:
        return float(np.min(self.student.ability - self._initial_ability))
