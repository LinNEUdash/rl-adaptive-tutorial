"""Custom tools used by the tutorial orchestrator.

These are the "agent-callable" utilities the orchestrator composes at each
step. They intentionally do not know about RL -- they just turn raw
interaction history into higher-level features the orchestrator can act on.

Each tool follows a tiny convention: a `name`, a `description`, and a
`__call__` signature documented in its docstring. This mirrors how a real
LLM-driven agent would expose these as function-calling tools.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np


# --------------------------------------------------------------------- tool 1
class MasteryEstimator:
    """Bayesian Knowledge Tracing-style mastery estimator.

    Given a stream of (skill, correct) events and per-question difficulty
    we maintain a Beta posterior over "probability of knowing skill k"
    and decay it with every new sample.
    """

    name = "mastery_estimator"
    description = (
        "Estimates the learner's mastery probability per skill from recent "
        "question history. Returns mastery in [0, 1] for each skill."
    )

    def __init__(self, num_skills: int, prior_alpha: float = 2.0, prior_beta: float = 2.0) -> None:
        self.num_skills = num_skills
        self.alpha = np.full(num_skills, prior_alpha, dtype=np.float64)
        self.beta = np.full(num_skills, prior_beta, dtype=np.float64)

    def observe(self, skill: int, correct: bool, difficulty_tier: int) -> None:
        # Harder questions contribute more evidence toward mastery.
        weight = 0.5 + 0.25 * difficulty_tier  # tiers 0..4 => 0.5..1.5
        if correct:
            self.alpha[skill] += weight
        else:
            self.beta[skill] += weight

    def mastery(self) -> np.ndarray:
        return self.alpha / (self.alpha + self.beta)

    def reset(self) -> None:
        self.alpha[:] = 2.0
        self.beta[:] = 2.0

    def __call__(self) -> np.ndarray:
        return self.mastery()


# --------------------------------------------------------------------- tool 2
@dataclass
class SkillGraph:
    """Very small prerequisite DAG over skills."""

    # default: 0 -> 1 -> 2 -> 3 (linear), with 2 also depending on 0.
    edges: Dict[int, List[int]] = field(
        default_factory=lambda: {0: [], 1: [0], 2: [0, 1], 3: [2]}
    )

    def prereqs(self, skill: int) -> List[int]:
        return self.edges.get(skill, [])


class CurriculumPlanner:
    """Suggests which skill is "unlocked" to practise next.

    A skill is unlocked when all its prerequisites have mastery > tau.
    Returns an unlocked list ordered by weakest-unlocked-first, which is
    the skill the orchestrator usually wants to reinforce.
    """

    name = "curriculum_planner"
    description = (
        "Given per-skill mastery, returns the ordered list of skills that "
        "are unlocked by the prerequisite graph, weakest first."
    )

    def __init__(self, graph: Optional[SkillGraph] = None, unlock_threshold: float = 0.6) -> None:
        self.graph = graph or SkillGraph()
        self.unlock_threshold = unlock_threshold

    def unlocked(self, mastery: np.ndarray) -> List[int]:
        unlocked = []
        for s in range(len(mastery)):
            if all(mastery[p] > self.unlock_threshold for p in self.graph.prereqs(s)):
                unlocked.append(s)
        return sorted(unlocked, key=lambda s: mastery[s])

    def __call__(self, mastery: np.ndarray) -> List[int]:
        return self.unlocked(mastery)


# --------------------------------------------------------------------- tool 3
class LearnerProfiler:
    """Classifies the learner into a type based on recent trajectories.

    Types: "struggling", "steady", "advancing". This lets the orchestrator
    adjust exploration behaviour (e.g. damp exploration when struggling so
    the learner isn't thrown off balance).
    """

    name = "learner_profiler"
    description = (
        "Classifies the learner as 'struggling', 'steady', or 'advancing' "
        "based on recent correct rate and engagement."
    )

    def __init__(self, window: int = 10) -> None:
        self.window = window
        self._history: List[int] = []
        self._engagement_history: List[float] = []

    def observe(self, correct: bool, engagement: float) -> None:
        self._history.append(int(correct))
        self._engagement_history.append(float(engagement))
        if len(self._history) > self.window:
            self._history.pop(0)
            self._engagement_history.pop(0)

    def profile(self) -> str:
        if len(self._history) < 3:
            return "steady"
        rate = float(np.mean(self._history))
        eng = float(np.mean(self._engagement_history))
        if rate < 0.4 or eng < 0.4:
            return "struggling"
        if rate > 0.75 and eng > 0.7:
            return "advancing"
        return "steady"

    def reset(self) -> None:
        self._history.clear()
        self._engagement_history.clear()

    def __call__(self) -> str:
        return self.profile()
