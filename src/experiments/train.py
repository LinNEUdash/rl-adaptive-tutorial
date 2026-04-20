"""Training script: trains the orchestrated (bandit + DQN) tutorial agent
and all baselines over the same distribution of simulated students, logs
per-episode metrics, and dumps them to results/logs/*.csv for plotting.

Run:  python -m src.experiments.train --episodes 800
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, List

import numpy as np
from tqdm import tqdm

from ..agents.baseline_agents import GreedyDifficultyAgent, RandomAgent
from ..agents.contextual_bandit import LinearThompsonBandit
from ..agents.dqn_agent import DQNAgent, Transition
from ..environment.student_env import (
    NUM_DIFFICULTY_TIERS,
    NUM_SKILLS,
    StudentEnv,
)
from ..tutorial_agent.orchestrator import TutorialOrchestrator


REPO = Path(__file__).resolve().parents[2]
LOG_DIR = REPO / "results" / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class EpisodeMetrics:
    episode: int
    total_reward: float
    total_gain: float
    min_skill_gain: float
    final_engagement: float
    correct_rate: float
    final_avg_ability: float


def run_agent(
    make_env: Callable[[int], StudentEnv],
    pick_action: Callable[[np.ndarray], int],
    on_transition,
    episodes: int,
    seed: int,
) -> List[EpisodeMetrics]:
    """Generic training loop shared by all non-orchestrated agents."""
    log: List[EpisodeMetrics] = []
    for ep in tqdm(range(episodes), leave=False):
        env = make_env(seed + ep)
        obs = env.reset(seed=seed + ep)
        total_reward, correct_count, steps = 0.0, 0, 0
        last_engagement = env.student.engagement
        done = False
        while not done:
            action = pick_action(obs)
            next_obs, reward, done, info = env.step(action)
            on_transition(obs, action, reward, next_obs, done, info)
            obs = next_obs
            total_reward += reward
            correct_count += int(info["correct"])
            last_engagement = info["engagement"]
            steps += 1
        log.append(EpisodeMetrics(
            episode=ep,
            total_reward=total_reward,
            total_gain=env.total_learning_gain(),
            min_skill_gain=env.min_skill_gain(),
            final_engagement=last_engagement,
            correct_rate=correct_count / max(steps, 1),
            final_avg_ability=float(np.mean(env.student.ability)),
        ))
    return log


def train_random(episodes: int, seed: int) -> List[EpisodeMetrics]:
    agent = RandomAgent(num_arms=NUM_SKILLS * NUM_DIFFICULTY_TIERS, seed=seed)
    return run_agent(
        make_env=lambda s: StudentEnv(seed=s),
        pick_action=lambda obs: agent.select(obs),
        on_transition=lambda *a, **k: None,
        episodes=episodes,
        seed=seed,
    )


def train_greedy(episodes: int, seed: int) -> List[EpisodeMetrics]:
    agent = GreedyDifficultyAgent()
    return run_agent(
        make_env=lambda s: StudentEnv(seed=s),
        pick_action=lambda obs: agent.select(obs),
        on_transition=lambda *a, **k: None,
        episodes=episodes,
        seed=seed,
    )


def train_thompson_only(episodes: int, seed: int) -> List[EpisodeMetrics]:
    """Thompson Sampling bandit over all (skill, tier) arms. No DQN."""
    bandit = LinearThompsonBandit(
        num_arms=NUM_SKILLS * NUM_DIFFICULTY_TIERS,
        context_dim=StudentEnv.OBS_DIM,
        seed=seed,
    )
    state = {"arm": None, "ctx": None}

    def pick(obs: np.ndarray) -> int:
        arm = bandit.select(obs)
        state["arm"] = arm
        state["ctx"] = obs.copy()
        return arm

    def on_t(obs, action, reward, next_obs, done, info):
        if state["arm"] is not None:
            bandit.update(state["arm"], state["ctx"], reward)

    return run_agent(
        make_env=lambda s: StudentEnv(seed=s),
        pick_action=pick,
        on_transition=on_t,
        episodes=episodes,
        seed=seed,
    )


def train_dqn_only(episodes: int, seed: int) -> List[EpisodeMetrics]:
    """DQN directly over all (skill, tier) actions. No bandit layer."""
    agent = DQNAgent(
        state_dim=StudentEnv.OBS_DIM,
        action_dim=NUM_SKILLS * NUM_DIFFICULTY_TIERS,
        seed=seed,
    )

    def pick(obs: np.ndarray) -> int:
        return agent.select(obs)

    def on_t(obs, action, reward, next_obs, done, info):
        agent.push(Transition(state=obs, action=action, reward=reward,
                              next_state=next_obs, done=done))
        agent.update()

    return run_agent(
        make_env=lambda s: StudentEnv(seed=s),
        pick_action=pick,
        on_transition=on_t,
        episodes=episodes,
        seed=seed,
    )


def train_orchestrator(episodes: int, seed: int) -> List[EpisodeMetrics]:
    """Orchestrated bandit+DQN — the headline agent."""
    env = StudentEnv(seed=seed)
    orch = TutorialOrchestrator(env=env, seed=seed)
    log: List[EpisodeMetrics] = []
    for ep in tqdm(range(episodes), leave=False):
        # Fresh env seed per episode for a varied learner population.
        orch.env = StudentEnv(seed=seed + ep)
        recs = orch.run_episode(train=True)
        total_reward = sum(r.reward for r in recs)
        correct_rate = float(np.mean([r.correct for r in recs]))
        final_engagement = recs[-1].engagement
        total_gain = orch.env.total_learning_gain()
        log.append(EpisodeMetrics(
            episode=ep,
            total_reward=total_reward,
            total_gain=total_gain,
            min_skill_gain=orch.env.min_skill_gain(),
            final_engagement=final_engagement,
            correct_rate=correct_rate,
            final_avg_ability=float(np.mean(orch.env.student.ability)),
        ))
    return log


AGENTS: Dict[str, Callable[[int, int], List[EpisodeMetrics]]] = {
    "random": train_random,
    "greedy": train_greedy,
    "thompson_only": train_thompson_only,
    "dqn_only": train_dqn_only,
    "orchestrator": train_orchestrator,
}


def write_log(name: str, log: List[EpisodeMetrics]) -> Path:
    path = LOG_DIR / f"{name}.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(asdict(log[0]).keys()))
        w.writeheader()
        for row in log:
            w.writerow(asdict(row))
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=600)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--agents", nargs="*", default=list(AGENTS.keys()))
    args = parser.parse_args()

    summary = {}
    for name in args.agents:
        print(f"[train] {name}")
        log = AGENTS[name](args.episodes, args.seed)
        path = write_log(name, log)
        # Summarise: average of last 10% of episodes (post-learning).
        tail_n = max(1, int(0.1 * args.episodes))
        tail = log[-tail_n:]
        summary[name] = {
            "final_total_reward_mean": float(np.mean([r.total_reward for r in tail])),
            "final_total_gain_mean": float(np.mean([r.total_gain for r in tail])),
            "final_min_skill_gain_mean": float(np.mean([r.min_skill_gain for r in tail])),
            "final_engagement_mean": float(np.mean([r.final_engagement for r in tail])),
            "log_path": str(path.relative_to(REPO)),
        }

    (LOG_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
