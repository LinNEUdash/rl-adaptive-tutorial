"""Smoke tests - run via `python -m pytest tests/` or directly."""

from __future__ import annotations

import numpy as np

from src.agents.baseline_agents import RandomAgent, GreedyDifficultyAgent
from src.agents.contextual_bandit import LinearThompsonBandit
from src.agents.dqn_agent import DQNAgent, Transition
from src.environment.student_env import StudentEnv, NUM_SKILLS, NUM_DIFFICULTY_TIERS
from src.tutorial_agent.orchestrator import TutorialOrchestrator


def test_env_shapes():
    env = StudentEnv(seed=1)
    obs = env.reset(seed=1)
    assert obs.shape == (StudentEnv.OBS_DIM,)
    next_obs, reward, done, info = env.step(0)
    assert next_obs.shape == (StudentEnv.OBS_DIM,)
    assert isinstance(reward, float)
    assert isinstance(done, bool)


def test_random_agent():
    env = StudentEnv(seed=1)
    agent = RandomAgent(num_arms=NUM_SKILLS * NUM_DIFFICULTY_TIERS, seed=1)
    obs = env.reset(seed=1)
    for _ in range(5):
        a = agent.select(obs)
        assert 0 <= a < NUM_SKILLS * NUM_DIFFICULTY_TIERS
        obs, _, done, _ = env.step(a)


def test_greedy_agent():
    env = StudentEnv(seed=1)
    agent = GreedyDifficultyAgent()
    obs = env.reset(seed=1)
    for _ in range(5):
        a = agent.select(obs)
        assert 0 <= a < NUM_SKILLS * NUM_DIFFICULTY_TIERS
        obs, _, _, _ = env.step(a)


def test_thompson_updates():
    env = StudentEnv(seed=2)
    bandit = LinearThompsonBandit(
        num_arms=NUM_SKILLS * NUM_DIFFICULTY_TIERS,
        context_dim=StudentEnv.OBS_DIM,
        seed=2,
    )
    obs = env.reset(seed=2)
    for _ in range(10):
        arm = bandit.select(obs)
        next_obs, reward, done, _ = env.step(arm)
        bandit.update(arm, obs, reward)
        obs = next_obs


def test_dqn_updates():
    env = StudentEnv(seed=3)
    agent = DQNAgent(
        state_dim=StudentEnv.OBS_DIM,
        action_dim=NUM_SKILLS * NUM_DIFFICULTY_TIERS,
        batch_size=4,
        seed=3,
    )
    obs = env.reset(seed=3)
    for _ in range(12):
        a = agent.select(obs)
        next_obs, reward, done, _ = env.step(a)
        agent.push(Transition(state=obs, action=a, reward=reward,
                              next_state=next_obs, done=done))
        agent.update()
        obs = next_obs


def test_orchestrator_runs():
    env = StudentEnv(seed=4)
    orch = TutorialOrchestrator(env=env, seed=4)
    recs = orch.run_episode(train=True)
    assert len(recs) == env.episode_length
    # Check that the orchestrator produced a non-trivial trajectory.
    skills_seen = {r.skill for r in recs}
    assert len(skills_seen) >= 1


if __name__ == "__main__":
    test_env_shapes()
    test_random_agent()
    test_greedy_agent()
    test_thompson_updates()
    test_dqn_updates()
    test_orchestrator_runs()
    print("All smoke tests passed.")
