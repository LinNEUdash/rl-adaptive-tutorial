"""Evaluation + plotting.

Reads the CSV logs produced by train.py and generates:

  * learning curves (reward vs episode) per agent
  * final learning-gain distribution comparison (bar + CI)
  * engagement trajectory during a sample episode
  * per-skill mastery heatmap for the orchestrator
  * statistical significance tests (Welch t-test) in a printed report

Writes figures to results/figures/*.png.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")  # headless

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from ..tutorial_agent.orchestrator import TutorialOrchestrator
from ..environment.student_env import StudentEnv


REPO = Path(__file__).resolve().parents[2]
LOG_DIR = REPO / "results" / "logs"
FIG_DIR = REPO / "results" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


PALETTE = {
    "random": "#9E9E9E",
    "greedy": "#FFA726",
    "thompson_only": "#42A5F5",
    "dqn_only": "#AB47BC",
    "orchestrator": "#2E7D32",
}

PRETTY = {
    "random": "Random",
    "greedy": "Heuristic (greedy)",
    "thompson_only": "Thompson (no DQN)",
    "dqn_only": "DQN (no bandit)",
    "orchestrator": "Orchestrator (TS+DQN)",
}


def load_logs() -> Dict[str, pd.DataFrame]:
    out = {}
    for path in sorted(LOG_DIR.glob("*.csv")):
        out[path.stem] = pd.read_csv(path)
    return out


def smooth(x: np.ndarray, window: int = 25) -> np.ndarray:
    if len(x) < window:
        return x
    kern = np.ones(window) / window
    pad = np.concatenate([np.full(window - 1, x[0]), x])
    return np.convolve(pad, kern, mode="valid")


def plot_learning_curves(logs: Dict[str, pd.DataFrame]) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, df in logs.items():
        ax.plot(df.episode, smooth(df.total_reward.values),
                label=PRETTY.get(name, name),
                color=PALETTE.get(name, None), linewidth=2)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Total reward per episode (smoothed)")
    ax.set_title("Learning curves: reward per tutoring session")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "learning_curves_reward.png", dpi=160)
    plt.close(fig)


def plot_learning_gain(logs: Dict[str, pd.DataFrame]) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, df in logs.items():
        ax.plot(df.episode, smooth(df.total_gain.values),
                label=PRETTY.get(name, name),
                color=PALETTE.get(name, None), linewidth=2)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Learning gain per session (sum of ability deltas)")
    ax.set_title("Learning gain: how much the student actually improved")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "learning_curves_gain.png", dpi=160)
    plt.close(fig)


def plot_final_comparison(logs: Dict[str, pd.DataFrame]) -> None:
    tail_frac = 0.1
    names, means, cis = [], [], []
    for name, df in logs.items():
        tail = df.tail(max(1, int(len(df) * tail_frac)))
        m = tail.total_gain.mean()
        ci = 1.96 * tail.total_gain.std() / np.sqrt(len(tail))
        names.append(PRETTY.get(name, name))
        means.append(m)
        cis.append(ci)
    colors = [PALETTE.get(k, "#555") for k in logs.keys()]
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(names))
    ax.bar(x, means, yerr=cis, capsize=5, color=colors, edgecolor="black")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha="right")
    ax.set_ylabel("Final-10%-episodes mean learning gain (95% CI)")
    ax.set_title("Final performance after training")
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "final_comparison.png", dpi=160)
    plt.close(fig)


def plot_min_skill_gain(logs: Dict[str, pd.DataFrame]) -> None:
    """Fairness: did the agent leave any skill behind?"""
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, df in logs.items():
        ax.plot(df.episode, smooth(df.min_skill_gain.values),
                label=PRETTY.get(name, name),
                color=PALETTE.get(name, None), linewidth=2)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Minimum per-skill ability gain")
    ax.set_title("Fairness across skills (higher = no skill left behind)")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "min_skill_gain.png", dpi=160)
    plt.close(fig)


def plot_engagement(logs: Dict[str, pd.DataFrame]) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, df in logs.items():
        ax.plot(df.episode, smooth(df.final_engagement.values),
                label=PRETTY.get(name, name),
                color=PALETTE.get(name, None), linewidth=2)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Student engagement at session end")
    ax.set_title("Engagement trajectory (higher = happier learner)")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "engagement.png", dpi=160)
    plt.close(fig)


def significance_report(logs: Dict[str, pd.DataFrame]) -> Dict[str, dict]:
    """Welch's t-test for orchestrator vs each baseline on tail episodes."""
    if "orchestrator" not in logs:
        return {}
    base = logs["orchestrator"]
    tail_n = max(1, int(len(base) * 0.1))
    base_tail = base.tail(tail_n).total_gain.values
    report = {}
    for name, df in logs.items():
        if name == "orchestrator":
            continue
        other = df.tail(tail_n).total_gain.values
        t, p = stats.ttest_ind(base_tail, other, equal_var=False)
        diff = float(np.mean(base_tail) - np.mean(other))
        report[name] = {
            "mean_diff_gain": diff,
            "t_stat": float(t),
            "p_value": float(p),
            "significant_at_0.05": bool(p < 0.05 and diff > 0),
        }
    return report


def per_skill_heatmap() -> None:
    """Run a trained-ish orchestrator and plot how often each
    (skill, tier) action was taken. (This uses a fresh orchestrator
    trained for a short warm-up for illustration only.)"""
    env = StudentEnv(seed=7)
    orch = TutorialOrchestrator(env=env, seed=7)
    for _ in range(150):
        orch.env = StudentEnv(seed=int(np.random.randint(0, 10_000)))
        orch.run_episode(train=True)
    # Evaluation episode: count actions.
    from ..environment.student_env import NUM_DIFFICULTY_TIERS, NUM_SKILLS
    counts = np.zeros((NUM_SKILLS, NUM_DIFFICULTY_TIERS))
    for _ in range(20):
        orch.env = StudentEnv(seed=int(np.random.randint(0, 10_000)))
        recs = orch.run_episode(train=False)
        for r in recs:
            counts[r.skill, r.tier] += 1
    fig, ax = plt.subplots(figsize=(7, 4))
    im = ax.imshow(counts, aspect="auto", cmap="viridis")
    ax.set_xlabel("Difficulty tier (0=easy, 4=hard)")
    ax.set_ylabel("Skill")
    ax.set_title("Orchestrator action distribution (greedy rollouts)")
    ax.set_xticks(range(NUM_DIFFICULTY_TIERS))
    ax.set_yticks(range(NUM_SKILLS))
    for i in range(NUM_SKILLS):
        for j in range(NUM_DIFFICULTY_TIERS):
            ax.text(j, i, int(counts[i, j]), ha="center", va="center",
                    color="white" if counts[i, j] < counts.max() * 0.6 else "black")
    plt.colorbar(im, ax=ax, label="visits")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "action_heatmap.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-heatmap", action="store_true")
    args = parser.parse_args()

    logs = load_logs()
    if not logs:
        raise SystemExit("No logs found. Run src.experiments.train first.")

    plot_learning_curves(logs)
    plot_learning_gain(logs)
    plot_final_comparison(logs)
    plot_min_skill_gain(logs)
    plot_engagement(logs)
    if not args.skip_heatmap:
        per_skill_heatmap()

    report = significance_report(logs)
    (LOG_DIR / "significance.json").write_text(json.dumps(report, indent=2))
    print("Significance tests (orchestrator vs others):")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
