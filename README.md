# Adaptive Tutorial Agent with Reinforcement Learning

**INFO 7375 — Take-Home Final**

**Technical report:** [docs/report.pdf](docs/report.pdf)
**Video demo:** submitted separately via Canvas.

An agentic AI tutorial system that learns *which skill to drill* and *at what
difficulty* through online reinforcement learning. Two RL methods are
integrated under one orchestrator:

| Role | Method | Reason |
|------|--------|--------|
| Choose *which skill* | **Linear Thompson Sampling** (contextual bandit) | cheap Bayesian uncertainty over discrete arms |
| Choose *which difficulty tier* | **Deep Q-Network** (DQN) | sequential tier adaptation is a classic MDP |

A hand-coded **Curriculum Planner** (prerequisite DAG) and **Learner Profiler**
(struggling / steady / advancing) wrap the RL policies to keep decisions
safe and explainable.

## Headline result

Against a simulated-student population (IRT-2PL with learning dynamics and
engagement), trained over 600 episodes:

| Agent | Learning gain / session | vs. random |
|-------|:-----------------------:|:----------:|
| Random               | 0.91 | — |
| Hand-coded heuristic | 1.47 | +62% |
| Thompson Sampling only | 1.69 | +85% |
| DQN only | 1.31 | +44% |
| **Orchestrator (TS + DQN + tools)** | **1.81** | **+99%** |

All differences vs. the orchestrator are statistically significant at
*p* < 0.01 except Thompson-only (*p* = 0.30) — an honest ablation result we
discuss in the [report](docs/report.md).

## Architecture

```
                    +---------------------------+
                    |   Tutorial Orchestrator   |  <-- the "controller"
                    +------------+--------------+
                                 |
  +---------+ +----------+ +-----v-------+ +----------------+
  | Mastery | | Curric.  | |   Linear    | |      DQN       |
  | Estim.  | | Planner  | |  Thompson   | |   (PyTorch)    |
  | (BKT)   | | (DAG)    | |  Sampling   | |                |
  +---------+ +----------+ +------+------+ +--------+-------+
                                  |                 |
                          [ pick skill ]     [ pick tier ]
                                  \               /
                                   v             v
                           +------------------------------+
                           | (skill, difficulty)          |
                           +------------------------------+
                                         |
                                         v
                        +--------------------------------+
                        |   Simulated Student (IRT-2PL)  |
                        +--------------------------------+
                                         |
                                         v
                        reward = 10*gain + 0.5*d_engagement
```

See [docs/report.md](docs/report.md) for the full mathematical formulation,
ablation analysis, and ethical discussion.

## Repository layout

```
src/
  environment/
    student_env.py          # IRT-based simulated student + Gym-like env
  agents/
    contextual_bandit.py    # Linear Thompson Sampling
    dqn_agent.py            # DQN with replay buffer and target net
    baseline_agents.py      # Random + greedy heuristic baselines
  tutorial_agent/
    tools.py                # MasteryEstimator, CurriculumPlanner, LearnerProfiler
    orchestrator.py         # Composes tools + TS + DQN into a tutorial agent
  experiments/
    train.py                # Trains all agents, dumps CSV logs
    evaluate.py             # Reads logs, plots figures, runs t-tests

tests/
  test_smoke.py             # End-to-end sanity checks for every component

results/
  logs/                     # Per-agent CSVs + summary.json + significance.json
  figures/                  # Learning curves, comparison bar, heatmap, etc.

docs/
  report.md                 # Full technical report
```

## Setup

Python 3.10+ required.

```bash
pip install -r requirements.txt
```

Dependencies: `numpy`, `torch`, `matplotlib`, `seaborn`, `pandas`, `tqdm`,
`scipy`, `gymnasium`.

## Reproducing the results

```bash
# 1. Smoke-test every component (should print "All smoke tests passed.")
python -m tests.test_smoke

# 2. Train all five agents (~3 minutes on CPU)
python -m src.experiments.train --episodes 600 --seed 42

# 3. Generate figures + significance report
python -m src.experiments.evaluate

# 4. Produce the before/after demo clip used in the video
python -m src.experiments.demo_before_after

# 5. Build the report PDF from markdown (pure-Python, no pandoc needed)
pip install markdown xhtml2pdf
python docs/build_pdf.py
```

Outputs:
- `results/logs/*.csv` — per-episode metrics per agent
- `results/logs/summary.json` — tail-episodes summary
- `results/logs/significance.json` — Welch's t-test orchestrator vs baselines
- `results/figures/*.png` — six publication-ready plots

## What's novel

1. **Two-layer RL routing.** Instead of throwing a single algorithm at a flat
   20-arm action space, we split the decision by inductive bias: Bayesian
   uncertainty for the skill choice, bootstrapped Q-learning for the
   difficulty trajectory. The orchestrator glues them together.
2. **Declarative safety structure.** A prerequisite DAG + learner profiler
   override the RL policy when the student is struggling or when content
   isn't unlocked. This is the neuro-symbolic pattern applied to tutoring.
3. **Honest ablations.** We report where the orchestrator *doesn't* win
   (statistically tied with Thompson-only; worse on min-skill-gain because of
   the safety gating) rather than cherry-picking.

## License

MIT. Built for INFO 7375 (Northeastern), 2026-04-18.
