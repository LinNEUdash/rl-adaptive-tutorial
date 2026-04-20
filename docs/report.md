# Reinforcement Learning for Agentic AI Tutorial Systems

**INFO 7375 Take-Home Final**
**Date:** 2026-04-18

## 1. Executive Summary

This project integrates two reinforcement learning methods — **Linear Thompson
Sampling** (a contextual bandit for exploration) and **Deep Q-Network** (DQN,
for sequential difficulty control) — inside an **Adaptive Tutorial Orchestrator**
that learns to teach simulated learners. The orchestrator composes three custom
tools (mastery estimator, curriculum planner, learner profiler) with the two RL
policies and is evaluated against three baselines (random, hand-coded heuristic,
single-algorithm ablations) over 600 training episodes.

**Headline result.** The orchestrator achieves **1.81** mean learning gain per
session vs. **0.91** (random, **+99%**, *p* < 1e-13), **1.47** (greedy
heuristic, **+23%**, *p* = 0.003) and **1.31** (DQN-only, **+38%**,
*p* < 1e-4). The Thompson-only ablation (1.69) is statistically indistinguishable
(*p* = 0.30), revealing that Thompson Sampling carries most of the signal and
DQN's value is finer-grained tier adaptation once skill is fixed.

## 2. System Architecture

```
                    +---------------------------+
                    |   Tutorial Orchestrator   |
                    +------------+--------------+
                                 |
    +----------+-----------------+--------------------+-----------+
    |          |                 |                    |           |
+---v----+ +---v-----+  +--------v--------+  +--------v-------+   |
|Mastery | |Curric.  |  | Linear Thompson |  |      DQN       |   |
|Estim.  | |Planner  |  | Sampling bandit |  |  (PyTorch MLP, |   |
|(BKT)   | |(DAG)    |  |  arms = skills  |  | replay+target) |   |
+--------+ +---------+  +--------+--------+  +--------+-------+   |
                                 |                    |           |
                           [ choose skill ]     [ choose tier ]   |
                                 \                    /           |
                                  \                  /            |
                                   v                v             |
                          +------------------------------+        |
                          | Action: (skill, difficulty)  |        |
                          +------------------------------+        |
                                         |                        |
                                         v                        |
                        +--------------------------------+        |
                        |   Simulated Student (IRT-2PL)  |--------+
                        |   + engagement dynamics        | reward, next obs
                        +--------------------------------+
```

Three decision layers, all learning:

1. **Tool layer** — computes mastery (Beta-Bernoulli BKT), unlocked skills
   (DAG prerequisites), and a learner-type profile (struggling / steady /
   advancing). These turn raw interactions into policy-ready features.
2. **Skill policy** — Linear Thompson Sampling. One arm per skill; each arm
   holds a Bayesian linear regression posterior. The planner masks out locked
   skills; the profiler overrides exploration when the learner is struggling.
3. **Difficulty policy** — DQN. State = orchestrator context ∥ one-hot(skill).
   Chooses which of 5 difficulty tiers (IRT *b* ∈ [-2, 2]) to present.

## 3. Environment: IRT-Based Student Simulator

We model each learner with the **2-parameter logistic IRT** model. Given an
ability θ<sub>s</sub> per skill *s*, a question with difficulty *b* and
discrimination *a*:

$$P(\text{correct}) = \sigma\!\big(a\,(\theta_s - b)\big),\quad \sigma(x)=\frac{1}{1+e^{-x}}$$

**Learning dynamics.** After every attempt, ability updates under a
*zone-of-proximal-development* kernel that peaks at P(correct) ≈ 0.7:

$$\Delta\theta_s = \eta\cdot\underbrace{\exp\!\Big(\!-\tfrac{(p-0.7)^2}{2\sigma_{zpd}^2}\Big)}_{\text{ZPD weight}}\cdot\underbrace{(1\text{ if correct else }0.5)}_{\text{outcome factor}}$$

This encodes the well-documented finding that students learn most when
appropriately challenged — not when bored (p → 1) or overwhelmed (p → 0).

**Engagement.** Bounded to [0, 1], drifts up in the ZPD sweet spot, down at
extremes; low engagement further degrades answer accuracy. This lets the agent
trade learning gain against burning the learner out.

**Reward.**
$r_t = 10\cdot \Delta\theta_s + 0.5\cdot\Delta\text{engagement} - 0.2\cdot\mathbb{1}[\text{engagement} < 0.3]$

## 4. RL Formulations

### 4.1 Linear Thompson Sampling (skill choice)

Bayesian linear regression per arm. For arm *a* after *n* observations:

$$A_a = \lambda I + \sum_i x_i x_i^\top,\quad b_a = \sum_i r_i x_i$$
$$\hat\mu_a = A_a^{-1} b_a,\quad \hat\Sigma_a = \sigma^2 A_a^{-1}$$

At decision time, sample $\tilde\theta_a \sim \mathcal{N}(\hat\mu_a, v^2\hat\Sigma_a)$
for each arm and pick $\arg\max_a x^\top \tilde\theta_a$. This is the
Agrawal–Goyal analysis: posterior sampling gives $\tilde O(d\sqrt{T})$ regret
on linear contextual bandits. Hyperparameters: λ=1, σ=0.3, v=0.5.

### 4.2 Deep Q-Network (difficulty choice)

Standard DQN (Mnih et al. 2015):

$$\mathcal{L}(\phi) = \mathbb{E}_{(s,a,r,s')\sim\mathcal{D}}\left[\big(r + \gamma\max_{a'} Q_{\phi'}(s',a') - Q_\phi(s,a)\big)^2\right]$$

- γ = 0.95, batch = 64, target sync = 200 steps
- 2-hidden-layer MLP (128 units, ReLU), Huber loss, Adam lr=1e-3
- ε-greedy: 1.0 → 0.05 over 5000 steps
- Replay buffer 20k, grad clip 5.0

### 4.3 Why combine them

Thompson Sampling shines when *uncertainty* over discrete arms drives
exploration — a natural fit for "which of 4 skills should we practise
now?" where Bayesian quantification is cheap. DQN shines on the longer
horizon of "having committed to a skill, how should difficulty evolve over
this session?" — a classic MDP where bootstrapping pays. The orchestrator
routes each decision to the algorithm whose inductive bias fits it.

## 5. Custom Tools

| Tool | Purpose | Formalism |
|------|---------|-----------|
| `MasteryEstimator` | per-skill mastery from history | Beta-Bernoulli posterior, difficulty-weighted evidence |
| `CurriculumPlanner` | which skills are unlocked | DAG prerequisite graph + mastery threshold τ=0.6 |
| `LearnerProfiler` | classify as struggling/steady/advancing | rolling window over correct-rate and engagement |

These tools are not learned; they are domain knowledge that shapes the RL
search space. Pairing learned policies with declarative structure is a
well-established recipe (cf. neuro-symbolic methods). The planner in
particular provides **safety**: the bandit cannot "discover" that teaching
calculus to a student who hasn't mastered algebra is a losing strategy — we
encode it.

## 6. Experimental Design

| Setting | Value |
|--------|-------|
| Episodes per agent | 600 |
| Steps per episode | 40 |
| Question bank | 4 skills × 5 tiers × 6 items = 120 questions |
| Student population | Ability ~ 𝒩(0, 1), learning rate ~ 𝒰(0.05, 0.12) |
| Seed | 42 (per-episode env reseeded for diversity) |

**Agents compared.** random, greedy heuristic, Thompson-only (full 20-arm
flat action space), DQN-only (same flat space), and the full orchestrator.

**Metrics.**
- **Total reward / episode** — our scalar objective
- **Total learning gain** — sum of per-skill ability deltas (what we care about)
- **Min skill gain** — fairness (any skill left behind?)
- **Final engagement** — did we burn the learner out?
- **Correct rate** — session difficulty calibration check

## 7. Results

Final-10%-episodes mean (higher is better) with 95% CI:

| Agent              | Total reward | Learning gain | Engagement | Min skill gain |
|--------------------|:------------:|:-------------:|:----------:|:--------------:|
| Random             | 9.41         | 0.91          | 0.77       | 0.094          |
| Greedy heuristic   | 15.33        | 1.47          | 0.97       | 0.166          |
| Thompson-only      | 17.20        | 1.69          | 0.97       | 0.006          |
| DQN-only           | 13.46        | 1.31          | 0.90       | 0.026          |
| **Orchestrator**   | **18.12**    | **1.81**      | 0.95       | 0.000          |

**Welch *t*-tests on tail-episode learning gain** (orchestrator vs. each):

| Comparison          | Δ mean gain | *t*     | *p*       | Significant? |
|---------------------|:-----------:|:-------:|:---------:|:------------:|
| vs. Random          | +0.90       | 9.33    | 2.1e-14   | **yes**      |
| vs. Greedy          | +0.33       | 3.04    | 3.0e-3    | **yes**      |
| vs. DQN-only        | +0.50       | 4.51    | 1.6e-5    | **yes**      |
| vs. Thompson-only   | +0.12       | 1.04    | 0.30      | no           |

See `results/figures/` for learning curves, final-comparison bar chart,
engagement trajectory, and the orchestrator's action-frequency heatmap.

## 8. Analysis

**What works.** The orchestrator converges fastest, reaches the highest
reward, and keeps engagement high. The Thompson bandit starts strong — its
Bayesian uncertainty lets it rule out clearly-wrong arms within ~50 episodes.
DQN-only starts slow (as expected: ε-greedy + neural-function approximation
need data) but keeps improving.

**Honest failure mode: min_skill_gain → 0 for orchestrator.**
The curriculum planner gates skill 3 behind skill 2, which is gated behind
1 and 0. If a 40-step session isn't long enough to unlock skill 3, the
orchestrator correctly *refuses to teach it* — leaving its gain at 0. This
is a *desirable* safety property (don't teach unprepared material) but it
tanks the minimum-gain metric. The greedy heuristic "wins" this metric by
round-robining regardless of readiness — which is precisely the behaviour
we're trying to avoid. This reframes the metric: min-skill-gain is only
meaningful above the unlock threshold, and the honest way to measure
fairness would be gain-per-unlocked-skill.

**Why orchestrator ≈ Thompson-only statistically.** Over 600 episodes the
DQN has not fully converged on difficulty selection — it's still picking
near-random tiers for ~10% of steps (ε_end = 0.05 per action, compounded).
The Thompson bandit over the 20-arm flat space already finds a decent
(skill, tier) pairing because tier information is implicit in arm identity.
We'd expect the DQN layer to pull further ahead with (a) longer training,
(b) harder environments where tier-sequence matters more, or (c) a reward
that rewards difficulty *trajectories* rather than per-step gain.

**Learning dynamics connection.** The IRT student's ZPD-peaked learning
kernel makes reward a *non-monotonic* function of tier. A greedy argmax
policy that trusts its mean estimate gets stuck at locally-optimal "safe"
tiers. Thompson's posterior sampling escapes this — it occasionally tries
harder tiers, confirms they still pay off, and slowly shifts its mean
upward. This is exactly the exploration–exploitation intuition from the
course.

## 9. Challenges and Solutions

| Challenge | Solution |
|-----------|----------|
| Cold-start action masking (DQN sees all 20 arms) | Two-layer: bandit selects skill, DQN sees context ∥ skill one-hot |
| Exploration harming the learner | Profiler overrides exploration when `struggling` profile fires |
| Spurious rewards from lucky guesses | Reward uses *belief ability delta*, not just correctness |
| Reproducibility across seeds | Per-episode env seed = base_seed + ep_idx |

## 10. Ethical Considerations

An RL-driven tutor directly shapes a human's experience. Four concerns:

1. **Reward hacking.** Our reward has an engagement term so the agent is
   rewarded for keeping students comfortable. This could encourage
   under-challenging learners to farm engagement. We mitigate by weighting
   learning gain 20× higher, but the issue generalises: any proxy reward
   can diverge from true learning welfare.
2. **Equity.** A policy trained on one demographic (e.g. self-seeded
   ability distribution N(0, 1)) can under-serve learners far from the
   training mean. Production deployment would require per-subgroup
   evaluation and calibrated ability priors.
3. **Autonomy.** Curriculum-planner gating means the agent refuses to
   teach material it deems the learner unready for. Good for safety; bad
   if the learner actually wants to stretch. A real deployment needs an
   opt-out.
4. **Data consent.** Beta-Bernoulli posteriors over mastery are personal
   data. Any production version must make retention, sharing, and
   deletion policies explicit.

## 11. Future Work

- **Replace MLP DQN with a transformer over question history** for richer
  state representations (fits since the state is sequential).
- **Policy gradient variant (PPO)** on the combined (skill, tier) action
  space with the curriculum-planner as a hard constraint layer.
- **Meta-learning across student populations** (MAML or Reptile): train
  one orchestrator across learner types, fine-tune per-student with a
  handful of sessions. The environment is already parametrised by learner
  prior — natural fit.
- **Real-user pilot.** Swap the IRT simulator for a concept-inventory
  quiz bank plus LLM-generated item narration (Claude function-calling).
  The RL layer is simulator-agnostic.

## 12. Reproducibility

All experiments run from:
```
python -m src.experiments.train --episodes 600 --seed 42
python -m src.experiments.evaluate
```
on a CPU laptop in ~3 minutes. Full code in `src/`, figures in
`results/figures/`, raw logs in `results/logs/`. Smoke tests via
`python -m tests.test_smoke`.
