"""Before/after demo: same student, fresh orchestrator vs. trained orchestrator.

Prints a side-by-side trace of the two agents' decisions over an identical
40-step session with the same student seed. Used as the climax of the
10-minute demo video.

Run:  python -m src.experiments.demo_before_after
"""

from __future__ import annotations

import numpy as np
from tqdm import tqdm

from ..environment.student_env import StudentEnv
from ..tutorial_agent.orchestrator import TutorialOrchestrator


def run_session(orchestrator: TutorialOrchestrator, student_seed: int) -> dict:
    orchestrator.env = StudentEnv(seed=student_seed)
    recs = orchestrator.run_episode(train=False)  # greedy, no learning on demo
    return {
        "total_gain": orchestrator.env.total_learning_gain(),
        "final_engagement": recs[-1].engagement,
        "correct_rate": float(np.mean([r.correct for r in recs])),
        "action_seq": [(r.skill, r.tier, int(r.correct)) for r in recs],
    }


def main() -> None:
    FEATURE_SEED = 1234  # the seed whose trace we print verbatim
    EVAL_SEEDS = list(range(2000, 2030))  # 30-student average for the summary

    # -------- Agent A: fresh, zero experience
    fresh = TutorialOrchestrator(env=StudentEnv(seed=FEATURE_SEED), seed=0)
    out_a = run_session(fresh, FEATURE_SEED)

    # -------- Agent B: trained for 400 episodes on a varied student population
    print("Training the orchestrator for 400 episodes (about 30-90 seconds)...")
    trained = TutorialOrchestrator(env=StudentEnv(seed=0), seed=0)
    for ep in tqdm(range(400), desc="training"):
        trained.env = StudentEnv(seed=ep)
        trained.run_episode(train=True)
    out_b = run_session(trained, FEATURE_SEED)

    print("\n=== Feature student (seed {}), 40-step session trace ===\n".format(FEATURE_SEED))
    print(f"{'step':>4} | {'FRESH (skill,tier,ok)':>22} | {'TRAINED (skill,tier,ok)':>24}")
    print("-" * 60)
    for i, (a, b) in enumerate(zip(out_a["action_seq"], out_b["action_seq"])):
        print(f"{i:>4} | {str(a):>22} | {str(b):>24}")

    # -------- 30-student average for the honest summary
    def avg_session(agent: TutorialOrchestrator, seeds):
        gains, engs, corrs = [], [], []
        for s in seeds:
            out = run_session(agent, s)
            gains.append(out["total_gain"])
            engs.append(out["final_engagement"])
            corrs.append(out["correct_rate"])
        return (
            float(np.mean(gains)), float(np.std(gains) / np.sqrt(len(gains))),
            float(np.mean(engs)), float(np.mean(corrs)),
        )

    a_gain, a_se, a_eng, a_cor = avg_session(
        TutorialOrchestrator(env=StudentEnv(seed=0), seed=0), EVAL_SEEDS
    )
    b_gain, b_se, b_eng, b_cor = avg_session(trained, EVAL_SEEDS)

    print(f"\n=== Averaged over {len(EVAL_SEEDS)} students ===")
    print(f"  FRESH    gain={a_gain:+.3f} +/- {a_se:.3f}   engagement={a_eng:.2f}   correct={a_cor:.2f}")
    print(f"  TRAINED  gain={b_gain:+.3f} +/- {b_se:.3f}   engagement={b_eng:.2f}   correct={b_cor:.2f}")
    print(f"\n  Improvement from learning:  delta_gain = {b_gain - a_gain:+.3f}")


if __name__ == "__main__":
    main()
