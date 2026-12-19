"""Score policies on the held-out scenarios and compare them, seed by seed, with the published expert results.

    python -m driving.evaluate idm expert expert_stochastic
    python -m driving.evaluate runs/grpo/main/best.pt runs/dagger/v3/student_r3.pt
"""
import argparse
import collections
import dataclasses
import json
import os

import numpy as np

from driving.compare import BASELINES, compare, load_results
from driving.env import EVAL_SEEDS
from driving.policies import ExpertPolicy, load_policy
from driving.rollout import EnvPool, drive


def evaluate(policy, seeds, workers):
    """The verdict of every seed. `policy` is idm, expert, expert_stochastic (its own action noise) or a checkpoint."""
    noisy = policy == "expert_stochastic"
    if noisy:
        policy = "expert"
    idm = policy == "idm"
    sensors = not idm and not isinstance(load_policy(policy), ExpertPolicy)
    tasks = [dict(seed=s, policy=policy, noise_seed=10_000 + s if noisy else None) for s in seeds]
    with EnvPool(workers, idm=idm, sensors=sensors) as pool:
        return [verdict for verdict, _ in pool.run(drive, tasks)]


def summary(verdicts):
    """One line: pass rate with its 95% interval, route completion, speed and failure reasons."""
    rate = np.mean([v.passed for v in verdicts])
    return (
        f"pass {rate:.1%} ±{1.96 * np.sqrt(rate * (1 - rate) / len(verdicts)):.1%}"
        f" | route {np.mean([v.route_completion for v in verdicts]):.1%}"
        f" | {np.mean([v.mean_speed_kmh for v in verdicts]):.1f} km/h"
        f" | {dict(collections.Counter(v.reason for v in verdicts if not v.passed).most_common())}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("policies", nargs="+", metavar="POLICY", help="idm, expert, expert_stochastic or a .pt file")
    parser.add_argument("--num-seeds", type=int, default=len(EVAL_SEEDS))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    published = load_results()
    os.makedirs("runs/eval", exist_ok=True)
    for policy in args.policies:
        verdicts = evaluate(policy, EVAL_SEEDS[:args.num_seeds], args.workers)
        print(f"{policy}: {summary(verdicts)}", flush=True)
        outcomes = {v.seed: v.reason for v in verdicts}
        for baseline in BASELINES:
            print(f"  vs published {baseline}: {compare(outcomes, published[baseline])}", flush=True)
        name = policy.removeprefix("runs/").removesuffix(".pt").replace("/", "_")
        with open(f"runs/eval/{name}.json", "w") as f:
            json.dump([dataclasses.asdict(v) for v in verdicts], f, indent=1)


if __name__ == "__main__":
    main()
