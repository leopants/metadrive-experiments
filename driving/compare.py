"""Recompute every published pass rate and p-value from results/per_seed.csv, without running the simulator.

Policies drive the same scenarios, so they are compared seed by seed. Only seeds that exactly one of the two passes
are informative; the p-value is from the exact McNemar test on those.

    python -m driving.compare
    python -m driving.compare --baselines dagger_v3 --seeds 0 300
"""
import argparse
import csv
import math
from typing import NamedTuple

RESULTS = "results/per_seed.csv"  # one row per seed, one column per policy: "pass" or the failure reason
BASELINES = ("expert", "expert_stochastic")


def load_results(path=RESULTS):
    """{policy: {seed: outcome}}, leaving out seeds a policy was not evaluated on."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    return {p: {int(row["seed"]): row[p] for row in rows if row[p]} for p in rows[0] if p != "seed"}


def mcnemar(wins, losses):
    """Exact two-sided p-value: how likely is a split at least this uneven if both policies are equally good?"""
    n = wins + losses
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(wins, losses) + 1)) / 2**n)


class Paired(NamedTuple):
    """Seeds only the first policy passes, seeds only the second passes, and the p-value."""
    wins: int
    losses: int
    p: float

    def __str__(self):
        return f"{self.wins} / {self.losses}  p={self.p:.3g}"


def compare(a, b):
    """Compare two {seed: outcome} dicts on the seeds they share."""
    shared = a.keys() & b.keys()
    wins = sum(a[s] == "pass" != b[s] for s in shared)
    losses = sum(b[s] == "pass" != a[s] for s in shared)
    return Paired(wins, losses, mcnemar(wins, losses))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--baselines", nargs="+", default=BASELINES)
    parser.add_argument("--seeds", nargs=2, type=int, default=(0, 1000), metavar=("START", "STOP"))
    args = parser.parse_args()
    results = {p: {s: o for s, o in r.items() if s in range(*args.seeds)} for p, r in load_results().items()}
    print(f"{'policy':<24}{'seeds':>6}{'pass':>8}{'crashes':>9}" + "".join(f"{'vs ' + b:>28}" for b in args.baselines))
    for policy, outcomes in results.items():
        if outcomes:
            values = list(outcomes.values())
            print(
                f"{policy:<24}{len(values):>6}{values.count('pass') / len(values):>8.1%}"
                f"{values.count('crash_vehicle'):>9}" +
                "".join(f"{'-' if policy == b else str(compare(outcomes, results[b])):>28}" for b in args.baselines)
            )
    print("\nx / y: seeds only the row's policy passes / seeds only the baseline passes.")


if __name__ == "__main__":
    main()
