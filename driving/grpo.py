"""GRPO: fine-tune the PPO expert on the pass/fail result alone.

Each iteration drives every sampled scenario K times with exploration noise. A drive's advantage is its result (1 for a
pass, 0 otherwise) minus the mean of its K-drive group, applied to every step. Groups that all pass or all fail carry no
signal. The update is PPO's clipped objective plus a KL penalty that keeps the policy close to the original expert.

    python -m driving.grpo --name main
"""
import argparse
import os
import random
import shutil

import numpy as np
import torch
from torch.distributions import Normal, kl_divergence

from driving.env import TRAIN_SEEDS, VAL_SEEDS
from driving.evaluate import summary
from driving.policies import ExpertPolicy, save_policy
from driving.rollout import EnvPool, drive

K = 8
EXPLORE_STD = 0.05  # initial value; learned
LEARNING_RATE = 5e-6
EPOCHS = 2
MINIBATCH = 4096
CLIP = 0.2
KL_WEIGHT = 0.05
MAX_GRAD_NORM = 0.5
VALIDATE_EVERY = 10


def sample_seeds(n, mixed, rng):
    """n training seeds: up to half from `mixed` (some drives passed, some failed, last time), the rest at random."""
    seeds = set(rng.sample(list(mixed), min(n // 2, len(mixed))))
    while len(seeds) < n:
        seeds.add(rng.choice(TRAIN_SEEDS))
    return list(seeds)


def make_batch(groups):
    """Flatten groups of (verdict, [observations, actions]) to per-step tensors (obs, action, advantage), or None."""
    steps = []
    for group in groups:
        passed = np.array([verdict.passed for verdict, _ in group], np.float32)
        if 0 < passed.mean() < 1:
            for advantage, (_, (obs, actions)) in zip(passed - passed.mean(), group):
                steps.append((obs, actions, np.full(len(obs), advantage)))
    return [torch.from_numpy(np.concatenate(x)) for x in zip(*steps)] if steps else None


def update(policy, expert, optimizer, batch):
    """One iteration's gradient steps."""

    def distribution(model, obs):
        mean, log_std = model(obs)
        return Normal(mean, log_std.exp())

    obs, action, advantage = batch
    with torch.no_grad():
        old_log_prob = distribution(policy, obs).log_prob(action).sum(-1)
    for _ in range(EPOCHS):
        for i in torch.randperm(len(obs)).split(MINIBATCH):
            new = distribution(policy, obs[i])
            ratio = (new.log_prob(action[i]).sum(-1) - old_log_prob[i]).exp()
            clipped = ratio.clamp(1 - CLIP, 1 + CLIP)
            objective = torch.min(ratio * advantage[i], clipped * advantage[i]).mean()
            kl = kl_divergence(new, distribution(expert, obs[i])).sum(-1).mean()
            optimizer.zero_grad()
            (KL_WEIGHT * kl - objective).backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), MAX_GRAD_NORM)
            optimizer.step()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True, help="results go to runs/grpo/NAME")
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--seeds-per-iteration", type=int, default=32)
    parser.add_argument("--val-seeds", type=int, default=len(VAL_SEEDS))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    run_dir = f"runs/grpo/{args.name}"
    os.makedirs(run_dir)

    policy = ExpertPolicy(EXPLORE_STD)
    expert = ExpertPolicy(EXPLORE_STD).requires_grad_(False)
    optimizer = torch.optim.Adam(policy.parameters(), lr=LEARNING_RATE)
    mixed = set()
    best = -1.0
    with EnvPool(args.workers) as pool:
        for iteration in range(args.iterations + 1):
            current = f"{run_dir}/iteration_{iteration}.pt"  # the worker processes load the policy from here
            save_policy(policy, current)
            if iteration % VALIDATE_EVERY == 0 or iteration == args.iterations:
                tasks = [dict(seed=s, policy=current) for s in VAL_SEEDS[:args.val_seeds]]
                verdicts = [verdict for verdict, _ in pool.run(drive, tasks)]
                print(f"iteration {iteration} | validation {summary(verdicts)}", flush=True)
                pass_rate = np.mean([v.passed for v in verdicts])
                if pass_rate > best:
                    best = pass_rate
                    shutil.copy(current, f"{run_dir}/best.pt")
            if iteration == args.iterations:
                break

            seeds = sample_seeds(args.seeds_per_iteration, sorted(mixed), rng)
            tasks = [
                dict(seed=s, policy=current, noise_seed=hash((iteration, s, k)) % 2**31, record=True) for s in seeds
                for k in range(K)
            ]
            drives = pool.run(drive, tasks)
            groups = [drives[i:i + K] for i in range(0, len(drives), K)]
            for seed, group in zip(seeds, groups):
                mixed.discard(seed)
                if 0 < sum(verdict.passed for verdict, _ in group) < K:
                    mixed.add(seed)
            batch = make_batch(groups)
            if batch:
                update(policy, expert, optimizer, batch)
            print(f"iteration {iteration} | training {summary([v for v, _ in drives])}", flush=True)
    print(f"best validation pass rate {best:.1%}: {run_dir}/best.pt")


if __name__ == "__main__":
    main()
