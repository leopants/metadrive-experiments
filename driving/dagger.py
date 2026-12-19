"""DAgger: teach a camera + lidar student to drive like the PPO expert, which reads the simulator's internal state.

Round 0 records the expert driving. In each later round the current student drives while the expert labels every frame
it visits, and the student keeps training on all rounds so far.

With --best-of K, round 0 is filtered by the test itself. The noisy expert drives each scenario K times without
rendering, and one passing drive per scenario is replayed with cameras on, labelled with the actions that passed.
Scenarios that only some of the K drives passed come first.

    python -m driving.dagger --name v1                  # plain DAgger
    python -m driving.dagger --name v3 --best-of 8      # the best student
"""
import argparse
import os
import random

import numpy as np
import torch
from metadrive.examples import expert

from driving.cloning import clone_expert
from driving.data import ARRAYS, Windows, default_device, merge_episodes
from driving.env import TRAIN_SEEDS, capture
from driving.evaluate import summary
from driving.policies import ExpertPolicy, SensorPolicy, choose_action, save_policy
from driving.rollout import EnvPool, drive, run_episode

EXPERT_NOISE = 0.05  # std of the action noise when the expert drives, so that the data contains recoveries
LEARNING_RATE = 3e-4
EPOCHS = (8, 4)  # in round 0, in each later round


def record_episode(env, seed, path, student=None, replay=None):
    """Drive one episode and save its frames to `path`. Returns the verdict.

    The driver is a student checkpoint, a list of actions to replay, or otherwise the expert with noise. The simulator
    is not fully deterministic, so a replay can fail; it is then not saved.
    """
    rng = np.random.default_rng(seed)
    frames = {k: [] for k in ARRAYS}

    def act(obs):
        frame = capture(env, obs)
        if replay is not None:
            action = label = replay[min(len(frames["rgb"]), len(replay) - 1)]
        else:
            label = expert(env.agent, deterministic=True)
            if student is not None:
                action = choose_action(student, frame)
            else:
                action = np.clip(label, -1, 1) + EXPERT_NOISE * rng.standard_normal(2)
        for values, x in zip(frames.values(), (*frame, np.clip(action, -1, 1), np.clip(label, -1, 1))):  # ARRAYS order
            values.append(x)
        return action

    verdict = run_episode(env, seed, act)
    if verdict.passed or replay is None:
        np.savez(path, **frames)
    return verdict


def best_of_k(seeds, k, policy, workers, rng):
    """[(seed, actions of one passing drive)] for every seed the noisy `policy` passes; partly passed seeds first."""
    tasks = [dict(seed=s, policy=policy, noise_seed=hash((s, j)) % 2**31, record=True) for s in seeds for j in range(k)]
    with EnvPool(workers) as pool:
        drives = pool.run(drive, tasks)
    partly, always = [], []
    for i, seed in enumerate(seeds):
        passing = [actions for verdict, (_, actions) in drives[i * k:(i + 1) * k] if verdict.passed]
        if passing:
            (partly if len(passing) < k else always).append((seed, rng.choice(passing)))
    print(f"best of {k}: {len(seeds)} scenarios, {len(partly)} passed sometimes, {len(always)} always", flush=True)
    rng.shuffle(partly)
    rng.shuffle(always)
    return partly + always


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True, help="results go to runs/dagger/NAME")
    parser.add_argument("--best-of", type=int, default=0, metavar="K", help="filter round 0 (default: no filtering)")
    parser.add_argument("--rounds", type=int, default=3, help="rounds after round 0")
    parser.add_argument("--episodes", type=int, nargs=2, default=(200, 100), help="in round 0, in each later round")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rng = random.Random(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    run_dir = f"runs/dagger/{args.name}"
    os.makedirs(run_dir)

    policy = SensorPolicy()
    unused_seeds = rng.sample(TRAIN_SEEDS, len(TRAIN_SEEDS))
    take = lambda n: [unused_seeds.pop() for _ in range(n)]
    for r in range(args.rounds + 1):
        round_dir = f"{run_dir}/round_{r}"
        os.makedirs(round_dir)
        n = args.episodes[r > 0]
        if r > 0:
            tasks = [dict(seed=s, student=f"{run_dir}/student_r{r - 1}.pt") for s in take(n)]
        elif args.best_of:
            noisy_expert = f"{run_dir}/noisy_expert.pt"
            save_policy(ExpertPolicy(EXPERT_NOISE), noisy_expert)
            drives = best_of_k(take(2 * n), args.best_of, noisy_expert, args.workers, rng)
            tasks = [dict(seed=s, replay=actions) for s, actions in drives[:n]]
        else:
            tasks = [dict(seed=s) for s in take(n)]
        tasks = [dict(task, path=f"{round_dir}/ep_{i:05d}.npz") for i, task in enumerate(tasks)]
        with EnvPool(args.workers, sensors=True) as pool:
            verdicts = pool.run(record_episode, tasks)
        print(f"round {r} | {summary(verdicts)} | {merge_episodes(round_dir)} frames", flush=True)

        data = Windows(run_dir, device=default_device())
        policy = clone_expert(policy, data, EPOCHS[r > 0], LEARNING_RATE)
        save_policy(policy, f"{run_dir}/student_r{r}.pt")


if __name__ == "__main__":
    main()
