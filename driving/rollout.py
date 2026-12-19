"""Run episodes in parallel. MetaDrive allows one environment per process, so each worker process owns one."""
import logging
import multiprocessing

import numpy as np
import torch

from driving.env import capture, expert_obs, make_env
from driving.policies import choose_action
from driving.verifier import Verifier

_env = None


def _start_worker(env_options):
    global _env
    logging.disable(logging.WARNING)
    torch.set_num_threads(1)
    _env = make_env(**env_options)


def _run_job(job):
    episode, task = job
    return episode(_env, **task)


class EnvPool:
    """Worker processes that each hold one environment made with `env_options`. Use as a context manager."""

    def __init__(self, workers, **env_options):
        self.pool = multiprocessing.get_context("spawn").Pool(workers, _start_worker, (env_options, ))

    def run(self, episode, tasks):
        """[episode(env, **task) for task in tasks], in parallel and in order."""
        return self.pool.map(_run_job, [(episode, task) for task in tasks], chunksize=1)

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.pool.terminate()
        self.pool.join()


def run_episode(env, seed, act):
    """Drive scenario `seed` with act(obs) -> action and return the verdict."""
    obs, _ = env.reset(seed=seed)
    verifier = Verifier(seed, env.agent)
    done = False
    while not done:
        obs, _, terminated, truncated, info = env.step(act(obs))
        verifier.step(env.agent)
        done = terminated or truncated
    return verifier.verdict(info)


def drive(env, seed, policy, noise_seed=None, record=False):
    """One episode of any policy ("idm", "expert" or a file), in an environment made for it.

    Returns (verdict, history). With `record`, history is one array per policy input and one for the actions.
    """
    rng = None if noise_seed is None else np.random.default_rng(noise_seed)
    history = []

    def act(obs):
        if policy == "idm":
            return np.zeros(2)  # ignored: the simulator drives
        inputs = capture(env, obs) if env.config["image_observation"] else (expert_obs(obs), )
        action = choose_action(policy, inputs, rng)
        if record:
            history.append((*inputs, np.float32(action)))
        return action

    verdict = run_episode(env, seed, act)
    return verdict, [np.stack(x) for x in zip(*history)]
