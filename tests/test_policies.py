"""Driving an episode with the expert, and GRPO."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from driving.env import expert_obs
from driving.grpo import make_batch, update
from driving.policies import ExpertPolicy, choose_action, save_policy
from driving.rollout import drive
from driving.verifier import INFRACTIONS


class FakeEnv:
    """Three steps in which nothing goes wrong."""

    config = dict(image_observation=False)
    agent = SimpleNamespace(**{flag: False for flag in INFRACTIONS}, on_lane=True, speed_km_h=30.0)

    def reset(self, seed):
        self.actions = []
        return np.full(275, 0.5), {}

    def step(self, action):
        self.actions.append(action)
        n = len(self.actions)
        return np.full(275, 0.5 + 0.1 * n), 0, n == 3, False, dict(arrive_dest=True, max_step=False, route_completion=1)


def test_drive_records_what_the_policy_saw_and_did():
    env = FakeEnv()
    verdict, (obs, actions) = drive(env, 7, "expert", noise_seed=0, record=True)
    assert verdict.passed and verdict.seed == 7 and verdict.steps == 3
    np.testing.assert_array_equal(obs[1], expert_obs(np.full(275, 0.6)))
    np.testing.assert_allclose(actions, env.actions, atol=1e-6)
    assert drive(env, 7, "expert")[1] == []


def test_action_noise_has_the_saved_std(tmp_path):
    save_policy(ExpertPolicy(0.05), tmp_path / "policy.pt")
    obs, rng = (np.full(275, 0.5, np.float32), ), np.random.default_rng(0)
    mean = choose_action("expert", obs)
    np.testing.assert_array_equal(choose_action(tmp_path / "policy.pt", obs), mean)
    noise = [choose_action(tmp_path / "policy.pt", obs, rng) - mean for _ in range(2000)]
    assert np.std(noise) == pytest.approx(0.05, rel=0.05)


def group(*passed, steps=3):
    obs, actions = np.zeros((steps, 275), np.float32), np.zeros((steps, 2), np.float32)
    return [(SimpleNamespace(passed=p), [obs, actions + (0.05 if p else -0.05)]) for p in passed]


def test_grpo_advantage_is_the_result_minus_the_group_mean():
    _, _, advantage = make_batch([group(True, False, False, False), group(True, True)])
    assert advantage.tolist() == [0.75] * 3 + [-0.25] * 9  # the group that always passes is left out
    assert make_batch([group(True, True), group(False, False)]) is None


def test_grpo_makes_passing_actions_more_likely():
    policy, expert = ExpertPolicy(0.05), ExpertPolicy(0.05)
    obs, actions, advantage = make_batch([group(True, False)])
    actions = actions + policy(obs)[0].detach()  # the passing drive steered to one side of the mean, the other opposite
    gap = lambda: ((policy(obs)[0] - actions)**2).sum(-1).detach()
    before = gap()
    update(policy, expert, torch.optim.Adam(policy.parameters(), lr=1e-5), (obs, actions, advantage))
    closer = gap() < before
    assert closer[:3].all() and not closer[3:].any()
