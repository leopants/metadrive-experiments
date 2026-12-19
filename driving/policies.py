"""Every policy network, and how policies are saved, loaded and asked for an action.

Elsewhere a policy is referred to by a string: "idm", "expert", or the path of a file written by save_policy.
"""
import functools
import os

import metadrive
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from driving.env import EGO_DIM

EXPERT_WEIGHTS = os.path.join(os.path.dirname(metadrive.__file__), "examples", "ppo_expert", "expert_weights.npz")


class ExpertPolicy(nn.Module):
    """MetaDrive's PPO expert: simulator state -> mean and log standard deviation of (steer, throttle).

    The expert's own noise has collapsed to a std of about 0.035. With `explore_std`, one learnable std per action
    replaces it.
    """

    kind = "expert"

    def __init__(self, explore_std=None):
        super().__init__()
        self.fc_1 = nn.Linear(275, 256)
        self.fc_2 = nn.Linear(256, 256)
        self.fc_out = nn.Linear(256, 4)
        with np.load(EXPERT_WEIGHTS) as weights, torch.no_grad():
            for name, layer in self.named_children():
                layer.weight.copy_(torch.from_numpy(weights[f"default_policy/{name}/kernel"]).T)
                layer.bias.copy_(torch.from_numpy(weights[f"default_policy/{name}/bias"]))
        self.global_log_std = None
        if explore_std is not None:
            self.global_log_std = nn.Parameter(torch.full((2, ), float(np.log(explore_std))))

    def forward(self, obs):
        x = torch.tanh(self.fc_2(torch.tanh(self.fc_1(obs))))
        mean, log_std = self.fc_out(x).chunk(2, dim=-1)
        return mean, log_std if self.global_log_std is None else self.global_log_std.expand_as(mean)


class CircularConv(nn.Module):
    """A convolution that wraps around horizontally, for the 360-degree lidar panorama."""

    def __init__(self, c_in, c_out, stride):
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, 3, stride)

    def forward(self, x):
        return self.conv(F.pad(F.pad(x, (1, 1, 0, 0), mode="circular"), (0, 0, 1, 1)))


class SensorFeatures(nn.Module):
    """(rgb, lidar, ego) -> 576 features. The start of every network that sees what the student sees."""

    size = 256 + 256 + 64

    def __init__(self, activation, lidar_layers):
        super().__init__()
        self.rgb = nn.Sequential(
            nn.Conv2d(3, 32, 5, 2, 2), activation(),
            nn.Conv2d(32, 64, 3, 2, 1), activation(),
            nn.Conv2d(64, 128, 3, 2, 1), activation(),
            nn.Conv2d(128, 128, 3, 2, 1), activation(),
            nn.Flatten(), nn.Linear(128 * 6 * 6, 256), activation(),
        )  # yapf: disable
        layers = [CircularConv(2, 32, (1, 2)), activation()]
        for c_in, c_out in [(32, 64), (64, 128), (128, 128)][:lidar_layers - 1]:
            layers += [CircularConv(c_in, c_out, 2), activation()]
        cells = 16 * 128 // 4**(lidar_layers - 1)
        self.lidar = nn.Sequential(*layers, nn.Flatten(), nn.Linear(128 * cells, 256), activation())
        self.ego = nn.Sequential(nn.Linear(EGO_DIM, 64), activation())

    def features(self, rgb, lidar, ego):
        return torch.cat([self.rgb(rgb.float() / 255), self.lidar(lidar.float()), self.ego(ego)], -1)


class SensorPolicy(SensorFeatures):
    """The student trained from scratch: (rgb, lidar, ego) -> (steer, throttle)."""

    kind = "sensor"

    def __init__(self):
        super().__init__(nn.ReLU, lidar_layers=4)
        self.head = nn.Sequential(
            nn.Linear(self.size, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 2)
        )

    def forward(self, rgb, lidar, ego):
        return self.head(self.features(rgb, lidar, ego))


def layer_norm(z):
    return F.layer_norm(z, z.shape[-1:])


class Encoder(SensorFeatures):
    """The encoder of a world model: (rgb, lidar, ego) -> 256-d latent, kept in range by `bound`."""

    def __init__(self, bound):
        super().__init__(nn.SiLU, lidar_layers=3)
        self.bound = bound
        self.out = nn.Linear(self.size, 256)

    def forward(self, rgb, lidar, ego):
        return self.bound(self.out(self.features(rgb, lidar, ego)))


class EncoderPolicy(nn.Module):
    """A student made of a world model's frozen encoder and a small action head."""

    def __init__(self, kind):
        super().__init__()
        self.kind = kind  # "wm", "jepa" or "random"
        self.encoder = Encoder(layer_norm if kind == "jepa" else torch.tanh).requires_grad_(False)
        self.head = nn.Sequential(nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, 2))

    def forward(self, rgb, lidar, ego):
        return self.head(self.encoder(rgb, lidar, ego))


def save_policy(policy, path):
    torch.save(dict(kind=policy.kind, policy=policy.state_dict()), path)


@functools.lru_cache(maxsize=1)
def load_policy(name):
    """The network of "expert" or of a saved policy; None for "idm", which is part of the simulator."""
    if name == "idm":
        return None
    if name == "expert":
        return ExpertPolicy()
    saved = torch.load(name, map_location="cpu")
    if saved["kind"] == "expert":
        policy = ExpertPolicy(explore_std=1)  # the value is overwritten by the saved one
    else:
        policy = SensorPolicy() if saved["kind"] == "sensor" else EncoderPolicy(saved["kind"])
    policy.load_state_dict(saved["policy"])
    return policy.eval()


@torch.no_grad()
def choose_action(name, inputs, rng=None):
    """The action for one set of inputs (NumPy arrays). With a random generator, the expert adds its action noise."""
    output = load_policy(name)(*(torch.from_numpy(x)[None] for x in inputs))
    if rng is None:
        return (output[0] if isinstance(output, tuple) else output)[0].numpy()
    mean, log_std = (x[0].numpy() for x in output)
    return mean + np.exp(log_std) * rng.standard_normal(2)
