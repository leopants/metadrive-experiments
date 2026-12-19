"""Recorded drives on disk: DAgger writes them; students and world models train on them.

A run directory holds round_0, round_1, ...; each round has one array per entry of ARRAYS, with the frames of all its
episodes one after the other, plus ep_start.npy: for every frame, the index at which its episode starts.
"""
import glob
import os

import numpy as np
import torch

from driving.env import EGO_DIM, LIDAR_SHAPE, RGB_SHAPE

ARRAYS = {
    "rgb": (RGB_SHAPE, np.uint8),
    "lidar": (LIDAR_SHAPE, np.float16),
    "ego": ((EGO_DIM, ), np.float32),
    "action": ((2, ), np.float32),  # what the car did
    "label": ((2, ), np.float32),  # what the expert would have done
}
HOLD_OUT_EVERY = 25  # every 25th episode is kept out of world-model training


def default_device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def merge_episodes(round_dir):
    """Merge a round's ep_*.npz files (one per episode) into memory-mappable arrays; returns the number of frames."""
    files = sorted(glob.glob(f"{round_dir}/ep_*.npz"))
    lengths = [len(np.load(f)["label"]) for f in files]
    starts = np.cumsum([0] + lengths).tolist()  # Python integers: NumPy ones make an unreadable .npy header
    np.save(f"{round_dir}/ep_start.npy", np.repeat(starts[:-1], lengths))
    merged = {
        k: np.lib.format.open_memmap(f"{round_dir}/{k}.npy", "w+", dtype, (starts[-1], *shape))
        for k, (shape, dtype) in ARRAYS.items()
    }
    for file, start, length in zip(files, starts, lengths):
        episode = np.load(file)
        for k, array in merged.items():
            array[start:start + length] = episode[k]
    for array in merged.values():
        array.flush()
    for file in files:
        os.remove(file)
    return starts[-1]


class Windows:
    """Every window of T consecutive frames that stays within one episode, over all rounds of a run."""

    def __init__(self, run_dir, T=1, device="cpu"):
        self.T, self.device = T, device
        self.rounds, index, episode = [], [], []
        while os.path.exists(f"{run_dir}/round_{len(self.rounds)}/ep_start.npy"):
            r = len(self.rounds)
            self.rounds.append({k: np.load(f"{run_dir}/round_{r}/{k}.npy", mmap_mode="r") for k in ARRAYS})
            ep_start = np.load(f"{run_dir}/round_{r}/ep_start.npy")
            first = np.arange(len(ep_start) - T + 1)
            first = first[ep_start[first] == ep_start[first + T - 1]]
            index.append(np.stack([np.full(len(first), r), first], 1))
            episodes_so_far = episode[-1].max() + 1 if episode else 0
            episode.append(np.unique(ep_start, return_inverse=True)[1][first] + episodes_so_far)
        if not self.rounds:
            raise FileNotFoundError(f"no recorded drives in {run_dir!r}")
        self.index = np.concatenate(index)  # (round, first frame) of every window
        held_out = np.concatenate(episode) % HOLD_OUT_EVERY == 0
        self.train, self.held_out = np.flatnonzero(~held_out), np.flatnonzero(held_out)

    def __len__(self):
        return len(self.index)

    def batch(self, windows):
        """The given windows as {array name: tensor (B, T, ...)}."""
        out = {}
        for k in ARRAYS:
            x = np.stack([self.rounds[r][k][i:i + self.T] for r, i in self.index[np.sort(windows)]])
            out[k] = torch.from_numpy(x if k == "rgb" else x.astype(np.float32)).to(self.device)
        return out
