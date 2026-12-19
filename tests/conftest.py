import numpy as np
import pytest

from driving.data import ARRAYS, merge_episodes


@pytest.fixture(scope="session")
def run_dir(tmp_path_factory):
    """A recorded run of two rounds with 30 short episodes each. ego[0] is the episode number and ego[1] the step."""
    path = tmp_path_factory.mktemp("run")
    rng = np.random.default_rng(0)
    for r in range(2):
        (path / f"round_{r}").mkdir()
        for i in range(30):
            length = [12, 3, 9][i % 3]
            episode = {
                k: rng.integers(0, 255,
                                (length, *shape)).astype(dtype) if k == "rgb" else rng.random((length,
                                                                                               *shape)).astype(dtype)
                for k, (shape, dtype) in ARRAYS.items()
            }
            episode["ego"][:, 0], episode["ego"][:, 1] = 30 * r + i, np.arange(length)
            np.savez(path / f"round_{r}" / f"ep_{i:05d}.npz", **episode)
        merge_episodes(path / f"round_{r}")
    return str(path)
