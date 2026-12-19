"""Training windows, what both world models must do, and students built on a frozen encoder."""
import pytest
import torch

from driving.cloning import clone_expert
from driving.data import HOLD_OUT_EVERY, Windows
from driving.policies import EncoderPolicy, load_policy, save_policy
from driving.world_model import CONTEXT, JEPA, Z_DIM, Reconstruction, encode


@pytest.fixture(params=[Reconstruction, JEPA])
def model(request):
    torch.manual_seed(0)
    return request.param()


def test_windows_stay_in_one_episode_and_held_out_episodes_stay_out(run_dir):
    data = Windows(run_dir, T=3)
    episodes = {}
    for split in ("train", "held_out"):
        ego = data.batch(getattr(data, split))["ego"]
        assert (ego[:, :, 0] == ego[:, :1, 0]).all()
        assert (ego[:, 1:, 1] - ego[:, :-1, 1] == 1).all()
        episodes[split] = set(ego[:, 0, 0].tolist())
    assert episodes["held_out"] == {0, 25, 50} and HOLD_OUT_EVERY == 25
    assert not episodes["train"] & episodes["held_out"]


def test_missing_recordings_are_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        Windows(str(tmp_path))


def test_predictions_use_the_actions_but_not_the_future(model, run_dir):
    batch = Windows(run_dir, T=8).batch([0, 1])
    with torch.no_grad():
        z = encode(model.enc, batch)
        actions = batch["action"][:, :-1]
        expected = model.predict(z, actions, CONTEXT)
        assert expected.shape == (2, 7, Z_DIM)
        other_future = torch.cat([z[:, :CONTEXT], torch.zeros_like(z[:, CONTEXT:])], 1)
        assert torch.equal(model.predict(other_future, actions, CONTEXT), expected)
        assert not torch.allclose(model.predict(z, -actions, CONTEXT), expected)


def test_training_reaches_every_parameter_except_the_target_encoder(model, run_dir):
    sum(model.losses(Windows(run_dir, T=8).batch([0, 1])).values()).backward()
    for name, p in model.named_parameters():
        assert (p.grad is None) == name.startswith("target_enc."), name


def test_the_target_encoder_is_a_moving_average():
    model = JEPA()
    before = model.target_enc.out.weight.clone()
    with torch.no_grad():
        model.enc.out.weight.add_(1)
    model.update_target(0.9)
    torch.testing.assert_close(model.target_enc.out.weight, before + 0.1)


def test_a_frozen_encoder_stays_frozen_and_the_student_can_be_reloaded(run_dir, tmp_path):
    policy = EncoderPolicy("jepa")
    before = {k: v.clone() for k, v in policy.state_dict().items()}
    data = Windows(run_dir)
    clone_expert(policy, data, epochs=1, lr=1e-2)
    for k, v in policy.state_dict().items():
        assert torch.equal(v, before[k]) == k.startswith("encoder."), k

    save_policy(policy, tmp_path / "student.pt")
    frames = [v[:, 0] for k, v in data.batch([0, 1]).items() if k in ("rgb", "lidar", "ego")]
    torch.testing.assert_close(load_policy(tmp_path / "student.pt")(*frames), policy(*frames))
