"""World models: predict how the scene continues, given the actions, in a learned 256-d latent space.

Two models with the same encoder layers and dynamics, trained for different objectives:

- wm ("reconstruction"): the latent must contain everything needed to decode the camera image, lidar and ego state.
- jepa: no decoder. The latent must predict the embeddings of future frames. Those targets come from a moving average of
  the encoder, and a penalty on low variance keeps the encoder from mapping everything to a constant.

Both watch CONTEXT real frames, then predict the rest of a window from the recorded actions and their own predictions.

To test what a model has learned, its encoder is then frozen and a small action head is trained on it, from the same
frames and expert labels as the student trained from scratch. Score the resulting runs/frozen/MODEL.pt with
driving.evaluate.

    python -m driving.world_model wm
    python -m driving.world_model jepa
    python -m driving.world_model random        # control: an encoder with random weights
"""
import argparse
import copy
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from driving.cloning import clone_expert
from driving.data import Windows, default_device
from driving.env import EGO_DIM
from driving.policies import Encoder, EncoderPolicy, layer_norm, save_policy

Z_DIM, H_DIM = 256, 512  # latent and recurrent state
CONTEXT, HORIZON = 4, 12  # frames, 0.1 s each
BATCH = 32
LEARNING_RATE = 6e-4
LATENT_NOISE = 0.05  # added before decoding, so that the decoder tolerates imperfect predictions
TARGET_STD, COVARIANCE_WEIGHT = 0.5, 0.04  # jepa; every other loss term has weight 1
EMA = (0.99, 0.999)  # jepa: momentum of the target encoder at the start and end of training
LOG_EVERY = 500
HEAD_EPOCHS, HEAD_LEARNING_RATE = 6, 1e-3


def action_loss(prediction, label):
    return F.smooth_l1_loss(prediction, label, beta=0.1)


class Decoder(nn.Module):
    """z -> (rgb in [0, 1], lidar, ego)."""

    def __init__(self):
        super().__init__()
        self.rgb_fc = nn.Linear(Z_DIM, 128 * 6 * 6)
        self.rgb = nn.Sequential(
            nn.ConvTranspose2d(128, 128, 4, 2, 1), nn.SiLU(),
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.SiLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.SiLU(),
            nn.ConvTranspose2d(32, 3, 4, 2, 1),
        )  # yapf: disable
        self.lidar_fc = nn.Linear(Z_DIM, 128 * 2 * 16)
        self.lidar = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.SiLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.SiLU(),
            nn.ConvTranspose2d(32, 32, 4, 2, 1), nn.SiLU(),
            nn.ConvTranspose2d(32, 2, (3, 4), (1, 2), 1),
        )  # yapf: disable
        self.ego = nn.Sequential(nn.Linear(Z_DIM, 128), nn.SiLU(), nn.Linear(128, EGO_DIM))

    def forward(self, z):
        rgb = torch.sigmoid(self.rgb(F.silu(self.rgb_fc(z)).view(-1, 128, 6, 6)))
        return rgb, self.lidar(F.silu(self.lidar_fc(z)).view(-1, 128, 2, 16)), self.ego(z)


class WorldModel(nn.Module):
    """Latent dynamics, and a `plan` head that reads the expert's action from a latent."""

    def __init__(self):
        super().__init__()
        self.act_emb = nn.Sequential(nn.Linear(2, 64), nn.SiLU())
        self.gru = nn.GRUCell(Z_DIM + 64, H_DIM)
        self.delta = nn.Sequential(nn.Linear(H_DIM + Z_DIM, 512), nn.SiLU(), nn.Linear(512, Z_DIM))
        self.plan = nn.Sequential(nn.Linear(Z_DIM, 256), nn.SiLU(), nn.Linear(256, 2))

    def step(self, z, action, h):
        """(latent, action, recurrent state) -> the same one frame later."""
        h = self.gru(torch.cat([z, self.act_emb(action)], -1), h)
        return self.bound(z + self.delta(torch.cat([h, z], -1))), h

    def predict(self, z_real, actions, context):
        """Latents predicted for frames 1 to T: from the real latent for `context` steps, then from its own."""
        h = torch.zeros(len(z_real), H_DIM, device=z_real.device)
        z, predictions = None, []
        for t in range(actions.shape[1]):
            z, h = self.step(z_real[:, t] if t < context else z, actions[:, t], h)
            predictions.append(z)
        return torch.stack(predictions, 1)


def encode(encoder, batch):
    """Embed every frame of a (B, T) window."""
    return encoder(*(batch[k].flatten(0, 1) for k in ("rgb", "lidar", "ego"))).view(*batch["ego"].shape[:2], Z_DIM)


class Reconstruction(WorldModel):

    def __init__(self):
        super().__init__()
        self.enc = Encoder(torch.tanh)
        self.dec = Decoder()

    def bound(self, z):
        return z.clamp(-1, 1)

    def losses(self, batch):
        targets = [batch["rgb"].float() / 255, batch["lidar"], batch["ego"]]

        def decoding_loss(z, start):
            """Squared error of camera, lidar and ego state decoded from the latents of frames start, start + 1, ..."""
            return sum(F.mse_loss(x, y[:, start:].flatten(0, 1)) for x, y in zip(self.dec(z.flatten(0, 1)), targets))

        z = encode(self.enc, batch)
        z_pred = self.predict(z, batch["action"][:, :-1], CONTEXT)[:, CONTEXT - 1:]
        return dict(
            decode=decoding_loss(z + LATENT_NOISE * torch.randn_like(z) if self.training else z, 0),
            decode_future=decoding_loss(z_pred, CONTEXT),
            future_latent=F.mse_loss(z_pred, z[:, CONTEXT:].detach()),
            action=action_loss(self.plan(z), batch["label"]),
            future_action=action_loss(self.plan(z_pred), batch["label"][:, CONTEXT:]),
        )


class JEPA(WorldModel):
    bound = staticmethod(layer_norm)

    def __init__(self):
        super().__init__()
        self.enc = Encoder(layer_norm)
        self.target_enc = copy.deepcopy(self.enc).requires_grad_(False)

    def losses(self, batch):
        z = encode(self.enc, batch)
        with torch.no_grad():
            target = encode(self.target_enc, batch)
        actions = batch["action"][:, :-1]
        one_step = self.predict(z, actions, context=z.shape[1])
        z_pred = self.predict(z, actions, CONTEXT)[:, CONTEXT - 1:]

        # VICReg: every dimension must vary, and no two dimensions may carry the same information.
        flat = z.flatten(0, 1) - z.flatten(0, 1).mean(0)
        covariance = flat.T @ flat / (len(flat) - 1)
        return dict(
            next_latent=F.mse_loss(one_step, target[:, 1:]),
            future_latent=F.mse_loss(z_pred, target[:, CONTEXT:]),
            variance=F.relu(TARGET_STD - (covariance.diag() + 1e-4).sqrt()).mean(),
            covariance=COVARIANCE_WEIGHT * (covariance - covariance.diag().diag()).square().sum() / Z_DIM,
            # The action head only reads the latent: its gradient does not reach the encoder.
            action=action_loss(self.plan(target), batch["label"]),
            future_action=action_loss(self.plan(z_pred.detach()), batch["label"][:, CONTEXT:]),
        )

    @torch.no_grad()
    def update_target(self, momentum):
        """Move the target encoder a little towards the encoder."""
        for target, online in zip(self.target_enc.parameters(), self.enc.parameters()):
            target.lerp_(online, 1 - momentum)


def train(model, data, steps):
    """Train a world model on random windows, with warm-up, cosine decay and gradient clipping."""
    rng = np.random.default_rng(0)
    model.to(data.device)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=LEARNING_RATE, weight_decay=1e-4)
    cosine = lambda step: 0.5 * (1 + math.cos(math.pi * step / steps))  # 1 -> 0 over training
    warm_up = max(1, steps // 20)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda i: min(1, (i + 1) / warm_up) * cosine(i))
    start = time.time()
    for step in range(1, steps + 1):
        loss = sum(model.train().losses(data.batch(rng.choice(data.train, BATCH))).values())
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        optimizer.step()
        schedule.step()
        if isinstance(model, JEPA):
            model.update_target(EMA[1] - (EMA[1] - EMA[0]) * cosine(step))
        if step % LOG_EVERY == 0 or step == steps:
            with torch.no_grad():
                terms = model.eval().losses(data.batch(rng.choice(data.held_out, BATCH)))
            values = " ".join(f"{k} {v:.4f}" for k, v in terms.items())
            print(f"step {step} | {time.time() - start:.0f}s | held out: {values}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", choices=["wm", "jepa", "random"])
    parser.add_argument("--data", default="runs/dagger/v3", help="a DAgger run")
    parser.add_argument("--steps", type=int, default=20000)
    args = parser.parse_args()
    os.makedirs("runs/world_model", exist_ok=True)
    os.makedirs("runs/frozen", exist_ok=True)
    np.random.seed(0)
    torch.manual_seed(0)
    model = JEPA() if args.model == "jepa" else Reconstruction()
    if args.model != "random":
        train(model, Windows(args.data, CONTEXT + HORIZON, default_device()), args.steps)
        torch.save(model.state_dict(), f"runs/world_model/{args.model}.pt")

    policy = EncoderPolicy(args.model)
    policy.encoder.load_state_dict((model.target_enc if args.model == "jepa" else model.enc).state_dict())
    clone_expert(policy, Windows(args.data, device=default_device()), HEAD_EPOCHS, HEAD_LEARNING_RATE)
    save_policy(policy, f"runs/frozen/{args.model}.pt")


if __name__ == "__main__":
    main()
