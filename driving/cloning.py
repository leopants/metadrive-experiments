"""Behaviour cloning: how every student is trained."""
import time

import numpy as np
import torch
import torch.nn.functional as F

BATCH = 256


def clone_expert(policy, data, epochs, lr):
    """Regress the expert's action on every recorded frame. Frozen parameters stay as they are."""
    policy.to(data.device).train()
    optimizer = torch.optim.Adam([p for p in policy.parameters() if p.requires_grad], lr=lr)
    frames = np.random.permutation(len(data))
    n_val = min(4096, len(data) // 20)
    val, train = frames[:n_val], frames[n_val:]
    steps = len(train) // BATCH
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs * steps)

    def loss_on(frames):
        batch = {k: v[:, 0] for k, v in data.batch(frames).items()}
        return F.smooth_l1_loss(policy(batch["rgb"], batch["lidar"], batch["ego"]), batch["label"], beta=0.1)

    for epoch in range(1, epochs + 1):
        start, total = time.time(), 0.0
        np.random.shuffle(train)
        for i in range(steps):
            loss = loss_on(train[i * BATCH:(i + 1) * BATCH])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
            total += loss.item()
        with torch.no_grad():
            val_loss = np.mean([loss_on(val[i:i + 1024]).item() for i in range(0, n_val, 1024)])
        print(
            f"  epoch {epoch} | train {total / steps:.4f} | val {val_loss:.4f} | {time.time() - start:.0f}s",
            flush=True
        )
    return policy.cpu().eval()
