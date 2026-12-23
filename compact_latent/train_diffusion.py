"""Step 2: train the unconditional diffusion model on the latents.

python -m compact_latent.train_diffusion --latents runs/latent/latents.pt --out runs/diffusion

Snapshots are saved every 10k steps. The 10k snapshot is later used as the autoguidance guide.
"""
import argparse
import os

import torch

from .data import EMA, cosine_lr, load_latents
from .edm import SIGMA_DATA, Denoiser, edm_loss


def save_checkpoint(path, model, scale):
    torch.save({"state": model.state_dict(), "config": model.config, "scale": scale}, path)


def load_checkpoint(path, device="cpu"):
    """Return (denoiser, scale). Divide generated latents by `scale` to return to tanh space."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = Denoiser(**ck["config"])
    model.load_state_dict(ck["state"])
    return model.to(device).eval().requires_grad_(False), ck["scale"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--latents", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, default=100000)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--warmup", type=int, default=5000)
    p.add_argument("--decay-start", type=int, default=60000)
    p.add_argument("--snapshot-every", type=int, default=10000)
    p.add_argument("--channels", type=int, default=128)
    p.add_argument("--num-blocks", type=int, default=8)
    p.add_argument("--dropout", type=float, default=0.13)
    p.add_argument("--ema", type=float, default=0.9999)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True)
    z = load_latents(a.latents).to(device)
    scale = SIGMA_DATA / z.std().item()                         # EDM assumes data with standard deviation 0.5
    z = z * scale
    model = Denoiser(channels=a.channels, num_blocks=a.num_blocks, dropout=a.dropout).to(device).train()
    print(f"parameters: {sum(q.numel() for q in model.parameters()) / 1e6:.1f}M, latent scale {scale:.4f}")
    ema, optimizer, running = EMA(model, a.ema), torch.optim.Adam(model.parameters(), lr=a.lr), 0.0

    for step in range(1, a.steps + 1):
        for group in optimizer.param_groups:
            group["lr"] = cosine_lr(step, a.steps, a.lr, a.warmup, a.decay_start)
        loss = edm_loss(model, z[torch.randint(0, len(z), (a.batch_size,), device=device)])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        ema.update(model)
        running += loss.item()
        if step % 1000 == 0:
            print(f"step {step} loss {running / 1000:.4f}", flush=True)
            running = 0.0
        if step % a.snapshot_every == 0 or step == a.steps:
            save_checkpoint(os.path.join(a.out, f"step_{step:07d}.pt"), ema.model, scale)


if __name__ == "__main__":
    main()
