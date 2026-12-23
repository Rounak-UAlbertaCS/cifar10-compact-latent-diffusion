"""Step 1: learn a diffusion-friendly latent of the same 4x8x8 size, jointly with an enlarged decoder.

python -m compact_latent.train_latent --latents given.pt --decoder my_decoder/ --out runs/latent
"""
import argparse
import os

import torch
import torch.nn.functional as F

from .autoencoder import ReEncoder, load_decoder, save_decoder
from .data import load_cifar10_train, load_latents
from .losses import FeatureAlignmentLoss, ReconstructionLoss, noise_robustness_loss, scale_equivariance_loss


def training_step(encoder, decoder, reconstruction, alignment, z0, image, strength=2.0, anchor=1.0):
    """Total loss. `strength` (lambda) trades reconstruction quality for ease of diffusion."""
    flip = torch.rand(len(z0), device=z0.device)[:, None, None, None] < 0.5
    image, z0 = torch.where(flip, image.flip(3), image), torch.where(flip, z0.flip(3), z0)
    z = encoder(z0, image)
    parts = {
        "reconstruction": reconstruction(decoder(z), image),
        "anchor": F.mse_loss(z, z0),
        "equivariance": scale_equivariance_loss(decoder, z, image),
        "robustness": noise_robustness_loss(decoder, z, image, reconstruction),
        "alignment": alignment(z, image),
    }
    total = parts["reconstruction"] + anchor * parts["anchor"] + strength * (
        parts["equivariance"] + parts["robustness"] + parts["alignment"])
    return total, parts


@torch.no_grad()
def encode_all(encoder, z0, images, batch_size=1000):
    return torch.cat([encoder(z0[i:i + batch_size], images[i:i + batch_size]).cpu() for i in range(0, len(z0), batch_size)])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--latents", required=True, help="given latents in tanh space, (50000, 4, 8, 8)")
    p.add_argument("--decoder", required=True, help="decoder folder (see autoencoder.py)")
    p.add_argument("--enlarge", nargs="*", default=[], metavar="LAYER:CHANNELS:COUNT", help="zero-initialised blocks to add")
    p.add_argument("--out", required=True)
    p.add_argument("--data", default="data")
    p.add_argument("--strength", type=float, default=2.0)
    p.add_argument("--anchor", type=float, default=1.0)
    p.add_argument("--steps", type=int, default=50000)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True)
    images, z0 = load_cifar10_train(a.data).to(device), load_latents(a.latents).to(device)
    plan = [tuple(int(v) for v in item.split(":")) for item in a.enlarge]
    encoder, decoder = ReEncoder().to(device), load_decoder(a.decoder, plan=plan).to(device)
    reconstruction, alignment = ReconstructionLoss(0.5).to(device), FeatureAlignmentLoss().to(device)
    optimizer = torch.optim.Adam([
        {"params": encoder.parameters(), "lr": 2e-4},
        {"params": alignment.project.parameters(), "lr": 2e-4},
        {"params": decoder.parameters(), "lr": 5e-5}])

    for step in range(1, a.steps + 1):
        i = torch.randint(0, len(z0), (a.batch_size,), device=device)
        loss, parts = training_step(encoder, decoder, reconstruction, alignment, z0[i], images[i], a.strength, a.anchor)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 1000 == 0:
            print(step, " ".join(f"{k}={v.item():.4f}" for k, v in parts.items()), flush=True)

    torch.save(encode_all(encoder.eval(), z0, images), os.path.join(a.out, "latents.pt"))
    torch.save(encoder.state_dict(), os.path.join(a.out, "reencoder.pt"))
    save_decoder(decoder, os.path.join(a.out, "decoder.pt"))


if __name__ == "__main__":
    main()
