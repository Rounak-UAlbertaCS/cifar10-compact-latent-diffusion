"""Generate latents and images with autoguidance.

python -m compact_latent.sample --model runs/diffusion/step_0100000.pt --guide runs/diffusion/step_0010000.pt \
    --decoder my_decoder/ --checkpoint runs/decoder/decoder.pt --num 50000 --out samples/
"""
import argparse

import torch

from .autoencoder import load_decoder
from .data import save_pngs
from .edm import autoguided, heun_sample
from .train_diffusion import load_checkpoint


@torch.no_grad()
def generate(model, scale, num, guide=None, weight=0.0, steps=64, stop_sigma=0.10, batch_size=500, seed=0, device="cpu"):
    """Yield batches of generated latents in tanh space."""
    generator, denoise = torch.Generator().manual_seed(seed), autoguided(model, guide, weight)
    for start in range(0, num, batch_size):
        noise = torch.randn(min(batch_size, num - start), 4, 8, 8, generator=generator).to(device)
        yield (heun_sample(denoise, noise, steps, stop_sigma) / scale).clamp(-1, 1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--guide", help="earlier checkpoint of the same run")
    p.add_argument("--weight", type=float, default=1.25)
    p.add_argument("--steps", type=int, default=64)
    p.add_argument("--stop-sigma", type=float, default=0.10)
    p.add_argument("--num", type=int, default=50000)
    p.add_argument("--batch-size", type=int, default=500)
    p.add_argument("--seed", type=int, default=20)
    p.add_argument("--decoder", help="decoder folder; needed to write images")
    p.add_argument("--checkpoint", help="decoder.pt written by this package")
    p.add_argument("--out", help="folder for PNG images")
    p.add_argument("--save-latents", help="file for the generated latents")
    a = p.parse_args()
    if a.out and not a.decoder:
        p.error("--out needs --decoder")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, scale = load_checkpoint(a.model, device)
    guide = load_checkpoint(a.guide, device)[0] if a.guide else None
    decoder = load_decoder(a.decoder, a.checkpoint).to(device).eval() if a.out else None
    kept, done = [], 0
    for z in generate(model, scale, a.num, guide, a.weight, a.steps, a.stop_sigma, a.batch_size, a.seed, device):
        if a.save_latents:
            kept.append(z.cpu())
        if decoder is not None:
            with torch.no_grad():
                save_pngs(decoder(z), a.out, done)
        done += len(z)
    if a.save_latents:
        torch.save(torch.cat(kept), a.save_latents)
    print(f"generated {done} samples")


if __name__ == "__main__":
    main()
