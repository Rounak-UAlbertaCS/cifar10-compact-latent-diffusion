"""Compute gFID and rFID with the same protocol: 50,000 images against the CIFAR-10 training set.

python -m compact_latent.evaluate --generated samples/ --latents runs/latent/latents.pt \
    --decoder my_decoder/ --checkpoint runs/decoder/decoder.pt
"""
import argparse
import os
import tempfile

import torch

from .autoencoder import load_decoder
from .data import load_cifar10_train, load_latents, save_pngs


def fid(folder_a, folder_b, device):
    from pytorch_fid.fid_score import calculate_fid_given_paths
    return calculate_fid_given_paths([folder_a, folder_b], 100, device, 2048)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--generated", required=True, help="folder of generated PNG images")
    p.add_argument("--latents", required=True)
    p.add_argument("--decoder", required=True)
    p.add_argument("--checkpoint")
    p.add_argument("--data", default="data")
    a = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    count = sum(name.endswith(".png") for name in os.listdir(a.generated))
    if count != 50000:
        print(f"warning: {count} generated images; FID is only comparable at 50,000")
    with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
        real, restored = os.path.join(tmp, "real"), os.path.join(tmp, "restored")
        save_pngs(load_cifar10_train(a.data), real)
        decoder, z = load_decoder(a.decoder, a.checkpoint).to(device).eval(), load_latents(a.latents)
        for i in range(0, len(z), 500):
            save_pngs(decoder(z[i:i + 500].to(device)), restored, i)
        print(f"gFID {fid(a.generated, real, device):.3f}")
        print(f"rFID {fid(restored, real, device):.3f}")


if __name__ == "__main__":
    main()
