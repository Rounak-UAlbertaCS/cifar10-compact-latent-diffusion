"""Step 3: align the decoder with generated latents.

The decoder normally only sees latents of real images, but at sampling time it receives latents made by
the diffusion model. Here a GAN loss on decoded generated latents closes that gap, while a
reconstruction loss on real latents keeps the decoder faithful.

python -m compact_latent.finetune_decoder --latents runs/latent/latents.pt --generated runs/gen/latents.pt \
    --decoder my_decoder/ --checkpoint runs/latent/decoder.pt --out runs/decoder
"""
import argparse
import os

import torch

from .autoencoder import load_decoder, save_decoder
from .data import EMA, load_cifar10_train, load_latents
from .losses import ProjectedDiscriminator, ReconstructionLoss, diff_augment


def alignment_step(decoder, discriminator, opt_dec, opt_disc, reconstruction, images, z_real, z_fake, real_images, adv=0.3):
    """One discriminator update, then one decoder update. Returns both losses."""
    restored = decoder(z_real)
    half = len(z_fake) // 2                                     # fakes: half generated, half reconstructed
    fake = torch.cat([decoder(z_fake[:half]), restored[:half]])

    d_loss = (torch.relu(1 - discriminator(diff_augment(real_images))).mean()
              + torch.relu(1 + discriminator(diff_augment(fake.detach()))).mean())
    opt_disc.zero_grad(set_to_none=True)
    d_loss.backward()
    opt_disc.step()

    g_loss = reconstruction(restored, images) - adv * discriminator(diff_augment(fake)).mean()
    opt_dec.zero_grad(set_to_none=True)
    g_loss.backward()
    opt_dec.step()
    return d_loss.item(), g_loss.item()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--latents", required=True, help="latents of the training images")
    p.add_argument("--generated", required=True, help="latents written by compact_latent.sample --save-latents")
    p.add_argument("--decoder", required=True)
    p.add_argument("--checkpoint", help="decoder.pt from an earlier step")
    p.add_argument("--out", required=True)
    p.add_argument("--data", default="data")
    p.add_argument("--steps", type=int, default=10000)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--adv", type=float, default=0.3)
    p.add_argument("--lpips", type=float, default=0.25)
    p.add_argument("--ema", type=float, default=0.999)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True)
    images = load_cifar10_train(a.data).to(device)
    z, gen = load_latents(a.latents).to(device), load_latents(a.generated).to(device)
    decoder = load_decoder(a.decoder, a.checkpoint).to(device).train()
    discriminator, reconstruction = ProjectedDiscriminator().to(device), ReconstructionLoss(a.lpips).to(device)
    opt_dec = torch.optim.Adam(decoder.parameters(), lr=a.lr, betas=(0.5, 0.9))
    opt_disc = torch.optim.Adam(discriminator.heads.parameters(), lr=2e-4, betas=(0.5, 0.9))
    ema = EMA(decoder, a.ema)

    def pick(n):
        return torch.randint(0, n, (a.batch_size,), device=device)

    for step in range(1, a.steps + 1):
        i = pick(len(z))
        d_loss, g_loss = alignment_step(decoder, discriminator, opt_dec, opt_disc, reconstruction,
                                        images[i], z[i], gen[pick(len(gen))], images[pick(len(images))], a.adv)
        ema.update(decoder)
        if step % 1000 == 0:
            print(f"step {step} discriminator {d_loss:.4f} decoder {g_loss:.4f}", flush=True)
    ema.model.plan = decoder.plan
    save_decoder(ema.model, os.path.join(a.out, "decoder.pt"))


if __name__ == "__main__":
    main()
