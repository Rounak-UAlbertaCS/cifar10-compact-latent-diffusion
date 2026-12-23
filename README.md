# Compact Latent Diffusion: CIFAR-10 Generation at 12× Compression

**Does better reconstruction give better generation? In this study, no.** A latent space that is *worse* at
reconstruction but *easier* to model, combined with autoguidance and a matched decoder, brought unconditional CIFAR-10
FID down from 11.19 to **4.89**. That is lower than the FID of the system's own reconstructions (6.78).

![Unselected samples from the final model](assets/samples.png)

*Samples from the final model. Each 32×32 image is decoded from only 256 numbers (a 4×8×8 latent),
12 times fewer than its 3,072 pixel values. No class labels are used.*

## Results at a glance

FID on 50,000 images against the CIFAR-10 training set (`pytorch-fid`). **gFID** scores generated images and **rFID**
scores reconstructions. Lower is better.

| Latent (4×8×8) | Decoder | rFID-50k | gFID-50k |
|---|---|---|---|
| Given | given, 9.8 MB | **1.36** | 23.69 |
| Given | fine-tuned for robustness, 9.8 MB | 4.26 | 11.19 |
| **Diffusion-friendly latent (this work)** | enlarged and aligned, 14.87 MB | 6.78 | **4.89** |

The two "given" rows use an average of several diffusion models. The final row uses one 75M-parameter model.

- **Stable:** 4.89, 4.90 and 4.92 over three independent sets of 50,000 samples.
- **Statistically clear on Inception features:** gFID − rFID = −1.89, 95% CI [−2.03, −1.77].
- **Not clear on DINOv2 features:** there, generation and reconstruction are tied. The gap depends on the metric.

## What is and is not in this repository

> The original 4×8×8 latent and its decoder were provided by my course supervisor and are **not included**. Neither
> are the weights trained from them. The 4.89 result therefore cannot be reproduced from this repository alone.

The code here is a **clean rewrite** of the method for readability. It passes the unit tests in `tests/`, but it has
**not yet been used to reproduce 4.89**; that number came from the original research scripts. A version with my own
autoencoder, which anyone can run end to end, is planned and will report its own score.

## How it works

```mermaid
flowchart LR
    A[Image + given latent] --> B[Re-encoder<br/>starts as identity]
    B --> C[Diffusion-friendly latent<br/>4x8x8]
    C --> D[75M diffusion model]
    D --> E[Autoguided sampling]
    E --> F[Generated latents]
    F --> G[Aligned decoder] --> H[32x32 image]
    F -. GAN + LPIPS fine-tuning .-> G
```

1. **Make the latent easier to model.** A small re-encoder adds a learned correction to the given latent, under three
   constraints: it should shrink consistently with the image, tolerate noise, and agree with image features.
2. **Train one unconditional diffusion model** (EDM, 75M parameters, 100k steps) on the new latent.
3. **Guide it with a weaker copy of itself.** Autoguidance uses the same run's 10k-step checkpoint, so no labels are needed.
4. **Align the decoder** with the latents that the diffusion model really produces, using a GAN and LPIPS loss.

Details are in [docs/METHOD.md](docs/METHOD.md).

## Why can generated images score better than reconstructions?

![Guidance ablation](assets/guidance_ablation.png)

- **Autoguidance is needed.** Without it, gFID is higher than rFID with both decoders tested.
- **Decoder alignment widens the gap,** from 5.42 to 4.89, but only together with guidance.
- **Outliers are not the cause.** Removing the worst 10% of reconstructions changes rFID only from 6.78 to 6.59.
- **There is no sign of copying.** Generated images are slightly farther from the training set than held-out real images are.
- **There is a cost.** Recall is lower than for reconstructions (0.68 against 0.74).

All tests, including what failed, are in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md). Raw numbers are in [`results/`](results).

## Repository layout

```
compact_latent/
  autoencoder.py         re-encoder, decoder loading and enlargement
  losses.py              equivariance, noise robustness, feature alignment, discriminator
  unet.py, edm.py        diffusion backbone; EDM loss, Heun sampler, autoguidance
  train_latent.py        step 1: diffusion-friendly latent
  train_diffusion.py     step 2: diffusion model
  finetune_decoder.py    step 3: decoder alignment
  sample.py, evaluate.py generation; gFID and rFID
docs/                    method and experiment log
results/                 reported numbers as CSV
assets/                  figures
tests/                   CPU tests on random data
```

## Usage

You need your own 4×8×8 latents of the CIFAR-10 training set and a matching decoder. The expected format is in
[docs/METHOD.md](docs/METHOD.md#input-format).

```bash
pip install -r requirements.txt
python -m pytest tests                       # no GPU or download needed

python -m compact_latent.train_latent     --latents given.pt --decoder my_decoder/ --out runs/latent
python -m compact_latent.train_diffusion  --latents runs/latent/latents.pt --out runs/diffusion

M="--model runs/diffusion/step_0100000.pt --guide runs/diffusion/step_0010000.pt --weight 1.25"
python -m compact_latent.sample $M --num 40000 --seed 1 --stop-sigma 0.15 --save-latents runs/generated.pt
python -m compact_latent.finetune_decoder --latents runs/latent/latents.pt --generated runs/generated.pt \
       --decoder my_decoder/ --checkpoint runs/latent/decoder.pt --out runs/decoder

python -m compact_latent.sample $M --num 50000 --decoder my_decoder/ --checkpoint runs/decoder/decoder.pt --out samples/
python -m compact_latent.evaluate --generated samples/ --latents runs/latent/latents.pt \
       --decoder my_decoder/ --checkpoint runs/decoder/decoder.pt
```

The original pipeline took about 1.5 days on one RTX A4000 (16 GB).

## Limitations

- One dataset, and one family of latents.
- Settings were chosen over many rounds using FID on the same training-set reference.
- LPIPS and the feature-alignment loss use VGG16, which was trained with ImageNet labels. No CIFAR-10 labels are used.
- The FID advantage over reconstruction does not hold on DINOv2 features.

## Author and acknowledgements

**Rounak Mazumder**, M.Sc. Computing Science, University of Alberta. Course project for MM 811.

- The starting latent and decoder were provided by the course supervisor.
- Claude (Anthropic) was used as an assistant to write and debug code, run experiments and draft documentation.

## References

- Karras et al., *Elucidating the Design Space of Diffusion-Based Generative Models* (EDM), 2022
- Karras et al., *Guiding a Diffusion Model with a Bad Version of Itself* (autoguidance), 2024
- Yao et al., *Reconstruction vs. Generation* (VA-VAE), CVPR 2025
- Skorokhodov et al., *Improving the Diffusability of Autoencoders*, 2025
- Sauer et al., *Projected GANs Converge Faster*, 2021
- Zhao et al., *Differentiable Augmentation for Data-Efficient GAN Training*, 2020
