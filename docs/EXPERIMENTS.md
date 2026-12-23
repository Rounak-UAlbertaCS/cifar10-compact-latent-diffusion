# Experiment log

All numbers come from the original research runs. FID-50k values are measured against the CIFAR-10 training set. FID-10k
values are used only for comparing settings and are always higher than FID-50k.

## 1. Diffusion-friendly latents: worse rFID, better gFID

![Latent trade-off](../assets/latent_tradeoff.png)

Each latent got a robust decoder and the same 75M model trained for 40k steps. As the strength λ of the
ease-of-diffusion losses rises, reconstruction gets worse and generation gets better. The chosen latent, B20, has
rFID-50k 9.40 and gFID-10k 13.98 at this stage, before the final decoder rounds and guidance.

## 2. Is gFID below rFID a real effect?

| Metric | Generated | Reconstructed |
|---|---|---|
| FID, `pytorch-fid` | **4.89** | 6.78 |
| FID, `clean-fid` | **7.42** | 10.42 |
| KID × 1000 (100 subsets of 1,000) | **1.41 ± 0.04** | 3.73 ± 0.07 |
| Inception Score (real images: 11.54) | **9.71** | 9.35 |
| FD-DINOv2, first run | 561.3 | 565.0 |
| FD-DINOv2, second run | 563.9 | 565.0 |

- **Seeds:** gFID 4.891, 4.903 and 4.919.
- **Bootstrap over 200 resamples:** difference −1.89, 95% CI [−2.03, −1.77]; no resample reversed the order.
- **DINOv2:** the 95% intervals include zero ([−8.88, 0.67] and [−5.26, 2.85]), so the two are tied. The advantage is
  specific to Inception features.

## 3. What causes it?

| Decoder | rFID-50k | gFID, no guidance | gFID, autoguidance |
|---|---|---|---|
| Before final alignment | 7.51 | 9.07 | 5.42 |
| Control: GAN sees real latents only | **5.66** | not run | 5.10 |
| Final, aligned | 6.78 | 11.41 | **4.89** |

- With guidance, gFID is below rFID for all three decoders. Without it, gFID is above rFID for both decoders tested.
- Alignment to generated latents helps only when sampling is also guided.
- In a 10k-sample sweep, gFID drops below rFID at a guidance weight of about 0.68 and is lowest around 1.25 to 1.5
  ([`results/guidance_weight_sweep.csv`](../results/guidance_weight_sweep.csv)).

**Redrawing real images.** Noise was added to real latents, which were then denoised with guidance. More noise means more
of the image is generated, and FID moves steadily from the rFID to the gFID.

| Added noise σ | FID-50k | PSNR to original (dB) |
|---|---|---|
| none (reconstruction) | 6.78 | 23.6 |
| 0.2 | 6.16 | 20.9 |
| 0.5 | 5.36 | 17.3 |
| 1.0 | 4.96 | 13.9 |
| full generation | 4.89 | – |

**Blur.** Reconstructions have 94% of the high-frequency power of real images; generated images have 103%.

## 4. Quality and diversity

| | Precision | Recall | Density | Coverage |
|---|---|---|---|---|
| Reconstructed | 0.740 | **0.735** | 0.833 | 0.879 |
| Generated | **0.766** | 0.677 | **0.985** | **0.898** |

10,000 images against 10,000 real images, k = 5.

- **Copying:** the median distance to the nearest training image is 12.64 for generated images and 12.00 for held-out real ones.
- **Diversity:** the Vendi score is 17.8 for generated images and 19.3 for real ones, so some variety is lost.

## 5. What did not help

| Idea | Outcome |
|---|---|
| Larger 170M model on the diffusion-friendly latent | Overfitted the 50,000 latents; gFID 6.00, against 5.41 for the 75M model with the same decoder |
| Distillation to 1 or 4 steps | Clearly worse (best 35.7, FID-10k) |
| Guidance only at some noise levels | Worse than guiding at every step (34.6 to 36.5, against 32.9) |
| Training on horizontally flipped latents | Worse; stopped early (about 40, against 32 to 33) |
| Adversarial fine-tuning of the diffusion model | Slightly worse |
| U-REPA feature alignment | No gain |

Except for the first row, these were tested on the original given latent, before the easier one was built.
