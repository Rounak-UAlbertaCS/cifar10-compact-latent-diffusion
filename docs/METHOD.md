# Method

## Constraints

- The latent stays at 4×8×8, which is 256 values per image (12 times fewer than the 3,072 pixel values).
- The decoder file stays under 15 MB.
- Generation is unconditional: no class labels and no classifier-free guidance.

## Input format

| Input | Format |
|---|---|
| Latents | `torch.save` of a tensor `(50000, 4, 8, 8)` in tanh space, within [−1, 1]. Row *i* belongs to CIFAR-10 training image *i* |
| Decoder folder | `decoder.py` with `build_decoder()` returning an `nn.Sequential` from `(B, 4, 8, 8)` to `(B, 3, 32, 32)`, plus an optional `weights.pt` |

The decoder must be fully convolutional, because one loss also decodes 4×4 latents.

## Step 1: diffusion-friendly latent

The re-encoder `r` corrects the given latent `z0` using the image `x`:

```
z' = tanh(atanh(z0) + r(z0, x))
```

Its last layer starts at zero, so training begins exactly at the given latent. It is trained together with the decoder:

```
L = reconstruction + anchor + λ (equivariance + robustness + alignment),   λ = 2
```

| Term | Meaning |
|---|---|
| reconstruction | MSE + 0.5 · LPIPS |
| anchor | mean squared distance between `z'` and `z0` |
| equivariance | a 2× downsampled latent should decode to a 2× downsampled image |
| robustness | a latent with noise of up to 0.08 should still decode to the image |
| alignment | VF loss of VA-VAE against frozen VGG16 `conv3_3` features |

The decoder was enlarged with five zero-initialised residual blocks (`--enlarge`), to 3.71M parameters and 14.87 MB.
Training ran for 50k steps at batch size 128.

## Step 2: diffusion model

| Setting | Value |
|---|---|
| Framework | EDM preconditioning and loss, `sigma_data` 0.5; latents rescaled to that standard deviation |
| Network | UNet, 75M parameters, 128 base channels, multipliers (2, 2), 8 blocks, attention at 8×8 and 4×4 |
| Training | 100k steps, batch 256, learning rate 2e-4, 5k warm-up, cosine decay from step 60k, dropout 0.13, EMA |

These describe the original run. The UNet in this repository is a new implementation with the same configuration, so
its exact parameter count can differ.

## Step 3: sampling

Autoguidance moves the prediction away from a weaker model:

```
D(x) + w (D(x) − D_guide(x)),   w = 1.25
```

`D_guide` is the 10k-step checkpoint of the same run. In papers that write `D_guide + w' (D − D_guide)`, this is
`w' = 2.25`. Sampling uses 64 Heun steps and stops at σ = 0.10, returning the denoised estimate there.

## Step 4: decoder alignment

A decoder trained only on real latents has never seen the small errors in generated ones. It is fine-tuned with:

- reconstruction on real latents: MSE + 0.25 · LPIPS;
- a hinge GAN loss (weight 0.3) on a batch that is half generated and half reconstructed images;
- a projected discriminator on frozen VGG16 features, with translation and cutout augmentation;
- an exponential moving average of the weights (0.999).

The original run used several rounds: 5k, 40k and 40k steps on latents from a preliminary model, then 10k steps on
latents from the final guided sampler. `finetune_decoder.py` runs one round and can be repeated.

## Evaluation protocol

- **gFID-50k:** 50,000 generated images against the 50,000 CIFAR-10 training images.
- **rFID-50k:** 50,000 reconstructed training images against the same training images.
- Both use `pytorch-fid` with 2,048-dimensional Inception features, so they can be compared directly.
- rFID is always reported next to gFID.
