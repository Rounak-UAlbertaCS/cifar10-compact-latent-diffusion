"""CIFAR-10 images, latent files and small training helpers."""
import copy
import math
import os

import numpy as np
import torch


def load_cifar10_train(root="data"):
    """All 50,000 training images as float tensors in [-1, 1], in dataset order. Labels are not read."""
    from torchvision.datasets import CIFAR10
    images = CIFAR10(root, train=True, download=True).data
    return torch.from_numpy(images).permute(0, 3, 1, 2).float() / 127.5 - 1


def load_latents(path):
    """Latents in tanh space, shape (N, 4, 8, 8). Row i must belong to training image i."""
    z = torch.load(path, map_location="cpu", weights_only=True).float()
    if z.shape[1:] != (4, 8, 8):
        raise ValueError(f"expected latents of shape (N, 4, 8, 8), got {tuple(z.shape)}")
    if z.abs().max() > 1:
        raise ValueError("latents must be in tanh space, within [-1, 1]")
    return z


def to_uint8(x):
    return ((x.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)


def save_pngs(images, folder, start=0):
    from PIL import Image
    os.makedirs(folder, exist_ok=True)
    for i, image in enumerate(to_uint8(images).cpu().permute(0, 2, 3, 1).numpy()):
        Image.fromarray(np.ascontiguousarray(image)).save(os.path.join(folder, f"{start + i:06d}.png"))


class EMA:
    """Exponential moving average of a model's weights."""

    def __init__(self, model, decay):
        self.model, self.decay = copy.deepcopy(model).eval().requires_grad_(False), decay

    @torch.no_grad()
    def update(self, model):
        for averaged, current in zip(self.model.parameters(), model.parameters()):
            averaged.lerp_(current, 1 - self.decay)


def cosine_lr(step, total, base, warmup, decay_start, floor=1e-6):
    """Linear warm-up, constant, then cosine decay from `decay_start` to `floor`."""
    if step < warmup:
        return base * step / warmup
    if step < decay_start:
        return base
    progress = (step - decay_start) / max(total - decay_start, 1)
    return floor + 0.5 * (base - floor) * (1 + math.cos(math.pi * min(progress, 1)))
