"""Re-encoder that makes a given latent easier to model, and utilities to load and enlarge a decoder.

Decoder folder format (you supply this; see docs/METHOD.md):
    <folder>/decoder.py   defines build_decoder() -> nn.Sequential mapping (B, 4, 8, 8) to (B, 3, 32, 32)
    <folder>/weights.pt   state dict for that module (optional)
"""
import importlib.util
import os

import torch
import torch.nn as nn


class ConvResBlock(nn.Module):
    def __init__(self, channels, groups=8):
        super().__init__()
        self.body = nn.Sequential(
            nn.GroupNorm(groups, channels), nn.SiLU(), nn.Conv2d(channels, channels, 3, padding=1),
            nn.GroupNorm(groups, channels), nn.SiLU(), nn.Conv2d(channels, channels, 3, padding=1))

    def forward(self, x):
        return x + self.body(x)


class ReEncoder(nn.Module):
    """z' = tanh(atanh(z0) + r(z0, x)).

    The residual r starts at zero, so training begins exactly at the given latent z0.
    """

    def __init__(self, latent_channels=4, width=128):
        super().__init__()
        self.image_stem = nn.Sequential(                       # 32x32 image -> 8x8 features
            nn.Conv2d(3, 64, 3, padding=1), nn.SiLU(), nn.Conv2d(64, 128, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(128, width - latent_channels, 4, 2, 1))
        self.body = nn.Sequential(*[ConvResBlock(width) for _ in range(3)], nn.GroupNorm(8, width), nn.SiLU())
        self.out = nn.Conv2d(width, latent_channels, 3, padding=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, z0, image):
        a = torch.atanh(z0.clamp(-0.999, 0.999))
        return torch.tanh(a + self.out(self.body(torch.cat([self.image_stem(image), a], dim=1))))


def enlarge_decoder(decoder, plan):
    """Insert zero-initialised residual blocks into a sequential decoder.

    plan: list of (layer_index, channels, count). `count` blocks are added after `layer_index`.
    The enlarged decoder gives exactly the same output as the original until it is trained.
    """
    extra = {index: (channels, count) for index, channels, count in plan}
    layers = []
    for i, layer in enumerate(decoder):
        layers.append(layer)
        channels, count = extra.get(i, (0, 0))
        for _ in range(count):
            block = ConvResBlock(channels)
            nn.init.zeros_(block.body[-1].weight)
            nn.init.zeros_(block.body[-1].bias)
            layers.append(block)
    return nn.Sequential(*layers)


def load_decoder(folder, checkpoint=None, plan=()):
    """Build the decoder in `folder`, enlarge it by `plan`, and load `checkpoint` if one is given.

    A checkpoint written by this package stores its own plan, which takes priority.
    """
    spec = importlib.util.spec_from_file_location("user_decoder", os.path.join(folder, "decoder.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    decoder = module.build_decoder()
    weights = os.path.join(folder, "weights.pt")
    if os.path.exists(weights):
        decoder.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True) if checkpoint else None
    decoder.plan = [tuple(p) for p in (saved["plan"] if saved else plan)]
    if decoder.plan:
        kept = decoder.plan
        decoder = enlarge_decoder(decoder, kept)
        decoder.plan = kept
    if saved:
        decoder.load_state_dict(saved["state"])
    return decoder


def save_decoder(decoder, path):
    torch.save({"state": decoder.state_dict(), "plan": [list(p) for p in decoder.plan]}, path)
