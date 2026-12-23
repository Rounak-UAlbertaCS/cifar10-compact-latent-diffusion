"""CPU tests on tiny random data. They check behaviour, not image quality, and download nothing."""
import torch
import torch.nn as nn

from compact_latent.autoencoder import ReEncoder, enlarge_decoder, load_decoder, save_decoder
from compact_latent.edm import Denoiser, autoguided, edm_loss, heun_sample
from compact_latent.finetune_decoder import alignment_step
from compact_latent.losses import FeatureAlignmentLoss, ProjectedDiscriminator, ReconstructionLoss
from compact_latent.sample import generate
from compact_latent.train_diffusion import load_checkpoint, save_checkpoint
from compact_latent.train_latent import training_step

DECODER = """
import torch.nn as nn
def build_decoder():
    return nn.Sequential(nn.Conv2d(4, 16, 3, padding=1), nn.Upsample(scale_factor=2), nn.SiLU(),
                         nn.Upsample(scale_factor=2), nn.Conv2d(16, 3, 3, padding=1), nn.Tanh())
"""
TINY = dict(channels=32, num_blocks=1, dropout=0.0)


class L1(nn.Module):
    def forward(self, a, b):
        return (a - b).abs()


def decoder_folder(tmp_path):
    (tmp_path / "decoder.py").write_text(DECODER)
    return str(tmp_path)


def test_default_model_size():
    size = sum(p.numel() for p in Denoiser().parameters()) / 1e6
    print(f"default denoiser: {size:.1f}M parameters")
    assert 30 < size < 120


def test_reencoder_starts_at_given_latent():
    z0 = torch.rand(2, 4, 8, 8) * 1.8 - 0.9
    assert torch.allclose(ReEncoder()(z0, torch.randn(2, 3, 32, 32)), z0, atol=1e-5)


def test_enlarged_decoder_is_identical_then_reloads(tmp_path):
    folder, z = decoder_folder(tmp_path), torch.randn(2, 4, 8, 8)
    base = load_decoder(folder)
    assert torch.equal(enlarge_decoder(base, [(1, 16, 2)])(z), base(z))
    big = load_decoder(folder, plan=[(1, 16, 2)])
    nn.init.normal_(big[2].body[-1].weight, std=0.01)
    save_decoder(big, tmp_path / "decoder.pt")
    assert torch.equal(load_decoder(folder, tmp_path / "decoder.pt")(z), big(z))


def test_latent_training_updates_encoder_and_decoder(tmp_path):
    decoder, encoder = load_decoder(decoder_folder(tmp_path)), ReEncoder()
    align = FeatureAlignmentLoss(nn.Conv2d(3, 256, 4, 4))
    loss, parts = training_step(encoder, decoder, ReconstructionLoss(0.5, L1()), align,
                                torch.rand(4, 4, 8, 8) - 0.5, torch.rand(4, 3, 32, 32) * 2 - 1)
    loss.backward()
    assert torch.isfinite(loss) and len(parts) == 5
    assert encoder.out.weight.grad.abs().sum() > 0 and decoder[0].weight.grad.abs().sum() > 0


def test_diffusion_learns_and_checkpoint_round_trips(tmp_path):
    torch.manual_seed(0)
    model, data = Denoiser(**TINY), torch.full((32, 4, 8, 8), 0.5)
    optimizer, losses = torch.optim.Adam(model.parameters(), lr=1e-3), []
    for _ in range(60):
        loss = edm_loss(model, data)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert sum(losses[-10:]) < 0.5 * sum(losses[:10])
    save_checkpoint(tmp_path / "m.pt", model, 1.5)
    loaded, scale = load_checkpoint(tmp_path / "m.pt")
    x = torch.randn(2, 4, 8, 8)
    assert scale == 1.5 and torch.allclose(loaded(x, 1.0), model.eval()(x, 1.0), atol=1e-6)
    z = next(generate(loaded, scale, 2, guide=loaded, weight=1.25, steps=4))
    assert z.shape == (2, 4, 8, 8) and z.abs().max() <= 1


def test_autoguidance_formula():
    model, guide = (lambda x, s: x * 0 + 3.0), (lambda x, s: x * 0 + 1.0)
    assert autoguided(model, guide, 1.25)(torch.zeros(1), 1.0).item() == 3.0 + 1.25 * 2.0


def test_heun_recovers_a_point():
    target = torch.full((1, 4, 8, 8), 0.3)
    assert torch.allclose(heun_sample(lambda x, s: target, torch.randn(1, 4, 8, 8), 16), target)


def test_decoder_alignment_step(tmp_path):
    decoder = load_decoder(decoder_folder(tmp_path))
    disc = ProjectedDiscriminator([nn.Conv2d(3, 8, 3, 2, 1), nn.Conv2d(8, 8, 3, 2, 1)], (8, 8))
    before = decoder[0].weight.clone()
    x, z = torch.rand(8, 3, 32, 32) * 2 - 1, torch.rand(8, 4, 8, 8) - 0.5
    losses = alignment_step(decoder, disc, torch.optim.Adam(decoder.parameters(), 1e-3),
                            torch.optim.Adam(disc.heads.parameters(), 1e-3), ReconstructionLoss(0.25, L1()), x, z, z, x)
    assert all(abs(v) < 1e3 for v in losses) and not torch.equal(before, decoder[0].weight)
