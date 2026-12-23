"""Losses for the diffusion-friendly latent and for adversarial decoder alignment."""
import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def imagenet_normalise(x):
    """Map images in [-1, 1] to ImageNet-normalised values."""
    mean = x.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = x.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return ((x + 1) / 2 - mean) / std


def vgg16_features():
    import torchvision
    vgg = torchvision.models.vgg16(weights="IMAGENET1K_V1").features
    return vgg.eval().requires_grad_(False)


class ReconstructionLoss(nn.Module):
    """Mean squared error plus weighted LPIPS."""

    def __init__(self, lpips_weight, perceptual=None):
        super().__init__()
        if perceptual is None:
            import lpips
            perceptual = lpips.LPIPS(net="vgg", verbose=False)
        self.perceptual, self.weight = perceptual.eval().requires_grad_(False), lpips_weight

    def forward(self, output, target):
        return F.mse_loss(output, target) + self.weight * self.perceptual(output, target).mean()


def scale_equivariance_loss(decoder, z, image):
    """A half-size latent should decode to a half-size image (Skorokhodov et al., 2025)."""
    return F.mse_loss(decoder(F.avg_pool2d(z, 2)), F.avg_pool2d(image, 2))


def noise_robustness_loss(decoder, z, image, reconstruction, max_std=0.08):
    """Decoding a slightly noisy latent should still give the image."""
    std = torch.rand(len(z), 1, 1, 1, device=z.device) * max_std
    return reconstruction(decoder((z + torch.randn_like(z) * std).clamp(-1, 1)), image)


class FeatureAlignmentLoss(nn.Module):
    """VF loss of VA-VAE (Yao et al., 2025): align the latent with frozen image features."""

    def __init__(self, features=None, latent_channels=4, feature_channels=256, cos_margin=0.5, dist_margin=0.25):
        super().__init__()
        self.features = vgg16_features()[:16] if features is None else features     # conv3_3: 256 x 8 x 8
        self.project = nn.Conv2d(latent_channels, feature_channels, 1)
        self.cos_margin, self.dist_margin = cos_margin, dist_margin

    def forward(self, z, image):
        with torch.no_grad():
            f = F.normalize(self.features(imagenet_normalise(image)).flatten(2), dim=1)
        p = F.normalize(self.project(z).flatten(2), dim=1)
        cosine = F.relu(1 - self.cos_margin - (p * f).sum(1)).mean()
        structure = F.relu((p.transpose(1, 2) @ p - f.transpose(1, 2) @ f).abs() - self.dist_margin).mean()
        return cosine + structure


class ProjectedDiscriminator(nn.Module):
    """Small spectral-norm heads on frozen VGG16 features at three depths (Sauer et al., 2021).

    VGG is used on purpose: FID is computed with Inception, so Inception is kept out of training.
    """

    def __init__(self, stages=None, channels=(128, 256, 512), resolution=64):
        super().__init__()
        if stages is None:
            vgg = vgg16_features()
            stages = [vgg[:9], vgg[9:16], vgg[16:23]]
        sn = nn.utils.spectral_norm
        self.stages, self.resolution = nn.ModuleList(stages), resolution
        self.heads = nn.ModuleList([
            nn.Sequential(sn(nn.Conv2d(c, 128, 3, padding=1)), nn.LeakyReLU(0.2), sn(nn.Conv2d(128, 1, 1)))
            for c in channels])

    def forward(self, x):
        x = F.interpolate(imagenet_normalise(x), size=self.resolution, mode="bilinear", align_corners=False)
        score = 0
        for stage, head in zip(self.stages, self.heads):
            x = stage(x)
            score = score + head(x).flatten(1).mean(1)
        return score


def diff_augment(x, pad=4, cutout=8):
    """Differentiable translation and cutout (Zhao et al., 2020)."""
    b, _, h, w = x.shape
    dx, dy = torch.randint(0, 2 * pad + 1, (2,)).tolist()
    x = F.pad(x, (pad,) * 4, mode="reflect")[:, :, dy:dy + h, dx:dx + w]
    cy = torch.randint(0, h, (b, 1, 1), device=x.device)
    cx = torch.randint(0, w, (b, 1, 1), device=x.device)
    yy = torch.arange(h, device=x.device).view(1, h, 1)
    xx = torch.arange(w, device=x.device).view(1, 1, w)
    hole = ((yy - cy).abs() < cutout // 2) & ((xx - cx).abs() < cutout // 2)
    return x * ~hole.unsqueeze(1)
