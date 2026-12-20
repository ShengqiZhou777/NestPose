"""Canonical mother-cell division classifier."""

import torch
from torch import nn
from torch.nn import functional as F


class CanonDivHead(nn.Module):
    """Pool frozen ViT-L patch features inside the mother and across the crop."""

    def __init__(self, channels=1024, hidden=128):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.LayerNorm(2 * channels),
            nn.Linear(2 * channels, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    @staticmethod
    def pool(features: torch.Tensor, mother: torch.Tensor) -> torch.Tensor:
        weights = F.adaptive_avg_pool2d(mother.float(), features.shape[-2:])
        inside = (features * weights).sum((-2, -1)) / weights.sum((-2, -1)).clamp_min(
            1e-6
        )
        context = features.amax((-2, -1))
        return torch.cat((inside, context), dim=1)

    def forward(self, features, mother):
        return self.classifier(self.pool(features, mother)).squeeze(1)


class CanonDivEncoder(nn.Module):
    """Frozen DINOv3 ViT-L, using supplied weights and canonical RGB crops."""

    def __init__(self, weights=None, *, tiny=False):
        super().__init__()
        self.tiny = tiny
        self.channels = 12 if tiny else 1024
        if tiny:
            self.encoder = nn.Conv2d(3, self.channels, 8, stride=8)
        else:
            from dinov3.hub.backbones import dinov3_vitl16

            if weights is None:
                raise ValueError("CanonDiv requires a local DINOv3 ViT-L checkpoint")
            self.encoder = dinov3_vitl16(pretrained=False)
            state = torch.load(weights, map_location="cpu", weights_only=True)
            self.encoder.load_state_dict(state, strict=True)
        self.encoder.requires_grad_(False).eval()

    @torch.no_grad()
    def forward(self, rgb):
        if self.tiny:
            return self.encoder(rgb)
        mean = rgb.new_tensor((0.485, 0.456, 0.406))[None, :, None, None]
        std = rgb.new_tensor((0.229, 0.224, 0.225))[None, :, None, None]
        tokens = self.encoder.forward_features((rgb - mean) / std)["x_norm_patchtokens"]
        return tokens.transpose(1, 2).reshape(
            len(rgb), self.channels, rgb.shape[-2] // 16, rgb.shape[-1] // 16
        )
