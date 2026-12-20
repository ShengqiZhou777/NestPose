"""Residual outer boundary classifier. All models see identical training windows."""

import torch
from geometry import GROUPS
from torch import Tensor, nn
from torch.nn import functional as F

from nestpose.splitting import register_model

INPUTS = {"image": 6, "nested": 9, "local": 11, "adaptive": 11}


@register_model("outer_edge")
class OuterEdge(nn.Module):
    """Decode signed offsets on a narrow band without predicting new identities."""

    def __init__(self, cfg: dict):
        super().__init__()
        width = cfg["width"]
        self.mode = cfg["mode"]
        self.register_buffer(
            "use", torch.arange(11) < INPUTS[self.mode], persistent=False
        )
        self.register_buffer(
            "scales",
            torch.tensor(
                [1 / 128] * 3 + [1.0, 1 / 96, 1.0, 1.0, 1.0, 1 / 128, 1 / 128, 1 / 128]
            ),
            persistent=False,
        )
        self.register_buffer(
            "offsets",
            torch.tensor([128] * 3 + [0, 128, 0, 0, 0, 128, 128, 128]),
            persistent=False,
        )
        self.front = nn.Sequential(
            nn.Conv2d(11, width, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1),
            nn.SiLU(),
        )
        self.gain = nn.Embedding(len(GROUPS) + 1, 2 * width)
        nn.init.zeros_(self.gain.weight)
        self.back = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=2, dilation=2),
            nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(width, 1, 1),
        )
        nn.init.zeros_(self.back[-1].weight)
        nn.init.zeros_(self.back[-1].bias)

    def forward(
        self,
        x: Tensor,
        labels: Tensor | None = None,
        *,
        frequency: Tensor | None = None,
    ) -> dict:
        signal = (x[..., :11].float() - self.offsets) * self.scales
        prior = 3.75 * signal[..., 4]
        encoded = self.front((signal * self.use).permute(0, 3, 1, 2))
        if self.mode == "adaptive":
            if frequency is None:
                style = self.gain(x[..., 11].long())
            else:
                style = (frequency @ self.gain.weight.float())[None, None, None, :]
        else:
            style = self.gain.weight[0][None, None, None, :]
        gain, bias = (
            (0.5 * style.to(encoded.dtype).tanh()).permute(0, 3, 1, 2).chunk(2, dim=1)
        )
        delta = self.back(encoded * (1 + gain) + bias)[:, 0].float()
        logits = prior + 4 * delta.tanh()
        loss = None
        if labels is not None:
            valid = labels != 255
            loss = F.binary_cross_entropy_with_logits(
                logits, (labels == 1).float(), weight=valid.float(), reduction="sum"
            ) / valid.sum().clamp_min(1)
        return {"loss": loss, "labels": labels, "logits": logits}
