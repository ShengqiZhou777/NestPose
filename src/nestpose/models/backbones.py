"""Cellpose foundation backbones and their dense flow heads."""

import torch
from torch import nn
from torch.nn import functional as F


class FlowBackbone(nn.Module):
    """One target per Cellpose foundation model, with an optional seam readout."""

    def __init__(
        self,
        name,
        *,
        initial=None,
        side=None,
        sister_seam=False,
        profile="vitl",
        checkpoint_blocks=0,
    ):
        super().__init__()
        self.name = name
        self.side = side or {"cpdino": 512, "cpsam_v2": 256, "tiny": 32}[name]
        self.sister_seam = sister_seam
        self.checkpoint_blocks = checkpoint_blocks
        if name == "tiny":
            # A CPU backend for unit tests and tutorials without external weights.
            self.net = nn.Sequential(
                nn.Conv2d(3, 12, 3, padding=1),
                nn.SiLU(),
                nn.Conv2d(12, 3 + int(sister_seam), 1),
            )
        elif name == "cpdino":
            from cellpose.vit import CPDINO

            source = CPDINO(model_name=profile, ps=8, nout=3, rdrop=0)
            if initial is not None:
                _load_upstream(source, initial)
            self.net = source.encoder
            self.net.patch_embed.proj.requires_grad_(False)
            self.net.rope_embed.rescale_coords = None
            self.head = source.out
            if sister_seam:
                self.seam = nn.Linear(self.head.in_features, 64)
                nn.init.constant_(self.seam.bias, -2.0)
        elif name == "cpsam_v2":
            from cellpose.vit import CPSAM

            if self.side != 256 or sister_seam:
                raise ValueError(
                    "Cellpose-SAM v2 uses 256-pixel tiles and its native three-channel head"
                )
            self.net = CPSAM(bsize=256)
            if initial is not None:
                _load_upstream(self.net, initial)
            self.net.encoder.patch_embed.proj.requires_grad_(False)
        else:
            raise ValueError(f"Unknown backbone {name}")

    def forward(self, rgb):
        if self.name == "tiny":
            return self.net(rgb)
        if self.name == "cpsam_v2":
            return self.net(rgb)[0]
        encoder = self.net
        patch = encoder.patch_embed.proj(rgb)
        height, width = patch.shape[-2:]
        tokens = encoder.patch_embed.norm(patch.flatten(2).transpose(1, 2))
        prefix = torch.cat((encoder.cls_token, encoder.storage_tokens), dim=1)
        tokens = torch.cat((prefix.expand(len(rgb), -1, -1), tokens), dim=1)
        rope = encoder.rope_embed(H=height, W=width)
        blocks = encoder.blocks
        if self.training and self.checkpoint_blocks:
            from torch.utils.checkpoint import checkpoint

            def run(value, selected):
                for block in selected:
                    value = block(value, rope)
                return value

            for start in range(0, len(blocks), self.checkpoint_blocks):
                tokens = checkpoint(
                    run,
                    tokens,
                    blocks[start : start + self.checkpoint_blocks],
                    use_reentrant=False,
                )
        else:
            for block in blocks:
                tokens = block(tokens, rope)
        tokens = encoder.norm(tokens)[:, prefix.shape[1] :]
        heads = (self.head, self.seam) if self.sister_seam else (self.head,)
        return torch.cat(
            [
                F.pixel_shuffle(
                    head(tokens).transpose(1, 2).reshape(len(rgb), -1, height, width), 8
                )
                for head in heads
            ],
            dim=1,
        )


def _load_upstream(model, path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    for key in ("diam_labels", "diam_mean"):
        state.setdefault(key, getattr(model, key).detach())
    model.load_state_dict(state, strict=True)
