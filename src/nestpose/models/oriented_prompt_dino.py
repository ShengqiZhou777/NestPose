"""Oriented Prompted DINOv3 Cross-Attention Amodal Decoder (NestPose v3).

Lightweight foundation-model plug-in (~0.85M trainable params = 0.28% of frozen 303.6M CPDINO):
1. Low-rank regularized multi-layer DINOv3 ViT-L TokenAdapter (Block 11 + norm Block 23 -> D=64)
   and lightweight once-per-image native HighResStem (H_1, H_2, H_4).
2. Differentiable SE(2) Rotated RoIAlign sampling across all feature scales simultaneously.
3. Two-Way SAM-style Prompt Cross-Attention ([MASK], [IOU] queries <-> oriented DINOv3 tokens)
   followed by multi-scale HQ FiLM upsampling and dynamic zero-init residual prediction.
4. Spatial Conflict Gate alpha(x) in (0, 1) preserving isolated/complete C0 boundaries while
   opening full residual capacity across crossing junctions, paired with token-conditioned
   source-aware MaskIoU verification.
"""

import torch
from torch import nn
import torch.nn.functional as F


def _gn(channels: int) -> nn.GroupNorm:
    groups = 8 if channels % 8 == 0 else (4 if channels % 4 == 0 else 1)
    return nn.GroupNorm(groups, channels)


class ConvBlock(nn.Module):
    def __init__(self, ci: int, co: int, stride: int = 1, dilation: int = 1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ci, co, 3, stride=stride, padding=dilation, dilation=dilation, bias=False),
            _gn(co),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ResBlock(nn.Module):
    def __init__(self, channels: int, dilation: int = 1):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=dilation, dilation=dilation, bias=False),
            _gn(channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=dilation, dilation=dilation, bias=False),
            _gn(channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(x + self.body(x), inplace=True)


class FiLM(nn.Module):
    """Query-conditioned Feature-wise Linear Modulation (zero-initialized identity)."""

    def __init__(self, q_dim: int, channels: int):
        super().__init__()
        self.proj = nn.Linear(q_dim, 2 * channels)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        gb = self.proj(q).unsqueeze(-1).unsqueeze(-1)
        gamma, beta = gb.chunk(2, dim=1)
        return x * (1.0 + gamma) + beta


class LowRankTokenAdapter(nn.Module):
    """Compact regularized multi-layer DINOv3 ViT-L adapter (~74K params)."""

    def __init__(self, in_dim: int = 1024, dim: int = 64, drop: float = 0.35):
        super().__init__()
        half = dim // 2
        self.mid_norm = nn.LayerNorm(in_dim)
        self.mid_drop = nn.Dropout(drop)
        self.mid_proj = nn.Linear(in_dim, half)

        self.deep_norm = nn.LayerNorm(in_dim)
        self.deep_drop = nn.Dropout(drop)
        self.deep_proj = nn.Linear(in_dim, half)

        self.mix = nn.Sequential(
            nn.Conv2d(dim, dim, 1, bias=False),
            _gn(dim),
            nn.SiLU(inplace=True),
            nn.Dropout2d(0.15),
        )

    def forward(self, tokens_2layer: torch.Tensor) -> torch.Tensor:
        mid = self.mid_drop(self.mid_norm(tokens_2layer[:, 0].permute(0, 2, 3, 1)))
        deep = self.deep_drop(self.deep_norm(tokens_2layer[:, 1].permute(0, 2, 3, 1)))
        if self.training:
            mid = mid + 0.05 * torch.randn_like(mid)
            deep = deep + 0.05 * torch.randn_like(deep)
        m = self.mid_proj(mid).permute(0, 3, 1, 2)
        d = self.deep_proj(deep).permute(0, 3, 1, 2)
        return self.mix(torch.cat([m, d], dim=1))


class HighResStem(nn.Module):
    """Once-per-image native feature pyramid (HQ-SAM early feature fusion)."""

    def __init__(self, in_ch: int = 6):
        super().__init__()
        self.s1 = nn.Sequential(ConvBlock(in_ch, 16, stride=1), ResBlock(16))
        self.s2 = nn.Sequential(ConvBlock(16, 32, stride=2), ResBlock(32))
        self.s4 = nn.Sequential(ConvBlock(32, 48, stride=2), ResBlock(48))

    def forward(self, x: torch.Tensor):
        h1 = self.s1(x)
        h2 = self.s2(h1)
        h4 = self.s4(h2)
        return h1, h2, h4


class MultiHeadAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int = 4):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError("dim must be divisible by num_heads")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        b, nq, c = q.shape
        nk = k.shape[1]
        qh = self.q_proj(q).reshape(b, nq, self.num_heads, self.head_dim).transpose(1, 2)
        kh = self.k_proj(k).reshape(b, nk, self.num_heads, self.head_dim).transpose(1, 2)
        vh = self.v_proj(v).reshape(b, nk, self.num_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(qh, kh, vh)
        return self.out_proj(out.transpose(1, 2).reshape(b, nq, c))


class TwoWayBlock(nn.Module):
    """SAM-style Two-Way Cross-Attention between instance queries and oriented DINOv3 tokens."""

    def __init__(self, dim: int = 64, num_heads: int = 4, mlp_dim: int = 160):
        super().__init__()
        self.self_attn = MultiHeadAttention(dim, num_heads)
        self.norm1 = nn.LayerNorm(dim)
        self.t2i_attn = MultiHeadAttention(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, mlp_dim), nn.GELU(), nn.Linear(mlp_dim, dim))
        self.norm3 = nn.LayerNorm(dim)
        self.i2t_attn = MultiHeadAttention(dim, num_heads)
        self.norm4 = nn.LayerNorm(dim)

    def forward(self, queries: torch.Tensor, keys: torch.Tensor, key_pe: torch.Tensor):
        queries = self.norm1(queries + self.self_attn(queries, queries, queries))
        queries = self.norm2(queries + self.t2i_attn(queries, keys + key_pe, keys))
        queries = self.norm3(queries + self.mlp(queries))
        keys = self.norm4(keys + self.i2t_attn(keys + key_pe, queries, queries))
        return queries, keys


class OrientedPromptDINOv3(nn.Module):
    """Oriented Scale-Adaptive Prompted DINOv3 Cross-Attention Amodal Decoder (~0.85M / 0.28%)."""

    def __init__(
        self,
        dino_dim: int = 1024,
        dim: int = 64,
        can_h: int = 128,
        can_w: int = 256,
        *,
        use_dino: bool = True,
        use_gate: bool = True,
    ):
        super().__init__()
        self.dim = dim
        self.can_h = can_h
        self.can_w = can_w
        self.tok_h = can_h // 8
        self.tok_w = can_w // 8
        self.use_dino = use_dino
        self.use_gate = use_gate

        self.token_adapter = LowRankTokenAdapter(dino_dim, dim, drop=0.35)
        self.highres_stem = HighResStem(in_ch=6)

        self.orient_pe = nn.Sequential(
            nn.Conv2d(8, 48, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(48, dim, 1),
        )

        self.mask_emb = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.iou_emb = nn.Parameter(torch.randn(1, 1, dim) * 0.02)

        self.layers = nn.ModuleList([TwoWayBlock(dim, num_heads=4, mlp_dim=160) for _ in range(2)])
        self.final_t2i = MultiHeadAttention(dim, num_heads=4)
        self.final_norm = nn.LayerNorm(dim)

        self.tok_ctx = nn.Sequential(ResBlock(dim, dilation=2), nn.Dropout2d(0.10), ResBlock(dim, dilation=4))

        self.up4 = nn.Sequential(ConvBlock(dim + 48 + 6, 64), ResBlock(64), ResBlock(64, dilation=2))
        self.film4 = FiLM(dim, 64)

        self.up2 = nn.Sequential(ConvBlock(64 + 32 + 6, 40), ResBlock(40), ResBlock(40, dilation=2))
        self.film2 = FiLM(dim, 40)

        self.up1 = nn.Sequential(ConvBlock(40 + 16 + 6, 24), ResBlock(24))
        self.film1 = FiLM(dim, 24)

        self.hyper_w = nn.Sequential(nn.Linear(dim, 48), nn.SiLU(inplace=True), nn.Linear(48, 24))
        self.hyper_b = nn.Linear(dim, 1)
        self.local_res = nn.Conv2d(24, 1, 3, padding=1)
        nn.init.zeros_(self.hyper_w[-1].weight)
        nn.init.zeros_(self.hyper_w[-1].bias)
        nn.init.zeros_(self.hyper_b.weight)
        nn.init.zeros_(self.hyper_b.bias)
        nn.init.zeros_(self.local_res.weight)
        nn.init.zeros_(self.local_res.bias)

        self.conflict_gate = nn.Sequential(
            nn.Conv2d(28, 16, 3, padding=1, bias=False),
            _gn(16),
            nn.SiLU(inplace=True),
            nn.Conv2d(16, 1, 1),
        )
        nn.init.zeros_(self.conflict_gate[-1].weight)
        nn.init.constant_(self.conflict_gate[-1].bias, 1.0)

        self.quality_head = nn.Sequential(
            nn.Linear(dim + 24 + 64 + 6, 128),
            nn.SiLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(128, 32),
            nn.SiLU(inplace=True),
            nn.Linear(32, 1),
        )

    def encode_image(self, tokens_2layer: torch.Tensor, img_cues: torch.Tensor):
        z8 = self.token_adapter(tokens_2layer)
        h1, h2, h4 = self.highres_stem(img_cues)
        return z8, h1, h2, h4

    def decode_well_proposals(
        self,
        feats_single,
        grid_1: torch.Tensor,
        cues_1: torch.Tensor,
        stats_base: torch.Tensor,
        flip_h: torch.Tensor | None = None,
        flip_v: torch.Tensor | None = None,
    ):
        z8, h1, h2, h4 = feats_single
        n = grid_1.shape[0]

        g_chw = grid_1.permute(0, 3, 1, 2)
        grid_2 = F.avg_pool2d(g_chw, 2).permute(0, 2, 3, 1)
        grid_4 = F.avg_pool2d(g_chw, 4).permute(0, 2, 3, 1)
        grid_8 = F.avg_pool2d(g_chw, 8).permute(0, 2, 3, 1)

        if self.use_dino:
            z_roi = F.grid_sample(z8.expand(n, -1, -1, -1), grid_8, mode="bilinear", padding_mode="zeros", align_corners=False)
        else:
            z_roi = torch.zeros((n, self.dim, self.tok_h, self.tok_w), device=h1.device, dtype=h1.dtype)
        h4_roi = F.grid_sample(h4.expand(n, -1, -1, -1), grid_4, mode="bilinear", padding_mode="zeros", align_corners=False)
        h2_roi = F.grid_sample(h2.expand(n, -1, -1, -1), grid_2, mode="bilinear", padding_mode="zeros", align_corners=False)
        h1_roi = F.grid_sample(h1.expand(n, -1, -1, -1), grid_1, mode="bilinear", padding_mode="zeros", align_corners=False)

        cues = cues_1
        if flip_h is not None and flip_h.any():
            idx = flip_h
            z_roi = z_roi.clone(); z_roi[idx] = z_roi[idx].flip(-1)
            h4_roi = h4_roi.clone(); h4_roi[idx] = h4_roi[idx].flip(-1)
            h2_roi = h2_roi.clone(); h2_roi[idx] = h2_roi[idx].flip(-1)
            h1_roi = h1_roi.clone(); h1_roi[idx] = h1_roi[idx].flip(-1)
            cues = cues.clone(); cues[idx] = cues[idx].flip(-1); cues[idx, 3] = -cues[idx, 3]
        if flip_v is not None and flip_v.any():
            idx = flip_v
            z_roi = z_roi.clone(); z_roi[idx] = z_roi[idx].flip(-2)
            h4_roi = h4_roi.clone(); h4_roi[idx] = h4_roi[idx].flip(-2)
            h2_roi = h2_roi.clone(); h2_roi[idx] = h2_roi[idx].flip(-2)
            h1_roi = h1_roi.clone(); h1_roi[idx] = h1_roi[idx].flip(-2)
            cues = cues.clone(); cues[idx] = cues[idx].flip(-2); cues[idx, 4] = -cues[idx, 4]

        cues_2 = F.avg_pool2d(cues, 2)
        cues_4 = F.avg_pool2d(cues_2, 2)
        cues_8 = F.avg_pool2d(cues_4, 2)

        uy = torch.linspace(-1.0, 1.0, self.tok_h, device=z_roi.device, dtype=z_roi.dtype)
        ux = torch.linspace(-1.0, 1.0, self.tok_w, device=z_roi.device, dtype=z_roi.dtype)
        gy, gx = torch.meshgrid(uy, ux, indexing="ij")
        coords = torch.stack([gx, gy], dim=0).unsqueeze(0).expand(n, -1, -1, -1)
        pe_map = self.orient_pe(torch.cat([coords, cues_8], dim=1))

        prompt_8 = cues_8[:, 0:1]
        z_prompt = (z_roi * prompt_8).sum(dim=(2, 3)) / prompt_8.sum(dim=(2, 3)).clamp_min(1e-3)
        q_mask = z_prompt.unsqueeze(1) + self.mask_emb.expand(n, -1, -1)
        q_iou = z_prompt.unsqueeze(1) + self.iou_emb.expand(n, -1, -1)
        queries = torch.cat([q_mask, q_iou], dim=1)

        keys = z_roi.flatten(2).transpose(1, 2)
        key_pe = pe_map.flatten(2).transpose(1, 2)
        for layer in self.layers:
            queries, keys = layer(queries, keys, key_pe)
        queries = self.final_norm(queries + self.final_t2i(queries, keys + key_pe, keys))

        q_mask_out = queries[:, 0]
        q_iou_out = queries[:, 1]
        t_out = self.tok_ctx(keys.transpose(1, 2).reshape(n, self.dim, self.tok_h, self.tok_w))

        f4 = self.film4(
            self.up4(torch.cat([F.interpolate(t_out, scale_factor=2, mode="bilinear", align_corners=False), h4_roi, cues_4], dim=1)),
            q_mask_out,
        )
        f2 = self.film2(
            self.up2(torch.cat([F.interpolate(f4, scale_factor=2, mode="bilinear", align_corners=False), h2_roi, cues_2], dim=1)),
            q_mask_out,
        )
        f1 = self.film1(
            self.up1(torch.cat([F.interpolate(f2, scale_factor=2, mode="bilinear", align_corners=False), h1_roi, cues], dim=1)),
            q_mask_out,
        )

        w_dyn = self.hyper_w(q_mask_out.float())
        b_dyn = self.hyper_b(q_mask_out.float()).view(n, 1, 1, 1)
        r_raw = torch.einsum("nc,nchw->nhw", w_dyn, f1.float()).unsqueeze(1) + b_dyn + self.local_res(f1.float())

        prompt_1 = cues[:, 0:1].float()
        sdf_1 = cues[:, 1:2].float()
        neigh_1 = cues[:, 2:3].float()
        cp_1 = cues[:, 5:6].float()
        outside_fg = (1.0 - prompt_1) * (cp_1 * 5.0).sigmoid()
        gate_in = torch.cat([f1.float(), prompt_1, neigh_1, outside_fg, sdf_1.abs()], dim=1)
        alpha_logit = self.conflict_gate(gate_in)
        alpha = alpha_logit.sigmoid() if self.use_gate else torch.ones_like(alpha_logit)

        delta = alpha * r_raw
        logits = sdf_1 * 3.5 + delta

        prob = logits.detach().sigmoid()
        mask_pred = (prob >= 0.5).float()
        f1_pool = (f1.float() * mask_pred).sum(dim=(2, 3)) / mask_pred.sum(dim=(2, 3)).clamp_min(1.0)
        f4_ctx = f4.float().mean(dim=(2, 3))
        inside_ratio = (prob * prompt_1).sum(dim=(2, 3)) / prompt_1.sum(dim=(2, 3)).clamp_min(1.0)
        mean_alpha = (alpha.detach() * mask_pred).sum(dim=(2, 3)) / mask_pred.sum(dim=(2, 3)).clamp_min(1.0)

        q_in = torch.cat([q_iou_out.float(), f1_pool, f4_ctx, stats_base.float(), inside_ratio, mean_alpha], dim=1)
        q = self.quality_head(q_in).flatten().sigmoid()
        return delta, logits, alpha, alpha_logit, q
