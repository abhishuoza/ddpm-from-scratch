"""
U-Net architecture for diffusion models.

Implements the noise-prediction network eps_theta(x_t, t, y) following:
  - "Denoising Diffusion Probabilistic Models" (Ho et al., 2020)
  - "Diffusion Models Beat GANs on Image Synthesis" (Dhariwal & Nichol, 2021)

Architecture:
  1. Sinusoidal timestep → MLP → time_emb
  2. (Optional) Class embedding → added to time_emb
  3. Encoder: [ResBlock + (AttnBlock)] x num_res_blocks → Downsample, per level
  4. Middle:  ResBlock → AttnBlock → ResBlock
  5. Decoder: [ResBlock(cat skip) + (AttnBlock)] x (num_res_blocks+1) → Upsample, per level
  6. Final:  GroupNorm → SiLU → Conv → predicted noise

Attention is applied at levels where the spatial resolution (computed from
image_size and downsample count) falls within `attention_resolutions`.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


# ---------------------------------------------------------------------------
# Timestep embedding
# ---------------------------------------------------------------------------

def sinusoidal_embedding(timesteps: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal positional embedding (Vaswani et al., 2017).

    Maps integer timesteps to continuous vectors using sin/cos at different
    frequencies, providing the model with a smooth, unique representation
    of each diffusion step.

    Args:
        timesteps: (B,) integer timesteps.
        dim: Embedding dimension (must be even).

    Returns:
        (B, dim) embedding vectors.
    """
    assert dim % 2 == 0
    half = dim // 2
    freqs = torch.exp(
        -math.log(10_000.0)
        * torch.arange(half, device=timesteps.device, dtype=torch.float32)
        / half
    )
    args = timesteps[:, None].float() * freqs[None, :]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


class TimestepEmbedding(nn.Module):
    """Sinusoidal embedding → Linear → SiLU → Linear."""

    def __init__(self, time_dim: int, emb_dim: int):
        super().__init__()
        self.time_dim = time_dim
        self.mlp = nn.Sequential(
            nn.Linear(time_dim, emb_dim),
            nn.SiLU(),
            nn.Linear(emb_dim, emb_dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        return self.mlp(sinusoidal_embedding(t, self.time_dim))


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

class ResBlock(nn.Module):
    """Residual block conditioned on time embedding.

    x → GN → SiLU → Conv → (+emb) → GN → SiLU → Dropout → Conv → (+skip)
    """

    def __init__(self, in_ch: int, out_ch: int, emb_dim: int, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.GroupNorm(min(32, in_ch), in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.emb_proj = nn.Sequential(nn.SiLU(), nn.Linear(emb_dim, out_ch))
        self.norm2 = nn.GroupNorm(min(32, out_ch), out_ch)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.emb_proj(emb)[:, :, None, None]
        h = self.conv2(self.dropout(F.silu(self.norm2(h))))
        return h + self.skip(x)


class SelfAttention(nn.Module):
    """Multi-head self-attention with GroupNorm pre-norm.

    Applied at specified spatial resolutions to let the model reason about
    global image structure. Uses PyTorch's scaled_dot_product_attention
    for efficient computation (Flash Attention when available).
    """

    def __init__(self, channels: int, num_heads: int = 4):
        super().__init__()
        assert channels % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        self.norm = nn.GroupNorm(min(32, channels), channels)
        self.qkv = nn.Conv2d(channels, channels * 3, 1)
        self.proj = nn.Conv2d(channels, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, H, W = x.shape
        h = self.norm(x)
        qkv = self.qkv(h)
        q, k, v = rearrange(
            qkv, "b (three nh hd) h w -> three b nh (h w) hd",
            three=3, nh=self.num_heads, hd=self.head_dim,
        )
        attn = F.scaled_dot_product_attention(q, k, v)
        out = rearrange(attn, "b nh (h w) hd -> b (nh hd) h w", h=H, w=W)
        return x + self.proj(out)


class Downsample(nn.Module):
    """2x spatial downsampling via strided convolution."""

    def __init__(self, ch: int):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Upsample(nn.Module):
    """2x spatial upsampling: nearest-neighbor + conv."""

    def __init__(self, ch: int):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.interpolate(x, scale_factor=2, mode="nearest"))


# ---------------------------------------------------------------------------
# U-Net
# ---------------------------------------------------------------------------

@dataclass
class UNetConfig:
    in_channels: int = 1
    out_channels: int = 1
    base_channels: int = 64
    channel_mults: tuple[int, ...] = (1, 2, 4)
    num_res_blocks: int = 2
    attention_resolutions: tuple[int, ...] = (7,)
    dropout: float = 0.1
    num_classes: int = 0
    image_size: int = 28

    @classmethod
    def from_dict(cls, d: dict) -> "UNetConfig":
        return cls(
            in_channels=d["in_channels"],
            out_channels=d["out_channels"],
            base_channels=d["base_channels"],
            channel_mults=tuple(d["channel_mults"]),
            num_res_blocks=d["num_res_blocks"],
            attention_resolutions=tuple(d["attention_resolutions"]),
            dropout=d.get("dropout", 0.1),
            num_classes=d.get("num_classes", 0),
            image_size=d.get("image_size", 28),
        )


class UNet(nn.Module):
    """U-Net noise prediction network for DDPM.

    The network predicts the noise eps added at timestep t, conditioned on:
      - x_t: the noisy image
      - t:   the diffusion timestep
      - y:   (optional) class label for classifier-free guidance

    Attention blocks are only created (and applied) at spatial resolutions
    specified in attention_resolutions. This is determined at init time
    from image_size and the number of downsamples.
    """

    def __init__(self, cfg: UNetConfig):
        super().__init__()
        self.cfg = cfg
        C = cfg.base_channels
        emb_dim = C * 4
        attn_res = set(cfg.attention_resolutions)

        # Compute spatial resolution at each encoder level
        res = cfg.image_size
        level_resolutions = []
        for level in range(len(cfg.channel_mults)):
            level_resolutions.append(res)
            if level < len(cfg.channel_mults) - 1:
                res = res // 2  # after downsample

        # --- Embeddings ---
        self.time_embed = TimestepEmbedding(C, emb_dim)
        self.class_embed = (
            nn.Embedding(cfg.num_classes + 1, emb_dim)  # +1 for null/uncond token
            if cfg.num_classes > 0 else None
        )

        # --- Input ---
        self.input_conv = nn.Conv2d(cfg.in_channels, C, 3, padding=1)

        # --- Encoder ---
        self.enc_blocks = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        skip_channels = [C]
        ch = C

        # Track whether each block uses attention (flat list matching enc_blocks)
        self._enc_use_attn: list[bool] = []

        for level, mult in enumerate(cfg.channel_mults):
            out_ch = C * mult
            use_attn = level_resolutions[level] in attn_res
            for _ in range(cfg.num_res_blocks):
                layers: dict[str, nn.Module] = {
                    "res": ResBlock(ch, out_ch, emb_dim, cfg.dropout),
                }
                if use_attn:
                    layers["attn"] = SelfAttention(out_ch)
                block = nn.ModuleDict(layers)
                self.enc_blocks.append(block)
                self._enc_use_attn.append(use_attn)
                ch = out_ch
                skip_channels.append(ch)

            if level < len(cfg.channel_mults) - 1:
                self.downsamples.append(Downsample(ch))
                skip_channels.append(ch)

        # --- Middle ---
        self.mid_res1 = ResBlock(ch, ch, emb_dim, cfg.dropout)
        self.mid_attn = SelfAttention(ch)
        self.mid_res2 = ResBlock(ch, ch, emb_dim, cfg.dropout)

        # --- Decoder ---
        self.dec_blocks = nn.ModuleList()
        self.upsamples = nn.ModuleList()
        self._dec_use_attn: list[bool] = []

        for level, mult in reversed(list(enumerate(cfg.channel_mults))):
            out_ch = C * mult
            use_attn = level_resolutions[level] in attn_res
            for _ in range(cfg.num_res_blocks + 1):
                skip_ch = skip_channels.pop()
                layers = {
                    "res": ResBlock(ch + skip_ch, out_ch, emb_dim, cfg.dropout),
                }
                if use_attn:
                    layers["attn"] = SelfAttention(out_ch)
                block = nn.ModuleDict(layers)
                self.dec_blocks.append(block)
                self._dec_use_attn.append(use_attn)
                ch = out_ch

            if level > 0:
                self.upsamples.append(Upsample(ch))

        # --- Output ---
        self.out_norm = nn.GroupNorm(min(32, ch), ch)
        self.out_conv = nn.Conv2d(ch, cfg.out_channels, 3, padding=1)

        self._init_weights()

    def _init_weights(self):
        """Initialize conv/linear weights with Xavier uniform, zero-init output conv."""
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        # Zero-init the final output conv so the model starts near identity
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        y: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict noise eps given noisy image x_t, timestep t, and optional class y.

        Args:
            x: (B, C, H, W) noisy image.
            t: (B,) integer timesteps in [0, T).
            y: (B,) integer class labels. Use num_classes for unconditional token.

        Returns:
            (B, C, H, W) predicted noise.
        """
        emb = self.time_embed(t)
        if self.class_embed is not None and y is not None:
            emb = emb + self.class_embed(y)

        h = self.input_conv(x)
        skips = [h]

        # ---- Encoder ----
        block_idx = 0
        for level, mult in enumerate(self.cfg.channel_mults):
            for _ in range(self.cfg.num_res_blocks):
                blk = self.enc_blocks[block_idx]
                h = blk["res"](h, emb)
                if self._enc_use_attn[block_idx]:
                    h = blk["attn"](h)
                skips.append(h)
                block_idx += 1
            if level < len(self.cfg.channel_mults) - 1:
                h = self.downsamples[level](h)
                skips.append(h)

        # ---- Middle ----
        h = self.mid_res1(h, emb)
        h = self.mid_attn(h)
        h = self.mid_res2(h, emb)

        # ---- Decoder ----
        block_idx = 0
        up_idx = 0
        for level, mult in reversed(list(enumerate(self.cfg.channel_mults))):
            for _ in range(self.cfg.num_res_blocks + 1):
                s = skips.pop()
                h = torch.cat([h, s], dim=1)
                blk = self.dec_blocks[block_idx]
                h = blk["res"](h, emb)
                if self._dec_use_attn[block_idx]:
                    h = blk["attn"](h)
                block_idx += 1
            if level > 0:
                h = self.upsamples[up_idx](h)
                up_idx += 1

        # ---- Output ----
        return self.out_conv(F.silu(self.out_norm(h)))

    def param_count(self) -> str:
        """Return a human-readable parameter count."""
        n = sum(p.numel() for p in self.parameters())
        if n >= 1e6:
            return f"{n / 1e6:.1f}M"
        return f"{n / 1e3:.1f}K"
