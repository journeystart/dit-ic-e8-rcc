"""
Upgrade 2 & 3: Spatial Adaptive Timestep Modulator + 77-Token Spatial Latent Conditioner
========================================================================================
1. `SpatialTimestepModulator`:
   - Preserves 100% zero-shot native Sana-600M behavior at step 0 (zero-initialized FiLM),
     while injecting fine-grained 2D spatial noise-level deviations (t*(h,w) - mean(t*))
     into the DiT input & velocity prediction!
2. `SpatialLatentConditioner`:
   - Upgrades the 16-token global pooler to a 77-token (8x8 = 64 spatial pyramid tokens +
     13 learnable global register tokens) Transformer conditioner taking BOTH `y_t_star`
     and `t_star(h,w)`, zero-initialized on its final projection so step 0 starts cleanly
     at Sana's exact null prompt embedding.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def sinusoidal_2d_pos_embed(d_model: int, gh: int, gw: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Returns (1, gh * gw, d_model) 2D sinusoidal positional embedding."""
    assert d_model % 4 == 0
    half = d_model // 2
    omega = torch.exp(-math.log(10000.0) * torch.arange(0, half // 2, device=device, dtype=torch.float32) / (half // 2))
    y = torch.linspace(-1.0, 1.0, gh, device=device, dtype=torch.float32)
    x = torch.linspace(-1.0, 1.0, gw, device=device, dtype=torch.float32)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    ey = yy.reshape(-1, 1) * omega.view(1, -1) * math.pi
    ex = xx.reshape(-1, 1) * omega.view(1, -1) * math.pi
    pe = torch.cat([torch.sin(ey), torch.cos(ey), torch.sin(ex), torch.cos(ex)], dim=-1)
    return pe.unsqueeze(0).to(dtype)


class SpatialTimestepModulator(nn.Module):
    """
    Lightweight 2D spatial FiLM modulator conditioned on local Rectified Flow time t(h, w)
    and centered deviation (t(h, w) - mean(t)).
    Zero-initialized at output so step 0 = exact identity!
    """
    def __init__(self, latent_ch: int = 32, hidden_ch: int = 64):
        super().__init__()
        self.freq_bands = 8
        in_dim = 2 + 2 * self.freq_bands  # [t_local, t_local - t_mean, sin/cos Fourier features]
        self.in_mod = nn.Sequential(
            nn.Conv2d(in_dim, hidden_ch, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(hidden_ch, hidden_ch, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(hidden_ch, latent_ch * 2, 1),
        )
        self.out_mod = nn.Sequential(
            nn.Conv2d(in_dim, hidden_ch, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(hidden_ch, latent_ch * 2, 1),
        )
        nn.init.zeros_(self.in_mod[-1].weight)
        nn.init.zeros_(self.in_mod[-1].bias)
        nn.init.zeros_(self.out_mod[-1].weight)
        nn.init.zeros_(self.out_mod[-1].bias)

    def _fourier_map(self, t_map: torch.Tensor) -> torch.Tensor:
        # t_map: (B, 1, H, W) in [0, 1]
        t_mean = t_map.mean(dim=(2, 3), keepdim=True)
        dev = t_map - t_mean
        freqs = (2.0 ** torch.arange(self.freq_bands, device=t_map.device, dtype=t_map.dtype)).view(1, -1, 1, 1) * math.pi
        ang = t_map * freqs
        return torch.cat([t_map, dev, torch.sin(ang), torch.cos(ang)], dim=1)

    def modulate_input(self, y_t: torch.Tensor, t_map: torch.Tensor) -> torch.Tensor:
        feat = self._fourier_map(t_map)
        gamma, beta = self.in_mod(feat).chunk(2, dim=1)
        return y_t * (1.0 + 0.5 * torch.tanh(gamma)) + beta

    def modulate_velocity(self, v_pred: torch.Tensor, t_map: torch.Tensor) -> torch.Tensor:
        feat = self._fourier_map(t_map)
        gamma, beta = self.out_mod(feat).chunk(2, dim=1)
        return v_pred * (1.0 + 0.5 * torch.tanh(gamma)) + beta


class SpatialLatentConditioner(nn.Module):
    """
    77-token Spatial + Global Register Transformer Conditioner for Sana-600M Cross-Attention:
      - 64 spatial tokens (8x8 adaptive pyramid grid preserving 2D structure + local t*(h,w))
      - 13 learnable global register tokens (matching official DiT-IC 77-token capacity)
      - 2-layer TransformerEncoder (d_model=512, nhead=8) -> zero-init Linear(512, 2304).
    """
    def __init__(self, in_ch: int = 32, d_model: int = 512, out_dim: int = 2304, grid_size: int = 8, num_registers: int = 13, depth: int = 2):
        super().__init__()
        self.grid_size = grid_size
        self.num_registers = num_registers
        self.spatial_stem = nn.Sequential(
            nn.Conv2d(in_ch + 1, 256, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(256, d_model, 3, padding=1),
            nn.GELU(),
        )
        self.registers = nn.Parameter(torch.randn(1, num_registers, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=8,
            dim_feedforward=d_model * 4,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=depth)
        self.proj_out = nn.Linear(d_model, out_dim)
        nn.init.zeros_(self.proj_out.weight)
        nn.init.zeros_(self.proj_out.bias)

    def forward(self, y_t: torch.Tensor, t_map: torch.Tensor) -> torch.Tensor:
        B = y_t.shape[0]
        feat = self.spatial_stem(torch.cat([y_t, t_map], dim=1))
        pooled = F.adaptive_avg_pool2d(feat, (self.grid_size, self.grid_size))  # (B, d_model, 8, 8)
        sp_tokens = pooled.flatten(2).transpose(1, 2)                           # (B, 64, d_model)
        sp_tokens = sp_tokens + sinusoidal_2d_pos_embed(sp_tokens.shape[-1], self.grid_size, self.grid_size, y_t.device, y_t.dtype)

        regs = self.registers.expand(B, -1, -1).to(y_t.dtype)
        tokens = torch.cat([sp_tokens, regs], dim=1)                            # (B, 77, d_model)
        encoded = self.transformer(tokens)
        return self.proj_out(encoded)                                           # (B, 77, 2304)
