"""
Upgrade 1: 4-Group Channel Autoregressive (ChARM) + 2-Pass Checkerboard Spatial Context
           Entropy Model for 4xE8 Lattice Channel Simulation / Universal Quantization.
=======================================================================================
Key Mathematical Guarantees:
  1. Preserves 100% Exact Isotropic Additive Channel Noise:
     - Hyperprior predicts spatially-adaptive scalar sigma_q(h, w) shared across all 4 E8
       blocks at token (h, w).
     - By Zamir-Feder Crypto Lemma, for ANY causal prediction mu^(g)(h, w),
           z_tilde^(g) = mu^(g) + step * (Q_E8((z0^(g) - mu^(g))/step + u^(g)) - u^(g))
                       = z0^(g) + step * v_err^(g),
       where v_err^(g) ~ Unif(-V_{E8}) is STRICTLY INDEPENDENT of z0^(g) and mu^(g)!
     - Therefore, strong 4-group + checkerboard context slashes the real .bin bitrate
       WITHOUT introducing any autoregressive error accumulation or warping the Gaussian
       noise distribution fed into Sana-600M!
  2. Fast Parallel GPU Execution (Only 8 micro-passes, ZERO pixel-by-pixel serial loops):
     - 32 channels = 4 groups x 8D (aligned 1-to-1 with the 4 E8 lattice blocks).
     - Within each group g in {0,1,2,3}:
         Pass A (Anchors, (h+w)%2 == 0): conditioned on Hyperprior + previous groups < g.
         Pass B (Non-Anchors, (h+w)%2 == 1): conditioned on Hyperprior + previous groups < g
                 + 4 cardinal anchor neighbors of group g via MaskedCheckerboardConv2d.
  3. 100% Bit-Exact Real C++ rANS (.bin) Compression & Decompression via PhasedCosetEntropyModel.
"""

import math
import struct
from contextlib import contextmanager
import torch
import torch.nn as nn
import torch.nn.functional as F
from compressai.entropy_models import EntropyBottleneck
from compressai.ans import BufferedRansEncoder, RansDecoder


@contextmanager
def _deterministic_fp32_context():
    """
    Temporarily disables TF32 and enforces deterministic cuDNN during real `.bin`
    autoregressive entropy coding so encoder & decoder are 0-ULP identical on all GPUs
    (including Blackwell sm_120 / Hopper / Ampere), without affecting training speed.
    """
    prev_matmul = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    prev_det = torch.backends.cudnn.deterministic
    prev_bench = torch.backends.cudnn.benchmark
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
        torch.backends.cudnn.deterministic = prev_det
        torch.backends.cudnn.benchmark = prev_bench

from e8_rcc import (
    G_E8,
    nearest_e8,
    sample_voronoi_e8,
    sample_chi10_scale,
    encode_e8_coset,
    decode_e8_coset,
)
from phased_coset_coder import PhasedCosetEntropyModel


def ste_round(x: torch.Tensor) -> torch.Tensor:
    return (torch.round(x) - x).detach() + x


class ResBlock(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(ch, ch, 3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class CardinalCheckerboardConv2d(nn.Module):
    """
    3x3 convolution strictly restricted to the 4 cardinal neighbors:
        [ 0, 1, 0 ]
        [ 1, 0, 1 ]
        [ 0, 1, 0 ]
    For any non-anchor pixel ((h + w) % 2 == 1), ALL 4 cardinal neighbors have
    ((h +- 1 + w) % 2 == 0) or ((h + w +- 1) % 2 == 0), i.e., 100% ANCHOR pixels!
    """
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1)
        mask = torch.zeros(1, 1, 3, 3)
        mask[0, 0, 0, 1] = 1.0
        mask[0, 0, 1, 0] = 1.0
        mask[0, 0, 1, 2] = 1.0
        mask[0, 0, 2, 1] = 1.0
        self.register_buffer("mask", mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(
            x,
            self.conv.weight * self.mask,
            self.conv.bias,
            stride=1,
            padding=1,
        )


class CharmCheckerboardE8Codec(nn.Module):
    """
    Full-strength ELIC-inspired Hyperprior + 4-Group ChARM + 2-Pass Checkerboard E8 Entropy Codec.
    """
    def __init__(self, in_ch: int = 32, hyper_ch: int = 96, ctx_ch: int = 96, coset_hidden: int = 128):
        super().__init__()
        assert in_ch == 32, "Expected 32 latent channels = 4 x 8D E8 blocks"
        self.in_ch = in_ch
        self.hyper_ch = hyper_ch
        self.ctx_ch = ctx_ch

        # Strong residual hyper-analysis (4x spatial downsampling; compact zero-junk init)
        self.h_a = nn.Sequential(
            nn.Conv2d(in_ch, hyper_ch, 3, stride=1, padding=1),
            nn.GELU(),
            nn.Conv2d(hyper_ch, hyper_ch, 3, stride=2, padding=1),
            nn.GELU(),
            ResBlock(hyper_ch),
            nn.Conv2d(hyper_ch, hyper_ch, 3, stride=2, padding=1),
        )
        nn.init.normal_(self.h_a[-1].weight, 0.0, 0.02)
        nn.init.zeros_(self.h_a[-1].bias)
        self.entropy_bottleneck = EntropyBottleneck(hyper_ch)

        # Hyper-synthesis producing rich hyper features + spatial scalar sigma_q(h,w)
        self.h_s = nn.Sequential(
            nn.ConvTranspose2d(hyper_ch, hyper_ch, 4, stride=2, padding=1),
            nn.GELU(),
            ResBlock(hyper_ch),
            nn.ConvTranspose2d(hyper_ch, hyper_ch, 4, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(hyper_ch, hyper_ch, 3, stride=1, padding=1),
        )
        self.sigma_q_head = nn.Sequential(
            nn.Conv2d(hyper_ch, 64, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(64, 1, 1),
        )
        nn.init.zeros_(self.sigma_q_head[-1].weight)
        nn.init.constant_(self.sigma_q_head[-1].bias, -1.2)  # initial sigma_q ~ 0.65

        # Per-group channel context + checkerboard spatial context predictors
        self.ckbd_convs = nn.ModuleList([
            nn.Sequential(
                CardinalCheckerboardConv2d(8, ctx_ch),
                nn.GELU(),
                nn.Conv2d(ctx_ch, ctx_ch, 1),
            )
            for _ in range(4)
        ])
        self.group_param_nets = nn.ModuleList()
        for g in range(4):
            # Input: hyper_feat (hyper_ch) + prev_groups (8 * g) + spatial_ckbd_ctx (ctx_ch)
            in_dim = hyper_ch + (8 * g) + ctx_ch
            net = nn.Sequential(
                nn.Conv2d(in_dim, ctx_ch, 1),
                nn.GELU(),
                ResBlock(ctx_ch),
                nn.Conv2d(ctx_ch, 16, 1),  # 8 mean + 8 log_scale for group g
            )
            nn.init.zeros_(net[-1].weight)
            nn.init.zeros_(net[-1].bias)
            with torch.no_grad():
                net[-1].bias[8:].fill_(0.15)  # initial prior scale ~ 1.15
            self.group_param_nets.append(net)

        # Shared phase-conditioned coset rANS coder (upgraded hidden=128)
        self.phased_coset = PhasedCosetEntropyModel(hidden=coset_hidden)

    def update_tables(self):
        self.entropy_bottleneck.update(force=True)

    @staticmethod
    def _anchor_mask(B: int, H: int, W: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        rows = torch.arange(H, device=device).view(1, 1, H, 1)
        cols = torch.arange(W, device=device).view(1, 1, 1, W)
        mask = ((rows + cols) % 2 == 0).to(dtype)
        return mask.expand(B, 1, H, W)

    def _decode_hyper_features(self, h_hat: torch.Tensor, target_hw, rate_scale_mult: float = 1.0):
        feat = self.h_s(h_hat)
        if feat.shape[-2:] != target_hw:
            feat = F.interpolate(feat, size=target_hw, mode="bilinear", align_corners=False)
        # sigma_q in [0.12, 2.50] before rate_scale_mult
        sigma_q_sp = (0.12 + 2.38 * torch.sigmoid(self.sigma_q_head(feat))) * rate_scale_mult
        sigma_q_sp = sigma_q_sp.clamp(min=0.05, max=4.0)
        return feat, sigma_q_sp

    def _predict_group_params(self, g: int, hyper_feat: torch.Tensor, prev_groups_list, ckbd_ctx: torch.Tensor):
        parts = [hyper_feat] + prev_groups_list + [ckbd_ctx]
        out = self.group_param_nets[g](torch.cat(parts, dim=1))
        mu_g = out[:, :8]
        sig_g = F.softplus(out[:, 8:]) + 0.08
        return mu_g, sig_g

    def forward_train(self, z0: torch.Tensor, use_chi10: bool = False, rate_scale_mult: float = 1.0):
        """
        Differentiable training pass through 4-Group ChARM + 2-Pass Checkerboard E8 Codec.
        Returns:
          z_tilde:        (B, 32, H, W) noisy latent in rotated space
          sigma_q_sp:     (B, 1, H, W)  spatial adaptive noise scale
          bits_total:     scalar differentiable Zamir-Feder + hyperprior bits
          bits_coset_fit: scalar detached cross-entropy bits for PhasedCosetEntropyModel
        """
        B, C, H, W = z0.shape
        device, dtype = z0.device, z0.dtype

        # 1. Hyperprior forward
        h = self.h_a(z0)
        _, z_lik = self.entropy_bottleneck(h)
        med = self.entropy_bottleneck._get_medians()
        h_hat = ste_round(h - med) + med
        hyper_feat, sigma_q_sp = self._decode_hyper_features(h_hat, (H, W), rate_scale_mult=rate_scale_mult)

        # 2. Sample shared dither u and radial scale S for all 4 groups
        u = sample_voronoi_e8((B, H, W, 4), device=device, dtype=dtype)
        if use_chi10:
            S = sample_chi10_scale((B, H, W, 4), device=device, dtype=dtype)
        else:
            S = torch.full((B, H, W, 4, 1), 1.0 / math.sqrt(G_E8), device=device, dtype=dtype)

        sig_q_blk = sigma_q_sp.permute(0, 2, 3, 1).unsqueeze(-1).expand(B, H, W, 4, 1)
        step_all = (sig_q_blk * S).clamp(min=1e-5)  # (B, H, W, 4, 1)

        anc_mask = self._anchor_mask(B, H, W, device, dtype)       # (B, 1, H, W)
        non_mask = 1.0 - anc_mask
        zero_ckbd = torch.zeros((B, self.ctx_ch, H, W), device=device, dtype=dtype)

        prev_groups = []
        z_tilde_groups = []
        mu_groups, sig_groups, lam_groups = [], [], []

        for g in range(4):
            z0_g = z0[:, g * 8:(g + 1) * 8]                        # (B, 8, H, W)
            u_g = u[:, :, :, g, :]                                  # (B, H, W, 8)
            step_g = step_all[:, :, :, g, :]                        # (B, H, W, 1)

            # Pass A: Anchors (spatial context = 0)
            mu_anc, sig_anc = self._predict_group_params(g, hyper_feat, prev_groups, zero_ckbd)
            res_anc_blk = (z0_g - mu_anc).permute(0, 2, 3, 1)       # (B, H, W, 8)
            lam_anc, _ = nearest_e8(res_anc_blk / step_g + u_g)
            v_err_anc = (lam_anc - (res_anc_blk / step_g + u_g)).detach()
            z_tilde_anc = z0_g + (step_g * v_err_anc).permute(0, 3, 1, 2)

            # Pass B: Non-Anchors (conditioned on masked anchor reconstructions of group g)
            ckbd_feat = self.ckbd_convs[g](z_tilde_anc * anc_mask)
            mu_non, sig_non = self._predict_group_params(g, hyper_feat, prev_groups, ckbd_feat)
            res_non_blk = (z0_g - mu_non).permute(0, 2, 3, 1)
            lam_non, _ = nearest_e8(res_non_blk / step_g + u_g)
            v_err_non = (lam_non - (res_non_blk / step_g + u_g)).detach()
            z_tilde_non = z0_g + (step_g * v_err_non).permute(0, 3, 1, 2)

            # Combine anchor & non-anchor halves
            mu_g = anc_mask * mu_anc + non_mask * mu_non
            sig_g = anc_mask * sig_anc + non_mask * sig_non
            z_tilde_g = anc_mask * z_tilde_anc + non_mask * z_tilde_non
            anc_m_hw1 = anc_mask.permute(0, 2, 3, 1)
            lam_g = anc_m_hw1 * lam_anc + (1.0 - anc_m_hw1) * lam_non

            prev_groups.append(z_tilde_g)
            z_tilde_groups.append(z_tilde_g)
            mu_groups.append(mu_g)
            sig_groups.append(sig_g)
            lam_groups.append(lam_g)

        z_tilde = torch.cat(z_tilde_groups, dim=1)                  # (B, 32, H, W)
        mu_all = torch.cat(mu_groups, dim=1).permute(0, 2, 3, 1).reshape(B, H, W, 4, 8)
        sig_p_all = torch.cat(sig_groups, dim=1).permute(0, 2, 3, 1).reshape(B, H, W, 4, 8)
        lam_all = torch.stack(lam_groups, dim=3)                    # (B, H, W, 4, 8)
        z0_blk = z0.permute(0, 2, 3, 1).reshape(B, H, W, 4, 8)
        z_tilde_blk = z_tilde.permute(0, 2, 3, 1).reshape(B, H, W, 4, 8)

        # Smooth Zamir-Feder continuous rate upper bound driving (rot, hyper, context, sigma_q)
        eff_var = sig_p_all ** 2 + (step_all ** 2) * G_E8
        noisy_res = z_tilde_blk - mu_all                            # = (z0 - mu) + step * v_err
        h_yv = (0.5 * (torch.log(2.0 * math.pi * eff_var) + (noisy_res ** 2) / eff_var)).sum(dim=-1) / math.log(2.0)
        h_v = 8.0 * torch.log2(step_all.squeeze(-1))
        bits_smooth = F.relu(h_yv - h_v).sum()
        bits_hyper = -torch.log2(z_lik.clamp(min=1e-9)).sum()
        bits_total = bits_smooth + bits_hyper

        # Detached exact cross-entropy training of PhasedCosetEntropyModel
        with torch.no_grad():
            c_sym, k7_sym, m8_sym = encode_e8_coset(lam_all)
            sig_norm_det = (sig_p_all / step_all).detach().reshape(-1, 8)
            u_det = u.detach().reshape(-1, 8)
        bits_coset_fit = self.phased_coset.forward_nll_bits(
            sig_norm_det, u_det, c_sym.reshape(-1), k7_sym.reshape(-1, 7), m8_sym.reshape(-1)
        )

        return z_tilde, sigma_q_sp, bits_total, bits_coset_fit

    @torch.no_grad()
    def compress_to_bytes(self, z0: torch.Tensor, use_chi10: bool = False, shared_seed: int = 2026, rate_scale_mult: float = 1.0) -> bytes:
        """
        Encodes z0 (1, 32, H, W) into a single self-contained binary payload using
        8 causal sub-passes (4 groups x {Anchor, Non-Anchor}) + CompressAI C++ rANS.
        """
        with _deterministic_fp32_context():
            return self._compress_to_bytes_impl(z0, use_chi10=use_chi10, shared_seed=shared_seed, rate_scale_mult=rate_scale_mult)

    def _compress_to_bytes_impl(self, z0: torch.Tensor, use_chi10: bool = False, shared_seed: int = 2026, rate_scale_mult: float = 1.0):
        assert z0.shape[0] == 1, "Bitstream packing operates per single image (B=1)"
        _, _, H, W = z0.shape
        device, dtype = z0.device, z0.dtype

        h = self.h_a(z0)
        z_strings = self.entropy_bottleneck.compress(h)
        z_shape = h.size()[-2:]
        h_hat = self.entropy_bottleneck.decompress(z_strings, z_shape)
        hyper_feat, sigma_q_sp = self._decode_hyper_features(h_hat, (H, W), rate_scale_mult=rate_scale_mult)

        gen = torch.Generator(device=device).manual_seed(shared_seed)
        u = sample_voronoi_e8((1, H, W, 4), device=device, dtype=dtype, generator=gen)
        S = sample_chi10_scale((1, H, W, 4), device=device, dtype=dtype, generator=gen) if use_chi10 else torch.full((1, H, W, 4, 1), 1.0 / math.sqrt(G_E8), device=device, dtype=dtype)
        sig_q_blk = sigma_q_sp.permute(0, 2, 3, 1).unsqueeze(-1).expand(1, H, W, 4, 1)
        step_all = (sig_q_blk * S).clamp(min=1e-5)

        anc_mask = self._anchor_mask(1, H, W, device, dtype)
        non_mask = 1.0 - anc_mask
        anc_bool = (anc_mask.reshape(H, W) > 0.5)
        non_bool = ~anc_bool
        zero_ckbd = torch.zeros((1, self.ctx_ch, H, W), device=device, dtype=dtype)

        prev_groups = []
        enc_c, enc_k = BufferedRansEncoder(), BufferedRansEncoder()
        lam_debug = []

        for g in range(4):
            z0_g = z0[:, g * 8:(g + 1) * 8]
            u_g = u[0, :, :, g, :]            # (H, W, 8)
            step_g = step_all[0, :, :, g, :]  # (H, W, 1)

            # Pass A: Anchors
            mu_anc, sig_anc = self._predict_group_params(g, hyper_feat, prev_groups, zero_ckbd)
            res_anc = (z0_g - mu_anc)[0].permute(1, 2, 0)  # (H, W, 8)
            lam_anc, _ = nearest_e8(res_anc / step_g + u_g)

            sig_norm_a = (sig_anc[0].permute(1, 2, 0) / step_g)[anc_bool]  # (N_anc, 8)
            u_a = u_g[anc_bool]
            c_a, k7_a, m8_a = encode_e8_coset(lam_anc[anc_bool])
            self.phased_coset.encode_into(enc_c, enc_k, sig_norm_a, u_a, c_a, k7_a, m8_a)

            # Reconstruct using identical tensor layout & coset decode path as decompressor (0-ULP match!)
            lam_g_hwc = torch.zeros((H, W, 8), device=device, dtype=dtype)
            lam_g_hwc[anc_bool] = decode_e8_coset(c_a, k7_a, m8_a)
            z_tilde_anc_hwc = mu_anc[0].permute(1, 2, 0) + step_g * (lam_g_hwc - u_g)
            z_tilde_anc = z_tilde_anc_hwc.permute(2, 0, 1).unsqueeze(0)

            # Pass B: Non-Anchors
            ckbd_feat = self.ckbd_convs[g](z_tilde_anc * anc_mask)
            mu_non, sig_non = self._predict_group_params(g, hyper_feat, prev_groups, ckbd_feat)
            res_non = (z0_g - mu_non)[0].permute(1, 2, 0)
            lam_non, _ = nearest_e8(res_non / step_g + u_g)

            sig_norm_n = (sig_non[0].permute(1, 2, 0) / step_g)[non_bool]  # (N_non, 8)
            u_n = u_g[non_bool]
            c_n, k7_n, m8_n = encode_e8_coset(lam_non[non_bool])
            self.phased_coset.encode_into(enc_c, enc_k, sig_norm_n, u_n, c_n, k7_n, m8_n)

            lam_g_hwc[non_bool] = decode_e8_coset(c_n, k7_n, m8_n)
            z_tilde_non_hwc = mu_non[0].permute(1, 2, 0) + step_g * (lam_g_hwc - u_g)
            z_tilde_non = z_tilde_non_hwc.permute(2, 0, 1).unsqueeze(0)

            z_tilde_g = anc_mask * z_tilde_anc + non_mask * z_tilde_non
            prev_groups.append(z_tilde_g)
            lam_debug.append(lam_g_hwc)

        z_b = z_strings[0]
        str_c_all = enc_c.flush()
        str_k_all = enc_k.flush()
        # Ultra-compact 20-byte header: H, W, zH, zW (4 uint16 = 8B) + 3 stream lengths (3 uint32 = 12B) -> 20B total!
        header = struct.pack("<HHHHIII", H, W, z_shape[0], z_shape[1], len(z_b), len(str_c_all), len(str_k_all))
        payload = b"".join([header, z_b, str_c_all, str_k_all])
        return payload, torch.stack(lam_debug, dim=2)  # (H, W, 4, 8)

    @torch.no_grad()
    def decompress_from_bytes(self, payload: bytes, device: torch.device, use_chi10: bool = False, shared_seed: int = 2026, rate_scale_mult: float = 1.0):
        """
        Causally decodes z_tilde (1, 32, H, W) and sigma_q_sp (1, 1, H, W) from single FIFO rANS streams.
        """
        with _deterministic_fp32_context():
            return self._decompress_from_bytes_impl(payload, device=device, use_chi10=use_chi10, shared_seed=shared_seed, rate_scale_mult=rate_scale_mult)

    def _decompress_from_bytes_impl(self, payload: bytes, device: torch.device, use_chi10: bool = False, shared_seed: int = 2026, rate_scale_mult: float = 1.0):
        hdr_size = struct.calcsize("<HHHHIII")
        H, W, zH, zW, lz, lc, lk = struct.unpack("<HHHHIII", payload[:hdr_size])
        pos = hdr_size
        z_b = payload[pos:pos + lz]
        pos += lz
        str_c_all = payload[pos:pos + lc]
        pos += lc
        str_k_all = payload[pos:pos + lk]

        dtype = torch.float32
        h_hat = self.entropy_bottleneck.decompress([z_b], (zH, zW))
        hyper_feat, sigma_q_sp = self._decode_hyper_features(h_hat, (H, W), rate_scale_mult=rate_scale_mult)

        gen = torch.Generator(device=device).manual_seed(shared_seed)
        u = sample_voronoi_e8((1, H, W, 4), device=device, dtype=dtype, generator=gen)
        S = sample_chi10_scale((1, H, W, 4), device=device, dtype=dtype, generator=gen) if use_chi10 else torch.full((1, H, W, 4, 1), 1.0 / math.sqrt(G_E8), device=device, dtype=dtype)
        sig_q_blk = sigma_q_sp.permute(0, 2, 3, 1).unsqueeze(-1).expand(1, H, W, 4, 1)
        step_all = (sig_q_blk * S).clamp(min=1e-5)

        anc_mask = self._anchor_mask(1, H, W, device, dtype)
        non_mask = 1.0 - anc_mask
        anc_bool = (anc_mask.reshape(H, W) > 0.5)
        non_bool = ~anc_bool
        zero_ckbd = torch.zeros((1, self.ctx_ch, H, W), device=device, dtype=dtype)

        dec_c, dec_k = RansDecoder(), RansDecoder()
        dec_c.set_stream(str_c_all)
        dec_k.set_stream(str_k_all)

        prev_groups = []
        lam_decoded = []

        for g in range(4):
            u_g = u[0, :, :, g, :]
            step_g = step_all[0, :, :, g, :]

            # Pass A: Decode Anchors
            mu_anc, sig_anc = self._predict_group_params(g, hyper_feat, prev_groups, zero_ckbd)
            sig_norm_a = (sig_anc[0].permute(1, 2, 0) / step_g)[anc_bool]
            u_a = u_g[anc_bool]
            c_a, k7_a, m8_a = self.phased_coset.decode_from(dec_c, dec_k, sig_norm_a, u_a)
            lam_a_flat = decode_e8_coset(c_a, k7_a, m8_a)

            lam_g_hwc = torch.zeros((H, W, 8), device=device, dtype=dtype)
            lam_g_hwc[anc_bool] = lam_a_flat

            z_tilde_anc_hwc = mu_anc[0].permute(1, 2, 0) + step_g * (lam_g_hwc - u_g)
            z_tilde_anc = z_tilde_anc_hwc.permute(2, 0, 1).unsqueeze(0)

            # Pass B: Decode Non-Anchors using decoded Anchors!
            ckbd_feat = self.ckbd_convs[g](z_tilde_anc * anc_mask)
            mu_non, sig_non = self._predict_group_params(g, hyper_feat, prev_groups, ckbd_feat)
            sig_norm_n = (sig_non[0].permute(1, 2, 0) / step_g)[non_bool]
            u_n = u_g[non_bool]
            c_n, k7_n, m8_n = self.phased_coset.decode_from(dec_c, dec_k, sig_norm_n, u_n)
            lam_n_flat = decode_e8_coset(c_n, k7_n, m8_n)
            lam_g_hwc[non_bool] = lam_n_flat

            z_tilde_non_hwc = mu_non[0].permute(1, 2, 0) + step_g * (lam_g_hwc - u_g)
            z_tilde_non = z_tilde_non_hwc.permute(2, 0, 1).unsqueeze(0)

            z_tilde_g = anc_mask * z_tilde_anc + non_mask * z_tilde_non
            prev_groups.append(z_tilde_g)
            lam_decoded.append(lam_g_hwc)

        z_tilde = torch.cat(prev_groups, dim=1)
        return z_tilde, sigma_q_sp, torch.stack(lam_decoded, dim=2)
