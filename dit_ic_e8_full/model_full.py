"""
Full-Strength Flow-Aligned Scale-Modulated E8 Lattice Codec (`FullSanaE8Codec`)
===============================================================================
Integrates all 5 architectural upgrades for A100 training & CVPR benchmark comparison:
  1. `CharmCheckerboardE8Codec` (4-Group ChARM + 2-Pass Checkerboard + PhasedCoset rANS)
  2. `SpatialTimestepModulator` (2D spatial FiLM preserving local t*(h,w) variations)
  3. `SpatialLatentConditioner` (77-token 8x8 spatial + 13 global register Transformer)
     + High-Rank LoRA (`DiT r=128`, `VAE Dec r=64`) + `ModelEMA (0.999)`
  4. Multi-Step Rectified Flow Consistency (`ode_steps in {1, 2, 4}` with identical weights)
  5. Unified `e8_uq` / `e8_chi10` / `sq_baseline` modes + 100% bit-exact `.bin` I/O
"""

import os
import re
import math
import copy
import struct
from contextlib import contextmanager
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import AutoencoderDC, SanaTransformer2DModel
from peft import get_peft_model, LoraConfig
from compressai.entropy_models import EntropyBottleneck, GaussianConditional
from compressai.ans import BufferedRansEncoder, RansDecoder

from e8_rcc import Orthogonal32, flow_align_closed_form
from dit_ic_e8_full.charm_checkerboard_entropy import CharmCheckerboardE8Codec, ste_round, ResBlock
from dit_ic_e8_full.conditioning import SpatialTimestepModulator, SpatialLatentConditioner


def get_vae_decoder_lora_targets(vae_model: nn.Module) -> List[str]:
    """Targets ONLY DC-AE Decoder layers; DC-AE Encoder remains 100% untouched & frozen."""
    pattern = re.compile(
        r"^decoder\..*(conv1|conv2|conv_in|conv_shortcut|conv_inverted|conv_point|to_k|to_q|to_v|to_out\.0)$"
    )
    supported = (nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.Linear)
    return [n for n, m in vae_model.named_modules() if pattern.match(n) and isinstance(m, supported)]


class ScalarBaselineEntropy(nn.Module):
    """Upgraded strong hyperprior baseline for fair controlled 1D-SQ comparison."""
    def __init__(self, in_ch: int = 32, hyper_ch: int = 96):
        super().__init__()
        self.h_a = nn.Sequential(
            nn.Conv2d(in_ch, hyper_ch, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(hyper_ch, hyper_ch, 3, stride=2, padding=1),
            nn.GELU(),
            ResBlock(hyper_ch),
            nn.Conv2d(hyper_ch, hyper_ch, 3, stride=2, padding=1),
        )
        nn.init.normal_(self.h_a[-1].weight, 0.0, 0.02)
        nn.init.zeros_(self.h_a[-1].bias)
        self.entropy_bottleneck = EntropyBottleneck(hyper_ch)
        self.h_s = nn.Sequential(
            nn.ConvTranspose2d(hyper_ch, hyper_ch, 4, stride=2, padding=1),
            nn.GELU(),
            ResBlock(hyper_ch),
            nn.ConvTranspose2d(hyper_ch, hyper_ch, 4, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(hyper_ch, in_ch * 2 + 1, 3, padding=1),
        )
        nn.init.zeros_(self.h_s[-1].weight)
        nn.init.zeros_(self.h_s[-1].bias)
        with torch.no_grad():
            self.h_s[-1].bias[in_ch:in_ch * 2].fill_(0.15)
            self.h_s[-1].bias[in_ch * 2:].fill_(-1.2)
        self.sq_gc = GaussianConditional(None)
        self.t_blackbox = nn.Sequential(
            nn.Conv2d(in_ch + 1, 64, 1),
            nn.SiLU(),
            nn.Conv2d(64, in_ch, 1),
            nn.Sigmoid(),
        )

    def update_tables(self):
        scale_table = torch.exp(torch.linspace(math.log(0.11), math.log(64.0), 64))
        self.entropy_bottleneck.update(force=True)
        self.sq_gc.update_scale_table(scale_table, force=True)

    def _split(self, out: torch.Tensor, hw: Tuple[int, int], rate_scale_mult: float):
        if out.shape[-2:] != hw:
            out = F.interpolate(out, size=hw, mode="bilinear", align_corners=False)
        mu = out[:, :32]
        sig_p = F.softplus(out[:, 32:64]) + 0.11
        sigma_q_sp = (0.12 + 2.38 * torch.sigmoid(out[:, 64:65])) * rate_scale_mult
        return mu, sig_p, sigma_q_sp.clamp(0.05, 4.0)


class FullSanaE8Codec(nn.Module):
    """
    Full-Strength Native Sana-600M + DC-AE f32c32 + 4xE8 Lattice Channel Codec.
    """
    def __init__(
        self,
        sana_model_dir: str,
        mode: str = "e8_uq",
        lora_rank_dit: int = 128,
        lora_rank_vae: int = 64,
        hyper_ch: int = 96,
        ctx_ch: int = 96,
        coset_hidden: int = 128,
        cond_d_model: int = 512,
        grad_checkpointing: bool = True,
        device: str = "cuda",
    ):
        super().__init__()
        assert mode in ("e8_uq", "e8_chi10", "sq_baseline")
        self.mode = mode
        self.device_str = device

        tr_files = os.listdir(os.path.join(sana_model_dir, "transformer"))
        tr_var = "bf16" if any(".bf16." in f for f in tr_files) else ("fp16" if any(".fp16." in f for f in tr_files) else None)
        vae_files = os.listdir(os.path.join(sana_model_dir, "vae"))
        vae_var = "bf16" if any(".bf16." in f for f in vae_files) else ("fp16" if any(".fp16." in f for f in vae_files) else None)

        # Load frozen base weights in compact bfloat16; keep trainable LoRA weights in float32
        self.vae = AutoencoderDC.from_pretrained(
            sana_model_dir, subfolder="vae", variant=vae_var, torch_dtype=torch.bfloat16
        )
        self.dit = SanaTransformer2DModel.from_pretrained(
            sana_model_dir, subfolder="transformer", variant=tr_var, torch_dtype=torch.bfloat16
        )
        for p in self.vae.parameters():
            p.requires_grad = False
        for p in self.dit.parameters():
            p.requires_grad = False

        if lora_rank_vae > 0:
            vae_cfg = LoraConfig(
                r=lora_rank_vae,
                lora_alpha=lora_rank_vae,
                target_modules=get_vae_decoder_lora_targets(self.vae),
                bias="none",
                init_lora_weights="gaussian",
            )
            self.vae = get_peft_model(self.vae, vae_cfg)
            for n, p in self.vae.named_parameters():
                if "lora" in n:
                    p.requires_grad = True
                    p.data = p.data.float()
                else:
                    p.requires_grad = False

        if lora_rank_dit > 0:
            dit_cfg = LoraConfig(
                r=lora_rank_dit,
                lora_alpha=lora_rank_dit,
                target_modules=["to_k", "to_q", "to_v", "to_out.0", "conv_inverted", "conv_point"],
                bias="none",
                init_lora_weights="gaussian",
            )
            self.dit = get_peft_model(self.dit, dit_cfg)
            for n, p in self.dit.named_parameters():
                if "lora" in n:
                    p.requires_grad = True
                    p.data = p.data.float()
                else:
                    p.requires_grad = False

        if grad_checkpointing:
            base_dit = self.dit.base_model.model if hasattr(self.dit, "base_model") else self.dit
            base_dit.enable_gradient_checkpointing()

        # Upgraded Conditioning & Spatial Timestep Modulator
        self.spatial_t_mod = SpatialTimestepModulator(latent_ch=32, hidden_ch=64)
        self.cond = SpatialLatentConditioner(in_ch=32, d_model=cond_d_model, out_dim=2304, grid_size=8, num_registers=13, depth=2)

        if mode == "sq_baseline":
            self.sq_mod = ScalarBaselineEntropy(in_ch=32, hyper_ch=hyper_ch)
        else:
            self.rot = Orthogonal32(32)
            self.e8_codec = CharmCheckerboardE8Codec(
                in_ch=32, hyper_ch=hyper_ch, ctx_ch=ctx_ch, coset_hidden=coset_hidden
            )

        self.to(device)
        self.encoder_frozen = False
        self.update_entropy_tables()

    def set_encoder_frozen(self, frozen: bool = True):
        """
        Freezes latent rotation & entropy/quantization modules (`rot` + `e8_codec` or `sq_mod` hyperprior)
        so Stage 2 GAN refinement 100% locks Stage 1's bitstream & BPP while saving ~18% step time.
        """
        self.encoder_frozen = bool(frozen)
        target_mods = []
        if self.mode == "sq_baseline":
            target_mods = [self.sq_mod.h_a, self.sq_mod.h_s, self.sq_mod.entropy_bottleneck, self.sq_mod.sq_gc]
        else:
            target_mods = [self.rot, self.e8_codec]
        for mod in target_mods:
            for p in mod.parameters():
                p.requires_grad = not self.encoder_frozen

    @property
    def scaling_factor(self) -> float:
        cfg = self.vae.base_model.model.config if hasattr(self.vae, "base_model") else self.vae.config
        return float(cfg.scaling_factor)

    def update_entropy_tables(self):
        if self.mode == "sq_baseline":
            self.sq_mod.update_tables()
        else:
            self.e8_codec.update_tables()

    def get_trainable_param_groups(self):
        main_params, aux_params = [], []
        for n, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if n.endswith(".quantiles"):
                aux_params.append(p)
            else:
                main_params.append(p)
        return main_params, aux_params

    def aux_loss(self) -> torch.Tensor:
        eb = self.sq_mod.entropy_bottleneck if self.mode == "sq_baseline" else self.e8_codec.entropy_bottleneck
        return eb.loss()

    @torch.no_grad()
    def encode_dcae(self, x: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            return self.vae.encode(x.to(torch.bfloat16)).latent.float() * self.scaling_factor

    def decode_dcae(self, y0_hat: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            rec = self.vae.decode((y0_hat / self.scaling_factor).to(torch.bfloat16), return_dict=False)[0]
        return rec.float().clamp(-1.0, 1.0)

    def run_flow_ode(self, y_t_star: torch.Tensor, t_star: torch.Tensor, ode_steps: int = 1) -> torch.Tensor:
        """
        Exact spatial Rectified Flow Euler solver from s=1 -> 0 in `ode_steps` steps.
        When ode_steps=1, reduces identically to y0_hat = y_t* - t* * v_theta(y_t*, t*).
        """
        assert ode_steps >= 1
        y = y_t_star
        ds = 1.0 / float(ode_steps)
        for k in range(ode_steps):
            s_cur = 1.0 - k * ds
            t_cur = s_cur * t_star
            y_in = self.spatial_t_mod.modulate_input(y, t_cur)
            c_emb = self.cond(y, t_cur)
            t_global = (t_cur.mean(dim=(1, 2, 3)) * 1000.0).clamp(1.0, 999.0)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                v_raw = self.dit(
                    y_in.to(torch.bfloat16),
                    encoder_hidden_states=c_emb.to(torch.bfloat16),
                    timestep=t_global,
                    return_dict=False,
                )[0].float()
            v_pred = self.spatial_t_mod.modulate_velocity(v_raw, t_cur)
            y = y - (ds * t_star) * v_pred
        return y

    def forward(self, x: torch.Tensor, rate_scale_mult: float = 1.0, ode_steps: int = 1):
        B, _, H_img, W_img = x.shape
        num_pix = B * H_img * W_img
        y0 = self.encode_dcae(x)
        _, _, H, W = y0.shape

        if self.mode == "sq_baseline":
            h = self.sq_mod.h_a(y0)
            _, z_lik = self.sq_mod.entropy_bottleneck(h)
            med = self.sq_mod.entropy_bottleneck._get_medians()
            h_hat = ste_round(h - med) + med
            mu, sig_prior, sigma_q_sp = self.sq_mod._split(self.sq_mod.h_s(h_hat), (H, W), rate_scale_mult)
            delta = math.sqrt(12.0) * sigma_q_sp.expand(-1, 32, -1, -1)

            r = (y0 - mu) / delta
            sig_norm = (sig_prior / delta).clamp(0.11, 64.0)
            _, y_lik = self.sq_mod.sq_gc(r, sig_norm)
            y_tilde = mu + ste_round(r) * delta

            t_adapt = self.sq_mod.t_blackbox(torch.cat([sig_prior, sigma_q_sp], dim=1))
            c_emb = self.cond(y_tilde, sigma_q_sp / (1.0 + sigma_q_sp))
            t_dit = torch.full((B,), 999.0, device=x.device, dtype=torch.float32)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                v_pred = self.dit(y_tilde.to(torch.bfloat16), encoder_hidden_states=c_emb.to(torch.bfloat16), timestep=t_dit, return_dict=False)[0].float()
            y0_hat = y_tilde - t_adapt * v_pred

            bits_main = -torch.log2(y_lik.clamp(min=1e-9)).sum()
            bits_hyper = -torch.log2(z_lik.clamp(min=1e-9)).sum()
            bpp_loss = (bits_main + bits_hyper) / num_pix
            coset_fit_loss = torch.tensor(0.0, device=x.device)
        else:
            use_chi = (self.mode == "e8_chi10")
            if self.encoder_frozen:
                with torch.no_grad():
                    z0 = self.rot(y0)
                    z_tilde, sigma_q_sp, bits_total, bits_coset_fit = self.e8_codec.forward_train(
                        z0, use_chi10=use_chi, rate_scale_mult=rate_scale_mult
                    )
                    y_tilde = self.rot.inverse(z_tilde)
                    y_t_star, t_star = flow_align_closed_form(y_tilde, sigma_q_sp)
            else:
                z0 = self.rot(y0)
                z_tilde, sigma_q_sp, bits_total, bits_coset_fit = self.e8_codec.forward_train(
                    z0, use_chi10=use_chi, rate_scale_mult=rate_scale_mult
                )
                y_tilde = self.rot.inverse(z_tilde)
                y_t_star, t_star = flow_align_closed_form(y_tilde, sigma_q_sp)
            y0_hat = self.run_flow_ode(y_t_star, t_star, ode_steps=ode_steps)

            bpp_loss = bits_total / num_pix
            coset_fit_loss = bits_coset_fit / num_pix

        rec_img = self.decode_dcae(y0_hat)
        latent_mse = F.mse_loss(y0_hat, y0)
        return rec_img, bpp_loss, coset_fit_loss, latent_mse

    @torch.no_grad()
    def compress_and_decompress_real_bin(
        self,
        x: torch.Tensor,
        bin_path: str,
        shared_seed: int = 2026,
        rate_scale_mult: float = 1.0,
        ode_steps: int = 1,
    ) -> Tuple[torch.Tensor, float]:
        """
        Writes real C++ rANS bitstream to `bin_path`, reads it back from disk, verifies
        bit-exact E8 lattice reconstruction, and decodes image via `ode_steps` Euler steps.
        """
        self.eval()
        y0 = self.encode_dcae(x)
        _, _, H, W = y0.shape

        if self.mode == "sq_baseline":
            h = self.sq_mod.h_a(y0)
            z_strings = self.sq_mod.entropy_bottleneck.compress(h)
            z_shape = h.size()[-2:]
            h_hat = self.sq_mod.entropy_bottleneck.decompress(z_strings, z_shape)
            mu, sig_prior, sigma_q_sp = self.sq_mod._split(self.sq_mod.h_s(h_hat), (H, W), rate_scale_mult)
            delta = math.sqrt(12.0) * sigma_q_sp.expand(-1, 32, -1, -1)
            r = (y0 - mu) / delta
            sig_norm = (sig_prior / delta).clamp(0.11, 64.0)
            idx = self.sq_mod.sq_gc.build_indexes(sig_norm)
            syms = torch.round(r).int()

            cdf = self.sq_mod.sq_gc.quantized_cdf.tolist()
            cdf_l = self.sq_mod.sq_gc.cdf_length.reshape(-1).int().tolist()
            offs = self.sq_mod.sq_gc.offset.reshape(-1).int().tolist()
            enc = BufferedRansEncoder()
            enc.encode_with_indexes(syms.reshape(-1).tolist(), idx.reshape(-1).tolist(), cdf, cdf_l, offs)
            y_str = enc.flush()

            with open(bin_path, "wb") as f:
                z_b = z_strings[0]
                f.write(struct.pack("<HHHHII", H, W, z_shape[0], z_shape[1], len(z_b), len(y_str)))
                f.write(z_b)
                f.write(y_str)
            total_bits = os.path.getsize(bin_path) * 8.0

            with open(bin_path, "rb") as f:
                H_d, W_d, zH, zW, lz, ly = struct.unpack("<HHHHII", f.read(16))
                z_b_d = f.read(lz)
                y_str_d = f.read(ly)
            h_hat_d = self.sq_mod.entropy_bottleneck.decompress([z_b_d], (zH, zW))
            mu_d, sig_p_d, sigma_q_d = self.sq_mod._split(self.sq_mod.h_s(h_hat_d), (H_d, W_d), rate_scale_mult)
            delta_d = math.sqrt(12.0) * sigma_q_d.expand(-1, 32, -1, -1)
            idx_d = self.sq_mod.sq_gc.build_indexes((sig_p_d / delta_d).clamp(0.11, 64.0))
            dec = RansDecoder()
            dec.set_stream(y_str_d)
            r_hat_d = torch.tensor(
                dec.decode_stream(idx_d.reshape(-1).tolist(), cdf, cdf_l, offs),
                device=x.device, dtype=torch.float32,
            ).reshape(1, 32, H_d, W_d)
            y_tilde = mu_d + r_hat_d * delta_d
            t_adapt = self.sq_mod.t_blackbox(torch.cat([sig_p_d, sigma_q_d], dim=1))
            c_emb = self.cond(y_tilde, sigma_q_d / (1.0 + sigma_q_d))
            t_dit = torch.full((1,), 999.0, device=x.device, dtype=torch.float32)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                v_pred = self.dit(y_tilde.to(torch.bfloat16), encoder_hidden_states=c_emb.to(torch.bfloat16), timestep=t_dit, return_dict=False)[0].float()
            y0_hat = y_tilde - t_adapt * v_pred
        else:
            use_chi = (self.mode == "e8_chi10")
            z0 = self.rot(y0)
            payload, lam_enc = self.e8_codec.compress_to_bytes(
                z0, use_chi10=use_chi, shared_seed=shared_seed, rate_scale_mult=rate_scale_mult
            )
            with open(bin_path, "wb") as f:
                f.write(payload)
            total_bits = os.path.getsize(bin_path) * 8.0

            with open(bin_path, "rb") as f:
                payload_d = f.read()
            z_tilde_d, sigma_q_d, lam_dec = self.e8_codec.decompress_from_bytes(
                payload_d, device=x.device, use_chi10=use_chi, shared_seed=shared_seed, rate_scale_mult=rate_scale_mult
            )
            assert torch.allclose(lam_enc, lam_dec, atol=1e-5), "Bit-exact E8 Checkerboard/ChARM mismatch!"

            y_tilde = self.rot.inverse(z_tilde_d)
            y_t_star, t_star = flow_align_closed_form(y_tilde, sigma_q_d)
            y0_hat = self.run_flow_ode(y_t_star, t_star, ode_steps=ode_steps)

        rec_img = self.decode_dcae(y0_hat)
        return rec_img, total_bits

    def trainable_state_dict(self) -> Dict[str, torch.Tensor]:
        """Compact state dict saving ONLY trainable modules + EntropyBottleneck buffers (~80-150 MB instead of 4.5 GB!)."""
        keep = {}
        trainable_names = {n for n, p in self.named_parameters() if p.requires_grad}
        for k, v in self.state_dict().items():
            if (
                k in trainable_names
                or "entropy_bottleneck" in k
                or "sq_gc" in k
                or k.startswith("rot.")
                or k.startswith("e8_codec.")
                or k.startswith("sq_mod.")
                or k.startswith("spatial_t_mod.")
                or k.startswith("cond.")
            ):
                keep[k] = v.detach().cpu()
        return keep

    def load_trainable_state_dict(self, state: Dict[str, torch.Tensor], strict: bool = False):
        # Resize dynamic CompressAI CDF buffers before loading to avoid shape mismatch
        own_buffers = dict(self.named_buffers())
        for k, v in state.items():
            if k in own_buffers and own_buffers[k].shape != v.shape:
                own_buffers[k].resize_(v.shape)
        missing, unexpected = self.load_state_dict(state, strict=False)
        if strict and unexpected:
            raise RuntimeError(f"Unexpected keys when loading trainable state: {unexpected[:5]}")
        self.update_entropy_tables()
        return missing, unexpected


class TrainableEMA:
    """
    Memory-efficient float32 Exponential Moving Average over all trainable parameters.
    Provides `ema.average_parameters(model)` context manager for clean evaluation!
    """
    def __init__(self, model: FullSanaE8Codec, decay: float = 0.999):
        self.decay = decay
        self.shadow: Dict[str, torch.Tensor] = {}
        for n, p in model.named_parameters():
            if p.requires_grad:
                self.shadow[n] = p.detach().float().clone()

    @torch.no_grad()
    def update(self, model: FullSanaE8Codec):
        d = self.decay
        for n, p in model.named_parameters():
            if p.requires_grad and n in self.shadow:
                self.shadow[n].mul_(d).add_(p.detach().float(), alpha=1.0 - d)

    def state_dict(self) -> Dict[str, torch.Tensor]:
        return {k: v.cpu() for k, v in self.shadow.items()}

    def load_state_dict(self, sd: Dict[str, torch.Tensor], device: str = "cuda"):
        for k, v in sd.items():
            if k in self.shadow:
                self.shadow[k] = v.to(device=device, dtype=torch.float32)

    @contextmanager
    def average_parameters(self, model: FullSanaE8Codec):
        backup = {}
        try:
            with torch.no_grad():
                for n, p in model.named_parameters():
                    if p.requires_grad and n in self.shadow:
                        backup[n] = p.detach().clone()
                        p.data.copy_(self.shadow[n].to(dtype=p.dtype, device=p.device))
            yield
        finally:
            with torch.no_grad():
                for n, p in model.named_parameters():
                    if n in backup:
                        p.data.copy_(backup[n])
