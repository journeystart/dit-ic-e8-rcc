"""
Experiment 3: Zero-Shot Native Pretrained Sana-600M Gaussian Flow Compatibility Benchmark
=======================================================================================
Tests 100% UNTOUCHED, FROZEN native pretrained `Efficient-Large-Model/Sana_600M_1024px_diffusers`
(native DC-AE f32c32 + native Sana-600M Flow Matching DiT, ZERO fine-tuning!) on Kodak 24 images:
  1. Verifies native DC-AE clean round-trip ceiling on Kodak (PSNR / MS-SSIM / LPIPS / DISTS).
  2. At sigma_q in [0.50, 0.75] (exact closed-form t* = sigma_q / (1 + sigma_q)), runs
     10-step native Rectified Flow Euler ODE from y_{t*} -> y0_hat (with null conditioning) for:
       - Hard_SQ_1D       (Original DiT-IC hard scalar rounding)
       - Scalar_UQ_1D     (Relic et al. CVPR 2025 uniform dither)
       - E8_UQ_Pure       (4xE8 Voronoi dither, bounded near-sphere)
       - E8_Chi10_RCC     (Ours: 4xE8 + Chi10 unbounded isotropic Gaussian simulation)
       - Gaussian_Oracle  (Ideal N(0, I) noise theoretical ceiling)
"""

import os
import gc
import sys
import glob
import math
import json
import time
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision import transforms

sys.path.insert(0, r"C:\Users\admin\.gemini\antigravity\scratch\dit_ic_e8_rcc")
sys.path.insert(0, r"E:\AI\RCC\DiT-IC")

from e8_rcc import (
    G_E8,
    e8_channel_simulate,
    flow_align_closed_form,
)
from diffusers import AutoencoderDC, SanaTransformer2DModel
from eval._fid import FrechetInceptionDistance
from eval._update_patch_fid import update_patch_fid
from torchmetrics.image import LearnedPerceptualImagePatchSimilarity
import pyiqa

NATIVE_SANA_DIR = r"E:\AI\models\0_modles_parameter\Sana_600M_1024px_native"


def load_native_sana(device="cuda"):
    # Detect whether fp16/bf16 variant or standard safetensors was downloaded
    tr_files = os.listdir(os.path.join(NATIVE_SANA_DIR, "transformer"))
    tr_variant = "bf16" if any(".bf16." in f for f in tr_files) else ("fp16" if any(".fp16." in f for f in tr_files) else None)
    vae_files = os.listdir(os.path.join(NATIVE_SANA_DIR, "vae"))
    vae_variant = "bf16" if any(".bf16." in f for f in vae_files) else ("fp16" if any(".fp16." in f for f in vae_files) else None)

    vae = AutoencoderDC.from_pretrained(NATIVE_SANA_DIR, subfolder="vae", variant=vae_variant, torch_dtype=torch.float32).to(device).eval()
    dit = SanaTransformer2DModel.from_pretrained(NATIVE_SANA_DIR, subfolder="transformer", variant=tr_variant, torch_dtype=torch.bfloat16).to(device).eval()
    for p in vae.parameters():
        p.requires_grad = False
    for p in dit.parameters():
        p.requires_grad = False
    return vae, dit


@torch.no_grad()
def sana_flow_denoise(dit, y_t_start, t_start_val, num_steps=10):
    """
    Exact native Rectified Flow Euler ODE integration from t = t_start_val -> 0:
        y_{t - dt} = y_t - dt * v_theta(y_t, t_sched)
    Note: Sana uses FlowMatch shifted timesteps: sigma_shifted = shift * t / (1 + (shift - 1) * t)
    Wait: for native Sana-600M Flow Matching, the model was trained directly with linear interpolation
        x_t = (1 - sigma) * x_0 + sigma * eps,  timestep = sigma * 1000
    where flow_shift=3.0 only re-spaces the inference step grid! So at state y_t = (1 - t)*y_0 + t*eps,
    the EXACT native sigma is sigma = t, and timestep input is 1000 * sigma!
    """
    B = y_t_start.shape[0]
    device = y_t_start.device
    # Null/zero caption embedding (1 token of zeros in 2304-dim Gemma space; Sana accepts arbitrary token len)
    null_emb = torch.zeros((B, 1, 2304), device=device, dtype=torch.bfloat16)
    null_mask = torch.ones((B, 1), device=device, dtype=torch.long)

    # Shifted time grid from t_start_val down to 0
    sigmas = torch.linspace(float(t_start_val), 0.0, num_steps + 1, device=device)
    y = y_t_start.clone()
    for i in range(num_steps):
        s_cur = sigmas[i]
        s_nxt = sigmas[i + 1]
        dt = s_cur - s_nxt
        t_in = torch.full((B,), float(s_cur.item() * 1000.0), device=device, dtype=torch.bfloat16)
        v = dit(
            y.to(torch.bfloat16),
            encoder_hidden_states=null_emb,
            encoder_attention_mask=null_mask,
            timestep=t_in,
            return_dict=False,
        )[0].float()
        y = y - dt * v
    return y


@torch.no_grad()
def main():
    device = "cuda"
    print(f"Loading 100% untouched native Sana-600M & DC-AE from {NATIVE_SANA_DIR} ...", flush=True)
    vae, dit = load_native_sana(device)
    sf = vae.config.scaling_factor

    kodak_files = sorted(glob.glob(r"E:\AI\dataset\kodak\kodim*.png"))
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize([0.5]*3, [0.5]*3)])

    psnr_m = pyiqa.create_metric("psnr", device="cpu")
    msssim_m = pyiqa.create_metric("ms_ssim", device="cpu")
    dists_m = pyiqa.create_metric("dists").to(device)
    lpips_m = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True).to(device)

    # 1. Native untouched DC-AE clean round-trip ceiling on Kodak 24 images
    clean_psnr, clean_ssim, clean_lp, clean_ds = [], [], [], []
    kodak_imgs, kodak_y0 = [], []
    for fp in kodak_files:
        im = tf(Image.open(fp).convert("RGB")).unsqueeze(0).to(device)
        y0 = vae.encode(im).latent * sf
        rec = vae.decode(y0 / sf, return_dict=False)[0].clamp(-1, 1)
        gt01 = (im * 0.5 + 0.5).clamp(0, 1)
        rc01 = (rec * 0.5 + 0.5).clamp(0, 1)
        clean_psnr.append(psnr_m(rc01.cpu(), gt01.cpu()).item())
        clean_ssim.append(msssim_m(rc01.cpu(), gt01.cpu()).item())
        clean_lp.append(lpips_m(rc01, gt01).item())
        clean_ds.append(dists_m(rc01, gt01).item())
        kodak_imgs.append(gt01.cpu())
        kodak_y0.append(y0.cpu())

    clean_summary = {
        "psnr": round(float(np.mean(clean_psnr)), 3),
        "ms_ssim": round(float(np.mean(clean_ssim)), 4),
        "lpips": round(float(np.mean(clean_lp)), 4),
        "dists": round(float(np.mean(clean_ds)), 4),
    }
    print(f"\n[Native DC-AE f32c32 Clean Ceiling on Kodak 24]: {clean_summary}\n", flush=True)

    # Compute Kodak optimal orthogonal rotation Q_klt once
    Y_all = torch.cat([y.permute(0, 2, 3, 1).reshape(-1, 32) for y in kodak_y0], dim=0).to(device)
    mu_y = Y_all.mean(dim=0, keepdim=True)
    Y_c = Y_all - mu_y
    cov = (Y_c.T @ Y_c) / Y_c.shape[0]
    ev, evec = torch.linalg.eigh(cov)
    idx_d = torch.argsort(ev, descending=True)
    perm = [idx_d[r * 4 + (g if r % 2 == 0 else 3 - g)].item() for g in range(4) for r in range(8)]
    Q = evec[:, perm].T  # (32, 32)

    def rot_fwd(y):
        B, C, H, W = y.shape
        return (y.permute(0, 2, 3, 1).reshape(-1, C) @ Q.T).reshape(B, H, W, C).permute(0, 3, 1, 2).contiguous()

    def rot_inv(z):
        B, C, H, W = z.shape
        return (z.permute(0, 2, 3, 1).reshape(-1, C) @ Q).reshape(B, H, W, C).permute(0, 3, 1, 2).contiguous()

    all_results = {"native_dcae_clean": clean_summary, "zeroshot": {}}

    for sq in [0.50, 0.75]:
        t_star = sq / (1.0 + sq)
        delta_1d = math.sqrt(12.0) * sq
        print(f"\n================ Zero-Shot Native Sana-600M @ sigma_q={sq:.2f} (t*={t_star:.3f}, 10 Euler steps) ================")
        print(f"{'Method':<18} | {'PSNR ↑':>8} | {'MS-SSIM ↑':>9} | {'LPIPS ↓':>8} | {'DISTS ↓':>8} | {'FID ↓':>8} | {'Latent MSE ↓':>12}")
        print("-" * 88)
        all_results["zeroshot"][f"sigma_{sq}"] = {}

        for mname in ["Hard_SQ_1D", "Scalar_UQ_1D", "E8_UQ_Pure", "E8_Chi10_RCC", "Gaussian_Oracle"]:
            fid_m = FrechetInceptionDistance().cpu()
            ps, ss, lp, ds, lm = [], [], [], [], []

            for idx, (gt01_cpu, y0_cpu) in enumerate(zip(kodak_imgs, kodak_y0)):
                y0 = y0_cpu.to(device)
                gt01 = gt01_cpu.to(device)
                gen = torch.Generator(device=device).manual_seed(2026 + idx)

                if mname == "Hard_SQ_1D":
                    y_tilde = torch.round(y0 / delta_1d) * delta_1d
                elif mname == "Scalar_UQ_1D":
                    u1 = (torch.rand(y0.shape, device=device, generator=gen) - 0.5) * delta_1d
                    y_tilde = torch.round((y0 + u1) / delta_1d) * delta_1d - u1
                elif mname == "E8_UQ_Pure":
                    z0 = rot_fwd(y0)
                    z_t = e8_channel_simulate(z0, sigma_q=sq, use_chi10=False, shared_seed=2026 + idx)
                    y_tilde = rot_inv(z_t)
                elif mname == "E8_Chi10_RCC":
                    z0 = rot_fwd(y0)
                    z_t = e8_channel_simulate(z0, sigma_q=sq, use_chi10=True, shared_seed=2026 + idx)
                    y_tilde = rot_inv(z_t)
                elif mname == "Gaussian_Oracle":
                    eps = torch.randn(y0.shape, device=device, generator=gen)
                    y_tilde = y0 + sq * eps

                y_t_star, _ = flow_align_closed_form(y_tilde, sq)
                y0_hat = sana_flow_denoise(dit, y_t_star, t_star, num_steps=10)
                rec = vae.decode(y0_hat / sf, return_dict=False)[0].clamp(-1, 1)
                rc01 = (rec * 0.5 + 0.5).clamp(0, 1)

                update_patch_fid(gt01_cpu, rc01.cpu(), fid_metric=fid_m)
                ps.append(psnr_m(rc01.cpu(), gt01_cpu).item())
                ss.append(msssim_m(rc01.cpu(), gt01_cpu).item())
                lp.append(lpips_m(rc01, gt01).item())
                ds.append(dists_m(rc01, gt01).item())
                lm.append(F.mse_loss(y0_hat, y0).item())

            fid_v = float(fid_m.compute().item())
            row = {
                "psnr": round(float(np.mean(ps)), 3),
                "ms_ssim": round(float(np.mean(ss)), 4),
                "lpips": round(float(np.mean(lp)), 4),
                "dists": round(float(np.mean(ds)), 4),
                "fid": round(fid_v, 2),
                "latent_mse": round(float(np.mean(lm)), 4),
            }
            all_results["zeroshot"][f"sigma_{sq}"][mname] = row
            print(f"{mname:<18} | {row['psnr']:>8.3f} | {row['ms_ssim']:>9.4f} | {row['lpips']:>8.4f} | {row['dists']:>8.4f} | {row['fid']:>8.2f} | {row['latent_mse']:>12.4f}", flush=True)
            del fid_m
            gc.collect()

    out_p = r"C:\Users\admin\.gemini\antigravity\scratch\dit_ic_e8_rcc\exp3_zeroshot_results.json"
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\nSaved Experiment 3 Zero-Shot Native Sana results to {out_p}", flush=True)


if __name__ == "__main__":
    main()
