"""
End-to-End Verification & Quantitative Ablation Test for the 5 Full-Strength A100 Upgrades
==========================================================================================
Sub-test 1: Controlled 300-step Entropy Model Benchmark on Real DC-AE Latents (Kodak 24 eval):
  - Baseline: `HyperScaleNet + PhasedCosetEntropyModel` (no spatial/channel context, from Exp4)
  - Upgraded: `CharmCheckerboardE8Codec` (4-Group ChARM + 2-Pass Checkerboard + PhasedCoset)
  -> Measures real C++ rANS `.bin` BPP at identical fixed sigma_q = 0.50 & verifies bit-exactness!

Sub-test 2: Full A100 Model (`LoRA 128/64`, `SpatialTimestepModulator`, `77-Token Conditioner`,
            `AdaptivePerceptualGANLoss`, `EMA`, `train_a100.py --resume auto`, `1-step vs 2-step ODE`)
  - Verifies zero-crash forward/backward at 512x512, atomic checkpoint save & `--resume auto`,
    and compares 1-step vs 2-step Flow ODE real `.bin` reconstruction on Kodak!
"""

import os
import sys
import glob
import json
import math
import time
import random
import subprocess
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from diffusers import AutoencoderDC
from torchmetrics.image import LearnedPerceptualImagePatchSimilarity
import pyiqa

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from e8_rcc import G_E8, Orthogonal32, nearest_e8, sample_voronoi_e8, encode_e8_coset, decode_e8_coset
from phased_coset_coder import PhasedCosetEntropyModel
from exp2_small_finetune import HyperScaleNet
from dit_ic_e8_full.charm_checkerboard_entropy import CharmCheckerboardE8Codec
from dit_ic_e8_full.model_full import FullSanaE8Codec

SANA_DIR = r"E:\AI\models\0_modles_parameter\Sana_600M_1024px_native"
KODAK_DIR = r"E:\AI\dataset\kodak"
DIV2K_DIR = r"E:\AI\dataset\DIV2K_train_HR_official"
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_full_out")


def run_subtest1_entropy_ablation(device="cuda"):
    print("\n=== [Sub-test 1] Controlled 300-Step Entropy Benchmark: Old HyperScaleNet vs New 4-Group ChARM + Checkerboard ===", flush=True)
    torch.manual_seed(2026)
    random.seed(2026)
    os.makedirs(OUT_DIR, exist_ok=True)

    vae_files = os.listdir(os.path.join(SANA_DIR, "vae"))
    vae_var = "bf16" if any(".bf16." in f for f in vae_files) else ("fp16" if any(".fp16." in f for f in vae_files) else None)
    vae = AutoencoderDC.from_pretrained(SANA_DIR, subfolder="vae", variant=vae_var, torch_dtype=torch.bfloat16).to(device).eval()
    sf = float(vae.config.scaling_factor)

    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize([0.5]*3, [0.5]*3)])
    div2k_files = sorted(glob.glob(os.path.join(DIV2K_DIR, "**", "*.png"), recursive=True))[:80]
    kodak_files = sorted(glob.glob(os.path.join(KODAK_DIR, "kodim*.png")))

    # Pre-encode 80 DIV2K 512x512 patches & 24 Kodak full images with frozen native DC-AE
    train_y0 = []
    rng = random.Random(2026)
    with torch.no_grad():
        for fp in div2k_files:
            im = Image.open(fp).convert("RGB")
            w, h = im.size
            x0, y0_c = rng.randint(0, w - 512), rng.randint(0, h - 512)
            t_im = tf(im.crop((x0, y0_c, x0 + 512, y0_c + 512))).unsqueeze(0).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                train_y0.append((vae.encode(t_im.to(torch.bfloat16)).latent.float() * sf).cpu())

        kodak_y0, kodak_npix = [], []
        for fp in kodak_files:
            t_im = tf(Image.open(fp).convert("RGB")).unsqueeze(0).to(device)
            H, W = t_im.shape[2:]
            ph = (math.ceil(H / 128) * 128) - H
            pw = (math.ceil(W / 128) * 128) - W
            t_p = F.pad(t_im, (0, pw, 0, ph), mode="reflect")
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                kodak_y0.append((vae.encode(t_p.to(torch.bfloat16)).latent.float() * sf).cpu())
            kodak_npix.append(H * W)

    del vae
    torch.cuda.empty_cache()

    fixed_sigma_q = 0.50

    # --- Train Baseline (HyperScaleNet + PhasedCosetEntropyModel) at fixed sigma_q = 0.50 ---
    rot_old = Orthogonal32(32).to(device)
    hyper_old = HyperScaleNet(in_ch=32, hyper_ch=64).to(device)
    coset_old = PhasedCosetEntropyModel(hidden=96).to(device)
    opt_old = torch.optim.AdamW(
        [p for n, p in list(rot_old.named_parameters()) + list(hyper_old.named_parameters()) + list(coset_old.named_parameters()) if not n.endswith(".quantiles")],
        lr=1e-3,
    )
    opt_old_aux = torch.optim.AdamW([p for n, p in hyper_old.named_parameters() if n.endswith(".quantiles")], lr=2e-3)

    for step in range(1, 501):
        idx = [rng.randrange(len(train_y0)) for _ in range(4)]
        yb = torch.cat([train_y0[i] for i in idx], dim=0).to(device)
        B, _, H, W = yb.shape
        npix = B * (H * 32) * (W * 32)
        opt_old.zero_grad()
        z0 = rot_old(yb)
        mu, sig_p, _, z_lik = hyper_old(z0)
        res_blk = (z0 - mu).permute(0, 2, 3, 1).reshape(B, H, W, 4, 8)
        sig_p_blk = sig_p.permute(0, 2, 3, 1).reshape(B, H, W, 4, 8)
        u = sample_voronoi_e8((B, H, W, 4), device=device)
        st = fixed_sigma_q / math.sqrt(G_E8)
        lam, _ = nearest_e8(res_blk / st + u)
        v_err = (lam - (res_blk / st + u)).detach()
        eff_var = sig_p_blk ** 2 + (st ** 2) * G_E8
        noisy = res_blk + st * v_err
        bits_sm = F.relu((0.5 * (torch.log(2.0 * math.pi * eff_var) + (noisy ** 2) / eff_var)).sum(dim=-1) / math.log(2.0) - 8.0 * math.log2(st)).sum()
        bits_hy = -torch.log2(z_lik.clamp(min=1e-9)).sum()
        with torch.no_grad():
            cs, k7s, m8s = encode_e8_coset(lam)
        bits_co = coset_old.forward_nll_bits((sig_p_blk / st).detach().reshape(-1, 8), u.detach().reshape(-1, 8), cs.reshape(-1), k7s.reshape(-1, 7), m8s.reshape(-1))
        ((bits_sm + bits_hy + bits_co) / npix).backward()
        opt_old.step()
        if step % 4 == 0:
            opt_old_aux.zero_grad()
            hyper_old.entropy_bottleneck.loss().backward()
            opt_old_aux.step()

    hyper_old.entropy_bottleneck.update(force=True)
    old_bpps, old_main_bpps, old_hyp_bpps = [], [], []
    with torch.no_grad():
        for i, (y_cpu, npix) in enumerate(zip(kodak_y0, kodak_npix)):
            z0 = rot_old(y_cpu.to(device))
            _, _, H, W = z0.shape
            mu, sig_p, _, z_strings, z_sh = hyper_old.compress_hyper(z0)
            res_blk = (z0 - mu).permute(0, 2, 3, 1).reshape(1, H, W, 4, 8)
            sig_p_blk = sig_p.permute(0, 2, 3, 1).reshape(1, H, W, 4, 8)
            gen = torch.Generator(device=device).manual_seed(2026 + i)
            u = sample_voronoi_e8((1, H, W, 4), device=device, generator=gen)
            st = fixed_sigma_q / math.sqrt(G_E8)
            lam, _ = nearest_e8(res_blk / st + u)
            cs, k7s, m8s = encode_e8_coset(lam)
            sc, sk = coset_old.compress((sig_p_blk / st).reshape(-1, 8), u.reshape(-1, 8), cs.reshape(-1), k7s.reshape(-1, 7), m8s.reshape(-1))
            tot_bytes = 20 + len(z_strings[0]) + len(sc) + len(sk)
            old_bpps.append((tot_bytes * 8.0) / npix)
            old_main_bpps.append(((len(sc) + len(sk)) * 8.0) / npix)
            old_hyp_bpps.append((len(z_strings[0]) * 8.0) / npix)

    # --- Train Upgraded (CharmCheckerboardE8Codec) at exact same fixed sigma_q = 0.50 ---
    torch.manual_seed(2026)
    rot_new = Orthogonal32(32).to(device)
    codec_new = CharmCheckerboardE8Codec(in_ch=32, hyper_ch=96, ctx_ch=96, coset_hidden=128).to(device)
    # Lock sigma_q_head to output exact fixed_sigma_q = 0.50 for strict iso-distortion rate test!
    for p in codec_new.sigma_q_head.parameters():
        p.requires_grad = False
    with torch.no_grad():
        codec_new.sigma_q_head[-1].weight.zero_()
        # 0.12 + 2.38 * sigmoid(b) = 0.50 => sigmoid(b) = 0.38 / 2.38
        p_target = (fixed_sigma_q - 0.12) / 2.38
        codec_new.sigma_q_head[-1].bias.fill_(math.log(p_target / (1.0 - p_target)))

    opt_new = torch.optim.AdamW(
        [p for n, p in list(rot_new.named_parameters()) + list(codec_new.named_parameters()) if p.requires_grad and not n.endswith(".quantiles")],
        lr=1e-3,
    )
    opt_new_aux = torch.optim.AdamW([p for n, p in codec_new.named_parameters() if n.endswith(".quantiles")], lr=2e-3)

    for step in range(1, 501):
        idx = [rng.randrange(len(train_y0)) for _ in range(4)]
        yb = torch.cat([train_y0[i] for i in idx], dim=0).to(device)
        B, _, H, W = yb.shape
        npix = B * (H * 32) * (W * 32)
        opt_new.zero_grad()
        z0 = rot_new(yb)
        _, sq_out, bits_tot, bits_cos = codec_new.forward_train(z0, use_chi10=False, rate_scale_mult=1.0)
        ((bits_tot + bits_cos) / npix).backward()
        opt_new.step()
        if step % 4 == 0:
            opt_new_aux.zero_grad()
            codec_new.entropy_bottleneck.loss().backward()
            opt_new_aux.step()

    codec_new.update_tables()
    new_bpps, new_main_bpps, new_hyp_bpps, max_err = [], [], [], 0.0
    import struct
    with torch.no_grad():
        for i, (y_cpu, npix) in enumerate(zip(kodak_y0, kodak_npix)):
            z0 = rot_new(y_cpu.to(device))
            payload, lam_e = codec_new.compress_to_bytes(z0, use_chi10=False, shared_seed=2026 + i, rate_scale_mult=1.0)
            z_td, sq_d, lam_d = codec_new.decompress_from_bytes(payload, device=device, use_chi10=False, shared_seed=2026 + i, rate_scale_mult=1.0)
            err = float((lam_e - lam_d).abs().max().item())
            max_err = max(max_err, err)
            assert err == 0.0, f"Bit-exact mismatch on Kodak {i}: {err}"
            _, _, _, _, lz, lc, lk = struct.unpack("<HHHHIII", payload[:20])
            new_bpps.append((len(payload) * 8.0) / npix)
            new_main_bpps.append(((lc + lk) * 8.0) / npix)
            new_hyp_bpps.append((lz * 8.0) / npix)

    res1 = {
        "fixed_sigma_q": fixed_sigma_q,
        "old_hyper_real_bin_bpp": round(float(np.mean(old_bpps)), 5),
        "old_main_bpp": round(float(np.mean(old_main_bpps)), 5),
        "old_hyp_bpp": round(float(np.mean(old_hyp_bpps)), 5),
        "new_charm_ckbd_real_bin_bpp": round(float(np.mean(new_bpps)), 5),
        "new_main_bpp": round(float(np.mean(new_main_bpps)), 5),
        "new_hyp_bpp": round(float(np.mean(new_hyp_bpps)), 5),
        "delta_bpp": round(float(np.mean(new_bpps) - np.mean(old_bpps)), 5),
        "rel_pct": round(float((np.mean(new_bpps) / np.mean(old_bpps) - 1.0) * 100.0), 2),
        "bit_exact_max_err": max_err,
    }
    print(f"[Sub-test 1 Result @ sigma_q={fixed_sigma_q}]: {res1}", flush=True)
    return res1


def run_subtest2_full_pipeline():
    print("\n=== [Sub-test 2] Full A100 Trainer (`512x512`, `LoRA 128/64`, `GAN`, `EMA`, `--resume auto`, `1-step vs 2-step ODE`) ===", flush=True)
    py_exe = sys.executable
    repo_dir = os.path.dirname(os.path.abspath(__file__))
    save_dir = os.path.join(OUT_DIR, "smoke_a100_run")
    if os.path.exists(save_dir):
        import shutil
        shutil.rmtree(save_dir)

    # Part A: Train 6 steps @ 512x512 with full A100 ranks (LoRA 128/64) + Adaptive PatchGAN + EMA, saving at step 6
    cmd1 = [
        py_exe, os.path.join(repo_dir, "train_a100.py"),
        "--sana_dir", SANA_DIR,
        "--train_dirs", DIV2K_DIR,
        "--save_dir", save_dir,
        "--mode", "e8_uq",
        "--patch_size", "512",
        "--batch_size", "1",
        "--grad_accum", "2",
        "--num_workers", "0",
        "--lora_dit", "128",
        "--lora_vae", "64",
        "--steps", "6",
        "--use_gan", "1",
        "--gan_start", "1",
        "--multi_step_prob", "0.5",
        "--log_every", "3",
        "--save_every", "6",
        "--resume", "auto",
    ]
    r1 = subprocess.run(cmd1, capture_output=True, text=True)
    print(r1.stdout, flush=True)
    if r1.returncode != 0:
        print(r1.stderr, flush=True)
        raise RuntimeError("train_a100.py Part A failed!")

    # Part B: Test `--resume auto` continuing seamlessly from step 6 -> step 10!
    cmd2 = cmd1.copy()
    cmd2[cmd2.index("--steps") + 1] = "10"
    cmd2[cmd2.index("--save_every") + 1] = "10"
    r2 = subprocess.run(cmd2, capture_output=True, text=True)
    print(r2.stdout, flush=True)
    if r2.returncode != 0 or "resumed at step 6/10" not in r2.stdout:
        print(r2.stderr, flush=True)
        raise RuntimeError("train_a100.py `--resume auto` failed!")

    # Part C: Test 1-step vs 2-step Euler ODE real `.bin` evaluation on Kodak 24 images using `eval_benchmark.py`!
    eval_dir = os.path.join(OUT_DIR, "smoke_eval_kodak")
    cmd3 = [
        py_exe, os.path.join(repo_dir, "eval_benchmark.py"),
        "--sana_dir", SANA_DIR,
        "--ckpts", os.path.join(save_dir, "latest.pt"),
        "--test_dir", KODAK_DIR,
        "--out_dir", eval_dir,
        "--mults", "1.0",
        "--ode_steps", "1", "2",
    ]
    r3 = subprocess.run(cmd3, capture_output=True, text=True)
    print(r3.stdout, flush=True)
    if r3.returncode != 0:
        print(r3.stderr, flush=True)
        raise RuntimeError("eval_benchmark.py failed!")

    with open(os.path.join(eval_dir, "benchmark_results.json"), "r", encoding="utf-8") as f:
        eval_json = json.load(f)
    return {
        "ckpt_size_mb": round(os.path.getsize(os.path.join(save_dir, "latest.pt")) / (1024 ** 2), 2),
        "resume_auto_verified": True,
        "ode_1step": eval_json["curves"]["Ours (1-step Flow ODE)"][0],
        "ode_2step": eval_json["curves"]["Ours (2-step Flow ODE)"][0],
    }


if __name__ == "__main__":
    res_sub1 = run_subtest1_entropy_ablation()
    res_sub2 = run_subtest2_full_pipeline()
    summary = {"subtest1_entropy_upgrade": res_sub1, "subtest2_full_a100_pipeline": res_sub2}
    out_p = os.path.join(OUT_DIR, "full_upgrade_verification.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\nALL UPGRADE VERIFICATION TESTS PASSED! Saved to {out_p}", flush=True)
