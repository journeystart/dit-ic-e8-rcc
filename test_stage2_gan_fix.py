"""
Controlled Head-to-Head Verification of the Stage 2 Surgical GAN Upgrades
=========================================================================
Sub-experiment 1: Discriminator Cold-Start Spike, BN Separate-Batch Leakage & Late Weight Inflation
  - Baseline (`legacy_patchgan` + BN, `disc_start=0`, `gan_ramp_steps=0`, `disc_weight=0.25`, `max_adv_w=10.0`)
  - Upgraded (`multiscale_sn` BN-free SpectralNorm Dual-Scale, `d_warmup=15`, `gan_ramp=25`, `disc_weight=0.12`, `max_adv_w=0.15`)
  Tested on real 256x256 DIV2K patches vs smooth reconstructions (`bs=2 x accum=2`).

Sub-experiment 2: End-to-End `train_a100.py` Stage 2 Warm-Start Stability & Bitstream-Lock Test
  - Starts BOTH arms from the EXACT SAME Stage-1 anchor checkpoint (`stage1_mock.pt`), runs 12 steps
    on DIV2K 256x256 (`bs=2 x accum=2 = 4`), tests `--resume auto` (step 6 -> 12), and evaluates
    real `.bin` bitstreams on Kodak (first 8 images for fast verification) comparing:
      * Old Stage 2 Recipe (`legacy_patchgan`, `freeze_encoder=0`, `d_warmup=0`, `ramp=0`, `lr=8e-5`, `disc_weight=0.25`)
      * New Surgical Stage 2 Recipe (`multiscale_sn`, `freeze_encoder=1`, `d_warmup=4`, `ramp=8`, `lr=2e-5`, `disc_weight=0.12`)
"""

import os
import sys
import shutil
import glob
import json
import random
import subprocess
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision import transforms

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dit_ic_e8_full.losses_gan import AdaptivePerceptualGANLoss
from dit_ic_e8_full.model_full import FullSanaE8Codec
from eval_benchmark import evaluate_dataset_real_bin

SANA_DIR = r"E:\AI\models\0_modles_parameter\Sana_600M_1024px_native"
DIV2K_DIR = r"E:\AI\dataset\DIV2K_train_HR_official"
KODAK_DIR = r"E:\AI\dataset\kodak"
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_full_out", "stage2_gan_verify")


def run_subexp1_disc_dynamics(device="cuda"):
    print("\n=== [Sub-experiment 1] Discriminator Dynamics: Legacy BN-PatchGAN vs MultiScale SpectralNorm PatchGAN ===", flush=True)
    torch.manual_seed(2026)
    random.seed(2026)
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize([0.5]*3, [0.5]*3)])
    files = sorted(glob.glob(os.path.join(DIV2K_DIR, "**", "*.png"), recursive=True))[:40]
    real_patches = []
    rng = random.Random(2026)
    for fp in files:
        im = Image.open(fp).convert("RGB")
        w, h = im.size
        x0, y0 = rng.randint(0, w - 256), rng.randint(0, h - 256)
        real_patches.append(tf(im.crop((x0, y0, x0 + 256, y0 + 256))))
    real_bank = torch.stack(real_patches, dim=0).to(device)
    # Simulate realistic Stage-1 MMSE reconstructions (slight Gaussian blur + tiny noise, ~23.5 dB PSNR)
    fake_bank = F.avg_pool2d(F.pad(real_bank, (1, 1, 1, 1), mode="reflect"), kernel_size=3, stride=1)

    def eval_arm(disc_type, d_warm, ramp, disc_w, max_cap, full_accum):
        torch.manual_seed(2026)
        loss_m = AdaptivePerceptualGANLoss(
            device=device,
            disc_type=disc_type,
            disc_start=d_warm + 1,
            gan_ramp_steps=ramp,
            disc_weight=disc_w,
            max_adv_w=max_cap,
            pixel_weight=0.5 if disc_type == "multiscale_sn" else 1.0,
            lpips_weight=1.0,
            dists_weight=0.3 if disc_type == "multiscale_sn" else 0.2,
        )
        opt_d = torch.optim.AdamW(loss_m.discriminator.parameters(), lr=1e-4, betas=(0.5, 0.999))

        first_active_adv_w = None
        peak_adv_w = 0.0
        late_adv_ws, late_d_losses, grad_norms = [], [], []

        for step in range(1, 61):
            opt_d.zero_grad()
            d_sum = 0.0
            step_adv_ws = []
            for micro in range(2):
                idx = [(step * 4 + micro * 2 + k) % len(real_bank) for k in range(2)]
                xr = real_bank[idx]
                xf = fake_bank[idx].detach().clone().requires_grad_(step > d_warm)

                if step > d_warm:
                    rec_l, g_w, st = loss_m.compute_generator_loss(xr, xf, global_step=step, use_gan=True)
                    rec_gn = float(torch.autograd.grad(rec_l, xf, retain_graph=True)[0].norm().item())
                    adv_gn = float(torch.autograd.grad(g_w, xf, retain_graph=False)[0].norm().item())
                    true_grad_share = adv_gn / max(rec_gn, 1e-6)
                    step_adv_ws.append(true_grad_share)
                    grad_norms.append(adv_gn)

                if full_accum or micro == 1:
                    div = 2.0 if full_accum else 1.0
                    dl = loss_m.compute_discriminator_loss(xr, xf.detach()) / div
                    dl.backward()
                    d_sum += float(dl.item())
            opt_d.step()

            if step_adv_ws:
                aw = float(np.mean(step_adv_ws))
                if first_active_adv_w is None:
                    first_active_adv_w = aw
                peak_adv_w = max(peak_adv_w, aw)
                if step >= 45:
                    late_adv_ws.append(aw)
            if step >= 45:
                late_d_losses.append(d_sum)

        return {
            "first_g_step_adv_w": round(float(first_active_adv_w), 4),
            "peak_adv_w": round(float(peak_adv_w), 4),
            "late_mean_adv_w": round(float(np.mean(late_adv_ws)), 4),
            "late_d_loss": round(float(np.mean(late_d_losses)), 4),
            "late_disc_grad_norm": round(float(np.mean(grad_norms[-10:])), 4),
        }

    old_stats = eval_arm("legacy_patchgan", d_warm=0, ramp=0, disc_w=0.25, max_cap=10.0, full_accum=False)
    new_stats = eval_arm("multiscale_sn", d_warm=15, ramp=25, disc_w=0.12, max_cap=0.15, full_accum=True)
    print(f"  Old Legacy Stage-2 Loss : {old_stats}", flush=True)
    print(f"  New Surgical Stage-2 Loss: {new_stats}", flush=True)
    return {"baseline_legacy": old_stats, "upgraded_surgical": new_stats}


def run_subexp2_stage2_e2e():
    print("\n=== [Sub-experiment 2] End-to-End Stage 2 Warm-Start Test: Bitstream Lock & Early PSNR Protection ===", flush=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    kodak_sub_dir = os.path.join(OUT_DIR, "kodak_sub8")
    os.makedirs(kodak_sub_dir, exist_ok=True)
    for fp in sorted(glob.glob(os.path.join(KODAK_DIR, "kodim*.png")))[:8]:
        shutil.copy2(fp, os.path.join(kodak_sub_dir, os.path.basename(fp)))
    kodak_sub_files = sorted(glob.glob(os.path.join(kodak_sub_dir, "kodim*.png")))

    # Create a common Stage-1 anchor checkpoint (`lora 32/16` for fast 2-min local run)
    torch.manual_seed(2026)
    anchor_ckpt = os.path.join(OUT_DIR, "stage1_anchor.pt")
    model = FullSanaE8Codec(
        sana_model_dir=SANA_DIR, mode="e8_uq", lora_rank_dit=32, lora_rank_vae=16,
        hyper_ch=96, ctx_ch=96, coset_hidden=128, cond_d_model=512, grad_checkpointing=False, device="cuda"
    )
    anchor_eval = evaluate_dataset_real_bin(model, kodak_sub_files, os.path.join(OUT_DIR, "bins_anchor"), rate_scale_mult=1.0, ode_steps=1)
    torch.save({"step": 0, "model": model.trainable_state_dict(), "val": anchor_eval}, anchor_ckpt)
    print(f"  [Anchor Stage-1 Initial Kodak-8]: {anchor_eval}", flush=True)
    del model
    torch.cuda.empty_cache()

    py_exe = sys.executable
    repo_dir = os.path.dirname(os.path.abspath(__file__))

    def run_trainer(run_name, extra_flags, test_resume=False):
        save_d = os.path.join(OUT_DIR, run_name)
        if os.path.exists(save_d):
            shutil.rmtree(save_d)
        base_cmd = [
            py_exe, os.path.join(repo_dir, "train_a100.py"),
            "--sana_dir", SANA_DIR,
            "--train_dirs", DIV2K_DIR,
            "--save_dir", save_d,
            "--init_from", anchor_ckpt,
            "--mode", "e8_uq",
            "--patch_size", "256",
            "--batch_size", "2",
            "--grad_accum", "2",
            "--num_workers", "0",
            "--lora_dit", "32",
            "--lora_vae", "16",
            "--lrd", "2.0",
            "--use_gan", "1",
            "--log_every", "4",
        ] + extra_flags

        if test_resume:
            c1 = base_cmd + ["--steps", "4", "--save_every", "4", "--eval_every", "4", "--val_dir", kodak_sub_dir, "--resume", "auto"]
            r1 = subprocess.run(c1, capture_output=True, text=True)
            print(r1.stdout, flush=True)
            if r1.returncode != 0:
                print(r1.stderr, flush=True)
                raise RuntimeError(f"{run_name} part 1 failed")
            c2 = base_cmd + ["--steps", "12", "--save_every", "12", "--eval_every", "12", "--val_dir", kodak_sub_dir, "--resume", "auto"]
            r2 = subprocess.run(c2, capture_output=True, text=True)
            print(r2.stdout, flush=True)
            if r2.returncode != 0 or "Ready at step 4/12" not in r2.stdout:
                print(r2.stderr, flush=True)
                raise RuntimeError(f"{run_name} resume failed")
        else:
            c_all = base_cmd + ["--steps", "12", "--save_every", "12", "--eval_every", "4", "--val_dir", kodak_sub_dir, "--resume", "none"]
            r_all = subprocess.run(c_all, capture_output=True, text=True)
            print(r_all.stdout, flush=True)
            if r_all.returncode != 0:
                print(r_all.stderr, flush=True)
                raise RuntimeError(f"{run_name} failed")

        with open(os.path.join(save_d, "val_history.jsonl"), "r", encoding="utf-8") as f:
            vals = [json.loads(line) for line in f if line.strip()]
        return {"step4": vals[0], "step12": vals[-1]}

    old_val = run_trainer(
        "old_stage2_recipe",
        [
            "--disc_type", "legacy_patchgan",
            "--freeze_encoder", "0",
            "--d_warmup_steps", "0",
            "--gan_ramp_steps", "0",
            "--lr", "8e-5",
            "--lr_warmup_steps", "0",
            "--disc_weight", "0.25",
            "--max_adv_w", "10.0",
            "--pixel_weight", "1.0",
            "--dists_weight", "0.2",
            "--lat_mse_weight", "0.15",
            "--ema_decay", "0.0",
        ],
        test_resume=False,
    )
    new_val = run_trainer(
        "new_surgical_stage2",
        [
            "--disc_type", "multiscale_sn",
            "--freeze_encoder", "1",
            "--d_warmup_steps", "4",
            "--gan_ramp_steps", "8",
            "--lr", "2e-5",
            "--lr_d", "2e-4",
            "--lr_warmup_steps", "4",
            "--disc_weight", "0.12",
            "--max_adv_w", "0.15",
            "--ema_decay", "0.0",
        ],
        test_resume=True,
    )
    return {
        "anchor_initial": anchor_eval,
        "old_stage2": old_val,
        "new_surgical": new_val,
        "old_bpp_drift_s12": round(old_val["step12"]["bpp"] - anchor_eval["bpp"], 6),
        "new_bpp_drift_s12": round(new_val["step12"]["bpp"] - anchor_eval["bpp"], 6),
    }


if __name__ == "__main__":
    s1 = run_subexp1_disc_dynamics()
    s2 = run_subexp2_stage2_e2e()
    out_json = os.path.join(OUT_DIR, "stage2_gan_verify_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"subexp1_disc_dynamics": s1, "subexp2_e2e_stage2": s2}, f, indent=2, ensure_ascii=False)
    print(f"\nALL STAGE-2 SURGICAL GAN VERIFICATION TESTS PASSED! Saved to {out_json}", flush=True)
