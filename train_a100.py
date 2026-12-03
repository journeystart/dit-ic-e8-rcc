"""
Full-Strength A100 Trainer for Flow-Aligned E8 Lattice Image Compression (`train_a100.py`)
==========================================================================================
Features engineered for Google Colab A100 / Blackwell / Linux GPU Servers:
  - Two-Stage Surgical GAN Refinement & Multi-Rate Warm-Start Support:
      * Stage 1 (No-GAN Warmup):
          `--use_gan 0 --steps 20000 --lr 1e-4`
      * Stage 2 (Surgical Multi-Scale SpectralNorm GAN Refinement, Bitstream-Locked):
          `--use_gan 1 --freeze_encoder 1 --d_warmup_steps 500 --gan_ramp_steps 1000`
          `--lr 2e-5 --lr_d 1e-4 --disc_weight 0.12 --max_adv_w 0.15 --steps 5000 --init_from <stage1/best_kodak.pt>`
      * Multi-Rate Sweep (Encoder Unlocked):
          `--use_gan 1 --freeze_encoder 0 --lrd <new_lrd> --steps 6000 --init_from <best_kodak.pt>`
  - Atomic Crash-Safe Resume (`--resume auto`) + W&B (`--use_wandb 1`) + SwanLab (`--use_swanlab 1`)
  - Full `grad_accum` Discriminator Gradient Accumulation (no micro-batch starvation!)
"""

import os
import gc
import math
import glob
import json
import time
import random
import argparse
from typing import List

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from dit_ic_e8_full.model_full import FullSanaE8Codec, TrainableEMA
from dit_ic_e8_full.losses_gan import AdaptivePerceptualGANLoss
from eval_benchmark import evaluate_dataset_real_bin


class HighResPatchDataset(Dataset):
    def __init__(self, image_dirs: List[str], patch_size: int = 512):
        self.patch_size = patch_size
        exts = ("*.png", "*.PNG", "*.jpg", "*.JPG", "*.jpeg", "*.JPEG", "*.webp")
        files = []
        for d in image_dirs:
            for ext in exts:
                files.extend(glob.glob(os.path.join(d, "**", ext), recursive=True))
        self.files = sorted(list(set(files)))
        if len(self.files) == 0:
            raise RuntimeError(f"No training images found in {image_dirs}")
        self.tf = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ])

    def __len__(self) -> int:
        return max(len(self.files), 100000)

    def __getitem__(self, idx: int) -> torch.Tensor:
        for _ in range(5):
            fp = self.files[random.randrange(len(self.files))]
            try:
                with Image.open(fp) as im:
                    im = im.convert("RGB")
                    w, h = im.size
                    ps = self.patch_size
                    if w < ps or h < ps:
                        scale = max(ps / float(w), ps / float(h))
                        im = im.resize((max(ps, int(round(w * scale))), max(ps, int(round(h * scale)))), Image.BICUBIC)
                        w, h = im.size
                    x0 = random.randint(0, w - ps)
                    y0 = random.randint(0, h - ps)
                    crop = im.crop((x0, y0, x0 + ps, y0 + ps))
                    if random.random() < 0.5:
                        crop = crop.transpose(Image.FLIP_LEFT_RIGHT)
                    if random.random() < 0.2:
                        crop = crop.transpose(Image.FLIP_TOP_BOTTOM)
                    return self.tf(crop)
            except Exception:
                continue
        return torch.zeros((3, self.patch_size, self.patch_size), dtype=torch.float32)


def atomic_save_ckpt(payload: dict, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = path + ".tmp"
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def seed_everything(seed: int = 2026):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def set_generator_lr(opt_g: torch.optim.Optimizer, base_lr: float, active_g_step: int, total_g_steps: int, warmup_steps: int):
    """Linear warmup + Cosine annealing over active generator steps (after d_warmup_steps)."""
    if active_g_step <= 0:
        lr_now = 0.0
    elif warmup_steps > 0 and active_g_step <= warmup_steps:
        lr_now = base_lr * (float(active_g_step) / float(warmup_steps))
    else:
        prog = float(active_g_step - warmup_steps) / float(max(1, total_g_steps - warmup_steps))
        prog = min(max(prog, 0.0), 1.0)
        eta_min = base_lr * 0.1
        lr_now = eta_min + 0.5 * (base_lr - eta_min) * (1.0 + math.cos(math.pi * prog))
    for pg in opt_g.param_groups:
        pg["lr"] = lr_now
    return lr_now


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sana_dir", type=str, required=True, help="Path to native Sana_600M_1024px_diffusers")
    parser.add_argument("--train_dirs", type=str, nargs="+", required=True, help="Local SSD training image folders")
    parser.add_argument("--val_dir", type=str, default="", help="Optional Kodak PNG folder for periodic .bin eval")
    parser.add_argument("--save_dir", type=str, required=True, help="Checkpoint output folder")

    parser.add_argument("--mode", type=str, default="e8_uq", choices=["e8_uq", "e8_chi10", "sq_baseline"])
    parser.add_argument("--patch_size", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--num_workers", type=int, default=4)

    parser.add_argument("--lora_dit", type=int, default=128)
    parser.add_argument("--lora_vae", type=int, default=64)
    parser.add_argument("--hyper_ch", type=int, default=96)
    parser.add_argument("--ctx_ch", type=int, default=96)
    parser.add_argument("--coset_hidden", type=int, default=128)
    parser.add_argument("--cond_d_model", type=int, default=512)
    parser.add_argument("--grad_ckpt", type=int, default=1)

    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--lr", type=float, default=1.0e-4, help="Generator peak learning rate (recommend 2e-5 for Stage 2 GAN)")
    parser.add_argument("--lr_d", type=float, default=1.0e-4, help="Discriminator learning rate")
    parser.add_argument("--lr_warmup_steps", type=int, default=200, help="Generator linear LR warmup steps")
    parser.add_argument("--lrd", type=float, default=2.0, help="Rate-distortion Lagrange multiplier on BPP")

    # Stage 2 Surgical GAN & Encoder-Lock Controls
    parser.add_argument("--use_gan", type=int, default=0, help="0 for Stage 1 warmup, 1 for Stage 2 GAN")
    parser.add_argument("--disc_type", type=str, default="multiscale_sn", choices=["multiscale_sn", "legacy_patchgan"])
    parser.add_argument("--freeze_encoder", type=int, default=0, help="Set 1 in Stage 2 to 100% lock Stage 1 bitstream & BPP")
    parser.add_argument("--d_warmup_steps", type=int, default=500, help="Train D-only (freeze G) for first N steps when use_gan=1")
    parser.add_argument("--gan_start", type=int, default=0, help="Extra step offset before enabling G adversarial loss")
    parser.add_argument("--gan_ramp_steps", type=int, default=1000, help="Linear ramp-up steps for disc_weight after D-warmup")
    parser.add_argument("--disc_weight", type=float, default=0.12, help="Target adversarial balance factor")
    parser.add_argument("--max_adv_w", type=float, default=0.15, help="Hard upper safety cap on adaptive adv_w")

    # Adaptive R-D-P Loss Weights (-1 = smart stage-aware defaults)
    parser.add_argument("--pixel_weight", type=float, default=-1.0, help="Default 1.0 in Stage 1, 0.5 in Stage 2 GAN")
    parser.add_argument("--dists_weight", type=float, default=-1.0, help="Default 0.2 in Stage 1, 0.3 in Stage 2 GAN")
    parser.add_argument("--lat_mse_weight", type=float, default=-1.0, help="Default 0.15 in Stage 1, 0.0 in Stage 2 GAN (unlocks FID!)")

    parser.add_argument("--multi_step_prob", type=float, default=0.15, help="Prob of 2-step ODE consistency step")
    parser.add_argument("--ema_decay", type=float, default=0.999)

    parser.add_argument("--log_every", type=int, default=100)
    parser.add_argument("--save_every", type=int, default=1000)
    parser.add_argument("--eval_every", type=int, default=2000)
    parser.add_argument("--resume", type=str, default="auto", help="'auto', 'none', or path to checkpoint")
    parser.add_argument("--init_from", type=str, default="", help="Warm-start weights only (Stage1 -> Stage2 or new lrd)")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--use_wandb", type=int, default=0, help="Set 1 to log live curves to Weights & Biases")
    parser.add_argument("--wandb_project", type=str, default="dit-ic-e8-rcc")
    parser.add_argument("--wandb_name", type=str, default="")
    parser.add_argument("--use_swanlab", type=int, default=0, help="Set 1 to log live curves to SwanLab (swanlab.cn)")
    parser.add_argument("--swanlab_project", type=str, default="dit-ic-e8-rcc")
    parser.add_argument("--swanlab_name", type=str, default="")
    args = parser.parse_args()

    # Resolve smart stage-aware defaults
    pix_w = (0.5 if bool(args.use_gan) else 1.0) if args.pixel_weight < 0 else args.pixel_weight
    dists_w = (0.3 if bool(args.use_gan) else 0.2) if args.dists_weight < 0 else args.dists_weight
    lat_w = (0.0 if bool(args.use_gan) else 0.15) if args.lat_mse_weight < 0 else args.lat_mse_weight
    eff_d_warmup = int(args.d_warmup_steps) if bool(args.use_gan) else 0
    eff_disc_start = max(int(args.gan_start), eff_d_warmup + 1)

    seed_everything(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    os.makedirs(args.save_dir, exist_ok=True)

    dataset = HighResPatchDataset(args.train_dirs, patch_size=args.patch_size)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=(args.num_workers > 0),
    )
    data_iter = iter(loader)

    val_files = sorted(glob.glob(os.path.join(args.val_dir, "*.png"))) if args.val_dir and os.path.isdir(args.val_dir) else []
    print(
        f"[A100 Trainer] mode={args.mode} | images={len(dataset.files)} | patch={args.patch_size} | "
        f"bs={args.batch_size}x{args.grad_accum}={args.batch_size * args.grad_accum} | lrd={args.lrd} | "
        f"use_gan={args.use_gan} (disc={args.disc_type}, freeze_enc={args.freeze_encoder}, "
        f"d_warm={eff_d_warmup}, ramp={args.gan_ramp_steps}, pix_w={pix_w}, lat_w={lat_w})",
        flush=True,
    )

    model = FullSanaE8Codec(
        sana_model_dir=args.sana_dir,
        mode=args.mode,
        lora_rank_dit=args.lora_dit,
        lora_rank_vae=args.lora_vae,
        hyper_ch=args.hyper_ch,
        ctx_ch=args.ctx_ch,
        coset_hidden=args.coset_hidden,
        cond_d_model=args.cond_d_model,
        grad_checkpointing=bool(args.grad_ckpt),
        device="cuda",
    )

    start_step = 0
    best_rd_score = float("inf")
    wandb_run_id = None
    latest_ckpt = os.path.join(args.save_dir, "latest.pt")
    resumed_ckpt = None

    # 1. Load initial / resumed model weights FIRST before freezing encoder & building EMA/Optimizers
    if args.resume == "auto" and os.path.isfile(latest_ckpt):
        print(f"[Resume] Restoring full training state from {latest_ckpt} ...", flush=True)
        resumed_ckpt = torch.load(latest_ckpt, map_location="cpu", weights_only=False)
        model.load_trainable_state_dict(resumed_ckpt["model"])
        start_step = int(resumed_ckpt["step"])
        best_rd_score = float(resumed_ckpt.get("best_rd_score", float("inf")))
        wandb_run_id = resumed_ckpt.get("wandb_run_id", None)
    elif args.resume not in ("auto", "none", "") and os.path.isfile(args.resume):
        resumed_ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_trainable_state_dict(resumed_ckpt["model"])
        start_step = int(resumed_ckpt.get("step", 0))
        print(f"[Resume] Loaded explicit checkpoint {args.resume} @ step {start_step}", flush=True)
    elif args.init_from and os.path.isfile(args.init_from):
        print(f"[Warm-Start] Loading pretrained weights (preferring EMA) from {args.init_from} ...", flush=True)
        ckpt_init = torch.load(args.init_from, map_location="cpu", weights_only=False)
        model.load_trainable_state_dict(ckpt_init["model"])
        if "ema" in ckpt_init:
            with torch.no_grad():
                for n, p in model.named_parameters():
                    if n in ckpt_init["ema"]:
                        p.data.copy_(ckpt_init["ema"][n].to(device=p.device, dtype=p.dtype))

    # 2. Apply encoder freeze if requested (locks Stage 1 bitstream 100%)
    if bool(args.freeze_encoder):
        model.set_encoder_frozen(True)
        print("[Encoder Lock] Froze `rot` + `e8_codec` (bitstream & BPP 100% locked to Stage 1!).", flush=True)

    ema = TrainableEMA(model, decay=args.ema_decay)
    loss_mod = AdaptivePerceptualGANLoss(
        device="cuda",
        disc_type=args.disc_type,
        disc_start=eff_disc_start,
        gan_ramp_steps=args.gan_ramp_steps,
        disc_weight=args.disc_weight,
        max_adv_w=args.max_adv_w,
        pixel_weight=pix_w,
        lpips_weight=1.0,
        dists_weight=dists_w,
    )

    main_params, aux_params = model.get_trainable_param_groups()
    opt_g = torch.optim.AdamW(main_params, lr=args.lr, betas=(0.9, 0.999), weight_decay=1e-4)
    opt_aux = torch.optim.AdamW(aux_params, lr=1.0e-3) if len(aux_params) > 0 else None
    opt_d = torch.optim.AdamW(loss_mod.discriminator.parameters(), lr=args.lr_d, betas=(0.5, 0.999))

    if resumed_ckpt is not None:
        if "ema" in resumed_ckpt:
            ema.load_state_dict(resumed_ckpt["ema"], device="cuda")
        if "opt_g" in resumed_ckpt and args.resume == "auto":
            try:
                opt_g.load_state_dict(resumed_ckpt["opt_g"])
            except Exception as e:
                print(f"[Resume Info] Re-initialized opt_g ({e})", flush=True)
        if opt_aux is not None and "opt_aux" in resumed_ckpt and resumed_ckpt["opt_aux"] is not None:
            try:
                opt_aux.load_state_dict(resumed_ckpt["opt_aux"])
            except Exception:
                pass
        if bool(args.use_gan) and "disc" in resumed_ckpt:
            try:
                loss_mod.discriminator.load_state_dict(resumed_ckpt["disc"])
                if "opt_d" in resumed_ckpt and args.resume == "auto":
                    opt_d.load_state_dict(resumed_ckpt["opt_d"])
            except Exception as e:
                print(f"[Resume Info] Discriminator architecture changed; starting fresh D ({e})", flush=True)
        print(f"[Resume] Ready at step {start_step}/{args.steps}!", flush=True)
        del resumed_ckpt
        gc.collect()

    wandb_run = None
    if bool(args.use_wandb):
        try:
            import wandb
            run_name = args.wandb_name or os.path.basename(os.path.normpath(args.save_dir))
            wandb_run = wandb.init(
                project=args.wandb_project,
                name=run_name,
                id=wandb_run_id,
                resume="allow",
                config=vars(args),
            )
            wandb_run_id = wandb_run.id
            print(f"[W&B] Live dashboard: {wandb_run.url}", flush=True)
        except Exception as e:
            print(f"[W&B Warning] Failed to init wandb ({e}); continuing with local JSONL logs.", flush=True)

    swanlab_run = None
    if bool(args.use_swanlab):
        try:
            import swanlab
            exp_name = args.swanlab_name or os.path.basename(os.path.normpath(args.save_dir))
            swanlab_run = swanlab.init(
                project=args.swanlab_project,
                experiment_name=exp_name,
                config=vars(args),
            )
            print("[SwanLab] Live dashboard initialized!", flush=True)
        except Exception as e:
            print(f"[SwanLab Warning] Failed to init swanlab ({e}); continuing with local JSONL logs.", flush=True)

    model.train()
    t0 = time.perf_counter()
    hist_path = os.path.join(args.save_dir, "train_history.jsonl")

    buf = {"mse": [], "lp": [], "ds": [], "bpp": [], "cos": [], "lat": [], "adv_w": [], "d": []}
    total_active_g_steps = max(1, args.steps - eff_d_warmup)

    for step in range(start_step + 1, args.steps + 1):
        in_d_warmup = bool(args.use_gan) and (step <= eff_d_warmup)

        if not in_d_warmup:
            active_g_step = step - eff_d_warmup
            cur_lr = set_generator_lr(opt_g, args.lr, active_g_step, total_active_g_steps, args.lr_warmup_steps)
            opt_g.zero_grad(set_to_none=True)
        else:
            cur_lr = 0.0

        if bool(args.use_gan):
            opt_d.zero_grad(set_to_none=True)

        d_step_sum = 0.0

        for micro in range(args.grad_accum):
            try:
                xb = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                xb = next(data_iter)
            xb = xb.cuda(non_blocking=True)

            if in_d_warmup:
                # Fast D-only Warmup: G is 100% frozen (no G backward graph!), D sees ALL micro-batches!
                with torch.no_grad():
                    rec_img, bpp_l, coset_l, lat_mse = model(xb, ode_steps=1)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        pix_mse_v = float(nn.functional.mse_loss(rec_img, xb).item())
                        lp_v = float(loss_mod.lpips_fn(rec_img, xb).mean().item())
                        ds_v = float(loss_mod.dists_fn((rec_img * 0.5 + 0.5).clamp(0, 1), (xb * 0.5 + 0.5).clamp(0, 1)).mean().item())

                d_loss = loss_mod.compute_discriminator_loss(xb, rec_img) / float(args.grad_accum)
                d_loss.backward()
                d_step_sum += float(d_loss.item())

                buf["mse"].append(pix_mse_v)
                buf["lp"].append(lp_v)
                buf["ds"].append(ds_v)
                buf["bpp"].append(float(bpp_l.item()))
                buf["cos"].append(float(coset_l.item()))
                buf["lat"].append(float(lat_mse.item()))
                buf["adv_w"].append(0.0)
            else:
                ode_k = 2 if (args.mode != "sq_baseline" and random.random() < args.multi_step_prob) else 1
                rec_img, bpp_l, coset_l, lat_mse = model(xb, ode_steps=ode_k)
                rec_loss, g_adv, stats = loss_mod.compute_generator_loss(
                    xb, rec_img, global_step=step, use_gan=bool(args.use_gan)
                )
                rate_term = 0.0 if model.encoder_frozen else (args.lrd * bpp_l + 1.0 * coset_l)
                lat_term = (lat_w * lat_mse) if lat_w > 0.0 else 0.0
                tot_g = (rec_loss + lat_term + rate_term + g_adv) / float(args.grad_accum)
                tot_g.backward()

                # Full micro-batch discriminator accumulation (D sees 100% of global batch!)
                if bool(args.use_gan):
                    d_loss = loss_mod.compute_discriminator_loss(xb.detach(), rec_img.detach()) / float(args.grad_accum)
                    d_loss.backward()
                    d_step_sum += float(d_loss.item())

                buf["mse"].append(stats["pix_mse"])
                buf["lp"].append(stats["lpips"])
                buf["ds"].append(stats["dists"])
                buf["bpp"].append(float(bpp_l.item()))
                buf["cos"].append(float(coset_l.item()))
                buf["lat"].append(float(lat_mse.item()))
                buf["adv_w"].append(stats["adv_w"])

        if not in_d_warmup:
            torch.nn.utils.clip_grad_norm_(main_params, 2.0)
            opt_g.step()
            ema.update(model)

            if opt_aux is not None and not model.encoder_frozen and step % 4 == 0:
                opt_aux.zero_grad(set_to_none=True)
                model.aux_loss().backward()
                opt_aux.step()

        if bool(args.use_gan):
            torch.nn.utils.clip_grad_norm_(loss_mod.discriminator.parameters(), 2.0)
            opt_d.step()

        buf["d"].append(d_step_sum)

        if step % args.log_every == 0 or step == args.steps:
            dt = time.perf_counter() - t0
            psnr_tr = 10.0 * math.log10(4.0 / max(float(np.mean(buf["mse"])), 1e-8))
            rec = {
                "step": step,
                "phase": "D_WARMUP" if in_d_warmup else "TRAIN",
                "psnr_tr": round(psnr_tr, 3),
                "lpips_tr": round(float(np.mean(buf["lp"])), 4),
                "dists_tr": round(float(np.mean(buf["ds"])), 4),
                "lat_mse": round(float(np.mean(buf["lat"])), 4),
                "bpp_est": round(float(np.mean(buf["bpp"])), 5),
                "coset_bpp": round(float(np.mean(buf["cos"])), 5),
                "adv_w": round(float(np.mean(buf["adv_w"])), 4),
                "d_loss": round(float(np.mean(buf["d"])), 3),
                "lr": round(float(cur_lr), 7),
                "elapsed_s": round(dt, 1),
            }
            with open(hist_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            log_train_dict = {
                "train/psnr": rec["psnr_tr"],
                "train/lpips": rec["lpips_tr"],
                "train/dists": rec["dists_tr"],
                "train/lat_mse": rec["lat_mse"],
                "train/bpp_est": rec["bpp_est"],
                "train/coset_bpp": rec["coset_bpp"],
                "train/adv_w": rec["adv_w"],
                "train/d_loss": rec["d_loss"],
                "train/lr": rec["lr"],
            }
            if wandb_run is not None:
                wandb_run.log(log_train_dict, step=step)
            if swanlab_run is not None:
                swanlab_run.log(log_train_dict, step=step)
            tag = "D-Warmup" if in_d_warmup else args.mode
            print(
                f"[{tag} {step:05d}/{args.steps}] psnr={rec['psnr_tr']:.2f}dB | lp={rec['lpips_tr']:.4f} | "
                f"ds={rec['dists_tr']:.4f} | bpp={rec['bpp_est']:.5f} (cos={rec['coset_bpp']:.5f}) | "
                f"adv_w={rec['adv_w']:.3f} d={rec['d_loss']:.3f} lr={rec['lr']:.1e} | {dt:.0f}s",
                flush=True,
            )
            for k in buf:
                buf[k].clear()

        if step % args.save_every == 0 or step == args.steps:
            payload = {
                "step": step,
                "args": vars(args),
                "model": model.trainable_state_dict(),
                "ema": ema.state_dict(),
                "disc": loss_mod.discriminator.state_dict(),
                "opt_g": opt_g.state_dict(),
                "opt_aux": opt_aux.state_dict() if opt_aux is not None else None,
                "opt_d": opt_d.state_dict(),
                "best_rd_score": best_rd_score,
                "wandb_run_id": wandb_run_id,
            }
            atomic_save_ckpt(payload, latest_ckpt)
            print(f"  -> Saved crash-safe checkpoint: {latest_ckpt}", flush=True)

        if len(val_files) > 0 and (step % args.eval_every == 0 or step == args.steps):
            with ema.average_parameters(model):
                val_res = evaluate_dataset_real_bin(
                    model,
                    val_files,
                    os.path.join(args.save_dir, "val_bins_ema"),
                    rate_scale_mult=1.0,
                    ode_steps=1,
                )
            val_res["step"] = step
            # In GAN mode, incorporate Patch-FID into best checkpoint criterion so perceptual/FID gains are captured!
            fid_term = (0.0015 * val_res["fid"]) if bool(args.use_gan) else 0.0
            rd_score = val_res["lpips"] + 0.5 * val_res["dists"] + fid_term + args.lrd * val_res["bpp"]
            print(f"  >>> [EMA Kodak Real .bin @ step {step}]: {val_res} | rd_score={rd_score:.4f}", flush=True)
            with open(os.path.join(args.save_dir, "val_history.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps(val_res) + "\n")
            log_val_dict = {
                "val_kodak/bpp": val_res["bpp"],
                "val_kodak/psnr": val_res["psnr"],
                "val_kodak/ms_ssim": val_res["ms_ssim"],
                "val_kodak/lpips": val_res["lpips"],
                "val_kodak/dists": val_res["dists"],
                "val_kodak/fid": val_res["fid"],
                "val_kodak/rd_score": rd_score,
            }
            if wandb_run is not None:
                wandb_run.log(log_val_dict, step=step)
            if swanlab_run is not None:
                swanlab_run.log(log_val_dict, step=step)
            if rd_score < best_rd_score:
                best_rd_score = rd_score
                with ema.average_parameters(model):
                    ema_model_sd = model.trainable_state_dict()
                atomic_save_ckpt(
                    {"step": step, "args": vars(args), "model": ema_model_sd, "val": val_res},
                    os.path.join(args.save_dir, "best_kodak.pt"),
                )
                print(f"  *** New Best EMA Checkpoint saved (rd_score={best_rd_score:.4f})! ***", flush=True)
            model.train()

    if wandb_run is not None:
        wandb_run.finish()
    if swanlab_run is not None:
        swanlab_run.finish()
    print("\nTraining finished cleanly!", flush=True)


if __name__ == "__main__":
    main()
