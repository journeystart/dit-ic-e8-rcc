"""
Real `.bin` Benchmark Evaluator + BD-Rate Calculator + Official DiT-IC (CVPR 2026) Plotter
==========================================================================================
Evaluates `FullSanaE8Codec` checkpoints (using EMA weights by default) with 100% bit-exact
C++ rANS `.bin` files on Kodak / DIV2K / CLIC2020, compares 1-step vs 2-step Flow ODE,
computes Bjøntegaard Delta Rate (BD-Rate %) vs official DiT-IC, and saves R-D-P plots.
"""

import os
import gc
import math
import glob
import json
import time
import argparse
from typing import Dict, List

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision import transforms
from torchmetrics.image import LearnedPerceptualImagePatchSimilarity
import pyiqa

from dit_ic_e8_full.model_full import FullSanaE8Codec
from dit_ic_e8_full.losses_gan import PatchFIDMetric, update_mentzer_patch_fid

# Official DiT-IC (CVPR 2026) Kodak benchmark curve from `results/original_results_logs/Kodak.log`
OFFICIAL_DIT_IC_KODAK = {
    "bpp":     [0.0156, 0.0287, 0.0446, 0.0611, 0.0802, 0.1022, 0.1353],
    "psnr":    [21.24,  22.32,  23.22,  24.00,  24.66,  25.31,  25.99],
    "ms_ssim": [0.703,  0.773,  0.818,  0.846,  0.867,  0.884,  0.905],
    "lpips":   [0.191,  0.155,  0.124,  0.105,  0.094,  0.083,  0.072],
    "dists":   [0.102,  0.086,  0.075,  0.067,  0.059,  0.054,  0.051],
}


def compute_bd_rate(anchor_bpp: List[float], anchor_q: List[float], test_bpp: List[float], test_q: List[float], lower_is_better: bool = False) -> float:
    """
    Standard Bjøntegaard Delta Rate (%) over the overlapping quality interval.
    Negative % means `test` saves bitrate compared to `anchor` at identical quality!
    """
    if len(anchor_bpp) < 2 or len(test_bpp) < 2:
        return float("nan")
    a_q = -np.asarray(anchor_q, dtype=np.float64) if lower_is_better else np.asarray(anchor_q, dtype=np.float64)
    t_q = -np.asarray(test_q, dtype=np.float64) if lower_is_better else np.asarray(test_q, dtype=np.float64)
    a_lr = np.log(np.asarray(anchor_bpp, dtype=np.float64))
    t_lr = np.log(np.asarray(test_bpp, dtype=np.float64))

    idx_a = np.argsort(a_q)
    idx_t = np.argsort(t_q)
    a_q, a_lr = a_q[idx_a], a_lr[idx_a]
    t_q, t_lr = t_q[idx_t], t_lr[idx_t]

    q_min = max(a_q.min(), t_q.min())
    q_max = min(a_q.max(), t_q.max())
    if q_max <= q_min + 1e-6:
        return float("nan")

    deg_a = min(3, len(a_q) - 1)
    deg_t = min(3, len(t_q) - 1)
    pa = np.polyfit(a_q, a_lr, deg_a)
    pt = np.polyfit(t_q, t_lr, deg_t)
    ia = np.polyint(pa)
    it = np.polyint(pt)
    avg_diff = ((np.polyval(it, q_max) - np.polyval(it, q_min)) - (np.polyval(ia, q_max) - np.polyval(ia, q_min))) / (q_max - q_min)
    return float((math.exp(avg_diff) - 1.0) * 100.0)


@torch.no_grad()
def evaluate_dataset_real_bin(
    model: FullSanaE8Codec,
    image_files: List[str],
    out_bin_dir: str,
    rate_scale_mult: float = 1.0,
    ode_steps: int = 1,
    seed: int = 2026,
    save_img_dir: str = "",
) -> Dict[str, float]:
    model.eval()
    model.update_entropy_tables()
    os.makedirs(out_bin_dir, exist_ok=True)
    if save_img_dir:
        os.makedirs(save_img_dir, exist_ok=True)
        to_pil = transforms.ToPILImage()
    device = next(model.parameters()).device

    psnr_m = pyiqa.create_metric("psnr", device="cpu")
    msssim_m = pyiqa.create_metric("ms_ssim", device="cpu")
    dists_m = pyiqa.create_metric("dists").to(device)
    lpips_m = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True).to(device)
    fid_m = PatchFIDMetric().cpu()
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize([0.5] * 3, [0.5] * 3)])

    bpps, psnrs, ssims, lpipss, distss, latencies = [], [], [], [], [], []
    for idx, fp in enumerate(image_files):
        fname = os.path.splitext(os.path.basename(fp))[0]
        im = tf(Image.open(fp).convert("RGB")).unsqueeze(0).to(device)
        H, W = im.shape[2:]
        pad_h = (math.ceil(H / 128) * 128) - H
        pad_w = (math.ceil(W / 128) * 128) - W
        im_p = F.pad(im, (0, pad_w, 0, pad_h), mode="reflect")
        bin_p = os.path.join(out_bin_dir, f"{fname}.bin")

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        rec_p, tot_bits = model.compress_and_decompress_real_bin(
            im_p, bin_p, shared_seed=seed + idx, rate_scale_mult=rate_scale_mult, ode_steps=ode_steps
        )
        torch.cuda.synchronize()
        latencies.append((time.perf_counter() - t0) * 1000.0)

        rec_01 = (rec_p[:, :, :H, :W] * 0.5 + 0.5).clamp(0.0, 1.0)
        gt_01 = (im * 0.5 + 0.5).clamp(0.0, 1.0)
        if save_img_dir:
            to_pil(rec_01[0].cpu()).save(os.path.join(save_img_dir, f"{fname}.png"))
        update_mentzer_patch_fid(gt_01.cpu(), rec_01.cpu(), fid_metric=fid_m)
        bpps.append(tot_bits / float(H * W))
        psnrs.append(psnr_m(rec_01.cpu(), gt_01.cpu()).item())
        ssims.append(msssim_m(rec_01.cpu(), gt_01.cpu()).item())
        lpipss.append(lpips_m(rec_01, gt_01).item())
        distss.append(dists_m(rec_01, gt_01).item())

    fid_val = float(fid_m.compute().item())
    del psnr_m, msssim_m, dists_m, lpips_m, fid_m
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "bpp": round(float(np.mean(bpps)), 5),
        "psnr": round(float(np.mean(psnrs)), 3),
        "ms_ssim": round(float(np.mean(ssims)), 4),
        "lpips": round(float(np.mean(lpipss)), 4),
        "dists": round(float(np.mean(distss)), 4),
        "fid": round(fid_val, 2),
        "avg_ms": round(float(np.mean(latencies)), 1),
    }


def save_rdp_plot(curves: Dict[str, List[Dict]], out_png: str):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return

    fig, axes = plt.subplots(2, 2, figsize=(12, 9), dpi=160)
    metrics = [
        ("psnr", "PSNR (dB) ↑", axes[0, 0]),
        ("ms_ssim", "MS-SSIM ↑", axes[0, 1]),
        ("lpips", "LPIPS (Alex) ↓", axes[1, 0]),
        ("dists", "DISTS ↓", axes[1, 1]),
    ]
    for m_key, m_title, ax in metrics:
        ax.plot(
            OFFICIAL_DIT_IC_KODAK["bpp"],
            OFFICIAL_DIT_IC_KODAK[m_key],
            "k--o",
            linewidth=2.0,
            label="Official DiT-IC (CVPR 2026)",
        )
        for label, pts in curves.items():
            pts_s = sorted(pts, key=lambda d: d["bpp"])
            ax.plot(
                [p["bpp"] for p in pts_s],
                [p[m_key] for p in pts_s],
                "-s",
                linewidth=2.2,
                label=label,
            )
        ax.set_xlabel("Bitrate (BPP, real .bin)")
        ax.set_ylabel(m_title)
        ax.set_title(f"Kodak: {m_title}")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.5)

    plt.tight_layout()
    plt.savefig(out_png)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sana_dir", type=str, required=True)
    parser.add_argument("--ckpts", type=str, nargs="+", required=True, help="One or more checkpoint .pt paths")
    parser.add_argument("--test_dir", type=str, required=True, help="Directory of test PNGs (e.g., Kodak)")
    parser.add_argument("--out_dir", type=str, default="eval_outputs")
    parser.add_argument("--mults", type=float, nargs="+", default=[0.75, 1.0, 1.35])
    parser.add_argument("--ode_steps", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--use_ema", type=int, default=1)
    parser.add_argument("--save_imgs", type=int, default=0, help="Set 1 to save reconstructed PNGs for every bitrate point")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    test_files = sorted(glob.glob(os.path.join(args.test_dir, "*.png")))
    assert len(test_files) > 0, f"No .png images found in {args.test_dir}"

    curves_by_ode = {f"Ours ({k}-step Flow ODE)": [] for k in args.ode_steps}

    for ckpt_idx, ckpt_path in enumerate(args.ckpts):
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg = ckpt.get("args", {})
        model = FullSanaE8Codec(
            sana_model_dir=args.sana_dir,
            mode=cfg.get("mode", "e8_uq"),
            lora_rank_dit=cfg.get("lora_dit", 128),
            lora_rank_vae=cfg.get("lora_vae", 64),
            hyper_ch=cfg.get("hyper_ch", 96),
            ctx_ch=cfg.get("ctx_ch", 96),
            coset_hidden=cfg.get("coset_hidden", 128),
            cond_d_model=cfg.get("cond_d_model", 512),
            grad_checkpointing=False,
            device="cuda",
        )
        model.load_trainable_state_dict(ckpt["model"])
        if args.use_ema and "ema" in ckpt:
            with torch.no_grad():
                for n, p in model.named_parameters():
                    if n in ckpt["ema"]:
                        p.data.copy_(ckpt["ema"][n].to(device=p.device, dtype=p.dtype))

        mult_list = args.mults if len(args.ckpts) == 1 else [1.0]
        for k_ode in args.ode_steps:
            for mult in mult_list:
                bin_sub = os.path.join(args.out_dir, f"bins_c{ckpt_idx}_ode{k_ode}_m{mult}")
                img_sub = os.path.join(args.out_dir, f"imgs_c{ckpt_idx}_ode{k_ode}_m{mult}") if args.save_imgs else ""
                res = evaluate_dataset_real_bin(
                    model, test_files, bin_sub, rate_scale_mult=mult, ode_steps=k_ode, save_img_dir=img_sub
                )
                res["ckpt"] = os.path.basename(ckpt_path)
                res["mult"] = mult
                res["ode_steps"] = k_ode
                curves_by_ode[f"Ours ({k_ode}-step Flow ODE)"].append(res)
                print(f"[ODE={k_ode} | mult={mult:.2f} | {res['ckpt']}] {res}", flush=True)

        del model
        gc.collect()
        torch.cuda.empty_cache()

    bd_summary = {}
    for label, pts in curves_by_ode.items():
        if len(pts) >= 2:
            b = [p["bpp"] for p in pts]
            bd_summary[label] = {
                "bd_rate_psnr_pct": round(compute_bd_rate(OFFICIAL_DIT_IC_KODAK["bpp"], OFFICIAL_DIT_IC_KODAK["psnr"], b, [p["psnr"] for p in pts], False), 2),
                "bd_rate_lpips_pct": round(compute_bd_rate(OFFICIAL_DIT_IC_KODAK["bpp"], OFFICIAL_DIT_IC_KODAK["lpips"], b, [p["lpips"] for p in pts], True), 2),
                "bd_rate_dists_pct": round(compute_bd_rate(OFFICIAL_DIT_IC_KODAK["bpp"], OFFICIAL_DIT_IC_KODAK["dists"], b, [p["dists"] for p in pts], True), 2),
            }
            print(f"\n>>> BD-Rate vs Official DiT-IC [{label}]: {bd_summary[label]}", flush=True)

    out_json = os.path.join(args.out_dir, "benchmark_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"curves": curves_by_ode, "bd_rate_vs_official_dit_ic": bd_summary, "official_dit_ic": OFFICIAL_DIT_IC_KODAK}, f, indent=2, ensure_ascii=False)
    save_rdp_plot(curves_by_ode, os.path.join(args.out_dir, "kodak_rdp_vs_dit_ic.png"))
    print(f"\nSaved full benchmark JSON and R-D-P curves to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
