"""
Verify PhasedCosetEntropyModel (Phase-Conditioned + 64x32 Sub-Integer rANS Table):
  1. Fit PhasedCosetEntropyModel on synthetic/Kodak-matched E8 lattice points (400 steps, ~5s on RTX 3060)
  2. Compare Old unphased rounded-mu coset coder vs New PhasedCosetEntropyModel real C++ rANS .bin BPP
     vs Experiment 1 Exact Theoretical Entropy on Kodak DC-AE latents!
  3. Assert 100% bit-exact decode_e8_coset(decompress(...)) == lam!
"""

import os
import sys
import glob
import math
import time
import numpy as np
from PIL import Image
import torch
from torchvision import transforms

sys.path.insert(0, r"C:\Users\admin\.gemini\antigravity\scratch\dit_ic_e8_rcc")
from e8_rcc import G_E8, nearest_e8, sample_voronoi_e8, sample_chi10_scale, encode_e8_coset, decode_e8_coset
from phased_coset_coder import PhasedCosetEntropyModel
from exp2_small_finetune import CosetMaskEntropyModel
from diffusers import AutoencoderDC


def main():
    device = "cuda"
    torch.manual_seed(2026)

    # Extract Kodak 24 DC-AE f32c32 latents
    vae_cfg = AutoencoderDC.load_config(r"E:\AI\RCC\DiT-IC\SANA", subfolder="vae")
    vae = AutoencoderDC.from_config(vae_cfg).to(device)
    sd = torch.load(r"E:\AI\models\0_modles_parameter\baseline_weights\DiT-IC\q4_merge_ema.pt", map_location="cpu")
    vae.load_state_dict({k[4:]: v for k, v in sd.items() if k.startswith("vae.")}, strict=True)
    vae.eval()
    del sd

    kodak_files = sorted(glob.glob(r"E:\AI\dataset\kodak\kodim*.png"))
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize([0.5]*3, [0.5]*3)])
    ys = []
    tot_pix = 0
    with torch.no_grad():
        for fp in kodak_files:
            im = tf(Image.open(fp).convert("RGB")).unsqueeze(0).to(device)
            tot_pix += im.shape[2] * im.shape[3]
            ys.append((vae.encode(im).latent * vae.config.scaling_factor).permute(0, 2, 3, 1).reshape(-1, 32))
    Y_all = torch.cat(ys, dim=0)  # (9216, 32)
    Y_c = Y_all - Y_all.mean(dim=0, keepdim=True)
    cov = (Y_c.T @ Y_c) / Y_c.shape[0]
    ev, evec = torch.linalg.eigh(cov)
    idx_d = torch.argsort(ev, descending=True)
    perm = [idx_d[r * 4 + (g if r % 2 == 0 else 3 - g)].item() for g in range(4) for r in range(8)]
    Q = evec[:, perm].T
    Y_rot = Y_c @ Q.T
    std_rot = Y_rot.std(dim=0).reshape(1, 4, 8)  # (1, 4, 8)
    Y_blk = Y_rot.reshape(-1, 4, 8)
    N_tok = Y_blk.shape[0]

    # Train BOTH Old (unphased) and New (phased + fractional rANS) coset coders on synthetic Gaussian E8 samples
    # spanning sigma_norm in [0.15, 5.0] so the coder generalizes across all sigma_q!
    old_coder = CosetMaskEntropyModel(hidden=64).to(device)
    old_coder.gc.update_scale_table(torch.exp(torch.linspace(math.log(0.11), math.log(64.0), 64)), force=True)
    new_coder = PhasedCosetEntropyModel(hidden=96).to(device)

    opt_old = torch.optim.Adam(old_coder.parameters(), lr=3e-3)
    opt_new = torch.optim.Adam(new_coder.parameters(), lr=3e-3)

    print("Training Old vs New PhasedCosetEntropyModel (500 quick steps on synthetic E8 samples)...", flush=True)
    t0 = time.perf_counter()
    for step in range(500):
        # Sample diverse 8D std ratios
        log_sn = torch.empty(2048, 8, device=device).uniform_(math.log(0.12), math.log(4.5))
        sn = torch.exp(log_sn)
        z = torch.randn(2048, 8, device=device) * sn
        u = sample_voronoi_e8((2048,), device=device)
        lam, _ = nearest_e8(z + u)
        c, k7, m8 = encode_e8_coset(lam)

        opt_old.zero_grad()
        l_old = old_coder.discrete_nll_bits(sn, c, k7, m8) / 2048.0
        l_old.backward()
        opt_old.step()

        opt_new.zero_grad()
        l_new = new_coder.forward_nll_bits(sn, u, c, k7, m8) / 2048.0
        l_new.backward()
        opt_new.step()
    print(f"Done in {time.perf_counter()-t0:.1f}s | final train bits/block: old={l_old.item():.3f}, new={l_new.item():.3f}\n")

    old_coder.eval()
    new_coder.eval()

    print(f"{'Mode':<10} | {'sigma_q':>7} | {'Exp1 Theory':>11} | {'Old .bin BPP':>12} | {'New .bin BPP':>12} | {'New vs Old':>10} | {'Gap vs Theory':>13}")
    print("-" * 92)
    exp1_ref = {
        ("e8_uq", 0.25): 0.05671, ("e8_uq", 0.50): 0.03172, ("e8_uq", 0.75): 0.02157, ("e8_uq", 1.00): 0.01622,
        ("e8_chi", 0.25): 0.05901, ("e8_chi", 0.50): 0.03400, ("e8_chi", 0.75): 0.02317, ("e8_chi", 1.00): 0.01762,
    }
    for use_chi, tag in [(False, "e8_uq"), (True, "e8_chi")]:
        for sq in [0.25, 0.50, 0.75, 1.00]:
            gen = torch.Generator(device=device).manual_seed(2026)
            u = sample_voronoi_e8((N_tok, 4), device=device, generator=gen)
            if use_chi:
                S = sample_chi10_scale((N_tok, 4), device=device, generator=gen)
            else:
                S = torch.full((N_tok, 4, 1), 1.0 / math.sqrt(G_E8), device=device)
            step = sq * S
            lam, _ = nearest_e8(Y_blk / step + u)
            c, k7, m8 = encode_e8_coset(lam)
            sig_norm = (std_rot / step).reshape(-1, 8)
            u_flat = u.reshape(-1, 8)
            c_f, k7_f, m8_f = c.reshape(-1), k7.reshape(-1, 7), m8.reshape(-1)

            # Old real .bin
            sc_o, sk_o = old_coder.compress_symbols(sig_norm, c_f, k7_f, m8_f)
            bpp_old = (len(sc_o) + len(sk_o)) * 8.0 / tot_pix

            # New real .bin + bit-exact round-trip check!
            sc_n, sk_n = new_coder.compress(sig_norm, u_flat, c_f, k7_f, m8_f)
            c_d, k7_d, m8_d = new_coder.decompress(sig_norm, u_flat, sc_n, sk_n)
            lam_d = decode_e8_coset(c_d, k7_d, m8_d).reshape(N_tok, 4, 8)
            assert torch.allclose(lam, lam_d, atol=1e-5), "Bit-exact mismatch!"
            bpp_new = (len(sc_n) + len(sk_n)) * 8.0 / tot_pix

            th = exp1_ref[(tag, sq)]
            vs_old = (bpp_new - bpp_old) / bpp_old * 100.0
            gap_th = (bpp_new - th) / th * 100.0
            print(f"{tag:<10} | {sq:>7.2f} | {th:>11.5f} | {bpp_old:>12.5f} | {bpp_new:>12.5f} | {vs_old:>+9.1f}% | {gap_th:>+12.1f}%")


if __name__ == "__main__":
    main()
