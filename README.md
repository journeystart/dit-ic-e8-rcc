# Flow-Aligned $E_8$ Lattice Channel Simulation / UQ for DiT Image Compression (A100 Release)

Self-contained PyTorch + CompressAI implementation of **Flow-Aligned Scale-Modulated $E_8$ Lattice Channel Simulation** built on untouched native **`Sana-600M` (`Efficient-Large-Model/Sana_600M_1024px_diffusers`)** and **`DC-AE f32c32`**, designed for Google Colab A100 training and direct benchmark comparison against **DiT-IC (CVPR 2026)**.

## 5 Core Full-Strength Architectural Upgrades

1. **4-Group ChARM + 2-Pass Checkerboard $E_8$ Context Entropy Model (`dit_ic_e8_full/charm_checkerboard_entropy.py`)**
   - Partitions the 32 rotated channels into $4 \times 8\text{D}$ $E_8$ lattice groups with causal inter-group conditioning and 2-pass cardinal checkerboard spatial conditioning.
   - By the Zamir–Feder Crypto Lemma, causal mean subtraction $\boldsymbol{\mu}^{(g)}$ dramatically reduces real C++ rANS `.bin` bitrate **without** introducing autoregressive error accumulation or warping the isotropic channel noise $\sigma_q(h,w)\boldsymbol{\epsilon}$ fed into Sana-600M.
2. **Spatial Adaptive Timestep Modulation (`dit_ic_e8_full/conditioning.py`)**
   - Zero-initialized 2D Fourier FiLM modulator injecting per-pixel Rectified Flow timestep variations $t^*(h,w) - \bar{t}^*$ into Sana-600M while preserving exact zero-shot behavior at step 0.
3. **77-Token Spatial + Register Transformer Conditioner, High-Rank LoRA (`128/64`), EMA & Adaptive PatchGAN (`dit_ic_e8_full/losses_gan.py`, `dit_ic_e8_full/model_full.py`)**
   - 64 spatial pyramid tokens ($8\times 8$) + 13 learnable global register tokens; `DiT LoRA r=128`, `VAE Decoder LoRA r=64`, `TrainableEMA (0.999)`, and pixel-gradient-balanced `AdaptivePerceptualGANLoss` (zero `taming-transformers` dependency).
4. **Multi-Step Flow Consistency Inference (`ode_steps ∈ {1, 2, 4}`)**
   - Exact straight-line Rectified Flow alignment $t^* = \frac{\sigma_q}{1+\sigma_q}$ allows the **same checkpoint** to run 1-step fast inference or 2/4-step high-precision Euler ODE.
5. **Crash-Safe Two-Stage & Multi-Rate Colab A100 Pipeline (`train_a100.py`, `eval_benchmark.py`, `colab_a100_train.ipynb`)**
   - Atomic compact (~120 MB) checkpoints (`latest.pt`) synced to Google Drive with `--resume auto`, plus automatic BD-Rate calculation and R-D-P plotting against official DiT-IC (CVPR 2026).

---

## Quick Start on Google Colab (A100 40GB)

Open **`colab_a100_train.ipynb`** directly in Google Colab (**File → Open notebook → GitHub**), or run:

```bash
git clone https://github.com/journeystart/dit-ic-e8-rcc.git
cd dit-ic-e8-rcc
pip install -r requirements.txt

# 1. Pull native Sana-600M transformer + DC-AE vae + scheduler (~2.27 GiB, ~25s on Colab)
python download_sana_native.py --out_dir /content/Sana_600M_native --endpoint https://huggingface.co

# 2. Stage 1: No-GAN Warmup (512x512, effective batch=16, 20k steps, crash-safe Drive resume)
python train_a100.py \
  --sana_dir /content/Sana_600M_native \
  --train_dirs /content/dataset/DIV2K_train_HR /content/dataset/CLIC2020_train \
  --val_dir /content/dataset/kodak \
  --save_dir /content/drive/MyDrive/dit_ic_e8_runs/anchor_lrd2.0_stage1 \
  --mode e8_uq --patch_size 512 --batch_size 8 --grad_accum 2 \
  --lora_dit 128 --lora_vae 64 --lrd 2.0 --use_gan 0 --steps 20000 --resume auto

# 3. Stage 2: Surgical Multi-Scale SpectralNorm PatchGAN Refinement (Bitstream-Locked, ~5k steps)
python train_a100.py \
  --sana_dir /content/Sana_600M_native \
  --train_dirs /content/dataset/DIV2K_train_HR /content/dataset/CLIC2020_train \
  --val_dir /content/dataset/kodak \
  --save_dir /content/drive/MyDrive/dit_ic_e8_runs/anchor_lrd2.0_stage2_gan_v2 \
  --init_from /content/drive/MyDrive/dit_ic_e8_runs/anchor_lrd2.0_stage1/best_kodak.pt \
  --mode e8_uq --patch_size 512 --batch_size 8 --grad_accum 2 \
  --lora_dit 128 --lora_vae 64 --lrd 2.0 \
  --use_gan 1 --disc_type multiscale_sn --freeze_encoder 1 \
  --d_warmup_steps 500 --gan_ramp_steps 1000 \
  --lr 2e-5 --lr_d 1e-4 --disc_weight 0.12 --max_adv_w 0.15 \
  --steps 5000 --eval_every 1000 --resume auto

# 4. Real .bin Benchmark & BD-Rate Plot vs Official DiT-IC (CVPR 2026)
python eval_benchmark.py \
  --sana_dir /content/Sana_600M_native \
  --ckpts /content/drive/MyDrive/dit_ic_e8_runs/anchor_lrd2.0_stage2_gan/best_kodak.pt \
  --test_dir /content/dataset/kodak \
  --out_dir /content/drive/MyDrive/dit_ic_e8_runs/eval_kodak \
  --mults 0.65 0.85 1.0 1.3 1.7 --ode_steps 1 2
```
