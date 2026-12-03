"""
Self-Contained Perceptual + Adaptive SpectralNorm Multi-Scale PatchGAN Loss & Patch-FID/256
===========================================================================================
Zero dependency on `taming-transformers` (runs cleanly on Colab & Linux servers).
Includes:
  1. `MultiScaleSpectralPatchGAN` (Default for Stage 2):
     - BN-free (eliminates real/fake separate-batch normalization leakage & Lipschitz violation)
     - `spectral_norm` on every Conv2d (prevents weight norm inflation & `adv_w -> 0.02` deadlock)
     - Dual-scale (1.0x local 70x70 + 0.5x mid-level 140x140 receptive field) to directly drive FID!
  2. `NLayerDiscriminator` (`legacy_patchgan` option kept for 100% backward compatibility).
  3. Safe linear GAN ramp-up + hard `max_adv_w` clamp preventing cold-start gradient spikes.
"""

from typing import List
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm
import lpips
import pyiqa
from torch import Tensor
from torch_fidelity.metric_fid import fid_features_to_statistics, fid_statistics_to_metric
from torchmetrics.image.fid import NoTrainInceptionV3
from torchmetrics.metric import Metric


def hinge_d_loss(logits_real: Tensor, logits_fake: Tensor) -> Tensor:
    loss_real = torch.mean(F.relu(1.0 - logits_real))
    loss_fake = torch.mean(F.relu(1.0 + logits_fake))
    return 0.5 * (loss_real + loss_fake)


def _weights_init(m: nn.Module):
    classname = m.__class__.__name__
    if "Conv" in classname and hasattr(m, "weight") and m.weight is not None:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif "BatchNorm" in classname:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0.0)


class NLayerDiscriminator(nn.Module):
    """Legacy VQGAN / DiT-IC 3-layer PatchGAN discriminator (kept for backward compatibility)."""
    def __init__(self, input_nc: int = 3, ndf: int = 64, n_layers: int = 3):
        super().__init__()
        kw, padw = 4, 1
        sequence = [
            nn.Conv2d(input_nc, ndf, kernel_size=kw, stride=2, padding=padw),
            nn.LeakyReLU(0.2, True),
        ]
        nf_mult = 1
        for n in range(1, n_layers):
            nf_mult_prev = nf_mult
            nf_mult = min(2 ** n, 8)
            sequence += [
                nn.Conv2d(ndf * nf_mult_prev, ndf * nf_mult, kernel_size=kw, stride=2, padding=padw, bias=False),
                nn.BatchNorm2d(ndf * nf_mult),
                nn.LeakyReLU(0.2, True),
            ]
        nf_mult_prev = nf_mult
        nf_mult = min(2 ** n_layers, 8)
        sequence += [
            nn.Conv2d(ndf * nf_mult_prev, ndf * nf_mult, kernel_size=kw, stride=1, padding=padw, bias=False),
            nn.BatchNorm2d(ndf * nf_mult),
            nn.LeakyReLU(0.2, True),
            nn.Conv2d(ndf * nf_mult, 1, kernel_size=kw, stride=1, padding=padw),
        ]
        self.main = nn.Sequential(*sequence)
        self.apply(_weights_init)

    def forward(self, x: Tensor) -> Tensor:
        return self.main(x)


class ScaledLeakyReLU(nn.Module):
    """StyleGAN2-style variance-preserving LeakyReLU (prevents signal attenuation under SpectralNorm)."""
    def __init__(self, neg_slope: float = 0.2):
        super().__init__()
        self.neg_slope = neg_slope
        self.gain = (2.0 / (1.0 + neg_slope ** 2)) ** 0.5  # ~1.38675

    def forward(self, x: Tensor) -> Tensor:
        return F.leaky_relu(x, self.neg_slope, inplace=False) * self.gain


def _sn_conv(in_c: int, out_c: int, kw: int = 4, stride: int = 2, pad: int = 1) -> nn.Module:
    conv = nn.Conv2d(in_c, out_c, kernel_size=kw, stride=stride, padding=pad)
    nn.init.orthogonal_(conv.weight)
    if conv.bias is not None:
        nn.init.zeros_(conv.bias)
    return spectral_norm(conv)


class SpectralPatchBranch(nn.Module):
    """Single-scale BN-free isometric SpectralNorm PatchGAN branch."""
    def __init__(self, input_nc: int = 3, ndf: int = 64, n_layers: int = 3):
        super().__init__()
        kw, padw = 4, 1
        layers: List[nn.Module] = [
            _sn_conv(input_nc, ndf, kw=kw, stride=2, pad=padw),
            ScaledLeakyReLU(0.2),
        ]
        nf_mult = 1
        for n in range(1, n_layers):
            nf_mult_prev = nf_mult
            nf_mult = min(2 ** n, 8)
            layers += [
                _sn_conv(ndf * nf_mult_prev, ndf * nf_mult, kw=kw, stride=2, pad=padw),
                ScaledLeakyReLU(0.2),
            ]
        nf_mult_prev = nf_mult
        nf_mult = min(2 ** n_layers, 8)
        layers += [
            _sn_conv(ndf * nf_mult_prev, ndf * nf_mult, kw=kw, stride=1, pad=padw),
            ScaledLeakyReLU(0.2),
            _sn_conv(ndf * nf_mult, 1, kw=kw, stride=1, pad=padw),
        ]
        self.net = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class MultiScaleSpectralPatchGAN(nn.Module):
    """
    Dual-Scale BN-Free SpectralNorm PatchGAN:
      - `branch_full` (1.0x resolution, 70x70 RF): sharpens high-frequency micro-textures.
      - `branch_half` (0.5x anti-aliased resolution, 140x140 RF): aligns mid-level patch semantics & FID.
    """
    def __init__(self, input_nc: int = 3, ndf: int = 64, n_layers: int = 3):
        super().__init__()
        self.branch_full = SpectralPatchBranch(input_nc=input_nc, ndf=ndf, n_layers=n_layers)
        self.branch_half = SpectralPatchBranch(input_nc=input_nc, ndf=ndf, n_layers=n_layers)

    def forward_scales(self, x: Tensor) -> List[Tensor]:
        x_f32 = x.float()
        out_full = self.branch_full(x_f32)
        if x_f32.shape[-2] >= 64 and x_f32.shape[-1] >= 64:
            x_half = F.avg_pool2d(x_f32, kernel_size=2, stride=2, count_include_pad=False)
            out_half = self.branch_half(x_half)
            return [out_full, out_half]
        return [out_full]

    def forward(self, x: Tensor) -> Tensor:
        outs = self.forward_scales(x)
        return sum(o.mean(dim=(1, 2, 3)) for o in outs) / float(len(outs))


class AdaptivePerceptualGANLoss(nn.Module):
    """
    Combines Pixel MSE + LPIPS (AlexNet) + DISTS + Safe Adaptive Multi-Scale SpectralNorm GAN Loss.
    Features:
      - Linear ramp-up over `gan_ramp_steps` after `disc_start` (zero initial shock!)
      - Hard cap `max_adv_w` preventing cold-start gradient explosions
      - Bounded denominator via SpectralNorm preventing late-stage `adv_w -> 0.02` collapse.
    """
    def __init__(
        self,
        device: str = "cuda",
        disc_type: str = "multiscale_sn",
        disc_start: int = 0,
        gan_ramp_steps: int = 1000,
        disc_weight: float = 0.12,
        max_adv_w: float = 0.15,
        pixel_weight: float = 1.0,
        lpips_weight: float = 1.0,
        dists_weight: float = 0.2,
    ):
        super().__init__()
        assert disc_type in ("multiscale_sn", "legacy_patchgan")
        self.disc_type = disc_type
        self.disc_start = disc_start
        self.gan_ramp_steps = max(int(gan_ramp_steps), 0)
        self.disc_weight = disc_weight
        self.max_adv_w = max_adv_w
        self.pixel_weight = pixel_weight
        self.lpips_weight = lpips_weight
        self.dists_weight = dists_weight

        self.lpips_fn = lpips.LPIPS(net="alex").to(device).eval()
        for p in self.lpips_fn.parameters():
            p.requires_grad = False

        self.dists_fn = pyiqa.create_metric("dists", as_loss=True).to(device).eval()
        for p in self.dists_fn.parameters():
            p.requires_grad = False

        if disc_type == "multiscale_sn":
            self.discriminator = MultiScaleSpectralPatchGAN(input_nc=3, ndf=64, n_layers=3).to(device)
        else:
            self.discriminator = NLayerDiscriminator(input_nc=3, ndf=64, n_layers=3).to(device)

    def _ramp_factor(self, global_step: int) -> float:
        if global_step < self.disc_start:
            return 0.0
        if self.gan_ramp_steps <= 0:
            return 1.0
        return float(min(1.0, max(0.0, (global_step - self.disc_start + 1) / float(self.gan_ramp_steps))))

    def compute_generator_loss(self, x_gt: Tensor, x_rec: Tensor, global_step: int, use_gan: bool = True):
        """
        x_gt, x_rec: [-1, 1] tensors of shape (B, 3, H, W).
        """
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            pix_mse = F.mse_loss(x_rec, x_gt)
            lp_val = self.lpips_fn(x_rec, x_gt).mean()
            x_rec_01 = (x_rec * 0.5 + 0.5).clamp(0.0, 1.0)
            x_gt_01 = (x_gt * 0.5 + 0.5).clamp(0.0, 1.0)
            ds_val = self.dists_fn(x_rec_01, x_gt_01).mean()

        rec_loss = (
            self.pixel_weight * pix_mse.float()
            + self.lpips_weight * lp_val.float()
            + self.dists_weight * ds_val.float()
        )

        g_weighted = torch.tensor(0.0, device=x_gt.device)
        adv_w_val = 0.0
        ramp = self._ramp_factor(global_step)
        if use_gan and ramp > 0.0 and self.disc_weight > 0.0:
            for p in self.discriminator.parameters():
                p.requires_grad = False

            with torch.amp.autocast("cuda", enabled=False):
                if isinstance(self.discriminator, MultiScaleSpectralPatchGAN):
                    fake_outs = self.discriminator.forward_scales(x_rec.contiguous().float())
                    g_raw = -sum(torch.mean(o) for o in fake_outs) / float(len(fake_outs))
                else:
                    logits_fake = self.discriminator(x_rec.contiguous().float())
                    g_raw = -torch.mean(logits_fake)

            eff_disc_w = min(self.disc_weight * ramp, self.max_adv_w)
            if x_rec.requires_grad:
                rec_g = torch.autograd.grad(rec_loss, x_rec, retain_graph=True)[0]
                adv_g = torch.autograd.grad(g_raw, x_rec, retain_graph=True)[0]
                rec_norm = torch.norm(rec_g)
                adv_norm = torch.norm(adv_g)
                if self.disc_type == "multiscale_sn":
                    # Exact unit-norm gradient balancing: ||grad_x (d_w * g_raw)|| == eff_disc_w * ||grad_x rec_loss||
                    ratio = torch.clamp(rec_norm / (adv_norm + 1e-6), min=0.0, max=200.0).detach()
                    d_w = ratio * eff_disc_w
                    # Log the true effective adversarial-to-reconstruction gradient norm ratio!
                    adv_w_val = float(((d_w * adv_norm) / (rec_norm + 1e-6)).item())
                else:
                    ratio = torch.norm(rec_g) / (torch.norm(adv_g) + 1e-4)
                    d_w = torch.clamp(ratio.detach() * eff_disc_w, min=0.0, max=self.max_adv_w)
                    adv_w_val = float(d_w.item())
            else:
                d_w = torch.tensor(eff_disc_w, device=x_gt.device)
                adv_w_val = float(eff_disc_w)

            g_weighted = d_w * g_raw
            for p in self.discriminator.parameters():
                p.requires_grad = True

        stats = {
            "pix_mse": float(pix_mse.item()),
            "lpips": float(lp_val.item()),
            "dists": float(ds_val.item()),
            "adv_w": adv_w_val,
        }
        return rec_loss, g_weighted, stats

    def compute_discriminator_loss(self, x_gt: Tensor, x_rec_detached: Tensor) -> Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            x_r = x_gt.contiguous().detach().float()
            x_f = x_rec_detached.contiguous().detach().float()
            if isinstance(self.discriminator, MultiScaleSpectralPatchGAN):
                r_outs = self.discriminator.forward_scales(x_r)
                f_outs = self.discriminator.forward_scales(x_f)
                d_loss = sum(hinge_d_loss(ro, fo) for ro, fo in zip(r_outs, f_outs)) / float(len(r_outs))
            else:
                d_loss = hinge_d_loss(self.discriminator(x_r), self.discriminator(x_f))
        return d_loss


class PatchFIDMetric(Metric):
    """Minimalist CPU-feature FID wrapper matching Mentzer 2020 & official DiT-IC `eval/_fid.py`."""
    higher_is_better: bool = False
    is_differentiable: bool = False
    full_state_update: bool = False
    real_features: List[Tensor]
    fake_features: List[Tensor]

    def __init__(self, feature: int = 2048):
        super().__init__()
        self.inception = NoTrainInceptionV3(name="inception-v3-compat", features_list=[str(feature)])
        self.add_state("real_features", [], dist_reduce_fx="cat")
        self.add_state("fake_features", [], dist_reduce_fx="cat")

    def update(self, imgs_uint8: Tensor, real: bool) -> None:
        feats = self.inception(imgs_uint8)
        if feats.dim() == 1:
            feats = feats.unsqueeze(0)
        if real:
            self.real_features.append(feats.cpu())
        else:
            self.fake_features.append(feats.cpu())

    def compute(self) -> Tensor:
        f_r = torch.cat(self.real_features).to(torch.float64)
        f_f = torch.cat(self.fake_features).to(torch.float64)
        s1 = fid_features_to_statistics(f_r)
        s2 = fid_features_to_statistics(f_f)
        return torch.tensor(fid_statistics_to_metric(s1, s2, False)["frechet_inception_distance"])


def update_mentzer_patch_fid(gt_01: Tensor, rec_01: Tensor, fid_metric: PatchFIDMetric, patch_size: int = 256) -> int:
    """Exact FID/256 patch unfolding with half-stride shift (Mentzer et al., HiFiC 2020)."""
    def _to_u8(x: Tensor) -> Tensor:
        return torch.round(x.clamp(0.0, 1.0) * 255.0).to(torch.uint8)

    real = _to_u8(F.unfold(gt_01, kernel_size=patch_size, stride=patch_size).permute(0, 2, 1).reshape(-1, 3, patch_size, patch_size))
    fake = _to_u8(F.unfold(rec_01, kernel_size=patch_size, stride=patch_size).permute(0, 2, 1).reshape(-1, 3, patch_size, patch_size))
    cnt = real.shape[0]
    fid_metric.update(real, real=True)
    fid_metric.update(fake, real=False)

    H, W = gt_01.shape[2], gt_01.shape[3]
    if H >= 1.5 * patch_size and W >= 1.5 * patch_size:
        half = patch_size // 2
        real2 = _to_u8(F.unfold(gt_01[:, :, half:, half:], kernel_size=patch_size, stride=patch_size).permute(0, 2, 1).reshape(-1, 3, patch_size, patch_size))
        fake2 = _to_u8(F.unfold(rec_01[:, :, half:, half:], kernel_size=patch_size, stride=patch_size).permute(0, 2, 1).reshape(-1, 3, patch_size, patch_size))
        cnt += real2.shape[0]
        fid_metric.update(real2, real=True)
        fid_metric.update(fake2, real=False)
    return cnt
