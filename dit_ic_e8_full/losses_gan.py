"""
Self-Contained Perceptual + Adaptive PatchGAN Discriminator Loss & Mentzer Patch-FID/256
========================================================================================
Zero dependency on `taming-transformers` (runs cleanly on Google Colab Python 3.10-3.12!).
Architecture & hinge loss are 100% bit-for-bit identical to official DiT-IC (`models/losses.py`
and `eval/_update_patch_fid.py`).
"""

from typing import List, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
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
    if "Conv" in classname:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif "BatchNorm" in classname:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0.0)


class NLayerDiscriminator(nn.Module):
    """Standard Pix2Pix / VQGAN / DiT-IC 3-layer PatchGAN discriminator."""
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


class AdaptivePerceptualGANLoss(nn.Module):
    """
    Combines Pixel MSE + LPIPS (AlexNet) + DISTS + Adaptive-Weight PatchGAN Hinge Loss.
    Uses pixel-space gradient norm balancing ||grad_{x_hat} L_rec|| / ||grad_{x_hat} L_G||
    so adversarial weight adapts smoothly across all bitrates without extra decoder backward!
    """
    def __init__(
        self,
        device: str = "cuda",
        disc_start: int = 0,
        disc_weight: float = 0.25,
        pixel_weight: float = 1.0,
        lpips_weight: float = 1.0,
        dists_weight: float = 0.2,
    ):
        super().__init__()
        self.disc_start = disc_start
        self.disc_weight = disc_weight
        self.pixel_weight = pixel_weight
        self.lpips_weight = lpips_weight
        self.dists_weight = dists_weight

        self.lpips_fn = lpips.LPIPS(net="alex").to(device).eval()
        for p in self.lpips_fn.parameters():
            p.requires_grad = False

        self.dists_fn = pyiqa.create_metric("dists", as_loss=True).to(device).eval()
        for p in self.dists_fn.parameters():
            p.requires_grad = False

        self.discriminator = NLayerDiscriminator(input_nc=3, ndf=64, n_layers=3).to(device)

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
        if use_gan and global_step >= self.disc_start and self.disc_weight > 0.0:
            for p in self.discriminator.parameters():
                p.requires_grad = False
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits_fake = self.discriminator(x_rec.contiguous())
            g_raw = -torch.mean(logits_fake.float())

            if x_rec.requires_grad:
                rec_g = torch.autograd.grad(rec_loss, x_rec, retain_graph=True)[0]
                adv_g = torch.autograd.grad(g_raw, x_rec, retain_graph=True)[0]
                d_w = torch.norm(rec_g) / (torch.norm(adv_g) + 1e-4)
                d_w = torch.clamp(d_w, 0.0, 10.0).detach() * self.disc_weight
            else:
                d_w = torch.tensor(self.disc_weight, device=x_gt.device)

            g_weighted = d_w * g_raw
            adv_w_val = float(d_w.item())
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
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits_real = self.discriminator(x_gt.contiguous().detach())
            logits_fake = self.discriminator(x_rec_detached.contiguous().detach())
            d_loss = hinge_d_loss(logits_real.float(), logits_fake.float())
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
