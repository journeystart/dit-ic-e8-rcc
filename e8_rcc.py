"""
Scale-Modulated E8 Lattice Channel Simulation (Flow-Aligned E8-RCC)
===================================================================
Core mathematical operators for:
  1. Exact O(1) Conway & Sloane (1982) nearest-neighbor E8 quantizer Q_{E8}(x)
  2. Exact O(1) zero-rejection Voronoi uniform sampler U ~ Unif(V_{E8})
  3. Exact Archimedes-Chi10 radial scale modulation S = sqrt(1296/929) * Chi_10
  4. Exact lossless coset bijection: lambda in E8 <-> (c, k1..k7, m8)
  5. Strictly orthogonal channel rotation Q in O(32) (496 params)
  6. Zero-parameter closed-form Rectified Flow alignment:
       t* = sigma_q / (1 + sigma_q),   y_{t*} = y_tilde / (1 + sigma_q)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# Exact normalized second moment of unit-volume E8 Voronoi cell (Conway & Sloane, IEEE TIT 1982)
G_E8 = 929.0 / 12960.0  # ~0.0716820987654321
CHI10_SCALE_CONST = math.sqrt(1.0 / (10.0 * G_E8))  # sqrt(1296 / 929) ~ 1.1811203

# Standard upper-triangular generator matrix of E8 with det(G_E8) = 1
# Columns (or rows) generate E8 = D8 U (D8 + 0.5*1_8).
# Using row-basis G so that v = w @ G is in E8 for all integer row vectors w in Z^8:
# Verify det(G) = 2 * 1^6 * 0.5 = 1, every row has all-int even sum or all-half-int even sum!
_E8_BASIS_ROWS = [
    [2.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0],
    [-1.0, 1.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0],
    [0.0, -1.0,  1.0,  0.0,  0.0,  0.0,  0.0,  0.0],
    [0.0,  0.0, -1.0,  1.0,  0.0,  0.0,  0.0,  0.0],
    [0.0,  0.0,  0.0, -1.0,  1.0,  0.0,  0.0,  0.0],
    [0.0,  0.0,  0.0,  0.0, -1.0,  1.0,  0.0,  0.0],
    [0.0,  0.0,  0.0,  0.0,  0.0, -1.0,  1.0,  0.0],
    [0.5,  0.5,  0.5,  0.5,  0.5,  0.5,  0.5,  0.5],
]


def get_e8_basis(device, dtype=torch.float32):
    return torch.tensor(_E8_BASIS_ROWS, device=device, dtype=dtype)


def nearest_d8(x: torch.Tensor) -> torch.Tensor:
    """
    Exact O(1) Conway-Sloane (1982) nearest-neighbor quantizer for D8 = {k in Z^8 : sum(k) is even}.
    Args:
        x: Tensor of shape (..., 8)
    Returns:
        k: Tensor of shape (..., 8) with integer values summing to an even integer.
    """
    k = torch.round(x)
    diff = x - k
    # Parity check: sum(k) mod 2
    parity = torch.remainder(k.sum(dim=-1), 2.0)  # 0.0 or 1.0
    is_odd = parity > 0.5

    if is_odd.any():
        # Find coordinate with largest |x_i - k_i| and flip rounding direction by +-1 toward x_i
        worst_idx = diff.abs().argmax(dim=-1, keepdim=True)  # (..., 1)
        worst_diff = torch.gather(diff, -1, worst_idx)
        # If worst_diff == 0 (exact tie), step +1
        step = torch.where(worst_diff >= 0.0, torch.ones_like(worst_diff), -torch.ones_like(worst_diff))
        delta = torch.zeros_like(k)
        delta.scatter_(-1, worst_idx, step)
        k = torch.where(is_odd.unsqueeze(-1), k + delta, k)
    return k


def nearest_e8(x: torch.Tensor):
    """
    Exact O(1) Conway-Sloane (1982) nearest-neighbor quantizer for E8 = D8 U (D8 + 0.5*1_8).
    Args:
        x: Tensor of shape (..., 8)
    Returns:
        lam: Tensor of shape (..., 8), exact nearest E8 lattice point
        coset: Bool/Int tensor of shape (...), 0 if in D8, 1 if in D8 + 0.5
    """
    cand0 = nearest_d8(x)
    cand1 = nearest_d8(x - 0.5) + 0.5

    dist0 = ((x - cand0) ** 2).sum(dim=-1)
    dist1 = ((x - cand1) ** 2).sum(dim=-1)

    use_c1 = dist1 < dist0
    lam = torch.where(use_c1.unsqueeze(-1), cand1, cand0)
    coset = use_c1.to(torch.int32)
    return lam, coset


def sample_voronoi_e8(batch_shape, device, generator=None, dtype=torch.float32) -> torch.Tensor:
    """
    Exact O(1) zero-rejection uniform sampler on the Voronoi cell V(E8).
    Since P = G_E8 * [0, 1)^8 and V(E8) are both fundamental domains of E8 (vol = 1),
    U = P - Q_{E8}(P) is strictly Uniform(V(E8)) (Zamir & Feder 1992).
    Args:
        batch_shape: tuple of leading dimensions; output shape is (*batch_shape, 8).
    """
    w = torch.rand((*batch_shape, 8), device=device, generator=generator, dtype=dtype)
    basis = get_e8_basis(device=device, dtype=dtype)
    p = w @ basis  # (..., 8) in fundamental parallelotope
    lam, _ = nearest_e8(p)
    u = p - lam  # strictly inside V(E8)
    return u


def sample_chi10_scale(batch_shape, device, generator=None, dtype=torch.float32) -> torch.Tensor:
    """
    Sample shared radial modulation scalar S = sqrt(1/(10*G_E8)) * R_chi, where R_chi ~ Chi_10.
    Guarantees Cov(S * V_{E8}) = I_8 exactly!
    Args:
        batch_shape: tuple of leading dimensions; output shape is (*batch_shape, 1).
    """
    g = torch.randn((*batch_shape, 10), device=device, generator=generator, dtype=dtype)
    r_chi = torch.sqrt((g ** 2).sum(dim=-1, keepdim=True).clamp(min=1e-12))
    return CHI10_SCALE_CONST * r_chi


def encode_e8_coset(lam: torch.Tensor):
    """
    Exact lossless bijection: lam in E8 (..., 8) -> (c, k_first7, m8)
      - c in {0, 1}          : coset bit (...,)
      - k_first7 in Z^7      : first 7 integer coordinates (..., 7)
      - m8 in Z              : 8th integer coordinate halved using known parity (...,)
    """
    # Check whether fractional part is 0.5
    c = torch.round((lam[..., 0] - torch.floor(lam[..., 0])) * 2.0).to(torch.int32)  # 0 or 1
    k_all = torch.round(lam - 0.5 * c.unsqueeze(-1).to(lam.dtype)).to(torch.int32)  # in D8
    k_first7 = k_all[..., :7]
    parity7 = torch.remainder(k_first7.sum(dim=-1), 2).to(torch.int32)  # 0 or 1
    k8 = k_all[..., 7]
    # Since sum(k_all) is even, (k8 - parity7) is guaranteed to be even!
    m8 = torch.div(k8 - parity7, 2, rounding_mode="trunc").to(torch.int32)
    return c, k_first7, m8


def decode_e8_coset(c: torch.Tensor, k_first7: torch.Tensor, m8: torch.Tensor, dtype=torch.float32) -> torch.Tensor:
    """Inverse lossless bijection: (c, k_first7, m8) -> lam in E8 (..., 8)."""
    parity7 = torch.remainder(k_first7.sum(dim=-1), 2).to(torch.int32)
    k8 = 2 * m8 + parity7
    k_all = torch.cat([k_first7, k8.unsqueeze(-1)], dim=-1).to(dtype)
    lam = k_all + 0.5 * c.unsqueeze(-1).to(dtype)
    return lam


class Orthogonal32(nn.Module):
    """
    Strictly orthogonal 32x32 channel rotation Q in O(32) via Cayley/matrix-exp parametrization.
    Has only 496 free parameters and strictly preserves isotropic Gaussian noise: Q^T N(0, I) = N(0, I).
    """
    def __init__(self, channels: int = 32):
        super().__init__()
        self.channels = channels
        self.linear = nn.utils.parametrizations.orthogonal(
            nn.Linear(channels, channels, bias=False),
            orthogonal_map="cayley",
        )
        # Initialize close to identity so pretrained DC-AE channels start undisturbed
        nn.init.eye_(self.linear.weight)

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        """y: (B, C, H, W) -> Q y: (B, C, H, W)"""
        B, C, H, W = y.shape
        y_flat = y.permute(0, 2, 3, 1).reshape(-1, C)
        z_flat = self.linear(y_flat)
        return z_flat.reshape(B, H, W, C).permute(0, 3, 1, 2).contiguous()

    def inverse(self, z: torch.Tensor) -> torch.Tensor:
        """z: (B, C, H, W) -> Q^T z: (B, C, H, W)"""
        B, C, H, W = z.shape
        W_mat = self.linear.weight  # (C, C), strictly orthogonal
        z_flat = z.permute(0, 2, 3, 1).reshape(-1, C)
        y_flat = z_flat @ W_mat  # since forward did z = y @ W_mat^T, inverse is z @ W_mat!
        return y_flat.reshape(B, H, W, C).permute(0, 3, 1, 2).contiguous()


def flow_align_closed_form(y_tilde: torch.Tensor, sigma_q: torch.Tensor):
    """
    Zero-parameter exact Rectified Flow alignment:
        y_tilde = y_0 + sigma_q * eps
        t*      = sigma_q / (1 + sigma_q)
        y_{t*}  = y_tilde / (1 + sigma_q) = (1 - t*) * y_0 + t* * eps
    """
    t_star = sigma_q / (1.0 + sigma_q)
    y_t_star = y_tilde / (1.0 + sigma_q)
    return y_t_star, t_star


def e8_channel_simulate(
    z0: torch.Tensor,
    sigma_q: torch.Tensor,
    use_chi10: bool = True,
    shared_seed: int = None,
    return_symbols: bool = False,
):
    """
    Scale-Modulated 4xE8 Lattice Channel Simulation for (B, 32, H, W) tensor.
    During training: uses exact unbiased reparameterization gradient:
        z_tilde = z0 + sigma_q * S * stop_grad(V_{E8})
    Args:
        z0: (B, 32, H, W)
        sigma_q: broadcastable to (B, 4, H, W) or (B, 1, H, W) or scalar
        use_chi10: if True, apply Chi_10 radial modulation (exact unit-cov unbounded Gaussian approx);
                   if False, use pure E8 Voronoi uniform scaled by 1/sqrt(G_E8) (exact unit-cov bounded ball approx).
    """
    B, C, H, W = z0.shape
    assert C % 8 == 0, f"Channels {C} must be divisible by 8"
    G = C // 8
    # Reshape to (B, H, W, G, 8)
    z_blk = z0.permute(0, 2, 3, 1).reshape(B, H, W, G, 8)

    if isinstance(sigma_q, (int, float)):
        sig = torch.full((B, H, W, G, 1), float(sigma_q), device=z0.device, dtype=z0.dtype)
    else:
        if sigma_q.dim() == 4:
            # (B, 1 or G or C, H, W)
            if sigma_q.shape[1] == 1:
                sig = sigma_q.permute(0, 2, 3, 1).unsqueeze(-1).expand(B, H, W, G, 1)
            elif sigma_q.shape[1] == G:
                sig = sigma_q.permute(0, 2, 3, 1).unsqueeze(-1)
            else:
                sig = sigma_q.permute(0, 2, 3, 1).reshape(B, H, W, G, 8).mean(dim=-1, keepdim=True)
        else:
            sig = sigma_q.reshape(B, H, W, G, 1)

    gen = None
    if shared_seed is not None:
        gen = torch.Generator(device=z0.device)
        gen.manual_seed(shared_seed)

    u = sample_voronoi_e8((B, H, W, G), device=z0.device, generator=gen, dtype=z0.dtype)
    if use_chi10:
        S = sample_chi10_scale((B, H, W, G), device=z0.device, generator=gen, dtype=z0.dtype)
    else:
        S = torch.full((B, H, W, G, 1), 1.0 / math.sqrt(G_E8), device=z0.device, dtype=z0.dtype)

    step = (sig * S).clamp(min=1e-6)
    z_scaled = z_blk / step
    lam, coset = nearest_e8(z_scaled + u)

    # Quantization error V = lam - (z_scaled + u) is strictly Uniform(-V(E8)), independent of z0 & sigma_q!
    v_err = (lam - (z_scaled + u)).detach()
    # Exact forward value == step * (lam - u) == z_blk + sig * S * v_err, with exact reparam gradient!
    z_tilde_blk = z_blk + sig * S * v_err
    z_tilde = z_tilde_blk.reshape(B, H, W, C).permute(0, 3, 1, 2).contiguous()

    if return_symbols:
        c, k7, m8 = encode_e8_coset(lam)
        return z_tilde, {"lam": lam, "c": c, "k7": k7, "m8": m8, "S": S, "u": u, "step": step}
    return z_tilde
