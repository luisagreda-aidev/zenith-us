"""Formally verified algebraic & physical 2D operators for Zenith-US ultrasound reconstruction.

Every operator enforces the exact mathematical invariants machine-checked in Lean 4.36.0
(`formal_lean/ZenithUSMath/`) and is 100% ONNX opset-17 native (zero `unfold`, zero `rot90`,
zero `complex64` ONNX hazards):

- `RationalSquash2D`: `z / (1 + |z|) ∈ (-1, 1)` (`rational_squash_strict_bounds`).
- `PadeRational2DOp`: pole-free Padé `[2/2]` activation (`pade22_denom_ge_one`).
- `SRADAnisotropicPDE2DOp`: anisotropic axial/lateral Perona-Malik / SRAD diffusion with
  strict CFL `lz, lx ∈ (0, 0.25)` guaranteeing `srad_anisotropic_2d_max_principle`.
- `TropicalMorphology2DOp`: zero-unfold 2D dilation, erosion, and TGC-offset-invariant
  morphological gradient (`tropical_2d_morph_gradient_tgc_invariant`).
- `HorizontalZ2EquivariantOp`: exact horizontal mirror `Z_2` symmetry preserving axial
  ultrasound physics (`z2_orbit_symmetrize_equivariant`).
- `CliffordIQRotor2DOp`: exact Cayley-parameterized `Cl(2,0)` unit rotors preserving
  quadrature I/Q energy (`clifford_iq_rotor_isometry`).
- `KuramotoPhaseCoherence2DOp`: coupled `S^1` phase oscillators gating incoherent speckle
  via the local Kuramoto Order Parameter `R(z, x) ∈ (0, 1]` (`kuramoto_order_param_sq_bounds`).
- `AxialLateralSelectiveScan2DOp`: multi-dilation axial/lateral gated context bank.
- `FastWeightPatientAdapter2DOp`: per-scan associative fast-weight acoustic adapter.
- `BoundedResidualReconHead`: Lean-4-certified anti-hallucination residual head
  `clamp(x0 + delta_max * rationalSquash(r), -1, 1)` (`clamped_recon_hallucination_ceiling`).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def safe_group_norm(channels: int, max_groups: int = 8) -> nn.GroupNorm:
    """Pick the largest valid GroupNorm group count dividing `channels`."""
    g = min(max_groups, channels)
    while g > 1 and (channels % g) != 0:
        g -= 1
    return nn.GroupNorm(num_groups=max(g, 1), num_channels=channels)


class RationalSquash2D(nn.Module):
    """Exact algebraic squash `psi(z) = z / (1 + |z|) ∈ (-1, 1)` (Lean 4 certified)."""

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return z / (1.0 + z.abs())


class PadeRational2DOp(nn.Module):
    """Pole-free Padé `[2/2]` rational activation (`denom = 1 + |b1*x + b2*x^2| >= 1`)."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.a0 = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.a1 = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.a2 = nn.Parameter(torch.full((1, channels, 1, 1), 0.12))
        self.b1 = nn.Parameter(torch.full((1, channels, 1, 1), 0.25))
        self.b2 = nn.Parameter(torch.full((1, channels, 1, 1), 0.05))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x2 = x * x
        num = self.a0 + self.a1 * x + self.a2 * x2
        den = 1.0 + (self.b1 * x + self.b2 * x2).abs()
        return num / den


class SRADAnisotropicPDE2DOp(nn.Module):
    """Learnable 2D Anisotropic Perona-Malik / SRAD Reaction-Diffusion PDE.

    Uses distinct learnable axial (`lz`) and lateral (`lx`) step sizes bounded strictly
    in `(0, 0.25)` so `lz*(gN+gS) + lx*(gW+gE) < 1`, certifying the Lean 4 discrete
    maximum principle (`srad_anisotropic_2d_max_principle`: zero artificial bright spikes).
    """

    def __init__(self, channels: int, steps: int = 2) -> None:
        super().__init__()
        self.steps = max(int(steps), 1)
        # Separate axial (depth) vs lateral edge thresholds kappa_z, kappa_x
        self.log_kappa_z = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.log_kappa_x = nn.Parameter(torch.zeros(1, channels, 1, 1))
        # Step logits mapped via 0.24 * sigmoid -> strictly in (0, 0.24) => 2*lz + 2*lx < 0.96 < 1
        self.lz_logit = nn.Parameter(torch.full((1, channels, 1, 1), -0.5))
        self.lx_logit = nn.Parameter(torch.full((1, channels, 1, 1), -0.5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = x
        inv_kz2 = torch.exp(-2.0 * self.log_kappa_z.clamp(-3.0, 3.0))
        inv_kx2 = torch.exp(-2.0 * self.log_kappa_x.clamp(-3.0, 3.0))
        lz = 0.24 * torch.sigmoid(self.lz_logit)
        lx = 0.24 * torch.sigmoid(self.lx_logit)

        for _ in range(self.steps):
            u_pad = F.pad(u, (1, 1, 1, 1), mode="replicate")
            dN = u_pad[:, :, :-2, 1:-1] - u
            dS = u_pad[:, :, 2:, 1:-1] - u
            dW = u_pad[:, :, 1:-1, :-2] - u
            dE = u_pad[:, :, 1:-1, 2:] - u

            gN = 1.0 / (1.0 + dN * dN * inv_kz2)
            gS = 1.0 / (1.0 + dS * dS * inv_kz2)
            gW = 1.0 / (1.0 + dW * dW * inv_kx2)
            gE = 1.0 / (1.0 + dE * dE * inv_kx2)

            u = u + lz * (gN * dN + gS * dS) + lx * (gW * dW + gE * dE)
        return u


class TropicalMorphology2DOp(nn.Module):
    """Zero-unfold 2D Tropical Semiring Morphology (TGC / gain-offset invariant gradient)."""

    def __init__(self, channels: int, kernel_size: int = 3) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.pad = kernel_size // 2
        self.mix = nn.Conv2d(channels * 3, channels, kernel_size=1, bias=False)
        self.norm = safe_group_norm(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dil = F.max_pool2d(x, kernel_size=self.kernel_size, stride=1, padding=self.pad)
        ero = -F.max_pool2d(-x, kernel_size=self.kernel_size, stride=1, padding=self.pad)
        grad = dil - ero  # Exact Lean 4 TGC/gain-offset invariant!
        mid = 0.5 * (dil + ero)
        feat = torch.cat([grad, mid - x, dil - mid], dim=1)
        return x + self.norm(self.mix(feat))


class HorizontalZ2EquivariantOp(nn.Module):
    """Exact horizontal mirror (`Z_2`) equivariant anisotropic spatial operator.

    Unlike `D_4` (which breaks axial-vs-lateral ultrasound physics by rotating depth into
    width), `Z_2` exploits the true left-right probe symmetry while preserving directional
    axial depth attenuation and lateral beam profiles.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.dw_ax = nn.Conv2d(
            channels, channels, kernel_size=(5, 1), padding=(2, 0), groups=channels, bias=False
        )
        self.dw_lat = nn.Conv2d(
            channels, channels, kernel_size=(1, 3), padding=(0, 1), groups=channels, bias=False
        )
        self.pw = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.norm = safe_group_norm(channels)
        self.act = PadeRational2DOp(channels)

    def _branch(self, x: torch.Tensor) -> torch.Tensor:
        return self.pw(self.dw_ax(x) + self.dw_lat(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y_id = self._branch(x)
        y_flip = torch.flip(self._branch(torch.flip(x, dims=[-1])), dims=[-1])
        return self.act(self.norm(0.5 * (y_id + y_flip)))


class CliffordIQRotor2DOp(nn.Module):
    """Exact `Cl(2,0)` Baseband Quadrature Rotor + Antisymmetric Wedge Coupling.

    Parameterizes unit rotors `(c, s)` via rational Cayley map `c = (1 - t^2)/(1 + t^2)`,
    `s = 2t/(1 + t^2)` satisfying `c^2 + s^2 = 1` identically (Lean 4 `clifford_iq_rotor_isometry`).
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        if channels % 2 != 0:
            raise ValueError(f"CliffordIQRotor2DOp requires even channels, got {channels}")
        half = channels // 2
        self.half = half
        self.rotor_gen = nn.Conv2d(channels, half, kernel_size=3, padding=1, groups=half, bias=True)
        self.wedge_proj = nn.Conv2d(half, channels, kernel_size=1, bias=False)
        self.norm = safe_group_norm(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_i, x_q = x[:, : self.half], x[:, self.half :]
        t = 0.5 * torch.tanh(self.rotor_gen(x))
        t2 = t * t
        denom = 1.0 + t2
        c = (1.0 - t2) / denom
        s = (2.0 * t) / denom

        # Exact orthogonal Clifford sandwich rotation (preserves I^2 + Q^2!)
        r_i = c * x_i - s * x_q
        r_q = s * x_i + c * x_q
        rotated = torch.cat([r_i, r_q], dim=1)

        # Antisymmetric bivector wedge coupling with local neighborhood
        x_i_s = F.avg_pool2d(x_i, kernel_size=3, stride=1, padding=1)
        x_q_s = F.avg_pool2d(x_q, kernel_size=3, stride=1, padding=1)
        wedge = x_i * x_q_s - x_q * x_i_s
        return self.norm(rotated + 0.25 * self.wedge_proj(wedge))


class KuramotoPhaseCoherence2DOp(nn.Module):
    """Spatially-Coupled `S^1` Kuramoto Phase-Coherence Operator (continuous neural PCF).

    Evolves unit phasors `(u, v)` on `S^1` along tangent direction `(-v, u)` (guaranteed
    nonsingular by Lean 4 `kuramoto_s1_step_nonsingular`) and modulates amplitudes by the
    local Kuramoto Order Parameter `R(z, x) = ||avg_3x3(u, v)|| ∈ (0, 1]`, preserving
    phase-coherent reflectors while suppressing incoherent speckle clutter.
    """

    def __init__(self, channels: int, steps: int = 2) -> None:
        super().__init__()
        if channels % 2 != 0:
            raise ValueError(f"KuramotoPhaseCoherence2DOp requires even channels, got {channels}")
        self.half = channels // 2
        self.steps = max(int(steps), 1)
        self.coupling = nn.Parameter(torch.full((1, self.half, 1, 1), 0.35))
        self.coherence_gain = nn.Parameter(torch.full((1, self.half, 1, 1), 0.5))
        self.out_proj = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.norm = safe_group_norm(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xi, xq = x[:, : self.half], x[:, self.half :]
        eps = 1e-5
        amp = torch.sqrt(xi * xi + xq * xq + eps)
        u = xi / amp
        v = xq / amp

        k_cpl = 0.5 * torch.tanh(self.coupling)
        for _ in range(self.steps):
            u_bar = F.avg_pool2d(u, kernel_size=3, stride=1, padding=1)
            v_bar = F.avg_pool2d(v, kernel_size=3, stride=1, padding=1)
            # sin(theta_bar - theta) = u * v_bar - v * u_bar
            dtheta = k_cpl * (u * v_bar - v * u_bar)
            # Tangent step (u - d*v, v + d*u): squared norm = 1 + d^2 >= 1 > 0
            u_new = u - dtheta * v
            v_new = v + dtheta * u
            inv_n = torch.rsqrt(u_new * u_new + v_new * v_new + eps)
            u = u_new * inv_n
            v = v_new * inv_n

        # Local Kuramoto Order Parameter R(z, x) in (0, 1]
        u_mean = F.avg_pool2d(u, kernel_size=3, stride=1, padding=1)
        v_mean = F.avg_pool2d(v, kernel_size=3, stride=1, padding=1)
        order_r = torch.sqrt((u_mean * u_mean + v_mean * v_mean).clamp(min=eps, max=1.0))

        # Gate amplitude smoothly by phase coherence R(z, x)
        gate = (1.0 - torch.sigmoid(self.coherence_gain)) + torch.sigmoid(self.coherence_gain) * order_r
        amp_mod = amp * gate
        out = torch.cat([amp_mod * u, amp_mod * v], dim=1)
        return self.norm(self.out_proj(out))


class AxialLateralSelectiveScan2DOp(nn.Module):
    """ONNX-native multi-dilation axial/lateral gated context scan.

    Tracks long-range axial attenuation/shadow rays (dilations 1, 3, 6 along depth `H`)
    and lateral beam sidelobe structure (dilations 1, 3 along `W`).
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.ax1 = nn.Conv2d(channels, channels, (3, 1), padding=(1, 0), dilation=(1, 1), groups=channels, bias=False)
        self.ax3 = nn.Conv2d(channels, channels, (3, 1), padding=(3, 0), dilation=(3, 1), groups=channels, bias=False)
        self.ax6 = nn.Conv2d(channels, channels, (3, 1), padding=(6, 0), dilation=(6, 1), groups=channels, bias=False)
        self.lat1 = nn.Conv2d(channels, channels, (1, 3), padding=(0, 1), dilation=(1, 1), groups=channels, bias=False)
        self.lat3 = nn.Conv2d(channels, channels, (1, 3), padding=(0, 3), dilation=(1, 3), groups=channels, bias=False)
        self.gate = nn.Conv2d(channels, channels * 2, kernel_size=1, bias=True)
        self.out_proj = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.norm = safe_group_norm(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ax = (self.ax1(x) + self.ax3(x) + self.ax6(x)) / 3.0
        lat = 0.5 * (self.lat1(x) + self.lat3(x))
        g_ax, g_lat = self.gate(x).chunk(2, dim=1)
        fused = torch.sigmoid(g_ax) * ax + torch.sigmoid(g_lat) * lat
        return self.norm(self.out_proj(fused))


class FastWeightPatientAdapter2DOp(nn.Module):
    """Per-scan low-rank associative fast-weight acoustic tissue adapter.

    Builds an online associative key-value matrix `W_fast = sum_p k_p v_p^T` directly from
    the current ultrasound frame so the network adapts on-the-fly to patient-specific
    attenuation, sound speed, and scanner frequency without retraining.
    """

    def __init__(self, channels: int, rank: int = 12) -> None:
        super().__init__()
        self.rank = min(rank, channels)
        self.to_qkv = nn.Conv2d(channels, self.rank * 3, kernel_size=1, bias=False)
        self.to_out = nn.Conv2d(self.rank, channels, kernel_size=1, bias=False)
        self.scale = nn.Parameter(torch.tensor(0.25))
        self.norm = safe_group_norm(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, _, h, w = x.shape
        qkv = self.to_qkv(x)
        q, k, v = qkv.chunk(3, dim=1)  # each [B, R, H, W]
        q_flat = q.flatten(2)  # [B, R, N]
        k_flat = k.flatten(2)
        v_flat = v.flatten(2)

        # Unit-norm keys guarantee bounded contraction
        k_norm = k_flat * torch.rsqrt((k_flat * k_flat).sum(dim=1, keepdim=True) + 1e-5)
        q_norm = q_flat * torch.rsqrt((q_flat * q_flat).sum(dim=1, keepdim=True) + 1e-5)

        # Fast-weight matrix [B, R, R] normalized by spatial pixel count N (pure tensor op -> ONNX dynamic H,W safe)
        n_pix = (q_flat[:, :1, :] * 0.0 + 1.0).sum(dim=-1, keepdim=True).clamp(min=1.0)
        w_fast = torch.bmm(v_flat, k_norm.transpose(1, 2)) / n_pix
        adapted = torch.bmm(w_fast, q_norm).view(bsz, self.rank, h, w)
        return self.norm(x + torch.tanh(self.scale) * self.to_out(adapted))


class BoundedResidualReconHead(nn.Module):
    """Formally verified anti-hallucination residual reconstruction head.

    Implements the exact Lean 4 theorem `clamped_recon_hallucination_ceiling`:
        `y_hat = clamp(x_bmode + delta_max * rationalSquash(r), -1, 1)`
    guaranteeing `y_hat ∈ [-1, 1]` and `|y_hat - x_bmode| < delta_max` everywhere.
    """

    def __init__(self, in_channels: int, delta_max: float = 0.65) -> None:
        super().__init__()
        if delta_max <= 0.0:
            raise ValueError(f"delta_max must be > 0, got {delta_max}")
        self.delta_max = float(delta_max)
        self.proj = nn.Conv2d(in_channels, 1, kernel_size=3, padding=1, bias=True)
        # Initialize close to zero so network starts near exact measured identity `y_hat ≈ x0`
        nn.init.zeros_(self.proj.bias)
        nn.init.normal_(self.proj.weight, std=0.01)
        self.squash = RationalSquash2D()

    def forward(self, features: torch.Tensor, x_bmode: torch.Tensor) -> torch.Tensor:
        r = self.proj(features)
        delta = self.delta_max * self.squash(r)
        return torch.clamp(x_bmode + delta, min=-1.0, max=1.0)
