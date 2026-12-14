"""Physics-preserving multi-term losses for anti-hallucination ultrasound reconstruction.

Prevents the two classic failure modes of learned ultrasound enhancement:
1. MSE-only over-smoothing (waxy/plastic tissue that erases microcalcifications and
   destroys Rayleigh speckle statistics).
2. Unconstrained adversarial generation (fabricated lesions/edges).

Combines:
- Pixelwise `L1` acoustic amplitude fidelity (dB domain)
- Differentiable 2D `SSIM` structural & contrast preservation
- Directional Axial + Lateral gradient & discrete Laplacian edge preservation (FWHM)
- Local patch contrast/variance matching (speckle texture fidelity)
- Convex Deep Supervision across all `K` Banach-contractive loop steps (`w_k = k / sum`).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _ssim_loss(pred: torch.Tensor, target: torch.Tensor, data_range: float = 2.0) -> torch.Tensor:
    """Differentiable `1 - SSIM` using 7x7 average pooling (fast & ONNX/compile friendly)."""
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    mu_x = F.avg_pool2d(pred, kernel_size=7, stride=1, padding=3)
    mu_y = F.avg_pool2d(target, kernel_size=7, stride=1, padding=3)
    sig_x2 = torch.clamp(F.avg_pool2d(pred * pred, 7, 1, 3) - mu_x * mu_x, min=0.0)
    sig_y2 = torch.clamp(F.avg_pool2d(target * target, 7, 1, 3) - mu_y * mu_y, min=0.0)
    sig_xy = F.avg_pool2d(pred * target, 7, 1, 3) - mu_x * mu_y
    num = (2.0 * mu_x * mu_y + c1) * (2.0 * sig_xy + c2)
    den = (mu_x * mu_x + mu_y * mu_y + c1) * (sig_x2 + sig_y2 + c2)
    ssim_map = num / torch.clamp(den, min=1e-8)
    return 1.0 - ssim_map.mean()


def _anisotropic_grad_lap_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Preserve axial (`dz`), lateral (`dx`), and discrete Laplacian high-frequency scatterers."""
    dz_p = pred[:, :, 1:, :] - pred[:, :, :-1, :]
    dz_t = target[:, :, 1:, :] - target[:, :, :-1, :]
    dx_p = pred[:, :, :, 1:] - pred[:, :, :, :-1]
    dx_t = target[:, :, :, 1:] - target[:, :, :, :-1]

    lap_p = pred - F.avg_pool2d(pred, kernel_size=3, stride=1, padding=1)
    lap_t = target - F.avg_pool2d(target, kernel_size=3, stride=1, padding=1)
    return 0.4 * F.l1_loss(dz_p, dz_t) + 0.4 * F.l1_loss(dx_p, dx_t) + 0.4 * F.l1_loss(lap_p, lap_t)


def _local_speckle_contrast_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Match local patch standard deviation so speckle texture & cyst contrast stay physical."""
    mu_p = F.avg_pool2d(pred, kernel_size=9, stride=1, padding=4)
    mu_t = F.avg_pool2d(target, kernel_size=9, stride=1, padding=4)
    std_p = torch.sqrt(torch.clamp(F.avg_pool2d(pred * pred, 9, 1, 4) - mu_p * mu_p, min=1e-6))
    std_t = torch.sqrt(torch.clamp(F.avg_pool2d(target * target, 9, 1, 4) - mu_t * mu_t, min=1e-6))
    return F.l1_loss(std_p, std_t)


class UltrasoundPhysicsLoss(nn.Module):
    """Multi-term clinical reconstruction loss with optional Deep Supervision over loops."""

    def __init__(
        self,
        w_l1: float = 1.0,
        w_ssim: float = 0.35,
        w_edge: float = 0.25,
        w_speckle: float = 0.15,
    ) -> None:
        super().__init__()
        self.w_l1 = float(w_l1)
        self.w_ssim = float(w_ssim)
        self.w_edge = float(w_edge)
        self.w_speckle = float(w_speckle)

    def single_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return (
            self.w_l1 * F.l1_loss(pred, target)
            + self.w_ssim * _ssim_loss(pred, target)
            + self.w_edge * _anisotropic_grad_lap_loss(pred, target)
            + self.w_speckle * _local_speckle_contrast_loss(pred, target)
        )

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        loop_preds: list[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if not loop_preds:
            return self.single_loss(pred, target)
        k_total = len(loop_preds)
        denom = float(k_total * (k_total + 1) // 2)
        loss = torch.zeros((), device=pred.device, dtype=pred.dtype)
        for idx, p_k in enumerate(loop_preds, start=1):
            loss = loss + (float(idx) / denom) * self.single_loss(p_k, target)
        return loss
