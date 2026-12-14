"""IEEE TUFFC clinical and physical ultrasound image quality metrics.

Implements the standard anti-cheating ultrasound beamforming evaluation suite:
- **gCNR** (Generalized Contrast-to-Noise Ratio, Rodriguez-Molares et al., IEEE TUFFC 2020):
  dynamic-range invariant overlap metric in `[0, 1]`.
- **CNR** & **CR (dB)** on hypoechoic/anechoic cysts (PICMUS IEEE IUS 2016 convention).
- **FWHM (-6 dB axial & lateral resolution in mm)** on point scatterers with sub-pixel
  linear crossing interpolation.
- **Speckle SNR (sSNR = mu / sigma)** on envelope magnitude (Rayleigh theoretical ~ 1.91).
- **PSNR (dB), L1 (dB), SSIM**, and **empirical anti-hallucination ceiling audit**
  `max(|y_hat - x0|)` verifying our Lean 4 safety bound.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


def bmode_norm_to_db(bmode_norm: np.ndarray, dynamic_range_db: float = 60.0) -> np.ndarray:
    """Convert normalized B-mode `[-1, 1]` to decibels `[-dynamic_range_db, 0]`."""
    return 0.5 * (np.asarray(bmode_norm, dtype=np.float64) - 1.0) * float(dynamic_range_db)


def db_to_envelope(bmode_db: np.ndarray) -> np.ndarray:
    """Convert dB B-mode `[-DR, 0]` back to linear envelope magnitude `(0, 1]`."""
    return np.power(10.0, np.asarray(bmode_db, dtype=np.float64) / 20.0)


def compute_gcnr(
    roi_inside: np.ndarray,
    roi_outside: np.ndarray,
    n_bins: int = 256,
) -> float:
    """Generalized Contrast-to-Noise Ratio (Rodriguez-Molares et al., IEEE TUFFC 2020).

    Invariant to monotonic dynamic-range stretching or gray-level remapping:
    `gCNR = 1 - sum_b min(p_in(b), p_out(b)) ∈ [0, 1]`.
    """
    a = np.asarray(roi_inside, dtype=np.float64).ravel()
    b = np.asarray(roi_outside, dtype=np.float64).ravel()
    if a.size == 0 or b.size == 0:
        return float("nan")
    lo = float(min(a.min(), b.min()))
    hi = float(max(a.max(), b.max()))
    if hi <= lo + 1e-12:
        return 0.0
    bins = np.linspace(lo, hi, n_bins + 1)
    p_in, _ = np.histogram(a, bins=bins)
    p_out, _ = np.histogram(b, bins=bins)
    p_in = p_in.astype(np.float64) / max(float(p_in.sum()), 1.0)
    p_out = p_out.astype(np.float64) / max(float(p_out.sum()), 1.0)
    ovl = float(np.minimum(p_in, p_out).sum())
    return float(np.clip(1.0 - ovl, 0.0, 1.0))


def compute_cnr_and_cr(
    roi_inside_db: np.ndarray,
    roi_outside_db: np.ndarray,
    eps: float = 1e-9,
) -> tuple[float, float]:
    """Compute Contrast-to-Noise Ratio (dB, PICMUS convention) and Contrast Ratio (dB).

    - `CR_dB = mean(ROI_in_dB) - mean(ROI_out_dB)` (more negative = cleaner anechoic cyst).
    - `CNR_dB = 20 * log10(|mu_in - mu_out| / sqrt(0.5 * (var_in + var_out)))` on linear
      envelope amplitude (consistent with PICMUS / CUBDL).
    """
    in_db = np.asarray(roi_inside_db, dtype=np.float64).ravel()
    out_db = np.asarray(roi_outside_db, dtype=np.float64).ravel()
    if in_db.size == 0 or out_db.size == 0:
        return float("nan"), float("nan")

    cr_db = float(in_db.mean() - out_db.mean())
    env_in = db_to_envelope(in_db)
    env_out = db_to_envelope(out_db)
    num = abs(float(env_in.mean() - env_out.mean()))
    den = math.sqrt(0.5 * (float(env_in.var()) + float(env_out.var())) + eps)
    cnr_db = 20.0 * math.log10(max(num, eps) / den)
    return float(cnr_db), float(cr_db)


def compute_speckle_snr(roi_db: np.ndarray, eps: float = 1e-9) -> float:
    """Envelope Speckle SNR (`mu / sigma`; theoretical Rayleigh fully-developed ~ 1.91)."""
    env = db_to_envelope(roi_db).ravel()
    if env.size == 0:
        return float("nan")
    return float(env.mean() / (env.std() + eps))


def _crossing_width_1d(profile_db: np.ndarray, coords_m: np.ndarray, peak_idx: int, drop_db: float = -6.0) -> float:
    """Sub-pixel linear interpolation of `-6 dB` width in millimeters."""
    rel = profile_db - float(profile_db[peak_idx])
    # Search left
    left_coord = float(coords_m[0])
    for i in range(peak_idx, 0, -1):
        if rel[i - 1] <= drop_db <= rel[i]:
            denom = float(rel[i] - rel[i - 1])
            frac = 0.0 if abs(denom) < 1e-12 else (drop_db - float(rel[i - 1])) / denom
            left_coord = float(coords_m[i - 1] + frac * (coords_m[i] - coords_m[i - 1]))
            break
    # Search right
    right_coord = float(coords_m[-1])
    for i in range(peak_idx, len(rel) - 1):
        if rel[i + 1] <= drop_db <= rel[i]:
            denom = float(rel[i] - rel[i + 1])
            frac = 0.0 if abs(denom) < 1e-12 else (float(rel[i]) - drop_db) / denom
            right_coord = float(coords_m[i] + frac * (coords_m[i + 1] - coords_m[i]))
            break
    return abs(right_coord - left_coord) * 1000.0


def compute_fwhm_mm(
    bmode_db: np.ndarray,
    x_axis_m: np.ndarray,
    z_axis_m: np.ndarray,
    center_x_m: float,
    center_z_m: float,
    window_mm: float = 3.5,
) -> tuple[float, float]:
    """Compute `(axial_fwhm_mm, lateral_fwhm_mm)` at `-6 dB` around a point scatterer."""
    half = (window_mm * 1e-3) * 0.5
    z_mask = np.abs(z_axis_m - center_z_m) <= half
    x_mask = np.abs(x_axis_m - center_x_m) <= half
    if not np.any(z_mask) or not np.any(x_mask):
        return float("nan"), float("nan")
    patch = bmode_db[np.ix_(z_mask, x_mask)]
    z_sub = z_axis_m[z_mask]
    x_sub = x_axis_m[x_mask]
    pz, px = np.unravel_index(int(np.argmax(patch)), patch.shape)
    axial_mm = _crossing_width_1d(patch[:, px], z_sub, int(pz), drop_db=-6.0)
    lateral_mm = _crossing_width_1d(patch[pz, :], x_sub, int(px), drop_db=-6.0)
    return float(axial_mm), float(lateral_mm)


def compute_psnr_db(pred_norm: np.ndarray, target_norm: np.ndarray, data_range: float = 2.0) -> float:
    """Peak Signal-to-Noise Ratio (dB) between normalized `[-1, 1]` B-mode images."""
    diff = np.asarray(pred_norm, dtype=np.float64) - np.asarray(target_norm, dtype=np.float64)
    mse = float(np.mean(diff * diff))
    if mse <= 1e-12:
        return 100.0
    return float(10.0 * math.log10((data_range * data_range) / mse))


def compute_l1_db(pred_norm: np.ndarray, target_norm: np.ndarray, dynamic_range_db: float = 60.0) -> float:
    """Mean Absolute Error directly in decibels (dB)."""
    pred_db = bmode_norm_to_db(pred_norm, dynamic_range_db)
    tgt_db = bmode_norm_to_db(target_norm, dynamic_range_db)
    return float(np.mean(np.abs(pred_db - tgt_db)))


def compute_ssim_2d(pred_norm: np.ndarray, target_norm: np.ndarray, data_range: float = 2.0) -> float:
    """Structural Similarity Index (SSIM) via fast uniform 11x11 window (no heavy deps)."""
    from scipy.ndimage import uniform_filter

    x = np.asarray(pred_norm, dtype=np.float64)
    y = np.asarray(target_norm, dtype=np.float64)
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    mu_x = uniform_filter(x, size=11)
    mu_y = uniform_filter(y, size=11)
    sigma_x2 = np.maximum(uniform_filter(x * x, size=11) - mu_x * mu_x, 0.0)
    sigma_y2 = np.maximum(uniform_filter(y * y, size=11) - mu_y * mu_y, 0.0)
    sigma_xy = uniform_filter(x * y, size=11) - mu_x * mu_y
    num = (2.0 * mu_x * mu_y + c1) * (2.0 * sigma_xy + c2)
    den = (mu_x * mu_x + mu_y * mu_y + c1) * (sigma_x2 + sigma_y2 + c2)
    return float(np.mean(num / np.maximum(den, 1e-12)))


@dataclass
class CystROI:
    cx_mm: float
    cz_mm: float
    r_in_mm: float
    r_out_inner_mm: float
    r_out_outer_mm: float


# Standard PICMUS simulation & experimental contrast cyst ROIs (Liebgott et al., IEEE IUS 2016)
PICMUS_SIM_CYSTS: tuple[CystROI, ...] = tuple(
    CystROI(cx_mm=cx, cz_mm=cz, r_in_mm=2.5, r_out_inner_mm=3.5, r_out_outer_mm=5.5)
    for cz in (18.0, 30.0, 42.0)
    for cx in (-12.0, 0.0, 12.0)
)

PICMUS_EXP_CYSTS: tuple[CystROI, ...] = (
    CystROI(cx_mm=-0.3, cz_mm=14.9, r_in_mm=1.8, r_out_inner_mm=3.5, r_out_outer_mm=6.0),
    CystROI(cx_mm=-0.3, cz_mm=42.8, r_in_mm=1.8, r_out_inner_mm=3.5, r_out_outer_mm=6.0),
)


def evaluate_cyst_rois(
    bmode_db: np.ndarray,
    x_axis_m: np.ndarray,
    z_axis_m: np.ndarray,
    rois: tuple[CystROI, ...],
) -> dict[str, float]:
    """Aggregate mean `gCNR`, `CNR_dB`, `CR_dB`, and background `sSNR` over cyst ROIs."""
    xx, zz = np.meshgrid(x_axis_m * 1e3, z_axis_m * 1e3)
    gcnrs, cnrs, crs, ssnrs = [], [], [], []
    for roi in rois:
        dist = np.sqrt((xx - roi.cx_mm) ** 2 + (zz - roi.cz_mm) ** 2)
        m_in = dist <= roi.r_in_mm
        m_out = (dist >= roi.r_out_inner_mm) & (dist <= roi.r_out_outer_mm)
        if np.sum(m_in) < 10 or np.sum(m_out) < 10:
            continue
        in_vals = bmode_db[m_in]
        out_vals = bmode_db[m_out]
        gcnrs.append(compute_gcnr(in_vals, out_vals))
        cnr_db, cr_db = compute_cnr_and_cr(in_vals, out_vals)
        cnrs.append(cnr_db)
        crs.append(cr_db)
        ssnrs.append(compute_speckle_snr(out_vals))
    if not gcnrs:
        return {"gCNR": float("nan"), "CNR_dB": float("nan"), "CR_dB": float("nan"), "sSNR": float("nan")}
    return {
        "gCNR": float(np.mean(gcnrs)),
        "CNR_dB": float(np.mean(cnrs)),
        "CR_dB": float(np.mean(crs)),
        "sSNR": float(np.mean(ssnrs)),
    }


def evaluate_reconstruction(
    pred_norm: np.ndarray,
    target_norm: np.ndarray,
    input_norm: np.ndarray,
    dynamic_range_db: float = 60.0,
) -> dict[str, float]:
    """Compute core fidelity and anti-hallucination audit metrics on `[-1, 1]` B-mode."""
    pred = np.asarray(pred_norm, dtype=np.float64)
    tgt = np.asarray(target_norm, dtype=np.float64)
    inp = np.asarray(input_norm, dtype=np.float64)
    return {
        "PSNR_dB": compute_psnr_db(pred, tgt),
        "SSIM": compute_ssim_2d(pred, tgt),
        "L1_dB": compute_l1_db(pred, tgt, dynamic_range_db=dynamic_range_db),
        "max_abs_perturbation": float(np.max(np.abs(pred - inp))),
        "pred_min": float(np.min(pred)),
        "pred_max": float(np.max(pred)),
    }
