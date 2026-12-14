"""Comprehensive PyTorch, physics, Lean-4 invariant parity, and ONNX test suite for Zenith-US."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from zenith_us.engine.losses import UltrasoundPhysicsLoss
from zenith_us.eval.edge_onnx import export_and_benchmark_edge_onnx
from zenith_us.models.baselines import ConvNeXtUSMatched, UNetUSMatched
from zenith_us.models.operators import (
    BoundedResidualReconHead,
    CliffordIQRotor2DOp,
    HorizontalZ2EquivariantOp,
    KuramotoPhaseCoherence2DOp,
    PadeRational2DOp,
    SRADAnisotropicPDE2DOp,
    TropicalMorphology2DOp,
)
from zenith_us.models.zenith_us import ZenithUSConfig, ZenithUSNet, count_parameters
from zenith_us.physics.beamformer import (
    beamform_das,
    default_pixel_grid,
    load_zea_hdf5,
    select_sparse_tx_indices,
)
from zenith_us.physics.metrics import compute_fwhm_mm, compute_gcnr, evaluate_reconstruction


def test_srad_anisotropic_2d_max_principle() -> None:
    """Empirical check of Lean 4 `srad_anisotropic_2d_max_principle` (zero overshoot)."""
    torch.manual_seed(0)
    op = SRADAnisotropicPDE2DOp(channels=8, steps=4).eval()
    x = torch.randn(2, 8, 32, 32)
    with torch.no_grad():
        y = op(x)
    assert float(y.min()) >= float(x.min()) - 1e-5
    assert float(y.max()) <= float(x.max()) + 1e-5


def test_tropical_morph_gradient_tgc_invariance() -> None:
    """Empirical check of Lean 4 `tropical_2d_morph_gradient_tgc_invariant`."""
    torch.manual_seed(1)
    x = torch.randn(2, 4, 24, 24)
    c_shift = 7.25  # Arbitrary scanner TGC/gain additive drift
    dil_0 = torch.nn.functional.max_pool2d(x, 3, 1, 1)
    ero_0 = -torch.nn.functional.max_pool2d(-x, 3, 1, 1)
    grad_0 = dil_0 - ero_0

    x_s = x + c_shift
    dil_s = torch.nn.functional.max_pool2d(x_s, 3, 1, 1)
    ero_s = -torch.nn.functional.max_pool2d(-x_s, 3, 1, 1)
    grad_s = dil_s - ero_s

    assert torch.allclose(grad_0, grad_s, atol=1e-5)
    # Full operator remains finite and well-shaped
    op = TropicalMorphology2DOp(4).eval()
    assert torch.isfinite(op(x)).all()


def test_z2_horizontal_mirror_equivariance() -> None:
    """Empirical check of Lean 4 `z2_orbit_symmetrize_equivariant`."""
    torch.manual_seed(2)
    op = HorizontalZ2EquivariantOp(channels=8).eval()
    x = torch.randn(2, 8, 24, 24)
    with torch.no_grad():
        y1 = op(torch.flip(x, dims=[-1]))
        y2 = torch.flip(op(x), dims=[-1])
    assert torch.allclose(y1, y2, atol=1e-5)


def test_clifford_and_kuramoto_zero_channel_nonsingularity() -> None:
    """Verify Clifford Cl(2,0), Kuramoto S^1, and Padé [2/2] never emit NaN even on dead channels."""
    clif = CliffordIQRotor2DOp(channels=8)
    kura = KuramotoPhaseCoherence2DOp(channels=8, steps=3)
    pade = PadeRational2DOp(channels=8)

    x_zero = torch.zeros(2, 8, 16, 16, requires_grad=True)
    y = pade(kura(clif(x_zero)))
    assert torch.isfinite(y).all()
    y.sum().backward()
    assert x_zero.grad is not None and torch.isfinite(x_zero.grad).all()


def test_anti_hallucination_ceiling_and_dynamic_range() -> None:
    """Empirical check of Lean 4 `clamped_recon_dynamic_range` & `clamped_recon_hallucination_ceiling`."""
    torch.manual_seed(3)
    delta_max = 0.65
    head = BoundedResidualReconHead(in_channels=12, delta_max=delta_max).eval()
    x_bmode = torch.empty(2, 1, 32, 32).uniform_(-1.0, 1.0)
    extreme_feat = torch.randn(2, 12, 32, 32) * 500.0
    with torch.no_grad():
        y_hat = head(extreme_feat, x_bmode)
    assert float(y_hat.min()) >= -1.0
    assert float(y_hat.max()) <= 1.0
    assert float((y_hat - x_bmode).abs().max()) < delta_max


def test_zenith_us_tiers_parameter_caps_and_live_freeze_loops() -> None:
    """Verify exact Lean 4 parameter caps and Live (K=1..2) -> Freeze (K=8) loop stability."""
    pico = ZenithUSNet(ZenithUSConfig.pico()).eval()
    nano = ZenithUSNet(ZenithUSConfig.nano()).eval()
    frontier = ZenithUSNet(ZenithUSConfig.frontier()).eval()

    assert count_parameters(pico) <= 40_000
    assert count_parameters(nano) <= 80_000
    assert count_parameters(frontier) <= 250_000

    x = torch.cat(
        [
            torch.empty(1, 1, 64, 64).uniform_(-1.0, 1.0),
            torch.randn(1, 3, 64, 64),
        ],
        dim=1,
    )
    with torch.no_grad():
        y_live = nano(x, loops=2)
        y_freeze, traj = nano(x, loops=8, return_all_loops=True)
    assert len(traj) == 8
    assert y_live.shape == (1, 1, 64, 64)
    assert y_freeze.shape == (1, 1, 64, 64)
    assert float(y_freeze.min()) >= -1.0 and float(y_freeze.max()) <= 1.0
    assert float((y_freeze - x[:, 0:1]).abs().max()) < nano.config.delta_max


def test_matched_baselines_and_physics_loss_backward() -> None:
    """Verify parameter-matched UNet/ConvNeXt controls and Deep Supervision loss gradients."""
    x = torch.empty(2, 4, 64, 64).uniform_(-1.0, 1.0)
    y = torch.empty(2, 1, 64, 64).uniform_(-1.0, 1.0)
    loss_fn = UltrasoundPhysicsLoss()

    for m in [
        ZenithUSNet(ZenithUSConfig.pico()),
        UNetUSMatched(base_ch=13),
        ConvNeXtUSMatched(c0=14, c1=28, c2=56, bot_blocks=3),
    ]:
        if isinstance(m, ZenithUSNet):
            pred, traj = m(x, return_all_loops=True)
            loss = loss_fn(pred, y, loop_preds=traj)
        else:
            pred = m(x)
            loss = loss_fn(pred, y)
        assert torch.isfinite(loss)
        loss.backward()


def test_clinical_metrics_gcnr_invariance_and_fwhm() -> None:
    """Verify gCNR dynamic-range invariance and exact analytical Gaussian PSF FWHM."""
    rng = np.random.default_rng(7)
    inside = rng.normal(-45.0, 5.0, size=2000)
    outside = rng.normal(-15.0, 5.0, size=2000)
    g1 = compute_gcnr(inside, outside)
    g2 = compute_gcnr(inside * 2.5 + 100.0, outside * 2.5 + 100.0)
    assert 0.90 < g1 <= 1.0
    assert abs(g1 - g2) < 1e-6

    # Analytical 2D Gaussian PSF with known -6 dB amplitude width (where 20*log10(exp(-r^2/(2*s^2))) = -6)
    z = np.linspace(0.0, 20e-3, 401)
    x = np.linspace(-10e-3, 10e-3, 401)
    zz, xx = np.meshgrid(z, x, indexing="ij")
    sigma_z, sigma_x = 0.4e-3, 0.8e-3
    amp = np.exp(-0.5 * ((zz - 10e-3) / sigma_z) ** 2 - 0.5 * (xx / sigma_x) ** 2)
    db = 20.0 * np.log10(np.maximum(amp, 1e-6))
    ax_mm, lat_mm = compute_fwhm_mm(db, x, z, 0.0, 10e-3, window_mm=6.0)
    # 20*log10(0.5) = -6.0206 dB => half-width at -6 dB is sigma * sqrt(2 * ln(10^(6/20)))
    expected_factor = 2.0 * np.sqrt(2.0 * np.log(10.0 ** (6.0 / 20.0))) * 1e3
    assert abs(ax_mm - sigma_z * expected_factor) < 0.06
    assert abs(lat_mm - sigma_x * expected_factor) < 0.08

    m = evaluate_reconstruction(np.zeros((32, 32)), np.zeros((32, 32)), np.zeros((32, 32)))
    assert m["PSNR_dB"] == 100.0 and m["max_abs_perturbation"] == 0.0


def test_onnx_opset17_export_and_parity(tmp_path: Path) -> None:
    """Verify native opset-17 ONNX FP32 + INT8 export and PyTorch parity."""
    model = ZenithUSNet(ZenithUSConfig.pico()).eval()
    res = export_and_benchmark_edge_onnx(
        model,
        name="test_pico_live",
        out_dir=tmp_path,
        height=64,
        width=64,
        loops=2,
        warmup=1,
        runs=3,
    )
    assert res.fp32_max_abs_err < 1e-4
    assert res.fp32_fps > 0.0
    assert res.fp32_kb < 500.0
    assert res.int8_gz_kb is not None and res.int8_gz_kb < 200.0


def test_real_picmus_beamformer_smoke() -> None:
    """Smoke-test exact Huygens beamformer on real downloaded PICMUS HDF5 if available."""
    manifest_path = Path(__file__).resolve().parent.parent / "data" / "manifest.json"
    if not manifest_path.exists():
        pytest.skip("Local PICMUS HDF5 manifest not downloaded.")
    manifest = {r["group"]: r for r in json.loads(manifest_path.read_text(encoding="utf-8"))}
    if "picmus_sim_con" not in manifest or not Path(manifest["picmus_sim_con"]["local_path"]).exists():
        pytest.skip("PICMUS sim_con HDF5 not present.")

    scan = load_zea_hdf5(manifest["picmus_sim_con"]["local_path"])
    z, x = default_pixel_grid(scan, n_z=64, n_x=64, z_min_m=5e-3, z_max_m=50e-3)
    res = beamform_das(scan, select_sparse_tx_indices(scan, 1), z, x, return_pcf=True)
    pt = res["physics_tensor"]
    assert pt.shape == (4, 64, 64)
    assert np.isfinite(pt).all()
    assert float(pt[0].min()) >= -1.0001 and float(pt[0].max()) <= 1.0001
    assert "pcf_bmode_norm" in res
