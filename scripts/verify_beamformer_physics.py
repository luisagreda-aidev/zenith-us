"""Empirically verify exact beamformer timing/phase signs against PICMUS & Siemens ground truth."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from zenith_us.physics.beamformer import (
    beamform_das,
    default_pixel_grid,
    load_zea_hdf5,
    select_sparse_tx_indices,
)
from zenith_us.physics.metrics import (
    PICMUS_EXP_CYSTS,
    PICMUS_SIM_CYSTS,
    compute_fwhm_mm,
    evaluate_cyst_rois,
)

ROOT = Path(__file__).resolve().parent.parent
manifest = {r["group"]: r for r in json.loads((ROOT / "data" / "manifest.json").read_text())}

print("=== 1. PICMUS SIM CONTRAST (1-PW vs PCF-1PW vs 3-PW vs 75-PW) ===")
scan_sc = load_zea_hdf5(manifest["picmus_sim_con"]["local_path"])
z_sc, x_sc = default_pixel_grid(scan_sc, n_z=256, n_x=256, z_min_m=5e-3, z_max_m=50e-3)
r1_sc = beamform_das(scan_sc, select_sparse_tx_indices(scan_sc, 1), z_sc, x_sc, return_pcf=True)
r3_sc = beamform_das(scan_sc, select_sparse_tx_indices(scan_sc, 3), z_sc, x_sc)
r75_sc = beamform_das(scan_sc, None, z_sc, x_sc)
for label, db in [
    ("1-PW DAS", r1_sc["bmode_db"]),
    ("1-PW PCF", r1_sc["pcf_bmode_db"]),
    ("3-PW CPWC", r3_sc["bmode_db"]),
    ("75-PW CPWC", r75_sc["bmode_db"]),
]:
    m = evaluate_cyst_rois(db, x_sc, z_sc, PICMUS_SIM_CYSTS)
    print(f"  {label:<12}: gCNR={m['gCNR']:.4f} | CNR={m['CNR_dB']:6.2f} dB | CR={m['CR_dB']:6.2f} dB | sSNR={m['sSNR']:.2f}")

print("\n=== 2. PICMUS SIM RESOLUTION (FWHM at center scatterer x=0, z=30mm) ===")
scan_sr = load_zea_hdf5(manifest["picmus_sim_res"]["local_path"])
z_sr, x_sr = default_pixel_grid(scan_sr, n_z=256, n_x=256, z_min_m=5e-3, z_max_m=50e-3)
r1_sr = beamform_das(scan_sr, select_sparse_tx_indices(scan_sr, 1), z_sr, x_sr)
r75_sr = beamform_das(scan_sr, None, z_sr, x_sr)
ax1, lat1 = compute_fwhm_mm(r1_sr["bmode_db"], x_sr, z_sr, 0.0, 30e-3)
ax75, lat75 = compute_fwhm_mm(r75_sr["bmode_db"], x_sr, z_sr, 0.0, 30e-3)
print(f"  1-PW  FWHM: axial={ax1:.3f} mm, lateral={lat1:.3f} mm")
print(f"  75-PW FWHM: axial={ax75:.3f} mm, lateral={lat75:.3f} mm")

print("\n=== 3. PICMUS EXP CONTRAST (Real CIRS Phantom) ===")
scan_ec = load_zea_hdf5(manifest["picmus_exp_con"]["local_path"])
z_ec, x_ec = default_pixel_grid(scan_ec, n_z=256, n_x=256, z_min_m=5e-3, z_max_m=50e-3)
r1_ec = beamform_das(scan_ec, select_sparse_tx_indices(scan_ec, 1), z_ec, x_ec, return_pcf=True)
r75_ec = beamform_das(scan_ec, None, z_ec, x_ec)
for label, db in [("1-PW DAS", r1_ec["bmode_db"]), ("1-PW PCF", r1_ec["pcf_bmode_db"]), ("75-PW CPWC", r75_ec["bmode_db"])]:
    m = evaluate_cyst_rois(db, x_ec, z_ec, PICMUS_EXP_CYSTS)
    print(f"  {label:<12}: gCNR={m['gCNR']:.4f} | CNR={m['CNR_dB']:6.2f} dB | CR={m['CR_dB']:6.2f} dB | sSNR={m['sSNR']:.2f}")

print("\n=== 4. PICMUS IN-VIVO CAROTID CROSS ===")
scan_cc = load_zea_hdf5(manifest["picmus_invivo_carotid_cross"]["local_path"])
z_cc, x_cc = default_pixel_grid(scan_cc, n_z=256, n_x=256, z_min_m=5e-3, z_max_m=50e-3)
r1_cc = beamform_das(scan_cc, select_sparse_tx_indices(scan_cc, 1), z_cc, x_cc)
r75_cc = beamform_das(scan_cc, None, z_cc, x_cc)
print(f"  Carotid 1-PW vs 75-PW correlation: {np.corrcoef(r1_cc['bmode_db'].ravel(), r75_cc['bmode_db'].ravel())[0,1]:.4f}")

print("\n=== 5. SIEMENS IN-VIVO HUMAN FSA (Verify vs Embedded Official Reference B-mode!) ===")
scan_si = load_zea_hdf5(manifest["siemens_invivo_s01"]["local_path"])
z_si, x_si = default_pixel_grid(scan_si, n_z=256, n_x=256)
r_si_sparse = beamform_das(scan_si, select_sparse_tx_indices(scan_si, 12), z_si, x_si)
r_si_full = beamform_das(scan_si, select_sparse_tx_indices(scan_si, 60), z_si, x_si)
if scan_si.ref_image is not None:
    from scipy.ndimage import zoom
    ref = scan_si.ref_image.astype(np.float32)
    ref_resized = zoom(ref, (256 / ref.shape[0], 256 / ref.shape[1]), order=1)
    corr = np.corrcoef(r_si_full["bmode_db"].ravel(), ref_resized.ravel())[0, 1]
    print(f"  Siemens FSA (60 tx) vs official embedded zea DAS B-mode Pearson r = {corr:.4f}")

print("\n=== 6. JHU ALPINION RF & OSLO VERASONICS L7 RF ===")
scan_jhu = load_zea_hdf5(manifest["jhu_alpinion_hypoechoic"]["local_path"])
z_jhu, x_jhu = default_pixel_grid(scan_jhu, n_z=256, n_x=256)
r_jhu_1 = beamform_das(scan_jhu, select_sparse_tx_indices(scan_jhu, 1), z_jhu, x_jhu)
r_jhu_all = beamform_das(scan_jhu, None, z_jhu, x_jhu)
print(f"  JHU L3-8 RF (1 vs 21 PW) corr={np.corrcoef(r_jhu_1['bmode_db'].ravel(), r_jhu_all['bmode_db'].ravel())[0,1]:.4f}")

scan_oslo = load_zea_hdf5(manifest["oslo_l7_cpwc_193328"]["local_path"])
z_oslo, x_oslo = default_pixel_grid(scan_oslo, n_z=256, n_x=256)
r_oslo_1 = beamform_das(scan_oslo, select_sparse_tx_indices(scan_oslo, 1), z_oslo, x_oslo)
r_oslo_all = beamform_das(scan_oslo, None, z_oslo, x_oslo)
print(f"  Oslo L7 RF (1 vs 15 PW) corr={np.corrcoef(r_oslo_1['bmode_db'].ravel(), r_oslo_all['bmode_db'].ravel())[0,1]:.4f}")

# Save visual verification figure across all 4 scanners!
fig, axes = plt.subplots(4, 3, figsize=(11, 13), dpi=150)
rows = [
    ("PICMUS Sim Contrast", r1_sc["bmode_db"], r1_sc["pcf_bmode_db"], r75_sc["bmode_db"], ["1-PW DAS", "1-PW PCF", "75-PW GT"]),
    ("PICMUS In-Vivo Carotid", r1_cc["bmode_db"], r1_ec["bmode_db"], r75_cc["bmode_db"], ["Carotid 1-PW", "Exp Cyst 1-PW", "Carotid 75-PW"]),
    ("Siemens In-Vivo FSA", r_si_sparse["bmode_db"], r_si_full["bmode_db"], ref_resized if scan_si.ref_image is not None else r_si_full["bmode_db"], ["12-Tx Sparse", "60-Tx FSA (Ours)", "Official zea Ref"]),
    ("JHU & Oslo RF (Hilbert)", r_jhu_1["bmode_db"], r_jhu_all["bmode_db"], r_oslo_all["bmode_db"], ["JHU 1-PW RF", "JHU 21-PW RF", "Oslo 15-PW RF"]),
]
for r_idx, (row_title, im0, im1, im2, col_titles) in enumerate(rows):
    for c_idx, (im, ct) in enumerate(zip([im0, im1, im2], col_titles, strict=True)):
        ax = axes[r_idx, c_idx]
        if r_idx == 2 and c_idx == 2:
            ax.imshow(im, cmap="gray", aspect="auto")
        else:
            ax.imshow(im, cmap="gray", vmin=-60, vmax=0, aspect="auto")
        ax.set_title(f"{row_title}\n{ct}", fontsize=9)
        ax.axis("off")

plt.tight_layout()
out_png = ROOT / "assets" / "figures" / "fig0_beamformer_physics_check.png"
plt.savefig(out_png, bbox_inches="tight")
print(f"\nSaved visual physics audit to {out_png}")
