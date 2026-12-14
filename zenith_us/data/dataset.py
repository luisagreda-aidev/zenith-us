"""Zero-leakage PyTorch dataset pipeline for raw RF/IQ ultrasound reconstruction pairs.

Precomputes exact physical `(sparse_input_4ch, full_aperture_gt_1ch)` pairs from raw
`zea`-format HDF5 files (Siemens Healthineers FSA, NVIDIA NV-Raw2Insights-US, Oslo CPWC,
JHU Alpinion CPWC, IEEE PICMUS CPWC) and caches them as lightweight `.npz` tensors for
fast multi-epoch GPU/CPU training.

Strict Anti-Leakage Discipline:
- Every scan/subject is assigned atomically to `train`, `val`, or `sealed_test`.
- **100% of IEEE IUS PICMUS** (6 acquisitions: sim + phantom + in-vivo carotid) and
  **JHU Alpinion L3-8** remain **strictly sealed zero-shot cross-scanner test sets**.
- Only physically valid ultrasound augmentations are used during training:
  * Horizontal mirror (`Z_2`) — NEVER vertical flip or 90° rotation!
  * Bounded TGC/gain drift (`±0.10` on `[-1, 1]`, equivalent to `±3 dB`).
  * Synchronized random spatial crops (`crop_size x crop_size`) preserving axial depth coords.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from torch.utils.data import Dataset

from zenith_us.physics.beamformer import (
    UltrasoundScan,
    beamform_das,
    default_pixel_grid,
    load_zea_hdf5,
    select_sparse_tx_indices,
)

SplitName = Literal["train", "val", "sealed_test", "cross_scanner_test"]


def _generate_sparse_subsets(scan: UltrasoundScan, mode: str) -> list[tuple[str, list[int]]]:
    """Build physically distinct sparse-transmit subsets for a scan without leakage."""
    subsets: list[tuple[str, list[int]]] = []
    if mode in ("sealed_test", "cross_scanner_test"):
        # Canonical evaluation subsets: 1-PW (0 deg) and 3-PW (uniform)
        subsets.append(("1tx", select_sparse_tx_indices(scan, 1)))
        if scan.n_tx >= 5:
            subsets.append(("3tx", select_sparse_tx_indices(scan, 3)))
        return subsets

    # Training / validation: generate diverse physical low-transmit inputs from the same capture
    if scan.is_fsa:
        # Siemens / NV-Raw2Insights 180-element FSA: sample sparse sub-apertures (6, 10, 15 tx)
        # shifted across distinct element offsets so every sample is a real acoustic wavefield!
        for n_keep in (6, 10, 16):
            stride = max(scan.n_tx // n_keep, 1)
            for shift in range(0, min(stride, 4)):
                idxs = list(range(shift, scan.n_tx, stride))[:n_keep]
                subsets.append((f"fsa_{n_keep}tx_s{shift}", idxs))
    else:
        # CPWC (e.g. Oslo 11-15 PW): individual near-center angles + sparse 3-angle combos
        order = np.argsort(scan.polar_angles)
        mid = len(order) // 2
        for delta in (-2, -1, 0, 1, 2):
            pos = int(np.clip(mid + delta, 0, len(order) - 1))
            subsets.append((f"1pw_idx{pos}", [int(order[pos])]))
        if scan.n_tx >= 5:
            subsets.append(("3pw_uni", select_sparse_tx_indices(scan, 3)))
            # Slightly narrower 3-angle subset
            p_lo = max(0, mid - max(len(order) // 4, 1))
            p_hi = min(len(order) - 1, mid + max(len(order) // 4, 1))
            subsets.append(("3pw_mid", [int(order[p_lo]), int(order[mid]), int(order[p_hi])]))
    return subsets


def build_cached_pairs(
    data_root: Path,
    cache_dir: Path,
    grid_h: int = 256,
    grid_w: int = 256,
    max_fsa_gt_tx: int = 90,
    device: str = "cpu",
    force: bool = False,
) -> list[dict[str, str]]:
    """Beamform raw HDF5 captures into cached `(4ch_input, 1ch_gt)` `.npz` training/test pairs."""
    data_root = Path(data_root)
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    index_path = cache_dir / f"pairs_index_{grid_h}x{grid_w}.json"
    if index_path.exists() and not force:
        return json.loads(index_path.read_text(encoding="utf-8"))

    manifest_path = data_root / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing {manifest_path}. Run scripts/download_datasets.py first.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # Assign strict subject-disjoint train vs val splits on `train_val` assets (zero leakage!)
    train_val_recs = [r for r in manifest if r["split_role"] == "train_val"]
    val_groups: set[str] = set()
    if len(train_val_recs) >= 3:
        # Group Siemens captures by volunteer Subject ID (e.g. `siemens_subject_07` or `siemens_invivo_s03`)
        siemens_tv = [r["group"] for r in train_val_recs if "siemens" in r["group"]]
        if siemens_tv:
            subject_ids = sorted(
                {"_".join(g.split("_")[:3]) if "subject_" in g else g for g in siemens_tv}
            )
            if len(subject_ids) >= 3:
                held_out_subj = subject_ids[-1]
                for g in siemens_tv:
                    sid = "_".join(g.split("_")[:3]) if "subject_" in g else g
                    if sid == held_out_subj:
                        val_groups.add(g)
        oslo_tv = [r["group"] for r in train_val_recs if "oslo" in r["group"]]
        if len(oslo_tv) >= 2:
            val_groups.add(oslo_tv[-1])
        nv_tv = [r["group"] for r in train_val_recs if "nvr2i" in r["group"]]
        if len(nv_tv) >= 4:
            val_groups.add(nv_tv[-1])
    elif len(train_val_recs) == 2:
        val_groups.add(train_val_recs[-1]["group"])

    index: list[dict[str, str]] = []
    for rec in manifest:
        group = rec["group"]
        role = rec["split_role"]
        if role == "train_val":
            split = "val" if group in val_groups else "train"
        else:
            split = role

        hdf5_path = Path(rec["local_path"])
        if not hdf5_path.exists():
            print(f"[SKIP] Missing HDF5: {hdf5_path}")
            continue

        print(f"[BEAMFORM] {group:<28} ({split:<18}) -> {grid_h}x{grid_w}", flush=True)
        scan = load_zea_hdf5(hdf5_path, frame_idx=0)
        z_min = 5e-3 if "picmus" in group else None
        z_max = 50e-3 if "picmus" in group else None
        z_axis, x_axis = default_pixel_grid(scan, n_z=grid_h, n_x=grid_w, z_min_m=z_min, z_max_m=z_max)

        # Full-aperture physical ground truth
        if scan.is_fsa and scan.n_tx > max_fsa_gt_tx:
            gt_tx = select_sparse_tx_indices(scan, max_fsa_gt_tx)
        else:
            gt_tx = None
        gt_res = beamform_das(scan, tx_indices=gt_tx, z_axis=z_axis, x_axis=x_axis, device=device)

        subsets = _generate_sparse_subsets(scan, split)
        for tag, tx_ids in subsets:
            out_file = cache_dir / f"{group}__{tag}_{grid_h}x{grid_w}.npz"
            need_pcf = split in ("sealed_test", "cross_scanner_test") and tag == "1tx"
            if not out_file.exists() or force:
                in_res = beamform_das(
                    scan,
                    tx_indices=tx_ids,
                    z_axis=z_axis,
                    x_axis=x_axis,
                    return_pcf=need_pcf,
                    device=device,
                )
                save_dict = dict(
                    physics_in=in_res["physics_tensor"].astype(np.float32),
                    gt_bmode_norm=gt_res["bmode_norm"].astype(np.float32),
                    gt_bmode_db=gt_res["bmode_db"].astype(np.float32),
                    in_bmode_db=in_res["bmode_db"].astype(np.float32),
                    z_axis=z_axis.astype(np.float32),
                    x_axis=x_axis.astype(np.float32),
                )
                if need_pcf and "pcf_bmode_norm" in in_res:
                    save_dict["pcf_bmode_norm"] = in_res["pcf_bmode_norm"].astype(np.float32)
                    save_dict["pcf_bmode_db"] = in_res["pcf_bmode_db"].astype(np.float32)
                np.savez_compressed(out_file, **save_dict)

            index.append(
                {
                    "group": group,
                    "tag": tag,
                    "split": split,
                    "modality": rec["modality"],
                    "npz_path": str(out_file.resolve()),
                }
            )

    index_path.write_text(json.dumps(index, indent=2), encoding="utf-8")
    print(f"Cached {len(index)} physical reconstruction pairs -> {index_path}")
    return index


class UltrasoundReconDataset(Dataset):
    """PyTorch Dataset returning `(physics_in [4, H, W], target [1, H, W], meta)`."""

    def __init__(
        self,
        index_records: list[dict[str, str]],
        split: SplitName,
        crop_size: int | None = None,
        augment: bool = False,
        repeats: int = 1,
    ) -> None:
        self.records = [r for r in index_records if r["split"] == split]
        self.crop_size = crop_size
        self.augment = augment
        self.repeats = max(int(repeats), 1)
        # Preload lightweight `.npz` arrays into RAM for zero disk bottleneck
        self._cache: list[tuple[np.ndarray, np.ndarray]] = []
        for rec in self.records:
            d = np.load(rec["npz_path"])
            self._cache.append((d["physics_in"].astype(np.float32), d["gt_bmode_norm"].astype(np.float32)))

    def __len__(self) -> int:
        return len(self.records) * self.repeats

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        real_idx = idx % len(self.records)
        x_np, y_np = self._cache[real_idx]
        x = x_np.copy()
        y = y_np[None, :, :].copy()  # (1, H, W)

        _, h, w = x.shape
        if self.crop_size is not None and self.crop_size < min(h, w):
            cs = self.crop_size
            top = int(np.random.randint(0, h - cs + 1)) if self.augment else (h - cs) // 2
            left = int(np.random.randint(0, w - cs + 1)) if self.augment else (w - cs) // 2
            x = x[:, top : top + cs, left : left + cs]
            y = y[:, top : top + cs, left : left + cs]

        if self.augment:
            # Physically valid Z_2 horizontal mirror ONLY (never vertical flip / 90° rot!)
            if np.random.rand() < 0.5:
                x = np.ascontiguousarray(x[:, :, ::-1])
                y = np.ascontiguousarray(y[:, :, ::-1])
            # Synchronized bounded TGC/gain offset (±3 dB = ±0.10 in [-1, 1])
            if np.random.rand() < 0.5:
                shift = float(np.random.uniform(-0.08, 0.08))
                x[0] = np.clip(x[0] + shift, -1.0, 1.0)
                y[0] = np.clip(y[0] + shift, -1.0, 1.0)
            # Random baseband global carrier phase rotation on (I_norm, Q_norm) — Cl(2,0) invariance!
            if np.random.rand() < 0.5:
                phi = float(np.random.uniform(-np.pi, np.pi))
                c, s = float(np.cos(phi)), float(np.sin(phi))
                i_new = c * x[1] - s * x[2]
                q_new = s * x[1] + c * x[2]
                x[1], x[2] = i_new, q_new

        return torch.from_numpy(x), torch.from_numpy(y)
