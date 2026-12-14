"""Training and sealed-test evaluation engine for Zenith-US and parameter-matched baselines.

Features:
- Deterministic seeding (`torch`, `numpy`), strict `val`-only checkpoint selection (zero
  sealed-test leakage!).
- Exponential Moving Average (EMA) weights + cosine LR schedule + gradient clipping.
- Automatic Deep Supervision over Banach loops for `ZenithUSNet`, plus Live (`K=1..2`) vs
  Freeze (`K=5..6`) Test-Time Compute audit and empirical Banach contraction ratio `gamma_K`.
- Strict clinical evaluation across all sealed IEEE PICMUS + JHU Alpinion cross-scanner scans:
  `PSNR (dB)`, `SSIM`, `L1 (dB)`, `gCNR`, `CNR (dB)`, `CR (dB)`, `sSNR`, `Axial/Lateral FWHM`,
  and empirical anti-hallucination ceiling verification (`max|y_hat - x0| < delta_max`).
"""

from __future__ import annotations

import copy
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from zenith_us.data.dataset import UltrasoundReconDataset
from zenith_us.engine.losses import UltrasoundPhysicsLoss
from zenith_us.models.zenith_us import ZenithUSNet, count_parameters
from zenith_us.physics.metrics import (
    PICMUS_EXP_CYSTS,
    PICMUS_SIM_CYSTS,
    bmode_norm_to_db,
    compute_fwhm_mm,
    evaluate_cyst_rois,
    evaluate_reconstruction,
)


@dataclass
class TrainConfig:
    epochs: int = 40
    batch_size: int = 8
    lr: float = 2e-3
    weight_decay: float = 1e-4
    crop_size: int = 128
    train_repeats: int = 4
    ema_decay: float = 0.99
    seed: int = 42
    grad_clip: float = 1.0
    use_amp: bool = True


def seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def _update_ema(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    for p_ema, p in zip(ema_model.parameters(), model.parameters(), strict=True):
        p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


@torch.no_grad()
def evaluate_split(
    model: nn.Module,
    index_records: list[dict[str, str]],
    split: str,
    device: torch.device,
    loops: int | None = None,
    tag_filter: str | None = None,
) -> dict[str, object]:
    """Evaluate a model on a dataset split (full resolution, zero augmentation)."""
    model.eval()
    recs = [
        r
        for r in index_records
        if r["split"] == split and (tag_filter is None or r["tag"] == tag_filter)
    ]
    per_scan: dict[str, dict[str, float]] = {}
    psnrs, ssims, l1s, max_perts = [], [], [], []

    for rec in recs:
        d = np.load(rec["npz_path"])
        x_np = d["physics_in"].astype(np.float32)  # (4, H, W)
        gt_np = d["gt_bmode_norm"].astype(np.float32)  # (H, W)
        x_t = torch.from_numpy(x_np[None]).to(device)

        if isinstance(model, ZenithUSNet):
            pred_t = model(x_t, loops=loops, return_all_loops=False)
        else:
            pred_t = model(x_t)

        pred_np = pred_t[0, 0].detach().cpu().numpy()
        m = evaluate_reconstruction(pred_np, gt_np, x_np[0])

        # Clinical ROI metrics on canonical PICMUS acquisitions
        group = rec["group"]
        z_axis = d["z_axis"]
        x_axis = d["x_axis"]
        pred_db = bmode_norm_to_db(pred_np)
        if group == "picmus_sim_con":
            m.update(evaluate_cyst_rois(pred_db, x_axis, z_axis, PICMUS_SIM_CYSTS))
        elif group == "picmus_exp_con":
            m.update(evaluate_cyst_rois(pred_db, x_axis, z_axis, PICMUS_EXP_CYSTS))
        elif group in ("picmus_sim_res", "picmus_exp_res"):
            ax_mm, lat_mm = compute_fwhm_mm(pred_db, x_axis, z_axis, 0.0, 30e-3)
            m["FWHM_axial_mm"] = ax_mm
            m["FWHM_lateral_mm"] = lat_mm

        key = f"{group}__{rec['tag']}"
        per_scan[key] = m
        psnrs.append(m["PSNR_dB"])
        ssims.append(m["SSIM"])
        l1s.append(m["L1_dB"])
        max_perts.append(m["max_abs_perturbation"])

    summary = {
        "n_scans": len(recs),
        "mean_PSNR_dB": float(np.mean(psnrs)) if psnrs else float("nan"),
        "mean_SSIM": float(np.mean(ssims)) if ssims else float("nan"),
        "mean_L1_dB": float(np.mean(l1s)) if l1s else float("nan"),
        "max_abs_perturbation": float(np.max(max_perts)) if max_perts else float("nan"),
    }
    return {"summary": summary, "per_scan": per_scan}


@torch.no_grad()
def audit_banach_contraction(
    model: ZenithUSNet,
    index_records: list[dict[str, str]],
    split: str,
    device: torch.device,
    max_k: int = 6,
) -> dict[str, object]:
    """Audit empirical Live (K=1..2) -> Freeze (K=6) convergence & Banach contraction ratios."""
    model.eval()
    recs = [r for r in index_records if r["split"] == split and r["tag"] == "1tx"]
    if not recs:
        recs = [r for r in index_records if r["split"] == split][:4]

    step_deltas: list[list[float]] = [[] for _ in range(max_k - 1)]
    psnr_by_k: list[list[float]] = [[] for _ in range(max_k)]

    for rec in recs:
        d = np.load(rec["npz_path"])
        x_np = d["physics_in"].astype(np.float32)
        gt_np = d["gt_bmode_norm"].astype(np.float32)
        x_t = torch.from_numpy(x_np[None]).to(device)

        _, preds = model(x_t, loops=max_k, return_all_loops=True)
        for k, pk in enumerate(preds):
            pk_np = pk[0, 0].detach().cpu().numpy()
            psnr_by_k[k].append(evaluate_reconstruction(pk_np, gt_np, x_np[0])["PSNR_dB"])
            if k > 0:
                prev_np = preds[k - 1][0, 0].detach().cpu().numpy()
                step_deltas[k - 1].append(float(np.linalg.norm(pk_np - prev_np) / math.sqrt(pk_np.size)))

    mean_deltas = [float(np.mean(ds)) if ds else 0.0 for ds in step_deltas]
    ratios = [
        float(mean_deltas[i] / max(mean_deltas[i - 1], 1e-12))
        for i in range(1, len(mean_deltas))
    ]
    return {
        "mean_PSNR_by_K": {f"K={k + 1}": float(np.mean(v)) for k, v in enumerate(psnr_by_k) if v},
        "step_l2_deltas": mean_deltas,
        "contraction_ratios": ratios,
        "mean_contraction_gamma": float(np.mean(ratios)) if ratios else float("nan"),
    }


def train_model(
    model: nn.Module,
    name: str,
    index_records: list[dict[str, str]],
    cfg: TrainConfig,
    out_dir: Path,
    device: str | torch.device | None = None,
) -> dict[str, object]:
    """Train a reconstruction model with strict val-only checkpoint selection & sealed audit."""
    seed_everything(cfg.seed)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_ds = UltrasoundReconDataset(
        index_records,
        split="train",
        crop_size=cfg.crop_size,
        augment=True,
        repeats=cfg.train_repeats,
    )
    if len(train_ds) == 0:
        raise ValueError("Empty training dataset! Verify manifest.json and cached pairs.")

    train_loader = DataLoader(
        train_ds,
        batch_size=min(cfg.batch_size, len(train_ds)),
        shuffle=True,
        drop_last=False,
        num_workers=2 if dev.type == "cuda" else 0,
        pin_memory=(dev.type == "cuda"),
        persistent_workers=(dev.type == "cuda"),
    )

    model = model.to(dev)
    ema_model = copy.deepcopy(model).to(dev)
    for p in ema_model.parameters():
        p.requires_grad_(False)

    criterion = UltrasoundPhysicsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(cfg.epochs, 1), eta_min=cfg.lr * 0.03)
    use_amp = bool(cfg.use_amp and dev.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if dev.type == "cuda" else None

    best_val_psnr = -1e9
    best_state = copy.deepcopy(model.state_dict())
    history: list[dict[str, float]] = []
    t_start = time.perf_counter()

    val_split = "val" if any(r["split"] == "val" for r in index_records) else "train"

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running_loss = 0.0
        n_batches = 0

        for x_b, y_b in train_loader:
            x_b = x_b.to(dev, non_blocking=True)
            y_b = y_b.to(dev, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=dev.type, enabled=use_amp):
                if isinstance(model, ZenithUSNet):
                    pred, loop_preds = model(x_b, return_all_loops=True)
                    loss = criterion(pred, y_b, loop_preds=loop_preds)
                else:
                    pred = model(x_b)
                    loss = criterion(pred, y_b)

            if scaler is not None and use_amp:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                optimizer.step()

            _update_ema(ema_model, model, decay=min(cfg.ema_decay, 1.0 - 1.0 / (epoch * 4.0 + 1.0)))
            running_loss += float(loss.item())
            n_batches += 1

        scheduler.step()
        avg_loss = running_loss / max(n_batches, 1)

        if epoch == 1 or epoch == cfg.epochs or (epoch % max(cfg.epochs // 8, 1) == 0):
            val_eval = evaluate_split(ema_model, index_records, val_split, dev)
            val_psnr = val_eval["summary"]["mean_PSNR_dB"]
            val_ssim = val_eval["summary"]["mean_SSIM"]
            history.append({"epoch": epoch, "train_loss": avg_loss, "val_PSNR_dB": val_psnr, "val_SSIM": val_ssim})
            print(
                f"[{name}] ep {epoch:03d}/{cfg.epochs} | loss={avg_loss:.4f} | "
                f"val_PSNR={val_psnr:.2f} dB | val_SSIM={val_ssim:.4f}",
                flush=True,
            )
            if val_psnr > best_val_psnr:
                best_val_psnr = val_psnr
                best_state = copy.deepcopy(ema_model.state_dict())

    elapsed_s = time.perf_counter() - t_start
    model.load_state_dict(best_state)
    ckpt_path = out_dir / f"{name}_seed{cfg.seed}.pt"
    torch.save(best_state, ckpt_path)

    # Strictly single post-training audit on sealed PICMUS & JHU cross-scanner sets
    sealed_1tx = evaluate_split(model, index_records, "sealed_test", dev, tag_filter="1tx")
    sealed_3tx = evaluate_split(model, index_records, "sealed_test", dev, tag_filter="3tx")
    cross_1tx = evaluate_split(model, index_records, "cross_scanner_test", dev, tag_filter="1tx")

    banach_audit = None
    sealed_freeze_1tx = None
    if isinstance(model, ZenithUSNet):
        banach_audit = audit_banach_contraction(model, index_records, "sealed_test", dev, max_k=6)
        sealed_freeze_1tx = evaluate_split(model, index_records, "sealed_test", dev, loops=5, tag_filter="1tx")

    report = {
        "name": name,
        "params": count_parameters(model),
        "config": asdict(cfg),
        "train_seconds": round(elapsed_s, 2),
        "best_val_PSNR_dB": round(best_val_psnr, 4),
        "checkpoint": str(ckpt_path),
        "history": history,
        "sealed_picmus_1pw": sealed_1tx,
        "sealed_picmus_3pw": sealed_3tx,
        "sealed_picmus_1pw_freeze_K5": sealed_freeze_1tx,
        "cross_scanner_jhu_1pw": cross_1tx,
        "banach_audit": banach_audit,
    }
    report_path = out_dir / f"{name}_seed{cfg.seed}_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Release GPU memory cleanly before the next model in a multi-model suite
    model.cpu()
    del ema_model, optimizer, scheduler, scaler, train_loader, train_ds
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return report
