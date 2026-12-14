"""End-to-end Zenith-US training, sealed PICMUS/JHU audit, and Zero-GPU ONNX suite.

Usage:
    # Fast local CPU smoke/validation run on downloaded PICMUS + Open-H-RF subsets
    python scripts/run_zenith_us_suite.py --mode local --epochs 15 --seeds 42

    # Full multi-seed NVIDIA L4 / A100 Colab frontier campaign
    python scripts/run_zenith_us_suite.py --mode frontier --preset colab-frontier --epochs 80 --seeds 42 43 44
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from zenith_us.data.dataset import build_cached_pairs
from zenith_us.data.download import download_preset
from zenith_us.engine.trainer import TrainConfig, train_model
from zenith_us.eval.edge_onnx import export_and_benchmark_edge_onnx
from zenith_us.models.baselines import ConvNeXtUSMatched, UNetUSMatched
from zenith_us.models.zenith_us import ZenithUSConfig, ZenithUSNet, count_parameters
from zenith_us.physics.metrics import (
    PICMUS_EXP_CYSTS,
    PICMUS_SIM_CYSTS,
    bmode_norm_to_db,
    compute_fwhm_mm,
    evaluate_cyst_rois,
    evaluate_reconstruction,
)


def _score_picmus_scan(
    pred_norm: np.ndarray,
    gt: np.ndarray,
    x_in: np.ndarray,
    group: str,
    x_axis: np.ndarray,
    z_axis: np.ndarray,
) -> dict[str, float]:
    m = evaluate_reconstruction(pred_norm, gt, x_in)
    db = bmode_norm_to_db(pred_norm)
    if group == "picmus_sim_con":
        m.update(evaluate_cyst_rois(db, x_axis, z_axis, PICMUS_SIM_CYSTS))
    elif group == "picmus_exp_con":
        m.update(evaluate_cyst_rois(db, x_axis, z_axis, PICMUS_EXP_CYSTS))
    elif group in ("picmus_sim_res", "picmus_exp_res"):
        ax, lat = compute_fwhm_mm(db, x_axis, z_axis, 0.0, 30e-3)
        m["FWHM_axial_mm"] = ax
        m["FWHM_lateral_mm"] = lat
    return m


def evaluate_classical_baselines(index_records: list[dict[str, str]]) -> dict[str, object]:
    """Compute exact classical physics baselines (1-PW DAS, 1-PW PCF, 3-PW CPWC) on sealed PICMUS."""
    out: dict[str, dict[str, dict[str, float]]] = {"1pw_das": {}, "1pw_pcf": {}, "3pw_cpwc": {}}
    for rec in index_records:
        if rec["split"] != "sealed_test":
            continue
        d = np.load(rec["npz_path"])
        x_in = d["physics_in"][0]  # (H, W) in [-1, 1]
        gt = d["gt_bmode_norm"]
        z_axis, x_axis = d["z_axis"], d["x_axis"]
        group = rec["group"]

        if rec["tag"] == "1tx":
            out["1pw_das"][group] = _score_picmus_scan(x_in, gt, x_in, group, x_axis, z_axis)
            if "pcf_bmode_norm" in d:
                out["1pw_pcf"][group] = _score_picmus_scan(
                    d["pcf_bmode_norm"], gt, x_in, group, x_axis, z_axis
                )
        elif rec["tag"] == "3tx":
            out["3pw_cpwc"][group] = _score_picmus_scan(x_in, gt, x_in, group, x_axis, z_axis)

    summary = {}
    for k, per_scan in out.items():
        if not per_scan:
            continue
        summary[k] = {
            "mean_PSNR_dB": float(np.mean([v["PSNR_dB"] for v in per_scan.values()])),
            "mean_SSIM": float(np.mean([v["SSIM"] for v in per_scan.values()])),
            "mean_L1_dB": float(np.mean([v["L1_dB"] for v in per_scan.values()])),
        }
    return {"summary": summary, "per_scan": out}


def save_visual_comparison(
    model: ZenithUSNet,
    index_records: list[dict[str, str]],
    out_png: Path,
    device: torch.device,
) -> None:
    """Render side-by-side 1-PW DAS vs Zenith-US (Live K=2 & Freeze K=5) vs 75-PW GT on PICMUS."""
    model = model.to(device).eval()
    target_groups = ["picmus_sim_con", "picmus_exp_con", "picmus_invivo_carotid_cross", "picmus_invivo_carotid_long"]
    recs = [r for r in index_records if r["split"] == "sealed_test" and r["tag"] == "1tx" and r["group"] in target_groups]
    if not recs:
        return

    fig, axes = plt.subplots(len(recs), 4, figsize=(13, 3.3 * len(recs)), dpi=150)
    if len(recs) == 1:
        axes = axes[None, :]
    for row_i, rec in enumerate(recs):
        d = np.load(rec["npz_path"])
        x_np = d["physics_in"].astype(np.float32)
        gt_db = d["gt_bmode_db"]
        in_db = d["in_bmode_db"]
        x_t = torch.from_numpy(x_np[None]).to(device)
        with torch.no_grad():
            live_db = bmode_norm_to_db(model(x_t, loops=2)[0, 0].cpu().numpy())
            freeze_db = bmode_norm_to_db(model(x_t, loops=5)[0, 0].cpu().numpy())

        panels = [
            (in_db, f"{rec['group']}\n1-PW DAS (Input)"),
            (live_db, "Zenith-US Live (K=2)"),
            (freeze_db, "Zenith-US Freeze (K=5)"),
            (gt_db, "75-PW CPWC (Physics GT)"),
        ]
        for col_i, (img, title) in enumerate(panels):
            ax = axes[row_i, col_i]
            ax.imshow(img, cmap="gray", vmin=-60, vmax=0, aspect="auto")
            ax.set_title(title, fontsize=9)
            ax.axis("off")

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved sealed PICMUS comparison figure -> {out_png}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Zenith-US training & evaluation campaign.")
    parser.add_argument("--mode", choices=["local", "frontier"], default="local")
    parser.add_argument("--preset", choices=["local", "picmus-iq", "picmus-full", "colab-frontier"], default="local")
    parser.add_argument("--data-root", type=Path, default=Path(__file__).resolve().parent.parent / "data")
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent.parent / "results")
    parser.add_argument("--grid", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--train-repeats", type=int, default=None, help="Override dataset repeats per epoch.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--max-siemens", type=int, default=40)
    parser.add_argument("--max-nvr2i", type=int, default=12)
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--skip-onnx", action="store_true")
    parser.add_argument("--no-resume", action="store_true", help="Retrain even if a report already exists.")
    args = parser.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Zenith-US Suite | mode={args.mode} | device={dev} | grid={args.grid}x{args.grid} ===")

    if not args.skip_download and not (args.data_root / "manifest.json").exists():
        download_preset(
            data_root=args.data_root,
            preset=args.preset,
            max_siemens_files=args.max_siemens,
            max_nv_r2i_files=args.max_nvr2i,
        )

    cache_dir = args.data_root / "processed_pairs"
    index_records = build_cached_pairs(
        data_root=args.data_root,
        cache_dir=cache_dir,
        grid_h=args.grid,
        grid_w=args.grid,
        device=str(dev),
    )

    classical = evaluate_classical_baselines(index_records)
    print("\n=== Classical Physics Baselines (Sealed IEEE PICMUS) ===")
    print(json.dumps(classical["summary"], indent=2))

    # Build matched model zoo
    def _build_models() -> list[tuple[str, torch.nn.Module]]:
        zoo: list[tuple[str, torch.nn.Module]] = [
            ("zenith_us_nano", ZenithUSNet(ZenithUSConfig.nano())),
            ("convnext_us_nano_matched", ConvNeXtUSMatched(c0=14, c1=28, c2=56, bot_blocks=3)),
            ("unet_us_nano_matched", UNetUSMatched(base_ch=13)),
        ]
        if args.mode == "frontier":
            zoo.extend(
                [
                    ("zenith_us_frontier", ZenithUSNet(ZenithUSConfig.frontier())),
                    ("convnext_us_frontier_matched", ConvNeXtUSMatched(c0=22, c1=44, c2=84, bot_blocks=5)),
                    ("unet_us_frontier_matched", UNetUSMatched(base_ch=22)),
                ]
            )
        return zoo

    all_reports: dict[str, object] = {"classical_baselines": classical, "runs": {}}
    best_zenith_model: ZenithUSNet | None = None
    repeats = args.train_repeats if args.train_repeats is not None else (4 if args.mode == "local" else 2)

    for seed in args.seeds:
        for model_name, model in _build_models():
            run_dir = args.out_dir / "runs"
            existing_report = run_dir / f"{model_name}_seed{seed}_report.json"
            if existing_report.exists() and not args.no_resume:
                print(f"\n--- [RESUME] Skipping {model_name} | seed={seed} (found {existing_report.name}) ---")
                rep = json.loads(existing_report.read_text(encoding="utf-8"))
                all_reports["runs"][f"{model_name}_s{seed}"] = rep
                if model_name.startswith("zenith_us_") and best_zenith_model is None:
                    ckpt = Path(rep["checkpoint"])
                    if ckpt.exists():
                        model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
                        best_zenith_model = model.cpu()
                continue

            print(f"\n--- Training {model_name} ({count_parameters(model):,} params) | seed={seed} | repeats={repeats} ---")
            tcfg = TrainConfig(
                epochs=args.epochs,
                batch_size=args.batch_size,
                crop_size=min(128, args.grid),
                train_repeats=repeats,
                seed=seed,
            )
            rep = train_model(model, model_name, index_records, tcfg, run_dir, device=dev)
            all_reports["runs"][f"{model_name}_s{seed}"] = rep
            if model_name.startswith("zenith_us_") and best_zenith_model is None:
                best_zenith_model = model.cpu()
            else:
                del model
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()

    if best_zenith_model is not None:
        save_visual_comparison(
            best_zenith_model,
            index_records,
            Path(__file__).resolve().parent.parent / "assets" / "figures" / "fig1_picmus_reconstructions.png",
            dev,
        )

    if not args.skip_onnx:
        edge_dir = args.out_dir / "edge_onnx"
        onnx_results = {}
        for tier_name, m, loops in [
            ("zenith_us_pico_live_k2", ZenithUSNet(ZenithUSConfig.pico()), 2),
            ("zenith_us_nano_live_k2", ZenithUSNet(ZenithUSConfig.nano()), 2),
            ("zenith_us_nano_freeze_k5", ZenithUSNet(ZenithUSConfig.nano()), 5),
            ("zenith_us_frontier_live_k2", ZenithUSNet(ZenithUSConfig.frontier()), 2),
        ]:
            res = export_and_benchmark_edge_onnx(
                m,
                name=tier_name,
                out_dir=edge_dir,
                height=args.grid,
                width=args.grid,
                loops=loops,
                warmup=3,
                runs=15,
            )
            onnx_results[tier_name] = res.__dict__
            print(
                f"[ONNX CPU] {tier_name:<28} | {res.params:>7,} params | "
                f"INT8={res.int8_kb} KB (gz={res.int8_gz_kb} KB) | "
                f"FP32={res.fp32_fps} FPS ({res.fp32_ms} ms) | max_err={res.fp32_max_abs_err:.2e}"
            )
        all_reports["edge_onnx"] = onnx_results

    out_summary = args.out_dir / "zenith_us_suite_results.json"
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    out_summary.write_text(json.dumps(all_reports, indent=2), encoding="utf-8")
    print(f"\nSaved complete suite results -> {out_summary}")


if __name__ == "__main__":
    main()
