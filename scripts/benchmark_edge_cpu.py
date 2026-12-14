"""Real Zero-GPU Intel CPU ONNX FP32/INT8 edge benchmark for Zenith-US tiers."""

from __future__ import annotations

import json
import platform
from pathlib import Path

from zenith_us.eval.edge_onnx import export_and_benchmark_edge_onnx
from zenith_us.models.zenith_us import ZenithUSConfig, ZenithUSNet

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    out_dir = ROOT / "results" / "edge_onnx"
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        ("zenith_us_pico_128_live_k2", ZenithUSConfig.pico(), 128, 128, 2),
        ("zenith_us_pico_256_live_k2", ZenithUSConfig.pico(), 256, 256, 2),
        ("zenith_us_nano_256_live_k2", ZenithUSConfig.nano(), 256, 256, 2),
        ("zenith_us_nano_256_freeze_k5", ZenithUSConfig.nano(), 256, 256, 5),
        ("zenith_us_frontier_256_live_k2", ZenithUSConfig.frontier(), 256, 256, 2),
    ]
    summary = {"platform": platform.processor(), "benchmarks": []}
    print(f"=== Zenith-US Zero-GPU Edge CPU ONNX Benchmark ({platform.processor()}) ===")
    for name, cfg, h, w, loops in specs:
        model = ZenithUSNet(cfg).eval()
        res = export_and_benchmark_edge_onnx(
            model=model,
            name=name,
            out_dir=out_dir,
            height=h,
            width=w,
            loops=loops,
            warmup=3,
            runs=15,
        )
        summary["benchmarks"].append(res.__dict__)
        print(
            f"  {name:<32} | {res.params:>7,} params | "
            f"FP32={res.fp32_ms:>6.2f} ms ({res.fp32_fps:>5.1f} FPS) | "
            f"INT8={str(res.int8_kb):>6} KB (gz={str(res.int8_gz_kb):>5} KB) | "
            f"err_fp32={res.fp32_max_abs_err:.1e} | err_int8={res.int8_mean_abs_err_db:.3f} dB",
            flush=True,
        )
    out_json = out_dir / "edge_cpu_onnx_benchmark.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved edge CPU benchmark -> {out_json}")


if __name__ == "__main__":
    main()
