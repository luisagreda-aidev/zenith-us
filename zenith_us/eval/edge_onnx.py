"""Zero-GPU Edge ONNX FP32/INT8 export, parity verification, and live CPU FPS benchmarking.

Exports `ZenithUSNet` (Live Mode `K=1..2` and Freeze Mode `K=5..6`) and matched baselines
to opset-17 ONNX, applies dynamic INT8 quantization, measures raw and gzipped OTA sizes,
checks numerical parity against PyTorch, and benchmarks real CPU inference latency/FPS.
"""

from __future__ import annotations

import gzip
import json
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn


@dataclass
class EdgeBenchmarkResult:
    name: str
    params: int
    input_shape: list[int]
    loops: int | None
    fp32_kb: float
    fp32_gz_kb: float
    int8_kb: float | None
    int8_gz_kb: float | None
    fp32_ms: float
    fp32_fps: float
    int8_ms: float | None
    int8_fps: float | None
    fp32_max_abs_err: float
    int8_max_abs_err: float | None
    int8_mean_abs_err_db: float | None


class _FixedLoopWrapper(nn.Module):
    """Wraps a `ZenithUSNet` with a fixed loop count `K` for static ONNX export."""

    def __init__(self, model: nn.Module, loops: int | None = None) -> None:
        super().__init__()
        self.model = model
        self.loops = loops

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.loops is not None:
            return self.model(x, loops=self.loops, return_all_loops=False)
        return self.model(x)


def _gzip_size_kb(path: Path) -> float:
    gz_path = path.with_suffix(path.suffix + ".gz")
    with path.open("rb") as f_in, gzip.open(gz_path, "wb", compresslevel=9) as f_out:
        shutil.copyfileobj(f_in, f_out)
    return gz_path.stat().st_size / 1024.0


def _benchmark_ort_session(
    onnx_path: Path,
    sample_np: np.ndarray,
    warmup: int = 5,
    runs: int = 25,
) -> tuple[float, np.ndarray]:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out = None
    for _ in range(warmup):
        out = sess.run(None, {in_name: sample_np})[0]
    t0 = time.perf_counter()
    for _ in range(runs):
        out = sess.run(None, {in_name: sample_np})[0]
    dt_ms = ((time.perf_counter() - t0) / runs) * 1000.0
    assert out is not None
    return dt_ms, out


def export_and_benchmark_edge_onnx(
    model: nn.Module,
    name: str,
    out_dir: Path,
    height: int = 256,
    width: int = 256,
    loops: int | None = None,
    warmup: int = 5,
    runs: int = 25,
) -> EdgeBenchmarkResult:
    """Export FP32 + INT8 ONNX models, verify parity, and time zero-GPU CPU inference."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_eval = model.eval().cpu()
    wrapped = _FixedLoopWrapper(model_eval, loops=loops).eval()
    params = sum(p.numel() for p in model_eval.parameters() if p.requires_grad)

    rng = np.random.default_rng(42)
    sample_np = rng.uniform(-1.0, 1.0, size=(1, 4, height, width)).astype(np.float32)
    sample_t = torch.from_numpy(sample_np)

    with torch.no_grad():
        ref_pt = wrapped(sample_t).numpy()

    fp32_path = out_dir / f"{name}_fp32.onnx"
    export_kwargs = dict(
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["physics_input"],
        output_names=["bmode_recon"],
    )
    try:
        torch.onnx.export(wrapped, (sample_t,), str(fp32_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(wrapped, (sample_t,), str(fp32_path), **export_kwargs)

    fp32_kb = fp32_path.stat().st_size / 1024.0
    fp32_gz_kb = _gzip_size_kb(fp32_path)
    fp32_ms, out_fp32 = _benchmark_ort_session(fp32_path, sample_np, warmup=warmup, runs=runs)
    fp32_err = float(np.max(np.abs(ref_pt - out_fp32)))

    int8_kb: float | None = None
    int8_gz_kb: float | None = None
    int8_ms: float | None = None
    int8_fps: float | None = None
    int8_err: float | None = None
    int8_db_err: float | None = None

    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        int8_path = out_dir / f"{name}_int8.onnx"
        quantize_dynamic(
            model_input=str(fp32_path),
            model_output=str(int8_path),
            weight_type=QuantType.QUInt8,
        )
        int8_kb = int8_path.stat().st_size / 1024.0
        int8_gz_kb = _gzip_size_kb(int8_path)
        int8_ms, out_int8 = _benchmark_ort_session(int8_path, sample_np, warmup=warmup, runs=runs)
        int8_fps = 1000.0 / max(int8_ms, 1e-6)
        int8_err = float(np.max(np.abs(ref_pt - out_int8)))
        int8_db_err = float(np.mean(np.abs(ref_pt - out_int8)) * 30.0)
    except Exception as exc:
        print(f"[WARN] INT8 quantization skipped for {name}: {exc}")

    res = EdgeBenchmarkResult(
        name=name,
        params=params,
        input_shape=[1, 4, height, width],
        loops=loops,
        fp32_kb=round(fp32_kb, 2),
        fp32_gz_kb=round(fp32_gz_kb, 2),
        int8_kb=round(int8_kb, 2) if int8_kb is not None else None,
        int8_gz_kb=round(int8_gz_kb, 2) if int8_gz_kb is not None else None,
        fp32_ms=round(fp32_ms, 2),
        fp32_fps=round(1000.0 / max(fp32_ms, 1e-6), 2),
        int8_ms=round(int8_ms, 2) if int8_ms is not None else None,
        int8_fps=round(int8_fps, 2) if int8_fps is not None else None,
        fp32_max_abs_err=fp32_err,
        int8_max_abs_err=int8_err,
        int8_mean_abs_err_db=int8_db_err,
    )
    (out_dir / f"{name}_benchmark.json").write_text(json.dumps(asdict(res), indent=2), encoding="utf-8")
    return res
