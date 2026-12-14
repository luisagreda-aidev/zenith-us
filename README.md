# Zenith-US

### Sub-Megabyte Formally Verified Physics-Grounded Ultrasound Reconstruction & Deep Beamforming via Anisotropic SRAD PDEs, Kuramoto $S^1$ Phase Coherence, and Lean 4.36.0 Certification

[![License: MIT](https://img.shields.io/badge/License-MIT-0f172a.svg)](LICENSE)
[![Lean 4.36.0 Verified](https://img.shields.io/badge/Lean%204.36.0-37%20Theorems%20%7C%200%20sorry-059669.svg)](formal_lean/ZenithUSMath/Verification.lean)
[![Datasets: PICMUS + Open-H-RF](https://img.shields.io/badge/Raw%20RF%2FIQ-PICMUS%20%2B%20Open--H--RF-7c3aed.svg)](zenith_us/data/download.py)
[![Zero-GPU CPU ONNX](https://img.shields.io/badge/Edge%20CPU%20ONNX-71.9%E2%80%93245.5%20KB%20INT8%20OTA-0284c7.svg)](results/edge_onnx/edge_cpu_onnx_benchmark.json)
[![Colab L4 Ready](https://img.shields.io/badge/Google%20Colab-NVIDIA%20L4%20Ready-f9ab00?logo=googlecolab&logoColor=000)](notebooks/run_zenith_us_colab_l4.ipynb)

**Author:** Luis Eduardo Agreda Gonzalez (`1Quant Labs`, Caracas, Venezuela) · ORCID [`0009-0005-0761-9337`](https://orcid.org/0009-0005-0761-9337)  
**Zenith Foundation Family:** [Zenith-MedFound (2D)](https://github.com/luisagreda-aidev/zenith) · [Zenith-3D](https://github.com/luisagreda-aidev/zenith-3d) · `Zenith-BioSignal (1D)` · **`Zenith-US (Physics Ultrasound)`**

---

## Overview

**Zenith-US** brings the sub-megabyte, formally verified Zenith paradigm to **diagnostic medical ultrasound reconstruction** — achieving the speed and clarity goal of real-time neural rendering ("medical DLSS") **without generative hallucination**.

Rather than applying unconstrained GANs or diffusion models to compressed 8-bit B-mode JPEGs, Zenith-US operates directly on **4-channel beamformed complex I/Q physics tensors** `[bmode_norm, I_norm, Q_norm, z_norm]` reconstructed from real raw channel ultrasound captures across **four independent clinical & research scanners**:

1. **Multi-Institution Real Raw RF/IQ Corpus (Zero Leakage):**
   - **Training / Validation (`nvidia/Open-H-RF`, CC BY 4.0):**
     - **Siemens Healthineers ACUSON 10L4** (180-element Full Synthetic Aperture *in-vivo* human scans, 15 volunteers / 590 captures).
     - **NVIDIA `NV-Raw2Insights-US`** (k-Wave simulated 180-element FSA with co-registered ground truth).
     - **University of Oslo USTB** (Verasonics L7-4 CPWC phantoms).
   - **Strictly Sealed Zero-Shot Cross-Scanner Test Benchmark (NEVER seen in training):**
     - **100% of IEEE IUS 2016 `PICMUS`** (`zeahub/picmus`, Verasonics Vantage L11-4v, 75-angle CPWC): Simulation Resolution & Contrast, Experimental CIRS Phantom Resolution & Contrast, and **Real Human In-Vivo Carotid Artery** (cross & longitudinal).
     - **Johns Hopkins PULSE Lab** (`nvidia/Open-H-RF / jhu-pulselab`, Alpinion E-Cube 12R L3-8 CPWC phantoms).
2. **Domain-Native Ultrasound Algebraic Architecture (`32.5K` Pico · `73.6K` Nano · `211.9K` Frontier):**
   - **`AnisotropicUltrasoundStem`:** Directional axial `(5,1)` + lateral `(1,3)` stem + exact TGC-offset-invariant discrete Laplacian high-frequency lesion skip + zero-unfold 2D Tropical morphological gradient + native-resolution **Anisotropic SRAD / Perona-Malik PDE** (CFL-bounded).
   - **`LoopedUltrasoundBottleneck` (Weight-Tied Banach Unrolled Solver):** Iterates ONE shared algebraic cell combining **`HorizontalZ2EquivariantOp`** (mirror symmetry preserving axial depth physics, replacing invalid `D4` 90° rotation), **`CliffordIQRotor2DOp`** ($Cl(2,0)$ Cayley unit rotors preserving baseband I/Q energy), **`KuramotoPhaseCoherence2DOp`** ($S^1$ continuous neural Phase Coherence Factor gating incoherent speckle/clutter), **`AxialLateralSelectiveScan2DOp`**, **`FastWeightPatientAdapter2DOp`**, and pole-free **Padé `[2/2]`**.
   - **Live Mode (`K=2`) vs. Freeze Mode (`K=5..6`):** Single weight-tied model runs fast during live probe scanning and refines monotonically with extra Banach-contractive Test-Time Compute loops when the clinician hits *Freeze*.
   - **`BoundedResidualReconHead`:** Hard Lean-4-certified anti-hallucination ceiling $\hat{y} = \operatorname{clamp}(x_{\text{bmode}} + \Delta_{\max}\psi(r), -1, 1)$.
3. **37 Machine-Checked Lean 4.36.0 Theorems (`0 sorry`, `0 custom axioms`):**
   - Certifies the 2D anisotropic SRAD discrete maximum principle (zero artificial hyper-echoic ringing), exact TGC/gain-offset invariance of Tropical gradients and Laplacian skips, exact $Z_2$ mirror equivariance, $Cl(2,0)$ baseband I/Q rotor isometry, Kuramoto $S^1$ constructive-echo preservation ($R^2 = 1$) & antiphase clutter annihilation ($R^2 = 0$), hard anti-hallucination residual ceiling ($|\hat{y} - x_0| < \Delta_{\max}$), unconditional Lyapunov/Banach convergence across `Live -> Freeze`, and exact edge compression certificates (`≥250×` Nano vs. `20M` U-Net, `≥1,000×` vs. `80M` Diffusion).

```mermaid
flowchart LR
    A["Raw RF/IQ Channel HDF5<br/>Siemens 10L4 · NV-R2I · Oslo L7<br/>(Sealed Test: IEEE PICMUS + JHU L3-8)"] --> B["Exact Huygens Physics DAS/CPWC/FSA<br/>1-PW / 3-PW Input vs. 75-PW / FSA GT<br/>4-Ch Physics Tensor [Bmode, I, Q, z]"]
    B --> C["Zenith-US Multigrid Unrolled Solver<br/>Stem: Axial/Lat + Laplacian + SRAD PDE<br/>Bottleneck: Z2 + Cl(2,0) + Kuramoto S1<br/>+ AxialScan + FastWeight (Looped K)"]
    L["Lean 4.36.0 Kernel<br/>37 Theorems · 0 sorry<br/>SRAD Max · TGC · Banach<br/>Anti-Hallucination Ceiling"] -.-> C
    C --> D["Bounded Residual Head<br/>|y_hat - x0| < delta_max<br/>Strict [-1, 1] Dynamic Range"]
    D --> E["IEEE TUFFC Clinical Audit<br/>gCNR · CNR · CR · FWHM · sSNR<br/>Live (K=2) -> Freeze (K=5)"]
    D --> F["Zero-GPU Edge ONNX<br/>71.9-245.5 KB INT8 OTA<br/>Up to 41.9 FPS on Laptop CPU"]
```

---

## Verified 4-Scanner Huygens Physics Audit

![4-Scanner Beamformer Physics Audit](assets/figures/fig0_beamformer_physics_check.png)

Exact empirical baselines verified on downloaded IEEE PICMUS HDF5 channel captures:

| PICMUS Benchmark | Mode | gCNR ↑ | CNR (dB) ↑ | CR (dB) ↓ | Lateral FWHM (mm) ↓ | Axial FWHM (mm) ↓ |
|---|---|---:|---:|---:|---:|---:|
| `Sim Contrast (9 cysts)` | `1-PW DAS (0°)` | `0.9386` | `5.42` | `-23.93` | — | — |
| `Sim Contrast (9 cysts)` | `75-PW CPWC (GT)` | **`0.9568`** | `4.95` | **`-26.27`** | — | — |
| `Exp CIRS Phantom Cysts` | `1-PW DAS (0°)` | `0.8857` | `5.38` | `-16.15` | — | — |
| `Exp CIRS Phantom Cysts` | `75-PW CPWC (GT)` | **`0.9176`** | **`6.18`** | **`-23.90`** | — | — |
| `Sim Resolution (x=0, z=30mm)` | `1-PW DAS (0°)` | — | — | — | `1.116` | `0.408` |
| `Sim Resolution (x=0, z=30mm)` | `75-PW CPWC (GT)` | — | — | — | **`0.594`** | `0.412` |

---

## Measured Zero-GPU Edge CPU ONNX Benchmark (Intel Core i5-1334U)

Measured live with `onnxruntime 1.32.0` (`CPUExecutionProvider`, zero GPU) via [benchmark_edge_cpu.py](scripts/benchmark_edge_cpu.py):

| Tier & Mode | Params | Input Grid | INT8 OTA (`.onnx.gz`) | FP32 CPU Latency (FPS) | INT8 CPU Latency (FPS) | FP32 Max Err | INT8 Mean Err (dB) |
|---|---:|---|---:|---:|---:|---:|---:|
| **`ZenithUS-Pico` (`Live K=2`)** | `32,510` | `128×128` | **`71.9 KB`** | **`23.8 ms (41.9 FPS)`** | `28.2 ms (35.4 FPS)` | `5.2e-7` | `0.102 dB` |
| **`ZenithUS-Pico` (`Live K=2`)** | `32,510` | `256×256` | **`71.9 KB`** | **`88.9 ms (11.2 FPS)`** | `119.6 ms (8.4 FPS)` | `6.0e-7` | `0.095 dB` |
| **`ZenithUS-Nano` (`Live K=2`)** | `73,588` | `256×256` | **`111.9 KB`** | `166.7 ms (6.0 FPS)` | `181.4 ms (5.5 FPS)` | `5.5e-7` | `0.073 dB` |
| **`ZenithUS-Nano` (`Freeze K=5`)** | `73,588` | `256×256` | **`145.9 KB`** | `215.9 ms (4.6 FPS)` | `192.4 ms (5.2 FPS)` | `1.0e-6` | `0.130 dB` |
| **`ZenithUS-Frontier` (`Live K=2`)** | `211,868` | `256×256` | **`245.5 KB`** | `462.0 ms (2.2 FPS)` | `511.4 ms (2.0 FPS)` | `1.1e-6` | `0.089 dB` |

---

## Quickstart

### 1. Local CI Verification (`ruff` + `pytest` + Lean 4.36.0)
```bash
python scripts/verify_all.py
```

### 2. Download Curated Raw RF/IQ Datasets
```bash
# Compact 4-scanner local pack (~460 MB: full PICMUS IQ + JHU + Oslo + 3 Siemens in-vivo)
python scripts/download_datasets.py --preset local

# Full multi-institution Colab L4 training pack (40 Siemens in-vivo + 12 NV-Raw2Insights + Oslo + JHU + Sealed PICMUS)
python scripts/download_datasets.py --preset colab-frontier
```

### 3. Run Training & Sealed PICMUS Audit
- **Local smoke run (CPU):**
  ```bash
  python scripts/run_zenith_us_suite.py --mode local --skip-download --epochs 15 --seeds 42
  ```
- **Full Frontier Campaign (Google Colab NVIDIA L4 / A100):**
  Open [notebooks/run_zenith_us_colab_l4.ipynb](notebooks/run_zenith_us_colab_l4.ipynb) and run all cells (`--mode frontier --preset colab-frontier --epochs 80 --seeds 42 43 44`).

---

## License

Released under the [MIT License](LICENSE).
