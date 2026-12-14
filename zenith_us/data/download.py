"""Curated downloader for high-fidelity raw RF/IQ ultrasound datasets (PICMUS + Open-H-RF).

All datasets are public, ungated HDF5 archives in the unified `zea` format hosted on
Hugging Face:
- `zeahub/picmus`: IEEE IUS 2016 PICMUS official benchmark (Verasonics Vantage L11-4v,
  75 plane waves, simulation + experimental CIRS phantoms + in-vivo human carotid).
- `nvidia/Open-H-RF`: Multi-institution raw channel ultrasound initiative (CC BY 4.0):
  * `siemens-healthineers`: Siemens ACUSON Sequoia 180-element Full Synthetic Aperture
    (FSA) in-vivo human acquisitions (15 adult volunteers, 590 captures).
  * `jhu-pulselab`: Johns Hopkins PULSE Lab Alpinion E-Cube 12R L3-8 CPWC phantoms.
  * `oslo`: University of Oslo Verasonics L7 CPWC phantoms & carotid captures.
  * `nv-raw2insights-us`: NVIDIA k-Wave simulated FSA with ground-truth speed-of-sound,
    cyst masks, and aberration maps.
"""

from __future__ import annotations

import json
import os
import time
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from huggingface_hub import HfApi, hf_hub_download

PresetName = Literal["local", "picmus-iq", "picmus-full", "colab-frontier"]


@dataclass(frozen=True)
class DatasetAsset:
    repo_id: str
    filename: str
    group: str
    split_role: str  # "sealed_test" | "train_val" | "cross_scanner_test"
    modality: str  # "cpwc_iq" | "cpwc_rf" | "fsa_iq"


PICMUS_IQ_ASSETS: tuple[DatasetAsset, ...] = (
    DatasetAsset(
        repo_id="zeahub/picmus",
        filename="database/simulation/resolution_distorsion/resolution_distorsion_simu_dataset_iq/resolution_distorsion_simu_dataset_iq.hdf5",
        group="picmus_sim_res",
        split_role="sealed_test",
        modality="cpwc_iq",
    ),
    DatasetAsset(
        repo_id="zeahub/picmus",
        filename="database/simulation/contrast_speckle/contrast_speckle_simu_dataset_iq/contrast_speckle_simu_dataset_iq.hdf5",
        group="picmus_sim_con",
        split_role="sealed_test",
        modality="cpwc_iq",
    ),
    DatasetAsset(
        repo_id="zeahub/picmus",
        filename="database/experiments/resolution_distorsion/resolution_distorsion_expe_dataset_iq/resolution_distorsion_expe_dataset_iq.hdf5",
        group="picmus_exp_res",
        split_role="sealed_test",
        modality="cpwc_iq",
    ),
    DatasetAsset(
        repo_id="zeahub/picmus",
        filename="database/experiments/contrast_speckle/contrast_speckle_expe_dataset_iq/contrast_speckle_expe_dataset_iq.hdf5",
        group="picmus_exp_con",
        split_role="sealed_test",
        modality="cpwc_iq",
    ),
    DatasetAsset(
        repo_id="zeahub/picmus",
        filename="in_vivo/carotid_cross/carotid_cross_expe_dataset_iq/carotid_cross_expe_dataset_iq.hdf5",
        group="picmus_invivo_carotid_cross",
        split_role="sealed_test",
        modality="cpwc_iq",
    ),
    DatasetAsset(
        repo_id="zeahub/picmus",
        filename="in_vivo/carotid_long/carotid_long_expe_dataset_iq/carotid_long_expe_dataset_iq.hdf5",
        group="picmus_invivo_carotid_long",
        split_role="sealed_test",
        modality="cpwc_iq",
    ),
)

PICMUS_RF_ASSETS: tuple[DatasetAsset, ...] = (
    DatasetAsset(
        repo_id="zeahub/picmus",
        filename="database/simulation/resolution_distorsion/resolution_distorsion_simu_dataset_rf/resolution_distorsion_simu_dataset_rf.hdf5",
        group="picmus_sim_res_rf",
        split_role="sealed_test",
        modality="cpwc_rf",
    ),
    DatasetAsset(
        repo_id="zeahub/picmus",
        filename="database/simulation/contrast_speckle/contrast_speckle_simu_dataset_rf/contrast_speckle_simu_dataset_rf.hdf5",
        group="picmus_sim_con_rf",
        split_role="sealed_test",
        modality="cpwc_rf",
    ),
    DatasetAsset(
        repo_id="zeahub/picmus",
        filename="database/experiments/resolution_distorsion/resolution_distorsion_expe_dataset_rf/resolution_distorsion_expe_dataset_rf.hdf5",
        group="picmus_exp_res_rf",
        split_role="sealed_test",
        modality="cpwc_rf",
    ),
    DatasetAsset(
        repo_id="zeahub/picmus",
        filename="database/experiments/contrast_speckle/contrast_speckle_expe_dataset_rf/contrast_speckle_expe_dataset_rf.hdf5",
        group="picmus_exp_con_rf",
        split_role="sealed_test",
        modality="cpwc_rf",
    ),
    DatasetAsset(
        repo_id="zeahub/picmus",
        filename="in_vivo/carotid_cross/carotid_cross_expe_dataset_rf/carotid_cross_expe_dataset_rf.hdf5",
        group="picmus_invivo_carotid_cross_rf",
        split_role="sealed_test",
        modality="cpwc_rf",
    ),
    DatasetAsset(
        repo_id="zeahub/picmus",
        filename="in_vivo/carotid_long/carotid_long_expe_dataset_rf/carotid_long_expe_dataset_rf.hdf5",
        group="picmus_invivo_carotid_long_rf",
        split_role="sealed_test",
        modality="cpwc_rf",
    ),
)

JHU_OPENHRF_ASSETS: tuple[DatasetAsset, ...] = (
    DatasetAsset(
        repo_id="nvidia/Open-H-RF",
        filename="jhu-pulselab/alpinion_phantom/JHU_Alpinion_L3-8_CPWC_hypoechoic.hdf5",
        group="jhu_alpinion_hypoechoic",
        split_role="cross_scanner_test",
        modality="cpwc_rf",
    ),
    DatasetAsset(
        repo_id="nvidia/Open-H-RF",
        filename="jhu-pulselab/alpinion_phantom/JHU_Alpinion_L3-8_CPWC_hyperechoic_scatterers.hdf5",
        group="jhu_alpinion_hyperechoic",
        split_role="cross_scanner_test",
        modality="cpwc_rf",
    ),
)

OSLO_OPENHRF_ASSETS: tuple[DatasetAsset, ...] = (
    DatasetAsset(
        repo_id="nvidia/Open-H-RF",
        filename="oslo/C_verasonics_phantom/L7_CPWC_193328.hdf5",
        group="oslo_l7_cpwc_193328",
        split_role="train_val",
        modality="cpwc_rf",
    ),
    DatasetAsset(
        repo_id="nvidia/Open-H-RF",
        filename="oslo/C_verasonics_phantom/L7_CPWC_TheGB.hdf5",
        group="oslo_l7_cpwc_thegb",
        split_role="train_val",
        modality="cpwc_rf",
    ),
)

SIEMENS_LOCAL_ASSETS: tuple[DatasetAsset, ...] = (
    DatasetAsset(
        repo_id="nvidia/Open-H-RF",
        filename="siemens-healthineers/data/Subject_01_acq_001.hdf5",
        group="siemens_invivo_s01",
        split_role="train_val",
        modality="fsa_iq",
    ),
    DatasetAsset(
        repo_id="nvidia/Open-H-RF",
        filename="siemens-healthineers/data/Subject_02_acq_001.hdf5",
        group="siemens_invivo_s02",
        split_role="train_val",
        modality="fsa_iq",
    ),
    DatasetAsset(
        repo_id="nvidia/Open-H-RF",
        filename="siemens-healthineers/data/Subject_03_acq_013.hdf5",
        group="siemens_invivo_s03",
        split_role="train_val",
        modality="fsa_iq",
    ),
)


def _discover_colab_openhrf_assets(
    max_siemens_files: int = 40,
    max_siemens_mb: float = 80.0,
    max_nv_r2i_files: int = 12,
) -> list[DatasetAsset]:
    """Dynamically select compact multi-subject Siemens + NVIDIA Raw2Insights files for Colab."""
    api = HfApi()
    assets: list[DatasetAsset] = []

    siemens_entries = api.list_repo_tree(
        repo_id="nvidia/Open-H-RF",
        path_in_repo="siemens-healthineers/data",
        repo_type="dataset",
    )
    compact_siemens = [
        e
        for e in siemens_entries
        if getattr(e, "path", "").endswith(".hdf5")
        and (getattr(e, "size", 0) or 0) <= max_siemens_mb * 1024 * 1024
    ]
    compact_siemens.sort(key=lambda e: e.path)
    for entry in compact_siemens[:max_siemens_files]:
        stem = Path(entry.path).stem
        assets.append(
            DatasetAsset(
                repo_id="nvidia/Open-H-RF",
                filename=entry.path,
                group=f"siemens_{stem.lower()}",
                split_role="train_val",
                modality="fsa_iq",
            )
        )

    nv_entries = api.list_repo_tree(
        repo_id="nvidia/Open-H-RF",
        path_in_repo="nv-raw2insights-us/data",
        repo_type="dataset",
    )
    nv_files = sorted(
        (e for e in nv_entries if getattr(e, "path", "").endswith(".hdf5")),
        key=lambda e: e.path,
    )
    for entry in nv_files[:max_nv_r2i_files]:
        stem = Path(entry.path).stem
        assets.append(
            DatasetAsset(
                repo_id="nvidia/Open-H-RF",
                filename=entry.path,
                group=f"nvr2i_{stem.lower()}",
                split_role="train_val",
                modality="fsa_iq",
            )
        )
    return assets


def get_preset_assets(
    preset: PresetName = "local",
    max_siemens_files: int = 40,
    max_nv_r2i_files: int = 12,
) -> list[DatasetAsset]:
    """Return the exact asset manifest for a named download preset."""
    if preset == "picmus-iq":
        return list(PICMUS_IQ_ASSETS)
    if preset == "picmus-full":
        return list(PICMUS_IQ_ASSETS) + list(PICMUS_RF_ASSETS)
    if preset == "local":
        return (
            list(PICMUS_IQ_ASSETS)
            + list(JHU_OPENHRF_ASSETS)
            + list(OSLO_OPENHRF_ASSETS)
            + list(SIEMENS_LOCAL_ASSETS)
        )
    if preset == "colab-frontier":
        return (
            list(PICMUS_IQ_ASSETS)
            + list(JHU_OPENHRF_ASSETS)
            + list(OSLO_OPENHRF_ASSETS)
            + _discover_colab_openhrf_assets(
                max_siemens_files=max_siemens_files,
                max_nv_r2i_files=max_nv_r2i_files,
            )
        )
    raise ValueError(f"Unknown dataset preset: {preset}")


def _download_one(asset: DatasetAsset, sub_dir: Path, retries: int = 3) -> Path:
    """Download a single HDF5 dataset asset via HF Hub (non-Xet) with direct HTTPS fallback."""
    target = sub_dir / asset.filename
    if target.exists() and target.stat().st_size > 1024:
        print(f"    -> Already present ({target.stat().st_size / 1e6:.1f} MB), skipping.")
        return target

    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            os.environ["HF_HUB_DISABLE_XET"] = "1"
            local_path = hf_hub_download(
                repo_id=asset.repo_id,
                filename=asset.filename,
                repo_type="dataset",
                local_dir=str(sub_dir),
            )
            return Path(local_path).resolve()
        except Exception as exc:
            last_err = exc
            print(f"    [attempt {attempt}/{retries}] hf_hub_download fallback: {exc}")
            try:
                url = f"https://huggingface.co/datasets/{asset.repo_id}/resolve/main/{asset.filename}"
                target.parent.mkdir(parents=True, exist_ok=True)
                tmp = target.with_suffix(target.suffix + ".part")
                req = urllib.request.Request(url, headers={"User-Agent": "Zenith-US/0.1"})
                with urllib.request.urlopen(req, timeout=180) as resp, tmp.open("wb") as fout:
                    while True:
                        chunk = resp.read(1024 * 1024)
                        if not chunk:
                            break
                        fout.write(chunk)
                tmp.replace(target)
                return target.resolve()
            except Exception as fallback_exc:
                last_err = fallback_exc
                time.sleep(2 * attempt)
    raise RuntimeError(f"Failed downloading {asset.repo_id}/{asset.filename}: {last_err}")


def download_preset(
    data_root: Path,
    preset: PresetName = "local",
    max_siemens_files: int = 40,
    max_nv_r2i_files: int = 12,
) -> list[dict[str, str]]:
    """Download curated raw RF/IQ HDF5 datasets into `data_root` and write `manifest.json`."""
    data_root = Path(data_root)
    data_root.mkdir(parents=True, exist_ok=True)
    assets = get_preset_assets(
        preset=preset,
        max_siemens_files=max_siemens_files,
        max_nv_r2i_files=max_nv_r2i_files,
    )
    records: list[dict[str, str]] = []
    for idx, asset in enumerate(assets, start=1):
        sub_dir = data_root / asset.repo_id.replace("/", "__")
        sub_dir.mkdir(parents=True, exist_ok=True)
        print(f"[{idx}/{len(assets)}] Fetching {asset.repo_id} :: {asset.filename}", flush=True)
        local_path = _download_one(asset, sub_dir)
        rec = asdict(asset)
        rec["local_path"] = str(local_path)
        records.append(rec)

    manifest_path = data_root / "manifest.json"
    manifest_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"\nSaved dataset manifest ({len(records)} files) to {manifest_path}")
    return records
