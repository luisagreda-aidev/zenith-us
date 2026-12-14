"""CLI to download high-fidelity raw RF/IQ ultrasound datasets (PICMUS + NVIDIA Open-H-RF)."""

from __future__ import annotations

import argparse
from pathlib import Path

from zenith_us.data.download import download_preset


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Zenith-US ultrasound HDF5 datasets.")
    parser.add_argument(
        "--preset",
        choices=["local", "picmus-iq", "picmus-full", "colab-frontier"],
        default="local",
        help="Dataset preset: 'local' (~460 MB across 4 scanners) or 'colab-frontier' (multi-GB L4 run).",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "data",
        help="Destination directory for HDF5 files and manifest.json.",
    )
    parser.add_argument("--max-siemens", type=int, default=40)
    parser.add_argument("--max-nvr2i", type=int, default=12)
    args = parser.parse_args()

    download_preset(
        data_root=args.data_root,
        preset=args.preset,
        max_siemens_files=args.max_siemens,
        max_nv_r2i_files=args.max_nvr2i,
    )


if __name__ == "__main__":
    main()
