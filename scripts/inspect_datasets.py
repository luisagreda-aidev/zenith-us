"""Inspect internal HDF5 structure of downloaded PICMUS & Open-H-RF files."""

import json
from pathlib import Path

import h5py
import numpy as np

manifest = json.loads((Path(__file__).resolve().parent.parent / "data" / "manifest.json").read_text())
for rec in manifest:
    p = Path(rec["local_path"])
    print("=" * 72)
    print(f"GROUP: {rec['group']} | MODALITY: {rec['modality']} | {p.name} ({p.stat().st_size / 1e6:.1f} MB)")
    with h5py.File(p, "r") as f:
        def _visit(name: str, obj) -> None:
            if isinstance(obj, h5py.Dataset):
                preview = ""
                if obj.size <= 6:
                    try:
                        preview = f" val={np.asarray(obj[()]).tolist()}"
                    except Exception:
                        pass
                print(f"  DS  /{name:<42} shape={str(obj.shape):<22} dtype={str(obj.dtype):<10}{preview}")
        f.visititems(_visit)
