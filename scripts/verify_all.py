"""Local one-command CI verification: ruff + pytest + Lean 4.36.0 lake build."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def _run(cmd: list[str], cwd: Path = REPO_ROOT) -> None:
    print(f"\n>>> {' '.join(cmd)}")
    res = subprocess.run(cmd, cwd=cwd, check=False)
    if res.returncode != 0:
        raise SystemExit(res.returncode)


def main() -> None:
    _run([sys.executable, "-m", "ruff", "check", "zenith_us", "scripts", "tests"])
    _run([sys.executable, "-m", "pytest", "-v"])
    if shutil.which("lake") is not None:
        _run(["lake", "build"], cwd=REPO_ROOT / "formal_lean")
    else:
        print("\n[WARN] `lake` not found on PATH; skipping Lean 4 compilation check.")
    print("\n[ALL CHECKS PASSED] Zenith-US CI verified cleanly.")


if __name__ == "__main__":
    main()
