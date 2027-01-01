"""Run new A-share research in isolation without rewriting the frozen v1 engine."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POLICY = ROOT / "research/ashare_delisting_recovery_v2/valuation.patch"
DATES = ROOT / "research/ashare_elastic_holdout_v1/engine_2025.patch"


def stage_engine(work: Path) -> None:
    """Stage the original execution rules through 2025 and the new valuation scenario."""
    for path in (ROOT / "src/qtrade").rglob("*.py"):
        dest = work / path.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dest)
    subprocess.run(
        [
            "git", "apply", "--include=src/qtrade/execution/historical_account.py",
            "--include=src/qtrade/risk/research_rules.py", str(DATES),
        ],
        cwd=work, check=True,
    )
    subprocess.run(["git", "apply", str(POLICY)], cwd=work, check=True)


def main(module: str, *args: str) -> None:
    with tempfile.TemporaryDirectory(prefix="ashare_research_") as tmp:
        work = Path(tmp)
        stage_engine(work)
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join([str(work / "src"), str(ROOT)])
        for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                    "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
            env[key] = "1"
        subprocess.run([sys.executable, "-B", "-m", module, *args], cwd=ROOT, env=env, check=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
