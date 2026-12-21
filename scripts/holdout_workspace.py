"""Isolated, single-thread offline staging for the authorized year only."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from scripts.collect_elastic_holdout import PLAN, ROOT, checked

MANIFEST = "c52ef0f23ce0026c7df20ae78fc5f46c2e1f939e8b3432c3c6f6c6301d4ebceb"
PATCH = "b797cd2a6d7968d7bc4928bf377629dfd0f799b5a7d3a7350bc98c0fa51d52a5"


def verify_parent() -> None:
    manifest = ROOT / "research/ashare_elastic_decision_v1/SHA256SUMS"
    lines = checked(manifest, MANIFEST).decode().splitlines()
    if len(lines) != 90:
        raise ValueError("Incomplete freeze")
    for line in lines:
        digest, rel = line.split("  ", 1)
        checked(ROOT / rel, digest)


def main(mode: str) -> None:
    if mode not in {"test", "check", "run"}:
        raise ValueError("Expected test, check or run")
    verify_parent()
    patch = PLAN / "engine_2025.patch"
    checked(patch, PATCH)
    with tempfile.TemporaryDirectory(prefix="qtrade_offline_") as d:
        base = Path(d)
        for folder in ("src", "scripts"):
            for path in (ROOT / folder).rglob("*.py"):
                dest = base / path.relative_to(ROOT)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, dest)
        subprocess.run(["git", "apply", "--whitespace=nowarn", str(patch)], cwd=d, check=True)
        env = os.environ.copy()
        env.update(PYTHONPATH="src:.", QTRADE_HOLDOUT_PATCH=PATCH)
        for lib in ("OPENBLAS", "MKL", "OMP", "NUMEXPR", "VECLIB_MAXIMUM", "BLIS"):
            env[lib + "_NUM_THREADS" if lib != "VECLIB_MAXIMUM" else lib + "_THREADS"] = "1"
        if mode == "test":
            for name in ("test_elastic_holdout.py", "test_batch_swing.py"):
                shutil.copyfile(ROOT / "tests" / name, base / name)
            args = ["pytest", "-q", "-p", "no:cacheprovider"]
        else:
            for folder in ("research", "data"):
                (base / folder).symlink_to(ROOT / folder, target_is_directory=True)
            args = ["scripts.study_elastic_holdout", mode]
        subprocess.run([sys.executable, "-B", "-m", *args], cwd=d, env=env, check=True)
    verify_parent()


if __name__ == "__main__":
    main(sys.argv[1])
