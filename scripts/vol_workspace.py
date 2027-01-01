"""Apply the funding experiment only inside the original isolated historical workspace."""

from __future__ import annotations

import sys

from scripts import replay_fixed_holdout as rh

NAME = "ashare_vol_target_v1"
ROOT = rh.f.raw.ROOT / "research" / NAME
PLAN = ROOT / "PLAN.md"
PIN = "9d2c11130ccd52f4397b99005322f8bdccd9f8a63d664a8bf86d798fd76f6030"
PATCH = ROOT / "funding.patch"
OUT = rh.h.OUT.parent / NAME


def experiment(command: str) -> None:
    rh.f.checked(PLAN, PIN)
    rh.launch(
        [
            "-c",
            "import os,subprocess; "
            f"subprocess.run(['git','apply',{str(PATCH)!r}],cwd=os.environ['HOLDOUT_ROOT'],check=True); "
            + command,
        ]
    )


if __name__ == "__main__":
    module, function = sys.argv[1:]
    if not all(x.isidentifier() for x in (module, function)):
        raise ValueError("Expected an offline module and entry point")
    experiment(f"from scripts.{module} import {function}; {function}()")
