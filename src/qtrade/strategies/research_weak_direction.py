"""Direction within the previously frozen weak price-response group, before labels."""

from __future__ import annotations

import numpy as np
import pandas as pd

from qtrade.strategies.research_asymmetric_volume import BASE
from qtrade.strategies.research_volatility import remove_controls

CELLS = ("normal_up", "normal_down", "high_up", "high_down")
MAIN = ("high", "down")
CORE = (
    *MAIN,
    "ret5",
    "magnitude",
    "ret",
    "vol",
    "turnover",
    "total",
    "float",
    "stability",
    "amihud",
)
WIDE = (*MAIN, "magnitude", *BASE)


def design(x: pd.DataFrame, controls: tuple[str, ...]) -> pd.DataFrame:
    return x[list(controls)].rank()


def interaction(x: pd.DataFrame, controls: tuple[str, ...]) -> pd.Series:
    return remove_controls((x.high * x.down).rank(), design(x, controls))


def formation(panel: pd.DataFrame) -> dict:
    if (
        not panel.index.is_unique
        or not np.isfinite(panel[list(BASE)].to_numpy(float)).all()
        or any(panel[k].dtype != bool for k in ("high_volume", "strong_move"))
    ):
        raise ValueError("Invalid frozen features")
    weak = panel.loc[~panel.strong_move]
    flat = weak.ret5.abs() <= 1e-12
    x = weak.loc[~flat, list(BASE)].copy()
    x["high"] = weak.loc[x.index, "high_volume"].astype(int)
    x["down"] = (x.ret5 < 0).astype(int)
    x["magnitude"] = x.ret5.abs()
    x["cell"] = 2 * x.high + x.down
    sizes = np.bincount(x.cell, minlength=4)
    if sizes.min() == 0 or len(x) <= len(CORE) + 2:
        raise ValueError("Insufficient cell coverage")
    thick = bool(sizes.min() >= 5)
    x["score"] = interaction(x, CORE)
    if thick:
        x["wide_score"] = interaction(x, WIDE)
    return dict(
        universe=panel.index.tolist(),
        flat=int(flat.sum()),
        flat_high=int(weak.loc[flat, "high_volume"].sum()),
        counts=dict(zip(CELLS, sizes.tolist(), strict=True)),
        thick=thick,
        panel=x.to_dict(orient="split"),
    )
