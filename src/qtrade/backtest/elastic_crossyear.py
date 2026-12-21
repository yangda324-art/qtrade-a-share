"""Phase 7: evaluate one frozen forecast pair; never fit or select coefficients."""

from __future__ import annotations

import numpy as np
import pandas as pd

from qtrade.backtest.baseline_robustness import SIZES, Q
from qtrade.backtest.factor_screen import block_probabilities, holm

MODELS = ("ols", "elastic")


def assess(panels: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, dict]:
    """Use the Phase 5 tests on the new year without widening the development runner."""
    full = panels["all"]
    if (
        len(full) != 11
        or not full.day.str.startswith("2024-").all()
        or not full.day.is_unique
        or not full.day.is_monotonic_increasing
        or set(panels) != {"all", "original", "expansion", "matched_total", "matched_float"}
    ):
        raise ValueError("Expected 11 ordered 2024 cross-sections")
    rows = []
    for name, df in panels.items():
        if (
            not df.day.equals(full.day)
            or not np.isfinite(df.drop(columns="day").astype(float)).all().all()
        ):
            raise ValueError("Missing or misaligned observations")
        wins = {
            k + "_wins": int((df[k] > 0).sum())
            for k in ("ic", "partial", "lift", "spread")
            if k in df
        }
        rows.append(
            dict(
                scope=name,
                **df.mean(numeric_only=True).to_dict(),
                **wins,
                rows=int(df.n.sum()),
                ic_median=float(df.ic.median()),
            )
        )
    summary = pd.DataFrame(rows).set_index("scope")
    f = summary.loc["all"]
    probs = block_probabilities(full[["ic", "partial"]].to_numpy(), simultaneous=False)
    raw = dict(zip(["ic", "partial"], probs.tolist(), strict=True))
    adj = holm(raw)
    best = full.sort_values(["ic", "day"]).day.tail(2).tolist()
    trimmed = float(full.loc[~full.day.isin(best), "ic"].mean())
    windows = {
        full.day.iloc[i]: float(full.ic[~full.day.isin(full.day.iloc[i : i + 3])].mean())
        for i in range(9)
    }
    checks = {
        "time": bool(
            f.ic >= 0.03
            and f.ic_wins >= 7
            and f.ic_median > 0
            and trimmed > 0
            and min(windows.values()) > 0
            and adj["ic"] <= 0.10
        ),
        "size": bool(
            f.partial >= 0.03
            and f.partial_wins >= 7
            and adj["partial"] <= 0.10
            and f.ic > 0
            and f.residual_component >= f.ic / 2
            and all(summary.at["matched_" + k, "spread"] > 0 for k in SIZES)
        ),
        "pools": all(
            min(r.ic, r.partial, r.spread) > 0 and r.ic_wins >= 6
            for r in summary.loc[["original", "expansion"]].itertuples()
        ),
        "groups": bool(
            (np.diff(f[Q].to_numpy()) > 0).all() and min(f.lift_wins, f.spread_wins) >= 7
        ),
    }
    return summary.reset_index(), dict(
        p=raw,
        holm=adj,
        top2=best,
        trimmed=trimmed,
        windows=windows,
        checks=checks,
        passed=all(checks.values()),
    )


def compare(base: pd.DataFrame, challenger: pd.DataFrame) -> dict:
    if not base[["day", "n"]].equals(challenger[["day", "n"]]):
        raise ValueError("Unpaired signal dates or universe")
    fields = ["ic", "partial", "top20"]
    gains = challenger[fields] - base[fields]
    p = float(block_probabilities(gains[["ic"]].to_numpy(), simultaneous=False)[0])
    delta = gains.mean()
    return dict(
        delta=delta.to_dict(),
        wins=(gains > 0).sum().to_dict(),
        p=p,
        passed=bool(delta.ic > 0 and p <= 0.10 and delta.partial >= 0 and delta.top20 >= 0),
    )


def concentration(frame: pd.DataFrame) -> dict:
    """Remove winners from realized P&L, with no substitution or reinvestment."""
    if (
        not frame.index.is_unique
        or len(frame) < 3
        or not np.isfinite(frame[list(MODELS)].to_numpy()).all()
    ):
        raise ValueError("Incomplete realized P&L")
    if not np.allclose(frame.elastic - frame.ols, frame.net, atol=1e-5, rtol=0):
        raise ValueError("Unreconciled contrast")
    result = {}
    for col in (*MODELS, "net"):
        # Monetary ledger values settle to cents. Do not count rounding dust as a win.
        pnl = frame[col].round(2)
        leaders = pnl.nlargest(3)
        result[col] = dict(
            wins=int((pnl > 0).sum()),
            losses=int((pnl < 0).sum()),
            top=leaders.to_dict(),
            ex1=round(float(pnl.drop(leaders.index[:1]).sum()), 2),
            ex3=round(float(pnl.drop(leaders.index).sum()), 2),
        )
    return result


def decide(prediction: dict, annual: dict, stresses: dict) -> dict:
    a, b = (annual[m] for m in MODELS)
    gates = dict(
        absolute=prediction["elastic"]["passed"],
        paired=prediction["paired"]["passed"],
        economic=bool(
            b["return"] > max(0, a["return"])
            and b["drawdown"] <= a["drawdown"]
            and b["sharpe"] >= a["sharpe"]
        ),
        dispersion=bool(
            stresses["signal"]["net"]["wins"] >= 6
            and all(stresses[k]["net"]["ex1"] > 0 for k in ("signal", "date", "code"))
        ),
    )
    return dict(gates=gates, retain=all(gates.values()))
