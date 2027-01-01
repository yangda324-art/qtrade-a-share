"""Phase 22A: reconcile real historical holdings, not hypothetical target weights."""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from qtrade.backtest import g150_common as attribution
from qtrade.data.research_amihud_size import known_size
from qtrade.data.research_industry import IndustryHistory, monthly_industries
from scripts import diagnose_liquidity_trough as diag
from scripts import replay_g150_mpt as base
from scripts import report_g150_mpt as prev
from scripts.study_g150_mpt import checked, dev, fingerprint, r, save, usage

NAME = "ashare_g150_common_v1"
OUT = base.BOOKS.parent.parent / NAME
PLAN = dev.raw.ROOT / "research" / NAME / "PLAN.md"
PIN = "f9bd534721fd8a68cec390bc27e9f6ff3c832ff7f8e7066b39fd3a39f8624785"
EPISODE = OUT / "episode"
END = "2024-02-07"


def universe(p, day: str, stamp: dict) -> tuple:
    with np.load(checked(r.OUT / "scores" / (day + ".npz"), stamp["sha"]), allow_pickle=False) as f:
        codes = f["codes"]
    ids = np.searchsorted(p.codes, codes)
    np.testing.assert_array_equal(np.asarray(p.codes)[ids], codes)
    return codes, ids


def style(p, signal: str, codes: np.ndarray, ids: np.ndarray, hist: IndustryHistory) -> tuple:
    j = p.dates.index(signal)
    _, info = hist.select(signal, codes, "__snapshot__")
    snap = info["snapshot"]
    industry = hist.snapshots[snap].reindex(codes).fillna("").replace("", "unknown")
    size = [
        known_size(p.equity[c], signal, p.bars[i, j, 3]) for c, i in zip(codes, ids, strict=True)
    ]
    if not all(
        t["status"] == "ok" and t["notice"] < signal and t["effective"] <= signal for t in size
    ):
        raise ValueError("Ambiguous point-in-time shares")
    bars = p.bars[ids, j - 19 : j + 1]
    if (
        p.anomalies[ids, j - 19 : j + 1].any()
        or (bars[:, :, 7] != 1).any()
        or (bars[:, :, 6] <= 0).any()
    ):
        raise ValueError("Invalid trailing liquidity")
    frame = pd.DataFrame(
        dict(
            industry=industry,
            total=[float(t["total"]) for t in size],
            amount=bars[:, :, 6].mean(axis=1),
            impact=r.study.rank_inputs(p, ids, j)[:, 1],
            board=[
                (
                    "STAR"
                    if c.startswith("sh.688")
                    else "ChiNext"
                    if c.startswith("sz.30")
                    else "main"
                )
                for c in codes
            ],
        ),
        index=codes,
    )
    if (frame.industry == "unknown").sum() != info["unknown"]:
        raise ValueError("Label mismatch")
    for col in ("total", "amount", "impact"):
        frame[col + "_pct"] = (frame[col].rank() - 0.5) / len(frame)
    return frame, snap


def episode(panel, book: dict, stamps: dict, hist: IndustryHistory) -> dict:
    marks = pd.DataFrame(book["marks"]).set_index("date").loc[:END]
    rows = diag.reconstruct(panel, book, END)
    days = marks.index.tolist()
    qty = rows.pivot(index="date", columns="code", values="shares").reindex(days).fillna(0)
    price_rows = rows.copy()
    assignments = []
    for i, d in enumerate(days):
        for leg, k in (("night", i - 1), ("day", i)):
            if k < 0 or not qty.iloc[k].any():
                continue
            signal = max(t for t in book["schedule"] if t < days[k])
            assignments.append(dict(date=d, leg=leg, k=k, signal=signal))
    frames, assets, holdings = [], [], []
    for signal, group in pd.DataFrame(assignments).groupby("signal"):
        codes, ids = universe(panel, signal, stamps[signal])
        x, snapshot = style(panel, signal, codes, ids, hist)
        rets, amounts = [], []
        for v in group.itertuples():
            d = v.date
            j = panel.dates.index(d)
            now = panel.bars[ids, j]
            before = panel.bars[ids, j - 1, 3]
            q = qty.iloc[v.k]
            q = q[q > 0]
            if not q.index.isin(x.index).all() or x.loc[q.index].industry.eq("unknown").any():
                raise ValueError("Held name lacks classification or reference")
            if v.leg == "night":
                cap, cash, _ = r.funding.bm.relatives(
                    before, now[:, 0], now[:, 4], panel.multiplier[ids, j], panel.cash[ids, j]
                )
                basis, ret = before, cap + cash - 1
            else:
                basis, ret = now[:, 0], now[:, 3] / now[:, 0] - 1
            invested = q.reindex(codes, fill_value=0).to_numpy() * basis
            check = price_rows.loc[
                price_rows.date.eq(d), "night" if v.leg == "night" else "intraday"
            ].sum()
            np.testing.assert_allclose(ret @ invested, check, rtol=0, atol=1e-5)
            rets.append(ret)
            amounts.append(invested)
            for c in q.index:
                a = x.index.get_loc(c)
                holdings.append(
                    dict(
                        signal=signal,
                        snapshot=snapshot,
                        date=d,
                        leg=v.leg,
                        code=c,
                        capital=invested[a],
                        gross=invested[a] * ret[a],
                        **x.loc[c].to_dict(),
                    )
                )
        assets.append(
            dict(
                signal=signal,
                snapshot=snapshot,
                eligible=len(codes),
                missing=int(x.industry.eq("unknown").sum()),
                industries=x.industry.nunique(),
            )
        )
        for key in ("amount", "impact", "cap_weighted"):
            part = attribution.explain(
                x,
                np.column_stack(rets),
                np.column_stack(amounts),
                impact=key == "impact",
                weighted=key == "cap_weighted",
            )
            part["cost"] = [
                -rows.loc[rows.date.eq(t.date), "cost"].sum() if t.leg == "day" else 0
                for t in group.itertuples()
            ]
            part = part.assign(
                date=group.date.values, leg=group.leg.values, signal=signal, method=key
            )
            frames.append(part)
    legs = pd.concat(frames, ignore_index=True)
    nav = marks.net_assets
    daily = legs.groupby(["method", "date"])[list(attribution.COMPONENTS)].sum()
    totals = []
    for key, f in daily.groupby(level="method"):
        daily_net = f.droplevel(0).reindex(days, fill_value=0)
        np.testing.assert_allclose(daily_net.sum(axis=1), nav.diff().fillna(0), atol=1e-5, rtol=0)
        for label, cut in (("feb", "2024-01-31"), ("ytd", days[0])):
            sums = daily_net.loc[daily_net.index > cut].sum()
            totals.append(
                dict(
                    period=label,
                    method=key,
                    start=cut,
                    initial=nav[cut],
                    end=END,
                    net=nav[END] - nav[cut],
                    **sums.to_dict(),
                )
            )
    held = pd.DataFrame(holdings)
    feb = held.loc[held.date > "2024-01-31"]
    industries = feb.groupby("industry").agg(
        names=("code", "nunique"), capital=("capital", "sum"), gross=("gross", "sum")
    )
    industries["capital_share"] = industries.pop("capital") / feb.capital.sum()
    return dict(
        summary=pd.DataFrame(totals),
        legs=legs,
        holdings=held,
        stocks=rows,
        industry=industries.sort_values("gross").reset_index(),
        coverage=pd.DataFrame(assets),
    )


def run() -> None:
    r.old.limits()
    start = time.monotonic()
    checked(PLAN, PIN)
    if EPISODE.exists():
        raise FileExistsError(EPISODE)
    data = base.inputs()
    audit = json.loads(checked(base.BOOKS / "audit.json", prev.AUDIT).read_text())
    book, _ = prev.account(audit, data, "2024", "equal")
    hist = IndustryHistory(monthly_industries(checked(dev.raw.ARCHIVE, dev.raw.PIN)))
    result = episode(r.annual("2024")[0], book, r.study.frozen()[1], hist)
    proceed = attribution.market_dominates(result["summary"])
    OUT.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        root = Path(tmp)
        for k, table in result.items():
            table.to_csv(root / (k + ".csv"), index=False)
        digest = save(
            root / "audit.json",
            dict(
                plan=PIN,
                source=prev.AUDIT,
                archive=dev.raw.PIN,
                proceed=proceed,
                usage=usage(start),
                files={p.name: fingerprint(p) for p in root.glob("*.csv")},
                code={p.name: fingerprint(p) for p in (Path(__file__), Path(attribution.__file__))},
            ),
        )
        root.rename(EPISODE)
    print(result["coverage"].to_string(index=False))
    print(result["summary"].round(2).to_string(index=False))
    print("proceed", proceed, digest)


if __name__ == "__main__":
    run()
