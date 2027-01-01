"""Reconcile the two historical peak-to-trough losses without simulating orders."""

from __future__ import annotations

import json
import time
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from scripts import report_verified_carry as prior
from scripts.replay_verified_transfer import FACTORS, checked, fingerprint, save
from scripts.report_verified_carry import r

OUT = r.OUT.parent / "ashare_liquidity_defense_v1"
AUDIT = "0fcf799230f220faf82f810043d442be65f15d49e59cb532a88fa3c514b32a64"


def inputs() -> tuple:
    audit = json.loads(checked(prior.FINAL / "audit.json", AUDIT).read_text())
    daily = pd.read_csv(
        checked(prior.FINAL / "daily.csv", audit["files"]["daily.csv"]),
        float_precision="round_trip",
    )
    audit0 = json.loads(checked(r.BOOKS / "audit.json", prior.fix.ORIGINAL).read_text())
    src = r.BOOKS / "2024/G150"
    receipt = json.loads(checked(src / "receipt.json", audit0["receipts"]["2024/G150"]).read_text())
    books = {
        FACTORS[0]: json.loads(checked(src / "ledger.json", receipt["ledger"]).read_text()),
        FACTORS[1]: prior.read_retry()[0],
    }
    return daily.loc[daily.year.eq(2024)], books


def reconstruct(panel, book: dict, end: str) -> pd.DataFrame:
    """Actual lots only. This episode has no distributions or delistings on holdings."""
    prices = dict(zip(panel.codes, panel.bars, strict=True))
    qty = Counter()
    journal = defaultdict(list)
    for e in book["journal"]:
        journal[e["date"]].append(e)
    rows = []
    previous = 3500000.0
    for m in book["marks"]:
        d = m["date"]
        if d > end:
            break
        j = panel.dates.index(d)
        old = qty.copy()
        fees = Counter()
        for e in journal[d]:
            c = e["code"]
            if e["kind"] != "fill" or float(e["price"]) != prices[c][j, 0]:
                raise ValueError("Non-opening fill or unhandled right during episode")
            qty[c] += e["quantity"] * (1 if e["side"] == "buy" else -1)
            fees[c] += float(e["fee"])
        mv = gross = 0.0
        for c in sorted(old | qty):
            op, close = prices[c][j, [0, 3]]
            pre = prices[c][j - 1, 3]
            night, intraday = old[c] * (op - pre), qty[c] * (close - op)
            mv += qty[c] * close
            gross += night + intraday
            rows.append(
                dict(
                    date=d,
                    code=c,
                    shares=qty[c],
                    value=qty[c] * close,
                    night=night,
                    intraday=intraday,
                    cost=fees[c],
                    net=night + intraday - fees[c],
                )
            )
        np.testing.assert_allclose(
            [mv, gross - sum(fees.values())],
            [m["market_value"], m["net_assets"] - previous],
            atol=1e-5,
            rtol=0,
        )
        previous = m["net_assets"]
    return pd.DataFrame(rows)


def run() -> None:
    start = time.monotonic()
    r.old.limits()
    daily, books = inputs()
    panel = r.annual("2024")[0]
    dates, stamps = r.study.frozen()
    results = {}
    positions = {}
    for arm, book in books.items():
        f = daily.loc[daily.model.eq(arm)].set_index("date")
        end = f.drawdown.idxmin()
        peak = f.loc[:end].nav.idxmax()
        if end != "2024-02-07":
            raise ValueError("Unexpected trough")
        window = f.loc[peak:end].iloc[1:]
        rows = reconstruct(panel, book, "2024-02-08")
        positions[arm] = rows.assign(model=arm)
        sub = rows.loc[(rows.date > peak) & (rows.date <= end)]
        pnl = sub.groupby("code").net.sum().sort_values()
        np.testing.assert_allclose(pnl.sum(), f.nav[end] - f.nav[peak], atol=1e-6, rtol=0)
        bench = (1 + window[["market", "matched", "style"]]).prod() - 1
        orders = [x for x in book["attempts"] if peak < x["date"] <= end and x["side"] == "sell"]
        daily_net = f.nav.pct_change()
        results[arm] = dict(
            peak=peak,
            trough=end,
            drawdown=f.drawdown[end],
            loss=pnl.sum(),
            matched=bench.matched,
            style_increment=bench["style"] - bench.matched,
            style=bench["style"],
            residual=f.drawdown[end] - bench["style"],
            fees=sub.cost.sum(),
            names=len(pnl),
            losers=int((pnl < 0).sum()),
            worst3_share=pnl.head(3).sum() / pnl[pnl < 0].sum(),
            sales=len(orders),
            pending=sum(e["pending"] for e in orders),
            worst_day=daily_net.idxmin(),
            worst_return=daily_net.min(),
            day7=daily_net[end],
            day8=daily_net["2024-02-08"],
        )
    pos = pd.concat(positions.values(), ignore_index=True)
    overlap = []
    for d in ["2024-01-30", "2024-02-06", "2024-02-07", "2024-02-08"]:
        signal = dates.loc[dates.scheduled & (dates.entry <= d), "signal"].max()
        with np.load(checked(r.OUT / "scores" / (signal + ".npz"), stamps[signal]["sha"])) as x:
            codes = x["codes"]
        ids = np.searchsorted(panel.codes, codes)
        np.testing.assert_array_equal(codes, np.array(panel.codes)[ids])
        cells = r.funding.bm.groups(
            codes.tolist(), signal, panel.equity, panel.bars[ids, panel.dates.index(signal), 3]
        )
        view = pos.loc[(pos.date == d) & pos.shares.gt(0)]
        table = view.pivot(index="code", columns="model", values="value").fillna(0)
        weight = table / table.sum()
        style = pd.Series(cells, index=codes).reindex(weight.index)
        if style.isna().any():
            raise ValueError("Unmatched position in snapshot")
        overlap.append(
            dict(
                date=d,
                signal=signal,
                common=int(table.gt(0).all(axis=1).sum()),
                shared_weight=weight.min(axis=1).sum(),
                **{arm + "_smallest": weight.loc[style % 5 == 0, arm].sum() for arm in FACTORS},
                **{arm + "_star": weight.loc[style >= 10, arm].sum() for arm in FACTORS},
                **{
                    arm + "_down": int(view.loc[view.model.eq(arm), "net"].lt(0).sum())
                    for arm in FACTORS
                },
            )
        )
    dest = OUT / "episode"
    dest.mkdir(exist_ok=False, parents=True)
    pos.to_csv(dest / "positions.csv", index=False)
    pd.DataFrame(overlap).to_csv(dest / "overlap.csv", index=False)
    save(
        dest / "audit.json",
        dict(
            source=AUDIT,
            results=results,
            usage=r.study.old.prior.guard(start),
            files={x.name: fingerprint(x) for x in dest.glob("*.csv")},
        ),
    )
    print(results, overlap)


if __name__ == "__main__":
    run()
