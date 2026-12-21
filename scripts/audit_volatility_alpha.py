"""Post-hoc market sensitivity checks. Read existing selections; never replay or rerank trades."""

from __future__ import annotations

import argparse
import gzip
import json
import time
from collections import defaultdict
from pathlib import Path

from scripts.study_volatility_alpha import (
    MARKET,
    PIN,
    PLAN,
    ROOT,
    SOURCES,
    _write_new,
    checked,
    fingerprint,
    limits,
    load_panel,
    usage,
)


def audit(out: Path) -> None:
    limits()
    start = time.monotonic()
    import numpy as np
    import pandas as pd

    from qtrade.backtest.swing_study import verify
    from qtrade.backtest.turnover_alpha import _labels
    from qtrade.data.research_smc_inputs import SOURCES as DATA
    from qtrade.strategies.research_volatility import FACTORS, cross_section

    checked(PLAN, PIN)
    protocol = json.loads((out / "protocol.json").read_bytes())
    if protocol["code"] != fingerprint(SOURCES) or protocol["plan"] != PIN:
        raise ValueError("Study changed")
    digest = json.loads((out / "forecasts.json").read_bytes())["periods_sha256"]
    records = json.loads(gzip.decompress(checked(out / "periods.json.gz", digest)))
    caps, tape, events, endings, calendar = load_panel()
    actions = verify(events, calendar)
    terms = defaultdict(list)
    for e in events:
        terms[e["code"]].append(e)
    index = json.loads(checked(ROOT / DATA["benchmarks"], MARKET))["series"]["sh000300"]
    market = {r["date"]: float(r["close"]) for r in index}
    if list(market) != calendar or len(market) != len(index):
        raise ValueError("Changed market series")
    results = {}
    for stage, periods in records.items():
        rows = {}
        for d, saved in periods.items():
            i = calendar.index(d)
            window = calendar[i - 60 : i + 1]
            scores, ranks = cross_section(window, tape, market, actions, caps[d])
            codes = ranks.index.tolist()
            # Fit the same daily market model explicitly, including its intercept.
            prices = pd.DataFrame(
                [[tape[t][c]["close"] for c in codes] for t in window], index=window, columns=codes
            )
            prior = prices.shift()
            for t in window[1:]:
                for c in codes:
                    if e := actions.get((c, t)):
                        prices.at[t, c] = prices.at[t, c] * float(e["share_multiplier"]) + float(
                            e["cash_per_share_before_tax"]
                        )
            ret = (prices / prior - 1).iloc[1:]
            m = pd.Series([market[t] for t in window]).pct_change().iloc[1:]
            x = np.column_stack((np.ones(len(m)), m))
            fit = np.linalg.lstsq(x, ret, rcond=None)[0]
            beta = pd.Series(abs(fit[1]), index=codes)
            y, _, _ = _labels(codes, calendar[i : i + 12], tape, terms, endings)
            # Precision matrices reproduce every original partial rank IC and add
            # |beta| as a diagnostic control only, not as a new investable signal.
            baseline = ranks.assign(outcome=y.rank()).corr()
            extended = ranks.assign(abs_beta=beta.rank(), outcome=y.rank()).corr()
            base, adjusted = np.linalg.inv(baseline), np.linalg.inv(extended)
            row = {"pool_beta": float(beta.mean())}
            for j, k in enumerate(FACTORS):
                expected = -base[j, -1] / np.sqrt(base[j, j] * base[-1, -1])
                if abs(expected - saved[k]["partial"]) > 1e-8:
                    raise ValueError(f"Partial IC mismatch: {d} {k}")
                row[k + "_controlled"] = float(
                    -adjusted[j, -1] / np.sqrt(adjusted[j, j] * adjusted[-1, -1])
                )
            for k in ("total", "unique_total"):
                target = saved[k]["target"]
                if target != scores[k].nlargest(20).index.tolist():
                    raise ValueError("Changed historical selection")
                row[k + "_beta"] = float(beta.loc[target].mean())
                row[k + "_corr"] = float(scores[k].rank().corr(beta.rank()))
            rows[d] = row
        frame = pd.DataFrame.from_dict(rows, orient="index")
        if not np.isfinite(frame.to_numpy()).all():
            raise ValueError("Invalid sensitivity check")
        results[stage] = dict(averages=frame.mean().to_dict(), dates=rows)
        print(stage, results[stage]["averages"], flush=True)
    _write_new(
        out / "sensitivity.json",
        dict(
            post_hoc=True,
            periods_sha256=digest,
            stages=results,
            usage=usage(start),
            code=fingerprint(["scripts/audit_volatility_alpha.py"]),
        ),
    )
    print(usage(start))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    audit(parser.parse_args().output)
