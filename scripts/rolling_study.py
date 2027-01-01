"""Phase 5: causal, expanding-window paired forecasts. No execution or network."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from qtrade.strategies import research_rolling_models as models
from scripts.rolling_panel import OUT, PANEL, PIN, PLAN, YEARS, f, h, roll

stats = f.dev.stats
fm = f.dev.fm
STUDY = OUT / "study"
ARMS = ("fixed", "rolling")
COUNT = {"2024": 44, "2025": 44, "2026": 32}


class History:
    """Keep only sums, packed conditional correlations and the last two tail portfolios."""

    def __init__(self) -> None:
        for path, digest in f.dev.INPUTS.items():
            f.checked(path, digest)
        self.audit, dates, self.catalog, self.outer = roll.base.inputs()
        self.clock, self.original = roll.schedule(dates, self.outer)
        self.fixed = pd.read_csv(roll.FIXED).set_index("factor").direction.sort_index()
        self.x = pq.ParquetFile(f.PANEL / "train_features.parquet")
        self.y = pq.ParquetFile(f.PANEL / "train_outcomes.parquet")
        self.names = pd.Index(self.catalog.factor)
        n = len(self.names)
        self.pos = np.triu_indices(n, 1)
        self.gram = np.zeros((n + 1, n + 1))
        self.sim = np.zeros((n, n))
        self.quality = np.zeros(n)
        self.prefix = {}
        self.inputs = {}
        self.m = []
        self.rho = []
        self.prev = {}
        self.codes = np.array([], dtype=str)

    def extend(self, year: str, wait: bool) -> None:
        # This permits an offline, serial panel builder to finish the next annual batch.
        deadline = time.monotonic() + 600
        while True:
            files = sorted(PANEL.glob(year + "-*.json"))
            if len(files) == COUNT[year]:
                break
            if not wait or time.monotonic() > deadline:
                raise ValueError("Incomplete panel " + year)
            time.sleep(3)
        rows = []
        for path in files:
            info = json.loads(path.read_text())
            d = info["signal"]
            if info["plan"] != PIN or path.stem != d or info["exit"][:4] != year:
                raise ValueError("Inconsistent panel manifest")
            self.inputs[d] = info
            rows.append(dict(signal=d, exit=info["exit"]))
        self.clock = pd.concat([self.clock, pd.DataFrame(rows)], ignore_index=True)

    def read(self, i: int) -> f.dev.Section:
        d, end = self.clock.iloc[i]
        if d < "2024":
            codes, ranks = roll.base.read_ranks(d, self.audit)
            x = self.x.read_row_group(
                i, columns=["code", "signal", "total", "float"], use_threads=False
            ).to_pandas()
            y = self.y.read_row_group(
                i, columns=["code", "signal", "exit", "gross_return"], use_threads=False
            ).to_pandas()
            if not (
                x.signal.eq(d).all()
                and y.signal.eq(d).all()
                and y.exit.eq(end).all()
                and x.code.equals(y.code)
                and np.array_equal(codes, x.code)
            ):
                raise ValueError("Bad alignment")
            gross = y.gross_return.to_numpy(float)
        else:
            with np.load(
                f.checked(PANEL / (d + ".npz"), self.inputs[d]["digest"]), allow_pickle=False
            ) as a:
                codes, ranks, gross = a["codes"], a["ranks"], a["gross"]
                x = pd.DataFrame(a["size"], columns=["total", "float"]).assign(code=codes)
        if (
            not x.code.is_unique
            or ranks.shape != (len(codes), len(self.names))
            or (d >= "2024" and not ranks.any(axis=1).all())
        ):
            raise ValueError("Bad coverage")
        return f.dev.Section(codes, ranks, stats.controls(x), gross)

    def update(self, i: int) -> None:
        block = self.read(i)
        ranks, gross, codes = block.ranks, block.gross, block.codes
        scaled, cov = stats.exposures(ranks)
        # The original screen counts unscoreable rows for coverage. Fits exclude them.
        keep = ranks.any(axis=1)
        self.gram += fm.gram(scaled[keep] * np.sqrt(keep.sum()), gross[keep])
        corr = scaled.T @ scaled
        self.sim += abs(corr)
        self.quality += (cov >= 0.95) & (np.diag(corr) > 0.99)
        ends = self.clock.exit
        if pd.Period(ends.iloc[i], freq="Q") != pd.Period(ends.iloc[i + 1], freq="Q"):
            self.prefix[i + 1] = (self.sim.copy() / (i + 1), self.quality.copy() / (i + 1))
        raw, ind, z = stats.scores(scaled, block.control, gross)
        corr = z.T @ z
        self.rho.append(corr[self.pos])
        row = dict(coverage=cov, raw=raw, ind=ind, good=(np.diag(corr) > 0.99) & (cov >= 0.95))
        _, new, prior = np.intersect1d(codes, self.codes, assume_unique=True, return_indices=True)
        ok = np.isfinite(gross)
        for high, name, turn in ((True, "high", "top"), (False, "low", "bottom")):
            w = stats.tails(ranks, high)
            denom = w[ok].sum(axis=0, dtype=float)
            row[name] = np.divide(
                np.nan_to_num(gross) @ w, denom, where=denom > 0, out=np.full_like(denom, np.nan)
            )
            row[turn] = (
                1 - np.minimum(w[new], self.prev[name][prior]).sum(axis=0, dtype=float)
                if i
                else np.full(len(cov), np.nan)
            )
            self.prev[name] = w
        self.codes = codes
        self.m.append(row)

    def screen(self, train: np.ndarray, inner: list) -> tuple:
        if not np.array_equal(train, np.arange(len(train))) or len(train) < len(self.m):
            raise ValueError("Only chronological prefixes allowed")
        for i in range(len(self.m), len(train)):
            self.update(i)
        sim, quality = self.prefix[len(inner[0][0])]
        sim = sim.clip(0, 1)
        np.fill_diagonal(sim, 1)
        cluster = sim, quality, *stats.groups(sim, quality >= 0.90)
        left, right = cluster[3:]
        # Triangular offset for each cohort's own pairs; no future clustering.
        index = left * (2 * len(self.names) - left - 1) // 2 + right - left - 1
        m = {k: np.stack([row[k] for row in self.m]) for k in self.m[0]}
        m["rho"] = np.stack([r[index] for r in self.rho])
        info, _ = roll.select(m, roll.pair_ids(cluster), self.catalog, inner, cluster)
        chosen = roll.admitted(info)
        if chosen.empty or not chosen.isin([-1, 1]).all():
            raise ValueError("No usable list")
        return info, chosen

    def fit(self, chosen: pd.Series, selected: dict | None = None) -> tuple:
        index = self.names.get_indexer(chosen.index)
        if (index < 0).any():
            raise ValueError("Not in 677 factor inventory")
        ids = np.r_[index, len(self.names)]
        g = self.gram[np.ix_(ids, ids)] / len(self.m)
        fits = models.fit(g, None if selected is None else selected["lasso"])
        fits["equal", 0.0, 0.0] = (chosen.to_numpy() / len(index), 0.0)
        return index, fits


def calibrate(data: History) -> tuple:
    history = {}
    for name, (train, test) in zip(roll.PERIODS, data.outer, strict=True):
        info, chosen = data.screen(train, data.original[name])
        saved = roll.admitted(pd.read_csv(roll.OUT / (name + ".csv")))
        pd.testing.assert_series_equal(chosen, saved, check_dtype=False)
        ix, fits = data.fit(chosen)
        w = np.stack([v[0] for v in fits.values()], axis=1)
        values = []
        for i in test:
            b = data.read(i)
            keep = b.ranks[:, ix].any(axis=1)
            values.append(fm.rank_ic(fm.matrix(b.ranks[keep][:, ix]) @ w, b.gross[keep]))
        history[tuple(test)] = dict(zip(fits, np.mean(values, axis=0), strict=True))
        print(name, "reproduced", len(chosen), flush=True)
    selected, tuning = models.choose(history, data.outer)
    for row in tuning:
        key = (row["model"], row["a"], row["b"])
        row.update(
            {
                name: history[tuple(test)][key]
                for name, (_, test) in zip(roll.PERIODS, data.outer, strict=True)
            }
        )
    return selected, pd.DataFrame(tuning)


def evaluate(data: History, period: str, selected: dict) -> tuple:
    train, test, inner = models.split(data.clock, period)
    info, rolling = data.screen(train, inner)
    if period == "2024Q1":
        pd.testing.assert_series_equal(rolling, data.fixed, check_dtype=False)
    cut = data.clock.exit.iloc[train[-1]]
    print(period, "trained through", cut, len(rolling), "selected", flush=True)
    rows, weights, targets = [], [], {}
    for arm, chosen in zip(ARMS, [data.fixed, rolling], strict=True):
        ix, fits = data.fit(chosen, selected)
        block = []
        for model in models.MODELS:
            key = selected[model]
            w, err = fits[key]
            if np.max(abs(w)) <= 1e-10:
                raise ValueError("Constant model")
            block.append(w)
            weights.append(
                pd.DataFrame(
                    dict(
                        period=period,
                        arm=arm,
                        model=model,
                        train_n=len(train),
                        last_exit=cut,
                        factor=chosen.index,
                        direction=chosen.values,
                        weight=w,
                        kkt=err,
                    )
                )
            )
        targets[arm] = (ix, np.stack(block, axis=1))
    for i in test:
        b = data.read(i)
        day, exit_day = data.clock.iloc[i]
        for arm, (ix, coef) in targets.items():
            forecasts = fm.matrix(b.ranks[:, ix]) @ coef
            for model, score in zip(models.MODELS, forecasts.T, strict=True):
                order = np.lexsort((b.codes, -score))[:20]
                y = b.gross[order]
                metrics, _ = f.dev.score_model(b, score)
                rows.append(
                    dict(
                        period=period,
                        signal=day,
                        exit=exit_day,
                        arm=arm,
                        model=model,
                        n=len(score),
                        labeled=int(np.isfinite(b.gross).sum()),
                        top20=float(np.nanmean(y) - metrics["benchmark"]),
                        observed=int(np.isfinite(y).sum()),
                        targets=" ".join(b.codes[order]),
                        **metrics,
                    )
                )
    return info, pd.concat(weights), pd.DataFrame(rows)


def main(wait: bool = False) -> None:
    sys.addaudithook(f.stage._no_network)
    pa.set_cpu_count(1)
    f.checked(PLAN, PIN)
    start = time.monotonic()
    data = History()
    selected, tuning = calibrate(data)
    print(selected, f.stage.usage(start), flush=True)
    STUDY.mkdir(exist_ok=False)
    hashes = {}

    def save(name: str, frame: pd.DataFrame) -> None:
        path = STUDY / (name + ".csv")
        frame.to_csv(path, index=False, mode="x")
        hashes[path.name] = f.raw.fingerprint(path)

    save("calibration", tuning)
    for year in YEARS:
        data.extend(year, wait)
        years = []
        for q in range(1, 4 if year == "2026" else 5):
            period = year + "Q" + str(q)
            info, weights, scores = evaluate(data, period, selected)
            save(period + "_screen", info)
            save(period + "_weights", weights)
            years.append(scores)
        save(year, pd.concat(years))
        print(year, f.stage.usage(start), flush=True)
    h.save(
        STUDY / "audit.json",
        dict(
            plan=PIN,
            code=f.raw.fingerprint(Path(__file__)),
            inputs=data.inputs,
            files=hashes,
            usage=f.stage.usage(start),
        ),
    )


if __name__ == "__main__":
    main("--wait" in sys.argv)
