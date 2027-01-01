"""Phase 13: offline industry rescreen, refit and paired assessment; no orders."""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from qtrade.backtest import development_screen as stats
from qtrade.backtest.ashare_timing import blocks
from qtrade.data import research_industry as industry
from qtrade.strategies import research_software_sector as sector
from scripts import rolling_study
from scripts import study_neutral_target as prev
from scripts.study_neutral_target import assess, f, fm, nt, rh

NAME = "ashare_software_sector_v1"
PLAN = f.raw.ROOT / "research" / NAME / "PLAN.md"
PIN = "42b17d76ef68f35d798a7b013ebb2315d223a28521e9aa95cab0afc071e77f73"
REFERENCE = "02e89edf34699e12e6d10d66b5666866da10b97403d15b87108a35b67695ca8d"
OUT = prev.OUT.parent / NAME
ARMS = ("market", "refit136", "sector")


class SoftwareTraining(rolling_study.History):
    """Run the same development screen on only those historical rows in I65."""

    def __init__(self, book: industry.IndustryHistory, calendar: pd.DataFrame) -> None:
        super().__init__()
        self.book = book
        self.sections = []
        self.coverage = []
        self.n_train = len(self.clock)
        if (
            self.n_train != 93
            or len(self.names) != 677
            or len(self.fixed) != 136
            or self.clock.signal.min() < "2022"
            or self.clock.exit.max() >= "2024"
            or not (self.clock.signal < self.clock.exit).all()
            or calendar.signal.min() < "2024"
            or not (calendar.exit.str[:4] == calendar.signal.str[:4]).all()
        ):
            raise ValueError("Changed split")
        # History.update checks the NEXT exit quarter when closing the final prefix.
        # Only its date is appended; read() never permits access beyond development.
        self.clock = pd.concat(
            [self.clock, calendar[["signal", "exit"]].head(1)], ignore_index=True
        )

    def read(self, i: int) -> f.dev.Section:
        if not 0 <= i < self.n_train or i != len(self.sections):
            raise ValueError("Out of order or beyond training dates")
        part = super().read(i)
        ix, record = self.book.select(self.clock.signal.iloc[i], part.codes, industry.SOFTWARE)
        codes = part.codes[ix]
        size = sector.size_controls(part.control[ix, -2:])
        frame = pd.DataFrame(size, columns=["total", "float"]).assign(code=codes)
        block = f.dev.Section(
            codes, sector.local_ranks(part.ranks[ix]), stats.controls(frame), part.gross[ix]
        )
        self.sections.append(block)
        self.coverage.append(
            dict(**record, exit=self.clock.exit.iloc[i], labels=int(np.isfinite(block.gross).sum()))
        )
        return block


def train(out: Path, book: industry.IndustryHistory, dates: pd.DataFrame) -> tuple:
    data = SoftwareTraining(book, dates)
    info, chosen = data.screen(np.arange(data.n_train), data.outer)
    if len(data.sections) != data.n_train or not chosen.index.is_unique:
        raise ValueError("Incomplete training")
    info.to_csv(out / "screen.csv", mode="x", index=False)
    models = {}
    coefficients = []
    errors = {}
    for name, names in zip(ARMS[1:], (data.fixed.index, chosen.index), strict=True):
        ix = data.names.get_indexer(names)
        if (ix < 0).any() or not len(ix):
            raise ValueError("Unrecognized factor set")
        gram = np.zeros((len(ix) + 1, len(ix) + 1))
        for block, record in zip(data.sections, data.coverage, strict=True):
            ranks = block.ranks[:, ix]
            keep = ranks.any(axis=1)
            z = nt.design(block.codes[keep], sector.size_controls(block.control[keep, -2:]))
            gram += nt.moments(fm.matrix(ranks[keep]), z, block.gross[keep]) / data.n_train
            record[name] = int(keep.sum())
            record[name + "_labels"] = int(np.isfinite(block.gross[keep]).sum())
        w, errors[name] = sector.ridge(gram)
        models[name] = (ix, w)
        coefficients.append(pd.DataFrame(dict(model=name, factor=names, index=ix, weight=w)))
    pd.concat(coefficients).to_csv(out / "weights.csv", index=False, mode="x", float_format="%.17g")
    pd.DataFrame(data.coverage).to_csv(out / "train_dates.csv", index=False, mode="x")
    fit = dict(
        plan=PIN,
        archive=f.raw.PIN,
        training_dates=data.n_train,
        last_exit=data.coverage[-1]["exit"],
        penalty=nt.PENALTIES["ridge"][1],
        decisions=info.decision.value_counts().to_dict(),
        shared=len(chosen.index.intersection(data.fixed.index)),
        kkt=errors,
        weights=f.raw.fingerprint(out / "weights.csv"),
        screen=f.raw.fingerprint(out / "screen.csv"),
    )
    rh.save(out / "fit.json", fit)
    print("Training sealed:", fit["decisions"], "shared", fit["shared"], flush=True)
    return models


def reference() -> dict:
    f.checked(prev.PLAN, prev.PIN)
    audit = json.loads(f.checked(prev.OUT / "audit.json", REFERENCE).read_text())
    lock = json.loads(f.checked(prev.OUT / "lock.json", audit["lock"]).read_text())
    if lock["plan"] != prev.PIN or lock["columns"].count("new_ridge") != 1:
        raise ValueError("Missing Phase 9 target model")
    return lock


def paired_scores(ranks: np.ndarray, market: np.ndarray, models: dict) -> tuple:
    # Support is determined before reading a single evaluation return.
    keep = np.isfinite(market)
    for ix, _ in models.values():
        keep &= ranks[:, ix].any(axis=1)
    local = sector.local_ranks(ranks[keep])
    scores = [market[keep]]
    for arm in ARMS[1:]:
        ix, w = models[arm]
        scores.append(fm.matrix(local[:, ix]) @ w)
    return keep, np.column_stack(scores)


def seal(out: Path, book: industry.IndustryHistory, dates: pd.DataFrame, models: dict) -> str:
    old = reference()
    col = old["columns"].index("new_ridge")
    folder = out / "predictions"
    folder.mkdir()
    stamps = {}
    for day in dates.signal:
        src = old["signals"][day]
        name = day + ".npz"
        with np.load(
            f.checked(prev.OUT / "predictions" / name, src["file"]), allow_pickle=False
        ) as frozen:
            codes = frozen["codes"]
            ix, record = book.select(day, codes, industry.SOFTWARE)
            market = frozen["scores"][ix, col]
            size = frozen["size"][ix]
        with np.load(f.checked(prev.p.PANEL / name, src["source"]), allow_pickle=False) as panel:
            if not np.array_equal(codes, panel["codes"]) or not np.array_equal(
                size, panel["size"][ix]
            ):
                raise ValueError("Phase 9 roster or size mismatch")
            keep, scores = paired_scores(panel["ranks"][ix], market, models)
        ix = ix[keep]
        codes = codes[ix]
        heads = [codes[nt.membership(codes, s)].tolist() for s in scores.T]
        if any(len(h) != 20 for h in heads):
            raise ValueError("No distinct ordering")
        path = folder / name
        with path.open("xb") as stream:
            np.savez_compressed(
                stream, codes=codes, scores=scores, rows=ix, size=sector.size_controls(size[keep])
            )
        stamps[day] = dict(
            source=src["source"], file=f.raw.fingerprint(path), heads=heads, roster=record
        )
    return rh.save(
        out / "lock.json",
        dict(
            plan=PIN,
            fit=f.raw.fingerprint(out / "fit.json"),
            reference=REFERENCE,
            columns=ARMS,
            signals=stamps,
        ),
    )


def evaluate(out: Path, digest: str, dates: pd.DataFrame) -> tuple:
    locked = json.loads(f.checked(out / "lock.json", digest).read_text())
    if locked["plan"] != PIN or locked["columns"] != list(ARMS):
        raise ValueError("Score lock changed")
    rows = []
    for t in dates.itertuples(index=False):
        meta = locked["signals"][t.signal]
        name = t.signal + ".npz"
        with np.load(
            f.checked(out / "predictions" / name, meta["file"]), allow_pickle=False
        ) as data:
            codes, scores, ix = data["codes"], data["scores"], data["rows"]
            z = nt.design(codes, data["size"])
        heads = [nt.membership(codes, score) for score in scores.T]
        if [codes[h].tolist() for h in heads] != meta["heads"]:
            raise ValueError("Top 20 changed")
        with np.load(f.checked(prev.p.PANEL / name, meta["source"]), allow_pickle=False) as labels:
            if not np.array_equal(codes, labels["codes"][ix]):
                raise ValueError("Misaligned returns")
            gross = labels["gross"][ix]
        e, _ = nt.targets(z, gross)
        for arm, head, score in zip(ARMS, heads, scores.T, strict=True):
            entry = {**t._asdict(), **meta["roster"]}
            rows.append(
                dict(
                    **entry,
                    model=arm,
                    n=len(codes),
                    labels=int(np.isfinite(e).sum()),
                    overlap=len(set(heads[0]) & set(head)),
                    industry_mean=np.nanmean(gross),
                    top20_vs_industry=np.nanmean(gross[head]) - np.nanmean(gross),
                    **assess.measure(score, head, z, gross, e),
                )
            )
    daily = pd.DataFrame(rows)
    daily.to_csv(out / "daily.csv", index=False, mode="x")
    return summarize(out, daily)


def summarize(out: Path, daily: pd.DataFrame) -> tuple:
    tables = []
    verdicts = {}
    for arm in ARMS[1:]:
        versions = daily.model.map({ARMS[0]: "old", arm: "new"})
        pair = daily.assign(version=versions).dropna(subset=["version"])
        table, verdicts[arm] = assess.assess(pair)
        if tables:
            table = table[table.version == "new"].copy()
        table["model"] = table.pop("version").map({"old": ARMS[0], "new": arm})
        tables.append(table)
    summary = pd.concat(tables, ignore_index=True)
    summary.to_csv(out / "summary.csv", index=False, mode="x")
    ic = daily.pivot(index="signal", columns="model", values="ic").loc["2025":]
    delta = (ic.sector - ic.market).to_numpy()
    years = ic.index.str[:4].to_numpy()
    replication = {
        k: np.quantile(delta[blocks(years, k)].mean(axis=1), [0.025, 0.975]).tolist()
        for k in (4, 8)
    }
    return verdicts["sector"], replication


def calendar() -> pd.DataFrame:
    audit = json.loads(f.checked(prev.OUT / "audit.json", REFERENCE).read_text())
    path = f.checked(prev.OUT / "daily.csv", audit["files"]["daily.csv"])
    days = pd.read_csv(path, usecols=["signal", "entry", "exit", "scheduled", "cohort"])
    dates = days.drop_duplicates().sort_values("signal").reset_index(drop=True)
    if (
        len(dates) != 120
        or not dates.signal.is_unique
        or not ((dates.signal < dates.entry) & (dates.entry < dates.exit)).all()
    ):
        raise ValueError("Unexpected evaluation calendar")
    return dates


def study(out: Path) -> None:
    started = time.monotonic()
    f.checked(PLAN, PIN)
    f.checked(f.raw.ARCHIVE, f.raw.PIN)
    book = industry.IndustryHistory(industry.monthly_industries(f.raw.ARCHIVE))
    dates = calendar()
    models = train(out, book, dates)
    digest = seal(out, book, dates, models)
    print("Locked", len(dates), "dates", digest, flush=True)
    result, replication = evaluate(out, digest, dates)
    implementation = {
        str(path.relative_to(f.raw.ROOT)): f.raw.fingerprint(path)
        for path in (
            Path(m.__file__).resolve()
            for m in (industry, sector, rolling_study, prev, stats, assess, nt, fm)
        )
    }
    implementation[str(Path(__file__).resolve().relative_to(f.raw.ROOT))] = f.raw.fingerprint(
        Path(__file__)
    )
    audit = dict(
        plan=PIN,
        lock=digest,
        result=result,
        replication_delta_ci=replication,
        implementation=implementation,
        files={p.name: f.raw.fingerprint(p) for p in out.glob("*.csv")},
        usage=f.stage.usage(started),
    )
    rh.save(out / "audit.json", audit)
    print(result, audit["usage"], flush=True)


if __name__ == "__main__":
    prev.prior.run.limits()
    if OUT.exists():
        raise FileExistsError(OUT)
    with tempfile.TemporaryDirectory(dir=OUT.parent, prefix=NAME + "_") as tmp:
        folder = Path(tmp) / "study"
        folder.mkdir()
        study(folder)
        folder.rename(OUT)
