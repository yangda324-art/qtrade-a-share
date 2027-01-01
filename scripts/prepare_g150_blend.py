"""Point-in-time liquid stock sleeves for the offline G150 blend study."""

from __future__ import annotations

import json
from unittest.mock import patch

import numpy as np

NAMES = ("lowvol", "dividend", "momentum")


def select(
    codes: np.ndarray,
    bars: np.ndarray,
    cash: np.ndarray,
    multiplier: np.ndarray,
    exclude: list[str],
    modes: tuple[str, ...],
) -> dict:
    """Inputs are already cut at the close. Only the 240 known return days follow the first price."""
    if (
        bars.shape[:2] != (len(codes), 241)
        or cash.shape != multiplier.shape
        or cash.shape != (len(codes), 240)
        or len(set(codes)) != len(codes)
    ):
        raise ValueError("Invalid cross section")
    avg = bars[:, 1:, 6] / bars[:, 1:, 5]
    valid = ~((avg < bars[:, 1:, 2] - 0.011) | (avg > bars[:, 1:, 1] + 0.011)).any(axis=1)
    available = np.flatnonzero(valid & ~np.isin(codes, exclude))
    amount = bars[available, -20:, 6].mean(axis=1)
    ids = available[np.lexsort((codes[available], -amount))[: len(available) // 5]]
    if len(ids) < 20:
        raise ValueError("Insufficient liquid candidates")
    close = bars[ids, :, 3]
    mult = multiplier[ids]
    gross = (close[:, 1:] * mult + cash[ids]) / close[:, :-1]
    if not np.isfinite(gross).all() or (gross <= 0).any() or (mult <= 0).any():
        raise ValueError("Invalid corporate action or close")
    result = {}
    for name in modes:
        if name == "lowvol":
            score = -gross[:, -60:].std(axis=1, ddof=1)
        elif name == "dividend":
            split = np.cumprod(mult[:, ::-1], axis=1)[:, ::-1]
            score = (cash[ids] / split).sum(axis=1) / close[:, -1]
        elif name == "momentum":
            score = gross[:, -120:-20].prod(axis=1) - 1
        else:
            raise ValueError(name)
        if not np.isfinite(score).all():
            raise ValueError("Invalid ranking")
        pick = ids[np.lexsort((codes[ids], -score))[:20]]
        result[name] = codes[pick].tolist()
    return result


def plans(old, ytd, reference: dict, modes: tuple[str, ...]) -> dict:
    from scripts import prepare_g150_continuous as feed

    stage = feed.transfer.p.f.stage
    result = {name: {} for name in modes}
    for d, names in reference.items():
        if not names:
            if d != max(reference):
                raise ValueError("Unexpected runoff")
            for key in result:
                result[key][d] = []
            continue
        panel = old if d < "2026" else ytd
        i = panel.dates.index(d)
        ids = stage.candidates(panel, i)[0]
        rosters = select(
            np.array(panel.codes)[ids],
            panel.bars[ids, i - 240 : i + 1],
            panel.cash[ids, i - 239 : i + 1],
            panel.multiplier[ids, i - 239 : i + 1],
            names,
            modes,
        )
        for key in result:
            result[key][d] = rosters[key]
    return result


def references(validation: bool) -> tuple:
    from scripts import report_g150_capital as capital

    funds = capital.trial
    check = funds.checked
    folder = funds.OUT / ("validation" if validation else "development")
    ref = capital.TEST if validation else capital.DEV
    meta = json.loads(check(folder / "receipt.json", ref).read_text())
    lock = json.loads(check(folder / "lock.json", meta["lock"]).read_text())
    check(funds.PLAN, lock["rules"]["plan"])
    accounts = {}
    for key, amount in (("g150", 1_000_000), ("half", 500_000)):
        sub = folder / str(amount)
        files = meta["accounts"][str(amount)]
        start, book, stats = [
            json.loads(check(sub / (k + ".json"), files[k]).read_text())
            for k in ("start", "ledger", "summary")
        ]
        if (
            start != {"window": 2, "lock": meta["lock"]}
            or book["schedule"] != lock["targets"]
            or book["weights"] != funds.study.equal_weights(lock["targets"])
            or book["marks"][0]["cash"] != amount
        ):
            raise ValueError("Unverified Phase 28 reference")
        accounts[key] = (book, stats)
    return accounts, lock["targets"], ref


def inputs(validation: bool, reference: dict, modes: tuple[str, ...]) -> tuple:
    from scripts import prepare_g150_continuous as feed

    if validation:
        (key,) = modes

        def choose(old, ytd, dates):
            if dates != list(reference):
                raise ValueError("Changed validation dates")
            return plans(old, ytd, reference, modes)[key]

        # The existing loader slices the joined panel to its callback's roster.
        # Scope this substitution to the isolated worker; keep archived scripts intact.
        with patch.object(feed, "validation_plan", new=choose):
            panel, events, days, plan = feed.validation_inputs()
        targets = {key: plan}
    else:
        panel = feed.early.load(secondary=True)[0]
        events = feed.dev_events()
        days = [d for d in panel.dates if d >= "2020"]
        if feed.schedule(days, "2020-01-02") != list(reference):
            raise ValueError("Changed development dates")
        targets = plans(panel, None, reference, modes)
    return panel, events, days, targets
