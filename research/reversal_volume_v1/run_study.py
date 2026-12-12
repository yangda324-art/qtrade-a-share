"""Compare relative-volume conditions for five-session reversal on qtrade's fixed cohort."""
from __future__ import annotations

import argparse
from datetime import date
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

def build_panel(
    frames: dict[str, pd.DataFrame], events: list[dict], sessions: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Align on the actual session calendar before any shifts or rolling windows."""
    if not sessions.is_unique or not sessions.is_monotonic_increasing:
        raise ValueError("expected a sorted, unique session calendar")
    codes = sorted(frames)
    columns = ["close", "volume", "vendor_trade_status", "vendor_is_st", "observed_activity_blocked"]
    bars = pd.concat(
        {code: frames[code].set_index(pd.to_datetime(frames[code]["session_date"]))[columns]
         .reindex(sessions) for code in codes},
        axis=1,
    )
    fields = bars.swaplevel(axis=1)
    close = fields["close"].astype(float)
    volume = fields["volume"].astype(float)
    active = (
        fields["vendor_trade_status"].eq("1").fillna(False)
        & fields["observed_activity_blocked"].eq(False)
        & close.gt(0) & np.isfinite(close)
        & volume.gt(0) & np.isfinite(volume)
    )
    non_st = fields["vendor_is_st"].eq("0").fillna(False)
    close = close.where(active)
    volume = volume.where(active)
    cash = pd.DataFrame(0.0, index=sessions, columns=codes)
    shares = pd.DataFrame(1.0, index=sessions, columns=codes)
    seen = set()
    for event in events:
        code, day = event["code"], pd.Timestamp(event["ex_date"])
        if code not in codes or day not in sessions or (day, code) in seen:
            raise ValueError("unexpected corporate action identity, date or duplicate")
        seen.add((day, code))
        cash.at[day, code] = float(event["cash_per_share_before_tax"])
        shares.at[day, code] = float(event["share_multiplier"])
    growth = (close * shares + cash) / close.shift(1)
    daily_return = np.log(growth.where(growth.gt(0)))
    past_log = daily_return.where(non_st & non_st.shift(1, fill_value=False))
    past = np.expm1(past_log.rolling(5, min_periods=5).sum().to_numpy())
    future = np.expm1(daily_return.rolling(5, min_periods=5).sum().shift(-5).to_numpy())

    recent_volume = volume.rolling(5, min_periods=5).mean()
    prior_volume = volume.shift(5).rolling(20, min_periods=20).mean()
    share_change = shares.ne(1).rolling(25, min_periods=25).sum().eq(0)
    relative_volume = (recent_volume / prior_volume).where(share_change)

    label_dates = pd.Series(sessions, index=sessions).shift(-5)
    return pd.DataFrame({
        "date": np.repeat(sessions.to_numpy(), len(codes)),
        "session_number": np.repeat(np.arange(len(sessions)), len(codes)),
        "code": np.tile(codes, len(sessions)),
        "past_return": past.ravel(),
        "relative_volume": relative_volume.to_numpy().ravel(),
        "target_return": future.ravel(),
        "label_date": np.repeat(label_dates.to_numpy(), len(codes)),
    })


def match_volume(eligible: pd.DataFrame) -> pd.DataFrame:
    """Set price and volume groups using observed features before inspecting outcomes."""
    from qtrade.backtest.factors import _daily_buckets

    bands = _daily_buckets(eligible.assign(factor=-eligible["past_return"]), groups=3)
    if bands.empty:
        return pd.DataFrame(columns=["spread", "pre_signal_gap", "matched_stocks"])
    fraction = bands.groupby(["date", "bucket"])["relative_volume"].rank(pct=True, method="average")
    tails = bands.assign(side=np.select([fraction.le(1 / 3), fraction.gt(2 / 3)], ["low", "high"], default=""))
    cells = (tails[tails["side"].ne("")].groupby(["date", "bucket", "side"])
             .agg(stocks=("target_return", "size"), labels=("target_return", "count"),
                  outcome=("target_return", "mean"), past=("past_return", "mean"))
             .unstack("side"))
    columns = pd.MultiIndex.from_product([["stocks", "labels", "outcome", "past"], ["low", "high"]])
    cells = cells.reindex(columns=columns)
    balanced = cells["stocks"].ge(2).all(axis=1) & cells["stocks"].eq(cells["labels"]).all(axis=1)
    cells = cells[balanced]
    spreads = pd.DataFrame({
        "spread": cells["outcome"]["low"] - cells["outcome"]["high"],
        "pre_signal_gap": cells["past"]["low"] - cells["past"]["high"],
        "matched_stocks": cells["stocks"].sum(axis=1),
    })
    complete = spreads.groupby(level="date").size()
    spreads = spreads.loc[spreads.index.get_level_values("date").isin(complete[complete.eq(3)].index)]
    return spreads.groupby(level="date").agg({"spread": "mean", "pre_signal_gap": "mean", "matched_stocks": "sum"})


def compute_ics(eligible: pd.DataFrame) -> pd.DataFrame:
    from qtrade.backtest.factors import _daily_ics

    ranks = eligible.groupby("date")[["past_return", "relative_volume"]].rank(pct=True, ascending=False)
    scored = eligible.assign(candidate=ranks.mean(axis=1)).dropna(subset=["target_return"])
    scored = scored[scored.groupby("date")["target_return"].transform("size").ge(12)]
    _, baseline = _daily_ics(scored.assign(factor=-scored["past_return"]))
    _, candidate = _daily_ics(scored.assign(factor=scored["candidate"]))
    paired = pd.DataFrame({"baseline_ic": baseline, "candidate_ic": candidate}).dropna()
    return paired.assign(delta_ic=paired["candidate_ic"] - paired["baseline_ic"])


def summarize(daily: pd.DataFrame) -> dict:
    columns = ["spread", "pre_signal_gap", "matched_stocks", "baseline_ic", "candidate_ic", "delta_ic"]
    means = {column: float(daily[column].mean()) if daily[column].notna().any() else None
             for column in columns}
    return {"matched_days": int(daily["spread"].count()), "ic_days": int(daily["delta_ic"].count()), **means}


def study_period(panel: pd.DataFrame, start: str, end: str) -> tuple[dict, pd.DataFrame]:
    part = panel[panel["date"].between(start, end)]
    eligible = part[
        part["past_return"].lt(0) & part["relative_volume"].notna()
        & part["label_date"].notna() & part["label_date"].le(pd.Timestamp(end))
    ]
    days = part[["date", "session_number"]].drop_duplicates().set_index("date")
    daily = days.join(match_volume(eligible)).join(compute_ics(eligible))
    daily["phase"] = daily["session_number"] % 5
    last_label = eligible["label_date"].max()
    return {
        "start": start, "end": end, "calendar_days": len(days),
        "eligible_stock_days": len(eligible),
        "missing_outcomes": int(eligible["target_return"].isna().sum()),
        "last_allowed_label": last_label.strftime("%Y-%m-%d") if pd.notna(last_label) else None,
        **summarize(daily),
        "quarterly": {str(q): summarize(values) for q, values in daily.groupby(daily.index.to_period("Q"))},
        "nonoverlapping_phases": {str(p): summarize(values) for p, values in daily.groupby("phase")},
    }, daily


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    from qtrade.data.research_dataset import load_reviewed_cohort
    from qtrade.data.research_snapshot import research_sessions

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True, help="qtrade's archived short_term_reversal_v2 directory")
    parser.add_argument("--output", type=Path, required=True, help="new, empty destination to create")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists; use a new destination")
    protocol_path = Path(__file__).with_name("protocol.json")
    protocol = json.loads(protocol_path.read_bytes())
    periods = protocol["periods"]
    if periods != {"development": ["2020-01-01", "2022-12-31"],
                   "exploratory_validation": ["2023-01-01", "2024-12-31"]}:
        raise ValueError("unsupported study windows")
    archive = args.study.resolve()
    calendar = archive / "exchange_calendar.json"
    locked_summary = archive / "accounting_run_v2/summary.json"
    sessions = research_sessions(json.loads(calendar.read_bytes()), start=date(2020, 1, 1), end=date(2024, 12, 31))
    frames, events, delistings, audit = load_reviewed_cohort(archive)
    if len(frames) != 100 or audit["input_sha256"] != json.loads(locked_summary.read_bytes())["input_sha256"]:
        raise ValueError("inputs differ from the reviewed accounting baseline")
    panel = build_panel(frames, events, sessions)
    results, datasets = {}, []
    for name, (start, end) in periods.items():
        results[name], daily = study_period(panel, start, end)
        datasets.append(daily.assign(period=name))
    report = {
        "study": protocol["study"],
        "status": "exploratory",
        "reserved_test_evaluated": False,
        "inputs": {
            "securities": len(frames), "source_rows": audit["rows"], "company_actions": len(events),
            "delisted_securities_retained": len(delistings), "market_sessions": len(sessions),
            "input_sha256": audit["input_sha256"], "calendar_sha256": sha(calendar),
            "accounting_baseline_sha256": sha(locked_summary),
        },
        "protocol_sha256": sha(protocol_path), "runner_sha256": sha(Path(__file__)),
        "pandas": pd.__version__, "numpy": np.__version__,
        "periods": results,
    }
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "summary.json").open("x", encoding="utf-8") as out:
        json.dump(report, out, ensure_ascii=False, indent=2, allow_nan=False)
        out.write("\n")
    pd.concat(datasets).to_csv(args.output / "daily_metrics.csv", index_label="date", mode="x")


if __name__ == "__main__":
    with TemporaryDirectory(prefix="qtrade-volume-study-") as directory:
        tmp = Path(directory)
        (tmp / "config").mkdir()
        os.environ.update(
            QTRADE_CONFIG_DIR=str(tmp / "config"),
            QTRADE_PATHS__DATA_DIR=str(tmp / "data"),
            QTRADE_PATHS__CACHE_DIR=str(tmp / "cache"),
            QTRADE_PATHS__LOG_DIR=str(tmp / "logs"),
            QTRADE_PATHS__DB_PATH=str(tmp / "data/qtrade.sqlite"),
        )
        main()
