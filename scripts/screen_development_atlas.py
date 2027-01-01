"""Phase 2: development-only cluster, conditional prediction and shortlist audit."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from qtrade.backtest import development_screen as stats
from scripts import build_development_ranks as src


def inputs() -> tuple:
    panel = src.PANEL
    src.atlas.checked(src.PLAN, src.PIN)
    audit = json.loads((src.RANKS / "audit.json").read_text())
    hashes = json.loads((panel / "manifest.json").read_text())["outputs"]
    for name in ("train_features.parquet", "train_outcomes.parquet", "folds.json"):
        if src.raw.fingerprint(panel / name) != hashes[name]:
            raise ValueError("Changed Phase 1 file " + name)
    if audit["plan"] != src.PIN or audit["archive"] != src.raw.PIN:
        raise ValueError("Changed rank inputs")
    names = pd.read_csv(src.RANKS / "catalog.csv").factor.tolist()
    catalog = src.atlas.manifest(names, src.atlas.catalog()).rename_axis("factor").reset_index()
    dates = sorted(audit["files"])
    if len(dates) != 93 or dates[0] != "2022-01-04" or dates[-1] != src.LAST:
        raise ValueError("Unexpected signal clock")
    folds = [
        (
            np.array([dates.index(d) for d in f["train"]]),
            np.array([dates.index(d) for d in f["validation"]]),
        )
        for f in json.loads((panel / "folds.json").read_text())["folds"]
    ]
    if [(len(t), len(v)) for t, v in folds] != [(45, 7), (56, 7), (68, 9), (81, 8)]:
        raise ValueError("Changed purged folds")
    return audit, dates, catalog, folds


def read_ranks(day: str, audit: dict) -> tuple:
    path = src.RANKS / (day + ".npz")
    if src.raw.fingerprint(path) != audit["files"][day]:
        raise ValueError("Rank archive changed")
    with np.load(path, allow_pickle=False) as f:
        return f["codes"], f["ranks"]


def cluster(audit: dict, dates: list, train: np.ndarray) -> tuple:
    """Finalize groups before opening the outcomes table."""
    sim = np.zeros((677, 677))
    quality = []
    for i in train:
        _, ranks = read_ranks(dates[i], audit)
        x, coverage = stats.exposures(ranks)
        corr = x.T @ x
        good = np.diag(corr) > 0.99
        quality.append((coverage >= 0.95) & good)
        sim += abs(corr)
    sim = np.clip(sim / len(train), 0.0, 1.0)
    np.fill_diagonal(sim, 1.0)
    valid = np.mean(quality, axis=0)
    return sim, valid, *stats.groups(sim, valid >= 0.90)


def moments(audit: dict, dates: list, folds: list, left: np.ndarray, right: np.ndarray) -> dict:
    xfile = pq.ParquetFile(src.PANEL / "train_features.parquet")
    yfile = pq.ParquetFile(src.PANEL / "train_outcomes.parquet")
    previous = {}
    previous_codes = np.array([], dtype=str)
    result = {
        k: [] for k in ("coverage", "raw", "ind", "good", "rho", "high", "low", "top", "bottom")
    }
    count = labeled = 0
    exits = []
    for i, d in enumerate(dates):
        codes, ranks = read_ranks(d, audit)
        x = xfile.read_row_group(
            i, columns=["code", "signal", "total", "float"], use_threads=False
        ).to_pandas()
        y = yfile.read_row_group(
            i, columns=["code", "signal", "exit", "gross_return"], use_threads=False
        ).to_pandas()
        if (
            not x.code.is_unique
            or not np.array_equal(codes, x.code)
            or not x.code.equals(y.code)
            or not (x.signal == d).all()
            or not (y.signal == d).all()
            or y.exit.nunique() != 1
            or not d < y.exit.iat[0] < "2024"
        ):
            raise ValueError("Unaligned feature/target on " + d)
        exits.append(y.exit.iat[0])
        gross = y.gross_return.to_numpy(dtype=float)
        ok = np.isfinite(gross)
        count += len(x)
        labeled += int(ok.sum())
        scaled, cov = stats.exposures(ranks)
        raw, ind, z = stats.scores(scaled, stats.controls(x), gross)
        result["coverage"].append(cov)
        result["raw"].append(raw)
        result["ind"].append(ind)
        corr = z.T @ z
        result["good"].append((np.diag(corr) > 0.99) & (cov >= 0.95))
        result["rho"].append(corr[left, right])
        _, new, prior = np.intersect1d(
            codes, previous_codes, assume_unique=True, return_indices=True
        )
        for high, name, turn in ((True, "high", "top"), (False, "low", "bottom")):
            w = stats.tails(ranks, high)
            denom = w[ok].sum(axis=0, dtype=float)
            result[name].append(
                np.divide(
                    np.nan_to_num(gross) @ w,
                    denom,
                    where=denom > 0,
                    out=np.full_like(denom, np.nan),
                )
            )
            if i:
                old = previous[name]
                result[turn].append(1 - np.minimum(w[new], old[prior]).sum(axis=0, dtype=float))
            else:
                result[turn].append(np.full(len(cov), np.nan))
            previous[name] = w
        previous_codes = codes
        if (i + 1) % 20 == 0:
            print("Scored", i + 1, d, flush=True)
    for train, test in folds:
        if max(exits[j] for j in train) >= dates[min(test)] or any(
            (int(exits[j][5:7]) - 1) // 3 != (int(dates[j][5:7]) - 1) // 3
            or exits[j][:4] != "2023"
            or dates[j][:4] != "2023"
            for j in test
        ):
            raise ValueError("Fold leakage")
    if (count, labeled) != (374316, 373521):
        raise ValueError("Changed sample")
    return {k: np.asarray(v) for k, v in result.items()}


def directions(values: np.ndarray, train: np.ndarray) -> np.ndarray:
    return np.where(values[train].mean(axis=0) < 0, -1, 1)


def evaluate(m: dict, catalog: pd.DataFrame, folds: list, cluster_data: tuple) -> tuple:
    sim, quality, group, left, right = cluster_data
    train = folds[0][0]
    test = np.concatenate([val for _, val in folds])
    names = catalog.factor.to_numpy()
    orient = directions(m["ind"], train)
    single = m["ind"] * orient
    info = stats.diagnostics(single, folds)
    # Each pair is assessed in BOTH directions, regardless of which single wins.
    a, b = np.r_[left, right], np.r_[right, left]
    r = np.tile(m["rho"], (1, 2))
    ia, ib = m["ind"][:, a], m["ind"][:, b]
    defined = (1 - r * r > 1e-6) & m["good"][:, a] & m["good"][:, b]
    inc = np.where(defined, stats.partial(ia, ib, r), 0.0)
    inc_sign = directions(inc, train)
    inc *= inc_sign
    joint = stats.combine(ia, ib, r, folds)
    extra = stats.diagnostics(inc, folds)
    mask = group != 0
    family = np.column_stack((single[:, mask], inc))
    p = stats.adjusted_p(family, folds)
    info["p_max"] = np.nan
    info.loc[mask, "p_max"] = p[: mask.sum()]
    info = pd.concat([catalog, info], axis=1)
    info["group"] = group
    info["quality_rate"] = quality
    info["coverage"] = m["coverage"][train].mean(axis=0)
    info["coverage_oof"] = m["coverage"][test].mean(axis=0)
    info["valid_oof"] = m["good"][test].mean(axis=0)
    info["direction"] = orient
    info["raw_ic_train"] = m["raw"][train].mean(axis=0)
    info["ind_ic_train"] = m["ind"][train].mean(axis=0)
    info["raw_ic_oof"] = m["raw"][test].mean(axis=0)
    info["ind_ic_oof"] = m["ind"][test].mean(axis=0)
    info["spread"] = pd.DataFrame((m["high"] - m["low"])[test]).mean().to_numpy() * orient
    info["turnover_proxy"] = np.where(orient == 1, m["top"], m["bottom"])[test].mean(axis=0)
    extra["candidate"] = names[a]
    extra["given"] = names[b]
    extra["same_group"] = group[a] == group[b]
    extra["similarity"] = sim[a, b]
    extra["direction"] = inc_sign
    extra["valid_oof"] = defined[test].mean(axis=0)
    extra["p_max"] = p[mask.sum() :]
    extra["candidate_ic"] = info.ic.to_numpy()[a]
    extra["given_ic"] = info.ic.to_numpy()[b]
    extra["joint_ic"] = joint[test].mean(axis=0)
    extra["gain"] = extra.joint_ic - extra.given_ic
    extra["increment"] = (
        (extra.valid_oof >= 0.90)
        & (extra.ic >= 0.01)
        & (extra.positive_quarters >= 3)
        & (extra.gain >= 0.002)
    )
    decide(info, extra)
    return info, extra, single


def decide(info: pd.DataFrame, extra: pd.DataFrame) -> None:
    checks = {
        "quality": info.group > 0,
        "coverage": info.valid_oof >= 0.90,
        "ic": info.ic >= 0.02,
        "quarters": info.positive_quarters >= 3,
        "cohorts": info.positive_cohorts >= 3,
        "spread": info.spread > 0,
    }
    info["watch"] = pd.DataFrame(checks).all(axis=1)
    info["formal"] = info.watch & (info.p_max <= 0.1)
    checks["multiple_testing"] = info.p_max <= 0.10
    info["failed_checks"] = [
        ",".join(k for k, passed in checks.items() if not passed.at[i]) for i in info.index
    ]
    info["decision"] = np.where(info.group > 0, "below_screen", "quality")
    info["blocked_by"] = ""
    kept = set()
    for row in (
        info[info.watch]
        .sort_values(["formal", "ic", "coverage", "factor"], ascending=[False, False, False, True])
        .itertuples()
    ):
        peers = extra[(extra.candidate == row.factor) & extra.given.isin(kept)]
        conflict = peers[~peers.increment | (row.formal & (peers.p_max > 0.10))]
        if not conflict.empty:
            info.at[row.Index, "decision"] = "substitute"
            info.at[row.Index, "blocked_by"] = ",".join(sorted(conflict.given))
            info.at[row.Index, "failed_checks"] = (
                info.at[row.Index, "failed_checks"] + ",increment"
            ).strip(",")
        else:
            info.at[row.Index, "decision"] = "candidate" if row.formal else "watch"
            kept.add(row.factor)


def run(out: Path) -> None:
    started = time.monotonic()
    audit, dates, catalog, folds = inputs()
    clusters = cluster(audit, dates, folds[0][0])
    print("groups", max(clusters[2]), "pairs", len(clusters[3]), flush=True)
    m = moments(audit, dates, folds, *clusters[3:])
    info, extra, single = evaluate(m, catalog, folds, clusters)
    out.mkdir(parents=True, exist_ok=False)
    info = info.sort_values("ic", ascending=False)
    summary = info[
        [
            "factor",
            "source",
            "group",
            "direction",
            "ind_ic_train",
            "ic",
            "positive_quarters",
            "positive_cohorts",
            "spread",
            "turnover_proxy",
            "p_max",
            "decision",
            "blocked_by",
            "failed_checks",
        ]
    ].copy()
    summary["decision"] = summary.decision.map(
        dict(
            candidate="正式候选",
            watch="研究观察",
            substitute="相关替代项",
            quality="数据质量未通过",
            below_screen="观察线未通过",
        )
    )
    reasons = dict(
        quality="训练质量",
        coverage="验证有效率",
        ic="独立IC",
        quarters="季度稳定性",
        cohorts="错位稳定性",
        spread="头尾差",
        multiple_testing="多重校正",
        increment="组内增量",
    )
    summary["failed_checks"] = summary.failed_checks.map(
        lambda s: "、".join(reasons[w] for w in s.split(",") if w)
    )
    summary.columns = [
        "因子",
        "来源",
        "组号",
        "方向",
        "训练独立IC（原始方向）",
        "折外独立IC（定向）",
        "正季度数",
        "正子序列数",
        "20日头尾毛收益差（小数）",
        "5日头部更替（小数）",
        "校正p值",
        "结论",
        "已保留的相关代表",
        "未过项",
    ]
    summary.to_csv(
        out / "decisions.csv", index=False, encoding="utf-8-sig", mode="x", float_format="%.8g"
    )
    for name, frame in (
        ("screen", info),
        ("pairs", extra),
        ("shortlist", info[info.decision.isin(["candidate", "watch"])]),
    ):
        frame.to_csv(out / (name + ".csv"), mode="x", index=False, float_format="%.10g")
    np.savez(
        out / "moments.npz",
        dates=np.array(dates),
        names=catalog.factor.to_numpy(str),
        similarity=clusters[0],
        directed=single,
        **m,
    )
    meta = dict(
        usage=src.stage.usage(started),
        plan=src.PIN,
        panel={
            k: src.raw.fingerprint(src.PANEL / k)
            for k in ("train_features.parquet", "train_outcomes.parquet", "folds.json")
        },
        implementation={
            str(p.relative_to(src.raw.ROOT)): src.raw.fingerprint(p)
            for p in map(Path, [__file__, src.__file__, stats.__file__])
        },
        rank_audit=src.raw.fingerprint(src.RANKS / "audit.json"),
        counts=info.decision.value_counts().to_dict(),
    )
    with (out / "audit.json").open("x") as f:
        json.dump(meta, f, indent=2)
    print(meta)


if __name__ == "__main__":
    sys.addaudithook(src.stage._no_network)
    run(src.OUT / "screen")
