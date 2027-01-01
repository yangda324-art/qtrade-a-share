"""Point-in-time industry membership from a local monthly archive."""

from __future__ import annotations

import tarfile
from bisect import bisect_left
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

SOFTWARE = "I65软件和信息技术服务业"


def monthly_industries(archive: Path) -> pd.DataFrame:
    with tarfile.open(archive, "r:") as source:
        member = source.extractfile("raw/industry_snapshots/industry_monthly.parquet")
        if member is None:
            raise ValueError("Missing monthly industry archive")
        with member:
            table = (
                pq.ParquetFile(pa.BufferReader(member.read()))
                .read(
                    columns=[
                        "snapshot_date",
                        "updateDate",
                        "industryClassification",
                        "industry",
                        "code",
                    ],
                    use_threads=False,
                )
                .to_pandas()
            )
    return table.loc[table.snapshot_date >= "2021-12-01"]


class IndustryHistory:
    """Use a single prior snapshot, never the last *matching* record for each symbol."""

    def __init__(self, frame: pd.DataFrame) -> None:
        if (
            frame.empty
            or frame[["snapshot_date", "updateDate", "code", "industryClassification"]]
            .isna()
            .any()
            .any()
            or frame.duplicated(["snapshot_date", "code"]).any()
            or not frame.industryClassification.eq("证监会行业分类").all()
            or (pd.to_datetime(frame.updateDate, errors="coerce").isna()).any()
            or (pd.to_datetime(frame.updateDate) > pd.to_datetime(frame.snapshot_date)).any()
        ):
            raise ValueError("Invalid, duplicated or forward-dated industry snapshot")
        self.snapshots = {
            d: block.set_index("code").industry for d, block in frame.groupby("snapshot_date")
        }
        self.dates = sorted(self.snapshots)
        if [d[:7] for d in self.dates] != pd.period_range(
            self.dates[0], self.dates[-1], freq="M"
        ).astype(str).tolist():
            raise ValueError("Discontinuous monthly snapshots")

    def select(self, day: str, codes: np.ndarray, industry: str) -> tuple[np.ndarray, dict]:
        i = bisect_left(self.dates, day) - 1
        if i < 0 or len(set(codes)) != len(codes) or not industry:
            raise ValueError("Need a prior snapshot and unique codes")
        snapshot = self.dates[i]
        age = (date.fromisoformat(day) - date.fromisoformat(snapshot)).days
        if not 1 <= age <= 45:
            raise ValueError("Stale or future snapshot")
        labels = self.snapshots[snapshot].reindex(codes).fillna("")
        idx = np.flatnonzero(labels.eq(industry).to_numpy())
        return idx, dict(
            signal=day,
            snapshot=snapshot,
            age=age,
            universe=len(codes),
            unknown=int(labels.eq("").sum()),
            members=len(idx),
        )
