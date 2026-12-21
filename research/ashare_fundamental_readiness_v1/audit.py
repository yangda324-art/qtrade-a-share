"""Read-only evidence audit. Only the listed historical documents, never mixed vendor files."""

from __future__ import annotations

import gzip
import json
from decimal import Decimal
from hashlib import sha256
from pathlib import Path

from review_evidence import first_session_after, select_financial_version

from qtrade.data.research_smc_probe import sessions

ROOT = Path(__file__).resolve().parents[2]
SAMPLE = ROOT / "research/smc_disclosure_review_v1"
# Hand-checked against the source pages, not inferred from column order.
# (publication date, announcement ID, page, operating cash, comparable opening assets, closing assets)
ANNUAL = {
    "sh.600020": (
        "2024-04-11",
        "1219566052",
        6,
        "2531580731.82",
        "49729880466.64",
        "50060670731.46",
    ),
    "sz.000006": ("2024-04-27", "1219865454", 6, "72763171.55", "26399055778.94", "25919169551.13"),
    "sz.300027": ("2024-04-30", "1219920535", 8, "82827861.86", "5275203358.15", "4042206568.72"),
}


def source(path: str, digest: str) -> dict:
    data = (ROOT / path).read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"Changed historical input: {path}")
    return json.loads(gzip.decompress(data) if path.endswith(".gz") else data)


def check_page(label: str, day: str, notice: str, page: int, *amounts: str) -> None:
    half = label == "300027-halfyear2023-original"
    allowed = {code[3:] + "-annual2023" for code in ANNUAL}
    if day > "2024-12-31" or not (half or label == "300027-correction0" or label in allowed):
        raise ValueError("Outside reviewed document set")
    folder = SAMPLE / ("followup_01" if half else "documents_01")
    extracts = SAMPLE / ("extract_halfyear_01" if half else "extract_01")
    record = json.loads((folder / f"{label}.record.json").read_bytes())
    text = json.loads((extracts / f"{label}.json").read_bytes())
    url = f"https://static.cninfo.com.cn/finalpage/{day}/{notice}.PDF"
    if record["url"] != url or text["source_url"] != url:
        raise ValueError("Unexpected source or date")
    with gzip.open(folder / f"{label}.raw.gz", "rb") as stream:
        digest = sha256()
        while block := stream.read(65536):
            digest.update(block)
    if not digest.hexdigest() == record["sha256"] == text["source_sha256"]:
        raise ValueError(f"Source digest mismatch: {label}")
    selected = [p["text"] for p in text["extracted_pages"] if p["pdf_page"] == page]
    if len(selected) != 1 or any(f"{Decimal(v):,.2f}" not in selected[0].split() for v in amounts):
        raise ValueError(f"Check reviewed cells: {label} page {page}")


def correction_check(calendar: list[str]) -> None:
    original, revised = "-146636441.55", "-149881024.24"
    check_page("300027-halfyear2023-original", "2023-08-30", "1217698647", 6, original)
    check_page("300027-correction0", "2023-10-27", "1218188709", 1, original)
    check_page("300027-correction0", "2023-10-27", "1218188709", 2, revised)
    rows = [
        dict(
            kind="financial",
            symbol="300027",
            period_end="2023-06-30",
            metric="nonrecurring_excluded",
            value_cny=value,
            publication_date=day,
            available_from_session=first_session_after(day, calendar),
        )
        for day, value in [("2023-08-30", original), ("2023-10-27", revised)]
    ]
    for day, expected in [
        ("2023-08-30", None),
        ("2023-08-31", original),
        ("2023-10-27", original),
        ("2023-10-30", revised),
    ]:
        row = select_financial_version(
            rows, "300027", "2023-06-30", "nonrecurring_excluded", day, calendar
        )
        if (row["value_cny"] if row else None) != expected:
            raise ValueError(f"Wrong vintage on {day}")


def document_coverage(panel: dict, available: dict[str, str]) -> dict[str, int]:
    """Count possible matches, not independent reports or verified full histories."""
    return {
        d: sum(c in rows and start <= d for c, start in available.items())
        for d, rows in sorted(panel.items())
    }


def audit() -> dict:
    cohort = source(
        "research/smc_expansion_v1/cohort.json",
        "612df9d9dfc83177b8e55ce0ee5d42d36d5f5bed8b6e4fd56ca5f8c678179dcc",
    )
    calendar = sessions(
        source(
            "research/short_term_reversal_v2/exchange_calendar.json",
            "87ec46ead1d272bdef510aa9117ef7a37d42eb714952fc295253edee3b576e9b",
        )
    )
    panel = source(
        "data/research/size_transfer_v1/study/snapshots.json.gz",
        "2a32ef95720fdc454c4e0a593b616b70a6b0500353354db203b0844e04484d2c",
    )
    first, extra = (set(cohort[k]) for k in ("excluded_codes", "collection_order"))
    if len(first) != 100 or len(extra) != 100 or first & extra or calendar[-1] != "2024-12-31":
        raise ValueError("Population or cutoff drift")
    # Keep the previous return study's dates; no prices or forward outcomes are needed.
    del panel["2022-12-26"]
    if len(panel) != 94 or not set(panel) <= set(calendar):
        raise ValueError("Unexpected signal schedule")
    for d, rows in panel.items():
        if not set(rows) <= first | extra or any(
            v["status"] != "ok" or v["notice"] >= d or v["effective"] > d for v in rows.values()
        ):
            raise ValueError("Invalid historical size snapshot")
    correction_check(calendar)
    examples = {}
    for c, (day, notice, page, cash, start, end) in ANNUAL.items():
        check_page(c[3:] + "-annual2023", day, notice, page, cash, start, end)
        available = first_session_after(day, calendar)
        hits = sorted(d for d, rows in panel.items() if d >= available and c in rows)
        examples[c] = dict(
            available=available,
            first_signal=hits[0],
            eligible_dates=len(hits),
            cash_ratio=str(Decimal(cash) / Decimal(start)),
            growth=str(Decimal(end) / Decimal(start) - 1),
        )
    coverage = document_coverage(panel, {c: x["available"] for c, x in examples.items()})
    june = {
        y: min(d for d in panel if d.startswith(y + "-06"))
        for y in ("2021", "2022", "2023", "2024")
    }
    return dict(
        samples_only=True,
        examples=examples,
        eligible_symbols=len(set().union(*panel.values())),
        signal_dates=len(panel),
        eligible_points=sum(map(len, panel.values())),
        sample_points=sum(coverage.values()),
        dates_with_sample=sum(v > 0 for v in coverage.values()),
        max_names=max(coverage.values()),
        june_checks={d: dict(eligible=len(panel[d]), sample=coverage[d]) for d in june.values()},
    )


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
