"""Offline tests with synthetic announcements and signal dates."""

import gzip
import json
from hashlib import sha256
from pathlib import Path

import pytest

from research.ashare_fundamental_readiness_v1 import audit


def test_only_available_and_eligible_reports_count() -> None:
    panel = {
        "2024-04-30": {"a": {}, "b": {}},
        "2024-05-06": {"b": {}},
        "2024-05-07": {"a": {}, "b": {}},
    }
    available = {"a": "2024-05-06", "b": "2024-05-07", "c": "2024-04-29"}
    assert list(audit.document_coverage(panel, available).values()) == [0, 0, 2]


def test_cutoff_and_document_set_checked_before_io(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(audit, "SAMPLE", tmp_path)
    with pytest.raises(ValueError, match="Outside"):
        audit.check_page("300027-annual2023", "2026-01-01", "test", 1)
    with pytest.raises(ValueError, match="Outside"):
        audit.check_page("mixed-archive", "2024-06-01", "test", 1)


def test_require_original_digest_page_and_amount(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(audit, "SAMPLE", tmp_path)
    doc = tmp_path / "documents_01"
    extract = tmp_path / "extract_01"
    doc.mkdir()
    extract.mkdir()
    label = "300027-annual2023"
    url = "https://static.cninfo.com.cn/finalpage/2024-04-30/mock.PDF"
    raw = doc / f"{label}.raw.gz"
    raw.write_bytes(gzip.compress(b"example"))
    digest = sha256(b"example").hexdigest()
    (doc / f"{label}.record.json").write_text(json.dumps({"url": url, "sha256": digest}))
    (extract / f"{label}.json").write_text(
        json.dumps(
            {
                "source_url": url,
                "source_sha256": digest,
                "extracted_pages": [{"pdf_page": 8, "text": "-1,200.00 100.00"}],
            }
        )
    )
    args = (label, "2024-04-30", "mock")
    audit.check_page(*args, 8, "-1200")
    with pytest.raises(ValueError, match="cells"):
        audit.check_page(*args, 8, "1200")
    with pytest.raises(ValueError, match="cells"):
        audit.check_page(*args, 7, "-1200")
    raw.write_bytes(gzip.compress(b"replacement"))
    with pytest.raises(ValueError, match="digest"):
        audit.check_page(*args, 8, "-1200")
