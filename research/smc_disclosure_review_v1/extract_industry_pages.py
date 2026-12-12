"""Read one official shared PDF offline; retain only the three audited pages."""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import resource
import sys
import time
from pathlib import Path

from pypdf import PdfReader


def main() -> None:
    base = Path(__file__).resolve().parent
    output = base / "extract_industry_01"
    if output.exists():
        raise FileExistsError(output)

    def no_network(event: str, args: tuple) -> None:
        if event in {"socket.connect", "socket.getaddrinfo", "socket.sendto"}:
            raise RuntimeError("Offline evidence extraction")

    sys.addaudithook(no_network)
    resource.setrlimit(resource.RLIMIT_CPU, (60, 60))
    start = time.monotonic()
    folder = base / "industry_snapshot_01"
    record = json.loads((folder / "csrc-2019q4.record.json").read_text())
    raw = gzip.decompress((folder / record["file"]).read_bytes())
    if hashlib.sha256(raw).hexdigest() != record["sha256"]:
        raise ValueError("Evidence hash mismatch")
    reader = PdfReader(io.BytesIO(raw))
    if len(reader.pages) > 100:
        raise ValueError("Page budget exceeded")
    selected = {}
    for number, page in enumerate(reader.pages, 1):
        text = page.extract_text(extraction_mode="layout")
        for code in ("600020", "000006", "300027"):
            if code in text.split():
                if code in selected:
                    raise ValueError(f"Ambiguous duplicate symbol: {code}")
                selected[code] = {"pdf_page": number, "text": text}
    if len(selected) != 3:
        raise ValueError("Not all sample symbols found")
    result = {"source_url": record["url"], "source_sha256": record["sha256"],
              "pages_scanned": len(reader.pages), "selected": selected,
              "seconds": round(time.monotonic() - start, 3), "network_calls": 0,
              "peak_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                                    / (1024**2 if sys.platform == "darwin" else 1024), 3)}
    output.mkdir()
    with (output / "review_pages.json").open("x") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in result.items() if k != "selected"}))
    for code, page in selected.items():
        print(code, "PDF page", page["pdf_page"], "\n", page["text"])


if __name__ == "__main__":
    main()
