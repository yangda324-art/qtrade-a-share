"""Read bounded first pages of downloaded PDFs with bundled pypdf; no network."""
from __future__ import annotations

import argparse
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output must be new")
    def deny_network(event: str, args: tuple) -> None:
        if event in {"socket.connect", "socket.getaddrinfo", "socket.sendto"}:
            raise RuntimeError("Offline extraction only")
    sys.addaudithook(deny_network)
    resource.setrlimit(resource.RLIMIT_CPU, (90, 90))
    args.output.mkdir(parents=True)
    start = time.monotonic()
    documents = {}
    summary = json.loads((args.input / "summary.json").read_text())
    for record in summary["requests"]:
        if record["status"] != "downloaded_not_validated":
            continue
        raw = gzip.decompress((args.input / record["file"]).read_bytes())
        if hashlib.sha256(raw).hexdigest() != record["sha256"]:
            raise ValueError("Archive integrity failure")
        if not raw.startswith(b"%PDF-"):
            continue
        reader = PdfReader(io.BytesIO(raw))
        if len(reader.pages) > 400:
            raise ValueError("PDF page budget exceeded")
        pages = [{"pdf_page": i + 1, "text": reader.pages[i].extract_text(extraction_mode="layout")}
                 for i in range(min(16, len(reader.pages)))]
        with (args.output / f"{record['label']}.json").open("x") as stream:
            json.dump({"source_url": record["url"], "source_sha256": record["sha256"],
                       "total_pages": len(reader.pages), "extracted_pages": pages}, stream, ensure_ascii=False, indent=2)
        documents[record["label"]] = {"total_pages": len(reader.pages), "extracted": len(pages)}
        del reader, raw, pages
    result = {"documents": documents, "seconds": round(time.monotonic() - start, 3), "network_calls": 0,
              "peak_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2 if sys.platform == "darwin" else 1024), 3)}
    with (args.output / "summary.json").open("x") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
