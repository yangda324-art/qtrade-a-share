"""Render only inspected financial-summary and correction pages, one at a time."""
from __future__ import annotations

import gzip
import json
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RENDERER = Path.home() / ".cache/codex-runtimes/codex-primary-runtime/dependencies/bin/override/pdftoppm"


def main() -> None:
    output = ROOT / "visual_01"
    output.mkdir()
    pages = {"600020-annual2023": [6], "000006-annual2023": [6], "300027-annual2023": [8],
             "600020-annual2024": [6], "000006-annual2024": [6], "300027-annual2024": [8],
             "300027-correction0": [1, 2]}
    for label, selected in pages.items():
        raw = gzip.decompress((ROOT / "documents_01" / f"{label}.raw.gz").read_bytes())
        with tempfile.TemporaryDirectory(prefix="qtrade-disclosure-pdf-") as temp:
            pdf = Path(temp) / "source.pdf"
            pdf.write_bytes(raw)
            for page in selected:
                subprocess.run([str(RENDERER), "-f", str(page), "-l", str(page), "-singlefile", "-r", "100", "-png",
                                str(pdf), str(output / f"{label}-p{page}")], check=True, timeout=30, capture_output=True)
    with (output / "pages.json").open("x") as stream:
        json.dump(pages, stream, indent=2)
    print(f"Rendered {sum(map(len, pages.values()))} selected pages")


if __name__ == "__main__":
    main()
