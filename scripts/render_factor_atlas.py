"""Render the read-only atlas as one offline interactive heatmap and two shortlists."""

from __future__ import annotations

import argparse
import base64
import csv
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np


def pack(db: sqlite3.Connection) -> dict:
    names = [
        name
        for (name,) in db.execute("SELECT factor FROM factors WHERE eligible=1 ORDER BY factor")
    ]
    pos = {k: i for i, k in enumerate(names)}
    data = dict(names=names, matrices={}, scopes={})
    # Pack upper triangles at 1 bp of correlation; the database retains full precision.
    for year in ("2021", "2022"):
        buf = np.full((len(names) * (len(names) - 1) // 2, 2), -32768, dtype="<i2")
        for a, b, rho, magnitude in db.execute(
            "SELECT a,b,rho,mean_abs_rho FROM pairs WHERE year=?", (year,)
        ):
            i, j = pos[a], pos[b]
            if i >= j:
                raise ValueError("Invalid pair order")
            if magnitude is not None:
                buf[i * (2 * len(names) - i - 1) // 2 + j - i - 1] = (
                    round(rho * 10000),
                    round(magnitude * 10000),
                )
        data["matrices"][year] = base64.b64encode(buf.tobytes()).decode()
    for scope in ("core", "all"):
        data["scopes"][scope] = dict(
            leaves=[
                (pos[name], src, group, rep)
                for name, src, group, rep in db.execute(
                    f"SELECT factor,source,cluster,representative FROM {scope}_members ORDER BY leaf"
                )
            ],
            tree=db.execute(
                f"SELECT left_id,right_id,round(distance,6) FROM {scope}_tree ORDER BY node"
            ).fetchall(),
        )
    return data


def render(root: Path) -> None:
    template = Path(__file__).with_name("factor_atlas.html").read_text(encoding="utf-8")
    uri = (root / "atlas.sqlite").resolve().as_uri() + "?mode=ro&immutable=1"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        data = pack(db)
        for scope in ("core", "all"):
            rows = db.execute(f"""SELECT cluster,representative,source,size FROM {scope}_members
                WHERE is_rep ORDER BY cluster""")
            with (root / (scope + "_representatives.csv")).open(
                "x", encoding="utf-8-sig", newline=""
            ) as out:
                writer = csv.writer(out)
                writer.writerow(["cluster", "representative", "source", "size"])
                writer.writerows(rows)
    with (root / "atlas.html").open("x", encoding="utf-8") as out:
        out.write(template.replace("__ATLAS__", json.dumps(data, separators=(",", ":"))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    render(parser.parse_args().directory)
