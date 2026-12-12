"""Bounded anonymous BaoStock adapter for offline ETF minute research."""

from __future__ import annotations

import contextlib
import json
import re
import resource
import socket
import subprocess
import sys
import tempfile
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from qtrade.data.research_baostock import MAX_BYTES, check_sdk
from qtrade.data.research_etf_minutes import FIELDS

QUERY_TIMEOUT = 35
MAX_ROWS = 3300


def query_minutes(sdk: Path, *, code: str, start: str, end: str) -> bytes:
    """Fetch one fixed-size slice; do not reuse a possibly broken socket."""
    if re.fullmatch(r"(?:sh|sz)\.[0-9]{6}", code) is None or not (
        0 <= (date.fromisoformat(end) - date.fromisoformat(start)).days <= 92
    ):
        raise ValueError("invalid ETF code or minute request window")
    check_sdk(sdk)
    cmd = [sys.executable, "-u", str(Path(__file__).resolve()), str(sdk.resolve()), code, start, end]
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        try:
            result = subprocess.run(cmd, stdout=out, stderr=err, timeout=QUERY_TIMEOUT, check=False)
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError(f"BaoStock exceeded {QUERY_TIMEOUT}s") from exc
        if result.returncode:
            err.seek(0)
            detail = err.read(2000).decode(errors="replace").strip().splitlines()
            raise ValueError(detail[-1] if detail else f"SDK worker exited {result.returncode}")
        out.seek(0)
        data = out.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            raise ValueError("minute response over byte budget")
    return data


def _fetch(sdk: Path, code: str, start: str, end: str) -> dict[str, Any]:
    resource.setrlimit(resource.RLIMIT_FSIZE, (MAX_BYTES, MAX_BYTES))
    check_sdk(sdk)
    sys.path.insert(0, str(sdk))
    socket.setdefaulttimeout(10)
    import baostock as bs
    from baostock.common import context

    try:
        login = bs.login()
        if login.error_code != "0":
            raise ValueError(f"BaoStock login {login.error_code}: {login.error_msg}")
        response = bs.query_history_k_data_plus(
            code, ",".join(FIELDS), start_date=start, end_date=end, frequency="5", adjustflag="3",
        )
        rows = []
        while response.error_code == "0" and response.next():
            rows.append(response.get_row_data())
            if len(rows) > MAX_ROWS:
                raise ValueError("minute response over row budget")
        if response.error_code != "0":
            raise ValueError(f"BaoStock query {response.error_code}: {response.error_msg}")
        identity = (response.code, response.start_date, response.end_date, response.frequency,
                    response.adjustflag, tuple(response.fields))
        # BaoStock can omit the header echo; the archive audit still requires 3 in every row.
        if identity not in {(code, start, end, "5", "3", FIELDS), (code, start, end, "5", "", FIELDS)}:
            raise ValueError(f"unexpected BaoStock response identity: {identity!r}")
        return {"fields": response.fields, "rows": rows, "header_adjustflag": response.adjustflag,
                "fetched_at": datetime.now(timezone.utc).isoformat()}
    finally:
        connection = getattr(context, "default_socket", None)
        if connection is not None:
            connection.close()


if __name__ == "__main__":
    with contextlib.redirect_stdout(sys.stderr):
        payload = _fetch(Path(sys.argv[1]), *sys.argv[2:])
    print(json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")))
