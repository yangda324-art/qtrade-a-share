"""Optional, isolated BaoStock research adapter; never registered for trading.

The pinned official wheel is supplied explicitly, not installed in the app.
Each request runs in a new process: a broken TCP stream is never reused.
Keep this outside adapters/__init__ to avoid its live configuration/logging imports.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import socket
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SDK_SHA256 = "0bf71c6069ab5890ff3596632f9c3f8f1fbc6bfcac582c2f9d6a5c11ab2cfaf8"
SDK_URL = "https://files.pythonhosted.org/packages/56/df/6984deaa036cc3467f85411d01a48018eb86ed7477e74f33aa5b012ace05/baostock-0.9.4-py3-none-any.whl"
FIELDS = "date,code,open,high,low,close,preclose,volume,amount,adjustflag,tradestatus,isST"
MAX_BYTES = 2 * 1024 * 1024


def check_sdk(path: Path) -> None:
    """Refuse an unreviewed SDK before importing executable wheel contents."""
    if path.stat().st_size > MAX_BYTES or hashlib.sha256(path.read_bytes()).hexdigest() != SDK_SHA256:
        raise ValueError("expected official baostock 0.9.4 wheel fingerprint")


def query(
    sdk: Path, *, kind: str, start: str, end: str, code: str = "", timeout: int = 35,
) -> bytes:
    """Return SDK rows as JSON, with parent-enforced wall time and file bounds."""
    if kind not in {"universe", "daily"} or not 1 <= timeout <= 35:
        raise ValueError("unsupported research query or timeout")
    check_sdk(sdk)
    command = [sys.executable, "-u", str(Path(__file__).resolve()), str(sdk.resolve()), kind, start, end, code]
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        try:
            result = subprocess.run(command, stdout=out, stderr=err, timeout=timeout, check=False)
        except subprocess.TimeoutExpired as exc:
            err.seek(0)
            detail = err.read(2000).decode(errors="replace")[-500:]
            raise TimeoutError(f"BaoStock {kind} {code}: exceeded {timeout}s; {detail}") from exc
        out.seek(0)
        raw = out.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES:
            raise ValueError("SDK output exceeds response budget")
        if result.returncode:
            err.seek(0)
            raise ValueError(f"SDK query failed ({result.returncode}): {err.read(2000).decode(errors='replace')[-500:]}")
    json.loads(raw)
    return raw


def _worker(sdk: Path, kind: str, start: str, end: str, code: str) -> dict[str, Any]:
    # A hard process deadline also handles an SDK recv loop stuck on EOF.
    import resource

    resource.setrlimit(resource.RLIMIT_FSIZE, (MAX_BYTES, MAX_BYTES))
    check_sdk(sdk)
    sys.path.insert(0, str(sdk))
    socket.setdefaulttimeout(10)
    import baostock as bs
    from baostock.common import context

    try:
        login = bs.login()
        if login.error_code != "0":
            raise ValueError(f"SDK login error {login.error_code}")
        if kind == "universe":
            result = bs.query_all_stock(day=start)
            if result.day != start:
                raise ValueError("universe response date mismatch")
            limit = 7000
        elif kind == "daily":
            result = bs.query_history_k_data_plus(
                code, FIELDS, start_date=start, end_date=end, frequency="d", adjustflag="3",
            )
            limit = 1500
        else:
            raise ValueError("unsupported research query")
        rows = []
        while result.error_code == "0" and result.next():
            rows.append(result.get_row_data())
            if len(rows) > limit:
                raise ValueError("SDK row budget exceeded")
        if result.error_code != "0":
            raise ValueError(f"SDK query error {result.error_code}: {result.error_msg}")
        return {"kind": kind, "start": start, "end": end, "code": code,
                "fetched_at": datetime.now(timezone.utc).isoformat(),
                "fields": result.fields, "rows": rows}
    finally:
        # Do not send logout on a stream that might have failed halfway through a response.
        connection = getattr(context, "default_socket", None)
        if connection is not None:
            connection.close()


if __name__ == "__main__":
    with contextlib.redirect_stdout(sys.stderr):
        payload = _worker(Path(sys.argv[1]), *sys.argv[2:])
    print(json.dumps(payload, ensure_ascii=False, allow_nan=False))
