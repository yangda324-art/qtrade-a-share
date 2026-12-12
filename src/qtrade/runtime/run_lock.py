"""防止多进程同时操作同一策略 run 的本地文件锁。"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import uuid
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TextIO

from qtrade.core.config import get_settings
from qtrade.core.exceptions import RunAlreadyActiveError


@dataclass
class RunProcessLock:
    strategy_id: str
    mode: str
    lock_dir: Path | None = None
    _handle: TextIO | None = field(default=None, init=False, repr=False)
    _metadata: dict = field(default_factory=dict, init=False, repr=False)

    @property
    def path(self) -> Path:
        root = self.lock_dir or (get_settings().paths.data_dir / "run_locks")
        key = f"{self.mode}:{self.strategy_id}"
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
        return Path(root) / f"{digest}.lock"

    def acquire(self) -> None:
        if self._handle is not None:
            return
        path = self.path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch(exist_ok=True)
        handle = path.open("r+", encoding="utf-8")
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            handle.seek(0)
            owner = handle.read().strip() or "unknown owner"
            handle.close()
            raise RunAlreadyActiveError(
                f"策略 {self.strategy_id} ({self.mode}) 已在另一进程运行：{owner}"
            ) from exc

        self._handle = handle
        now = datetime.now(timezone.utc).isoformat()
        self._metadata = {
            "pid": os.getpid(),
            "owner_token": uuid.uuid4().hex,
            "strategy_id": self.strategy_id,
            "mode": self.mode,
            "active": True,
            "acquired_at": now,
            "heartbeat_at": now,
            "released_at": None,
        }
        self._write_metadata()

    def heartbeat(self) -> None:
        """更新进程心跳；仅持锁进程可以写入。"""
        if self._handle is None or not self._metadata:
            return
        self._metadata["heartbeat_at"] = datetime.now(timezone.utc).isoformat()
        self._write_metadata()

    def inspect(self) -> dict:
        """只读检查锁所有者，不尝试获取或改变文件锁。"""
        path = self.path
        if not path.exists():
            return {"status": "MISSING", "path": str(path), "metadata": {}}
        try:
            metadata = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            return {
                "status": "UNKNOWN",
                "path": str(path),
                "metadata": {},
                "detail": str(exc),
            }
        if metadata.get("active") is False:
            return {"status": "RELEASED", "path": str(path), "metadata": metadata}

        try:
            pid = int(metadata.get("pid"))
        except (TypeError, ValueError):
            return {
                "status": "UNKNOWN",
                "path": str(path),
                "metadata": metadata,
                "detail": "invalid pid",
            }
        if pid <= 0:
            return {
                "status": "UNKNOWN",
                "path": str(path),
                "metadata": metadata,
                "detail": "invalid pid",
            }
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            status = "OFFLINE"
        except PermissionError:
            status = "ONLINE"
        else:
            status = "ONLINE"
        return {"status": status, "path": str(path), "metadata": metadata}

    def release(self) -> None:
        handle = self._handle
        if handle is None:
            return
        self._handle = None
        try:
            with suppress(Exception):
                now = datetime.now(timezone.utc).isoformat()
                self._metadata["active"] = False
                self._metadata["heartbeat_at"] = now
                self._metadata["released_at"] = now
                self._write_metadata(handle=handle)
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        finally:
            handle.close()
            self._metadata = {}

    def _write_metadata(self, *, handle: TextIO | None = None) -> None:
        target = handle or self._handle
        if target is None:
            return
        target.seek(0)
        target.write(json.dumps(self._metadata, ensure_ascii=True))
        target.truncate()
        target.flush()

    def __enter__(self) -> RunProcessLock:
        self.acquire()
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.release()

    def __del__(self) -> None:
        with suppress(Exception):
            self.release()
