"""Pending whole-position exits for the bounded historical experiment only."""
from __future__ import annotations

from qtrade.execution.historical_account import HistoricalAccount


class ExitRetryBook:
    """Track intentions, not executable orders; the caller must recheck all gates."""

    def __init__(self) -> None:
        self.pending: dict[str, dict] = {}
        self.events: list[dict] = []

    def _log(self, day: str, kind: str, intent: dict, **fields: object) -> None:
        self.events.append({"date": day, "kind": kind, "intent_id": intent["intent_id"],
                            "code": intent["code"], "signal_date": intent["signal_date"], **fields})

    @staticmethod
    def _unresolved_rights(account: HistoricalAccount, code: str) -> bool:
        return (any(f["code"] == code for f in account.fractions)
                or any(c["action"].code == code and not c["issued"]
                       and c["action"].bonus + c["action"].capitalization > 0
                       for c in account.claims.values()))

    def update_plan(self, day: str, signal_date: str, selected: set[str], account: HistoricalAccount) -> None:
        """Only a prior-close decision may cancel an exit or create a new one."""
        if signal_date >= day:
            raise ValueError("exit intention must come from a prior close")
        for code in sorted(set(self.pending) & selected):
            intent = self.pending.pop(code)
            self._log(day, "cancel_reselected", intent, new_signal_date=signal_date,
                      remaining=account.quantity(code))
        for code in sorted(account.lots):
            if code in selected or code in self.pending or not account.quantity(code):
                continue
            intent = {"intent_id": f"{code}:{signal_date}", "code": code, "signal_date": signal_date,
                      "created": day, "attempts": 0, "status": "pending", "last_attempt": None}
            self.pending[code] = intent
            self._log(day, "created", intent, remaining=account.quantity(code))

    def due_codes(self, day: str, account: HistoricalAccount, delistings: dict[str, str]) -> set[str]:
        """Unpriced terminal claims remain visible but never become synthetic fills."""
        due = set()
        for code, intent in list(self.pending.items()):
            if code in delistings and day >= delistings[code]:
                if intent["status"] != "delisted_unvalued":
                    intent["status"] = "delisted_unvalued"
                    self._log(day, "stop_delisted_unvalued", intent, remaining=account.quantity(code))
                continue
            if account.quantity(code) == 0:
                if not self._unresolved_rights(account, code):
                    self._log(day, "completed", intent, remaining=0)
                    del self.pending[code]
                continue
            if intent["last_attempt"] != day:
                due.add(code)
        return due

    def record_attempt(self, day: str, code: str, desired: int, filled: int,
                       reason: str | None, account: HistoricalAccount) -> None:
        intent = self.pending[code]
        if intent["last_attempt"] == day or day < intent["created"]:
            raise ValueError("duplicate or noncausal exit attempt")
        intent["attempts"] += 1
        intent["last_attempt"] = day
        self._log(day, "attempt", intent, attempt=intent["attempts"],
                  is_retry=day > intent["created"], desired=desired, filled=filled,
                  remaining=account.quantity(code), reason=reason,
                  status="rejected" if reason else ("partial" if account.quantity(code) else "filled"))
        if not account.quantity(code) and not self._unresolved_rights(account, code):
            self._log(day, "completed", intent, remaining=0)
            del self.pending[code]

    def snapshot(self, account: HistoricalAccount) -> list[dict]:
        return [{**intent, "remaining": account.quantity(code),
                 "unresolved_share_rights": self._unresolved_rights(account, code)}
                for code, intent in sorted(self.pending.items())]
