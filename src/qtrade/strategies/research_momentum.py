"""Fixed 60-session momentum / MA20 research intent, no fitting or execution."""
from __future__ import annotations

import math
from collections import deque
from statistics import fmean

RULES = {"lookback": 60, "entry_return": .05, "exit_ma": 20,
         "max_positions": 5, "entry_weight": .15, "new_risk_exposure_cap": .75,
         "prior_volume_fraction": .01, "initial_cash": 100000,
         "pyramiding": False, "entry_expiry": "next_session_only",
         "exit_retry": "daily_until_filled_no_cancel_on_recovery"}


class MomentumHistory:
    """Causal total-return coordinates; only effective ex-date terms enter signals.

    This is a signal index, not a reinvestment claim for the cash ledger. The
    original ledger separately books actual record/pay/listing dates and taxes.
    """

    def __init__(self, code: str) -> None:
        self.code = code
        self.values: deque[float] = deque(maxlen=61)
        self.previous_close: float | None = None
        self.last_day = ""

    def update(self, day: str, row: dict | None, event: dict | None = None) -> dict:
        if day <= self.last_day:
            raise ValueError("Non-monotonic momentum session")
        self.last_day = day
        result = {"buy": False, "exit": False, "score": None, "reason": None,
                  "coordinate_unknown": False, "base_buy": False,
                  "signal_value": None, "ma20": None, "entry_ma20_blocked": False}
        try:
            if row is None:
                raise ValueError("missing_bar")
            if row["vendor_code"] != self.code or row["session_date"] != day or row["adjustflag"] != "3":
                raise ValueError("invalid_identity")
            close, pre = float(row["close"]), float(row["preclose"])
            if not all(math.isfinite(v) and v > 0 for v in (close, pre)):
                raise ValueError("invalid_close_or_reference")
            if row["vendor_trade_status"] != "1" or row["observed_activity_blocked"]:
                raise ValueError("halt_or_ambiguous_activity")
            if row["vendor_is_st"] not in {"0", "1"}:
                raise ValueError("unknown_st_status")
            multiplier, cash = 1., 0.
            if event is not None:
                if event["code"] != self.code or event["ex_date"] != day:
                    raise ValueError("invalid_action_identity")
                if not event.get("announcement_date") or event["announcement_date"] > day:
                    raise ValueError("action_not_known_by_ex_date")
                multiplier = float(event["share_multiplier"])
                cash = float(event["cash_per_share_before_tax"])
                if not math.isfinite(multiplier) or multiplier < 1 or not math.isfinite(cash) or cash < 0:
                    raise ValueError("invalid_action_terms")
            elif self.previous_close is not None and abs(pre - self.previous_close) > .011:
                result["coordinate_unknown"] = True
                raise ValueError("unexplained_reference_change")
            value = (self.values[-1] * (close * multiplier + cash) / self.previous_close
                     if self.values and self.previous_close is not None else 1.)
            if not math.isfinite(value) or value <= 0:
                raise ValueError("invalid_signal_index")
            self.values.append(value)
            self.previous_close = close
            result["signal_value"] = value
            if len(self.values) >= RULES["exit_ma"]:
                result["ma20"] = fmean(list(self.values)[-RULES["exit_ma"]:])
                result["exit"] = value < result["ma20"]
            if len(self.values) == 61:
                result["score"] = value / self.values[0] - 1
                result["base_buy"] = row["vendor_is_st"] == "0" and result["score"] >= RULES["entry_return"]
                result["buy"] = (result["base_buy"] and result["ma20"] is not None
                                 and math.isfinite(result["ma20"]) and value >= result["ma20"])
                result["entry_ma20_blocked"] = result["base_buy"] and not result["buy"]
            else:
                result["reason"] = "warmup"
        except (KeyError, TypeError, ValueError, ArithmeticError) as exc:
            self.values.clear()
            self.previous_close = None
            result["reason"] = str(exc)
        return result
