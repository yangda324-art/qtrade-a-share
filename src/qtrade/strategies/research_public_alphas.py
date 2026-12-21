"""Daily formulas from 101 Formulaic Alphas, Guotai Junan and broker reports.

All time arrays are oldest first, end at the same signal close, and have one
column per eligible stock. No historical cross sections use today's membership.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from qtrade.strategies.research_signal_alpha import historical_arrays
from qtrade.strategies.research_volatility import remove_controls


def _ratio(x, y):
    return np.divide(
        x, y, out=np.full(np.broadcast_shapes(np.shape(x), np.shape(y)), np.nan), where=y != 0
    )


def _rank(vector):
    return pd.Series(vector).rank(pct=True).to_numpy()


def _win(x, n, count=1):
    if len(x) < n + count - 1:
        raise ValueError("Short history")
    return np.lib.stride_tricks.sliding_window_view(x[-n - count + 1 :], n, axis=0)


def _rolling(x, n, method="mean"):
    return getattr(pd.DataFrame(x).rolling(n, min_periods=n), method)().to_numpy()[n - 1 :]


def _ma(x, n):
    return x[-n:].mean(axis=0)


def _delta(x, n=1):
    return x[n:] - x[:-n]


def _tsrank(x, n, count=1):
    w = _win(x, n, count)
    last = w[:, :, -1:]
    r = ((w < last).sum(axis=-1) + ((w == last).sum(axis=-1) + 1) / 2) / n
    return np.where(np.isfinite(w).all(axis=-1), r, np.nan)


def _decay(x, n, count=1):
    return _win(x, n, count) @ (np.arange(1, n + 1) * 2 / (n * (n + 1)))


def _corr(x, y, n, count=1):
    a, b = _win(x, n, count), _win(y, n, count)
    u, v = a - a.mean(axis=-1, keepdims=True), b - b.mean(axis=-1, keepdims=True)
    den = np.sqrt((u * u).sum(axis=-1) * (v * v).sum(axis=-1))
    corr = _ratio((u * v).sum(axis=-1), den)
    return np.where(
        (np.ptp(a, axis=-1) > 0) & (np.ptp(b, axis=-1) > 0), np.clip(corr, -1, 1), np.nan
    )


def _smooth(x, n, m=1):
    # Undefined input in a smoothing path must not turn into a tradable zero.
    clean = np.isfinite(x).all(axis=0)
    values = pd.DataFrame(x).ewm(alpha=m / n, adjust=False).mean().to_numpy()
    return np.where(clean, values, np.nan)


def _trend(x, n):
    t = np.arange(n) - (n - 1) / 2
    return (t @ x[-n:]) / (t @ t)


def _scale(x):
    return x / np.nansum(np.abs(x))


def _world(o, h, lo, c, v, p, r, a, cap):
    dc = _delta(c)
    body = c - o
    mid = (h + lo) / 2
    ov = _corr(o, v, 10)[-1]
    adv20 = _rolling(a, 20)
    relative = v[-len(adv20) :] / adv20
    peak_input = np.where(r[-5:] < 0, _win(r, 20, 5).std(axis=-1, ddof=1), c[-5:])
    open_ret = _win(o, 5, 11).sum(axis=-1) * _win(r, 5, 11).sum(axis=-1)

    def impulse(n):
        run = (dc[-n:].min(axis=0) > 0) | (dc[-n:].max(axis=0) < 0)
        return np.where(run, dc[-1], -dc[-1])

    def recent(x):
        return _tsrank(x, 10)[-1]

    rp = p - c
    avg100 = _rolling(c, 100)
    slope_change = (c[-21] - 2 * c[-11] + c[-1]) / 10
    rev = np.where(slope_change < 0, 1, -dc[-1])
    width = h - lo
    loc = _ratio(2 * c - h - lo, width)
    span = width[-3:] / _win(c, 5, 3).mean(axis=-1)
    mix = 0.147155 * o + 0.852845 * lo
    corr72 = _corr(_tsrank(p, 3, 7), _tsrank(v, 18, 7), 6, 2)
    adv60 = _rolling(a, 60)
    vwap_diff = p[-20:] - _win(p, 15, 20).max(axis=-1)
    # For small windows, the sign of the difference determines the two-point correlation.
    pr = _corr(c, v, 2)[-1]
    sm = _corr(_win(c, 5, 2).sum(axis=-1), _win(c, 20, 2).sum(axis=-1), 2)[-1]
    power94 = _tsrank(_corr(_tsrank(p, 19, 19), _tsrank(adv60, 4, 19), 18, 2), 2)[-1]
    with np.errstate(over="ignore", invalid="ignore"):
        return {
            1: _rank((peak_input**2).argmax(axis=0) + 1) - 0.5,
            5: -_rank(o[-1] - _ma(p, 10)) * abs(_rank(c[-1] - p[-1])),
            6: -ov,
            8: -_rank(open_ret[-1] - open_ret[0]),
            9: impulse(5),
            10: _rank(impulse(4)),
            11: (_rank(rp[-3:].max(axis=0)) + _rank(rp[-3:].min(axis=0))) * _rank(_delta(v, 3)[-1]),
            12: -np.sign(_delta(v)[-1]) * dc[-1],
            14: -_rank(_delta(r, 3)[-1]) * ov,
            17: -_rank(recent(c)) * _rank(_delta(dc)[-1]) * _rank(_tsrank(relative, 5)[-1]),
            18: -_rank(abs(body[-5:]).std(axis=0, ddof=1) + body[-1] + _corr(c, o, 10)[-1]),
            20: -_rank(o[-1] - h[-2]) * _rank(o[-1] - c[-2]) * _rank(o[-1] - lo[-2]),
            22: -_delta(_corr(h, v, 5, 6), 5)[-1] * _rank(c[-20:].std(axis=0, ddof=1)),
            23: np.where(h[-1] > _ma(h, 20), -_delta(h, 2)[-1], 0),
            24: np.where(
                (avg100[-1] - avg100[-101]) / c[-101] <= 0.05,
                c[-100:].min(axis=0) - c[-1],
                -_delta(c, 3)[-1],
            ),
            25: _rank(-r[-1] * adv20[-1] * p[-1] * (h[-1] - c[-1])),
            26: -_corr(_tsrank(v, 5, 7), _tsrank(h, 5, 7), 5, 3).max(axis=0),
            28: _scale(_corr(adv20, lo, 5)[-1] + mid[-1] - c[-1]),
            30: (1 - _rank(np.sign(dc[-3:]).sum(axis=0)))
            * v[-5:].sum(axis=0)
            / v[-20:].sum(axis=0),
            32: _scale(_ma(c, 7) - c[-1]) + 20 * _scale(_corr(p, c[:-5], 230)[-1]),
            34: _rank(
                2
                - _rank(_ratio(r[-2:].std(axis=0, ddof=1), r[-5:].std(axis=0, ddof=1)))
                - _rank(dc[-1])
            ),
            35: _tsrank(v, 32)[-1] * (1 - _tsrank(c + width, 16)[-1]) * (1 - _tsrank(r, 32)[-1]),
            36: 2.21 * _rank(_corr(body, v[:-1], 15)[-1])
            + 0.7 * _rank(-body[-1])
            + 0.73 * _rank(_tsrank(-r[:-6], 5)[-1])
            + _rank(abs(_corr(p, adv20, 6)[-1]))
            + 0.6 * _rank((_ma(c, 200) - o[-1]) * body[-1]),
            37: _rank(_corr(-body[:-1], c, 200)[-1]) + _rank(-body[-1]),
            38: -_rank(recent(c)) * _rank(c[-1] / o[-1]),
            40: -_rank(h[-10:].std(axis=0, ddof=1)) * _corr(h, v, 10)[-1],
            41: np.sqrt(h[-1] * lo[-1]) - p[-1],
            42: _rank(rp[-1]) / _rank(p[-1] + c[-1]),
            43: _tsrank(relative, 20)[-1] * _tsrank(-_delta(c, 7), 8)[-1],
            45: -_rank(_ma(c[:-5], 20)) * np.sign(pr) * _rank(np.sign(sm)),
            46: np.where(slope_change > 0.25, -1, rev),
            49: np.where(slope_change < -0.1, 1, -dc[-1]),
            51: np.where(slope_change < -0.05, 1, -dc[-1]),
            52: (lo[-10:-5].min(axis=0) - lo[-5:].min(axis=0))
            * _rank(_ma(r[:-20], 220))
            * _tsrank(v, 5)[-1],
            53: -_delta(_ratio(2 * c - h - lo, c - lo), 9)[-1],
            54: -_ratio(lo[-1] - c[-1], lo[-1] - h[-1]) * (o[-1] / c[-1]) ** 5,
            56: -_rank(_ratio(r[-10:].sum(axis=0), _win(r, 2, 3).sum(axis=(0, 2))))
            * _rank(r[-1] * cap),
            60: _scale(_rank(c[-10:].argmax(axis=0) + 1)) - 2 * _scale(_rank(loc[-1] * v[-1])),
            66: -_rank(_decay(_delta(p, 3), 7)[-1])
            - _tsrank(_decay(_ratio(lo - p, o - mid), 11, 6), 6)[-1],
            72: _rank(_decay(_corr(mid, _rolling(a, 40), 8, 10), 10)[-1])
            / _rank(_decay(corr72, 2)[-1]),
            73: -np.maximum(
                _rank(_decay(_delta(p, 4), 2)[-1]),
                _tsrank(_decay(-_delta(mix, 2) / mix[2:], 3, 16), 16)[-1],
            ),
            77: np.minimum(
                _rank(_decay(mid - p, 20)[-1]),
                _rank(_decay(_corr(mid, _rolling(a, 40), 3, 5), 5)[-1]),
            ),
            83: _ratio(_rank(span[0]) * _rank(v[-1]) * rp[-1], span[-1]),
            84: _tsrank(vwap_diff, 20)[-1] ** _delta(c, 4)[-1],
            85: _rank(_corr(h * 0.876703 + c * 0.123297, _rolling(a, 30), 9)[-1])
            ** _rank(_corr(_tsrank(mid, 3, 7), _tsrank(v, 10, 7), 7)[-1]),
            94: -(_rank(p[-1] - p[-11:].min(axis=0)) ** power94),
            101: body[-1] / (width[-1] + 0.001),
        }


def _guotai(o, h, lo, c, v, p, r, a):
    dc, dv = _delta(c), _delta(v)
    mid = (h + lo) / 2
    typ = (h + lo + c) / 3
    width = h - lo
    lag = c[:-1]
    true_range = np.maximum(width[1:], np.maximum(abs(h[1:] - lag), abs(lo[1:] - lag)))
    momentum = _delta(c, 6) / c[:-6]
    chase = np.where(
        dc == 0, 0, c[1:] - np.where(dc > 0, np.minimum(lo[1:], lag), np.maximum(h[1:], lag))
    )
    directional = np.sign(dc) * v[1:]
    flow = _ratio(2 * c - h - lo, width) * v
    direction = _delta(mid)
    amps = np.maximum(abs(_delta(h)), abs(_delta(lo)))
    bear = np.where(direction < 0, amps, 0)[-12:].sum(axis=0)
    bull = np.where(direction > 0, amps, 0)[-12:].sum(axis=0)
    up = np.where(dc > 0, v[1:], 0)[-26:].sum(axis=0)
    avg_v20 = _rolling(v, 20)
    strength = _delta(mid) * width[1:] / v[1:]

    def stochastic(n):
        bottom = _rolling(lo, n, "min")
        return 100 * _ratio(c[n - 1 :] - bottom, _rolling(h, n, "max") - bottom)

    k9 = _smooth(stochastic(9), 3)
    wr = 100 - stochastic(6)

    def rsi(change, n):
        return 100 * _ratio(_smooth(np.maximum(change, 0), n), _smooth(abs(change), n))

    rs12 = rsi(dc, 12)
    spread = _smooth(width, 10, 2)

    def macd(x):
        diff = _smooth(x, 13, 2) - _smooth(x, 27, 2)
        return (diff - _smooth(diff, 10, 2))[-1]

    def bias(n):
        return (c[-1] / _ma(c, n) - 1) * 100

    do = _delta(o)
    dtm = np.where(do > 0, np.maximum(h[1:] - o[1:], do), 0)[-20:].sum(axis=0)
    dbm = np.where(do < 0, np.maximum(o[1:] - lo[1:], do), 0)[-20:].sum(axis=0)
    bbi = sum(_ma(c, n) for n in (3, 6, 12, 24)) / 4
    ret_vol = v[-len(avg_v20) :] / avg_v20
    trend_log = _smooth(_smooth(_smooth(np.log(c), 13, 2), 13, 2), 13, 2)
    mf = typ[1:] * v[1:]
    mfp = np.where(_delta(typ) > 0, mf, 0)[-14:].sum(axis=0)
    mfn = np.where(_delta(typ) < 0, mf, 0)[-14:].sum(axis=0)
    std20 = _rolling(c, 20, "std")
    vwap_gap = p[-1] - p[-15:].max(axis=0)
    osc = _smooth((c[9:] / c[:-9])[:-1], 9)[:-1]
    ma9 = _smooth(dc, 9)[:-1]

    def osc_diff(x, n):
        return _smooth(_rolling(x, 12)[14:] - _rolling(x, 26), n)[-1]

    mix = o * 0.15 + lo * 0.85
    rel = _ratio(abs(r[-20:]), a[-20:])
    tc = _rolling(typ, 12)
    down = r[-20:] < 0
    w = np.power(0.9, np.arange(11, -1, -1))
    with np.errstate(over="ignore", invalid="ignore"):
        return {
            2: -_delta(_ratio(2 * c - h - lo, width))[-1],
            3: chase[-6:].sum(axis=0),
            8: _rank(-_delta(0.2 * mid + 0.8 * p, 4)[-1]),
            9: _smooth(strength, 7, 2)[-1],
            11: flow[-6:].sum(axis=0),
            12: -_rank(o[-1] - _ma(p, 10)) * _rank(abs(c[-1] - p[-1])),
            14: _delta(c, 5)[-1],
            15: o[-1] / lag[-1] - 1,
            17: _rank(vwap_gap) ** _delta(c, 5)[-1],
            20: 100 * momentum[-1],
            21: _trend(_rolling(c, 6), 6),
            24: _smooth(_delta(c, 5), 5)[-1],
            26: _ma(c, 7) - c[-1] + _corr(p, c[:-5], 230)[-1],
            27: 100 * (w / w.sum()) @ ((_delta(c, 3) / c[:-3])[-12:] + momentum[-12:]),
            29: momentum[-1] * v[-1],
            31: bias(12),
            40: 100 * _ratio(up, v[-26:].sum(axis=0) - up),
            41: -_rank(_delta(p, 3)[-5:].max(axis=0)),
            43: directional[-6:].sum(axis=0),
            44: _tsrank(_decay(_corr(lo, _rolling(v, 10), 7, 9), 6, 4), 4)[-1]
            + _tsrank(_decay(_delta(p, 3), 10, 15), 15)[-1],
            45: _rank(_delta(0.6 * c + 0.4 * o)[-1]) * _rank(_corr(p, _rolling(v, 150), 15)[-1]),
            46: bbi / c[-1],
            47: _smooth(wr, 9)[-1],
            48: -_rank(np.sign(dc[-3:]).sum(axis=0)) * v[-5:].sum(axis=0) / v[-20:].sum(axis=0),
            49: _ratio(bear, bear + bull),
            52: 100
            * _ratio(
                np.maximum(0, h[1:] - typ[:-1])[-26:].sum(axis=0),
                np.maximum(0, typ[:-1] - lo[1:])[-26:].sum(axis=0),
            ),
            53: 100 * (dc[-12:] > 0).mean(axis=0),
            57: k9[-1],
            60: flow[-20:].sum(axis=0),
            63: rsi(dc, 6)[-1],
            65: _ma(c, 6) / c[-1],
            67: rsi(dc, 24)[-1],
            68: _smooth(strength, 15, 2)[-1],
            69: np.where(dtm == dbm, 0, _ratio(dtm - dbm, np.maximum(dtm, dbm))),
            70: a[-6:].std(axis=0, ddof=1),
            71: bias(24),
            72: _smooth(wr, 15)[-1],
            77: np.minimum(
                _rank(_decay(mid - p, 20)[-1]),
                _rank(_decay(_corr(mid, _rolling(v, 40), 3, 6), 6)[-1]),
            ),
            78: _ratio(typ[-1] - tc[-1], 0.015 * _ma(abs(c[11:] - tc), 12)),
            79: rs12[-1],
            80: 100 * _delta(v, 5)[-1] / v[-6],
            81: _smooth(v, 21, 2)[-1],
            82: _smooth(wr, 20)[-1],
            84: directional[-20:].sum(axis=0),
            85: _tsrank(ret_vol, 20)[-1] * _tsrank(-_delta(c, 7), 8)[-1],
            89: 2 * macd(c),
            92: -np.maximum(
                _rank(_decay(_delta(0.35 * c + 0.65 * p, 2), 3)[-1]),
                _tsrank(_decay(abs(_corr(_rolling(v, 180), c, 13, 19)), 5, 15), 15)[-1],
            ),
            93: dbm,
            94: directional[-30:].sum(axis=0),
            95: a[-20:].std(axis=0, ddof=1),
            96: _smooth(k9, 3)[-1],
            97: v[-10:].std(axis=0, ddof=1),
            100: v[-20:].std(axis=0, ddof=1),
            102: rsi(dv, 6)[-1],
            106: _delta(c, 20)[-1],
            108: -(_rank(h[-1] - h[-2:].min(axis=0)) ** _rank(_corr(p, _rolling(v, 120), 6)[-1])),
            109: _ratio(spread[-1], _smooth(spread, 10, 2)[-1]),
            110: 100
            * _ratio(
                np.maximum(0, h[1:] - lag)[-20:].sum(axis=0),
                np.maximum(0, lag - lo[1:])[-20:].sum(axis=0),
            ),
            111: (_smooth(flow, 11, 2) - _smooth(flow, 4, 2))[-1],
            112: 100 * _ratio(dc[-12:].sum(axis=0), abs(dc[-12:]).sum(axis=0)),
            115: _rank(_corr(0.9 * h + 0.1 * c, _rolling(v, 30), 10)[-1])
            ** _rank(_corr(_tsrank(mid, 4, 7), _tsrank(v, 10, 7), 7)[-1]),
            116: _trend(c, 20),
            118: 100 * _ratio(_ma(h - o, 20), _ma(o - lo, 20)),
            122: _ratio(trend_log[-1] - trend_log[-2], trend_log[-2]),
            125: _rank(_decay(_corr(p, _rolling(v, 80), 17, 20), 20)[-1])
            / _rank(_decay(_delta((c + p) * 0.5, 3), 16)[-1]),
            126: typ[-1],
            128: 100 * _ratio(mfp, mfp + mfn),
            129: np.maximum(-dc[-12:], 0).sum(axis=0),
            134: (_delta(c, 12)[-1] / c[-13]) * v[-1],
            135: _smooth((c[20:] / c[:-20])[:-1], 20)[-1],
            142: -_rank(_tsrank(c, 10)[-1])
            * _rank(_delta(dc)[-1])
            * _rank(_tsrank(ret_vol, 5)[-1]),
            144: _ratio(np.where(down, rel, 0).sum(axis=0), down.sum(axis=0)),
            145: 100 * (_ma(v, 9) - _ma(v, 26)) / _ma(v, 12),
            147: _trend(_rolling(c, 12), 12),
            150: typ[-1] * v[-1],
            151: _smooth(_delta(c, 20), 20)[-1],
            152: osc_diff(osc, 9),
            153: bbi,
            155: macd(v),
            156: -np.maximum(
                _rank(_decay(_delta(p, 5), 3)[-1]), _rank(_decay(-_delta(mix, 2) / mix[2:], 3)[-1])
            ),
            158: width[-1] / c[-1],
            160: _smooth(np.where(dc[-len(std20) :] <= 0, std20, 0), 20)[-1],
            161: _ma(true_range, 12),
            162: _ratio(rs12[-1] - rs12[-12:].min(axis=0), np.ptp(rs12[-12:], axis=0)),
            163: _rank(-r[-1] * avg_v20[-1] * p[-1] * (h[-1] - c[-1])),
            167: np.maximum(dc[-12:], 0).sum(axis=0),
            169: osc_diff(ma9, 10),
            170: (_rank(1 / c[-1]) * ret_vol[-1] * h[-1] * _rank(h[-1] - c[-1]) / _ma(h, 5))
            - _rank(_delta(p, 5)[-1]),
            174: _smooth(np.where(dc[-len(std20) :] > 0, std20, 0), 20)[-1],
            175: _ma(true_range, 6),
            178: r[-1] * v[-1],
            180: np.where(
                avg_v20[-1] < v[-1],
                -_tsrank(abs(_delta(c, 7)), 60)[-1] * np.sign(_delta(c, 7)[-1]),
                -v[-1],
            ),
            185: _rank(-((1 - o[-1] / c[-1]) ** 2)),
            187: dtm,
            188: 100 * (_ratio(width[-1], _smooth(width, 11, 2)[-1]) - 1),
            189: _ma(abs(c[5:] - _rolling(c, 6)), 6),
            191: _corr(avg_v20, lo, 5)[-1] + mid[-1] - c[-1],
        }


def _brokers(o, c, h, lo, turnover, cap, index):
    prices = np.argsort(c[-20:], axis=0, kind="stable")
    ranges = np.take_along_axis((h[-20:] / lo[-20:] - 1), prices, axis=0)
    results = dict(
        HighAmp=ranges[-5:].mean(axis=0),
        LowAmp=ranges[:5].mean(axis=0),
        STR=turnover[-20:].std(axis=0, ddof=1),
    )
    log_size = pd.DataFrame({"size": np.log(cap)}, index=index)
    for key, x, y in (("CCV", c, turnover), ("COV", o[1:] - c[:-1], turnover[:-1])):
        raw = pd.Series(_corr(x, y, 20)[-1], index=index).dropna()
        results[key] = remove_controls(raw, log_size.loc[raw.index]).reindex(index).values
    return results


def public_features(
    window: list[str], codes: list[str], caps: dict, tape: dict, actions: dict, shares: dict
) -> pd.DataFrame:
    """Use only the point-in-time 240 active sessions before and including the close."""
    ret, _ = historical_arrays(window, codes, tape, actions)
    dates = window[1:]
    raw = np.empty((len(dates), len(codes), 6))
    mult = np.ones_like(ret)
    for i, d in enumerate(dates):
        for j, code in enumerate(codes):
            b = tape[d][code]
            if b["vendor_trade_status"] != "1" or b["observed_activity_blocked"]:
                raise ValueError("Inactive formation bar")
            raw[i, j] = b["open"], b["high"], b["low"], b["close"], b["volume"], b["amount"]
            event = actions.get((code, d))
            if event:
                mult[i, j] = float(event["share_multiplier"])
    if not np.isfinite(raw).all() or (raw <= 0).any():
        raise ValueError("Invalid daily history")
    o, h, lo, c, v, a = raw.transpose(2, 0, 1)
    p = a / v
    if (p < lo - 0.011).any() or (p > h + 0.011).any():
        raise ValueError("Unexpected VWAP units")
    listed = np.array([[shares[code][d] for code in codes] for d in dates[-21:]])
    turnover = v[-21:] / listed
    cap = np.array([float(caps[code]["total"]) for code in codes])
    if (
        not np.isfinite(turnover).all()
        or (turnover <= 0).any()
        or (turnover > 1).any()
        or any(
            listed[-1, j] != caps[code]["listed"]
            or caps[code]["notice"] >= dates[-1]
            or caps[code]["effective"] > dates[-1]
            or caps[code]["status"] != "ok"
            for j, code in enumerate(codes)
        )
    ):
        raise ValueError("Unverified share history")
    linked = (1 + ret).cumprod(axis=0)
    scale = linked / linked[-1] * c[-1] / c
    o, h, lo, c, p = ((x * scale).round(10) for x in (o, h, lo, c, p))
    v = (v * mult[::-1].cumprod(axis=0)[::-1] / mult).round(10)
    args = (o, h, lo, c, v, p, ret, a)
    values = {f"W{k:03}": x for k, x in _world(*args, cap).items()}
    values.update({f"G{k:03}": x for k, x in _guotai(*args).items()})
    values.update(_brokers(o, c, h, lo, turnover, cap, codes))
    return pd.DataFrame(values, index=codes).replace([np.inf, -np.inf], np.nan)
