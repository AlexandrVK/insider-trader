"""Индикаторы на numpy и определение рыночного режима (без lookahead)."""
from __future__ import annotations

from typing import Literal, Sequence
import math

import numpy as np

from ..models import Candle

Regime = Literal["trend", "flat", "high_vol", "panic"]
V2Regime = Literal["LOW_VOL_RANGE", "TRENDING", "HIGH_VOL_SPIKE", "TRANSITIONAL"]
MacroPhase = Literal["bull_trend", "bear_trend", "sideways", "macro_stress"]


def closes(candles: Sequence[Candle]) -> np.ndarray:
    return np.array([c.c for c in candles], dtype=float)


def ema(values: Sequence[float], n: int) -> np.ndarray:
    v = np.asarray(values, dtype=float)
    out = np.empty_like(v)
    if len(v) == 0:
        return out
    a = 2.0 / (n + 1)
    out[0] = v[0]
    for i in range(1, len(v)):
        out[i] = a * v[i] + (1 - a) * out[i - 1]
    return out


def sma(values: Sequence[float], n: int) -> np.ndarray:
    v = np.asarray(values, dtype=float)
    out = np.full(len(v), np.nan)
    if len(v) >= n:
        c = np.cumsum(np.insert(v, 0, 0.0))
        out[n - 1:] = (c[n:] - c[:-n]) / n
    return out


def true_range(candles: Sequence[Candle]) -> np.ndarray:
    tr = np.empty(len(candles))
    for i, c in enumerate(candles):
        tr[i] = c.h - c.l if i == 0 else max(c.h - c.l, abs(c.h - candles[i - 1].c), abs(c.l - candles[i - 1].c))
    return tr


def atr(candles: Sequence[Candle], n: int = 14) -> float:
    if len(candles) < n + 1:
        return 0.0
    tr = true_range(candles)
    a = tr[1:n + 1].mean()
    for x in tr[n + 1:]:
        a = (a * (n - 1) + x) / n
    return float(a)


def rsi(values: Sequence[float], n: int = 14) -> np.ndarray:
    v = np.asarray(values, dtype=float)
    out = np.full(len(v), np.nan)
    if len(v) < n + 1:
        return out
    diff = np.diff(v)
    gains = np.where(diff > 0, diff, 0.0)
    losses = np.where(diff < 0, -diff, 0.0)
    avg_g, avg_l = gains[:n].mean(), losses[:n].mean()
    out[n] = 100.0 if avg_l == 0 else 100.0 - 100.0 / (1.0 + avg_g / avg_l)
    for i in range(n + 1, len(v)):
        avg_g = (avg_g * (n - 1) + gains[i - 1]) / n
        avg_l = (avg_l * (n - 1) + losses[i - 1]) / n
        out[i] = 100.0 if avg_l == 0 else 100.0 - 100.0 / (1.0 + avg_g / avg_l)
    return out


def macd(values: Sequence[float], fast: int = 12, slow: int = 26, signal: int = 9):
    line = ema(values, fast) - ema(values, slow)
    sig = ema(line, signal)
    return line, sig, line - sig


def bollinger(values: Sequence[float], n: int = 20, k: float = 2.0):
    v = np.asarray(values, dtype=float)
    mid = sma(v, n)
    std = np.full(len(v), np.nan)
    for i in range(n - 1, len(v)):
        std[i] = np.std(v[i - n + 1:i + 1], ddof=0)
    return mid - k * std, mid, mid + k * std


def donchian(candles: Sequence[Candle], n: int = 20) -> tuple[float, float]:
    if len(candles) < n + 1:
        return 0.0, 0.0
    window = candles[-(n + 1):-1]
    return min(c.l for c in window), max(c.h for c in window)


def adx(candles: Sequence[Candle], n: int = 14) -> float:
    if len(candles) < 2 * n + 1:
        return 0.0
    highs = np.array([c.h for c in candles], dtype=float)
    lows = np.array([c.l for c in candles], dtype=float)
    tr = true_range(candles)
    up, dn = np.diff(highs), -np.diff(lows)
    plus_dm = np.where((up > dn) & (up > 0), up, 0.0)
    minus_dm = np.where((dn > up) & (dn > 0), dn, 0.0)
    tr_s = ema(tr[1:], n)
    p_di = 100.0 * ema(plus_dm, n) / np.where(tr_s > 0, tr_s, 1.0)
    m_di = 100.0 * ema(minus_dm, n) / np.where(tr_s > 0, tr_s, 1.0)
    denom = p_di + m_di
    dx = 100.0 * np.abs(p_di - m_di) / np.where(denom > 0, denom, 1.0)
    return float(ema(dx, n)[-1])


def log_returns(values: Sequence[float]) -> np.ndarray:
    v = np.asarray(values, dtype=float)
    return np.diff(np.log(v)) if len(v) > 1 else np.array([])


def detect_regime(candles: Sequence[Candle]) -> Regime:
    if len(candles) < 50:
        return "flat"
    c = closes(candles)
    rets = log_returns(c[-50:])
    vol_recent = float(np.std(rets[-14:])) if len(rets) >= 14 else 0.0
    vol_base = float(np.std(rets)) if len(rets) >= 20 else 1e-6
    dd_24 = (c[-1] / float(np.max(c[-24:])) - 1.0) * 100.0
    if dd_24 <= -6.0 and vol_recent > 1.5 * vol_base:
        return "panic"
    if vol_base > 0 and vol_recent > 1.6 * vol_base:
        return "high_vol"
    if adx(candles, 14) >= 22.0:
        return "trend"
    return "flat"


def atr_series(candles: Sequence[Candle], n: int = 14) -> np.ndarray:
    """Ряд Wilder ATR (строго каузальный) на всех свечах."""
    m = len(candles)
    out = np.zeros(m, dtype=float)
    if m < n + 1:
        return out
    tr = true_range(candles)
    a = float(tr[1:n + 1].mean())
    out[n] = a
    for i in range(n + 1, m):
        a = (a * (n - 1) + tr[i]) / n
        out[i] = a
    return out


def bb_width_series(values: Sequence[float], n: int = 20, k: float = 2.0) -> np.ndarray:
    """Нормализованная ширина полос Боллинджера: (upper - lower) / mid."""
    lo, mid, hi = bollinger(values, n, k)
    with np.errstate(divide="ignore", invalid="ignore"):
        w = np.where((mid > 0) & np.isfinite(lo) & np.isfinite(hi), (hi - lo) / mid, 0.0)
    return np.nan_to_num(w, nan=0.0)


def percentile_rank_last(values: np.ndarray, window: int = 720) -> float:
    """Строго каузальный перцентиль (0..100) последнего элемента относительно скользящего окна."""
    if len(values) < 20:
        return 50.0
    seg = values[-min(len(values), window):]
    valid = seg[np.isfinite(seg) & (seg > 0)]
    if len(valid) < 10:
        return 50.0
    cur = float(values[-1])
    return float(np.mean(valid <= cur) * 100.0)


def candle_flow_imbalance(c: Candle) -> float:
    """Оценка внутрисвечного перекоса покупателей/продавцов в [-1, +1] по положению закрытия."""
    rng = c.h - c.l
    if rng <= 1e-12:
        return 0.0
    return float(max(-1.0, min(1.0, 2.0 * ((c.c - c.l) / rng) - 1.0)))


def detect_v2_regime(candles: Sequence[Candle], window: int = 720) -> V2Regime:
    """Улучшенный 4-режимный детектор (v3.0, строго без lookahead):
      - HIGH_VOL_SPIKE: NATR (ATR/Close) >= 80-го перцентиля за скользящее окно (до 30д)
      - TRENDING:       ADX(14) >= 25 и не шторм
      - LOW_VOL_RANGE:  ADX(14) < 20, NATR <= 50-го и BB Width <= 55-го перцентиля
      - TRANSITIONAL:   переходная фаза
    """
    if len(candles) < 60:
        return "TRANSITIONAL"
    c = closes(candles)
    a_ser = atr_series(candles, 14)
    natr = np.where(c > 0, a_ser / np.maximum(c, 1e-12), 0.0)
    natr_rank = percentile_rank_last(natr[15:], window)
    if natr_rank >= 80.0:
        return "HIGH_VOL_SPIKE"
    adx_val = adx(candles, 14)
    if adx_val >= 25.0:
        return "TRENDING"
    bbw = bb_width_series(c, 20, 2.0)
    bbw_rank = percentile_rank_last(bbw[20:], window)
    if adx_val < 20.0 and natr_rank <= 50.0 and bbw_rank <= 55.0:
        return "LOW_VOL_RANGE"
    return "TRANSITIONAL"


def detect_macro_1d(daily_candles: Sequence[Candle]) -> MacroPhase:
    """Строго каузальная макрофаза по дневным свечам BTC (`1d`):
      - macro_stress: 30d волатильность >= 85-го перцентиля за год ИЛИ 7d падение <= -15%
      - bull_trend:   EMA50 > EMA200 (+1%) и Close > EMA50
      - bear_trend:   EMA50 < EMA200 (-1%) и Close < EMA50
      - sideways:     переходная / боковик
    """
    nd = len(daily_candles)
    if nd < 55:
        return "sideways"
    c = closes(daily_candles)
    ret7 = (c[-1] / max(c[-8], 1e-12) - 1.0) if nd >= 8 else 0.0
    if ret7 <= -0.15:
        return "macro_stress"
    lret = log_returns(c)
    if len(lret) >= 60:
        vols = []
        for idx in range(30, len(lret) + 1):
            vols.append(float(np.std(lret[idx - 30:idx], ddof=1)) * math.sqrt(365.0))
        vol_rank = percentile_rank_last(np.asarray(vols, dtype=float), min(365, len(vols)))
        if vol_rank >= 85.0:
            return "macro_stress"
    e50 = ema(c, 50)
    if nd >= 200:
        e200 = ema(c, 200)
        if e50[-1] > e200[-1] * 1.01 and c[-1] > e50[-1]:
            return "bull_trend"
        if e50[-1] < e200[-1] * 0.99 and c[-1] < e50[-1]:
            return "bear_trend"
    else:
        e20 = ema(c, 20)
        if e20[-1] > e50[-1] * 1.015 and c[-1] > e50[-1]:
            return "bull_trend"
        if e20[-1] < e50[-1] * 0.985 and c[-1] < e50[-1]:
            return "bear_trend"
    return "sideways"


def detect_vol_compression_cycle(btc_1h: Sequence[Candle], btc_1d: Sequence[Candle] | None = None) -> tuple[bool, float, float]:
    """Доказанный мезо-цикл многомасштабного сжатия волатильности (7d/30d < 0.85 и 30d/90d < 0.90).

    Для расчёта 90-дневной волатильности использует дневные свечи BTC (экономия RAM), а 7d/30d — по 1h свечам.
    """
    if len(btc_1h) < 360:
        return False, 1.0, 1.0
    lret_1h = log_returns(closes(btc_1h))
    if len(lret_1h) < 350:
        return False, 1.0, 1.0
    v7 = float(np.std(lret_1h[-168:], ddof=1)) * math.sqrt(365.0 * 24.0)
    w30 = min(720, len(lret_1h))
    v30 = float(np.std(lret_1h[-w30:], ddof=1)) * math.sqrt(365.0 * 24.0)
    vr_7_30 = v7 / v30 if v30 > 1e-9 else 1.0

    vr_30_90 = 1.0
    if btc_1d and len(btc_1d) >= 92:
        lret_d = log_returns(closes(btc_1d))
        vd30 = float(np.std(lret_d[-30:], ddof=1))
        vd90 = float(np.std(lret_d[-90:], ddof=1))
        vr_30_90 = vd30 / vd90 if vd90 > 1e-9 else 1.0
    else:
        vr_30_90 = 0.85 if vr_7_30 < 0.85 else 1.0

    compressed = (vr_7_30 < 0.85) and (vr_30_90 < 0.90)
    return compressed, round(vr_7_30, 3), round(vr_30_90, 3)


def detect_storm_shock(
    btc_1h: Sequence[Candle],
    drop_12h_pct: float = 5.0,
    max_drop_72h_pct: float = 20.0,
) -> tuple[bool, float, float]:
    """v3.1 Детектор штормового шока (`StormDetector`, SW2+NoLongs — проверено на 7-летнем архиве):
      - активен, если BTC упал >= `drop_12h_pct`% за последние 12 часов (свежая волна ликвидаций),
      - НО 72-часовое падение ещё не глубже `-max_drop_72h_pct`% (защита от поздней капитуляции).
    Возвращает `(storm_active, btc_ret_12h_pct, btc_ret_72h_pct)`.
    """
    n = len(btc_1h)
    if n < 13:
        return False, 0.0, 0.0
    c_now = float(btc_1h[-1].c)
    c_12 = float(btc_1h[-13].c)
    ret_12 = ((c_now / c_12) - 1.0) * 100.0 if c_12 > 1e-12 else 0.0
    if n >= 73:
        c_72 = float(btc_1h[-73].c)
        ret_72 = ((c_now / c_72) - 1.0) * 100.0 if c_72 > 1e-12 else 0.0
    else:
        ret_72 = ret_12
    active = (ret_12 <= -abs(drop_12h_pct)) and (ret_72 > -abs(max_drop_72h_pct))
    return active, round(ret_12, 2), round(ret_72, 2)


def detect_pump_shock(
    btc_1h: Sequence[Candle],
    rise_12h_pct: float = 5.0,
    max_rise_72h_pct: float = 20.0,
) -> bool:
    """v3.1.1 Симметричная защита от шорт-сквиза (E1b — 6/6 на 7-летнем архиве + Full15):
      - активна, если BTC вырос >= `rise_12h_pct`% за 12 часов (и 72ч рост < `max_rise_72h_pct`%),
      - блокирует новые SHORT-входы базовых стратегий без догона пампа лонгом.
    """
    n = len(btc_1h)
    if n < 13:
        return False
    c_now = float(btc_1h[-1].c)
    c_12 = float(btc_1h[-13].c)
    ret_12 = ((c_now / c_12) - 1.0) * 100.0 if c_12 > 1e-12 else 0.0
    if n >= 73:
        c_72 = float(btc_1h[-73].c)
        ret_72 = ((c_now / c_72) - 1.0) * 100.0 if c_72 > 1e-12 else 0.0
    else:
        ret_72 = ret_12
    return (ret_12 >= abs(rise_12h_pct)) and (ret_72 < abs(max_rise_72h_pct))


def correlation_clusters(series: dict[str, Sequence[float]], threshold: float = 0.8, min_len: int = 30) -> dict[str, str]:
    names = [k for k, v in series.items() if len(v) >= min_len]
    rets = {k: log_returns(series[k]) for k in names}
    n = min((len(r) for r in rets.values()), default=0)
    parent = {k: k for k in series}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    if n >= min_len - 1:
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                ra, rb = rets[a][-n:], rets[b][-n:]
                if ra.std() > 0 and rb.std() > 0 and np.corrcoef(ra, rb)[0, 1] >= threshold:
                    parent[find(a)] = find(b)
    roots, out = {}, {}
    for k in series:
        r = find(k)
        roots.setdefault(r, f"c{len(roots) + 1}")
        out[k] = roots[r]
    return out


def suspicious_volume_ratio(candles: Sequence[Candle], vol_mult: float = 3.0, max_move_pct: float = 0.3) -> float:
    if len(candles) < 20:
        return 0.0
    vols = np.array([c.v * c.c for c in candles])
    med = float(np.median(vols))
    if med <= 0:
        return 1.0
    bad = sum(1 for c, v in zip(candles, vols) if v >= vol_mult * med and abs(c.c / c.o - 1) * 100 < max_move_pct)
    return bad / len(candles)
