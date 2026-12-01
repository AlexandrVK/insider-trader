"""Строго каузальный (без lookahead) расчёт индикаторов, режимов, макроциклов и косвенных признаков.

Работает на чистом numpy. Все ряды индексируются по `1h` барам USD-M Futures (или Spot для длинного 9-летнего теста):
  - Индикаторы: EMA(9/12/20/26/50/100/200), ATR(14), NATR, RSI(14), MACD(12,26,9), BB(20,2), Donchian(20/40/55), ADX(14).
  - Старшие ТФ строго по ЗАКРЫТЫМ барам (без подглядывания в текущий незакрытый 4h/1d бар):
      * `mtf_4h_trend`: +1 / -1 / 0 (точное совпадение с TradingEngine._mtf_trend)
      * `macro_1d_phase`: 0=sideways, 1=bull_trend, -1=bear_trend, 2=macro_stress (по BTC и по самой монете)
  - Две модели микро-режимов (1h):
      * `bot_regime`: 0=flat, 1=trend, 2=high_vol, 3=panic (точное совпадение с bot/market/indicators.py)
      * `v2_regime`: 0=LOW_VOL_RANGE, 1=TRENDING, 2=HIGH_VOL_SPIKE (>80 перцентиля NATR за 30д), 3=TRANSITIONAL
  - Косвенные рыночные признаки (из объединения Futures + Spot + Funding + Premium Index):
      * `funding_rate` и `funding_z` (перегрев плеча)
      * `basis_bps` и `basis_z` (премия/дисконт перпа к споту)
      * `spot_vol_share` (доля спотового объёма в суммарном спот+перп — спот ведёт или плечи?)
      * `taker_imbalance` и `cvd_24h` (агрессивный перекос покупок/продаж — исторический прокси OBI)
      * `btc_vol_scalar` (точное совпадение с TradingEngine._update_vol_targeting)
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
HISTORY_DIR = ROOT_DIR / "data" / "history"

BOT_REGIME_NAMES = {0: "flat", 1: "trend", 2: "high_vol", 3: "panic"}
V2_REGIME_NAMES = {0: "LOW_VOL_RANGE", 1: "TRENDING", 2: "HIGH_VOL_SPIKE", 3: "TRANSITIONAL"}
MACRO_NAMES = {0: "sideways", 1: "bull_trend", -1: "bear_trend", 2: "macro_stress"}


def to_bsym(symbol: str) -> str:
    return symbol.replace("/", "").replace(":USDT", "").upper()


def ema_np(v: np.ndarray, n: int) -> np.ndarray:
    out = np.empty_like(v, dtype=np.float64)
    if len(v) == 0:
        return out
    a = 2.0 / (n + 1.0)
    out[0] = v[0]
    for i in range(1, len(v)):
        out[i] = a * v[i] + (1.0 - a) * out[i - 1]
    return out


def sma_np(v: np.ndarray, n: int) -> np.ndarray:
    out = np.full(len(v), np.nan, dtype=np.float64)
    if len(v) >= n:
        cs = np.cumsum(np.insert(v, 0, 0.0))
        out[n - 1:] = (cs[n:] - cs[:-n]) / n
    return out


def rolling_std_np(v: np.ndarray, n: int, ddof: int = 0) -> np.ndarray:
    out = np.full(len(v), np.nan, dtype=np.float64)
    if len(v) < n:
        return out
    # Векторизованный скользящий вид (sliding_window_view) — быстро и численно стабильно
    win = np.lib.stride_tricks.sliding_window_view(v, n)
    out[n - 1:] = np.std(win, axis=1, ddof=ddof)
    return out


def true_range_np(h: np.ndarray, l: np.ndarray, c: np.ndarray) -> np.ndarray:
    n = len(c)
    tr = np.empty(n, dtype=np.float64)
    if n == 0:
        return tr
    tr[0] = h[0] - l[0]
    if n > 1:
        pc = c[:-1]
        tr[1:] = np.maximum(h[1:] - l[1:], np.maximum(np.abs(h[1:] - pc), np.abs(l[1:] - pc)))
    return tr


def atr_series_np(h: np.ndarray, l: np.ndarray, c: np.ndarray, n: int = 14) -> np.ndarray:
    """Точный Wilder ATR как в bot/market/indicators.py."""
    tr = true_range_np(h, l, c)
    out = np.zeros(len(c), dtype=np.float64)
    if len(c) < n + 1:
        return out
    a = float(np.mean(tr[1:n + 1]))
    out[n] = a
    for i in range(n + 1, len(c)):
        a = (a * (n - 1) + tr[i]) / n
        out[i] = a
    return out


def rsi_np(c: np.ndarray, n: int = 14) -> np.ndarray:
    out = np.full(len(c), np.nan, dtype=np.float64)
    if len(c) < n + 1:
        return out
    diff = np.diff(c)
    gains = np.where(diff > 0.0, diff, 0.0)
    losses = np.where(diff < 0.0, -diff, 0.0)
    avg_g = float(np.mean(gains[:n]))
    avg_l = float(np.mean(losses[:n]))
    out[n] = 100.0 if avg_l == 0.0 else 100.0 - 100.0 / (1.0 + avg_g / avg_l)
    for i in range(n + 1, len(c)):
        avg_g = (avg_g * (n - 1) + gains[i - 1]) / n
        avg_l = (avg_l * (n - 1) + losses[i - 1]) / n
        out[i] = 100.0 if avg_l == 0.0 else 100.0 - 100.0 / (1.0 + avg_g / avg_l)
    return out


def adx_series_np(h: np.ndarray, l: np.ndarray, c: np.ndarray, n: int = 14) -> np.ndarray:
    """Векторизованный ADX, эквивалентный bot/market/indicators.py."""
    m = len(c)
    if m < 2 * n + 1:
        return np.zeros(m, dtype=np.float64)
    tr = true_range_np(h, l, c)
    up = np.diff(h)
    dn = -np.diff(l)
    plus_dm = np.where((up > dn) & (up > 0.0), up, 0.0)
    minus_dm = np.where((dn > up) & (dn > 0.0), dn, 0.0)
    tr_s = ema_np(tr[1:], n)
    safe_tr = np.where(tr_s > 0.0, tr_s, 1.0)
    p_di = 100.0 * ema_np(plus_dm, n) / safe_tr
    m_di = 100.0 * ema_np(minus_dm, n) / safe_tr
    denom = p_di + m_di
    dx = 100.0 * np.abs(p_di - m_di) / np.where(denom > 0.0, denom, 1.0)
    adx_val = ema_np(dx, n)
    out = np.zeros(m, dtype=np.float64)
    out[1:] = adx_val
    out[:2 * n] = 0.0
    return out


def donchian_np(h: np.ndarray, l: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Канал Дончиана по ПРЕДЫДУЩИМ n свечам (строго без текущего бара — как в bot/market/indicators.py)."""
    m = len(h)
    lo = np.zeros(m, dtype=np.float64)
    hi = np.zeros(m, dtype=np.float64)
    if m < n + 1:
        return lo, hi
    win_l = np.lib.stride_tricks.sliding_window_view(l[:-1], n)
    win_h = np.lib.stride_tricks.sliding_window_view(h[:-1], n)
    lo[n:] = np.min(win_l, axis=1)
    hi[n:] = np.max(win_h, axis=1)
    return lo, hi


def rolling_percentile_rank(v: np.ndarray, window: int) -> np.ndarray:
    """Строго каузальный скользящий перцентиль (0..100) текущего значения за последние `window` баров."""
    m = len(v)
    out = np.full(m, 50.0, dtype=np.float64)
    if m < window:
        return out
    # Быстрый расчёт: для ~60k баров цикл по блокам или stride-окнам занимает <0.25 сек
    # Используем блочный подсчёт, чтобы не раздувать RAM (60k * 720 * 8B = 345 MB)
    step = 2000
    for start in range(window - 1, m, step):
        end = min(m, start + step)
        seg = v[start - window + 1:end]
        wins = np.lib.stride_tricks.sliding_window_view(seg, window)
        cur = v[start:end, None]
        out[start:end] = np.mean(wins <= cur, axis=1) * 100.0
    return out


def rolling_zscore(v: np.ndarray, window: int) -> np.ndarray:
    mean = sma_np(v, window)
    std = rolling_std_np(v, window, ddof=0)
    z = np.zeros_like(v, dtype=np.float64)
    valid = np.isfinite(mean) & np.isfinite(std) & (std > 1e-12)
    z[valid] = (v[valid] - mean[valid]) / std[valid]
    return z


def resample_ohlc_causal(
    ts_1h: np.ndarray, o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray, period_hours: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Агрегирует 1h бары в старший ТФ (`4h` или `1d`) и возвращает индекс ПОСЛЕДНЕГО ЗАКРЫТОГО старшего бара
    для каждого 1h бара (строго без lookahead!).
    """
    period_ms = period_hours * 3_600_000
    buckets = ts_1h // period_ms
    # Находим границы уникальных корзин
    change = np.nonzero(np.diff(buckets) != 0)[0] + 1
    starts = np.insert(change, 0, 0)
    ends = np.append(change, len(ts_1h))

    n_htf = len(starts)
    h_ts = np.empty(n_htf, dtype=np.int64)
    h_o = np.empty(n_htf, dtype=np.float64)
    h_h = np.empty(n_htf, dtype=np.float64)
    h_l = np.empty(n_htf, dtype=np.float64)
    h_c = np.empty(n_htf, dtype=np.float64)
    h_close_ms = np.empty(n_htf, dtype=np.int64)

    for k in range(n_htf):
        s, e = int(starts[k]), int(ends[k])
        h_ts[k] = buckets[s] * period_ms
        h_o[k] = o[s]
        h_h[k] = float(np.max(h[s:e]))
        h_l[k] = float(np.min(l[s:e]))
        h_c[k] = c[e - 1]
        h_close_ms[k] = h_ts[k] + period_ms  # момент закрытия старшей свечи

    # Для каждого 1h бара с open_time = ts_1h[i] момент его закрытия = ts_1h[i] + 3_600_000.
    # Старшая свеча k считается ЗАКРЫТОЙ к моменту принятия решения на баре i, если h_close_ms[k] <= ts_1h[i] + 3_600_000.
    bar_close_ms = ts_1h + 3_600_000
    last_closed_idx = np.searchsorted(h_close_ms, bar_close_ms, side="right") - 1
    return h_ts, h_o, h_h, h_l, h_c, last_closed_idx


def compute_bot_regime_series(c: np.ndarray, adx14: np.ndarray) -> np.ndarray:
    """Точное воспроизведение bot/market/indicators.py::detect_regime на каждой свече (0=flat, 1=trend, 2=high_vol, 3=panic)."""
    n = len(c)
    out = np.zeros(n, dtype=np.int8)
    if n < 50:
        return out
    lret = np.diff(np.log(np.maximum(c, 1e-12)))  # len = n - 1
    # Для бара i: c[i-49:i+1] имеет 49 log-returns: lret[i-49:i]
    # vol_base = std(lret[i-49:i]), vol_recent = std(lret[i-14:i]), dd_24 = (c[i]/max(c[i-23:i+1]) - 1)*100
    vol_base = np.zeros(n, dtype=np.float64)
    vol_recent = np.zeros(n, dtype=np.float64)
    win_base = np.lib.stride_tricks.sliding_window_view(lret, 49)
    vol_base[49:] = np.std(win_base, axis=1, ddof=0)
    win_rec = np.lib.stride_tricks.sliding_window_view(lret, 14)
    vol_recent[14:] = np.std(win_rec, axis=1, ddof=0)
    win_c24 = np.lib.stride_tricks.sliding_window_view(c, 24)
    max_24 = np.empty(n, dtype=np.float64)
    max_24[:23] = c[:23]
    max_24[23:] = np.max(win_c24, axis=1)
    dd_24 = (c / np.maximum(max_24, 1e-12) - 1.0) * 100.0

    for i in range(50, n):
        vb = vol_base[i]
        vr = vol_recent[i]
        if dd_24[i] <= -6.0 and vr > 1.5 * vb:
            out[i] = 3  # panic
        elif vb > 0.0 and vr > 1.6 * vb:
            out[i] = 2  # high_vol
        elif adx14[i] >= 22.0:
            out[i] = 1  # trend
        else:
            out[i] = 0  # flat
    return out


def compute_v2_regime_series(adx14: np.ndarray, natr_pct_rank: np.ndarray, bb_width_pct_rank: np.ndarray) -> np.ndarray:
    """Улучшенная 4-режимная разметка (0=LOW_VOL_RANGE, 1=TRENDING, 2=HIGH_VOL_SPIKE, 3=TRANSITIONAL)."""
    n = len(adx14)
    out = np.full(n, 3, dtype=np.int8)  # TRANSITIONAL по умолчанию
    is_spike = natr_pct_rank >= 80.0
    is_trend = (~is_spike) & (adx14 >= 25.0)
    is_range = (~is_spike) & (adx14 < 20.0) & (natr_pct_rank <= 50.0) & (bb_width_pct_rank <= 55.0)
    out[is_range] = 0
    out[is_trend] = 1
    out[is_spike] = 2
    return out


def compute_macro_1d_phase(
    ts_1h: np.ndarray, o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Строго каузальная макрофаза на дневном ТФ (`1d`):
      1  = bull_trend   (EMA50 > EMA200 и Close > EMA50, без экстремальной паники)
     -1  = bear_trend   (EMA50 < EMA200 и Close < EMA50)
      2  = macro_stress (30d реализованная волатильность > 85-го перцентиля за 365д ИЛИ 7d просадка <= -15%)
      0  = sideways     (переходная/боковик)
    Возвращает (macro_phase_1h, d1_trend_dir_1h).
    """
    _, _, _, _, d_c, idx_1d = resample_ohlc_causal(ts_1h, o, h, l, c, 24)
    nd = len(d_c)
    d_phase = np.zeros(nd, dtype=np.int8)
    d_dir = np.zeros(nd, dtype=np.int8)
    if nd >= 60:
        e50 = ema_np(d_c, 50)
        e200 = ema_np(d_c, 200)
        lret = np.diff(np.log(np.maximum(d_c, 1e-12)), prepend=np.log(max(d_c[0], 1e-12)))
        vol30 = rolling_std_np(lret, 30, ddof=1) * math.sqrt(365.0)
        vol30 = np.nan_to_num(vol30, nan=0.5)
        vol_rank = rolling_percentile_rank(vol30, min(365, max(60, nd // 2)))
        ret7 = np.zeros(nd, dtype=np.float64)
        ret7[7:] = d_c[7:] / np.maximum(d_c[:-7], 1e-12) - 1.0
        for k in range(50, nd):
            if vol_rank[k] >= 85.0 or ret7[k] <= -0.15:
                d_phase[k] = 2  # macro_stress
            elif k >= 200 and e50[k] > e200[k] * 1.01 and d_c[k] > e50[k]:
                d_phase[k] = 1  # bull_trend
            elif k >= 200 and e50[k] < e200[k] * 0.99 and d_c[k] < e50[k]:
                d_phase[k] = -1  # bear_trend
            elif k < 200:
                # До накопления 200 дней — простая оценка по EMA20/EMA50
                e20_k = float(ema_np(d_c[:k + 1], 20)[-1])
                if e20_k > e50[k] * 1.015 and d_c[k] > e50[k]:
                    d_phase[k] = 1
                elif e20_k < e50[k] * 0.985 and d_c[k] < e50[k]:
                    d_phase[k] = -1
            if e50[k] > 0:
                if d_c[k] > e50[k] * 1.005:
                    d_dir[k] = 1
                elif d_c[k] < e50[k] * 0.995:
                    d_dir[k] = -1

    phase_1h = np.where(idx_1d >= 0, d_phase[np.maximum(idx_1d, 0)], 0).astype(np.int8)
    dir_1h = np.where(idx_1d >= 0, d_dir[np.maximum(idx_1d, 0)], 0).astype(np.int8)
    return phase_1h, dir_1h


def compute_mtf_4h_trend(ts_1h: np.ndarray, o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Точное совпадение с TradingEngine._mtf_trend: 4h EMA20/EMA50 с порогом ±0.2% (строго по закрытым 4h барам)."""
    _, _, _, _, c4, idx_4h = resample_ohlc_causal(ts_1h, o, h, l, c, 4)
    n4 = len(c4)
    t4 = np.zeros(n4, dtype=np.int8)
    if n4 >= 55:
        e20 = ema_np(c4, 20)
        e50 = ema_np(c4, 50)
        ratio = np.where(e50 > 0, e20 / e50 - 1.0, 0.0)
        t4[ratio > 0.002] = 1
        t4[ratio < -0.002] = -1
        t4[:54] = 0
    return np.where(idx_4h >= 0, t4[np.maximum(idx_4h, 0)], 0).astype(np.int8)


def align_asof(target_ts: np.ndarray, src_ts: np.ndarray, src_val: np.ndarray, default: float = 0.0) -> np.ndarray:
    """Выравнивает временной ряд (например, 8h funding) к 1h барам строго каузально (последнее известное <= bar close)."""
    if len(src_ts) == 0:
        return np.full(len(target_ts), default, dtype=np.float64)
    idx = np.searchsorted(src_ts, target_ts, side="right") - 1
    out = np.full(len(target_ts), default, dtype=np.float64)
    valid = idx >= 0
    out[valid] = src_val[idx[valid]]
    return out


def align_exact(target_ts: np.ndarray, src_ts: np.ndarray, src_val: np.ndarray, default: float = np.nan) -> np.ndarray:
    """Точное совпадение по timestamp (например, Spot 1h или PremiumIndex 1h к Futures 1h)."""
    out = np.full(len(target_ts), default, dtype=np.float64)
    if len(src_ts) == 0:
        return out
    idx = np.searchsorted(src_ts, target_ts)
    in_bounds = idx < len(src_ts)
    matched = np.zeros(len(target_ts), dtype=bool)
    matched[in_bounds] = src_ts[idx[in_bounds]] == target_ts[in_bounds]
    out[matched] = src_val[idx[matched]]
    return out


@dataclass
class AssetData:
    symbol: str
    dataset: str  # "futures_um" или "spot"
    ts: np.ndarray          # int64 UTC ms
    o: np.ndarray
    h: np.ndarray
    l: np.ndarray
    c: np.ndarray
    v: np.ndarray
    qv: np.ndarray
    # Индикаторы
    atr14: np.ndarray
    natr: np.ndarray
    natr_rank: np.ndarray
    adx14: np.ndarray
    rsi14: np.ndarray
    ema12: np.ndarray
    ema20: np.ndarray
    ema26: np.ndarray
    ema36: np.ndarray
    ema50: np.ndarray
    ema100: np.ndarray
    macd_hist: np.ndarray
    bb_lo: np.ndarray
    bb_mid: np.ndarray
    bb_hi: np.ndarray
    bb_width: np.ndarray
    bb_width_rank: np.ndarray
    don20_lo: np.ndarray
    don20_hi: np.ndarray
    don40_lo: np.ndarray
    don40_hi: np.ndarray
    don55_lo: np.ndarray
    don55_hi: np.ndarray
    # Режимы и старшие ТФ
    mtf_4h: np.ndarray
    bot_regime: np.ndarray
    v2_regime: np.ndarray
    macro_1d: np.ndarray
    d1_dir: np.ndarray
    # Косвенные рыночные признаки (Futures + Spot + Funding + Premium + Orderflow)
    funding_rate: np.ndarray    # последняя известная ставка 8h (например, 0.0001)
    funding_event: np.ndarray   # ставка в момент фактического 8h списания/начисления (0 в остальные часы)
    funding_z: np.ndarray       # z-score фандинга за 30д
    basis_bps: np.ndarray       # базис перп vs спот в б.п. (из premiumIndex или fut/spot)
    basis_z: np.ndarray         # z-score базиса за 30д
    spot_vol_share: np.ndarray  # доля спотового объёма: spot_qv / (spot_qv + fut_qv), NaN если спота нет
    taker_imb: np.ndarray       # (2 * taker_buy_qv / qv - 1) в [-1, +1]
    cvd_24h: np.ndarray         # 24h скользящий средний перекос агрессивных покупок
    # Временные атрибуты (UTC)
    hour_utc: np.ndarray        # 0..23
    dow_utc: np.ndarray         # 0=Mon..6=Sun
    year_utc: np.ndarray        # 2017..2026


def load_asset(symbol: str, dataset: str = "futures_um", tf: str = "1h") -> Optional[AssetData]:
    """Загружает .npz архивы монеты и строит полный пакет каузальных признаков."""
    bsym = to_bsym(symbol)
    main_path = HISTORY_DIR / dataset / f"{bsym}_{tf}.npz"
    if not main_path.exists():
        return None
    raw = np.load(main_path)
    ts = raw["ts"].astype(np.int64)
    o = raw["o"].astype(np.float64)
    h = raw["h"].astype(np.float64)
    l = raw["l"].astype(np.float64)
    c = raw["c"].astype(np.float64)
    v = raw["v"].astype(np.float64)
    qv = raw["qv"].astype(np.float64)
    tbqv = raw["tbqv"].astype(np.float64)

    n = len(ts)
    if n < 300:
        return None

    # Базовые индикаторы
    atr14 = atr_series_np(h, l, c, 14)
    natr = np.where(c > 0, atr14 / c, 0.0)
    natr_rank = rolling_percentile_rank(natr, min(720, max(168, n // 4)))
    adx14 = adx_series_np(h, l, c, 14)
    rsi14 = rsi_np(c, 14)
    ema12 = ema_np(c, 12)
    ema20 = ema_np(c, 20)
    ema26 = ema_np(c, 26)
    ema36 = ema_np(c, 36)
    ema50 = ema_np(c, 50)
    ema100 = ema_np(c, 100)
    macd_line = ema12 - ema26
    macd_sig = ema_np(macd_line, 9)
    macd_hist = macd_line - macd_sig

    bb_mid = sma_np(c, 20)
    bb_std = rolling_std_np(c, 20, ddof=0)
    bb_lo = bb_mid - 2.0 * bb_std
    bb_hi = bb_mid + 2.0 * bb_std
    bb_width = np.where((bb_mid > 0) & np.isfinite(bb_std), (4.0 * bb_std) / bb_mid, 0.0)
    bb_width_rank = rolling_percentile_rank(bb_width, min(720, max(168, n // 4)))

    don20_lo, don20_hi = donchian_np(h, l, 20)
    don40_lo, don40_hi = donchian_np(h, l, 40)
    don55_lo, don55_hi = donchian_np(h, l, 55)

    # Старшие ТФ и режимы
    mtf_4h = compute_mtf_4h_trend(ts, o, h, l, c)
    bot_regime = compute_bot_regime_series(c, adx14)
    v2_regime = compute_v2_regime_series(adx14, natr_rank, bb_width_rank)
    macro_1d, d1_dir = compute_macro_1d_phase(ts, o, h, l, c)

    # Косвенный признак 1: Taker Buy Imbalance (агрессивный поток ордеров внутри свечи)
    taker_imb = np.where(qv > 0, np.clip(2.0 * (tbqv / np.maximum(qv, 1e-12)) - 1.0, -1.0, 1.0), 0.0)
    cvd_24h = np.nan_to_num(sma_np(taker_imb, 24), nan=0.0)

    # Косвенный признак 2: Исторический 8h Funding Rate
    funding_rate = np.zeros(n, dtype=np.float64)
    funding_event = np.zeros(n, dtype=np.float64)
    f_path = HISTORY_DIR / "funding_rate" / f"{bsym}.npz"
    if f_path.exists():
        fr = np.load(f_path)
        fts = fr["ts"].astype(np.int64)
        frate = fr["rate"].astype(np.float64)
        # Последний известный фандинг к моменту закрытия 1h бара
        funding_rate = align_asof(ts + 3_600_000, fts, frate, default=0.0)
        # Точное попадание на 8h час расчёта (округляем fts к ближайшему часу)
        fts_hour = (fts // 3_600_000) * 3_600_000
        funding_event = align_exact(ts, fts_hour, frate, default=0.0)
    funding_z = rolling_zscore(funding_rate, min(720, max(168, n // 4)))

    # Косвенный признак 3: Спот vs Фьючерс (доля объёма спота + резервный расчёт базиса)
    spot_vol_share = np.full(n, np.nan, dtype=np.float64)
    spot_basis_bps = np.full(n, np.nan, dtype=np.float64)
    spot_path = HISTORY_DIR / "spot" / f"{bsym}_{tf}.npz"
    if dataset == "futures_um" and spot_path.exists():
        sp = np.load(spot_path)
        sp_ts = sp["ts"].astype(np.int64)
        sp_c = align_exact(ts, sp_ts, sp["c"].astype(np.float64), default=np.nan)
        sp_qv = align_exact(ts, sp_ts, sp["qv"].astype(np.float64), default=np.nan)
        valid_vol = np.isfinite(sp_qv) & ((sp_qv + qv) > 0)
        spot_vol_share[valid_vol] = sp_qv[valid_vol] / (sp_qv[valid_vol] + qv[valid_vol])
        valid_px = np.isfinite(sp_c) & (sp_c > 0)
        spot_basis_bps[valid_px] = (c[valid_px] / sp_c[valid_px] - 1.0) * 1e4

    # Косвенный признак 4: Базис перп vs спот в б.п. (приоритет — точный (fut/spot - 1)*1e4 с полным покрытием +/-)
    basis_bps = np.zeros(n, dtype=np.float64)
    has_spot_basis = np.isfinite(spot_basis_bps)
    basis_bps[has_spot_basis] = spot_basis_bps[has_spot_basis]
    p_path = HISTORY_DIR / "premium_index" / f"{bsym}_{tf}.npz"
    if p_path.exists():
        pm = np.load(p_path)
        pm_c = align_exact(ts, pm["ts"].astype(np.int64), pm["c"].astype(np.float64), default=np.nan)
        fill_pm = (~has_spot_basis) & np.isfinite(pm_c)
        basis_bps[fill_pm] = pm_c[fill_pm] * 1e4
    basis_z = rolling_zscore(basis_bps, min(720, max(168, n // 4)))

    # Временные метки (UTC)
    sec = ts // 1000
    hour_utc = ((sec // 3600) % 24).astype(np.int8)
    # 1970-01-01 был четверг (dow=3)
    dow_utc = (((sec // 86400) + 3) % 7).astype(np.int8)
    # Год UTC через быстрый расчёт по дням
    dt_days = (sec // 86400).astype("datetime64[D]")
    year_utc = (dt_days.astype("datetime64[Y]").astype(np.int64) + 1970).astype(np.int16)

    return AssetData(
        symbol=symbol, dataset=dataset, ts=ts, o=o, h=h, l=l, c=c, v=v, qv=qv,
        atr14=atr14, natr=natr, natr_rank=natr_rank, adx14=adx14, rsi14=rsi14,
        ema12=ema12, ema20=ema20, ema26=ema26, ema36=ema36, ema50=ema50, ema100=ema100,
        macd_hist=macd_hist, bb_lo=bb_lo, bb_mid=bb_mid, bb_hi=bb_hi,
        bb_width=bb_width, bb_width_rank=bb_width_rank,
        don20_lo=don20_lo, don20_hi=don20_hi, don40_lo=don40_lo, don40_hi=don40_hi,
        don55_lo=don55_lo, don55_hi=don55_hi,
        mtf_4h=mtf_4h, bot_regime=bot_regime, v2_regime=v2_regime,
        macro_1d=macro_1d, d1_dir=d1_dir,
        funding_rate=funding_rate, funding_event=funding_event, funding_z=funding_z,
        basis_bps=basis_bps, basis_z=basis_z, spot_vol_share=spot_vol_share,
        taker_imb=taker_imb, cvd_24h=cvd_24h,
        hour_utc=hour_utc, dow_utc=dow_utc, year_utc=year_utc,
    )


def compute_btc_vol_scalar(btc: AssetData, target_annual_vol: float = 0.20) -> np.ndarray:
    """Точное воспроизведение TradingEngine._update_vol_targeting() (48h реализованная волатильность BTC)."""
    n = len(btc.c)
    out = np.ones(n, dtype=np.float64)
    if n < 50:
        return out
    lret = np.diff(np.log(np.maximum(btc.c, 1e-12)))
    win = np.lib.stride_tricks.sliding_window_view(lret, 48)
    ann_vol = np.std(win, axis=1, ddof=1) * math.sqrt(365.0 * 24.0)
    safe = np.where(ann_vol > 1e-6, target_annual_vol / ann_vol, 1.0)
    out[48:] = np.clip(safe, 0.35, 1.25)
    return out
