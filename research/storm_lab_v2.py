"""Раунд 2 лаборатории штормовых стратегий (институциональная логика вместо наивной ловли ножей).

Проверяет строго бар-за-баром на 7-летнем архиве (Train 2020-24, WF_OOS 2025-26Q1, Holdout 2026-05+, Full15):
  1. `cascade_ignition` — вход в момент ПОДЖИГА каскада (когда BTC пробивает 48h лоу/хай,
     но `macro_stress` ещё НЕ включился: толпа в плече, ликвидации только начинаются).
     Проверяем обе стороны и отдельно `short_only`.
  2. `dead_cat_short` — институциональный "Sell the Rip" в медвежьем рынке / шторме (`macro_stress` или `BEAR`):
     не шортим дно красной свечи, а ждём отскок дохлой кошки к EMA20/EMA50 и шортим слом отскока.
  3. `post_flush_reclaim` — двухэтапный подтверждённый разворот ПОСЛЕ капитуляции (не ловля ножа на лету!):
     3..24ч назад был экстремальный пролив (<= -2.6 ATR + паника базиса/фандинга),
     а СЕЙЧАС цена вернулась выше EMA20 с более высоким минимумом и потоком покупок.
  4. `xsec_stress_short_only` — в `macro_stress` отключаем LONG-ногу у `cross_sectional_momentum`,
     чтобы при обвале BTC на -23% не ловить стопы в лонгах по "менее падающим" альтам.
  5. Портфельная сборка с калибровкой капитала (`Vol35_Risk1.0`, `max_pos=4/5`, `notional_cap=0.25/0.35`).

Запуск:
    python -m research.storm_lab_v2
"""
from __future__ import annotations

import json
import logging
import math
import sys
import time
from collections import deque
from datetime import datetime, timezone

import numpy as np

from .backtester import StrategySignalSpec, build_cross_sectional_signals, generate_strategy_signals
from .features import AssetData, align_asof, compute_btc_vol_scalar, donchian_np, load_asset
from .meso_cycles import MesoCycleSeries, compute_meso_cycles
from .portfolio_sim import (
    ALTS_10,
    HOLDOUT_END,
    HOLDOUT_START,
    MANIFEST_PATH,
    REPORTS_DIR,
    TRAIN_END,
    TRAIN_START,
    WF_OOS_END,
    WF_OOS_START,
    OpenPos,
    md_table,
)
from .storm_lab import build_cascade_breakdown_signals

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("research.storm_lab_v2")


def build_dead_cat_short_signals(
    perp_assets: dict[str, AssetData], btc: AssetData
) -> dict[str, StrategySignalSpec]:
    """Sell the Rip: шорт слома отскока дохлой кошки в медвежьем/штормовом рынке."""
    btc_bear_or_stress = (btc.macro_1d == -1) | (btc.macro_1d == 2)
    out: dict[str, StrategySignalSpec] = {}
    for sym, a in perp_assets.items():
        n = len(a.c)
        sig = np.zeros(n, dtype=np.int8)
        b_bear = align_asof(a.ts, btc.ts, btc_bear_or_stress.astype(np.float64), 0.0) > 0.5

        # Цена была в нисходящем тренде (4h вниз, EMA20 < EMA50)
        downtrend = (a.mtf_4h < 0) & (a.ema20 < a.ema50)
        # Отскок к EMA20 или выше за последние 3 бара
        touched_ema = (a.h >= a.ema20 * 0.997)
        touched_recent = touched_ema.copy()
        touched_recent[1:] |= touched_ema[:-1]
        touched_recent[2:] |= touched_ema[:-2]
        rsi_bounced = a.rsi14 >= 42.0
        rsi_bounced[1:] |= (a.rsi14[:-1] >= 46.0)

        # Слом отскока: красная свеча, закрытие ниже EMA20 и EMA50, продавцы вернулись, не перепродано
        rejection = (a.c < a.o) & (a.c < a.ema20) & (a.c < a.ema50) & (a.taker_imb < -0.06) & (a.rsi14 > 30.0)
        sh = b_bear & downtrend & touched_recent & rsi_bounced & rejection
        sig[sh] = -1
        sig[:100] = 0
        out[sym] = StrategySignalSpec("dead_cat_short", sig, stop_atr_mult=2.2, take_atr_mult=4.4, horizon_bars=36, n_params=4)
    return out


def build_post_flush_reclaim_signals(perp_assets: dict[str, AssetData]) -> dict[str, StrategySignalSpec]:
    """Двухэтапный разворот ПОСЛЕ капитуляции (подтверждённый возврат выше EMA20, без ловли ножа)."""
    out: dict[str, StrategySignalSpec] = {}
    for sym, a in perp_assets.items():
        n = len(a.c)
        sig = np.zeros(n, dtype=np.int8)
        atr_safe = np.maximum(a.atr14, 1e-12)
        dist_ema = (a.c - a.ema20) / atr_safe
        deriv_panic = (a.basis_z <= -1.2) | (a.funding_z <= -1.2) | (a.funding_rate <= -0.0001)
        flush_bar = (dist_ema <= -2.5) & deriv_panic

        # Скользящее окно: был ли flush 3..24 бара назад (O(N) через cumsum)
        cs = np.concatenate([[0], np.cumsum(flush_bar.astype(np.int32))])
        had_flush = np.zeros(n, dtype=bool)
        for i in range(25, n):
            had_flush[i] = (cs[i - 2] - cs[i - 25]) > 0

        # Свеча подтверждения: возврат выше EMA20 (пересечение снизу вверх или закрепление), зелёная свеча, поток вверх
        prev_below = np.roll(a.c < a.ema20, 1)
        prev_below[0] = False
        reclaim = (a.c > a.ema20) & prev_below & (a.c > a.o) & (a.taker_imb > 0.06) & (a.rsi14 < 65.0)
        lg = had_flush & reclaim
        sig[lg] = 1
        sig[:120] = 0
        out[sym] = StrategySignalSpec("post_flush_reclaim", sig, stop_atr_mult=2.2, take_atr_mult=4.5, horizon_bars=48, n_params=4)
    return out


def build_high_beta_crash_short_signals(
    perp_assets: dict[str, AssetData], btc: AssetData
) -> dict[str, StrategySignalSpec]:
    """Шорт слабейших альтов при подтверждённом штормовом пробое BTC (48h Donchian + 4h медведь)."""
    btc_lo48, _ = donchian_np(btc.h, btc.l, 48)
    btc_ret24 = np.zeros(len(btc.c), dtype=np.float64)
    btc_ret24[24:] = btc.c[24:] / np.maximum(btc.c[:-24], 1e-12) - 1.0
    # Сильный слом BTC, когда тренд 4h уже вниз
    btc_crash = ((btc.c < btc_lo48) & (btc_lo48 > 0) & (btc.mtf_4h < 0)) | (btc_ret24 <= -0.05)

    out: dict[str, StrategySignalSpec] = {}
    for sym, a in perp_assets.items():
        n = len(a.c)
        sig = np.zeros(n, dtype=np.int8)
        b_cr = align_asof(a.ts, btc.ts, btc_crash.astype(np.float64), 0.0) > 0.5
        b_r24 = align_asof(a.ts, btc.ts, btc_ret24, 0.0)
        a_r24 = np.zeros(n, dtype=np.float64)
        a_r24[24:] = a.c[24:] / np.maximum(a.c[:-24], 1e-12) - 1.0
        # Альт слабее BTC (падает быстрее), тренд 4h вниз, фандинг ещё не глубоко отрицательный, RSI > 26
        sh = (
            b_cr
            & (a_r24 < b_r24 - 0.015)
            & (a.mtf_4h < 0)
            & (a.c < a.ema20)
            & (a.taker_imb < -0.10)
            & (a.funding_rate >= -0.00015)
            & (a.rsi14 > 26.0)
        )
        sig[sh] = -1
        sig[:100] = 0
        out[sym] = StrategySignalSpec("crash_weak_short", sig, stop_atr_mult=2.5, take_atr_mult=5.0, horizon_bars=36, n_params=4)
    return out


def run_v2_sim(
    symbols: list[str],
    perp_assets: dict[str, AssetData],
    perp_sigs: dict[str, dict[str, StrategySignalSpec]],
    btc: AssetData,
    meso: MesoCycleSeries,
    start_ts: int,
    end_ts: int,
    *,
    sleeves: list[tuple[str, float]],
    target_annual_vol: float = 0.35,
    risk_per_trade_pct: float = 1.0,
    max_positions: int = 4,
    max_same_dir: int = 2,
    notional_cap_frac: float = 0.25,
    cb_dd_24h: float = 3.5,
    xsec_stress_short_only: bool = False,
    cascade_no_stress: bool = True,
    cascade_short_only: bool = False,
) -> dict:
    btc_vs = compute_btc_vol_scalar(btc, target_annual_vol=target_annual_vol)
    b_start = max(60, int(np.searchsorted(btc.ts, start_ts, side="left")))
    b_end = min(len(btc.ts) - 2, int(np.searchsorted(btc.ts, end_ts, side="left")))
    timeline = btc.ts[b_start:b_end + 1]
    n_bars = len(timeline)

    perp_idx = {}
    for sym in symbols:
        if sym not in perp_assets:
            continue
        a = perp_assets[sym]
        pos = np.searchsorted(a.ts, timeline)
        in_b = pos < len(a.ts)
        mapped = np.full(n_bars, -1, dtype=np.int32)
        ok = np.zeros(n_bars, dtype=bool)
        ok[in_b] = a.ts[pos[in_b]] == timeline[in_b]
        mapped[ok] = pos[ok]
        perp_idx[sym] = mapped

    p_entry_fee, p_entry_slip = 2.0 / 1e4, 1.0 / 1e4
    p_exit_fee, p_exit_slip = 5.0 / 1e4, 4.0 / 1e4
    p_tp_fee = 2.0 / 1e4

    realized_eq = 10_000.0
    positions: list[OpenPos] = []
    pnls_all: list[float] = []
    pnl_in_stress: list[float] = []
    pnl_by_strat: dict[str, list[float]] = {s: [] for s, _ in sleeves}
    next_id = 1
    eq_hist: deque[tuple[int, float]] = deque()
    stop_ts: deque[int] = deque()
    cb_until = 0
    pending: list[tuple[str, float, str, int, StrategySignalSpec, float, float, int]] = []
    mtm_curve = np.empty(n_bars, dtype=np.float64)

    for k in range(n_bars):
        t_ms = int(timeline[k])
        bi = b_start + k
        btc_macro = int(btc.macro_1d[bi])
        vscale_now = float(btc_vs[bi])

        if pending:
            cur_eq = realized_eq + sum(
                p.notional_init * p.rem_frac * p.side * (float(perp_assets[p.symbol].o[int(perp_idx[p.symbol][k])]) / p.entry_px - 1.0)
                for p in positions if int(perp_idx[p.symbol][k]) >= 0
            )
            for sid, sw, sym, side, sspec, rmult, a_prev, entry_mac in pending:
                if t_ms < cb_until or len(positions) >= max_positions:
                    continue
                if any(p.symbol == sym for p in positions):
                    continue
                if sum(1 for p in positions if p.side == side) >= max_same_dir:
                    continue
                ai = int(perp_idx[sym][k])
                if ai < 0:
                    continue
                a = perp_assets[sym]
                entry_px = float(a.o[ai]) * (1.0 + side * p_entry_slip)
                if entry_px <= 0 or a_prev <= 0:
                    continue
                stop_dist = a_prev * sspec.stop_atr_mult
                stop_px = entry_px - side * stop_dist
                if stop_px <= 0:
                    continue
                take_px = entry_px + side * a_prev * sspec.take_atr_mult if sspec.take_atr_mult > 0 else 0.0
                risk_usd = cur_eq * (risk_per_trade_pct * sw * rmult * vscale_now / 100.0)
                if risk_usd < 1.0:
                    continue
                stop_frac = stop_dist / entry_px
                notional = min(risk_usd / max(1e-5, stop_frac), cur_eq * notional_cap_frac)
                if notional < 10.0:
                    continue
                fee_in = notional * (p_entry_fee + p_entry_slip)
                realized_eq -= fee_in
                positions.append(OpenPos(
                    next_id, sym, sid, "perp", side, t_ms, entry_px, notional, 1.0, notional * stop_frac,
                    stop_px, take_px, t_ms + sspec.horizon_bars * 3_600_000,
                    "bot_trail", True, entry_px, entry_px, fees_usd=fee_in, entry_macro=entry_mac,
                ))
                next_id += 1
            pending.clear()

        still: list[OpenPos] = []
        for p in positions:
            ai = int(perp_idx[p.symbol][k])
            if ai < 0:
                still.append(p)
                continue
            a = perp_assets[p.symbol]
            bh, bl, bc = float(a.h[ai]), float(a.l[ai]), float(a.c[ai])
            p.bars_held += 1
            if p.side > 0:
                p.mfe_px, p.mae_px = max(p.mfe_px, bh), min(p.mae_px, bl)
            else:
                p.mfe_px, p.mae_px = min(p.mfe_px, bl), max(p.mae_px, bh)
            if p.bars_held > 1 and a.funding_event[ai] != 0.0:
                f_usd = (-p.side * float(a.funding_event[ai])) * (p.notional_init * p.rem_frac)
                p.funding_usd += f_usd
                realized_eq += f_usd

            closed = False
            reason = ""
            if (bl <= p.stop_px) if p.side > 0 else (bh >= p.stop_px):
                fill_px = p.stop_px * (1.0 - p.side * p_exit_slip)
                gross = p.notional_init * p.rem_frac * p.side * (fill_px / p.entry_px - 1.0)
                fee_out = p.notional_init * p.rem_frac * (p_exit_fee + p_exit_slip)
                p.realized_pnl_usd += gross
                p.fees_usd += fee_out
                realized_eq += gross - fee_out
                reason = "partial+trail" if p.partial_done else ("trailing_stop" if p.side * (p.stop_px - p.entry_px) > 0 else "stop")
                closed = True

            cur_atr = float(a.atr14[ai])
            if not closed and p.is_trend and not p.partial_done and cur_atr > 0:
                pt_px = p.entry_px + p.side * 2.5 * cur_atr
                if (bh >= pt_px) if p.side > 0 else (bl <= pt_px):
                    half = p.notional_init * 0.5
                    gross = half * p.side * (pt_px / p.entry_px - 1.0)
                    fee_out = half * p_tp_fee
                    p.realized_pnl_usd += gross
                    p.fees_usd += fee_out
                    realized_eq += gross - fee_out
                    p.rem_frac, p.partial_done, p.take_px = 0.5, True, 0.0

            if not closed and p.take_px > 0:
                if (bh >= p.take_px) if p.side > 0 else (bl <= p.take_px):
                    rem = p.notional_init * p.rem_frac
                    gross = rem * p.side * (p.take_px / p.entry_px - 1.0)
                    fee_out = rem * p_tp_fee
                    p.realized_pnl_usd += gross
                    p.fees_usd += fee_out
                    realized_eq += gross - fee_out
                    reason = "take_profit"
                    closed = True

            if not closed and cur_atr > 0:
                if p.side * (bc - p.entry_px) >= 1.5 * cur_atr:
                    be = p.entry_px * (1.0 + p.side * 0.0015)
                    if (p.side > 0 and be > p.stop_px) or (p.side < 0 and be < p.stop_px):
                        p.stop_px = be
                if p.is_trend and (p.partial_done or p.side * (p.mfe_px - p.entry_px) >= 2.0 * cur_atr):
                    tr = p.mfe_px - p.side * 2.5 * cur_atr
                    if (p.side > 0 and tr > p.stop_px) or (p.side < 0 and tr < p.stop_px):
                        p.stop_px = tr

            if not closed and (t_ms >= p.horizon_ts or k == n_bars - 1):
                fill_px = bc * (1.0 - p.side * p_exit_slip)
                rem = p.notional_init * p.rem_frac
                gross = rem * p.side * (fill_px / p.entry_px - 1.0)
                fee_out = rem * (p_exit_fee + p_exit_slip)
                p.realized_pnl_usd += gross
                p.fees_usd += fee_out
                realized_eq += gross - fee_out
                reason = "horizon"
                closed = True

            if closed:
                net_pnl = p.realized_pnl_usd - p.fees_usd + p.funding_usd
                pnls_all.append(net_pnl)
                pnl_by_strat[p.strategy_id].append(net_pnl)
                if p.entry_macro == 2:
                    pnl_in_stress.append(net_pnl)
                if reason == "stop" and net_pnl < 0:
                    stop_ts.append(t_ms)
            else:
                still.append(p)
        positions = still

        upnl = sum(
            p.notional_init * p.rem_frac * p.side * (float(perp_assets[p.symbol].c[int(perp_idx[p.symbol][k])]) / p.entry_px - 1.0)
            for p in positions if int(perp_idx[p.symbol][k]) >= 0
        )
        mtm = max(1.0, realized_eq + upnl)
        mtm_curve[k] = mtm
        cut = t_ms - 86_400_000
        while eq_hist and eq_hist[0][0] < cut:
            eq_hist.popleft()
        eq_hist.append((t_ms, mtm))
        while stop_ts and stop_ts[0] < cut:
            stop_ts.popleft()
        if t_ms >= cb_until:
            dd24 = (max(v for _, v in eq_hist) - mtm) / max(1.0, max(v for _, v in eq_hist)) * 100.0
            if dd24 >= cb_dd_24h or len(stop_ts) >= 4:
                cb_until = t_ms + 12 * 3_600_000

        if k == n_bars - 1 or t_ms < cb_until or len(positions) >= max_positions:
            continue

        mf7 = float(meso.mkt_fund_7d[bi])
        vr730, vr3090 = float(meso.vol_ratio_7_30[bi]), float(meso.vol_ratio_30_90[bi])
        busy = {p.symbol for p in positions}

        for sid, sw in sleeves:
            sdict = perp_sigs[sid]
            for sym in symbols:
                if sym in busy or sym not in sdict or sym not in perp_idx:
                    continue
                ai = int(perp_idx[sym][k])
                if ai < 80:
                    continue
                sspec = sdict[sym]
                side = int(sspec.directions[ai])
                if side == 0:
                    continue
                a = perp_assets[sym]
                atr_v = float(a.atr14[ai])
                if atr_v <= 0 or (atr_v * sspec.take_atr_mult / max(float(a.c[ai]), 1e-12)) * 1e4 < 21.0:
                    continue
                v2 = int(a.v2_regime[ai])

                if sid == "vol_squeeze_breakout":
                    m4 = int(a.mtf_4h[ai])
                    if (side > 0 and m4 < 0) or (side < 0 and m4 > 0):
                        continue
                    if btc_macro == 2:
                        continue
                    rmult = 1.0 if v2 in (0, 1) else (0.75 if v2 == 3 else 0.50)
                elif sid == "cross_sectional_momentum":
                    if btc_macro == 2:
                        if xsec_stress_short_only and side > 0:
                            continue
                        rmult = 0.50
                    elif v2 == 1:
                        rmult = 0.50 if btc_macro == 1 else 1.0
                    elif v2 == 3 and btc_macro == -1:
                        rmult = 0.75
                    else:
                        continue
                elif sid == "cascade_breakdown":
                    if cascade_no_stress and btc_macro == 2:
                        continue
                    if cascade_short_only and side > 0:
                        continue
                    rmult = 1.0
                else:
                    rmult = 1.0

                # Косвенные фильтры
                if side * float(a.taker_imb[ai]) < -0.45:
                    continue
                sp = float(a.spot_vol_share[ai])
                if np.isfinite(sp) and sp < 0.15:
                    continue
                if sid != "post_flush_reclaim":
                    if side * float(a.funding_rate[ai]) > 0.0005 or side * float(a.basis_z[ai]) > 2.2:
                        continue

                mm = 1.0
                if side < 0 and mf7 < -0.00005 and sid not in ("cascade_breakdown", "dead_cat_short", "crash_weak_short"):
                    mm *= 0.50
                if sid == "vol_squeeze_breakout" and vr730 < 0.85 and vr3090 < 0.90:
                    mm *= 1.25

                pending.append((sid, sw, sym, side, sspec, rmult * mm, atr_v, btc_macro))
                busy.add(sym)

    years = max(0.2, (timeline[-1] - timeline[0]) / (365.25 * 86_400_000.0))
    fin = float(mtm_curve[-1])
    ret = (fin / 10_000.0 - 1.0) * 100.0
    cagr = ((fin / 10_000.0) ** (1.0 / years) - 1.0) * 100.0 if fin > 0 else -100.0
    pk = np.maximum.accumulate(mtm_curve)
    dd = float(np.max((pk - mtm_curve) / np.maximum(pk, 1.0) * 100.0))
    deq = mtm_curve[::24]
    dr = np.diff(deq) / np.maximum(deq[:-1], 1.0) if len(deq) > 5 else np.array([])
    sd = float(np.std(dr, ddof=1)) if len(dr) > 2 else 0.0
    sh = (float(np.mean(dr)) / sd) * math.sqrt(365.0) if sd > 1e-12 else 0.0
    return {
        "ret": round(ret, 1), "cagr": round(cagr, 1), "dd": round(dd, 1),
        "sh": round(sh, 2), "n": len(pnls_all),
        "stress_pnl": round(float(sum(pnl_in_stress)), 0), "stress_n": len(pnl_in_stress),
    }


def main() -> None:
    t0 = time.time()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    all_syms = manifest["symbols"]
    perp_assets = {s: load_asset(s, "futures_um", "1h") for s in all_syms}
    perp_assets = {k: v for k, v in perp_assets.items() if v is not None}
    btc = perp_assets["BTC/USDT"]
    meso = compute_meso_cycles(perp_assets, btc)

    log.info("Генерация сигналов Раунда 2...")
    perp_sigs = {
        "vol_squeeze_breakout": {s: generate_strategy_signals(a, "vol_squeeze_breakout") for s, a in perp_assets.items()},
        "cross_sectional_momentum": build_cross_sectional_signals(perp_assets, z_thresh=1.1),
        "cascade_breakdown": build_cascade_breakdown_signals(perp_assets, btc),
        "dead_cat_short": build_dead_cat_short_signals(perp_assets, btc),
        "post_flush_reclaim": build_post_flush_reclaim_signals(perp_assets),
        "crash_weak_short": build_high_beta_crash_short_signals(perp_assets, btc),
    }

    solo_cases = [
        ("SOLO_cascade_ignition (no_stress, both)", [("cascade_breakdown", 1.0)], dict(cascade_no_stress=True, cascade_short_only=False)),
        ("SOLO_cascade_ignition (no_stress, short)", [("cascade_breakdown", 1.0)], dict(cascade_no_stress=True, cascade_short_only=True)),
        ("SOLO_dead_cat_short (bear+stress)", [("dead_cat_short", 1.0)], {}),
        ("SOLO_post_flush_reclaim (2-stage)", [("post_flush_reclaim", 1.0)], {}),
        ("SOLO_crash_weak_short (weak alts)", [("crash_weak_short", 1.0)], {}),
    ]

    solo_rows = []
    for name, sl, kw in solo_cases:
        tr = run_v2_sim(ALTS_10, perp_assets, perp_sigs, btc, meso, TRAIN_START, TRAIN_END, sleeves=sl, target_annual_vol=0.35, risk_per_trade_pct=1.0, **kw)
        wf = run_v2_sim(ALTS_10, perp_assets, perp_sigs, btc, meso, WF_OOS_START, WF_OOS_END, sleeves=sl, target_annual_vol=0.35, risk_per_trade_pct=1.0, **kw)
        ho = run_v2_sim(ALTS_10, perp_assets, perp_sigs, btc, meso, HOLDOUT_START, HOLDOUT_END, sleeves=sl, target_annual_vol=0.35, risk_per_trade_pct=1.0, **kw)
        f_wf = run_v2_sim(all_syms, perp_assets, perp_sigs, btc, meso, WF_OOS_START, WF_OOS_END, sleeves=sl, target_annual_vol=0.35, risk_per_trade_pct=1.0, **kw)
        solo_rows.append([
            name,
            f"{tr['ret']:+.1f}% (DD {tr['dd']}%, Sh {tr['sh']}, n={tr['n']})",
            f"{wf['ret']:+.1f}% (DD {wf['dd']}%, Sh {wf['sh']}, n={wf['n']})",
            f"{ho['ret']:+.1f}% (DD {ho['dd']}%, Sh {ho['sh']}, n={ho['n']})",
            f"Full15 WF:{f_wf['ret']:+.1f}% | Stress Tr:{tr['stress_pnl']:+.0f}$ WF:{wf['stress_pnl']:+.0f}$",
        ])

    base_sl = [("vol_squeeze_breakout", 0.60), ("cross_sectional_momentum", 0.40)]
    port_cases = [
        ("0_v3.0.1_Base (vol20, r0.75, cap25)", ALTS_10, base_sl, dict(target_annual_vol=0.20, risk_per_trade_pct=0.75, max_positions=4, max_same_dir=2, notional_cap_frac=0.25, cb_dd_24h=2.5)),
        ("1_Vol35_r1.0_cap25 (base)", ALTS_10, base_sl, dict(target_annual_vol=0.35, risk_per_trade_pct=1.0, max_positions=4, max_same_dir=2, notional_cap_frac=0.25, cb_dd_24h=3.5)),
        ("2_Vol35_r1.0_cap35_pos5 (base)", ALTS_10, base_sl, dict(target_annual_vol=0.35, risk_per_trade_pct=1.0, max_positions=5, max_same_dir=3, notional_cap_frac=0.35, cb_dd_24h=4.0)),
        ("3_Base + XSecStressShortOnly (v35)", ALTS_10, base_sl, dict(target_annual_vol=0.35, risk_per_trade_pct=1.0, max_positions=4, max_same_dir=2, notional_cap_frac=0.25, cb_dd_24h=3.5, xsec_stress_short_only=True)),
        ("4_Base + CascadeIgnition(30%) (v35)", ALTS_10, [("vol_squeeze_breakout", 0.50), ("cross_sectional_momentum", 0.35), ("cascade_breakdown", 0.30)], dict(target_annual_vol=0.35, risk_per_trade_pct=1.0, max_positions=5, max_same_dir=2, notional_cap_frac=0.30, cb_dd_24h=3.5, cascade_no_stress=True)),
        ("5_Base + DeadCatShort(30%) (v35)", ALTS_10, [("vol_squeeze_breakout", 0.55), ("cross_sectional_momentum", 0.35), ("dead_cat_short", 0.30)], dict(target_annual_vol=0.35, risk_per_trade_pct=1.0, max_positions=5, max_same_dir=2, notional_cap_frac=0.30, cb_dd_24h=3.5)),
        ("6_Base + PostFlush(30%) (v35)", ALTS_10, [("vol_squeeze_breakout", 0.55), ("cross_sectional_momentum", 0.35), ("post_flush_reclaim", 0.30)], dict(target_annual_vol=0.35, risk_per_trade_pct=1.0, max_positions=5, max_same_dir=2, notional_cap_frac=0.30, cb_dd_24h=3.5)),
        ("7_Base + CrashWeak(30%) (v35)", ALTS_10, [("vol_squeeze_breakout", 0.55), ("cross_sectional_momentum", 0.35), ("crash_weak_short", 0.30)], dict(target_annual_vol=0.35, risk_per_trade_pct=1.0, max_positions=5, max_same_dir=2, notional_cap_frac=0.30, cb_dd_24h=3.5)),
        ("F1_Full15_Vol35_r1.0_cap25", all_syms, base_sl, dict(target_annual_vol=0.35, risk_per_trade_pct=1.0, max_positions=4, max_same_dir=2, notional_cap_frac=0.25, cb_dd_24h=3.5)),
        ("F2_Full15_Vol35_r1.0_cap35_pos5", all_syms, base_sl, dict(target_annual_vol=0.35, risk_per_trade_pct=1.0, max_positions=5, max_same_dir=3, notional_cap_frac=0.35, cb_dd_24h=4.0)),
        ("F3_Full15 + XSecStressShortOnly", all_syms, base_sl, dict(target_annual_vol=0.35, risk_per_trade_pct=1.0, max_positions=4, max_same_dir=2, notional_cap_frac=0.25, cb_dd_24h=3.5, xsec_stress_short_only=True)),
        ("F4_Full15 + CascadeIgnition", all_syms, [("vol_squeeze_breakout", 0.50), ("cross_sectional_momentum", 0.35), ("cascade_breakdown", 0.30)], dict(target_annual_vol=0.35, risk_per_trade_pct=1.0, max_positions=5, max_same_dir=2, notional_cap_frac=0.30, cb_dd_24h=3.5, cascade_no_stress=True)),
        ("F5_Full15 + DeadCatShort", all_syms, [("vol_squeeze_breakout", 0.55), ("cross_sectional_momentum", 0.35), ("dead_cat_short", 0.30)], dict(target_annual_vol=0.35, risk_per_trade_pct=1.0, max_positions=5, max_same_dir=2, notional_cap_frac=0.30, cb_dd_24h=3.5)),
        ("F6_Full15 + PostFlush", all_syms, [("vol_squeeze_breakout", 0.55), ("cross_sectional_momentum", 0.35), ("post_flush_reclaim", 0.30)], dict(target_annual_vol=0.35, risk_per_trade_pct=1.0, max_positions=5, max_same_dir=2, notional_cap_frac=0.30, cb_dd_24h=3.5)),
    ]

    port_rows = []
    for name, syms, sl, kw in port_cases:
        tr = run_v2_sim(syms, perp_assets, perp_sigs, btc, meso, TRAIN_START, TRAIN_END, sleeves=sl, **kw)
        wf = run_v2_sim(syms, perp_assets, perp_sigs, btc, meso, WF_OOS_START, WF_OOS_END, sleeves=sl, **kw)
        ho = run_v2_sim(syms, perp_assets, perp_sigs, btc, meso, HOLDOUT_START, HOLDOUT_END, sleeves=sl, **kw)
        port_rows.append([
            name,
            f"{tr['ret']:+.1f}% (CAGR {tr['cagr']:+.1f}%, DD {tr['dd']}%, Sh {tr['sh']})",
            f"{wf['ret']:+.1f}% (CAGR {wf['cagr']:+.1f}%, DD {wf['dd']}%, Sh {wf['sh']})",
            f"{ho['ret']:+.1f}% (DD {ho['dd']}%, Sh {ho['sh']})",
            f"Tr:{tr['stress_pnl']:+.0f}$ WF:{wf['stress_pnl']:+.0f}$ HO:{ho['stress_pnl']:+.0f}$",
        ])

    lines = [
        f"# Раунд 2: Институциональные штормовые стратегии и капитал ({datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')})",
        "",
        "## 1. Соло-экзамен (при Vol35, risk 1.0%)",
        "",
        md_table(["Стратегия (соло)", "Train (2020–24)", "WF_OOS (2025–26Q1)", "HOLDOUT (2026-05+)", "Контроль и Stress"], solo_rows),
        "",
        "## 2. Портфельная интеграция и контроль Full15",
        "",
        md_table(["Портфель", "Train (2020–24)", "WF_OOS (2025–26Q1)", "HOLDOUT (2026-05+)", "PnL в Macro Stress"], port_rows),
        "",
    ]
    out_path = REPORTS_DIR / "storm_lab_v2_report.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    log.info("Готово за %.1f сек -> %s", time.time() - t0, out_path)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
