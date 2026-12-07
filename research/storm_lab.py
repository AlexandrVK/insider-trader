"""Лаборатория штормовых стратегий и эффективности капитала (7-летний архив 2020–2026).

Проверяет строго бар-за-баром (Train 2020-24, WF_OOS 2025-26Q1, Holdout 2026-05+, контроль Full15):
  1. `cascade_breakdown_short` — Фаза 1 обвала (начало каскада ликвидаций: BTC пробил 48h лоу,
     фандинг ещё >= -0.0001 — толпа в лонгах, агрессивный слив taker_imb < -0.15, RSI > 28).
  2. `liquidation_flush_rebound` — Фаза 2 обвала (капитуляция и V-отскок: цена < EMA20 - 2.8 ATR,
     RSI < 26, дисконт базиса/фандинга basis_z < -1.5 или funding_z < -1.5 + свеча разворота потока;
     и зеркально — параболический перегрев вверх).
  3. `storm_pair_hedge` — в `macro_stress` рыночно-нейтральный парный вход `cross_sectional`
     (одновременно 1 LONG + 1 SHORT) без урезания риска до 0.13%.
  4. Калибровка `target_annual_vol` (0.20 vs 0.35 vs 0.45) и риска (0.75% vs 1.0% vs 1.25%)
     для достижения CAGR значительно выше Earn при контроле MtM MaxDD < 15%.

Запуск:
    python -m research.storm_lab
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
    WAVES,
    WF_OOS_END,
    WF_OOS_START,
    OpenPos,
    md_table,
)

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("research.storm_lab")


def build_cascade_breakdown_signals(
    perp_assets: dict[str, AssetData], btc: AssetData
) -> dict[str, StrategySignalSpec]:
    """Фаза 1 обвала: каскадный пробой вниз (только когда толпа ещё в лонгах и нет перепроданности)."""
    # BTC 48h лоу и 12h падение
    btc_lo48, btc_hi48 = donchian_np(btc.h, btc.l, 48)
    btc_ret12 = np.zeros(len(btc.c), dtype=np.float64)
    btc_ret12[12:] = btc.c[12:] / np.maximum(btc.c[:-12], 1e-12) - 1.0
    btc_dump = ((btc.c < btc_lo48) & (btc_lo48 > 0)) | (btc_ret12 <= -0.04)
    btc_pump = ((btc.c > btc_hi48) & (btc_hi48 > 0)) | (btc_ret12 >= 0.04)

    out: dict[str, StrategySignalSpec] = {}
    for sym, a in perp_assets.items():
        n = len(a.c)
        sig = np.zeros(n, dtype=np.int8)
        lo24, hi24 = donchian_np(a.h, a.l, 24)
        b_dump = align_asof(a.ts, btc.ts, btc_dump.astype(np.float64), 0.0) > 0.5
        b_pump = align_asof(a.ts, btc.ts, btc_pump.astype(np.float64), 0.0) > 0.5

        # Шорт начала каскада:
        # 1) BTC ломает 48h дно или падает >= 4% за 12ч
        # 2) Альт пробивает свой 24h лоу
        # 3) Агрессивный слив (taker_imb < -0.12)
        # 4) Фандинг ещё >= -0.0001 (толпа НЕ капитулировала, топливо для ликвидаций есть!)
        # 5) RSI > 28 (не входим на самом дне перепроданности) и 4h тренд не вверх
        sh = (
            b_dump
            & (a.c < lo24) & (lo24 > 0)
            & (a.taker_imb < -0.12)
            & (a.funding_rate >= -0.0001)
            & (a.rsi14 > 28.0)
            & (a.mtf_4h <= 0)
        )
        # Зеркальный лонг начала сжатия шортов вверх (short squeeze cascade):
        lg = (
            b_pump
            & (a.c > hi24) & (hi24 > 0)
            & (a.taker_imb > 0.12)
            & (a.funding_rate <= 0.0001)
            & (a.rsi14 < 72.0)
            & (a.mtf_4h >= 0)
        )
        sig[sh] = -1
        sig[lg] = 1
        sig[:80] = 0
        out[sym] = StrategySignalSpec("cascade_breakdown", sig, stop_atr_mult=2.0, take_atr_mult=4.0, horizon_bars=24, n_params=4)
    return out


def build_liquidation_flush_signals(perp_assets: dict[str, AssetData]) -> dict[str, StrategySignalSpec]:
    """Фаза 2 обвала: ловля капитуляции (V-отскок после вымывания плеча) и параболических выносов.

    Условия для LONG (капитуляция):
      1) Цена экстремально оторвана вниз от EMA20: (ema20 - close) >= 2.6 * ATR14
      2) Перепроданность: RSI(14) <= 28 (на текущем или предыдущем баре)
      3) Признак вымывания деривативов: basis_z < -1.2 ИЛИ funding_z < -1.2 ИЛИ funding_rate < -0.0001
      4) Подтверждение разворота (не ловим падающий нож вслепую!):
         - нижняя тень >= 35% диапазона свечи ИЛИ закрытие в верхней половине свечи
         - И агрессивные покупки появились (taker_imb > 0.02)
    """
    out: dict[str, StrategySignalSpec] = {}
    for sym, a in perp_assets.items():
        n = len(a.c)
        sig = np.zeros(n, dtype=np.int8)
        atr_safe = np.maximum(a.atr14, 1e-12)
        dist_ema = (a.c - a.ema20) / atr_safe  # < -2.6 -> сильный пролив; > +2.6 -> парабола вверх

        rng = np.maximum(a.h - a.l, 1e-12)
        close_pos = (a.c - a.l) / rng          # 0 = закрытие на дне, 1 = на хае
        lower_wick = (np.minimum(a.o, a.c) - a.l) / rng
        upper_wick = (a.h - np.maximum(a.o, a.c)) / rng

        rsi_prev = np.roll(a.rsi14, 1)
        rsi_prev[0] = 50.0
        dist_prev = np.roll(dist_ema, 1)
        dist_prev[0] = 0.0

        # Вымывание вниз (капитуляция): экстремум на этом или прошлом баре + разворотный бар + поток покупок
        was_flushed = (dist_ema <= -2.5) | (dist_prev <= -2.8)
        was_oversold = (a.rsi14 <= 30.0) | (rsi_prev <= 26.0)
        deriv_panic = (a.basis_z <= -1.2) | (a.funding_z <= -1.2) | (a.funding_rate <= -0.0001)
        rev_up = ((lower_wick >= 0.35) | (close_pos >= 0.55)) & (a.taker_imb > 0.02)

        lg = was_flushed & was_oversold & deriv_panic & rev_up

        # Зеркальный шорт на параболическом перегреве (blow-off top)
        was_pumped = (dist_ema >= 2.8) | (dist_prev >= 3.0)
        was_overbought = (a.rsi14 >= 72.0) | (rsi_prev >= 76.0)
        deriv_greed = (a.basis_z >= 1.5) | (a.funding_z >= 1.5) | (a.funding_rate >= 0.0004)
        rev_dn = ((upper_wick >= 0.35) | (close_pos <= 0.45)) & (a.taker_imb < -0.02)

        sh = was_pumped & was_overbought & deriv_greed & rev_dn

        sig[lg] = 1
        sig[sh] = -1
        sig[:120] = 0
        out[sym] = StrategySignalSpec("liquidation_flush", sig, stop_atr_mult=2.2, take_atr_mult=3.6, horizon_bars=24, n_params=4)
    return out


def build_crash_trend_4h_signals(perp_assets: dict[str, AssetData], btc: AssetData) -> dict[str, StrategySignalSpec]:
    """Импульсное следование за трендом на старшем 4h масштабе при шторме (только по направлению сильного слома 4h + 1h)."""
    out: dict[str, StrategySignalSpec] = {}
    for sym, a in perp_assets.items():
        n = len(a.c)
        sig = np.zeros(n, dtype=np.int8)
        # Сильный пробой EMA50 с подтверждением ADX > 28, MTF 4h и агрессивного потока
        cross_dn = (a.c[:-1] >= a.ema50[:-1]) & (a.c[1:] < a.ema50[1:])
        cross_up = (a.c[:-1] <= a.ema50[:-1]) & (a.c[1:] > a.ema50[1:])
        sh = np.zeros(n, dtype=bool)
        lg = np.zeros(n, dtype=bool)
        sh[1:] = cross_dn & (a.mtf_4h[1:] < 0) & (a.adx14[1:] >= 25.0) & (a.taker_imb[1:] < -0.10) & (a.rsi14[1:] > 30.0)
        lg[1:] = cross_up & (a.mtf_4h[1:] > 0) & (a.adx14[1:] >= 25.0) & (a.taker_imb[1:] > 0.10) & (a.rsi14[1:] < 70.0)
        sig[sh] = -1
        sig[lg] = 1
        sig[:100] = 0
        out[sym] = StrategySignalSpec("storm_ema50_break", sig, stop_atr_mult=2.4, take_atr_mult=4.8, horizon_bars=48, n_params=3)
    return out


def run_storm_portfolio(
    symbols: list[str],
    perp_assets: dict[str, AssetData],
    perp_sigs: dict[str, dict[str, StrategySignalSpec]],
    btc: AssetData,
    meso: MesoCycleSeries,
    start_ts: int,
    end_ts: int,
    *,
    sleeves: list[tuple[str, float]],
    target_annual_vol: float = 0.20,
    risk_per_trade_pct: float = 0.75,
    max_positions: int = 4,
    max_same_dir: int = 2,
    storm_only_filter: set[str] | None = None,  # стратегии, работающие ТОЛЬКО в macro_stress / HIGH_VOL_SPIKE
    boost_xsec_in_stress: bool = False,
    cb_dd_24h: float = 2.5,
) -> dict:
    """Бар-за-баром симулятор с точным MtM MaxDD, CAGR, Sharpe, Maker TP и разбивкой PnL по стратегиям и режимам."""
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
    pnl_by_strat: dict[str, list[float]] = {s: [] for s, _ in sleeves}
    pnl_in_stress: list[float] = []
    next_id = 1
    eq_hist: deque[tuple[int, float]] = deque()
    stop_ts: deque[int] = deque()
    cb_until = 0
    pending: list[tuple[str, float, str, int, StrategySignalSpec, float, float, int]] = []
    mtm_curve = np.empty(n_bars, dtype=np.float64)
    storm_only = storm_only_filter or set()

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
                # Если парный хедж в стрессе — ослабляем сжатие vol_targeting
                eff_vs = max(0.70, vscale_now) if (boost_xsec_in_stress and sid == "cross_sectional_momentum" and entry_mac == 2) else vscale_now
                risk_usd = cur_eq * (risk_per_trade_pct * sw * rmult * eff_vs / 100.0)
                if risk_usd < 1.0:
                    continue
                stop_frac = stop_dist / entry_px
                notional = min(risk_usd / max(1e-5, stop_frac), cur_eq * 0.25)
                if notional < 10.0:
                    continue
                fee_in = notional * (p_entry_fee + p_entry_slip)
                realized_eq -= fee_in
                is_mr = sid == "liquidation_flush"
                positions.append(OpenPos(
                    next_id, sym, sid, "perp", side, t_ms, entry_px, notional, 1.0, notional * stop_frac,
                    stop_px, take_px, t_ms + sspec.horizon_bars * 3_600_000,
                    "fixed" if is_mr else "bot_trail", not is_mr,
                    entry_px, entry_px, fees_usd=fee_in, entry_macro=entry_mac,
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
                reason = "partial+trail" if p.partial_done else ("trailing_stop" if (p.trailing_mode != "fixed" and p.side * (p.stop_px - p.entry_px) > 0) else "stop")
                closed = True

            cur_atr = float(a.atr14[ai])
            if not closed and p.trailing_mode != "fixed" and p.is_trend and not p.partial_done and cur_atr > 0:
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

            if not closed and p.trailing_mode != "fixed" and cur_atr > 0:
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

                # Проверка режимной матрицы по типу стратегии
                if sid == "vol_squeeze_breakout":
                    m4 = int(a.mtf_4h[ai])
                    if (side > 0 and m4 < 0) or (side < 0 and m4 > 0):
                        continue
                    if btc_macro == 2:
                        continue
                    rmult = 1.0 if v2 in (0, 1) else (0.75 if v2 == 3 else 0.50)
                elif sid == "cross_sectional_momentum":
                    if btc_macro == 2:
                        rmult = 1.0 if boost_xsec_in_stress else 0.50
                    elif v2 == 1:
                        rmult = 0.50 if btc_macro == 1 else 1.0
                    elif v2 == 3 and btc_macro == -1:
                        rmult = 0.75
                    else:
                        continue
                elif sid in ("cascade_breakdown", "liquidation_flush", "storm_ema50_break"):
                    if sid in storm_only and not (btc_macro == 2 or v2 == 2):
                        continue
                    rmult = 1.0
                else:
                    rmult = 1.0

                # Косвенные фильтры (flow_veto 0.45, spot share, funding/basis) — для liquidation_flush фандинг/базис наоборот сигнал!
                if sid != "liquidation_flush":
                    if side * float(a.taker_imb[ai]) < -0.45:
                        continue
                    sp = float(a.spot_vol_share[ai])
                    if np.isfinite(sp) and sp < 0.15:
                        continue
                    if side * float(a.funding_rate[ai]) > 0.0005 or side * float(a.basis_z[ai]) > 2.2:
                        continue

                # 2 доказанных мезо-цикла
                mm = 1.0
                if side < 0 and mf7 < -0.00005 and sid != "cascade_breakdown":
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
    stress_pnl = round(float(sum(pnl_in_stress)), 0)
    return {
        "ret": round(ret, 1), "cagr": round(cagr, 1), "dd": round(dd, 1),
        "calmar": round(cagr / max(0.5, dd), 2), "sh": round(sh, 2),
        "n": len(pnls_all), "stress_pnl": stress_pnl, "stress_n": len(pnl_in_stress),
        "by_strat": {k: (len(v), round(sum(v), 0)) for k, v in pnl_by_strat.items()},
    }


def main() -> None:
    t0 = time.time()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    all_syms = manifest["symbols"]
    perp_assets = {s: load_asset(s, "futures_um", "1h") for s in all_syms}
    perp_assets = {k: v for k, v in perp_assets.items() if v is not None}
    btc = perp_assets["BTC/USDT"]
    meso = compute_meso_cycles(perp_assets, btc)

    log.info("Генерация сигналов базовых и 3 новых штормовых стратегий...")
    perp_sigs = {
        "vol_squeeze_breakout": {s: generate_strategy_signals(a, "vol_squeeze_breakout") for s, a in perp_assets.items()},
        "cross_sectional_momentum": build_cross_sectional_signals(perp_assets, z_thresh=1.1),
        "cascade_breakdown": build_cascade_breakdown_signals(perp_assets, btc),
        "liquidation_flush": build_liquidation_flush_signals(perp_assets),
        "storm_ema50_break": build_crash_trend_4h_signals(perp_assets, btc),
    }

    full15 = list(perp_assets.keys())
    base_sl = [("vol_squeeze_breakout", 1.0), ("cross_sectional_momentum", 0.67)]

    # ЧАСТЬ 1: Проверка каждой новой штормовой стратегии СОЛО (есть ли реальная альфа сама по себе?)
    solo_tests = [
        ("SOLO_cascade_breakdown (all)",      ALTS_10, dict(sleeves=[("cascade_breakdown", 1.0)], target_annual_vol=0.35)),
        ("SOLO_cascade_breakdown (storm)",    ALTS_10, dict(sleeves=[("cascade_breakdown", 1.0)], target_annual_vol=0.35, storm_only_filter={"cascade_breakdown"})),
        ("SOLO_liquidation_flush (all)",      ALTS_10, dict(sleeves=[("liquidation_flush", 1.0)], target_annual_vol=0.35)),
        ("SOLO_liquidation_flush (storm)",    ALTS_10, dict(sleeves=[("liquidation_flush", 1.0)], target_annual_vol=0.35, storm_only_filter={"liquidation_flush"})),
        ("SOLO_storm_ema50_break (storm)",    ALTS_10, dict(sleeves=[("storm_ema50_break", 1.0)], target_annual_vol=0.35, storm_only_filter={"storm_ema50_break"})),
    ]

    # ЧАСТЬ 2: Калибровка капитала (CAGR vs MaxDD — как обойти Earn!) + интеграция штормовых модулей
    port_tests = [
        ("0_v3.0.1_Current (vol20, r0.75)",     ALTS_10, dict(sleeves=base_sl, target_annual_vol=0.20, risk_per_trade_pct=0.75)),
        ("1_Vol35_Risk1.0 (base engine)",       ALTS_10, dict(sleeves=base_sl, target_annual_vol=0.35, risk_per_trade_pct=1.00, cb_dd_24h=3.5)),
        ("2_Vol45_Risk1.25 (base engine)",      ALTS_10, dict(sleeves=base_sl, target_annual_vol=0.45, risk_per_trade_pct=1.25, cb_dd_24h=4.0)),
        ("3_Base + BoostXSecStress (v35,r1.0)", ALTS_10, dict(sleeves=base_sl, target_annual_vol=0.35, risk_per_trade_pct=1.00, boost_xsec_in_stress=True, cb_dd_24h=3.5)),
        ("4_Base + CascadeStorm (v35,r1.0)",    ALTS_10, dict(sleeves=base_sl + [("cascade_breakdown", 0.70)], target_annual_vol=0.35, risk_per_trade_pct=1.00, storm_only_filter={"cascade_breakdown"}, cb_dd_24h=3.5)),
        ("5_Base + LiqFlushAll (v35,r1.0)",     ALTS_10, dict(sleeves=base_sl + [("liquidation_flush", 0.70)], target_annual_vol=0.35, risk_per_trade_pct=1.00, cb_dd_24h=3.5)),
        ("6_Base + LiqFlushStorm (v35,r1.0)",   ALTS_10, dict(sleeves=base_sl + [("liquidation_flush", 0.70)], target_annual_vol=0.35, risk_per_trade_pct=1.00, storm_only_filter={"liquidation_flush"}, cb_dd_24h=3.5)),
        ("7_Base + BoostXSec + LiqFlush",       ALTS_10, dict(sleeves=base_sl + [("liquidation_flush", 0.70)], target_annual_vol=0.35, risk_per_trade_pct=1.00, boost_xsec_in_stress=True, storm_only_filter={"liquidation_flush"}, cb_dd_24h=3.5)),
        # Контроль на ВСЕХ 15 монетах!
        ("F0_Full15_v3.0.1 (vol20, r0.75)",     full15,  dict(sleeves=base_sl, target_annual_vol=0.20, risk_per_trade_pct=0.75)),
        ("F1_Full15_Vol35_Risk1.0",             full15,  dict(sleeves=base_sl, target_annual_vol=0.35, risk_per_trade_pct=1.00, cb_dd_24h=3.5)),
        ("F2_Full15_Vol45_Risk1.25",            full15,  dict(sleeves=base_sl, target_annual_vol=0.45, risk_per_trade_pct=1.25, cb_dd_24h=4.0)),
        ("F3_Full15_BoostXSec+LiqFlush",        full15,  dict(sleeves=base_sl + [("liquidation_flush", 0.70)], target_annual_vol=0.35, risk_per_trade_pct=1.00, boost_xsec_in_stress=True, storm_only_filter={"liquidation_flush"}, cb_dd_24h=3.5)),
        ("F4_Full15_CascadeStorm",              full15,  dict(sleeves=base_sl + [("cascade_breakdown", 0.70)], target_annual_vol=0.35, risk_per_trade_pct=1.00, storm_only_filter={"cascade_breakdown"}, cb_dd_24h=3.5)),
    ]

    solo_rows = []
    for name, syms, kw in solo_tests:
        tr = run_storm_portfolio(syms, perp_assets, perp_sigs, btc, meso, TRAIN_START, TRAIN_END, **kw)
        wf = run_storm_portfolio(syms, perp_assets, perp_sigs, btc, meso, WF_OOS_START, WF_OOS_END, **kw)
        ho = run_storm_portfolio(syms, perp_assets, perp_sigs, btc, meso, HOLDOUT_START, HOLDOUT_END, **kw)
        solo_rows.append([
            name,
            f"{tr['ret']:+.1f}% (CAGR {tr['cagr']:+.1f}%, DD {tr['dd']:.1f}%, Sh {tr['sh']:.2f}, n={tr['n']})",
            f"{wf['ret']:+.1f}% (DD {wf['dd']:.1f}%, Sh {wf['sh']:.2f}, n={wf['n']})",
            f"{ho['ret']:+.1f}% (DD {ho['dd']:.1f}%, Sh {ho['sh']:.2f}, n={ho['n']})",
            f"Tr:{tr['stress_pnl']:+.0f}$({tr['stress_n']}) WF:{wf['stress_pnl']:+.0f}$({wf['stress_n']})",
        ])

    port_rows = []
    for name, syms, kw in port_tests:
        tr = run_storm_portfolio(syms, perp_assets, perp_sigs, btc, meso, TRAIN_START, TRAIN_END, **kw)
        wf = run_storm_portfolio(syms, perp_assets, perp_sigs, btc, meso, WF_OOS_START, WF_OOS_END, **kw)
        ho = run_storm_portfolio(syms, perp_assets, perp_sigs, btc, meso, HOLDOUT_START, HOLDOUT_END, **kw)
        port_rows.append([
            name,
            f"{tr['ret']:+.1f}% (CAGR {tr['cagr']:+.1f}%, DD {tr['dd']:.1f}%, Sh {tr['sh']:.2f})",
            f"{wf['ret']:+.1f}% (CAGR {wf['cagr']:+.1f}%, DD {wf['dd']:.1f}%, Sh {wf['sh']:.2f})",
            f"{ho['ret']:+.1f}% (DD {ho['dd']:.1f}%, Sh {ho['sh']:.2f})",
            f"Tr:{tr['stress_pnl']:+.0f}$ WF:{wf['stress_pnl']:+.0f}$ HO:{ho['stress_pnl']:+.0f}$",
        ])

    md = (
        f"# Лаборатория штормовых стратегий и эффективности капитала ({datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')})\n\n"
        "## 1. Соло-экзамен новых штормовых стратегий (есть ли самостоятельный edge?)\n\n"
        + md_table(["Штормовая стратегия (соло)", "Train (2020–24)", "WF_OOS (2025–26Q1)", "HOLDOUT (2026-05+)", "PnL в Macro Stress"], solo_rows)
        + "\n\n## 2. Портфели: калибровка риска/волатильности (обгоняем Earn) + штормовые модули\n\n"
        + md_table(["Портфель", "Train (2020–24)", "WF_OOS (2025–26Q1)", "HOLDOUT (2026-05+)", "PnL в Macro Stress"], port_rows)
        + "\n"
    )
    out = REPORTS_DIR / "storm_lab_report.md"
    out.write_text(md, encoding="utf-8")
    print(md)
    log.info("Готово за %.1f сек -> %s", time.time() - t0, out)


if __name__ == "__main__":
    main()
