"""Исследование структурных мезо-циклов (7–90 дней) и адаптации поведения бота.

Строго каузально (без lookahead) вычисляет 4 рыночных многомасштабных индикатора цикла по всему универсуму:
  1. Цикл рыночного плеча (`mkt_fund_7d`, `mkt_fund_30d`, импульс `7d - 30d`):
     средний фандинг по всем 15 монетам — выявляет перегрев лонгов и капитуляцию шортов.
  2. Цикл «Альтсезон vs BTC-доминация» (`alt_breadth_14d`, `alt_breadth_30d`):
     доля альтов, обгоняющих BTC за 14 и 30 дней.
  3. Ширина тренда рынка (`trend_breadth_1d`):
     доля всех 15 монет выше своей дневной EMA50 (классический индикатор фазы рынка).
  4. Многомасштабный цикл волатильности (`vol_ratio_7_30`, `vol_ratio_30_90`):
     отношение краткосрочной волатильности к среднесрочной и долгосрочной (переходы сжатие <-> шторм).

Этап 1: Диагностика зависимостей на сделках `Portfolio_A_Core` (строго Train vs WF_OOS, Holdout закрыт!).
Этап 2: Бар-за-баром портфельный тест 5 вариантов адаптации против базового `Portfolio_A_Core`
        на Train, WF_OOS, 5 волнах и неприкосновенном Holdout (+ контроль на всех 15 монетах).

Запуск:
    python -m research.meso_cycles
"""
from __future__ import annotations

import json
import logging
import math
import sys
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from .backtester import (
    StrategySignalSpec,
    build_cross_sectional_signals,
    deflated_sharpe_ratio,
    generate_strategy_signals,
)
from .features import (
    AssetData,
    HISTORY_DIR,
    ROOT_DIR,
    compute_btc_vol_scalar,
    load_asset,
    sma_np,
)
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
    ClosedTrade,
    OpenPos,
    PortfolioSpec,
    SleeveSpec,
    _passes_indirect_filters,
    _regime_risk_multiplier,
    md_table,
    run_bar_by_bar_portfolio,
)

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("research.meso_cycles")


@dataclass
class MesoCycleSeries:
    """Единые рыночные мезо-циклы, выровненные к часовой шкале BTC (строго каузально)."""
    ts: np.ndarray                 # int64 UTC ms (= btc_perp.ts)
    mkt_fund_7d: np.ndarray        # средний по рынку 7d funding (доли за 8ч)
    mkt_fund_30d: np.ndarray       # средний по рынку 30d funding
    mkt_fund_mom: np.ndarray       # mkt_fund_7d - mkt_fund_30d
    alt_breadth_14d: np.ndarray    # доля альтов, обгоняющих BTC за 14д (0..1)
    alt_breadth_30d: np.ndarray    # доля альтов, обгоняющих BTC за 30д (0..1)
    trend_breadth_1d: np.ndarray   # доля всех монет выше своей 1d EMA50 (0..1)
    vol_ratio_7_30: np.ndarray     # BTC 7d vol / 30d vol
    vol_ratio_30_90: np.ndarray    # BTC 30d vol / 90d vol


def compute_meso_cycles(perp_assets: dict[str, AssetData], btc: AssetData) -> MesoCycleSeries:
    """Строго каузальный расчёт всех рыночных мезо-циклов по часовой шкале BTC."""
    ts = btc.ts
    n = len(ts)
    all_syms = sorted(perp_assets.keys())
    alt_syms = [s for s in all_syms if s != "BTC/USDT"]

    # Матрицы по всем монетам на сетке BTC
    fund_sum = np.zeros(n, dtype=np.float64)
    fund_cnt = np.zeros(n, dtype=np.float64)
    above_d1_sum = np.zeros(n, dtype=np.float64)
    above_d1_cnt = np.zeros(n, dtype=np.float64)

    # BTC 14d (336h) и 30d (720h) доходности
    btc_ret14 = np.full(n, np.nan, dtype=np.float64)
    btc_ret30 = np.full(n, np.nan, dtype=np.float64)
    btc_ret14[336:] = btc.c[336:] / np.maximum(btc.c[:-336], 1e-12) - 1.0
    btc_ret30[720:] = btc.c[720:] / np.maximum(btc.c[:-720], 1e-12) - 1.0

    alt_beat14 = np.zeros(n, dtype=np.float64)
    alt_cnt14 = np.zeros(n, dtype=np.float64)
    alt_beat30 = np.zeros(n, dtype=np.float64)
    alt_cnt30 = np.zeros(n, dtype=np.float64)

    for sym, a in perp_assets.items():
        pos = np.searchsorted(ts, a.ts)
        ok = (pos < n) & (ts[np.minimum(pos, n - 1)] == a.ts)
        b_idx = pos[ok]
        a_idx = np.nonzero(ok)[0]
        if len(b_idx) == 0:
            continue

        # 1) Рыночный фандинг
        fr = a.funding_rate[a_idx]
        valid_f = fr != 0.0
        fund_sum[b_idx[valid_f]] += fr[valid_f]
        fund_cnt[b_idx[valid_f]] += 1.0

        # 2) Ширина тренда (доля монет с d1_dir > 0, т.е. выше 1d EMA50)
        d1 = a.d1_dir[a_idx]
        above_d1_sum[b_idx] += (d1 > 0).astype(np.float64)
        above_d1_cnt[b_idx] += 1.0

        # 3) Альтсезон: обгоняет ли альт BTC за 14д и 30д?
        if sym in alt_syms and len(a.c) > 720:
            r14 = np.full(len(a.c), np.nan, dtype=np.float64)
            r14[336:] = a.c[336:] / np.maximum(a.c[:-336], 1e-12) - 1.0
            r14_aligned = r14[a_idx]
            v14 = np.isfinite(r14_aligned) & np.isfinite(btc_ret14[b_idx])
            alt_beat14[b_idx[v14]] += (r14_aligned[v14] > btc_ret14[b_idx[v14]]).astype(np.float64)
            alt_cnt14[b_idx[v14]] += 1.0

            r30 = np.full(len(a.c), np.nan, dtype=np.float64)
            r30[720:] = a.c[720:] / np.maximum(a.c[:-720], 1e-12) - 1.0
            r30_aligned = r30[a_idx]
            v30 = np.isfinite(r30_aligned) & np.isfinite(btc_ret30[b_idx])
            alt_beat30[b_idx[v30]] += (r30_aligned[v30] > btc_ret30[b_idx[v30]]).astype(np.float64)
            alt_cnt30[b_idx[v30]] += 1.0

    mkt_fund_raw = np.where(fund_cnt > 0, fund_sum / np.maximum(fund_cnt, 1.0), 0.0)
    mkt_fund_7d = np.nan_to_num(sma_np(mkt_fund_raw, 168), nan=0.0)
    mkt_fund_30d = np.nan_to_num(sma_np(mkt_fund_raw, 720), nan=0.0)
    mkt_fund_mom = mkt_fund_7d - mkt_fund_30d

    alt_breadth_14d = np.where(alt_cnt14 >= 3, alt_beat14 / np.maximum(alt_cnt14, 1.0), 0.5)
    alt_breadth_30d = np.where(alt_cnt30 >= 3, alt_beat30 / np.maximum(alt_cnt30, 1.0), 0.5)
    trend_breadth_1d = np.where(above_d1_cnt >= 3, above_d1_sum / np.maximum(above_d1_cnt, 1.0), 0.5)

    # 4) Многомасштабные циклы волатильности BTC: 7d (168h) / 30d (720h) / 90d (2160h) — O(N) через cumsum
    lret = np.diff(np.log(np.maximum(btc.c, 1e-12)), prepend=np.log(max(btc.c[0], 1e-12)))
    def rvol(win_h: int) -> np.ndarray:
        out = np.full(n, np.nan, dtype=np.float64)
        if n >= win_h:
            cs1 = np.cumsum(np.insert(lret, 0, 0.0))
            cs2 = np.cumsum(np.insert(lret * lret, 0, 0.0))
            s1 = cs1[win_h:] - cs1[:-win_h]
            s2 = cs2[win_h:] - cs2[:-win_h]
            var = np.maximum(0.0, (s2 - (s1 * s1) / win_h) / max(1, win_h - 1))
            out[win_h - 1:] = np.sqrt(var)
        return out

    v7 = rvol(168)
    v30 = rvol(720)
    v90 = rvol(2160)
    vr_7_30 = np.where(np.isfinite(v7) & np.isfinite(v30) & (v30 > 1e-9), v7 / v30, 1.0)
    vr_30_90 = np.where(np.isfinite(v30) & np.isfinite(v90) & (v90 > 1e-9), v30 / v90, 1.0)

    return MesoCycleSeries(
        ts=ts,
        mkt_fund_7d=mkt_fund_7d,
        mkt_fund_30d=mkt_fund_30d,
        mkt_fund_mom=mkt_fund_mom,
        alt_breadth_14d=alt_breadth_14d,
        alt_breadth_30d=alt_breadth_30d,
        trend_breadth_1d=trend_breadth_1d,
        vol_ratio_7_30=vr_7_30,
        vol_ratio_30_90=vr_30_90,
    )


def run_adaptive_portfolio(
    spec: PortfolioSpec,
    perp_assets: dict[str, AssetData],
    perp_signals: dict[str, dict[str, StrategySignalSpec]],
    btc_perp: AssetData,
    btc_vscale: np.ndarray,
    meso: MesoCycleSeries,
    adapt_mode: str,
    start_ts: int,
    end_ts: int,
    initial_capital: float = 10_000.0,
) -> dict:
    """Бар-за-баром симуляция Portfolio_A с тестируемой политикой адаптации к мезо/макро-циклам."""
    b_start = int(np.searchsorted(btc_perp.ts, start_ts, side="left"))
    b_end = int(np.searchsorted(btc_perp.ts, end_ts, side="left"))
    b_start = max(60, b_start)
    b_end = min(len(btc_perp.ts) - 2, b_end)
    timeline = btc_perp.ts[b_start:b_end + 1]
    n_bars = len(timeline)

    perp_idx: dict[str, np.ndarray] = {}
    for sym, a in perp_assets.items():
        pos = np.searchsorted(a.ts, timeline)
        in_b = pos < len(a.ts)
        mapped = np.full(n_bars, -1, dtype=np.int32)
        ok = np.zeros(n_bars, dtype=bool)
        ok[in_b] = a.ts[pos[in_b]] == timeline[in_b]
        mapped[ok] = pos[ok]
        perp_idx[sym] = mapped

    p_entry_fee = (spec.perp_maker_bps if spec.maker_first else spec.perp_taker_bps) / 1e4
    p_entry_slip = (spec.perp_entry_slip_bps if spec.maker_first else spec.perp_exit_slip_bps) / 1e4
    p_exit_fee = spec.perp_taker_bps / 1e4
    p_exit_slip = spec.perp_exit_slip_bps / 1e4

    realized_eq = initial_capital
    positions: list[OpenPos] = []
    closed_trades: list[ClosedTrade] = []
    next_pos_id = 1

    eq_history: deque[tuple[int, float]] = deque()
    stop_ts_24h: deque[int] = deque()
    cb_pause_until_ts = 0
    cb_triggers = 0
    max_sync_stops_24h = 0

    pending_entries: list[tuple[SleeveSpec, str, int, StrategySignalSpec, float, str, float, int, int]] = []
    mtm_curve = np.empty(n_bars, dtype=np.float64)

    for k in range(n_bars):
        t_ms = int(timeline[k])
        bi = b_start + k
        btc_macro = int(btc_perp.macro_1d[bi])
        btc_bot_reg = int(btc_perp.bot_regime[bi])
        vscale_now = float(btc_vscale[bi]) if spec.use_vol_targeting else 1.0

        # 1) Исполнение входов на открытии бара k
        if pending_entries:
            cur_eq_open = realized_eq
            for p in positions:
                ai = int(perp_idx[p.symbol][k])
                if ai >= 0:
                    cur_eq_open += p.notional_init * p.rem_frac * p.side * (float(perp_assets[p.symbol].o[ai]) / p.entry_px - 1.0)

            for sleeve, sym, side, sspec, risk_mult, trail_mode, a_prev, entry_mac, entry_v2 in pending_entries:
                if t_ms < cb_pause_until_ts:
                    continue
                if len(positions) >= spec.max_positions:
                    continue
                if any(p.symbol == sym for p in positions):
                    continue
                if sum(1 for p in positions if p.side == side) >= spec.max_same_dir:
                    continue
                ai = int(perp_idx[sym][k])
                if ai < 0:
                    continue
                a = perp_assets[sym]
                entry_px = float(a.o[ai]) * (1.0 + side * p_entry_slip)
                if entry_px <= 0.0 or a_prev <= 0.0:
                    continue
                stop_dist = a_prev * sspec.stop_atr_mult
                stop_px = entry_px - side * stop_dist
                if stop_px <= 0.0:
                    continue
                take_px = entry_px + side * a_prev * sspec.take_atr_mult if sspec.take_atr_mult > 0 else 0.0

                eff_risk_pct = spec.risk_per_trade_pct * sleeve.weight * risk_mult * vscale_now
                risk_usd = max(0.0, cur_eq_open * (eff_risk_pct / 100.0))
                if risk_usd < 1.0:
                    continue
                stop_frac = stop_dist / entry_px
                notional = risk_usd / max(1e-5, stop_frac)
                max_notional = cur_eq_open * (spec.max_position_pct / 100.0) * min(1.0, sleeve.weight * 1.5)
                if notional > max_notional:
                    notional = max_notional
                    risk_usd = notional * stop_frac
                if notional < 10.0:
                    continue

                entry_fee_usd = notional * (p_entry_fee + p_entry_slip)
                realized_eq -= entry_fee_usd
                positions.append(OpenPos(
                    pos_id=next_pos_id, symbol=sym, strategy_id=sleeve.strategy_id, instrument="perp",
                    side=side, entry_ts=t_ms, entry_px=entry_px, notional_init=notional, rem_frac=1.0,
                    risk_usd=risk_usd, stop_px=stop_px, take_px=take_px,
                    horizon_ts=t_ms + sspec.horizon_bars * 3_600_000,
                    trailing_mode=trail_mode, is_trend=True,
                    mfe_px=entry_px, mae_px=entry_px, fees_usd=entry_fee_usd,
                    entry_macro=entry_mac, entry_v2_reg=entry_v2,
                ))
                next_pos_id += 1
            pending_entries.clear()

        # 2) Сопровождение позиций внутри бара k
        still_open: list[OpenPos] = []
        for p in positions:
            ai = int(perp_idx[p.symbol][k])
            if ai < 0:
                still_open.append(p)
                continue
            a = perp_assets[p.symbol]
            bj_h, bj_l, bj_c = float(a.h[ai]), float(a.l[ai]), float(a.c[ai])
            p.bars_held += 1

            if p.side > 0:
                p.mfe_px = max(p.mfe_px, bj_h)
                p.mae_px = min(p.mae_px, bj_l)
            else:
                p.mfe_px = min(p.mfe_px, bj_l)
                p.mae_px = max(p.mae_px, bj_h)

            if p.bars_held > 1:
                fev = float(a.funding_event[ai])
                if fev != 0.0:
                    f_usd = (-p.side * fev) * (p.notional_init * p.rem_frac)
                    p.funding_usd += f_usd
                    realized_eq += f_usd

            if p.trailing_mode == "bot_trail":
                be_m, pt_m, tr_act, tr_dist = 1.5, 2.5, 2.0, 2.5
            elif p.trailing_mode == "wide_trail":
                be_m, pt_m, tr_act, tr_dist = 2.0, 3.0, 2.5, 3.0
            else:
                be_m = pt_m = tr_act = tr_dist = 0.0

            closed_now = False
            exit_reason = ""
            exit_px_final = bj_c

            hit_sl = (bj_l <= p.stop_px) if p.side > 0 else (bj_h >= p.stop_px)
            if hit_sl:
                fill_px = p.stop_px * (1.0 - p.side * p_exit_slip)
                gross = p.notional_init * p.rem_frac * p.side * (fill_px / p.entry_px - 1.0)
                fee_out = p.notional_init * p.rem_frac * (p_exit_fee + p_exit_slip)
                p.realized_pnl_usd += gross
                p.fees_usd += fee_out
                realized_eq += gross - fee_out
                exit_px_final = fill_px
                exit_reason = "partial+trail" if p.partial_done else ("trailing_stop" if (p.trailing_mode != "fixed" and p.side * (p.stop_px - p.entry_px) > 0) else "stop")
                closed_now = True

            cur_atr = float(a.atr14[ai])
            if not closed_now and p.trailing_mode != "fixed" and not p.partial_done and cur_atr > 0:
                pt_px = p.entry_px + p.side * pt_m * cur_atr
                if (bj_h >= pt_px) if p.side > 0 else (bj_l <= pt_px):
                    half = p.notional_init * 0.5
                    gross = half * p.side * (pt_px / p.entry_px - 1.0)
                    fee_out = half * (p_exit_fee + 0.0001)
                    p.realized_pnl_usd += gross
                    p.fees_usd += fee_out
                    realized_eq += gross - fee_out
                    p.rem_frac = 0.5
                    p.partial_done = True
                    p.take_px = 0.0

            if not closed_now and p.take_px > 0.0:
                if (bj_h >= p.take_px) if p.side > 0 else (bj_l <= p.take_px):
                    rem = p.notional_init * p.rem_frac
                    gross = rem * p.side * (p.take_px / p.entry_px - 1.0)
                    fee_out = rem * (p_exit_fee + 0.0001)
                    p.realized_pnl_usd += gross
                    p.fees_usd += fee_out
                    realized_eq += gross - fee_out
                    exit_px_final = p.take_px
                    exit_reason = "take_profit"
                    closed_now = True

            if not closed_now and p.trailing_mode != "fixed" and cur_atr > 0:
                if p.side * (bj_c - p.entry_px) >= be_m * cur_atr:
                    be_px = p.entry_px * (1.0 + p.side * 0.0015)
                    if (p.side > 0 and be_px > p.stop_px) or (p.side < 0 and be_px < p.stop_px):
                        p.stop_px = be_px
                if p.partial_done or p.side * (p.mfe_px - p.entry_px) >= tr_act * cur_atr:
                    trail_px = p.mfe_px - p.side * tr_dist * cur_atr
                    if (p.side > 0 and trail_px > p.stop_px) or (p.side < 0 and trail_px < p.stop_px):
                        p.stop_px = trail_px

            if not closed_now and (t_ms >= p.horizon_ts or k == n_bars - 1):
                fill_px = bj_c * (1.0 - p.side * p_exit_slip)
                rem = p.notional_init * p.rem_frac
                gross = rem * p.side * (fill_px / p.entry_px - 1.0)
                fee_out = rem * (p_exit_fee + p_exit_slip)
                p.realized_pnl_usd += gross
                p.fees_usd += fee_out
                realized_eq += gross - fee_out
                exit_px_final = fill_px
                exit_reason = "partial+horizon" if p.partial_done else "horizon"
                closed_now = True

            if closed_now:
                net_pnl = p.realized_pnl_usd - p.fees_usd + p.funding_usd
                closed_trades.append(ClosedTrade(
                    symbol=p.symbol, strategy_id=p.strategy_id, instrument="perp", side=p.side,
                    entry_ts=p.entry_ts, exit_ts=t_ms, entry_px=p.entry_px, exit_px=exit_px_final,
                    notional_init=p.notional_init, pnl_usd=net_pnl,
                    pnl_pct_eq=net_pnl / max(1.0, realized_eq - net_pnl) * 100.0,
                    r_mult=net_pnl / max(1e-6, p.risk_usd), fees_usd=p.fees_usd, funding_usd=p.funding_usd,
                    bars_held=p.bars_held, exit_reason=exit_reason,
                    mae_pct=p.side * (p.mae_px - p.entry_px) / p.entry_px * 100.0,
                    mfe_pct=p.side * (p.mfe_px - p.entry_px) / p.entry_px * 100.0,
                    entry_macro=p.entry_macro, entry_v2_reg=p.entry_v2_reg,
                ))
                if exit_reason == "stop" and net_pnl < 0:
                    stop_ts_24h.append(t_ms)
            else:
                still_open.append(p)
        positions = still_open

        # 3) MtM и стоп-кран
        upnl = sum(
            p.notional_init * p.rem_frac * p.side * (float(perp_assets[p.symbol].c[int(perp_idx[p.symbol][k])]) / p.entry_px - 1.0)
            for p in positions if int(perp_idx[p.symbol][k]) >= 0
        )
        mtm_eq = max(1.0, realized_eq + upnl)
        mtm_curve[k] = mtm_eq

        cutoff_24h = t_ms - 86_400_000
        while eq_history and eq_history[0][0] < cutoff_24h:
            eq_history.popleft()
        eq_history.append((t_ms, mtm_eq))
        while stop_ts_24h and stop_ts_24h[0] < cutoff_24h:
            stop_ts_24h.popleft()
        max_sync_stops_24h = max(max_sync_stops_24h, len(stop_ts_24h))

        if spec.cb_pause_hours > 0 and t_ms >= cb_pause_until_ts:
            dd_24h = (max(v for _, v in eq_history) - mtm_eq) / max(1.0, max(v for _, v in eq_history)) * 100.0
            if dd_24h >= spec.cb_dd_24h_pct or len(stop_ts_24h) >= spec.cb_stops_24h:
                cb_pause_until_ts = t_ms + spec.cb_pause_hours * 3_600_000
                cb_triggers += 1

        if k == n_bars - 1 or t_ms < cb_pause_until_ts or len(positions) >= spec.max_positions:
            continue

        # Текущие значения мезо-циклов на закрытии бара k
        mf7 = float(meso.mkt_fund_7d[bi])
        mf30 = float(meso.mkt_fund_30d[bi])
        ab14 = float(meso.alt_breadth_14d[bi])
        tb1d = float(meso.trend_breadth_1d[bi])
        vr730 = float(meso.vol_ratio_7_30[bi])
        vr3090 = float(meso.vol_ratio_30_90[bi])

        busy_syms = {p.symbol for p in positions}
        for sleeve in spec.sleeves:
            sig_dict = perp_signals.get(sleeve.strategy_id, {})
            for sym in sleeve.symbols:
                if sym in busy_syms or sym not in sig_dict or sym not in perp_idx:
                    continue
                ai = int(perp_idx[sym][k])
                if ai < 60:
                    continue
                sspec = sig_dict[sym]
                side = int(sspec.directions[ai])
                if side == 0:
                    continue
                a = perp_assets[sym]
                atr_val = float(a.atr14[ai])
                if atr_val <= 0.0:
                    continue

                # Fee-to-Edge >= 3x
                one_way = spec.perp_maker_bps if spec.maker_first else spec.perp_taker_bps
                cost_bps = max(1.0, 2.0 * one_way + 3.0)
                if (atr_val * sspec.take_atr_mult / max(float(a.c[ai]), 1e-12)) * 1e4 < 3.0 * cost_bps:
                    continue

                rmult = _regime_risk_multiplier(sleeve, int(a.v2_regime[ai]), btc_macro, btc_bot_reg, side, int(a.mtf_4h[ai]))
                if rmult <= 0.0:
                    continue
                if not _passes_indirect_filters(a, ai, side, sleeve):
                    continue

                # =============================================================
                # МОДУЛЬ АДАПТАЦИИ К МЕЗО- И МАКРО-ЦИКЛАМ (ТЕСТИРУЕМЫЕ ПОЛИТИКИ)
                # =============================================================
                trail_mode = sleeve.trailing_mode
                meso_mult = 1.0

                if adapt_mode in ("adaptive_trail", "combined"):
                    # В бычьем макроцикле даём сделке vol_squeeze больше простора (wide_trail BE 2.0R)
                    if sleeve.strategy_id == "vol_squeeze_breakout" and btc_macro == 1:
                        trail_mode = "wide_trail"

                if adapt_mode in ("meso_leverage", "combined"):
                    # 7d/30d цикл рыночного плеча:
                    # 1) Перегретый бычий рынок (средний 7d фандинг > +0.025%/8ч) -> режем риск ЛОНГОВ вдвое
                    if side > 0 and mf7 > 0.00025:
                        meso_mult *= 0.50
                    # 2) Капитуляция шортов (средний 7d фандинг < -0.005%/8ч) -> режем риск ШОРТОВ вдвое
                    if side < 0 and mf7 < -0.00005:
                        meso_mult *= 0.50
                    # 3) Против перегрева (шорт при перегретом 7d фандинге > +0.025% и замедлении 7d<30d) -> +20%
                    if side < 0 and mf7 > 0.00025 and mf7 < mf30:
                        meso_mult *= 1.20

                if adapt_mode in ("meso_breadth", "combined"):
                    # 14d цикл альтсезона + ширина дневного тренда (доля монет > 1d EMA50):
                    # В экстремально широком бычьем рынке (tb1d > 0.75) cross_sectional слаб -> пауза
                    if sleeve.strategy_id == "cross_sectional_momentum" and tb1d > 0.75:
                        meso_mult = 0.0
                    # В фазе сильной BTC-доминации (ab14 < 0.30) лонги по альтам в squeeze ослабляем
                    if sleeve.strategy_id == "vol_squeeze_breakout" and side > 0 and ab14 < 0.30:
                        meso_mult *= 0.65
                    # В фазе широкого альтсезона (ab14 > 0.70) шорты против толпы в squeeze ослабляем
                    if sleeve.strategy_id == "vol_squeeze_breakout" and side < 0 and ab14 > 0.70:
                        meso_mult *= 0.65

                if adapt_mode in ("meso_vol_cycle", "combined"):
                    # Многомасштабный цикл волатильности (7d/30d и 30d/90d):
                    # Когда волатильность резко расширяется на ОБОИХ масштабах одновременно -> демпфируем риск
                    if vr730 > 1.35 and vr3090 > 1.25:
                        meso_mult *= 0.60
                    # Когда оба масштаба в фазе сжатия (<0.85) — идеальный момент для vol_squeeze_breakout!
                    elif sleeve.strategy_id == "vol_squeeze_breakout" and vr730 < 0.85 and vr3090 < 0.90:
                        meso_mult *= 1.25

                if meso_mult <= 0.0:
                    continue

                pending_entries.append((sleeve, sym, side, sspec, rmult * meso_mult, trail_mode, atr_val, btc_macro, int(a.v2_regime[ai])))
                busy_syms.add(sym)

    years_span = max(0.2, (timeline[-1] - timeline[0]) / (365.25 * 86_400_000.0))
    final_eq = float(mtm_curve[-1])
    net_ret_pct = (final_eq / initial_capital - 1.0) * 100.0
    cagr = ((final_eq / initial_capital) ** (1.0 / years_span) - 1.0) * 100.0 if final_eq > 0 else -100.0
    run_peak = np.maximum.accumulate(mtm_curve)
    max_dd = float(np.max((run_peak - mtm_curve) / np.maximum(run_peak, 1.0) * 100.0))
    daily_eq = mtm_curve[::24]
    daily_rets = np.diff(daily_eq) / np.maximum(daily_eq[:-1], 1.0) if len(daily_eq) > 5 else np.array([])
    sd_d = float(np.std(daily_rets, ddof=1)) if len(daily_rets) > 2 else 0.0
    sharpe = (float(np.mean(daily_rets)) / sd_d) * math.sqrt(365.0) if sd_d > 1e-12 else 0.0

    pnls = np.array([t.pnl_usd for t in closed_trades], dtype=np.float64) if closed_trades else np.array([])
    cur_ls = max_ls = 0
    for pv in pnls:
        if pv < 0:
            cur_ls += 1
            max_ls = max(max_ls, cur_ls)
        else:
            cur_ls = 0

    return {
        "n_trades": len(closed_trades),
        "net_ret_pct": round(net_ret_pct, 2),
        "cagr_pct": round(cagr, 2),
        "max_dd_mtm": round(max_dd, 2),
        "calmar": round(cagr / max(0.5, max_dd), 2),
        "sharpe": round(sharpe, 2),
        "avg_r": round(float(np.mean([t.r_mult for t in closed_trades])), 3) if closed_trades else 0.0,
        "win_rate": round(float(np.mean(pnls > 0) * 100.0), 1) if len(pnls) else 0.0,
        "max_loss_streak": int(max_ls),
        "max_sync_stops_24h": int(max_sync_stops_24h),
        "cb_triggers": int(cb_triggers),
        "long_pnl": round(float(np.sum([t.pnl_usd for t in closed_trades if t.side > 0])), 1),
        "short_pnl": round(float(np.sum([t.pnl_usd for t in closed_trades if t.side < 0])), 1),
        "trades": closed_trades,
    }


def main() -> None:
    t0 = time.time()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    all_symbols: list[str] = manifest["symbols"]

    log.info("Загрузка 15 перп-монет и расчёт многомасштабных структурных мезо-циклов...")
    perp_assets: dict[str, AssetData] = {}
    for sym in all_symbols:
        a = load_asset(sym, "futures_um", "1h")
        if a is not None:
            perp_assets[sym] = a

    btc = perp_assets["BTC/USDT"]
    btc_vs = compute_btc_vol_scalar(btc, 0.20)
    meso = compute_meso_cycles(perp_assets, btc)

    perp_sigs: dict[str, dict[str, StrategySignalSpec]] = {
        "vol_squeeze_breakout": {sym: generate_strategy_signals(a, "vol_squeeze_breakout") for sym, a in perp_assets.items()},
        "cross_sectional_momentum": build_cross_sectional_signals(perp_assets, z_thresh=1.1),
    }

    base_spec = PortfolioSpec(
        name="A_Base",
        description="Базовый Portfolio_A_Core (10 альтов)",
        sleeves=[
            SleeveSpec("vol_squeeze_breakout", "perp", weight=1.0, trailing_mode="bot_trail", symbols=ALTS_10),
            SleeveSpec("cross_sectional_momentum", "perp", weight=0.67, trailing_mode="bot_trail", symbols=ALTS_10),
        ],
        risk_per_trade_pct=0.75, max_positions=4, max_same_dir=2,
    )
    full15_spec = PortfolioSpec(
        name="Full15",
        description="Контроль на всех 15 монетах",
        sleeves=[
            SleeveSpec("vol_squeeze_breakout", "perp", weight=1.0, trailing_mode="bot_trail", symbols=list(perp_assets.keys())),
            SleeveSpec("cross_sectional_momentum", "perp", weight=0.67, trailing_mode="bot_trail", symbols=list(perp_assets.keys())),
        ],
        risk_per_trade_pct=0.75, max_positions=4, max_same_dir=2,
    )

    # =========================================================================
    # ЭТАП 1: ДИАГНОСТИКА ЗАВИСИМОСТЕЙ МЕЗО-ЦИКЛОВ (TRAIN VS WF_OOS, БЕЗ HOLDOUT!)
    # =========================================================================
    log.info("Этап 1: Диагностика мезо-циклов на сделках базового Portfolio_A_Core (Train vs WF_OOS)...")
    base_tr = run_adaptive_portfolio(base_spec, perp_assets, perp_sigs, btc, btc_vs, meso, "base", TRAIN_START, TRAIN_END)
    base_wf = run_adaptive_portfolio(base_spec, perp_assets, perp_sigs, btc, btc_vs, meso, "base", WF_OOS_START, WF_OOS_END)

    ts_to_bi = {int(t): i for i, t in enumerate(meso.ts)}

    def get_bi(tr: ClosedTrade) -> int:
        # Вход был на открытии entry_ts -> решение принималось на закрытии предыдущего часа
        bi = ts_to_bi.get(tr.entry_ts, -1)
        return max(0, bi - 1) if bi > 0 else -1

    diag_checks = [
        # 1. Рыночный цикл плеча (7d Funding)
        ("MktFund7d > +0.025% (Перегрев) | LONG",   lambda tr, bi: tr.side > 0 and meso.mkt_fund_7d[bi] > 0.00025),
        ("MktFund7d > +0.025% (Перегрев) | SHORT",  lambda tr, bi: tr.side < 0 and meso.mkt_fund_7d[bi] > 0.00025),
        ("MktFund7d в норме (-0.005..+0.025%)",     lambda tr, bi: -0.00005 <= meso.mkt_fund_7d[bi] <= 0.00025),
        ("MktFund7d < -0.005% (Капитул.) | LONG",   lambda tr, bi: tr.side > 0 and meso.mkt_fund_7d[bi] < -0.00005),
        ("MktFund7d < -0.005% (Капитул.) | SHORT",  lambda tr, bi: tr.side < 0 and meso.mkt_fund_7d[bi] < -0.00005),
        # 2. Альтсезон vs BTC-доминация (14d Breadth)
        ("AltBreadth14d >= 0.65 (Альтсезон) | LONG",  lambda tr, bi: tr.side > 0 and meso.alt_breadth_14d[bi] >= 0.65),
        ("AltBreadth14d >= 0.65 (Альтсезон) | SHORT", lambda tr, bi: tr.side < 0 and meso.alt_breadth_14d[bi] >= 0.65),
        ("AltBreadth14d <= 0.35 (BTC-дом.) | LONG",   lambda tr, bi: tr.side > 0 and meso.alt_breadth_14d[bi] <= 0.35),
        ("AltBreadth14d <= 0.35 (BTC-дом.) | SHORT",  lambda tr, bi: tr.side < 0 and meso.alt_breadth_14d[bi] <= 0.35),
        # 3. Ширина дневного тренда (доля монет > 1d EMA50)
        ("TrendBreadth1d > 75% (Широкий бык) | XSec", lambda tr, bi: tr.strategy_id == "cross_sectional_momentum" and meso.trend_breadth_1d[bi] > 0.75),
        ("TrendBreadth1d <= 75% | XSec",              lambda tr, bi: tr.strategy_id == "cross_sectional_momentum" and meso.trend_breadth_1d[bi] <= 0.75),
        ("TrendBreadth1d < 25% (Широкий медведь)",    lambda tr, bi: meso.trend_breadth_1d[bi] < 0.25),
        # 4. Многомасштабный цикл волатильности (7d/30d и 30d/90d)
        ("VolСжатие (7d/30d<0.85 & 30d/90d<0.90)",    lambda tr, bi: meso.vol_ratio_7_30[bi] < 0.85 and meso.vol_ratio_30_90[bi] < 0.90),
        ("VolЭкспансия (7d/30d>1.35 & 30d/90d>1.25)", lambda tr, bi: meso.vol_ratio_7_30[bi] > 1.35 and meso.vol_ratio_30_90[bi] > 1.25),
        ("VolНорма (переходная)",                     lambda tr, bi: not ((meso.vol_ratio_7_30[bi] < 0.85 and meso.vol_ratio_30_90[bi] < 0.90) or (meso.vol_ratio_7_30[bi] > 1.35 and meso.vol_ratio_30_90[bi] > 1.25))),
    ]

    diag_rows: list[list] = []
    for label, fn in diag_checks:
        tr_vals = [tr.r_mult for tr in base_tr["trades"] if (bi := get_bi(tr)) >= 0 and fn(tr, bi)]
        wf_vals = [tr.r_mult for tr in base_wf["trades"] if (bi := get_bi(tr)) >= 0 and fn(tr, bi)]
        tr_avg = float(np.mean(tr_vals)) if len(tr_vals) >= 5 else float("nan")
        wf_avg = float(np.mean(wf_vals)) if len(wf_vals) >= 5 else float("nan")
        tr_txt = f"{tr_avg:+.3f}R (n={len(tr_vals)})" if np.isfinite(tr_avg) else f"мало (n={len(tr_vals)})"
        wf_txt = f"{wf_avg:+.3f}R (n={len(wf_vals)})" if np.isfinite(wf_avg) else f"мало (n={len(wf_vals)})"
        if np.isfinite(tr_avg) and np.isfinite(wf_avg):
            if tr_avg > 0.03 and wf_avg > 0.03:
                verdict = "СИЛЬНЫЙ ПЛЮС (Tr+OOS)"
            elif tr_avg < -0.02 and wf_avg < -0.02:
                verdict = "ТОКСИЧНО (Tr+OOS)"
            elif tr_avg * wf_avg > 0:
                verdict = "ОДНОНАПРАВЛЕНО"
            else:
                verdict = "ШУМ / РАЗВОРОТ"
        else:
            verdict = "МАЛО ДАННЫХ"
        diag_rows.append([label, tr_txt, wf_txt, verdict])

    # =========================================================================
    # ЭТАП 2: БАР-ЗА-БАРОМ ТЕСТ ВСЕХ ПОЛИТИК АДАПТАЦИИ ПРОТИВ A_Base
    # =========================================================================
    log.info("Этап 2: Бар-за-баром прогон 5 политик адаптации + контроль на 15 монетах...")
    variants = [
        ("A_Base (эталон)",          base_spec,   "base"),
        ("A_AdaptiveTrail (Bull=W)", base_spec,   "adaptive_trail"),
        ("A_MesoLeverage (Fund7/30)", base_spec,  "meso_leverage"),
        ("A_MesoBreadth (Alt/Trend)", base_spec,  "meso_breadth"),
        ("A_MesoVolCycle (7/30/90)",  base_spec,  "meso_vol_cycle"),
        ("A_MultiScale_Combined",     base_spec,  "combined"),
        ("Full15_Base (контроль)",    full15_spec, "base"),
        ("Full15_AdaptiveTrail",      full15_spec, "adaptive_trail"),
        ("Full15_MultiScale_Comb",    full15_spec, "combined"),
    ]

    comp_rows: list[list] = []
    wave_rows: list[list] = []
    for name, pspec, mode in variants:
        r_tr = run_adaptive_portfolio(pspec, perp_assets, perp_sigs, btc, btc_vs, meso, mode, TRAIN_START, TRAIN_END)
        r_wf = run_adaptive_portfolio(pspec, perp_assets, perp_sigs, btc, btc_vs, meso, mode, WF_OOS_START, WF_OOS_END)
        r_ho = run_adaptive_portfolio(pspec, perp_assets, perp_sigs, btc, btc_vs, meso, mode, HOLDOUT_START, HOLDOUT_END)

        w_cells = [name]
        pos_w = 0
        for _, ws, we, _ in WAVES:
            rw = run_adaptive_portfolio(pspec, perp_assets, perp_sigs, btc, btc_vs, meso, mode, ws, we)
            if rw["net_ret_pct"] > 0:
                pos_w += 1
            w_cells.append(f"{rw['net_ret_pct']:+.1f}% (DD {rw['max_dd_mtm']:.1f}%)")
        w_cells.append(f"{r_ho['net_ret_pct']:+.1f}% (DD {r_ho['max_dd_mtm']:.1f}%)")
        wave_rows.append(w_cells)

        comp_rows.append([
            name,
            f"{pos_w}/5",
            f"{r_tr['net_ret_pct']:+.1f}% (DD {r_tr['max_dd_mtm']:.1f}%, Sh {r_tr['sharpe']:.2f})",
            f"{r_wf['net_ret_pct']:+.1f}% (DD {r_wf['max_dd_mtm']:.1f}%, Sh {r_wf['sharpe']:.2f})",
            f"{r_ho['net_ret_pct']:+.1f}% (DD {r_ho['max_dd_mtm']:.1f}%, Sh {r_ho['sharpe']:.2f}, n={r_ho['n_trades']})",
            f"{r_ho['max_loss_streak']}L / All:{max(r_tr['max_loss_streak'], r_wf['max_loss_streak'], r_ho['max_loss_streak'])}L",
        ])

    md = [
        f"# Исследование структурных мезо-циклов (7–90 дней) и адаптации ({datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')})\n",
        "> Проверка гипотезы: улучшает ли адаптация к многомасштабным структурным циклам (рыночное плечо 7d/30d, ширина альтсезона 14d/30d, ширина тренда 1d, сжатие/экспансия волатильности 7d/30d/90d, адаптивный трейлинг по макрофазе) эталонный `Portfolio_A_Core` **без переобучения**.\n",
        "## 1. Диагностика зависимостей на сделках `Portfolio_A_Core` (Train vs WF_OOS, Holdout закрыт!)\n",
        md_table(["Состояние структурного мезо-цикла", "Train (2020–2024)", "WF_OOS (2025–26Q1)", "Устойчивость"], diag_rows),
        "\n## 2. Бар-за-баром сравнение политик адаптации против `A_Base` (10 альтов + контроль на 15 монетах)\n",
        md_table(["Вариант адаптации", "Волны+", "Train (2020–2024)", "WF_OOS (2025–26Q1)", "HOLDOUT (2026-05+)", "Стрик HO / All"], comp_rows),
        "\n## 3. Разбивка по всем 5 волнам + Holdout (MtM MaxDD)\n",
        md_table(["Вариант", "W1 20-21 Бык", "W2 22 Медведь", "W3 23 Флэт", "W4 24 Бык", "W5 25-26 OOS", "HOLDOUT 26"], wave_rows),
    ]

    out_path = REPORTS_DIR / "meso_cycles_report.md"
    out_path.write_text("\n".join(md), encoding="utf-8")
    log.info("Готово за %.1f сек! Отчёт: %s", time.time() - t0, out_path)


if __name__ == "__main__":
    main()
