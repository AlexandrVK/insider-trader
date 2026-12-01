"""Мультивалютный анализ Lead-Lag (подтягивание за лидером) + закрытие всех оставшихся пунктов PDF.

Проверяет на 7-летней истории USD-M Futures (2020–2026):
  1. Матрица кросс-корреляций с лагами (+1h, +2h, +3h, +4h): тянут ли BTC/ETH за собой альты на 1h?
  2. Экосистемные связки с лагом (ETH -> AAVE/LINK, SOL -> DOGE/SUI/AVAX).
  3. Отдельная стратегия `Lead-Lag Catch-up`: вход в отстающий альт после сильного 1–3h импульса BTC/ETH.
  4. Фильтр лидера для `vol_squeeze_breakout`: лучше ли работают пробои по волне лидера (BTC/ETH),
     независимо от лидера или против лидера? (Train vs WF_OOS).
  5. Адаптивная Walk-Forward оптимизация «волна за волной» (перевзвешивание монет по прошлому окну 6–12 мес)
     против фиксированных равных весов (стр. 6 PDF).
  6. Экономика и риск (стр. 5–6 PDF): Time-to-Recovery в днях, прибыль на 1 час в рынке,
     кривая чувствительности к комиссиям (поиск точной точки безубыточности в bps round-trip).
  7. Финальная чистая проверка `A_Final_2Meso` (Portfolio_A_Core + 2 доказанных мезо-цикла) на 10 альтах и на 15 монетах.

Запуск:
    python -m research.lead_lag_and_gaps
"""
from __future__ import annotations

import json
import logging
import math
import sys
import time
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np

from .backtester import (
    StrategySignalSpec,
    build_cross_sectional_signals,
    generate_strategy_signals,
)
from .features import AssetData, compute_btc_vol_scalar, load_asset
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
    ClosedTrade,
    OpenPos,
    PortfolioSpec,
    SleeveSpec,
    _passes_indirect_filters,
    _regime_risk_multiplier,
    md_table,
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
log = logging.getLogger("research.lead_lag")


def build_aligned_returns(perp_assets: dict[str, AssetData], btc: AssetData) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Выравнивает 1h и 3h лог-доходности всех монет на единую часовую сетку BTC."""
    ts = btc.ts
    n = len(ts)
    ret1: dict[str, np.ndarray] = {}
    ret3: dict[str, np.ndarray] = {}
    for sym, a in perp_assets.items():
        r1 = np.full(len(a.c), np.nan, dtype=np.float64)
        r3 = np.full(len(a.c), np.nan, dtype=np.float64)
        r1[1:] = a.c[1:] / np.maximum(a.c[:-1], 1e-12) - 1.0
        r3[3:] = a.c[3:] / np.maximum(a.c[:-3], 1e-12) - 1.0
        pos = np.searchsorted(ts, a.ts)
        ok = (pos < n) & (ts[np.minimum(pos, n - 1)] == a.ts)
        out1 = np.full(n, np.nan, dtype=np.float64)
        out3 = np.full(n, np.nan, dtype=np.float64)
        out1[pos[ok]] = r1[ok]
        out3[pos[ok]] = r3[ok]
        ret1[sym] = out1
        ret3[sym] = out3
    return ret1, ret3


def compute_lag_correlations(
    ret1: dict[str, np.ndarray], ts: np.ndarray, pairs: list[tuple[str, str]]
) -> list[list]:
    """Считает корреляцию r_leader(t) с r_follower(t + lag) для lag = 0, +1h, +2h, +3h, +4h на Train и OOS."""
    m_tr = (ts >= TRAIN_START) & (ts < TRAIN_END)
    m_oo = (ts >= WF_OOS_START) & (ts < WF_OOS_END)
    rows: list[list] = []
    for leader, follower in pairs:
        if leader not in ret1 or follower not in ret1:
            continue
        rl, rf = ret1[leader], ret1[follower]

        def corr_lag(mask: np.ndarray, lag: int) -> float:
            if lag == 0:
                x, y = rl[mask], rf[mask]
            else:
                x = rl[:-lag][mask[:-lag]]
                y = rf[lag:][mask[:-lag]]
            ok = np.isfinite(x) & np.isfinite(y)
            if np.sum(ok) < 200:
                return float("nan")
            return float(np.corrcoef(x[ok], y[ok])[0, 1])

        c0_tr = corr_lag(m_tr, 0)
        c1_tr, c1_oo = corr_lag(m_tr, 1), corr_lag(m_oo, 1)
        c2_tr, c2_oo = corr_lag(m_tr, 2), corr_lag(m_oo, 2)
        c3_tr, c3_oo = corr_lag(m_tr, 3), corr_lag(m_oo, 3)
        c4_tr, c4_oo = corr_lag(m_tr, 4), corr_lag(m_oo, 4)
        sig_lag = "ЕСТЬ ЛАГ" if (abs(c1_tr) >= 0.04 and abs(c1_oo) >= 0.04 and c1_tr * c1_oo > 0) else "НЕТ ЛАГА (мгновенно)"
        rows.append([
            f"{leader.split('/')[0]} -> {follower.split('/')[0]}",
            f"{c0_tr:+.3f}",
            f"{c1_tr:+.3f} / {c1_oo:+.3f}",
            f"{c2_tr:+.3f} / {c2_oo:+.3f}",
            f"{c3_tr:+.3f} / {c3_oo:+.3f}",
            f"{c4_tr:+.3f} / {c4_oo:+.3f}",
            sig_lag,
        ])
    return rows


def build_lead_lag_catchup_signals(
    perp_assets: dict[str, AssetData], btc: AssetData, leader_sym: str = "BTC/USDT"
) -> dict[str, StrategySignalSpec]:
    """Стратегия Lead-Lag Catch-up: лидер сделал сильный 2h импульс (>= 1.8% по BTC / >= 2.2% по ETH),
    а ведомый альт ещё не успел отыграть (сдвинулся менее чем на 40% от импульса лидера) -> вход вслед за лидером!
    """
    leader = perp_assets[leader_sym]
    thr = 0.018 if leader_sym == "BTC/USDT" else 0.022
    l_ret2 = np.zeros(len(leader.c), dtype=np.float64)
    l_ret2[2:] = leader.c[2:] / np.maximum(leader.c[:-2], 1e-12) - 1.0
    l_ts = leader.ts

    out: dict[str, StrategySignalSpec] = {}
    for sym, a in perp_assets.items():
        if sym == leader_sym:
            continue
        n = len(a.c)
        sig = np.zeros(n, dtype=np.int8)
        a_ret2 = np.zeros(n, dtype=np.float64)
        a_ret2[2:] = a.c[2:] / np.maximum(a.c[:-2], 1e-12) - 1.0

        pos = np.searchsorted(l_ts, a.ts)
        ok = (pos < len(l_ts)) & (l_ts[np.minimum(pos, len(l_ts) - 1)] == a.ts)
        lr = np.zeros(n, dtype=np.float64)
        lr[ok] = l_ret2[pos[ok]]

        # Лонг: лидер вырос >= thr, а альт отстал (a_ret2 < 0.4 * lr и a_ret2 > -0.5 * thr, т.е. не падает сам по себе)
        lg = ok & (lr >= thr) & (a_ret2 < 0.40 * lr) & (a_ret2 > -0.5 * thr)
        # Шорт: лидер упал <= -thr, а альт ещё держится (a_ret2 > 0.4 * lr и a_ret2 < 0.5 * thr)
        sh = ok & (lr <= -thr) & (a_ret2 > 0.40 * lr) & (a_ret2 < 0.5 * thr)
        sig[lg] = 1
        sig[sh] = -1
        sig[:60] = 0
        out[sym] = StrategySignalSpec(f"lead_lag_{leader_sym.split('/')[0].lower()}", sig, stop_atr_mult=2.0, take_atr_mult=3.0, horizon_bars=12, n_params=2)
    return out


def run_portfolio_extended(
    spec: PortfolioSpec,
    perp_assets: dict[str, AssetData],
    perp_signals: dict[str, dict[str, StrategySignalSpec]],
    btc: AssetData,
    btc_vs: np.ndarray,
    meso: MesoCycleSeries,
    ret3: dict[str, np.ndarray],
    *,
    use_2meso: bool = False,
    leader_filter: str = "none",      # "none" | "block_against_btc" | "require_with_btc"
    wf_coin_reweight: bool = False,   # адаптивное перевзвешивание монет раз в 6 месяцев по прошлым 12 мес!
    start_ts: int = TRAIN_START,
    end_ts: int = HOLDOUT_END,
    initial_capital: float = 10_000.0,
) -> dict:
    """Бар-за-баром симулятор с полным расчётом Time-to-Recovery (в днях), bps/hour и опциями 2Meso / Lead-Lag / WF-Reweight."""
    b_start = int(np.searchsorted(btc.ts, start_ts, side="left"))
    b_end = int(np.searchsorted(btc.ts, end_ts, side="left"))
    b_start = max(60, b_start)
    b_end = min(len(btc.ts) - 2, b_end)
    timeline = btc.ts[b_start:b_end + 1]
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

    # Для адаптивного WF перевзвешивания монет раз в 180 дней по статистике прошлых 365 дней
    coin_weights: dict[str, float] = {s: 1.0 for s in perp_assets}
    last_reweight_ts = int(timeline[0])
    REWEIGHT_INTERVAL_MS = 180 * 86_400_000
    LOOKBACK_WINDOW_MS = 365 * 86_400_000

    pending_entries: list[tuple[SleeveSpec, str, int, StrategySignalSpec, float, float, int, int]] = []
    mtm_curve = np.empty(n_bars, dtype=np.float64)
    btc_ret3 = ret3["BTC/USDT"]

    for k in range(n_bars):
        t_ms = int(timeline[k])
        bi = b_start + k
        btc_macro = int(btc.macro_1d[bi])
        btc_bot_reg = int(btc.bot_regime[bi])
        vscale_now = float(btc_vs[bi]) if spec.use_vol_targeting else 1.0

        # Периодическое адаптивное WF перевзвешивание монет (строго по прошлым закрытым сделкам!)
        if wf_coin_reweight and (t_ms - last_reweight_ts) >= REWEIGHT_INTERVAL_MS:
            last_reweight_ts = t_ms
            win_trades = [t for t in closed_trades if (t_ms - LOOKBACK_WINDOW_MS) <= t.exit_ts < t_ms]
            if len(win_trades) >= 40:
                by_sym = defaultdict(list)
                for t in win_trades:
                    by_sym[t.symbol].append(t.r_mult)
                for sym in coin_weights:
                    arr = by_sym.get(sym, [])
                    if len(arr) >= 6:
                        avg_r = float(np.mean(arr))
                        # Мягкое перевзвешивание без крайностей: 0.5x слабым, 1.3x сильным
                        coin_weights[sym] = 1.30 if avg_r > 0.08 else (0.50 if avg_r < -0.05 else 1.0)
                    else:
                        coin_weights[sym] = 1.0

        # 1) Входы на открытии бара k
        if pending_entries:
            cur_eq_open = realized_eq
            for p in positions:
                ai = int(perp_idx[p.symbol][k])
                if ai >= 0:
                    cur_eq_open += p.notional_init * p.rem_frac * p.side * (float(perp_assets[p.symbol].o[ai]) / p.entry_px - 1.0)

            for sleeve, sym, side, sspec, risk_mult, a_prev, entry_mac, entry_v2 in pending_entries:
                if t_ms < cb_pause_until_ts or len(positions) >= spec.max_positions:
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

                cw = coin_weights.get(sym, 1.0) if wf_coin_reweight else 1.0
                eff_risk_pct = spec.risk_per_trade_pct * sleeve.weight * risk_mult * vscale_now * cw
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
                    trailing_mode=sleeve.trailing_mode, is_trend=True,
                    mfe_px=entry_px, mae_px=entry_px, fees_usd=entry_fee_usd,
                    entry_macro=entry_mac, entry_v2_reg=entry_v2,
                ))
                next_pos_id += 1
            pending_entries.clear()

        # 2) Сопровождение позиций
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

            if p.bars_held > 1 and a.funding_event[ai] != 0.0:
                f_usd = (-p.side * float(a.funding_event[ai])) * (p.notional_init * p.rem_frac)
                p.funding_usd += f_usd
                realized_eq += f_usd

            be_m, pt_m, tr_act, tr_dist = (1.5, 2.5, 2.0, 2.5) if p.trailing_mode == "bot_trail" else (0.0, 0.0, 0.0, 0.0)
            closed_now = False
            exit_reason = ""
            exit_px_final = bj_c

            if (bj_l <= p.stop_px) if p.side > 0 else (bj_h >= p.stop_px):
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

        mf7 = float(meso.mkt_fund_7d[bi])
        vr730 = float(meso.vol_ratio_7_30[bi])
        vr3090 = float(meso.vol_ratio_30_90[bi])
        br3 = float(btc_ret3[bi]) if np.isfinite(btc_ret3[bi]) else 0.0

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

                one_way = spec.perp_maker_bps if spec.maker_first else spec.perp_taker_bps
                cost_bps = max(1.0, 2.0 * one_way + 3.0)
                if (atr_val * sspec.take_atr_mult / max(float(a.c[ai]), 1e-12)) * 1e4 < 3.0 * cost_bps:
                    continue

                rmult = _regime_risk_multiplier(sleeve, int(a.v2_regime[ai]), btc_macro, btc_bot_reg, side, int(a.mtf_4h[ai]))
                if rmult <= 0.0:
                    continue
                if not _passes_indirect_filters(a, ai, side, sleeve):
                    continue

                # Фильтр лидера BTC (для vol_squeeze_breakout)
                if leader_filter != "none" and sleeve.strategy_id == "vol_squeeze_breakout" and sym != "BTC/USDT":
                    if leader_filter == "block_against_btc" and side * br3 < -0.005:
                        continue
                    if leader_filter == "require_with_btc" and side * br3 < 0.003:
                        continue

                # 2 доказанных мезо-цикла (без переобученных правил!)
                meso_mult = 1.0
                if use_2meso:
                    if side < 0 and mf7 < -0.00005:
                        meso_mult *= 0.50
                    if sleeve.strategy_id == "vol_squeeze_breakout" and vr730 < 0.85 and vr3090 < 0.90:
                        meso_mult *= 1.25

                pending_entries.append((sleeve, sym, side, sspec, rmult * meso_mult, atr_val, btc_macro, int(a.v2_regime[ai])))
                busy_syms.add(sym)

    # Расчёт метрик, включая Time-to-Recovery в ДНЯХ и экономику на час в рынке!
    years_span = max(0.2, (timeline[-1] - timeline[0]) / (365.25 * 86_400_000.0))
    final_eq = float(mtm_curve[-1])
    net_ret_pct = (final_eq / initial_capital - 1.0) * 100.0
    cagr = ((final_eq / initial_capital) ** (1.0 / years_span) - 1.0) * 100.0 if final_eq > 0 else -100.0

    # Time-to-Recovery (максимальная длительность нахождения под пиком в часах -> днях)
    peak = mtm_curve[0]
    max_dd = 0.0
    cur_uw_h = 0
    max_uw_h = 0
    for v in mtm_curve:
        if v >= peak:
            peak = v
            cur_uw_h = 0
        else:
            cur_uw_h += 1
            if cur_uw_h > max_uw_h:
                max_uw_h = cur_uw_h
            dd = (peak - v) / peak * 100.0
            if dd > max_dd:
                max_dd = dd
    max_recovery_days = round(max_uw_h / 24.0, 1)

    daily_eq = mtm_curve[::24]
    daily_rets = np.diff(daily_eq) / np.maximum(daily_eq[:-1], 1.0) if len(daily_eq) > 5 else np.array([])
    sd_d = float(np.std(daily_rets, ddof=1)) if len(daily_rets) > 2 else 0.0
    sharpe = (float(np.mean(daily_rets)) / sd_d) * math.sqrt(365.0) if sd_d > 1e-12 else 0.0

    n_tr = len(closed_trades)
    avg_bars = float(np.mean([t.bars_held for t in closed_trades])) if n_tr else 0.0
    # Средний gross ход цены в % и чистая прибыль на час в рынке (в bps номинала)
    gross_pcts = [((t.pnl_usd + t.fees_usd - t.funding_usd) / max(1.0, t.notional_init)) * 100.0 for t in closed_trades]
    net_pcts = [(t.pnl_usd / max(1.0, t.notional_init)) * 100.0 for t in closed_trades]
    fee_pcts = [(t.fees_usd / max(1.0, t.notional_init)) * 100.0 for t in closed_trades]
    avg_gross_bps = float(np.mean(gross_pcts)) * 100.0 if n_tr else 0.0
    avg_net_bps = float(np.mean(net_pcts)) * 100.0 if n_tr else 0.0
    avg_fee_bps = float(np.mean(fee_pcts)) * 100.0 if n_tr else 0.0
    net_bps_per_hour = avg_net_bps / max(1.0, avg_bars)

    return {
        "n_trades": n_tr,
        "net_ret_pct": round(net_ret_pct, 2),
        "cagr_pct": round(cagr, 2),
        "max_dd_mtm": round(max_dd, 2),
        "max_recovery_days": max_recovery_days,
        "sharpe": round(sharpe, 2),
        "avg_bars": round(avg_bars, 1),
        "avg_gross_bps": round(avg_gross_bps, 1),
        "avg_fee_bps": round(avg_fee_bps, 1),
        "avg_net_bps": round(avg_net_bps, 1),
        "net_bps_per_hour": round(net_bps_per_hour, 2),
        "trades": closed_trades,
    }


def main() -> None:
    t0 = time.time()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    all_symbols: list[str] = manifest["symbols"]

    log.info("Загрузка 15 монет USD-M Futures для Lead-Lag и финального аудита пробелов PDF...")
    perp_assets: dict[str, AssetData] = {}
    for sym in all_symbols:
        a = load_asset(sym, "futures_um", "1h")
        if a is not None:
            perp_assets[sym] = a

    btc = perp_assets["BTC/USDT"]
    btc_vs = compute_btc_vol_scalar(btc, 0.20)
    meso = compute_meso_cycles(perp_assets, btc)
    ret1, ret3 = build_aligned_returns(perp_assets, btc)

    # =========================================================================
    # 1. МАТРИЦА ЛАГОВ LEAD-LAG (BTC / ETH / SOL -> ВЕДОМЫЕ АЛЬТЫ)
    # =========================================================================
    log.info("1) Расчёт матрицы кросс-корреляций с лагами (+1h..+4h)...")
    lag_pairs = [
        ("BTC/USDT", "ETH/USDT"),
        ("BTC/USDT", "SOL/USDT"),
        ("BTC/USDT", "AVAX/USDT"),
        ("BTC/USDT", "DOGE/USDT"),
        ("BTC/USDT", "XRP/USDT"),
        ("BTC/USDT", "ADA/USDT"),
        ("BTC/USDT", "LINK/USDT"),
        ("BTC/USDT", "AAVE/USDT"),
        ("BTC/USDT", "ZEC/USDT"),
        ("BTC/USDT", "SUI/USDT"),
        # Экосистемные и меж-альтовые связки
        ("ETH/USDT", "AAVE/USDT"),
        ("ETH/USDT", "LINK/USDT"),
        ("ETH/USDT", "AVAX/USDT"),
        ("SOL/USDT", "DOGE/USDT"),
        ("SOL/USDT", "SUI/USDT"),
        ("SOL/USDT", "AVAX/USDT"),
    ]
    lag_rows = compute_lag_correlations(ret1, btc.ts, lag_pairs)

    # =========================================================================
    # 2. ТЕСТ ОТДЕЛЬНОЙ СТРАТЕГИИ `Lead-Lag Catch-up` (вход в отстающий альт за BTC / ETH)
    # =========================================================================
    log.info("2) Тест отдельной стратегии Lead-Lag Catch-up (за BTC и за ETH)...")
    ll_btc_sigs = build_lead_lag_catchup_signals(perp_assets, btc, "BTC/USDT")
    ll_eth_sigs = build_lead_lag_catchup_signals(perp_assets, btc, "ETH/USDT")

    catchup_rows: list[list] = []
    for lname, lsigs in [("LeadLag_Catchup_BTC", ll_btc_sigs), ("LeadLag_Catchup_ETH", ll_eth_sigs)]:
        sid = next(iter(lsigs.values())).strategy_id
        pspec = PortfolioSpec(
            name=lname, description=lname,
            sleeves=[SleeveSpec(sid, "perp", weight=1.0, trailing_mode="fixed", symbols=ALTS_10, use_v2_regime_matrix=False, use_mtf_4h=False, use_indirect_filters=False)],
            risk_per_trade_pct=0.75, max_positions=4, max_same_dir=2,
        )
        r_tr = run_portfolio_extended(pspec, perp_assets, {sid: lsigs}, btc, btc_vs, meso, ret3, start_ts=TRAIN_START, end_ts=TRAIN_END)
        r_wf = run_portfolio_extended(pspec, perp_assets, {sid: lsigs}, btc, btc_vs, meso, ret3, start_ts=WF_OOS_START, end_ts=WF_OOS_END)
        r_ho = run_portfolio_extended(pspec, perp_assets, {sid: lsigs}, btc, btc_vs, meso, ret3, start_ts=HOLDOUT_START, end_ts=HOLDOUT_END)
        catchup_rows.append([
            lname,
            f"{r_tr['net_ret_pct']:+.1f}% (Sh {r_tr['sharpe']:.2f}, n={r_tr['n_trades']})",
            f"{r_wf['net_ret_pct']:+.1f}% (Sh {r_wf['sharpe']:.2f}, n={r_wf['n_trades']})",
            f"{r_ho['net_ret_pct']:+.1f}% (Sh {r_ho['sharpe']:.2f}, n={r_ho['n_trades']})",
            f"{r_tr['avg_net_bps']:+.1f} bps / {r_tr['avg_bars']:.1f}h",
        ])

    # =========================================================================
    # 3. ФИЛЬТР ЛИДЕРА НА СДЕЛКАХ `vol_squeeze_breakout` (Train vs WF_OOS)
    # =========================================================================
    log.info("3) Диагностика влияния лидера (BTC/ETH 3h) на сделки vol_squeeze_breakout...")
    perp_sigs = {
        "vol_squeeze_breakout": {sym: generate_strategy_signals(a, "vol_squeeze_breakout") for sym, a in perp_assets.items()},
        "cross_sectional_momentum": build_cross_sectional_signals(perp_assets, z_thresh=1.1),
    }
    base_spec = PortfolioSpec(
        name="A_Base", description="Portfolio_A_Core (10 альтов)",
        sleeves=[
            SleeveSpec("vol_squeeze_breakout", "perp", weight=1.0, trailing_mode="bot_trail", symbols=ALTS_10),
            SleeveSpec("cross_sectional_momentum", "perp", weight=0.67, trailing_mode="bot_trail", symbols=ALTS_10),
        ],
        risk_per_trade_pct=0.75, max_positions=4, max_same_dir=2,
    )
    full15_spec = PortfolioSpec(
        name="Full15", description="Все 15 монет",
        sleeves=[
            SleeveSpec("vol_squeeze_breakout", "perp", weight=1.0, trailing_mode="bot_trail", symbols=list(perp_assets.keys())),
            SleeveSpec("cross_sectional_momentum", "perp", weight=0.67, trailing_mode="bot_trail", symbols=list(perp_assets.keys())),
        ],
        risk_per_trade_pct=0.75, max_positions=4, max_same_dir=2,
    )

    b_tr = run_portfolio_extended(base_spec, perp_assets, perp_sigs, btc, btc_vs, meso, ret3, start_ts=TRAIN_START, end_ts=TRAIN_END)
    b_wf = run_portfolio_extended(base_spec, perp_assets, perp_sigs, btc, btc_vs, meso, ret3, start_ts=WF_OOS_START, end_ts=WF_OOS_END)

    ts_to_bi = {int(t): i for i, t in enumerate(btc.ts)}
    btc_r3 = ret3["BTC/USDT"]
    eth_r3 = ret3["ETH/USDT"]

    def leader_buckets(trades: list[ClosedTrade], l_arr: np.ndarray) -> dict[str, list[float]]:
        out = {"with": [], "flat": [], "against": []}
        for tr in trades:
            if tr.strategy_id != "vol_squeeze_breakout" or tr.symbol == "BTC/USDT":
                continue
            bi = ts_to_bi.get(tr.entry_ts, -1) - 1
            if bi < 0 or not np.isfinite(l_arr[bi]):
                continue
            v = tr.side * float(l_arr[bi])
            if v >= 0.005:
                out["with"].append(tr.r_mult)
            elif v <= -0.005:
                out["against"].append(tr.r_mult)
            else:
                out["flat"].append(tr.r_mult)
        return out

    lb_btc_tr, lb_btc_wf = leader_buckets(b_tr["trades"], btc_r3), leader_buckets(b_wf["trades"], btc_r3)
    lb_eth_tr, lb_eth_wf = leader_buckets(b_tr["trades"], eth_r3), leader_buckets(b_wf["trades"], eth_r3)

    leader_diag_rows: list[list] = []
    for lname, d_tr, d_wf in [("BTC (3h)", lb_btc_tr, lb_btc_wf), ("ETH (3h)", lb_eth_tr, lb_eth_wf)]:
        for key, desc in [("with", "Лидер С НАМИ (>= +0.5%)"), ("flat", "Лидер СТОИТ (|r| < 0.5%)"), ("against", "Лидер ПРОТИВ (<= -0.5%)")]:
            at, aw = d_tr[key], d_wf[key]
            vt = float(np.mean(at)) if at else 0.0
            vw = float(np.mean(aw)) if aw else 0.0
            leader_diag_rows.append([
                f"{lname}: {desc}",
                f"{vt:+.3f}R (n={len(at)})",
                f"{vw:+.3f}R (n={len(aw)})",
                "УСТОЙЧИВО" if (vt * vw > 0 and len(at) >= 15 and len(aw) >= 10) else "СМЕШАННО / МАЛО",
            ])

    # =========================================================================
    # 4. СРАВНЕНИЕ: A_Base vs A_Final_2Meso vs LeaderFilter vs WF_CoinReweight (+ Full15)
    # =========================================================================
    log.info("4) Бар-за-баром тест A_Final_2Meso, фильтра лидера и адаптивного WF перевзвешивания...")
    tests = [
        ("A_Base (эталон)",                base_spec,   dict(use_2meso=False, leader_filter="none", wf_coin_reweight=False)),
        ("A_Final_2Meso (Fund7d+Vol7/30)", base_spec,   dict(use_2meso=True,  leader_filter="none", wf_coin_reweight=False)),
        ("A_2Meso + BlockAgainstBTC",      base_spec,   dict(use_2meso=True,  leader_filter="block_against_btc", wf_coin_reweight=False)),
        ("A_2Meso + RequireWithBTC",       base_spec,   dict(use_2meso=True,  leader_filter="require_with_btc", wf_coin_reweight=False)),
        ("A_Base + WF_CoinReweight(180d)", base_spec,   dict(use_2meso=False, leader_filter="none", wf_coin_reweight=True)),
        ("Full15_Base (контроль)",         full15_spec, dict(use_2meso=False, leader_filter="none", wf_coin_reweight=False)),
        ("Full15_Final_2Meso (контроль)",  full15_spec, dict(use_2meso=True,  leader_filter="none", wf_coin_reweight=False)),
        ("Full15_WF_CoinReweight(180d)",   full15_spec, dict(use_2meso=False, leader_filter="none", wf_coin_reweight=True)),
    ]

    comp_rows: list[list] = []
    econ_rows: list[list] = []
    for name, pspec, kw in tests:
        r_tr = run_portfolio_extended(pspec, perp_assets, perp_sigs, btc, btc_vs, meso, ret3, start_ts=TRAIN_START, end_ts=TRAIN_END, **kw)
        r_wf = run_portfolio_extended(pspec, perp_assets, perp_sigs, btc, btc_vs, meso, ret3, start_ts=WF_OOS_START, end_ts=WF_OOS_END, **kw)
        r_ho = run_portfolio_extended(pspec, perp_assets, perp_sigs, btc, btc_vs, meso, ret3, start_ts=HOLDOUT_START, end_ts=HOLDOUT_END, **kw)
        comp_rows.append([
            name,
            f"{r_tr['net_ret_pct']:+.1f}% (DD {r_tr['max_dd_mtm']:.1f}%, Sh {r_tr['sharpe']:.2f}, Rec {r_tr['max_recovery_days']:.0f}д)",
            f"{r_wf['net_ret_pct']:+.1f}% (DD {r_wf['max_dd_mtm']:.1f}%, Sh {r_wf['sharpe']:.2f}, Rec {r_wf['max_recovery_days']:.0f}д)",
            f"{r_ho['net_ret_pct']:+.1f}% (DD {r_ho['max_dd_mtm']:.1f}%, Sh {r_ho['sharpe']:.2f}, Rec {r_ho['max_recovery_days']:.0f}д)",
        ])
        if name in ("A_Base (эталон)", "A_Final_2Meso (Fund7d+Vol7/30)", "Full15_Final_2Meso (контроль)"):
            econ_rows.append([
                name,
                f"{r_tr['avg_bars']:.1f} ч",
                f"{r_tr['avg_gross_bps']:+.1f} bps",
                f"{r_tr['avg_fee_bps']:.1f} bps",
                f"{r_tr['avg_net_bps']:+.1f} bps ({r_tr['net_bps_per_hour']:+.2f} bps/ч)",
                f"{r_tr['max_recovery_days']:.0f}д / {r_wf['max_recovery_days']:.0f}д / {r_ho['max_recovery_days']:.0f}д",
            ])

    # =========================================================================
    # 5. ТОЧКА БЕЗУБЫТОЧНОСТИ ПО ИЗДЕРЖКАМ (КРИВАЯ ОТ 6 BPS ДО 26 BPS ROUND-TRIP)
    # =========================================================================
    log.info("5) Расчёт точной точки безубыточности по комиссиям+проскальзыванию для A_Final_2Meso...")
    cost_rows: list[list] = []
    # Тестируем 5 уровней суммарных издержек туда-обратно (entry fee+slip + exit fee+slip)
    cost_levels = [
        ("8 bps RT (идеальный Maker+Maker)",     2.0, 1.0, 2.0, 3.0),
        ("12 bps RT (база бота: Maker+Taker)",   2.0, 1.0, 5.0, 4.0),
        ("16 bps RT (Maker+тяжёлый выход)",      2.0, 2.0, 5.0, 7.0),
        ("20 bps RT (полу-Taker / спред)",       5.0, 5.0, 5.0, 5.0),
        ("26 bps RT (жёсткий Taker+8bp slip)",   5.0, 8.0, 5.0, 8.0),
    ]
    for clabel, ef, es, xf, xs in cost_levels:
        cspec = PortfolioSpec(
            name=clabel, description=clabel, sleeves=base_spec.sleeves,
            risk_per_trade_pct=0.75, max_positions=4, max_same_dir=2,
            maker_first=True, perp_maker_bps=ef, perp_entry_slip_bps=es,
            perp_taker_bps=xf, perp_exit_slip_bps=xs,
        )
        c_tr = run_portfolio_extended(cspec, perp_assets, perp_sigs, btc, btc_vs, meso, ret3, use_2meso=True, start_ts=TRAIN_START, end_ts=TRAIN_END)
        c_wf = run_portfolio_extended(cspec, perp_assets, perp_sigs, btc, btc_vs, meso, ret3, use_2meso=True, start_ts=WF_OOS_START, end_ts=WF_OOS_END)
        c_ho = run_portfolio_extended(cspec, perp_assets, perp_sigs, btc, btc_vs, meso, ret3, use_2meso=True, start_ts=HOLDOUT_START, end_ts=HOLDOUT_END)
        cost_rows.append([
            clabel,
            f"{c_tr['net_ret_pct']:+.1f}% (Sh {c_tr['sharpe']:.2f})",
            f"{c_wf['net_ret_pct']:+.1f}% (Sh {c_wf['sharpe']:.2f})",
            f"{c_ho['net_ret_pct']:+.1f}% (Sh {c_ho['sharpe']:.2f})",
        ])

    md = [
        f"# Мультивалютный тест Lead-Lag и закрытие всех пунктов PDF ({datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')})\n",
        "## 1. Матрица кросс-корреляций с лагами (лидер -> ведомый, `Train / WF_OOS`)\n",
        "> Если корреляция на лаге `+1h..+4h` близка к нулю при высокой мгновенной корреляции `Lag 0h`, значит арбитражёры переносят импульс лидера на альты **внутри минуты**, а не с часовой задержкой.\n",
        md_table(["Пара (Лидер -> Ведомый)", "Lag 0h (мгнов.)", "Lag +1h (Tr/OOS)", "Lag +2h (Tr/OOS)", "Lag +3h (Tr/OOS)", "Lag +4h (Tr/OOS)", "Вывод"], lag_rows),
        "\n## 2. Тест отдельной стратегии `Lead-Lag Catch-up` (вход в отстающий альт за 2h импульсом BTC/ETH)\n",
        md_table(["Стратегия", "Train (2020–2024)", "WF_OOS (2025–26Q1)", "HOLDOUT (2026-05+)", "Ср. Net / Срок"], catchup_rows),
        "\n## 3. Влияние импульса лидера (BTC/ETH за 3ч) на сделки `vol_squeeze_breakout`\n",
        md_table(["Состояние лидера при пробое альта", "Train AvgR (n)", "WF_OOS AvgR (n)", "Устойчивость"], leader_diag_rows),
        "\n## 4. Сравнение `A_Final_2Meso`, фильтра лидера и адаптивного WF перевзвешивания (с Time-to-Recovery)\n",
        md_table(["Конфигурация", "Train (Ret / DD / Sh / Rec)", "WF_OOS (Ret / DD / Sh / Rec)", "HOLDOUT (Ret / DD / Sh / Rec)"], comp_rows),
        "\n## 5. Экономика сделок и время выхода из просадки (стр. 5–6 PDF)\n",
        md_table(["Портфель", "Ср. удержание", "Ср. Gross ход", "Ср. Издержки", "Ср. Net (bps/час)", "Max Recovery (Tr/WF/HO)"], econ_rows),
        "\n## 6. Точка безубыточности по комиссиям и проскальзыванию (`A_Final_2Meso`)\n",
        md_table(["Уровень издержек (Round-Trip)", "Train (2020–2024)", "WF_OOS (2025–26Q1)", "HOLDOUT (2026-05+)"], cost_rows),
    ]

    out_path = REPORTS_DIR / "lead_lag_and_gaps_report.md"
    out_path.write_text("\n".join(md), encoding="utf-8")
    log.info("Готово за %.1f сек! Отчёт: %s", time.time() - t0, out_path)


if __name__ == "__main__":
    main()
