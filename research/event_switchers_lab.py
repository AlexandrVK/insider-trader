"""Лаборатория 5 событийных переключателей (Event Switchers) поверх развёрнутого ядра v3.1.0
(`Vol35, risk 1.0%, cap 25%` + `StormDetector SW2+NoLongs`).

Каждый модуль 95–98% времени СПИТ и не вмешивается в ядро v3.1.0, а срабатывает только в узком
событийном окне:
  E1. `ShortSqueeze`       — зеркало к StormDetector: BTC 12h >= +5% (и 72h < +20%) -> блок SHORT + 5-й слот `squeeze_ignition` LONG.
  E1b.`ShortSqueeze_Block` — только блок базовых SHORT во время резкого пампа BTC >= +5%/12ч.
  E2. `PostStressUnlock`   — досрочная разблокировка LONG-пробоев `vol_squeeze_breakout` в хвосте `macro_stress`,
                             когда 24h волатильность BTC упала >=35% от 14d пика и BTC пробил 48h хай / EMA50.
  E3. `SpotWhaleDiv`       — аномальный выкуп на споте (`spot_vol_share` >= 85 перц. и >= 45%) при дисконте перпа
                             (`basis_z <= -1.2` или `basis_bps <= -5`) и зелёном потоке -> выделенный LONG слот.
  E4. `AltSeasonRotation`  — в `bull_trend` при `alt_breadth_7d >= 70%` снимает штраф 0.5x->1.0x у XSec LONG и блокирует XSec SHORT.
  E5. `ExtremeLeverageSnap`— разгрузка экстремального плеча (`|funding_z| >= 2.2` + базис) в момент пробоя EMA20 с потоком.

Строгий экзамен бар-за-баром: Train (2020-24), WF_OOS (2025-26Q1), Holdout (2026-05+), + контроль Full15.

Запуск:
    python -m research.event_switchers_lab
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
from .features import AssetData, align_asof, compute_btc_vol_scalar, donchian_np, load_asset, rolling_percentile_rank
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
log = logging.getLogger("research.event_switchers")


def _rolling_std_cumsum(arr: np.ndarray, w: int) -> np.ndarray:
    n = len(arr)
    out = np.zeros(n, dtype=np.float64)
    if n < w:
        return out
    c1 = np.concatenate([[0.0], np.cumsum(arr)])
    c2 = np.concatenate([[0.0], np.cumsum(arr * arr)])
    m = (c1[w:] - c1[:-w]) / w
    v = np.maximum(0.0, (c2[w:] - c2[:-w]) / w - m * m)
    out[w - 1:] = np.sqrt(v)
    return out


def _rolling_max(arr: np.ndarray, w: int) -> np.ndarray:
    n = len(arr)
    out = np.copy(arr)
    if n < w:
        return out
    win = np.lib.stride_tricks.sliding_window_view(arr, w)
    out[w - 1:] = np.max(win, axis=1)
    return out


def build_event_context(btc: AssetData, perp_assets: dict[str, AssetData], symbols: list[str]) -> dict[str, np.ndarray]:
    """Предрасчитывает строго каузальные флаги всех событий на таймлайне BTC."""
    n = len(btc.c)
    ret12 = np.zeros(n, dtype=np.float64)
    ret12[12:] = btc.c[12:] / np.maximum(btc.c[:-12], 1e-12) - 1.0
    ret72 = np.zeros(n, dtype=np.float64)
    ret72[72:] = btc.c[72:] / np.maximum(btc.c[:-72], 1e-12) - 1.0
    ret168 = np.zeros(n, dtype=np.float64)
    ret168[168:] = btc.c[168:] / np.maximum(btc.c[:-168], 1e-12) - 1.0

    # Базовый v3.1 StormDetector (SW2+NoLongs)
    storm_down = (ret12 <= -0.05) & (ret72 > -0.20)
    # E1: Зеркальный ShortSqueezeDetector
    squeeze_up = (ret12 >= 0.05) & (ret72 < 0.20)

    # E2: PostStressUnlock (в хвосте macro_stress волатильность упала >=35% от 14d пика + BTC пробил 48h хай или > EMA50)
    lr = np.zeros(n, dtype=np.float64)
    lr[1:] = np.diff(np.log(np.maximum(btc.c, 1e-12)))
    v24 = _rolling_std_cumsum(lr, 24)
    v24_pk14 = _rolling_max(v24, 336)  # 14d пик 24h волатильности
    _, btc_hi48 = donchian_np(btc.h, btc.l, 48)
    post_stress_unlock = (
        (btc.macro_1d == 2)
        & (v24_pk14 > 1e-6)
        & (v24 <= 0.65 * v24_pk14)
        & (((btc.c > btc_hi48) & (btc_hi48 > 0)) | ((btc.c > btc.ema50) & (btc.mtf_4h >= 0)))
    )

    # E4: AltSeasonRotation (доля альтов, обгоняющих BTC за 7 дней >= 70%)
    beat_cnt = np.zeros(n, dtype=np.float64)
    tot_cnt = np.zeros(n, dtype=np.float64)
    for sym in symbols:
        if sym == "BTC/USDT" or sym not in perp_assets:
            continue
        a = perp_assets[sym]
        r168 = np.zeros(len(a.c), dtype=np.float64)
        r168[168:] = a.c[168:] / np.maximum(a.c[:-168], 1e-12) - 1.0
        pos = np.searchsorted(a.ts, btc.ts)
        ok = pos < len(a.ts)
        ok[ok] &= (a.ts[pos[ok]] == btc.ts[ok])
        tot_cnt[ok] += 1.0
        beat_cnt[ok] += (r168[pos[ok]] > ret168[ok]).astype(np.float64)
    alt_breadth_7d = beat_cnt / np.maximum(tot_cnt, 1.0)
    alt_season = (btc.macro_1d == 1) & (alt_breadth_7d >= 0.70)

    return {
        "storm_down": storm_down,
        "squeeze_up": squeeze_up,
        "post_stress_unlock": post_stress_unlock,
        "alt_season": alt_season,
    }


def build_spot_whale_signals(perp_assets: dict[str, AssetData]) -> dict[str, StrategySignalSpec]:
    """E3: Спотовый выкуп против дисконта перпа (кит/ETF покупает спот, розница шортит фьюч)."""
    out: dict[str, StrategySignalSpec] = {}
    for sym, a in perp_assets.items():
        n = len(a.c)
        sig = np.zeros(n, dtype=np.int8)
        sp = np.nan_to_num(a.spot_vol_share, nan=0.0)
        sp_rank = rolling_percentile_rank(sp, 720)
        perp_discount = (a.basis_z <= -1.2) | (a.basis_bps <= -5.0)
        lg = (
            (sp >= 0.45)
            & (sp_rank >= 85.0)
            & perp_discount
            & (a.taker_imb >= 0.12)
            & (a.c > a.ema20)
            & (a.mtf_4h >= 0)
            & (a.rsi14 < 70.0)
        )
        sig[lg] = 1
        sig[:120] = 0
        out[sym] = StrategySignalSpec("spot_whale_div", sig, stop_atr_mult=2.2, take_atr_mult=4.8, horizon_bars=48, n_params=4)
    return out


def build_leverage_snap_signals(perp_assets: dict[str, AssetData]) -> dict[str, StrategySignalSpec]:
    """E5: Редкая разгрузка экстремального фандинга/базиса в момент пробоя EMA20 с потоком."""
    out: dict[str, StrategySignalSpec] = {}
    for sym, a in perp_assets.items():
        n = len(a.c)
        sig = np.zeros(n, dtype=np.int8)
        prev_ge = np.roll(a.c >= a.ema20, 1)
        prev_le = np.roll(a.c <= a.ema20, 1)
        prev_ge[0] = False
        prev_le[0] = False

        # Экстремальные лонги -> пробой EMA20 вниз
        sh = (
            (a.funding_z >= 2.2)
            & ((a.funding_rate >= 0.0005) | (a.basis_z >= 2.0))
            & prev_ge & (a.c < a.ema20)
            & (a.taker_imb <= -0.12)
            & (a.rsi14 > 32.0)
        )
        # Экстремальные шорты -> возврат выше EMA20
        lg = (
            (a.funding_z <= -2.2)
            & ((a.funding_rate <= -0.0003) | (a.basis_z <= -2.0))
            & prev_le & (a.c > a.ema20)
            & (a.taker_imb >= 0.12)
            & (a.rsi14 < 68.0)
        )
        sig[sh] = -1
        sig[lg] = 1
        sig[:120] = 0
        out[sym] = StrategySignalSpec("leverage_snap", sig, stop_atr_mult=2.2, take_atr_mult=4.4, horizon_bars=36, n_params=4)
    return out


def run_event_lab_sim(
    symbols: list[str],
    perp_assets: dict[str, AssetData],
    perp_sigs: dict[str, dict[str, StrategySignalSpec]],
    btc: AssetData,
    meso: MesoCycleSeries,
    ev_ctx: dict[str, np.ndarray],
    start_ts: int,
    end_ts: int,
    *,
    enable_e1_squeeze_slot: bool = False,
    enable_e1_block_shorts: bool = False,
    enable_e2_post_stress_unlock: bool = False,
    enable_e3_spot_whale: bool = False,
    enable_e4_alt_season: bool = False,
    enable_e5_lev_snap: bool = False,
) -> dict:
    """Точный бар-за-баром симулятор поверх v3.1.0 (Vol35, r1.0%, cap25% + StormDetector SW2+NoLongs)."""
    target_annual_vol = 0.35
    risk_per_trade_pct = 1.00
    max_position_pct = 25.0
    base_max_pos = 4
    base_max_same_dir = 2
    cb_dd_24h = 3.5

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
    event_pnls: dict[str, list[float]] = {
        "cascade_down": [], "squeeze_up": [], "spot_whale_div": [], "leverage_snap": [], "post_stress_vsq": []
    }
    next_id = 1
    eq_hist: deque[tuple[int, float]] = deque()
    stop_ts: deque[int] = deque()
    cb_until = 0
    pending: list[tuple[str, float, str, int, StrategySignalSpec, float, float, int, str]] = []
    mtm_curve = np.empty(n_bars, dtype=np.float64)

    EVENT_STRATS = {"cascade_down", "squeeze_up", "spot_whale_div", "leverage_snap"}

    for k in range(n_bars):
        t_ms = int(timeline[k])
        bi = b_start + k
        btc_macro = int(btc.macro_1d[bi])
        is_storm = bool(ev_ctx["storm_down"][bi])
        is_squeeze = bool(ev_ctx["squeeze_up"][bi])
        is_post_unlock = bool(ev_ctx["post_stress_unlock"][bi])
        is_alt_season = bool(ev_ctx["alt_season"][bi])
        vscale_now = max(0.35, min(1.25, float(btc_vs[bi])))

        if pending:
            cur_eq = realized_eq + sum(
                p.notional_init * p.rem_frac * p.side * (float(perp_assets[p.symbol].o[int(perp_idx[p.symbol][k])]) / p.entry_px - 1.0)
                for p in positions if int(perp_idx[p.symbol][k]) >= 0
            )
            gross_exp = sum(p.notional_init * p.rem_frac for p in positions)
            for sid, rscale, sym, side, sspec, cycle_m, a_prev, entry_mac, tag in pending:
                is_ev = sid in EVENT_STRATS
                max_p_eff = (base_max_pos + 1) if is_ev else base_max_pos
                max_sd_eff = (base_max_same_dir + 1) if is_ev else base_max_same_dir
                if t_ms < cb_until or len(positions) >= max_p_eff:
                    continue
                if any(p.symbol == sym for p in positions):
                    continue
                if sum(1 for p in positions if p.side == side) >= max_sd_eff:
                    continue
                # Лимит: не более 1 открытой событийной позиции одного типа
                if is_ev and sum(1 for p in positions if p.strategy_id == sid) >= 1:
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
                c_mult = max(0.25, min(1.35, cycle_m))
                risk_usd = cur_eq * (risk_per_trade_pct * rscale * c_mult * vscale_now / 100.0)
                if risk_usd < 1.0:
                    continue
                stop_frac = stop_dist / entry_px
                max_gross_room = max(0.0, cur_eq * (1.15 if is_ev else 1.0) - gross_exp)
                notional = min(risk_usd / max(1e-5, stop_frac), cur_eq * (max_position_pct / 100.0), max_gross_room)
                if notional < 10.0:
                    continue
                gross_exp += notional
                fee_in = notional * (p_entry_fee + p_entry_slip)
                realized_eq -= fee_in
                positions.append(OpenPos(
                    next_id, sym, tag, "perp", side, t_ms, entry_px, notional, 1.0, notional * stop_frac,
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
                if p.strategy_id in event_pnls:
                    event_pnls[p.strategy_id].append(net_pnl)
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

        if k == n_bars - 1 or t_ms < cb_until:
            continue

        mf7 = float(meso.mkt_fund_7d[bi])
        vr730, vr3090 = float(meso.vol_ratio_7_30[bi]), float(meso.vol_ratio_30_90[bi])
        busy = {p.symbol for p in positions}

        # Порядок приоритетов: базовое ядро A всегда первое -> затем событийные модули
        sleeves_now: list[tuple[str, float, str]] = [
            ("vol_squeeze_breakout", 1.0, "vol_squeeze_breakout"),
            ("cross_sectional_momentum", 1.0, "cross_sectional_momentum"),
        ]
        # Базовый v3.1 StormDetector всегда включён (эталон v3.1.0!)
        if is_storm:
            sleeves_now.append(("cascade_breakdown", 0.75, "cascade_down"))
        # E1: Зеркальный ShortSqueeze
        if enable_e1_squeeze_slot and is_squeeze:
            sleeves_now.append(("cascade_breakdown", 0.75, "squeeze_up"))
        # E3: SpotWhaleDiv
        if enable_e3_spot_whale and not is_storm:
            sleeves_now.append(("spot_whale_div", 0.75, "spot_whale_div"))
        # E5: ExtremeLeverageSnap
        if enable_e5_lev_snap:
            sleeves_now.append(("leverage_snap", 0.75, "leverage_snap"))

        for src_sid, rscale, tag in sleeves_now:
            sdict = perp_sigs[src_sid]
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

                # Направленные ограничения для каскада (вниз = storm_down, вверх = squeeze_up)
                if tag == "cascade_down" and side > 0:
                    continue
                if tag == "squeeze_up" and side < 0:
                    continue
                # Блок лонгов в шторм (базовый v3.1.0)
                if is_storm and side > 0:
                    continue
                # E1: блок шортов в резкий памп BTC >= +5%/12ч
                if enable_e1_block_shorts and is_squeeze and side < 0:
                    continue

                a = perp_assets[sym]
                atr_v = float(a.atr14[ai])
                if atr_v <= 0 or (atr_v * sspec.take_atr_mult / max(float(a.c[ai]), 1e-12)) * 1e4 < 21.0:
                    continue
                v2 = int(a.v2_regime[ai])
                out_tag = tag

                if src_sid == "vol_squeeze_breakout":
                    m4 = int(a.mtf_4h[ai])
                    if (side > 0 and m4 < 0) or (side < 0 and m4 > 0):
                        continue
                    if btc_macro == 2:
                        # E2: Досрочная разблокировка LONG-пробоев в хвосте macro_stress
                        if enable_e2_post_stress_unlock and is_post_unlock and side > 0:
                            rmult = 0.75
                            out_tag = "post_stress_vsq"
                        else:
                            continue
                    else:
                        rmult = 1.0 if v2 in (0, 1) else (0.75 if v2 == 3 else 0.50)
                elif src_sid == "cross_sectional_momentum":
                    if btc_macro == 2:
                        rmult = 0.50
                    elif v2 == 1:
                        if btc_macro == 1:
                            if enable_e4_alt_season and is_alt_season:
                                if side < 0:
                                    continue  # не шортим в альтсезон!
                                rmult = 1.0  # снимаем штраф 0.5x -> 1.0x для LONG-лидеров
                            else:
                                rmult = 0.50
                        else:
                            rmult = 1.0
                    elif v2 == 3 and btc_macro == -1:
                        rmult = 0.75
                    else:
                        continue
                elif tag == "cascade_down":
                    rmult = 0.85 if btc_macro == 2 else 1.0
                elif tag == "squeeze_up":
                    rmult = 0.85 if btc_macro == 2 else 1.0
                elif tag in ("spot_whale_div", "leverage_snap"):
                    if btc_macro == 2 and side > 0:
                        continue
                    rmult = 1.0
                else:
                    rmult = 1.0

                # Косвенные фильтры (для leverage_snap фандинг/базис наоборот сигнал!)
                if side * float(a.taker_imb[ai]) < -0.45:
                    continue
                sp = float(a.spot_vol_share[ai])
                if np.isfinite(sp) and sp < 0.15:
                    continue
                if tag != "leverage_snap":
                    if side * float(a.funding_rate[ai]) > 0.0005 or side * float(a.basis_z[ai]) > 2.2:
                        continue

                mm = 1.0
                if side < 0 and mf7 < -0.00005 and tag not in ("cascade_down", "leverage_snap"):
                    mm *= 0.50
                if src_sid == "vol_squeeze_breakout" and vr730 < 0.85 and vr3090 < 0.90:
                    mm *= 1.25

                pending.append((tag, rscale, sym, side, sspec, rmult * mm, atr_v, btc_macro, out_tag))
                busy.add(sym)

    years = max(0.01, (timeline[-1] - timeline[0]) / (365.25 * 86_400_000.0))
    fin = float(mtm_curve[-1])
    ret = (fin / 10_000.0 - 1.0) * 100.0
    cagr = ((fin / 10_000.0) ** (1.0 / years) - 1.0) * 100.0 if (fin > 0 and years >= 0.2) else 0.0
    pk = np.maximum.accumulate(mtm_curve)
    dd = float(np.max((pk - mtm_curve) / np.maximum(pk, 1.0) * 100.0))
    deq = mtm_curve[::24]
    dr = np.diff(deq) / np.maximum(deq[:-1], 1.0) if len(deq) > 5 else np.array([])
    sd = float(np.std(dr, ddof=1)) if len(dr) > 2 else 0.0
    sh = (float(np.mean(dr)) / sd) * math.sqrt(365.0) if sd > 1e-12 else 0.0
    ev_summary = {k: (len(v), round(sum(v), 0)) for k, v in event_pnls.items() if v}
    return {"ret": round(ret, 1), "cagr": round(cagr, 1), "dd": round(dd, 1), "sh": round(sh, 2), "ev": ev_summary}


def main() -> None:
    t0 = time.time()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    all_syms = manifest["symbols"]
    perp_assets = {s: load_asset(s, "futures_um", "1h") for s in all_syms}
    perp_assets = {k: v for k, v in perp_assets.items() if v is not None}
    btc = perp_assets["BTC/USDT"]
    meso = compute_meso_cycles(perp_assets, btc)

    log.info("Генерация сигналов и контекста 5 событийных модулей...")
    perp_sigs = {
        "vol_squeeze_breakout": {s: generate_strategy_signals(a, "vol_squeeze_breakout") for s, a in perp_assets.items()},
        "cross_sectional_momentum": build_cross_sectional_signals(perp_assets, z_thresh=1.1),
        "cascade_breakdown": build_cascade_breakdown_signals(perp_assets, btc),
        "spot_whale_div": build_spot_whale_signals(perp_assets),
        "leverage_snap": build_leverage_snap_signals(perp_assets),
    }
    ev_10 = build_event_context(btc, perp_assets, ALTS_10)
    ev_15 = build_event_context(btc, perp_assets, all_syms)

    cases = [
        ("0_v3.1.0_Baseline (A + StormDown)", dict()),
        ("E1_ShortSqueeze (блок шорт + слот LONG)", dict(enable_e1_squeeze_slot=True, enable_e1_block_shorts=True)),
        ("E1b_ShortSqueeze (только блок шорт)", dict(enable_e1_squeeze_slot=False, enable_e1_block_shorts=True)),
        ("E2_PostStressUnlock (разблок LONG после пика)", dict(enable_e2_post_stress_unlock=True)),
        ("E3_SpotWhaleDiv (выкуп спота против перпа)", dict(enable_e3_spot_whale=True)),
        ("E4_AltSeasonRotation (буст XSec LONG, блок SH)", dict(enable_e4_alt_season=True)),
        ("E5_ExtremeLeverageSnap (слом экстрем. фандинга)", dict(enable_e5_lev_snap=True)),
    ]

    rows_10, rows_15 = [], []
    for label, kw in cases:
        tr = run_event_lab_sim(ALTS_10, perp_assets, perp_sigs, btc, meso, ev_10, TRAIN_START, TRAIN_END, **kw)
        wf = run_event_lab_sim(ALTS_10, perp_assets, perp_sigs, btc, meso, ev_10, WF_OOS_START, WF_OOS_END, **kw)
        ho = run_event_lab_sim(ALTS_10, perp_assets, perp_sigs, btc, meso, ev_10, HOLDOUT_START, HOLDOUT_END, **kw)
        rows_10.append([
            label,
            f"{tr['ret']:+.1f}% (CAGR {tr['cagr']:+.1f}%, DD {tr['dd']}%, Sh {tr['sh']})",
            f"{wf['ret']:+.1f}% (CAGR {wf['cagr']:+.1f}%, DD {wf['dd']}%, Sh {wf['sh']})",
            f"{ho['ret']:+.1f}% (DD {ho['dd']}%, Sh {ho['sh']})",
            f"Tr:{tr['ev']} | WF:{wf['ev']}",
        ])

        ftr = run_event_lab_sim(all_syms, perp_assets, perp_sigs, btc, meso, ev_15, TRAIN_START, TRAIN_END, **kw)
        fwf = run_event_lab_sim(all_syms, perp_assets, perp_sigs, btc, meso, ev_15, WF_OOS_START, WF_OOS_END, **kw)
        fho = run_event_lab_sim(all_syms, perp_assets, perp_sigs, btc, meso, ev_15, HOLDOUT_START, HOLDOUT_END, **kw)
        rows_15.append([
            label,
            f"{ftr['ret']:+.1f}% (CAGR {ftr['cagr']:+.1f}%, DD {ftr['dd']}%, Sh {ftr['sh']})",
            f"{fwf['ret']:+.1f}% (CAGR {fwf['cagr']:+.1f}%, DD {fwf['dd']}%, Sh {fwf['sh']})",
            f"{fho['ret']:+.1f}% (DD {fho['dd']}%, Sh {fho['sh']})",
            f"WF:{fwf['ev']} | HO:{fho['ev']}",
        ])

    md = "\n".join([
        f"# Лаборатория 5 событийных модулей (Event Switchers) поверх v3.1.0 ({datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')})",
        "",
        "## 1. Основная выборка (10 альтов, 2020–2026)",
        "",
        md_table(["Модуль поверх v3.1.0", "Train (2020–24)", "WF_OOS (2025–26Q1)", "HOLDOUT (2026-05+)", "Событийные сделки (n, $)"], rows_10),
        "",
        "## 2. Нефильтрованный контроль (Full 15 монет, 2020–2026)",
        "",
        md_table(["Модуль поверх v3.1.0", "Train Full15", "WF_OOS Full15", "HOLDOUT Full15", "Событийные сделки (n, $)"], rows_15),
        "",
    ])
    out = REPORTS_DIR / "event_switchers_report.md"
    out.write_text(md, encoding="utf-8")
    print(md)
    log.info("Готово за %.1f сек -> %s", time.time() - t0, out)


if __name__ == "__main__":
    main()
