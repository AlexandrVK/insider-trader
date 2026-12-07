"""Проверка идеи пользователя: отдельный модуль `StormDetector`, который
в спокойном/обычном рынке работает строго на ядре `A` (`Vol35, r1.0%, cap25%`),
а при детекте реального шторма (резкий обвал/шок) подключает штормовой рукав `C`
(`cascade_breakdown` short-only) БЕЗ отбора слотов у ядра `A`.

Проверяем 5 физически осмысленных детекторов шторма на 7 годах (Train, WF_OOS, Holdout, Full15)
+ реальном обвале BTC 1–7 декабря 2026 (OKX).

Запуск:
    python -m research.test_storm_switcher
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
from .features import AssetData, compute_btc_vol_scalar, donchian_np, load_asset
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
from .verify_v31_candidates import fetch_okx_dec_crash_assets

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("research.storm_switcher")


def compute_storm_flags(
    btc: AssetData,
    perp_assets: dict[str, AssetData],
    symbols: list[str],
    mode: str,
) -> np.ndarray:
    """Вычисляет строго каузальный булев флаг `is_storm[bi]` на таймлайне BTC."""
    n = len(btc.c)
    ret12 = np.zeros(n, dtype=np.float64)
    ret12[12:] = btc.c[12:] / np.maximum(btc.c[:-12], 1e-12) - 1.0
    ret24 = np.zeros(n, dtype=np.float64)
    ret24[24:] = btc.c[24:] / np.maximum(btc.c[:-24], 1e-12) - 1.0
    ret72 = np.zeros(n, dtype=np.float64)
    ret72[72:] = btc.c[72:] / np.maximum(btc.c[:-72], 1e-12) - 1.0

    # Короткая vs среднесрочная волатильность BTC (O(N) через cumsum)
    lr = np.zeros(n, dtype=np.float64)
    lr[1:] = np.diff(np.log(np.maximum(btc.c, 1e-12)))
    def rstd(w: int) -> np.ndarray:
        c1 = np.concatenate([[0.0], np.cumsum(lr)])
        c2 = np.concatenate([[0.0], np.cumsum(lr * lr)])
        out = np.zeros(n, dtype=np.float64)
        if n >= w:
            m = (c1[w:] - c1[:-w]) / w
            v = np.maximum(0.0, (c2[w:] - c2[:-w]) / w - m * m)
            out[w - 1:] = np.sqrt(v)
        return out

    v24 = rstd(24)
    v720 = np.maximum(rstd(720), 1e-6)
    vol_shock = v24 / v720

    if mode == "none":
        return np.zeros(n, dtype=bool)
    elif mode == "btc_drop_4pct_12h":
        # Свежая волна падения BTC >= 4% за 12ч (но ещё не -18% капитуляция)
        return (ret12 <= -0.04) & (ret72 > -0.18)
    elif mode == "btc_drop_5pct_12h":
        # Жёсткий шторм: BTC падает >= 5% за 12ч
        return (ret12 <= -0.05) & (ret72 > -0.20)
    elif mode == "btc_drop_6pct_24h":
        # Суточный обвал BTC >= 6%
        return (ret24 <= -0.06) & (ret72 > -0.20)
    elif mode == "vol_ignition":
        # Взрыв 24h волатильности >= 1.7x от 30d нормы + падение BTC >= 3.5% за 12ч
        return (vol_shock >= 1.7) & (ret12 <= -0.035) & (ret72 > -0.18)
    elif mode == "breadth_crash":
        # Синхронный системный обвал: >= 70% монет упали >= 3.5% за 12ч И BTC <= -3.5% за 12ч
        down_cnt = np.zeros(n, dtype=np.float64)
        tot_cnt = np.zeros(n, dtype=np.float64)
        for sym in symbols:
            if sym not in perp_assets:
                continue
            a = perp_assets[sym]
            r12 = np.zeros(len(a.c), dtype=np.float64)
            r12[12:] = a.c[12:] / np.maximum(a.c[:-12], 1e-12) - 1.0
            pos = np.searchsorted(a.ts, btc.ts)
            ok = (pos < len(a.ts))
            ok[ok] &= (a.ts[pos[ok]] == btc.ts[ok])
            tot_cnt[ok] += 1.0
            down_cnt[ok] += (r12[pos[ok]] <= -0.035).astype(np.float64)
        share_down = down_cnt / np.maximum(tot_cnt, 1.0)
        return (share_down >= 0.70) & (ret12 <= -0.035) & (ret72 > -0.18)
    else:
        raise ValueError(mode)


def run_switcher_sim(
    symbols: list[str],
    perp_assets: dict[str, AssetData],
    perp_sigs: dict[str, dict[str, StrategySignalSpec]],
    btc: AssetData,
    meso: MesoCycleSeries,
    storm_flags: np.ndarray,
    start_ts: int,
    end_ts: int,
    *,
    storm_risk_scale: float = 0.75,
    dedicated_storm_slot: bool = True,
    storm_pause_longs: bool = False,
) -> dict:
    """Точная копия ядра `A` (`Vol35, r1.0%, cap25%`) + модуль `StormDetector` (переключение на `C` в шторм)."""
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
    pnls_all: list[float] = []
    pnl_storm: list[float] = []
    next_id = 1
    eq_hist: deque[tuple[int, float]] = deque()
    stop_ts: deque[int] = deque()
    cb_until = 0
    pending: list[tuple[str, float, str, int, StrategySignalSpec, float, float, int]] = []
    mtm_curve = np.empty(n_bars, dtype=np.float64)
    storm_bars = 0

    for k in range(n_bars):
        t_ms = int(timeline[k])
        bi = b_start + k
        btc_macro = int(btc.macro_1d[bi])
        is_storm = bool(storm_flags[bi])
        if is_storm:
            storm_bars += 1
        vscale_now = max(0.35, min(1.25, float(btc_vs[bi])))

        if pending:
            cur_eq = realized_eq + sum(
                p.notional_init * p.rem_frac * p.side * (float(perp_assets[p.symbol].o[int(perp_idx[p.symbol][k])]) / p.entry_px - 1.0)
                for p in positions if int(perp_idx[p.symbol][k]) >= 0
            )
            gross_exp = sum(p.notional_init * p.rem_frac for p in positions)
            for sid, rscale, sym, side, sspec, cycle_m, a_prev, entry_mac in pending:
                is_s = sid == "cascade_breakdown"
                # Выделенный слот под шторм: ядро A всегда в пределах 4 слотов, шторм может занять 5-й слот
                max_p_eff = (base_max_pos + 1) if (is_s and dedicated_storm_slot) else base_max_pos
                max_sd_eff = (base_max_same_dir + 1) if (is_s and dedicated_storm_slot) else base_max_same_dir
                if t_ms < cb_until or len(positions) >= max_p_eff:
                    continue
                if any(p.symbol == sym for p in positions):
                    continue
                if sum(1 for p in positions if p.side == side) >= max_sd_eff:
                    continue
                if is_s and sum(1 for p in positions if p.strategy_id == "cascade_breakdown") >= 1:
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
                max_gross_room = max(0.0, cur_eq * 1.15 - gross_exp) if (is_s and dedicated_storm_slot) else max(0.0, cur_eq * 1.0 - gross_exp)
                notional = min(risk_usd / max(1e-5, stop_frac), cur_eq * (max_position_pct / 100.0), max_gross_room)
                if notional < 10.0:
                    continue
                gross_exp += notional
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
                if p.strategy_id == "cascade_breakdown":
                    pnl_storm.append(net_pnl)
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

        # 1. Базовое ядро A всегда в приоритете
        sleeves_now: list[tuple[str, float]] = [
            ("vol_squeeze_breakout", 1.0),
            ("cross_sectional_momentum", 1.0),
        ]
        # 2. Только когда StormDetector определил шторм — включаем рукав C (cascade_breakdown short)
        if is_storm:
            sleeves_now.append(("cascade_breakdown", storm_risk_scale))

        for sid, rscale in sleeves_now:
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
                if storm_pause_longs and is_storm and side > 0:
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
                        rmult = 0.50
                    elif v2 == 1:
                        rmult = 0.50 if btc_macro == 1 else 1.0
                    elif v2 == 3 and btc_macro == -1:
                        rmult = 0.75
                    else:
                        continue
                elif sid == "cascade_breakdown":
                    if side > 0:
                        continue  # в шторм только шорт каскада вниз
                    rmult = 0.85 if btc_macro == 2 else 1.0
                else:
                    rmult = 1.0

                if side * float(a.taker_imb[ai]) < -0.45:
                    continue
                sp = float(a.spot_vol_share[ai])
                if np.isfinite(sp) and sp < 0.15:
                    continue
                if side * float(a.funding_rate[ai]) > 0.0005 or side * float(a.basis_z[ai]) > 2.2:
                    continue

                mm = 1.0
                if side < 0 and mf7 < -0.00005 and sid != "cascade_breakdown":
                    mm *= 0.50
                if sid == "vol_squeeze_breakout" and vr730 < 0.85 and vr3090 < 0.90:
                    mm *= 1.25

                pending.append((sid, rscale, sym, side, sspec, rmult * mm, atr_v, btc_macro))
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
    return {
        "ret": round(ret, 2), "pnl_usd": round(fin - 10_000.0, 2), "cagr": round(cagr, 1),
        "dd": round(dd, 2), "sh": round(sh, 2),
        "storm_n": len(pnl_storm), "storm_pnl": round(sum(pnl_storm), 1),
        "storm_pct_bars": round(storm_bars / max(1, n_bars) * 100.0, 1),
    }


def main() -> None:
    t0 = time.time()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    all_syms = manifest["symbols"]
    perp_assets = {s: load_asset(s, "futures_um", "1h") for s in all_syms}
    perp_assets = {k: v for k, v in perp_assets.items() if v is not None}
    btc = perp_assets["BTC/USDT"]
    meso = compute_meso_cycles(perp_assets, btc)

    perp_sigs = {
        "vol_squeeze_breakout": {s: generate_strategy_signals(a, "vol_squeeze_breakout") for s, a in perp_assets.items()},
        "cross_sectional_momentum": build_cross_sectional_signals(perp_assets, z_thresh=1.1),
        "cascade_breakdown": build_cascade_breakdown_signals(perp_assets, btc),
    }

    dec_syms = ["BTC/USDT", "ETH/USDT", "SOL/USDT", "XRP/USDT", "DOGE/USDT", "AVAX/USDT", "LINK/USDT", "SUI/USDT", "ADA/USDT", "LTC/USDT", "NEAR/USDT", "AAVE/USDT", "BNB/USDT"]
    dec_assets, dec_btc, dec_meso, d_start, d_end = fetch_okx_dec_crash_assets(dec_syms)
    dec_sigs = {
        "vol_squeeze_breakout": {s: generate_strategy_signals(a, "vol_squeeze_breakout") for s, a in dec_assets.items()},
        "cross_sectional_momentum": build_cross_sectional_signals(dec_assets, z_thresh=1.1),
        "cascade_breakdown": build_cascade_breakdown_signals(dec_assets, dec_btc),
    }
    dec_trade_syms = list(dec_assets.keys())

    modes = [
        ("A_Pure (без StormDetector)", "none", dict(storm_pause_longs=False)),
        ("SW1: BTC_12h <= -4% (выд. слот)", "btc_drop_4pct_12h", dict(storm_pause_longs=False)),
        ("SW2: BTC_12h <= -5% (выд. слот)", "btc_drop_5pct_12h", dict(storm_pause_longs=False)),
        ("SW3: BTC_24h <= -6% (выд. слот)", "btc_drop_6pct_24h", dict(storm_pause_longs=False)),
        ("SW4: VolShock>=1.7x & BTC<=-3.5%", "vol_ignition", dict(storm_pause_longs=False)),
        ("SW5: BreadthCrash>=70% & BTC<=-3.5%", "breadth_crash", dict(storm_pause_longs=False)),
        ("SW5+NoLongs: BreadthCrash + блок лонгов", "breadth_crash", dict(storm_pause_longs=True)),
        ("SW2+NoLongs: BTC_12h<=-5% + блок лонгов", "btc_drop_5pct_12h", dict(storm_pause_longs=True)),
    ]

    rows_10, rows_f15, rows_dec = [], [], []
    for label, mode, kw in modes:
        sf_10 = compute_storm_flags(btc, perp_assets, ALTS_10, mode)
        sf_15 = compute_storm_flags(btc, perp_assets, all_syms, mode)
        sf_dec = compute_storm_flags(dec_btc, dec_assets, dec_trade_syms, mode)

        tr = run_switcher_sim(ALTS_10, perp_assets, perp_sigs, btc, meso, sf_10, TRAIN_START, TRAIN_END, **kw)
        wf = run_switcher_sim(ALTS_10, perp_assets, perp_sigs, btc, meso, sf_10, WF_OOS_START, WF_OOS_END, **kw)
        ho = run_switcher_sim(ALTS_10, perp_assets, perp_sigs, btc, meso, sf_10, HOLDOUT_START, HOLDOUT_END, **kw)
        rows_10.append([
            label,
            f"{tr['ret']:+.1f}% (CAGR {tr['cagr']:+.1f}%, DD {tr['dd']:.1f}%, Sh {tr['sh']}, C:{tr['storm_n']}/{tr['storm_pnl']:+.0f}$)",
            f"{wf['ret']:+.1f}% (CAGR {wf['cagr']:+.1f}%, DD {wf['dd']:.1f}%, Sh {wf['sh']}, C:{wf['storm_n']}/{wf['storm_pnl']:+.0f}$)",
            f"{ho['ret']:+.1f}% (DD {ho['dd']:.1f}%, Sh {ho['sh']}, C:{ho['storm_n']}/{ho['storm_pnl']:+.0f}$)",
        ])

        ftr = run_switcher_sim(all_syms, perp_assets, perp_sigs, btc, meso, sf_15, TRAIN_START, TRAIN_END, **kw)
        fwf = run_switcher_sim(all_syms, perp_assets, perp_sigs, btc, meso, sf_15, WF_OOS_START, WF_OOS_END, **kw)
        fho = run_switcher_sim(all_syms, perp_assets, perp_sigs, btc, meso, sf_15, HOLDOUT_START, HOLDOUT_END, **kw)
        rows_f15.append([
            label,
            f"{ftr['ret']:+.1f}% (DD {ftr['dd']:.1f}%, Sh {ftr['sh']}, C:{ftr['storm_n']}/{ftr['storm_pnl']:+.0f}$)",
            f"{fwf['ret']:+.1f}% (DD {fwf['dd']:.1f}%, Sh {fwf['sh']}, C:{fwf['storm_n']}/{fwf['storm_pnl']:+.0f}$)",
            f"{fho['ret']:+.1f}% (DD {fho['dd']:.1f}%, Sh {fho['sh']}, C:{fho['storm_n']}/{fho['storm_pnl']:+.0f}$)",
        ])

        dr = run_switcher_sim(dec_trade_syms, dec_assets, dec_sigs, dec_btc, dec_meso, sf_dec, d_start, d_end, **kw)
        rows_dec.append([
            label,
            f"{dr['ret']:+.2f}% (${dr['pnl_usd']:+.2f})",
            f"{dr['dd']:.2f}%",
            f"{dr['storm_pct_bars']}% баров | сделок C: {dr['storm_n']} ({dr['storm_pnl']:+.1f}$)",
        ])

    md = "\n".join([
        f"# Тест переключателя `StormDetector` (спокойный рынок = A, шторм = A + C, {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')})",
        "",
        "## 1. Основная выборка (10 альтов, 2020–2026)",
        "",
        md_table(["Режим переключения", "Train (2020–24)", "WF_OOS (2025–26Q1)", "HOLDOUT (2026-05+)"], rows_10),
        "",
        "## 2. Нефильтрованный контроль (Full 15 монет, 2020–2026)",
        "",
        md_table(["Режим переключения", "Train Full15", "WF_OOS Full15", "HOLDOUT Full15"], rows_f15),
        "",
        "## 3. Реплей обвала BTC 1–7 декабря 2026 (OKX, -23.3% / -33.1% интрадей)",
        "",
        md_table(["Режим переключения", "Итог за 7 дней", "MtM MaxDD", "Работа StormDetector"], rows_dec),
        "",
    ])
    out = REPORTS_DIR / "storm_switcher_report.md"
    out.write_text(md, encoding="utf-8")
    print(md)
    log.info("Готово за %.1f сек -> %s", time.time() - t0, out)


if __name__ == "__main__":
    main()
