"""Финальная точная проверка кандидатов v3.1 (точная формула сайзинга bot/risk.py):
  Часть A: 7-летний архив (Train 2020-24, WF_OOS 2025-26Q1, Holdout 2026-05+, контроль Full15).
  Часть B: Реальный реплей обвала BTC 2026-12-01 .. 2026-12-07 (-23.3% / -33.1% интрадей) на свечах OKX.

Запуск:
    python -m research.verify_v31_candidates
"""
from __future__ import annotations

import json
import logging
import math
import sys
import time
from collections import deque
from datetime import datetime, timezone

import ccxt
import numpy as np

from .backtester import StrategySignalSpec, build_cross_sectional_signals, generate_strategy_signals
from .features import (
    AssetData,
    adx_series_np,
    align_asof,
    atr_series_np,
    compute_btc_vol_scalar,
    compute_mtf_4h_trend,
    compute_v2_regime_series,
    donchian_np,
    ema_np,
    load_asset,
    rolling_percentile_rank,
    rolling_std_np,
    rsi_np,
    sma_np,
)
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
log = logging.getLogger("research.verify_v31")


def run_exact_bot_sim(
    symbols: list[str],
    perp_assets: dict[str, AssetData],
    perp_sigs: dict[str, dict[str, StrategySignalSpec]],
    btc: AssetData,
    meso: MesoCycleSeries,
    start_ts: int,
    end_ts: int,
    *,
    sleeves: list[tuple[str, float]],  # (strategy_id, risk_scale — 1.0 = полный риск бота, как в bot/risk.py!)
    target_annual_vol: float = 0.20,
    risk_per_trade_pct: float = 0.75,
    max_position_pct: float = 20.0,
    max_positions: int = 4,
    max_same_dir: int = 2,
    cb_dd_24h: float = 2.5,
    cascade_no_stress: bool = True,
    cascade_short_only: bool = False,
    allow_cascade_in_stress_fresh: bool = False,  # разрешить cascade в стрессе, если BTC упал >= 5% за 12ч
) -> dict:
    """Точная копия сайзинга bot/risk.py (без искусственного деления риска на веса аллокации)."""
    btc_vs = compute_btc_vol_scalar(btc, target_annual_vol=target_annual_vol)
    btc_ret12 = np.zeros(len(btc.c), dtype=np.float64)
    btc_ret12[12:] = btc.c[12:] / np.maximum(btc.c[:-12], 1e-12) - 1.0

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
        vscale_now = max(0.35, min(1.25, float(btc_vs[bi])))

        if pending:
            cur_eq = realized_eq + sum(
                p.notional_init * p.rem_frac * p.side * (float(perp_assets[p.symbol].o[int(perp_idx[p.symbol][k])]) / p.entry_px - 1.0)
                for p in positions if int(perp_idx[p.symbol][k]) >= 0
            )
            gross_exp = sum(p.notional_init * p.rem_frac for p in positions)
            for sid, rscale, sym, side, sspec, cycle_m, a_prev, entry_mac in pending:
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
                c_mult = max(0.25, min(1.35, cycle_m))
                risk_usd = cur_eq * (risk_per_trade_pct * rscale * c_mult * vscale_now / 100.0)
                if risk_usd < 1.0:
                    continue
                stop_frac = stop_dist / entry_px
                max_gross_room = max(0.0, cur_eq * 1.0 - gross_exp)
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

        for sid, rscale in sleeves:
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
                        rmult = 0.50
                    elif v2 == 1:
                        rmult = 0.50 if btc_macro == 1 else 1.0
                    elif v2 == 3 and btc_macro == -1:
                        rmult = 0.75
                    else:
                        continue
                elif sid == "cascade_breakdown":
                    if cascade_short_only and side > 0:
                        continue
                    if cascade_no_stress and btc_macro == 2:
                        if not (allow_cascade_in_stress_fresh and side < 0 and btc_ret12[bi] <= -0.05):
                            continue
                    rmult = 0.75 if btc_macro == 2 else 1.0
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
    wins = sum(1 for x in pnls_all if x > 0)
    return {
        "ret": round(ret, 2), "pnl_usd": round(fin - 10_000.0, 2), "cagr": round(cagr, 1),
        "dd": round(dd, 2), "sh": round(sh, 2), "n": len(pnls_all), "wins": wins,
        "by_strat": {k: (len(v), round(sum(v), 1)) for k, v in pnl_by_strat.items()},
    }


def fetch_okx_dec_crash_assets(symbols: list[str]) -> tuple[dict[str, AssetData], AssetData, MesoCycleSeries, int, int]:
    """Загружает свежие реальные свечи OKX за ноябрь–декабрь 2026 для реплея обвала 1–7 декабря."""
    ex = ccxt.okx({"enableRateLimit": True})
    since_ms = int(datetime(2026, 11, 1, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
    replay_start = int(datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
    replay_end = int(datetime(2026, 12, 7, 13, 0, tzinfo=timezone.utc).timestamp() * 1000)

    def fetch_all(sym_swap: str, tf: str, since: int, limit_bars: int = 1000) -> list:
        out = []
        cur = since
        for _ in range(15):
            batch = ex.fetch_ohlcv(sym_swap, tf, since=cur, limit=100)
            if not batch:
                break
            out.extend(batch)
            nxt = batch[-1][0] + (3_600_000 if tf == "1h" else 86_400_000)
            if nxt <= cur or len(out) >= limit_bars:
                break
            cur = nxt
            if batch[-1][0] >= replay_end:
                break
        seen = {}
        for r in out:
            seen[r[0]] = r
        return [seen[k] for k in sorted(seen.keys()) if k <= replay_end]

    # Дневные свечи BTC для точного macro_1d
    since_1d = int(datetime(2026, 4, 1, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
    btc_1d_rows = fetch_all("BTC/USDT:USDT", "1d", since_1d, 300)
    d_ts = np.array([r[0] for r in btc_1d_rows], dtype=np.int64)
    d_c = np.array([r[4] for r in btc_1d_rows], dtype=np.float64)
    d_ema200 = ema_np(d_c, 200)
    d_ret = np.zeros(len(d_c), dtype=np.float64)
    d_ret[1:] = np.diff(np.log(np.maximum(d_c, 1e-12)))
    d_vol30 = np.zeros(len(d_c), dtype=np.float64)
    for i in range(30, len(d_c)):
        d_vol30[i] = float(np.std(d_ret[i - 29:i + 1], ddof=1)) * math.sqrt(365.0)
    d_macro = np.zeros(len(d_c), dtype=np.int8)
    for i in range(200, len(d_c)):
        if d_c[i] < d_ema200[i] and d_vol30[i] >= 0.60:
            d_macro[i] = 2
        elif d_c[i] > d_ema200[i]:
            d_macro[i] = 1
        else:
            d_macro[i] = -1

    assets: dict[str, AssetData] = {}
    for sym in symbols:
        swap = f"{sym}:USDT"
        try:
            rows = fetch_all(swap, "1h", since_ms, 1000)
        except Exception as exc:
            log.warning("OKX skip %s: %s", sym, exc)
            continue
        if len(rows) < 250:
            continue
        arr = np.array(rows, dtype=np.float64)
        ts = arr[:, 0].astype(np.int64)
        o, h, l, c, v = arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 4], arr[:, 5]
        n = len(c)
        e12 = ema_np(c, 12)
        e20 = ema_np(c, 20)
        e26 = ema_np(c, 26)
        e36 = ema_np(c, 36)
        e50 = ema_np(c, 50)
        e100 = ema_np(c, 100)
        atr = atr_series_np(h, l, c, 14)
        natr = np.where(c > 0, atr / c * 100.0, 0.0)
        natr_rank = rolling_percentile_rank(natr, min(720, max(120, n // 2)))
        adx = adx_series_np(h, l, c, 14)
        rsi = np.nan_to_num(rsi_np(c, 14), nan=50.0)
        bb_mid = np.nan_to_num(sma_np(c, 20), nan=c)
        bb_std = np.nan_to_num(rolling_std_np(c, 20, ddof=0), nan=0.0)
        bb_lo = bb_mid - 2.0 * bb_std
        bb_hi = bb_mid + 2.0 * bb_std
        bb_w = np.where(bb_mid > 0, (bb_hi - bb_lo) / bb_mid, 0.04)
        bb_rank = rolling_percentile_rank(bb_w, min(720, max(120, n // 2)))
        d20_lo, d20_hi = donchian_np(h, l, 20)
        d40_lo, d40_hi = donchian_np(h, l, 40)
        d55_lo, d55_hi = donchian_np(h, l, 55)
        mtf4 = compute_mtf_4h_trend(ts, o, h, l, c)
        rng = np.maximum(h - l, 1e-12)
        taker_proxy = np.clip((c - o) / rng * 0.5, -0.40, 0.40)
        v2 = compute_v2_regime_series(adx, natr_rank, bb_rank)
        mac = align_asof(ts, d_ts, d_macro.astype(np.float64), 0.0).astype(np.int8)
        zeros_f = np.zeros(n, dtype=np.float64)
        zeros_i = np.zeros(n, dtype=np.int8)
        assets[sym] = AssetData(
            symbol=sym, dataset="futures_um",
            ts=ts, o=o, h=h, l=l, c=c, v=v, qv=v * c,
            atr14=atr, natr=natr, natr_rank=natr_rank, adx14=adx, rsi14=rsi,
            ema12=e12, ema20=e20, ema26=e26, ema36=e36, ema50=e50, ema100=e100,
            macd_hist=zeros_f, bb_lo=bb_lo, bb_mid=bb_mid, bb_hi=bb_hi,
            bb_width=bb_w, bb_width_rank=bb_rank,
            don20_lo=d20_lo, don20_hi=d20_hi, don40_lo=d40_lo, don40_hi=d40_hi,
            don55_lo=d55_lo, don55_hi=d55_hi,
            mtf_4h=mtf4, bot_regime=zeros_i, v2_regime=v2, macro_1d=mac, d1_dir=zeros_i,
            funding_rate=zeros_f, funding_event=zeros_f, funding_z=zeros_f,
            basis_bps=zeros_f, basis_z=zeros_f,
            spot_vol_share=np.full(n, 0.40, dtype=np.float64),
            taker_imb=taker_proxy, cvd_24h=zeros_f,
            hour_utc=zeros_i, dow_utc=zeros_i, year_utc=np.full(n, 2026, dtype=np.int32),
        )
    btc = assets["BTC/USDT"]
    meso = compute_meso_cycles(assets, btc)
    return assets, btc, meso, replay_start, replay_end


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

    base_2 = [("vol_squeeze_breakout", 1.0), ("cross_sectional_momentum", 1.0)]
    with_casc = [("vol_squeeze_breakout", 1.0), ("cross_sectional_momentum", 1.0), ("cascade_breakdown", 0.75)]

    candidates = [
        ("v3.0.1_Current (vol20, r0.75, cap20)", base_2, dict(target_annual_vol=0.20, risk_per_trade_pct=0.75, max_position_pct=20.0, max_positions=4, max_same_dir=2, cb_dd_24h=2.5)),
        ("A_Vol35_r1.0_cap25 (2-strat core)", base_2, dict(target_annual_vol=0.35, risk_per_trade_pct=1.00, max_position_pct=25.0, max_positions=4, max_same_dir=2, cb_dd_24h=3.5)),
        ("B_Vol35_r1.0 + CascadeShort(no_stress)", with_casc, dict(target_annual_vol=0.35, risk_per_trade_pct=1.00, max_position_pct=25.0, max_positions=5, max_same_dir=2, cb_dd_24h=3.5, cascade_no_stress=True, cascade_short_only=True)),
        ("C_Vol35_r1.0 + CascadeShort(+fresh5%)", with_casc, dict(target_annual_vol=0.35, risk_per_trade_pct=1.00, max_position_pct=25.0, max_positions=5, max_same_dir=2, cb_dd_24h=3.5, cascade_no_stress=True, cascade_short_only=True, allow_cascade_in_stress_fresh=True)),
        ("D_Vol35_r1.0 + CascadeBoth(no_stress)", with_casc, dict(target_annual_vol=0.35, risk_per_trade_pct=1.00, max_position_pct=25.0, max_positions=5, max_same_dir=2, cb_dd_24h=3.5, cascade_no_stress=True, cascade_short_only=False)),
        ("E_Vol40_r1.15_cap25 (2-strat core)", base_2, dict(target_annual_vol=0.40, risk_per_trade_pct=1.15, max_position_pct=25.0, max_positions=4, max_same_dir=2, cb_dd_24h=4.0)),
    ]

    log.info("Часть A: 7-летний прогон кандидатов (ALTS_10 + Full15)...")
    rows_a = []
    rows_f = []
    for name, sl, kw in candidates:
        tr = run_exact_bot_sim(ALTS_10, perp_assets, perp_sigs, btc, meso, TRAIN_START, TRAIN_END, sleeves=sl, **kw)
        wf = run_exact_bot_sim(ALTS_10, perp_assets, perp_sigs, btc, meso, WF_OOS_START, WF_OOS_END, sleeves=sl, **kw)
        ho = run_exact_bot_sim(ALTS_10, perp_assets, perp_sigs, btc, meso, HOLDOUT_START, HOLDOUT_END, sleeves=sl, **kw)
        rows_a.append([
            name,
            f"{tr['ret']:+.1f}% (CAGR {tr['cagr']:+.1f}%, DD {tr['dd']:.1f}%, Sh {tr['sh']})",
            f"{wf['ret']:+.1f}% (CAGR {wf['cagr']:+.1f}%, DD {wf['dd']:.1f}%, Sh {wf['sh']})",
            f"{ho['ret']:+.1f}% (DD {ho['dd']:.1f}%, Sh {ho['sh']})",
        ])
        ftr = run_exact_bot_sim(all_syms, perp_assets, perp_sigs, btc, meso, TRAIN_START, TRAIN_END, sleeves=sl, **kw)
        fwf = run_exact_bot_sim(all_syms, perp_assets, perp_sigs, btc, meso, WF_OOS_START, WF_OOS_END, sleeves=sl, **kw)
        fho = run_exact_bot_sim(all_syms, perp_assets, perp_sigs, btc, meso, HOLDOUT_START, HOLDOUT_END, sleeves=sl, **kw)
        rows_f.append([
            name,
            f"{ftr['ret']:+.1f}% (CAGR {ftr['cagr']:+.1f}%, DD {ftr['dd']:.1f}%, Sh {ftr['sh']})",
            f"{fwf['ret']:+.1f}% (CAGR {fwf['cagr']:+.1f}%, DD {fwf['dd']:.1f}%, Sh {fwf['sh']})",
            f"{fho['ret']:+.1f}% (DD {fho['dd']:.1f}%, Sh {fho['sh']})",
        ])

    log.info("Часть B: Реплей реального обвала BTC 2026-12-01 .. 2026-12-07 на свечах OKX...")
    dec_syms = ["BTC/USDT", "ETH/USDT", "SOL/USDT", "XRP/USDT", "DOGE/USDT", "AVAX/USDT", "LINK/USDT", "SUI/USDT", "ADA/USDT", "LTC/USDT", "NEAR/USDT", "AAVE/USDT", "BNB/USDT"]
    dec_assets, dec_btc, dec_meso, d_start, d_end = fetch_okx_dec_crash_assets(dec_syms)
    dec_sigs = {
        "vol_squeeze_breakout": {s: generate_strategy_signals(a, "vol_squeeze_breakout") for s, a in dec_assets.items()},
        "cross_sectional_momentum": build_cross_sectional_signals(dec_assets, z_thresh=1.1),
        "cascade_breakdown": build_cascade_breakdown_signals(dec_assets, dec_btc),
    }
    dec_trade_syms = [s for s in dec_assets.keys()]
    rows_dec = []
    for name, sl, kw in candidates:
        r = run_exact_bot_sim(dec_trade_syms, dec_assets, dec_sigs, dec_btc, dec_meso, d_start, d_end, sleeves=sl, **kw)
        rows_dec.append([
            name,
            f"{r['ret']:+.2f}% (${r['pnl_usd']:+.2f})",
            f"{r['dd']:.2f}%",
            f"{r['n']} (win {r['wins']}/{r['n']})",
            str(r["by_strat"]),
        ])

    md = "\n".join([
        f"# Финальная проверка кандидатов v3.1 (точная формула bot/risk.py, {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')})",
        "",
        "## 1. Основная выборка (10 ликвидных альтов, 2020–2026)",
        "",
        md_table(["Кандидат", "Train (2020–24)", "WF_OOS (2025–26Q1)", "HOLDOUT (2026-05+)"], rows_a),
        "",
        "## 2. Нефильтрованный контроль (Full 15 монет, 2020–2026)",
        "",
        md_table(["Кандидат", "Train Full15", "WF_OOS Full15", "HOLDOUT Full15"], rows_f),
        "",
        "## 3. Реплей реального обвала BTC 1–7 декабря 2026 (OKX, BTC -23.3% / -33.1% интрадей)",
        "",
        md_table(["Кандидат", "Итог за 7 дней", "MtM MaxDD", "Сделок", "Разбивка по стратегиям"], rows_dec),
        "",
    ])
    out = REPORTS_DIR / "verify_v31_candidates.md"
    out.write_text(md, encoding="utf-8")
    print(md)
    log.info("Готово за %.1f сек -> %s", time.time() - t0, out)


if __name__ == "__main__":
    main()
