"""Быстрая 7-летняя бар-за-баром верификация правок v3.0.1 против текущего эталона A_Final_2Meso.

Проверяет на Train (2020-2024), WF_OOS (2025-26Q1), Holdout (2026-05+) и контроле Full15:
  0. Baseline v3.0.0 (`A_Final_2Meso` — точная копия текущего бота на Render)
  1. `xsec_in_bear_spike_0.75x` — разрешаем `cross_sectional_momentum` в `bear_trend + HIGH_VOL_SPIKE` (0.75x)
  2. `xsec_in_bear_spike_0.50x` — то же с риском 0.50x
  3. `flow_thr_0.35` — смягчение порога `indirect_adverse_flow` с -0.15 до -0.35
  4. `flow_thr_0.45` — смягчение порога `indirect_adverse_flow` с -0.15 до -0.45
  5. `squeeze_short_in_stress_0.5x` — проверка гипотезы: разрешить шорты `vol_squeeze` в `macro_stress + TRENDING` (0.5x)
  6. `v3.0.1_candidate` — комбинация лучших подтверждённых правок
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
    WF_OOS_END,
    WF_OOS_START,
    OpenPos,
    PortfolioSpec,
    SleeveSpec,
    md_table,
)

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("research.verify_v301")


def _regime_mult_v301(
    sid: str, v2_reg: int, macro_1d: int, side: int, mtf_4h: int,
    *, xsec_bear_spike_mult: float = 0.0, squeeze_stress_short_mult: float = 0.0,
) -> float:
    # MTF 4h для vol_squeeze_breakout
    if sid == "vol_squeeze_breakout":
        if (side > 0 and mtf_4h < 0) or (side < 0 and mtf_4h > 0):
            return 0.0

    # Макрофаза 1d BTC: 1=Bull, -1=Bear, 0=Sideways, 2=Macro Stress
    macro_mult = 1.0
    if macro_1d == 2:  # Macro Stress
        if sid == "cross_sectional_momentum":
            macro_mult = 0.5
        elif sid == "vol_squeeze_breakout" and side < 0 and v2_reg == 1 and squeeze_stress_short_mult > 0.0:
            return squeeze_stress_short_mult
        else:
            return 0.0
    elif macro_1d == 1 and sid == "cross_sectional_momentum":
        macro_mult = 0.5

    # Микро-режим 1h: 0=LOW_VOL_RANGE, 1=TRENDING, 2=HIGH_VOL_SPIKE, 3=TRANSITIONAL
    if sid == "vol_squeeze_breakout":
        if v2_reg in (0, 1):
            micro_mult = 1.0
        elif v2_reg == 3:
            micro_mult = 0.75
        else:
            micro_mult = 0.50
    elif sid == "cross_sectional_momentum":
        if macro_1d == 2:
            micro_mult = 1.0
        elif v2_reg == 1:
            micro_mult = 1.0
        elif v2_reg == 3 and macro_1d == -1:
            micro_mult = 0.75
        elif v2_reg == 2 and macro_1d == -1 and xsec_bear_spike_mult > 0.0:
            micro_mult = xsec_bear_spike_mult
        else:
            return 0.0
    else:
        micro_mult = 0.0 if v2_reg == 2 else 1.0

    return macro_mult * micro_mult


def sim_variant(
    symbols: list[str],
    perp_assets: dict[str, AssetData],
    perp_sigs: dict[str, dict[str, StrategySignalSpec]],
    btc: AssetData,
    btc_vs: np.ndarray,
    meso: MesoCycleSeries,
    start_ts: int,
    end_ts: int,
    *,
    xsec_bear_spike_mult: float = 0.0,
    flow_veto_thr: float = 0.15,
    squeeze_stress_short_mult: float = 0.0,
    maker_tp_exit: bool = True,
) -> dict:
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

    sleeves = [("vol_squeeze_breakout", 1.0), ("cross_sectional_momentum", 0.67)]
    p_entry_fee, p_entry_slip = 2.0 / 1e4, 1.0 / 1e4
    p_exit_fee, p_exit_slip = 5.0 / 1e4, 4.0 / 1e4
    p_tp_fee = 2.0 / 1e4 if maker_tp_exit else p_exit_fee
    p_tp_slip = 0.0 if maker_tp_exit else 1.0 / 1e4

    realized_eq = 10_000.0
    positions: list[OpenPos] = []
    pnls: list[float] = []
    next_id = 1
    eq_hist: deque[tuple[int, float]] = deque()
    stop_ts: deque[int] = deque()
    cb_until = 0
    pending: list[tuple[str, float, str, int, StrategySignalSpec, float, float]] = []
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
            for sid, sw, sym, side, sspec, rmult, a_prev in pending:
                if t_ms < cb_until or len(positions) >= 4:
                    continue
                if any(p.symbol == sym for p in positions):
                    continue
                if sum(1 for p in positions if p.side == side) >= 2:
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
                risk_usd = cur_eq * (0.75 * sw * rmult * vscale_now / 100.0)
                if risk_usd < 1.0:
                    continue
                stop_frac = stop_dist / entry_px
                notional = min(risk_usd / max(1e-5, stop_frac), cur_eq * 0.20 * min(1.0, sw * 1.5))
                if notional < 10.0:
                    continue
                fee_in = notional * (p_entry_fee + p_entry_slip)
                realized_eq -= fee_in
                positions.append(OpenPos(
                    next_id, sym, sid, "perp", side, t_ms, entry_px, notional, 1.0, notional * stop_frac,
                    stop_px, take_px, t_ms + sspec.horizon_bars * 3_600_000, "bot_trail", True,
                    entry_px, entry_px, fees_usd=fee_in,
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
            if not closed and not p.partial_done and cur_atr > 0:
                pt_px = p.entry_px + p.side * 2.5 * cur_atr
                if (bh >= pt_px) if p.side > 0 else (bl <= pt_px):
                    half = p.notional_init * 0.5
                    gross = half * p.side * (pt_px / p.entry_px - 1.0)
                    fee_out = half * (p_tp_fee + p_tp_slip)
                    p.realized_pnl_usd += gross
                    p.fees_usd += fee_out
                    realized_eq += gross - fee_out
                    p.rem_frac, p.partial_done, p.take_px = 0.5, True, 0.0

            if not closed and p.take_px > 0:
                if (bh >= p.take_px) if p.side > 0 else (bl <= p.take_px):
                    rem = p.notional_init * p.rem_frac
                    gross = rem * p.side * (p.take_px / p.entry_px - 1.0)
                    fee_out = rem * (p_tp_fee + p_tp_slip)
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
                if p.partial_done or p.side * (p.mfe_px - p.entry_px) >= 2.0 * cur_atr:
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
                pnls.append(net_pnl)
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
            if dd24 >= 2.5 or len(stop_ts) >= 4:
                cb_until = t_ms + 12 * 3_600_000

        if k == n_bars - 1 or t_ms < cb_until or len(positions) >= 4:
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
                if ai < 60:
                    continue
                sspec = sdict[sym]
                side = int(sspec.directions[ai])
                if side == 0:
                    continue
                a = perp_assets[sym]
                atr_v = float(a.atr14[ai])
                if atr_v <= 0 or (atr_v * sspec.take_atr_mult / max(float(a.c[ai]), 1e-12)) * 1e4 < 21.0:
                    continue
                rmult = _regime_mult_v301(
                    sid, int(a.v2_regime[ai]), btc_macro, side, int(a.mtf_4h[ai]),
                    xsec_bear_spike_mult=xsec_bear_spike_mult,
                    squeeze_stress_short_mult=squeeze_stress_short_mult,
                )
                if rmult <= 0.0:
                    continue
                # Косвенные фильтры с тестируемым порогом потока
                if side * float(a.taker_imb[ai]) < -flow_veto_thr:
                    continue
                sp = float(a.spot_vol_share[ai])
                if np.isfinite(sp) and sp < 0.15:
                    continue
                if side * float(a.funding_rate[ai]) > 0.0005 or side * float(a.basis_z[ai]) > 2.2:
                    continue
                # 2 мезо-цикла
                mm = 1.0
                if side < 0 and mf7 < -0.00005:
                    mm *= 0.50
                if sid == "vol_squeeze_breakout" and vr730 < 0.85 and vr3090 < 0.90:
                    mm *= 1.25
                pending.append((sid, sw, sym, side, sspec, rmult * mm, atr_v))
                busy.add(sym)

    ret = (float(mtm_curve[-1]) / 10_000.0 - 1.0) * 100.0
    pk = np.maximum.accumulate(mtm_curve)
    dd = float(np.max((pk - mtm_curve) / np.maximum(pk, 1.0) * 100.0))
    deq = mtm_curve[::24]
    dr = np.diff(deq) / np.maximum(deq[:-1], 1.0) if len(deq) > 5 else np.array([])
    sd = float(np.std(dr, ddof=1)) if len(dr) > 2 else 0.0
    sh = (float(np.mean(dr)) / sd) * math.sqrt(365.0) if sd > 1e-12 else 0.0
    return {"ret": round(ret, 2), "dd": round(dd, 2), "sh": round(sh, 2), "n": len(pnls)}


def main() -> None:
    t0 = time.time()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    all_syms = manifest["symbols"]
    perp_assets = {s: load_asset(s, "futures_um", "1h") for s in all_syms}
    perp_assets = {k: v for k, v in perp_assets.items() if v is not None}
    btc = perp_assets["BTC/USDT"]
    btc_vs = compute_btc_vol_scalar(btc, 0.20)
    meso = compute_meso_cycles(perp_assets, btc)
    perp_sigs = {
        "vol_squeeze_breakout": {s: generate_strategy_signals(a, "vol_squeeze_breakout") for s, a in perp_assets.items()},
        "cross_sectional_momentum": build_cross_sectional_signals(perp_assets, z_thresh=1.1),
    }
    full15 = list(perp_assets.keys())

    cases = [
        ("0_v3.0.0_Baseline (10 альтов)",       ALTS_10, dict(xsec_bear_spike_mult=0.0,  flow_veto_thr=0.15, squeeze_stress_short_mult=0.0)),
        ("1_XSec_BearSpike_0.5x",               ALTS_10, dict(xsec_bear_spike_mult=0.50, flow_veto_thr=0.15, squeeze_stress_short_mult=0.0)),
        ("2_XSec_BearSpike_0.75x",              ALTS_10, dict(xsec_bear_spike_mult=0.75, flow_veto_thr=0.15, squeeze_stress_short_mult=0.0)),
        ("3_FlowThr_0.35",                      ALTS_10, dict(xsec_bear_spike_mult=0.0,  flow_veto_thr=0.35, squeeze_stress_short_mult=0.0)),
        ("4_FlowThr_0.45",                      ALTS_10, dict(xsec_bear_spike_mult=0.0,  flow_veto_thr=0.45, squeeze_stress_short_mult=0.0)),
        ("5_SqueezeShort_MacroStress_0.5x",     ALTS_10, dict(xsec_bear_spike_mult=0.0,  flow_veto_thr=0.15, squeeze_stress_short_mult=0.50)),
        ("6_Combo_XSec0.75+Flow0.45",           ALTS_10, dict(xsec_bear_spike_mult=0.75, flow_veto_thr=0.45, squeeze_stress_short_mult=0.0)),
        ("7_Combo+SqueezeShortStress",          ALTS_10, dict(xsec_bear_spike_mult=0.75, flow_veto_thr=0.45, squeeze_stress_short_mult=0.50)),
        ("F0_Full15_v3.0.0_Baseline",           full15,  dict(xsec_bear_spike_mult=0.0,  flow_veto_thr=0.15, squeeze_stress_short_mult=0.0)),
        ("F1_Full15_Combo_XSec0.75+Flow0.45",   full15,  dict(xsec_bear_spike_mult=0.75, flow_veto_thr=0.45, squeeze_stress_short_mult=0.0)),
        ("F2_Full15_Combo+SqueezeShortStress",  full15,  dict(xsec_bear_spike_mult=0.75, flow_veto_thr=0.45, squeeze_stress_short_mult=0.50)),
    ]

    rows = []
    for name, syms, kw in cases:
        tr = sim_variant(syms, perp_assets, perp_sigs, btc, btc_vs, meso, TRAIN_START, TRAIN_END, **kw)
        wf = sim_variant(syms, perp_assets, perp_sigs, btc, btc_vs, meso, WF_OOS_START, WF_OOS_END, **kw)
        ho = sim_variant(syms, perp_assets, perp_sigs, btc, btc_vs, meso, HOLDOUT_START, HOLDOUT_END, **kw)
        rows.append([
            name,
            f"{tr['ret']:+.1f}% (DD {tr['dd']:.1f}%, Sh {tr['sh']:.2f}, n={tr['n']})",
            f"{wf['ret']:+.1f}% (DD {wf['dd']:.1f}%, Sh {wf['sh']:.2f}, n={wf['n']})",
            f"{ho['ret']:+.1f}% (DD {ho['dd']:.1f}%, Sh {ho['sh']:.2f}, n={ho['n']})",
        ])

    md = (
        f"# Верификация правок v3.0.1 на 7-летнем архиве ({datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')})\n\n"
        + md_table(["Вариант", "Train (2020-2024)", "WF_OOS (2025-26Q1)", "HOLDOUT (2026-05+)"], rows)
        + "\n"
    )
    out = REPORTS_DIR / "verify_v301_report.md"
    out.write_text(md, encoding="utf-8")
    print(md)
    log.info("Готово за %.1f сек -> %s", time.time() - t0, out)


if __name__ == "__main__":
    main()
