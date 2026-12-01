"""Итерация 2: Честный бар-за-баром многостратегийный портфельный симулятор (без артефакта SKIP_SYM).

Отличия от 1-й итерации:
  - Идёт строго хронологически час за часом (2020-01-01 .. 2026-11-30) по единой сетке UTC.
  - Никакого слияния заранее просчитанных сделок: сигналы оцениваются в реальном времени только при
    свободном слоте портфеля, лимите направления (`max_same_dir`) и активном риск-бюджете.
  - Непрерывный mark-to-market расчёт эквити на каждом часовом баре -> честная максимальная просадка (MtM MaxDD).
  - Портфельный circuit breaker: просадка <= -2.5% за 24ч ИЛИ >= 4 стоп-лоссов за 24ч -> пауза на новые входы 12ч.
  - Раздельный учёт фьючерсного рукава (с реальным 8h фандингом) и спотового рукава Long-Only (Portfolio_C).
  - Встроенный жёсткий стресс-тест комиссий и проскальзывания (100% taker + 8 bps slip на сторону = 26 bps round-trip)
    и проверка на полном нефильтрованном пуле из 15 монет (защита от подгонки списка монет).

Запуск:
    python -m research.portfolio_sim
"""
from __future__ import annotations

import json
import logging
import math
import sys
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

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
    MACRO_NAMES,
    ROOT_DIR,
    V2_REGIME_NAMES,
    align_asof,
    compute_btc_vol_scalar,
    load_asset,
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
log = logging.getLogger("research.portfolio_sim")

REPORTS_DIR = ROOT_DIR / "reports"
MANIFEST_PATH = HISTORY_DIR / "manifest.json"


def utc_ms(date_str: str) -> int:
    return int(datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp() * 1000)


TRAIN_START = utc_ms("2020-01-01")
TRAIN_END = utc_ms("2025-01-01")
WF_OOS_START = utc_ms("2025-01-01")
WF_OOS_END = utc_ms("2026-05-01")
HOLDOUT_START = utc_ms("2026-05-01")
HOLDOUT_END = utc_ms("2027-01-01")

WAVES = [
    ("W1_20-21_Bull", utc_ms("2020-01-01"), utc_ms("2022-01-01"), 2.0),
    ("W2_22_Bear",    utc_ms("2022-01-01"), utc_ms("2023-01-01"), 1.0),
    ("W3_23_Chop",    utc_ms("2023-01-01"), utc_ms("2024-01-01"), 1.0),
    ("W4_24_Bull",    utc_ms("2024-01-01"), utc_ms("2025-01-01"), 1.0),
    ("W5_25-26_OOS",  utc_ms("2025-01-01"), utc_ms("2026-05-01"), 1.33),
]

ALTS_10 = [
    "AAVE/USDT", "ADA/USDT", "AVAX/USDT", "DOGE/USDT", "ETH/USDT",
    "LINK/USDT", "SOL/USDT", "SUI/USDT", "XRP/USDT", "ZEC/USDT",
]
SPOT_6 = ["BTC/USDT", "ETH/USDT", "SOL/USDT", "AVAX/USDT", "LINK/USDT", "AAVE/USDT"]


@dataclass
class SleeveSpec:
    """Описание одной стратегии внутри портфеля."""
    strategy_id: str
    instrument: str = "perp"           # "perp" | "spot"
    weight: float = 1.0                # доля риск-бюджета (масштабирует риск на сделку или приоритет)
    trailing_mode: str = "bot_trail"   # "fixed" | "bot_trail" | "wide_trail"
    symbols: list[str] = field(default_factory=list)
    use_v2_regime_matrix: bool = True  # адаптация риска по 1h v2_regime + 1d macro_1d
    use_bot_v1_gate: bool = False      # для честного бейзлайна текущего бота
    use_mtf_4h: bool = True
    use_indirect_filters: bool = True  # Taker Flow < -0.15, Spot Share < 15%, Funding > 0.05%, Basis z > 2.2
    long_only: bool = False


@dataclass
class PortfolioSpec:
    name: str
    description: str
    sleeves: list[SleeveSpec]
    risk_per_trade_pct: float = 0.75   # % капитала до стопа (база до модификаторов режима)
    max_position_pct: float = 20.0     # кап номинала одной позиции (% от эквити)
    max_positions: int = 4             # макс. открытых перп-позиций одновременно
    max_same_dir: int = 2              # макс. перп-позиций в одну сторону
    max_spot_positions: int = 3        # макс. одновременных спот-позиций (для Portfolio_C)
    use_vol_targeting: bool = True     # BTC 48h vol_scalar (0.35..1.25)
    cb_dd_24h_pct: float = 2.5         # стоп-кран: падение эквити за 24ч >= 2.5% -> пауза
    cb_stops_24h: int = 4              # стоп-кран: >= 4 стоп-лоссов за 24ч -> пауза
    cb_pause_hours: int = 12           # длительность паузы стоп-крана
    # Издержки
    maker_first: bool = True
    perp_maker_bps: float = 2.0
    perp_taker_bps: float = 5.0
    perp_entry_slip_bps: float = 1.0
    perp_exit_slip_bps: float = 4.0
    spot_maker_bps: float = 4.0
    spot_taker_bps: float = 10.0
    spot_slip_bps: float = 4.0


@dataclass
class OpenPos:
    pos_id: int
    symbol: str
    strategy_id: str
    instrument: str          # "perp" | "spot"
    side: int                # +1 / -1
    entry_ts: int
    entry_px: float
    notional_init: float     # исходный номинал в $
    rem_frac: float          # оставшаяся доля позиции (1.0 -> 0.5 после Partial TP)
    risk_usd: float          # исходный риск в $ (для расчёта R)
    stop_px: float
    take_px: float
    horizon_ts: int
    trailing_mode: str
    is_trend: bool
    mfe_px: float
    mae_px: float
    partial_done: bool = False
    realized_pnl_usd: float = 0.0
    fees_usd: float = 0.0
    funding_usd: float = 0.0
    bars_held: int = 0
    entry_macro: int = 0
    entry_v2_reg: int = 0


@dataclass
class ClosedTrade:
    symbol: str
    strategy_id: str
    instrument: str
    side: int
    entry_ts: int
    exit_ts: int
    entry_px: float
    exit_px: float
    notional_init: float
    pnl_usd: float
    pnl_pct_eq: float        # вклад в эквити портфеля (%)
    r_mult: float
    fees_usd: float
    funding_usd: float
    bars_held: int
    exit_reason: str
    mae_pct: float
    mfe_pct: float
    entry_macro: int
    entry_v2_reg: int


def _regime_risk_multiplier(
    sleeve: SleeveSpec,
    v2_reg: int,
    macro_1d: int,
    bot_reg: int,
    side: int,
    mtf_4h: int,
) -> float:
    """Возвращает множитель риска (0.0 = вход запрещён) по матрице режимов из ТЗ Gemini."""
    sid = sleeve.strategy_id
    is_trend = sid not in ("rsi_mean_rev", "bb_mean_rev", "funding_carry", "basis_funding_rev")

    # 1. MTF 4h фильтр для трендовых (кроме cross_sectional_momentum — у него своя 24h относительная сила)
    if sleeve.use_mtf_4h and is_trend and sid != "cross_sectional_momentum":
        if (side > 0 and mtf_4h < 0) or (side < 0 and mtf_4h > 0):
            return 0.0

    # 2. Режим бейзлайна текущего бота (bot_v1)
    if sleeve.use_bot_v1_gate:
        if is_trend and bot_reg in (0, 3):  # flat или panic
            return 0.0
        if (not is_trend) and sid != "funding_carry" and bot_reg != 0:
            return 0.0
        return 1.0

    # 3. Спотовый рукав Long-Only (`donchian_55` в Portfolio_C)
    if sleeve.instrument == "spot":
        if macro_1d == -1:  # Bear Trend -> пауза спотового лонга
            return 0.0
        if macro_1d == 2:   # Macro Stress -> пауза
            return 0.0
        if v2_reg == 2:     # HIGH_VOL_SPIKE -> не ловим ножи
            return 0.0
        return 1.0

    # 4. Матрица адаптации из ТЗ (v2_regime 1h + macro_1d BTC)
    if not sleeve.use_v2_regime_matrix:
        return 1.0

    # Макро-уровень (`macro_1d`: 1=Bull, -1=Bear, 0=Sideways, 2=Macro Stress)
    macro_mult = 1.0
    if macro_1d == 2:  # Macro Stress!
        if sid == "cross_sectional_momentum":
            macro_mult = 0.5  # работает, но суммарный риск портфеля режем вдвое
        else:
            return 0.0        # пробойные (vol_squeeze, donchian_spot_led) на паузе!
    elif macro_1d == 1 and sid == "cross_sectional_momentum":
        macro_mult = 0.5      # в бычьем тренде xsec с половинным риском

    # Микро-уровень (`v2_regime`: 0=LOW_VOL_RANGE, 1=TRENDING, 2=HIGH_VOL_SPIKE, 3=TRANSITIONAL)
    if sid == "vol_squeeze_breakout":
        if v2_reg in (0, 1):      # LOW_VOL_RANGE или TRENDING
            micro_mult = 1.0
        elif v2_reg == 3:         # TRANSITIONAL
            micro_mult = 0.75
        else:                     # HIGH_VOL_SPIKE
            micro_mult = 0.50
    elif sid == "cross_sectional_momentum":
        # В Macro Stress разрешаем независимо от 1h v2_reg, иначе в TRENDING (и мягко в TRANSITIONAL/Bear)
        if macro_1d == 2:
            micro_mult = 1.0
        elif v2_reg == 1:
            micro_mult = 1.0
        elif v2_reg == 3 and macro_1d == -1:
            micro_mult = 0.75
        else:
            return 0.0
    elif sid == "donchian_spot_led":
        # Строго в TRENDING (и вне Macro Stress — проверено выше)
        if v2_reg == 1:
            micro_mult = 1.0
        else:
            return 0.0
    else:
        micro_mult = 0.0 if v2_reg == 2 else 1.0

    return macro_mult * micro_mult


def _passes_indirect_filters(asset: AssetData, i: int, side: int, sleeve: SleeveSpec) -> bool:
    """Косвенные фильтры из ТЗ Gemini (подтверждённые на Train и OOS)."""
    if not sleeve.use_indirect_filters or sleeve.instrument == "spot":
        return True
    # 1. Запрет входа против сильного агрессивного потока тейкеров
    if side * float(asset.taker_imb[i]) < -0.15:
        return False
    # 2. Запрет в среде чисто на плечах (Spot Vol Share < 15%), если спотовые данные доступны
    sp = float(asset.spot_vol_share[i])
    if np.isfinite(sp) and sp < 0.15:
        return False
    # 3. Предохранитель на экстремумах деривативов (Funding > 0.05%/8h или Basis z > 2.2)
    if side * float(asset.funding_rate[i]) > 0.0005:
        return False
    if side * float(asset.basis_z[i]) > 2.2:
        return False
    return True


def run_bar_by_bar_portfolio(
    spec: PortfolioSpec,
    perp_assets: dict[str, AssetData],
    spot_assets: dict[str, AssetData],
    perp_signals: dict[str, dict[str, StrategySignalSpec]],
    spot_signals: dict[str, dict[str, StrategySignalSpec]],
    btc_perp: AssetData,
    btc_vscale: np.ndarray,
    start_ts: int,
    end_ts: int,
    initial_capital: float = 10_000.0,
) -> dict:
    """Истинная бар-за-баром симуляция портфеля на отрезке [start_ts, end_ts)."""
    # Единая часовая временная шкала по BTC Futures
    b_start = int(np.searchsorted(btc_perp.ts, start_ts, side="left"))
    b_end = int(np.searchsorted(btc_perp.ts, end_ts, side="left"))
    b_start = max(60, b_start)
    b_end = min(len(btc_perp.ts) - 2, b_end)
    if b_end <= b_start + 24:
        return {"error": "insufficient_bars"}

    timeline = btc_perp.ts[b_start:b_end + 1]
    n_bars = len(timeline)

    # Быстрые массивы отображения (индекс на timeline -> индекс в массиве монеты, или -1 если нет бара)
    def build_idx_map(assets_dict: dict[str, AssetData]) -> dict[str, np.ndarray]:
        out = {}
        for sym, a in assets_dict.items():
            pos = np.searchsorted(a.ts, timeline)
            in_b = pos < len(a.ts)
            mapped = np.full(n_bars, -1, dtype=np.int32)
            ok = np.zeros(n_bars, dtype=bool)
            ok[in_b] = a.ts[pos[in_b]] == timeline[in_b]
            mapped[ok] = pos[ok]
            out[sym] = mapped
        return out

    perp_idx = build_idx_map(perp_assets)
    spot_idx = build_idx_map(spot_assets)

    # Параметры комиссий/проскальзывания
    p_entry_fee = (spec.perp_maker_bps if spec.maker_first else spec.perp_taker_bps) / 1e4
    p_entry_slip = (spec.perp_entry_slip_bps if spec.maker_first else spec.perp_exit_slip_bps) / 1e4
    p_exit_fee = spec.perp_taker_bps / 1e4
    p_exit_slip = spec.perp_exit_slip_bps / 1e4

    s_entry_fee = (spec.spot_maker_bps if spec.maker_first else spec.spot_taker_bps) / 1e4
    s_exit_fee = spec.spot_taker_bps / 1e4
    s_slip = spec.spot_slip_bps / 1e4

    # Состояние портфеля
    realized_eq = initial_capital
    positions: list[OpenPos] = []
    closed_trades: list[ClosedTrade] = []
    next_pos_id = 1

    # Очередь для расчёта 24ч просадки эквити и 24ч стоп-лоссов (Circuit Breaker)
    eq_history: deque[tuple[int, float]] = deque()
    stop_ts_24h: deque[int] = deque()
    cb_pause_until_ts = 0
    cb_triggers = 0
    max_sync_stops_24h = 0

    # Статистика по отложенным входам на следующем баре (сигнал на закрытии t -> вход на открытии t+1!)
    pending_entries: list[tuple[SleeveSpec, str, int, StrategySignalSpec, float, float, int, int]] = []

    # Кривая MtM эквити на каждом баре
    mtm_curve = np.empty(n_bars, dtype=np.float64)
    reject_counts: dict[str, int] = defaultdict(int)

    for k in range(n_bars):
        t_ms = int(timeline[k])
        bi = b_start + k  # индекс в btc_perp
        btc_macro = int(btc_perp.macro_1d[bi])
        btc_bot_reg = int(btc_perp.bot_regime[bi])
        vscale_now = float(btc_vscale[bi]) if spec.use_vol_targeting else 1.0

        # =====================================================================
        # ШАГ 1: ИСПОЛНЯЕМ ВХОДЫ, СФОРМИРОВАННЫЕ НА ЗАКРЫТИИ ПРЕДЫДУЩЕГО БАРА k-1
        # (по цене OPEN текущего бара k — строго без lookahead!)
        # =====================================================================
        if pending_entries:
            # Сначала считаем текущее эквити на открытии бара
            cur_eq_open = realized_eq
            for p in positions:
                amap = perp_idx if p.instrument == "perp" else spot_idx
                adict = perp_assets if p.instrument == "perp" else spot_assets
                ai = int(amap[p.symbol][k])
                if ai >= 0:
                    px_o = float(adict[p.symbol].o[ai])
                    cur_eq_open += p.notional_init * p.rem_frac * p.side * (px_o / p.entry_px - 1.0)

            for sleeve, sym, side, sspec, risk_mult, a_prev, entry_mac, entry_v2 in pending_entries:
                # Проверяем стоп-кран и слоты ещё раз прямо перед открытием
                if t_ms < cb_pause_until_ts:
                    reject_counts["circuit_breaker"] += 1
                    continue

                if sleeve.instrument == "perp":
                    perp_open = [p for p in positions if p.instrument == "perp"]
                    if len(perp_open) >= spec.max_positions:
                        reject_counts["max_positions"] += 1
                        continue
                    if any(p.symbol == sym for p in perp_open):
                        reject_counts["symbol_open"] += 1
                        continue
                    if sum(1 for p in perp_open if p.side == side) >= spec.max_same_dir:
                        reject_counts["max_same_dir"] += 1
                        continue
                    ai = int(perp_idx[sym][k])
                    if ai < 0:
                        continue
                    a = perp_assets[sym]
                    e_slip, e_fee = p_entry_slip, p_entry_fee
                else:
                    spot_open = [p for p in positions if p.instrument == "spot"]
                    if len(spot_open) >= spec.max_spot_positions:
                        reject_counts["max_spot_positions"] += 1
                        continue
                    if any(p.symbol == sym for p in spot_open):
                        reject_counts["symbol_open"] += 1
                        continue
                    ai = int(spot_idx[sym][k])
                    if ai < 0:
                        continue
                    a = spot_assets[sym]
                    e_slip, e_fee = s_slip, s_entry_fee

                entry_px = float(a.o[ai]) * (1.0 + side * e_slip)
                if entry_px <= 0.0 or a_prev <= 0.0:
                    continue
                stop_dist = a_prev * sspec.stop_atr_mult
                stop_px = entry_px - side * stop_dist
                if stop_px <= 0.0:
                    continue
                take_px = entry_px + side * a_prev * sspec.take_atr_mult if sspec.take_atr_mult > 0 else 0.0

                # Размер позиции от риска (с весом рукава, множителем режима и vol_targeting)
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

                entry_fee_usd = notional * (e_fee + e_slip)
                realized_eq -= entry_fee_usd
                is_trend = sleeve.strategy_id not in ("rsi_mean_rev", "bb_mean_rev", "funding_carry", "basis_funding_rev")

                positions.append(OpenPos(
                    pos_id=next_pos_id,
                    symbol=sym,
                    strategy_id=sleeve.strategy_id,
                    instrument=sleeve.instrument,
                    side=side,
                    entry_ts=t_ms,
                    entry_px=entry_px,
                    notional_init=notional,
                    rem_frac=1.0,
                    risk_usd=risk_usd,
                    stop_px=stop_px,
                    take_px=take_px,
                    horizon_ts=t_ms + sspec.horizon_bars * 3_600_000,
                    trailing_mode=sleeve.trailing_mode,
                    is_trend=is_trend,
                    mfe_px=entry_px,
                    mae_px=entry_px,
                    fees_usd=entry_fee_usd,
                    entry_macro=entry_mac,
                    entry_v2_reg=entry_v2,
                ))
                next_pos_id += 1
            pending_entries.clear()

        # =====================================================================
        # ШАГ 2: СОПРОВОЖДЕНИЕ ОТКРЫТЫХ ПОЗИЦИЙ ВНУТРИ БАРА k (SL/TP/Partial/Funding/Trail)
        # =====================================================================
        still_open: list[OpenPos] = []
        for p in positions:
            amap = perp_idx if p.instrument == "perp" else spot_idx
            adict = perp_assets if p.instrument == "perp" else spot_assets
            ai = int(amap[p.symbol][k])
            if ai < 0:
                still_open.append(p)
                continue
            a = adict[p.symbol]
            bj_h, bj_l, bj_c = float(a.h[ai]), float(a.l[ai]), float(a.c[ai])
            p.bars_held += 1

            # Обновляем MAE/MFE
            if p.side > 0:
                if bj_h > p.mfe_px:
                    p.mfe_px = bj_h
                if bj_l < p.mae_px:
                    p.mae_px = bj_l
            else:
                if bj_l < p.mfe_px:
                    p.mfe_px = bj_l
                if bj_h > p.mae_px:
                    p.mae_px = bj_h

            # 8h фандинг на перпах (кроме первого бара входа)
            if p.instrument == "perp" and p.bars_held > 1:
                fev = float(a.funding_event[ai])
                if fev != 0.0:
                    f_usd = (-p.side * fev) * (p.notional_init * p.rem_frac)
                    p.funding_usd += f_usd
                    realized_eq += f_usd

            ex_fee = p_exit_fee if p.instrument == "perp" else s_exit_fee
            ex_slip = p_exit_slip if p.instrument == "perp" else s_slip

            # Пороги трейлинга
            if p.trailing_mode == "bot_trail":
                be_m, pt_m, tr_act, tr_dist = 1.5, 2.5, 2.0, 2.5
            elif p.trailing_mode == "wide_trail":
                be_m, pt_m, tr_act, tr_dist = 2.0, 3.0, 2.5, 3.0
            else:
                be_m = pt_m = tr_act = tr_dist = 0.0

            closed_now = False
            exit_reason = ""
            exit_px_final = bj_c

            # 1) Стоп-лосс (консервативно: проверяется ПЕРВЫМ)
            hit_sl = (bj_l <= p.stop_px) if p.side > 0 else (bj_h >= p.stop_px)
            if hit_sl:
                fill_px = p.stop_px * (1.0 - p.side * ex_slip)
                gross = p.notional_init * p.rem_frac * p.side * (fill_px / p.entry_px - 1.0)
                fee_out = p.notional_init * p.rem_frac * (ex_fee + ex_slip)
                p.realized_pnl_usd += gross
                p.fees_usd += fee_out
                realized_eq += gross - fee_out
                exit_px_final = fill_px
                if p.partial_done:
                    exit_reason = "partial+trail"
                elif p.trailing_mode != "fixed" and p.side * (p.stop_px - p.entry_px) > 0:
                    exit_reason = "trailing_stop"
                else:
                    exit_reason = "stop"
                closed_now = True

            # 2) Partial TP 50% (для трендовых с трейлингом)
            cur_atr = float(a.atr14[ai])
            if not closed_now and p.trailing_mode != "fixed" and p.is_trend and not p.partial_done and cur_atr > 0:
                pt_px = p.entry_px + p.side * pt_m * cur_atr
                hit_pt = (bj_h >= pt_px) if p.side > 0 else (bj_l <= pt_px)
                if hit_pt:
                    half_notional = p.notional_init * 0.5
                    gross = half_notional * p.side * (pt_px / p.entry_px - 1.0)
                    fee_out = half_notional * (ex_fee + 0.0001)
                    p.realized_pnl_usd += gross
                    p.fees_usd += fee_out
                    realized_eq += gross - fee_out
                    p.rem_frac = 0.5
                    p.partial_done = True
                    p.take_px = 0.0

            # 3) Полный Take Profit
            if not closed_now and p.take_px > 0.0:
                hit_tp = (bj_h >= p.take_px) if p.side > 0 else (bj_l <= p.take_px)
                if hit_tp:
                    rem_notional = p.notional_init * p.rem_frac
                    gross = rem_notional * p.side * (p.take_px / p.entry_px - 1.0)
                    fee_out = rem_notional * (ex_fee + 0.0001)
                    p.realized_pnl_usd += gross
                    p.fees_usd += fee_out
                    realized_eq += gross - fee_out
                    exit_px_final = p.take_px
                    exit_reason = "take_profit"
                    closed_now = True

            # 4) Обновление BE и Chandelier Trail ПОСЛЕ оценки текущего бара (для бара k+1)
            if not closed_now and p.trailing_mode != "fixed" and cur_atr > 0:
                gain_c = p.side * (bj_c - p.entry_px)
                be_buf = 0.0025 if p.instrument == "spot" else 0.0015
                if gain_c >= be_m * cur_atr:
                    be_px = p.entry_px * (1.0 + p.side * be_buf)
                    if (p.side > 0 and be_px > p.stop_px) or (p.side < 0 and be_px < p.stop_px):
                        p.stop_px = be_px
                if p.is_trend and (p.partial_done or p.side * (p.mfe_px - p.entry_px) >= tr_act * cur_atr):
                    trail_px = p.mfe_px - p.side * tr_dist * cur_atr
                    if (p.side > 0 and trail_px > p.stop_px) or (p.side < 0 and trail_px < p.stop_px):
                        p.stop_px = trail_px

            # 5) Закрытие по горизонту (или на последнем баре окна)
            if not closed_now and (t_ms >= p.horizon_ts or k == n_bars - 1):
                fill_px = bj_c * (1.0 - p.side * ex_slip)
                rem_notional = p.notional_init * p.rem_frac
                gross = rem_notional * p.side * (fill_px / p.entry_px - 1.0)
                fee_out = rem_notional * (ex_fee + ex_slip)
                p.realized_pnl_usd += gross
                p.fees_usd += fee_out
                realized_eq += gross - fee_out
                exit_px_final = fill_px
                exit_reason = "partial+horizon" if p.partial_done else "horizon"
                closed_now = True

            if closed_now:
                net_pnl = p.realized_pnl_usd - p.fees_usd + p.funding_usd
                r_mult = net_pnl / max(1e-6, p.risk_usd)
                mae_pct = p.side * (p.mae_px - p.entry_px) / p.entry_px * 100.0
                mfe_pct = p.side * (p.mfe_px - p.entry_px) / p.entry_px * 100.0
                closed_trades.append(ClosedTrade(
                    symbol=p.symbol, strategy_id=p.strategy_id, instrument=p.instrument,
                    side=p.side, entry_ts=p.entry_ts, exit_ts=t_ms,
                    entry_px=p.entry_px, exit_px=exit_px_final,
                    notional_init=p.notional_init, pnl_usd=net_pnl,
                    pnl_pct_eq=net_pnl / max(1.0, realized_eq - net_pnl) * 100.0,
                    r_mult=r_mult, fees_usd=p.fees_usd, funding_usd=p.funding_usd,
                    bars_held=p.bars_held, exit_reason=exit_reason,
                    mae_pct=mae_pct, mfe_pct=mfe_pct,
                    entry_macro=p.entry_macro, entry_v2_reg=p.entry_v2_reg,
                ))
                if exit_reason == "stop" and net_pnl < 0:
                    stop_ts_24h.append(t_ms)
            else:
                still_open.append(p)

        positions = still_open

        # =====================================================================
        # ШАГ 3: MARK-TO-MARKET ЭКВИТИ И ПОРТФЕЛЬНЫЙ CIRCUIT BREAKER
        # =====================================================================
        upnl = 0.0
        for p in positions:
            amap = perp_idx if p.instrument == "perp" else spot_idx
            adict = perp_assets if p.instrument == "perp" else spot_assets
            ai = int(amap[p.symbol][k])
            if ai >= 0:
                px_c = float(adict[p.symbol].c[ai])
                upnl += p.notional_init * p.rem_frac * p.side * (px_c / p.entry_px - 1.0)
        mtm_eq = max(1.0, realized_eq + upnl)
        mtm_curve[k] = mtm_eq

        # Очистка 24-часовых очередей
        cutoff_24h = t_ms - 86_400_000
        while eq_history and eq_history[0][0] < cutoff_24h:
            eq_history.popleft()
        eq_history.append((t_ms, mtm_eq))

        while stop_ts_24h and stop_ts_24h[0] < cutoff_24h:
            stop_ts_24h.popleft()
        if len(stop_ts_24h) > max_sync_stops_24h:
            max_sync_stops_24h = len(stop_ts_24h)

        # Проверка стоп-крана
        if spec.cb_pause_hours > 0 and t_ms >= cb_pause_until_ts:
            eq_24h_peak = max(v for _, v in eq_history)
            dd_24h = (eq_24h_peak - mtm_eq) / max(1.0, eq_24h_peak) * 100.0
            if dd_24h >= spec.cb_dd_24h_pct or len(stop_ts_24h) >= spec.cb_stops_24h:
                cb_pause_until_ts = t_ms + spec.cb_pause_hours * 3_600_000
                cb_triggers += 1

        # =====================================================================
        # ШАГ 4: СБОР НОВЫХ СИГНАЛОВ НА ЗАКРЫТИИ БАРА k (ДЛЯ ВХОДА НА OPEN k+1)
        # =====================================================================
        if k == n_bars - 1 or t_ms < cb_pause_until_ts:
            continue

        open_perp_syms = {p.symbol for p in positions if p.instrument == "perp"}
        open_spot_syms = {p.symbol for p in positions if p.instrument == "spot"}
        perp_open_cnt = len(open_perp_syms)
        spot_open_cnt = len(open_spot_syms)

        for sleeve in spec.sleeves:
            if sleeve.instrument == "perp" and perp_open_cnt >= spec.max_positions:
                continue
            if sleeve.instrument == "spot" and spot_open_cnt >= spec.max_spot_positions:
                continue

            sig_dict = perp_signals.get(sleeve.strategy_id, {}) if sleeve.instrument == "perp" else spot_signals.get(sleeve.strategy_id, {})
            amap = perp_idx if sleeve.instrument == "perp" else spot_idx
            adict = perp_assets if sleeve.instrument == "perp" else spot_assets
            busy_syms = open_perp_syms if sleeve.instrument == "perp" else open_spot_syms

            for sym in sleeve.symbols:
                if sym in busy_syms or sym not in sig_dict or sym not in amap:
                    continue
                ai = int(amap[sym][k])
                if ai < 60:
                    continue
                sspec = sig_dict[sym]
                side = int(sspec.directions[ai])
                if side == 0:
                    continue
                if sleeve.long_only and side < 0:
                    continue
                a = adict[sym]
                atr_val = float(a.atr14[ai])
                if atr_val <= 0.0:
                    continue

                # Fee-to-Edge >= 3x (как в боевом боте)
                if sleeve.strategy_id != "funding_carry" and sspec.take_atr_mult > 0:
                    one_way = (spec.perp_maker_bps if spec.maker_first else spec.perp_taker_bps) if sleeve.instrument == "perp" else (spec.spot_maker_bps if spec.maker_first else spec.spot_taker_bps)
                    cost_bps = max(1.0, 2.0 * one_way + 3.0)
                    take_bps = (atr_val * sspec.take_atr_mult / max(float(a.c[ai]), 1e-12)) * 1e4
                    if take_bps < 3.0 * cost_bps:
                        reject_counts["fee_edge"] += 1
                        continue

                # Адаптация к режимам (1h v2_regime + 1d macro_1d + 4h MTF)
                rmult = _regime_risk_multiplier(
                    sleeve, int(a.v2_regime[ai]), btc_macro, btc_bot_reg, side, int(a.mtf_4h[ai]),
                )
                if rmult <= 0.0:
                    reject_counts["regime_or_mtf"] += 1
                    continue

                # Косвенные фильтры (Taker Flow, Spot Vol Share, Funding, Basis)
                if not _passes_indirect_filters(a, ai, side, sleeve):
                    reject_counts["indirect_filter"] += 1
                    continue

                pending_entries.append((sleeve, sym, side, sspec, rmult, atr_val, btc_macro, int(a.v2_regime[ai])))
                busy_syms.add(sym)  # не дублируем ту же монету от второго рукава на одном баре

    # =========================================================================
    # РАСЧЁТ ЧЕСТНЫХ МЕТРИК ПО НЕПРЕРЫВНОЙ MTM КРИВОЙ И СДЕЛКАМ
    # =========================================================================
    years_span = max(0.2, (timeline[-1] - timeline[0]) / (365.25 * 86_400_000.0))
    final_eq = float(mtm_curve[-1])
    net_ret_pct = (final_eq / initial_capital - 1.0) * 100.0
    cagr = ((final_eq / initial_capital) ** (1.0 / years_span) - 1.0) * 100.0 if final_eq > 0 else -100.0

    # Непрерывная MtM просадка по часам
    run_peak = np.maximum.accumulate(mtm_curve)
    dd_series = (run_peak - mtm_curve) / np.maximum(run_peak, 1.0) * 100.0
    max_dd_mtm = float(np.max(dd_series))
    calmar = cagr / max(0.5, max_dd_mtm)

    # Годовой Sharpe по дневным (24h) доходностям MtM эквити (индустриальный стандарт!)
    daily_eq = mtm_curve[::24]
    if len(daily_eq) > 5:
        daily_rets = np.diff(daily_eq) / np.maximum(daily_eq[:-1], 1.0)
        sd_d = float(np.std(daily_rets, ddof=1))
        sharpe_daily = (float(np.mean(daily_rets)) / sd_d) * math.sqrt(365.0) if sd_d > 1e-12 else 0.0
        dsr = deflated_sharpe_ratio(daily_rets, n_trials=5)
    else:
        sharpe_daily, dsr = 0.0, 0.0

    # Сделочные метрики
    n_tr = len(closed_trades)
    if n_tr > 0:
        pnls = np.array([t.pnl_usd for t in closed_trades], dtype=np.float64)
        wins = pnls[pnls > 0]
        losses = pnls[pnls < 0]
        win_rate = float(len(wins) / n_tr * 100.0)
        pf = float(np.sum(wins) / abs(np.sum(losses))) if len(losses) and abs(np.sum(losses)) > 1e-9 else (9.99 if len(wins) else 0.0)
        avg_r = float(np.mean([t.r_mult for t in closed_trades]))
        tot_fees = float(np.sum([t.fees_usd for t in closed_trades]))
        tot_fund = float(np.sum([t.funding_usd for t in closed_trades]))

        # Максимальная серия убытков подряд
        cur_ls = max_ls = 0
        for p_val in pnls:
            if p_val < 0:
                cur_ls += 1
                max_ls = max(max_ls, cur_ls)
            else:
                cur_ls = 0

        # Long vs Short разбивка
        long_pnl = float(np.sum([t.pnl_usd for t in closed_trades if t.side > 0]))
        short_pnl = float(np.sum([t.pnl_usd for t in closed_trades if t.side < 0]))
        long_n = sum(1 for t in closed_trades if t.side > 0)
        short_n = sum(1 for t in closed_trades if t.side < 0)

        # Разбивка по стратегиям внутри портфеля
        by_strat: dict[str, dict] = {}
        for sid in sorted({t.strategy_id for t in closed_trades}):
            sub = [t for t in closed_trades if t.strategy_id == sid]
            spnl = float(np.sum([t.pnl_usd for t in sub]))
            swr = float(np.mean([t.pnl_usd > 0 for t in sub]) * 100.0)
            savg_r = float(np.mean([t.r_mult for t in sub]))
            by_strat[sid] = {"n": len(sub), "pnl_usd": round(spnl, 1), "win_rate": round(swr, 1), "avg_r": round(savg_r, 3)}
    else:
        win_rate = pf = avg_r = tot_fees = tot_fund = 0.0
        max_ls = 0
        long_pnl = short_pnl = 0.0
        long_n = short_n = 0
        by_strat = {}

    return {
        "n_trades": n_tr,
        "net_ret_pct": round(net_ret_pct, 2),
        "cagr_pct": round(cagr, 2),
        "max_dd_mtm": round(max_dd_mtm, 2),
        "calmar": round(calmar, 2),
        "sharpe": round(sharpe_daily, 2),
        "dsr": round(dsr, 3),
        "pf": round(min(9.99, pf), 2),
        "win_rate": round(win_rate, 1),
        "avg_r": round(avg_r, 3),
        "max_loss_streak": int(max_ls),
        "max_sync_stops_24h": int(max_sync_stops_24h),
        "cb_triggers": int(cb_triggers),
        "tot_fees_usd": round(tot_fees, 1),
        "tot_funding_usd": round(tot_fund, 1),
        "long_n": long_n,
        "long_pnl": round(long_pnl, 1),
        "short_n": short_n,
        "short_pnl": round(short_pnl, 1),
        "by_strat": by_strat,
        "rejects": dict(reject_counts),
        "trades": closed_trades,
    }


def md_table(headers: list[str], rows: list[list], aligns: Optional[list[str]] = None) -> str:
    if not aligns:
        aligns = ["l"] + ["r"] * (len(headers) - 1)
    sep = ["---:" if a == "r" else ":---" for a in aligns]
    return "\n".join(
        ["| " + " | ".join(headers) + " |", "| " + " | ".join(sep) + " |"]
        + ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    )


def main() -> None:
    t0 = time.time()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    all_symbols: list[str] = manifest["symbols"]

    log.info("Загрузка 15 перп-монет и 6 спот-монет из локального кэша...")
    perp_assets: dict[str, AssetData] = {}
    for sym in all_symbols:
        a = load_asset(sym, "futures_um", "1h")
        if a is not None:
            perp_assets[sym] = a

    spot_assets: dict[str, AssetData] = {}
    for sym in SPOT_6:
        sa = load_asset(sym, "spot", "1h")
        if sa is not None:
            spot_assets[sym] = sa

    btc_perp = perp_assets["BTC/USDT"]
    btc_vscale = compute_btc_vol_scalar(btc_perp, target_annual_vol=0.20)

    # Предрасчёт сырых сигналов (только нужных стратегий)
    log.info("Генерация сигналов стратегий...")
    perp_sigs: dict[str, dict[str, StrategySignalSpec]] = {}
    for sid in ("vol_squeeze_breakout", "donchian_spot_led", "ema_trend", "macd_trend", "donchian_20", "rsi_mean_rev", "bb_mean_rev", "momentum_24", "funding_carry"):
        perp_sigs[sid] = {sym: generate_strategy_signals(a, sid) for sym, a in perp_assets.items()}
    perp_sigs["cross_sectional_momentum"] = build_cross_sectional_signals(perp_assets, z_thresh=1.1)

    spot_sigs: dict[str, dict[str, StrategySignalSpec]] = {
        "donchian_55": {sym: generate_strategy_signals(a, "donchian_55") for sym, a in spot_assets.items()}
    }

    # =========================================================================
    # ОПРЕДЕЛЕНИЕ КОНФИГУРАЦИЙ ДЛЯ ЧЕСТНОГО БАР-ЗА-БАРОМ СРАВНЕНИЯ
    # =========================================================================
    # 1) Portfolio_A_Core (из ТЗ Gemini: vol_squeeze 60% + xsec 40%, 10 альтов)
    port_a = PortfolioSpec(
        name="Portfolio_A_Core",
        description="Ядро (10 альтов): vol_squeeze (60%, bot_trail) + cross_sectional (40%, bot_trail), режимная матрица + косвенные фильтры",
        sleeves=[
            SleeveSpec("vol_squeeze_breakout", "perp", weight=1.0, trailing_mode="bot_trail", symbols=ALTS_10),
            SleeveSpec("cross_sectional_momentum", "perp", weight=0.67, trailing_mode="bot_trail", symbols=ALTS_10),
        ],
        risk_per_trade_pct=0.75, max_positions=4, max_same_dir=2,
    )

    # 2) Portfolio_B_WideTrail (из ТЗ Gemini: vol_squeeze на wide_trail + xsec + donchian_spot_led 20%)
    port_b = PortfolioSpec(
        name="Portfolio_B_WideTrail",
        description="Широкий трейлинг (10 альтов): vol_squeeze (wide_trail BE 2.0) + xsec (bot_trail) + donchian_spot_led (вес 0.35, только TRENDING)",
        sleeves=[
            SleeveSpec("vol_squeeze_breakout", "perp", weight=1.0, trailing_mode="wide_trail", symbols=ALTS_10),
            SleeveSpec("cross_sectional_momentum", "perp", weight=0.67, trailing_mode="bot_trail", symbols=ALTS_10),
            SleeveSpec("donchian_spot_led", "perp", weight=0.35, trailing_mode="bot_trail", symbols=ALTS_10),
        ],
        risk_per_trade_pct=0.75, max_positions=4, max_same_dir=2,
    )

    # 3) Portfolio_C_Hybrid_Spot (из ТЗ Gemini: 70% Portfolio_A Futures + 30% donchian_55 Spot Long-Only)
    port_c = PortfolioSpec(
        name="Portfolio_C_Hybrid_Spot",
        description="Гибрид: 70% Portfolio_A (Futures 1h, 10 альтов) + 30% donchian_55 (Spot Long-Only, 6 монет, вне Bear/Stress)",
        sleeves=[
            SleeveSpec("vol_squeeze_breakout", "perp", weight=0.70, trailing_mode="bot_trail", symbols=ALTS_10),
            SleeveSpec("cross_sectional_momentum", "perp", weight=0.47, trailing_mode="bot_trail", symbols=ALTS_10),
            SleeveSpec("donchian_55", "spot", weight=0.60, trailing_mode="wide_trail", symbols=SPOT_6, long_only=True, use_indirect_filters=False),
        ],
        risk_per_trade_pct=0.75, max_positions=4, max_same_dir=2, max_spot_positions=3,
    )

    # 4) КОНТРОЛЬ 1: Portfolio_A на ПОЛНОМ нефильтрованном пуле из всех 15 монет (проверка на подгонку монет!)
    all_15_no_btc_only = [s for s in all_symbols if s in perp_assets]
    port_a_full15 = PortfolioSpec(
        name="Control_A_Full15Coins",
        description="Контроль подгонки монет: точный Portfolio_A, но на ВСЕХ 15 парах (включая BTC, LTC, BNB, HYPE, NEAR)",
        sleeves=[
            SleeveSpec("vol_squeeze_breakout", "perp", weight=1.0, trailing_mode="bot_trail", symbols=all_15_no_btc_only),
            SleeveSpec("cross_sectional_momentum", "perp", weight=0.67, trailing_mode="bot_trail", symbols=all_15_no_btc_only),
        ],
        risk_per_trade_pct=0.75, max_positions=4, max_same_dir=2,
    )

    # 5) КОНТРОЛЬ 2: Portfolio_A с жёстким стресс-тестом издержек (100% Taker + 8 bps проскальзывание = 26 bps RT!)
    port_a_stress = PortfolioSpec(
        name="Stress_A_26bps_Taker",
        description="Стресс-тест комиссий: Portfolio_A при 100% рыночных входах (5 bps fee + 8 bps slip в каждую сторону = 26 bps RT)",
        sleeves=port_a.sleeves,
        risk_per_trade_pct=0.75, max_positions=4, max_same_dir=2,
        maker_first=False, perp_taker_bps=5.0, perp_entry_slip_bps=8.0, perp_exit_slip_bps=8.0,
    )

    # 6) КОНТРОЛЬ 3: Portfolio_C со стресс-тестом издержек (26 bps perp / 28 bps spot)
    port_c_stress = PortfolioSpec(
        name="Stress_C_26bps_Taker",
        description="Стресс-тест комиссий: Portfolio_C при 100% рыночных входах (26 bps perp / 28 bps spot)",
        sleeves=port_c.sleeves,
        risk_per_trade_pct=0.75, max_positions=4, max_same_dir=2, max_spot_positions=3,
        maker_first=False, perp_taker_bps=5.0, perp_entry_slip_bps=8.0, perp_exit_slip_bps=8.0, spot_slip_bps=8.0,
    )

    # 7) ЧЕСТНЫЙ БЕЙЗЛАЙН ТЕКУЩЕГО БОТА (бар-за-баром, все 8 текущих стратегий, max 5 поз, 1% риск, без артефакта SKIP_SYM!)
    bot_baseline_sleeves = [
        SleeveSpec(sid, "perp", weight=1.0, trailing_mode="bot_trail", symbols=all_15_no_btc_only,
                   use_v2_regime_matrix=False, use_bot_v1_gate=True, use_mtf_4h=True, use_indirect_filters=False)
        for sid in ("ema_trend", "macd_trend", "donchian_20", "rsi_mean_rev", "bb_mean_rev", "momentum_24", "cross_sectional_momentum", "funding_carry")
    ]
    port_bot_now = PortfolioSpec(
        name="Baseline_Bot_Now_BarByBar",
        description="Честный бар-за-баром бейзлайн текущего бота (все 8 стратегий, bot_v1, MTF 4h, bot_trail, max 5 поз, 1% риск)",
        sleeves=bot_baseline_sleeves,
        risk_per_trade_pct=1.0, max_positions=5, max_same_dir=4, cb_pause_hours=0,
    )

    all_portfolios = [port_a, port_b, port_c, port_a_full15, port_a_stress, port_c_stress, port_bot_now]

    # =========================================================================
    # ЗАПУСК ПО ВСЕМ ТРЁМ ПЕРИОДАМ (TRAIN / WF_OOS / HOLDOUT) + ПО 5 ВОЛНАМ
    # =========================================================================
    summary_rows: list[list] = []
    admission_rows: list[list] = []
    ls_rows: list[list] = []
    strat_contrib_md: list[str] = []
    wave_table_rows: list[list] = []
    export_json: dict = {"generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"), "portfolios": {}}

    for pspec in all_portfolios:
        log.info("Бар-за-баром симуляция: %s ...", pspec.name)
        r_tr = run_bar_by_bar_portfolio(pspec, perp_assets, spot_assets, perp_sigs, spot_sigs, btc_perp, btc_vscale, TRAIN_START, TRAIN_END)
        r_wf = run_bar_by_bar_portfolio(pspec, perp_assets, spot_assets, perp_sigs, spot_sigs, btc_perp, btc_vscale, WF_OOS_START, WF_OOS_END)
        r_ho = run_bar_by_bar_portfolio(pspec, perp_assets, spot_assets, perp_sigs, spot_sigs, btc_perp, btc_vscale, HOLDOUT_START, HOLDOUT_END)

        # Разбивка по 5 волнам + Holdout
        w_cells = [pspec.name]
        pos_w = 0
        for _, ws, we, _ in WAVES:
            rw = run_bar_by_bar_portfolio(pspec, perp_assets, spot_assets, perp_sigs, spot_sigs, btc_perp, btc_vscale, ws, we)
            if rw["net_ret_pct"] > 0:
                pos_w += 1
            w_cells.append(f"{rw['net_ret_pct']:+.1f}% (DD {rw['max_dd_mtm']:.1f}%, n={rw['n_trades']})")
        w_cells.append(f"{r_ho['net_ret_pct']:+.1f}% (DD {r_ho['max_dd_mtm']:.1f}%, n={r_ho['n_trades']})")
        wave_table_rows.append(w_cells)

        summary_rows.append([
            pspec.name,
            f"{pos_w}/5",
            f"{r_tr['net_ret_pct']:+.1f}% (DD {r_tr['max_dd_mtm']:.1f}%, Sh {r_tr['sharpe']:.2f}, n={r_tr['n_trades']})",
            f"{r_wf['net_ret_pct']:+.1f}% (DD {r_wf['max_dd_mtm']:.1f}%, Sh {r_wf['sharpe']:.2f}, n={r_wf['n_trades']})",
            f"{r_ho['net_ret_pct']:+.1f}% (DD {r_ho['max_dd_mtm']:.1f}%, Sh {r_ho['sharpe']:.2f}, n={r_ho['n_trades']})",
            f"{max(r_tr['max_loss_streak'], r_wf['max_loss_streak'], r_ho['max_loss_streak'])}L / {max(r_tr['max_sync_stops_24h'], r_wf['max_sync_stops_24h'], r_ho['max_sync_stops_24h'])} ст",
        ])

        # Проверка критериев допуска в Paper Trading Arena из ТЗ Gemini:
        # PnL > 0 на всех 3 отрезках, Holdout MaxDD < 10%, max_loss_streak <= 10 (проверим и на Holdout, и вообще), sync_stops <= 4
        all_pos = r_tr["net_ret_pct"] > 0 and r_wf["net_ret_pct"] > 0 and r_ho["net_ret_pct"] > 0
        ho_dd_ok = r_ho["max_dd_mtm"] < 10.0
        max_ls_ho = r_ho["max_loss_streak"]
        max_ls_all = max(r_tr["max_loss_streak"], r_wf["max_loss_streak"], r_ho["max_loss_streak"])
        sync_ho = r_ho["max_sync_stops_24h"]
        sync_all = max(r_tr["max_sync_stops_24h"], r_wf["max_sync_stops_24h"], r_ho["max_sync_stops_24h"])
        passed_core = all_pos and ho_dd_ok and (sync_all <= 4)
        verdict = "ДОПУЩЕН" if (passed_core and max_ls_all <= 10) else ("УСЛОВНО (стрик)" if passed_core else "НЕ ПРОШЁЛ")
        admission_rows.append([
            pspec.name,
            "ДА" if all_pos else "НЕТ",
            f"{r_ho['max_dd_mtm']:.1f}% ({'OK' if ho_dd_ok else 'FAIL'})",
            f"HO:{max_ls_ho}L / All:{max_ls_all}L",
            f"HO:{sync_ho} / All:{sync_all}",
            f"Tr:{r_tr['cb_triggers']} WF:{r_wf['cb_triggers']} HO:{r_ho['cb_triggers']}",
            f"**{verdict}**",
        ])

        # Long vs Short + Fees + Funding (суммарно по 7 годам: Train+WF+HO)
        l_n = r_tr["long_n"] + r_wf["long_n"] + r_ho["long_n"]
        l_pnl = r_tr["long_pnl"] + r_wf["long_pnl"] + r_ho["long_pnl"]
        s_n = r_tr["short_n"] + r_wf["short_n"] + r_ho["short_n"]
        s_pnl = r_tr["short_pnl"] + r_wf["short_pnl"] + r_ho["short_pnl"]
        fees = r_tr["tot_fees_usd"] + r_wf["tot_fees_usd"] + r_ho["tot_fees_usd"]
        fund = r_tr["tot_funding_usd"] + r_wf["tot_funding_usd"] + r_ho["tot_funding_usd"]
        ls_rows.append([
            pspec.name,
            f"{l_pnl:+.0f}$ (n={l_n})",
            f"{s_pnl:+.0f}$ (n={s_n})",
            f"-{fees:.0f}$",
            f"{fund:+.0f}$",
        ])

        # Вклад каждой стратегии внутри портфеля
        if pspec.name in ("Portfolio_A_Core", "Portfolio_B_WideTrail", "Portfolio_C_Hybrid_Spot"):
            srows = []
            all_sids = sorted(set(r_tr["by_strat"]) | set(r_wf["by_strat"]) | set(r_ho["by_strat"]))
            for sid in all_sids:
                a1 = r_tr["by_strat"].get(sid, {"n": 0, "pnl_usd": 0, "win_rate": 0, "avg_r": 0})
                a2 = r_wf["by_strat"].get(sid, {"n": 0, "pnl_usd": 0, "win_rate": 0, "avg_r": 0})
                a3 = r_ho["by_strat"].get(sid, {"n": 0, "pnl_usd": 0, "win_rate": 0, "avg_r": 0})
                srows.append([
                    sid,
                    f"{a1['pnl_usd']:+.0f}$ (n={a1['n']}, {a1['avg_r']:+.3f}R)",
                    f"{a2['pnl_usd']:+.0f}$ (n={a2['n']}, {a2['avg_r']:+.3f}R)",
                    f"{a3['pnl_usd']:+.0f}$ (n={a3['n']}, {a3['avg_r']:+.3f}R)",
                ])
            strat_contrib_md.append(f"### Вклад стратегий в `{pspec.name}`\n" + md_table(["Стратегия", "Train (5л)", "WF_OOS (1.3г)", "Holdout (0.6г)"], srows))

        export_json["portfolios"][pspec.name] = {
            "description": pspec.description,
            "train": {k: v for k, v in r_tr.items() if k != "trades"},
            "wf_oos": {k: v for k, v in r_wf.items() if k != "trades"},
            "holdout": {k: v for k, v in r_ho.items() if k != "trades"},
        }

    # Проверка покрытия basis_bps (ответ на Слепую зону №3 Gemini)
    basis_cov = {
        sym: round(float(np.mean(perp_assets[sym].basis_bps != 0.0) * 100.0), 1)
        for sym in ALTS_10 if sym in perp_assets
    }

    md = [
        f"# Итерация 2: Честный бар-за-баром портфельный бэктест ({datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')})\n",
        "> **Методология:** строго хронологический часовой прогон (`2020-01..2026-11`), без слияния предпросчитанных сделок (`SKIP_SYM` полностью исключён), "
        "непрерывная mark-to-market кривая эквити (`MtM MaxDD`), дневной годовой Sharpe, портфельный стоп-кран (`-2.5%` / `4 стопа` за 24ч → пауза 12ч).\n"
        f"> **Примечание по качеству `basis_bps` (Слепая зона №3):** базис рассчитывается напрямую как `(Futures/Spot - 1)*1e4` (покрытие по 10 альтам: `{min(basis_cov.values())}%–{max(basis_cov.values())}%`), дыры `premium_index` не влияют.\n",
        "## 1. Сводное сравнение портфелей (Train / WF_OOS / Неприкосновенный Holdout)\n",
        md_table(["Портфель", "Волны+", "Train (2020-2024)", "WF_OOS (2025-26Q1)", "HOLDOUT (2026-05+)", "MaxСтрик / Синхр.стопы"], summary_rows),
        "\n## 2. Экзамен допуска в Paper Trading Arena (критерии ТЗ)\n",
        md_table(["Портфель", "Все 3 отрезка >0", "Holdout MtM DD (<10%)", "Серия убытков (<=10L)", "Синхр. стопы/24ч (<=4)", "Срабатывания CB", "Вердикт"], admission_rows),
        "\n## 3. Устойчивость по всем 5 историческим волнам + Holdout (MtM MaxDD)\n",
        md_table(["Портфель", "W1 20-21 Бык", "W2 22 Медведь", "W3 23 Флэт", "W4 24 Бык", "W5 25-26 OOS", "HOLDOUT 26"], wave_table_rows),
        "\n## 4. Баланс Long vs Short, комиссии и фандинг (суммарно за ~7 лет, старт $10,000 на каждый отрезок)\n",
        md_table(["Портфель", "Long PnL (сделок)", "Short PnL (сделок)", "Комиссии+Slip", "Чистый Фандинг"], ls_rows),
        "\n## 5. Декомпозиция вклада стратегий внутри портфелей-финалистов\n",
        "\n\n".join(strat_contrib_md),
    ]

    out_md = REPORTS_DIR / "portfolio_iteration2_report.md"
    out_json = REPORTS_DIR / "portfolio_iteration2_report.json"
    out_md.write_text("\n".join(md), encoding="utf-8")
    out_json.write_text(json.dumps(export_json, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info("Итерация 2 завершена за %.1f сек! Отчёт: %s", time.time() - t0, out_md)


if __name__ == "__main__":
    main()
