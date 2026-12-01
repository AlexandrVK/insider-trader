"""Высокоточный быстрый бэктестер, воспроизводящий механику TradingEngine + косвенные рыночные фильтры.

Ключевые свойства:
  - Строго без lookahead: сигнал на закрытии свечи i -> вход по открытию следующей свечи o[i+1].
  - Реалистичные издержки: maker/taker комиссии + проскальзывание + реальное 8-часовое начисление/списание фандинга.
  - Точная имитация 3 режимов сопровождения позиции:
      * `fixed`      — жёсткие SL / TP / Horizon
      * `bot_trail`  — точная копия бота: BE на +1.5 ATR, 50% Partial TP на +2.5 ATR, Chandelier Trail 2.5 ATR
      * `wide_trail` — мягкий трейлинг: BE на +2.0 ATR, 50% Partial TP на +3.0 ATR, Chandelier Trail 3.0 ATR
  - Детальная запись каждой сделки: net_ret_pct, gross_ret_pct, cost_pct, funding_pct, mae_pct, mfe_pct,
    bars_held, exit_reason, entry_bot_regime, entry_v2_regime, entry_macro, entry_hour_utc, entry_dow_utc,
    entry_year, косвенные признаки в момент входа (funding, basis, spot_share, taker_imb).
  - Поддержка всех 8 рабочих стратегий бота + 3 новые стратегии на базе косвенных признаков (Spot/Futures/Funding/Basis).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .features import AssetData, align_asof

TREND_FAMILY = {
    "ema_trend", "ema_trend_slow", "macd_trend", "donchian_20", "donchian_40",
    "donchian_55", "momentum_24", "momentum_48", "cross_sectional_momentum",
    "donchian_spot_led", "vol_squeeze_breakout",
}
MEAN_REV_FAMILY = {
    "rsi_mean_rev", "rsi_extreme", "bb_mean_rev", "basis_funding_rev", "funding_carry",
}


@dataclass(frozen=True)
class BacktestConfig:
    # Фильтры (для Ablation Study)
    regime_mode: str = "none"         # "none" | "bot_v1" | "v2_pct" | "no_spike_only"
    mtf_mode: str = "none"            # "none" | "4h" | "1d" | "4h_and_1d"
    trailing_mode: str = "fixed"      # "fixed" | "bot_trail" | "wide_trail"
    fee_edge_filter: bool = True
    min_edge_to_cost: float = 3.0
    vol_targeting: bool = False       # масштабирует риск на сделку по BTC vol_scalar (0.35..1.25)
    indirect_mode: str = "none"       # "none" | "anti_crowd" | "spot_and_flow" | "full_indirect"
    utc_filter: str = "none"          # "none" | "us_eu_active" (07..21 UTC) | "weekdays_only"
    # Издержки
    maker_first: bool = True
    perp_maker_bps: float = 2.0
    perp_taker_bps: float = 5.0
    slippage_bps: float = 4.0         # проскальзывание на сторону (для maker входа = 1 bps, для рыночного выхода = slippage_bps)
    include_funding: bool = True
    # Управление риском внутри сделки
    cooldown_losses: int = 0          # 0 = выкл, 3 = пауза 4 баров после 3 стопов подряд
    cooldown_bars: int = 4
    risk_per_trade_pct: float = 1.0   # 1% капитала до стопа (для портфельного расчёта)
    max_leverage: float = 2.0


@dataclass
class TradeRecord:
    symbol: str
    strategy_id: str
    side: int                # +1 long, -1 short
    entry_ts: int
    exit_ts: int
    entry_px: float
    exit_px: float
    bars_held: int
    gross_ret_pct: float     # % движения цены (с учётом partial TP)
    cost_pct: float          # комиссии + проскальзывание в %
    funding_pct: float       # чистый фандинг в % (+ мы получили, - мы заплатили)
    net_ret_pct: float       # чистая доходность сделки на номинал (%)
    r_multiple: float        # PnL в единицах исходного риска R (stop_dist)
    vol_scale: float         # множитель размера позиции (1.0 или btc_vol_scalar)
    mae_pct: float           # максимальная просадка внутри сделки (<= 0)
    mfe_pct: float           # максимальная плавающая прибыль внутри сделки (>= 0)
    exit_reason: str         # stop | trailing_stop | take_profit | horizon | partial+trail | partial+stop
    bot_regime: int
    v2_regime: int
    macro_1d: int
    hour_utc: int
    dow_utc: int
    year_utc: int
    funding_rate: float
    basis_bps: float
    spot_vol_share: float
    taker_imb: float


@dataclass
class StrategySignalSpec:
    strategy_id: str
    directions: np.ndarray     # int8[N]: +1 long, -1 short, 0 none
    stop_atr_mult: float
    take_atr_mult: float
    horizon_bars: int
    n_params: int = 2


def generate_strategy_signals(asset: AssetData, strategy_id: str) -> StrategySignalSpec:
    """Векторизованно генерирует сырые сигналы стратегии на всех барах (строго по закрытой свече i)."""
    n = len(asset.c)
    sig = np.zeros(n, dtype=np.int8)
    c = asset.c

    if strategy_id == "ema_trend":
        # Точная копия bot/strategies/baseline.py: EMA(20)/EMA(50)
        f, s = asset.ema20, asset.ema50
        up = (f[:-1] <= s[:-1]) & (f[1:] > s[1:])
        dn = (f[:-1] >= s[:-1]) & (f[1:] < s[1:])
        sig[1:][up] = 1
        sig[1:][dn] = -1
        sig[:70] = 0
        return StrategySignalSpec(strategy_id, sig, stop_atr_mult=2.5, take_atr_mult=4.0, horizon_bars=48, n_params=2)

    if strategy_id == "ema_trend_slow":
        # Более медленный тренд EMA(36)/EMA(100) — меньше шума на 1h
        f, s = asset.ema36, asset.ema100
        up = (f[:-1] <= s[:-1]) & (f[1:] > s[1:])
        dn = (f[:-1] >= s[:-1]) & (f[1:] < s[1:])
        sig[1:][up] = 1
        sig[1:][dn] = -1
        sig[:120] = 0
        return StrategySignalSpec(strategy_id, sig, stop_atr_mult=2.5, take_atr_mult=5.0, horizon_bars=96, n_params=2)

    if strategy_id == "macd_trend":
        # Точная копия bot/strategies/pool.py: MACD(12,26,9)
        h = asset.macd_hist
        up = (h[:-1] <= 0.0) & (h[1:] > 0.0)
        dn = (h[:-1] >= 0.0) & (h[1:] < 0.0)
        sig[1:][up] = 1
        sig[1:][dn] = -1
        sig[:50] = 0
        return StrategySignalSpec(strategy_id, sig, stop_atr_mult=2.2, take_atr_mult=3.8, horizon_bars=36, n_params=3)

    if strategy_id == "donchian_20":
        # Точная копия bot/strategies/pool.py: Donchian(20)
        up = (c > asset.don20_hi) & (asset.don20_hi > 0.0)
        dn = (c < asset.don20_lo) & (asset.don20_lo > 0.0)
        sig[up] = 1
        sig[dn] = -1
        sig[:35] = 0
        return StrategySignalSpec(strategy_id, sig, stop_atr_mult=2.5, take_atr_mult=4.5, horizon_bars=48, n_params=1)

    if strategy_id == "donchian_40":
        # Классический средний пробой канала (40 часов)
        up = (c > asset.don40_hi) & (asset.don40_hi > 0.0)
        dn = (c < asset.don40_lo) & (asset.don40_lo > 0.0)
        sig[up] = 1
        sig[dn] = -1
        sig[:55] = 0
        return StrategySignalSpec(strategy_id, sig, stop_atr_mult=2.5, take_atr_mult=5.5, horizon_bars=96, n_params=1)

    if strategy_id == "donchian_55":
        # Turtle Breakout 55 баров (удержание длинных импульсов)
        up = (c > asset.don55_hi) & (asset.don55_hi > 0.0)
        dn = (c < asset.don55_lo) & (asset.don55_lo > 0.0)
        sig[up] = 1
        sig[dn] = -1
        sig[:70] = 0
        return StrategySignalSpec(strategy_id, sig, stop_atr_mult=2.8, take_atr_mult=6.0, horizon_bars=120, n_params=1)

    if strategy_id == "rsi_mean_rev":
        # Точная копия bot/strategies/pool.py: RSI(14) возврат из 30/70 (кроме panic)
        r = asset.rsi14
        up = (r[:-1] < 30.0) & (r[1:] >= 30.0)
        dn = (r[:-1] > 70.0) & (r[1:] <= 70.0)
        sig[1:][up] = 1
        sig[1:][dn] = -1
        sig[asset.bot_regime == 3] = 0
        sig[:40] = 0
        return StrategySignalSpec(strategy_id, sig, stop_atr_mult=1.8, take_atr_mult=2.5, horizon_bars=24, n_params=3)

    if strategy_id == "rsi_extreme":
        # Более строгий RSI возврат из 22/78 с более широким тейком
        r = asset.rsi14
        up = (r[:-1] < 22.0) & (r[1:] >= 22.0)
        dn = (r[:-1] > 78.0) & (r[1:] <= 78.0)
        sig[1:][up] = 1
        sig[1:][dn] = -1
        sig[asset.bot_regime == 3] = 0
        sig[:40] = 0
        return StrategySignalSpec(strategy_id, sig, stop_atr_mult=2.0, take_atr_mult=3.0, horizon_bars=36, n_params=3)

    if strategy_id == "bb_mean_rev":
        # Точная копия bot/strategies/pool.py: возврат внутрь Bollinger(20, 2.0)
        lo, hi = asset.bb_lo, asset.bb_hi
        up = (c[:-1] < lo[:-1]) & (c[1:] >= lo[1:])
        dn = (c[:-1] > hi[:-1]) & (c[1:] <= hi[1:])
        sig[1:][up] = 1
        sig[1:][dn] = -1
        sig[asset.bot_regime == 3] = 0
        sig[:40] = 0
        return StrategySignalSpec(strategy_id, sig, stop_atr_mult=1.8, take_atr_mult=2.4, horizon_bars=24, n_params=2)

    if strategy_id == "momentum_24":
        # Точная копия bot/strategies/pool.py: 24h импульс ±2.5%
        lb, thr = 24, 2.5
        ret = np.zeros(n, dtype=np.float64)
        ret[lb:] = (c[lb:] / np.maximum(c[:-lb], 1e-12) - 1.0) * 100.0
        up = (ret[:-1] < thr) & (ret[1:] >= thr)
        dn = (ret[:-1] > -thr) & (ret[1:] <= -thr)
        sig[1:][up] = 1
        sig[1:][dn] = -1
        sig[:lb + 12] = 0
        return StrategySignalSpec(strategy_id, sig, stop_atr_mult=2.2, take_atr_mult=3.5, horizon_bars=36, n_params=2)

    if strategy_id == "momentum_48":
        # Более инерционный 48h импульс ±4.0%
        lb, thr = 48, 4.0
        ret = np.zeros(n, dtype=np.float64)
        ret[lb:] = (c[lb:] / np.maximum(c[:-lb], 1e-12) - 1.0) * 100.0
        up = (ret[:-1] < thr) & (ret[1:] >= thr)
        dn = (ret[:-1] > -thr) & (ret[1:] <= -thr)
        sig[1:][up] = 1
        sig[1:][dn] = -1
        sig[:lb + 12] = 0
        return StrategySignalSpec(strategy_id, sig, stop_atr_mult=2.5, take_atr_mult=4.5, horizon_bars=72, n_params=2)

    if strategy_id == "funding_carry":
        # Точная копия bot/engine.py::_collect_funding_carry_signals (раз в 4 часа: hour % 4 == 0)
        fr = asset.funding_rate
        r = asset.rsi14
        scan = (asset.hour_utc % 4) == 0
        sh = scan & (fr >= 0.0003) & (r >= 55.0)
        lg = scan & (fr <= -0.0003) & (r <= 45.0)
        sig[lg] = 1
        sig[sh] = -1
        sig[:50] = 0
        return StrategySignalSpec(strategy_id, sig, stop_atr_mult=2.5, take_atr_mult=3.2, horizon_bars=48, n_params=2)

    # --- Новые стратегии, использующие КОСВЕННЫЕ ПРИЗНАКИ всех инструментов ---

    if strategy_id == "donchian_spot_led":
        # Пробой Donchian(40), подтверждённый здоровым ордерфлоу (taker_imb + неперегретый фандинг + не перегрет базис)
        up = (
            (c > asset.don40_hi) & (asset.don40_hi > 0.0)
            & (asset.taker_imb > 0.05)
            & (asset.funding_rate < 0.0004)
            & (asset.basis_z < 2.0)
        )
        dn = (
            (c < asset.don40_lo) & (asset.don40_lo > 0.0)
            & (asset.taker_imb < -0.05)
            & (asset.funding_rate > -0.0004)
            & (asset.basis_z > -2.0)
        )
        sig[up] = 1
        sig[dn] = -1
        sig[:70] = 0
        return StrategySignalSpec(strategy_id, sig, stop_atr_mult=2.5, take_atr_mult=5.5, horizon_bars=96, n_params=3)

    if strategy_id == "vol_squeeze_breakout":
        # Сжатие волатильности (BB Width в нижних 30% за 30д на предыдущих 3 барах) -> выход из канала + агрессивный поток
        low_bb = asset.bb_width_rank < 30.0
        was_squeezed = np.zeros(n, dtype=bool)
        if n > 5:
            was_squeezed[3:] = low_bb[:-3] | low_bb[1:-2] | low_bb[2:-1]
        up = was_squeezed & (c > asset.bb_hi) & (asset.taker_imb > 0.08)
        dn = was_squeezed & (c < asset.bb_lo) & (asset.taker_imb < -0.08)
        sig[up] = 1
        sig[dn] = -1
        sig[:100] = 0
        return StrategySignalSpec(strategy_id, sig, stop_atr_mult=2.2, take_atr_mult=4.8, horizon_bars=72, n_params=3)

    if strategy_id == "basis_funding_rev":
        # Контртренд при экстремальном перегреве деривативов (funding_z и basis_z) + разворот импульса по RSI/taker
        r = asset.rsi14
        sh = (asset.funding_z > 1.8) & (asset.basis_z > 1.5) & (r > 65.0) & (asset.taker_imb < 0.0)
        lg = (asset.funding_z < -1.8) & (asset.basis_z < -1.5) & (r < 35.0) & (asset.taker_imb > 0.0)
        sig[lg] = 1
        sig[sh] = -1
        sig[:200] = 0
        return StrategySignalSpec(strategy_id, sig, stop_atr_mult=2.2, take_atr_mult=3.5, horizon_bars=48, n_params=3)

    raise ValueError(f"Unknown strategy_id: {strategy_id}")


def build_cross_sectional_signals(
    assets: dict[str, AssetData], z_thresh: float = 1.1
) -> dict[str, StrategySignalSpec]:
    """Точная копия TradingEngine._collect_cross_sectional_signals (раз в 4ч ранжирование к BTC)."""
    if "BTC/USDT" not in assets:
        return {}
    btc = assets["BTC/USDT"]
    btc_ts = btc.ts
    # 24h доходность BTC на каждом баре
    btc_ret24 = np.zeros(len(btc_ts), dtype=np.float64)
    btc_ret24[24:] = btc.c[24:] / np.maximum(btc.c[:-24], 1e-12) - 1.0

    # Выравниваем 24h доходность и 24h волатильность каждой монеты на общую сетку BTC timestamps
    alt_syms = [s for s in assets if s != "BTC/USDT"]
    n = len(btc_ts)
    z_mat = np.full((len(alt_syms), n), np.nan, dtype=np.float64)

    for idx_s, sym in enumerate(alt_syms):
        a = assets[sym]
        if len(a.c) < 30:
            continue
        ret24 = np.full(len(a.c), np.nan, dtype=np.float64)
        ret24[24:] = a.c[24:] / np.maximum(a.c[:-24], 1e-12) - 1.0
        lret = np.diff(np.log(np.maximum(a.c, 1e-12)))
        vol24 = np.full(len(a.c), np.nan, dtype=np.float64)
        win = np.lib.stride_tricks.sliding_window_view(lret, 24)
        vol24[24:] = np.std(win, axis=1, ddof=0) * math.sqrt(24.0)

        # Отображаем на btc_ts по точному совпадению
        pos = np.searchsorted(btc_ts, a.ts)
        ok = (pos < n) & (btc_ts[np.minimum(pos, n - 1)] == a.ts) & np.isfinite(ret24) & (vol24 > 1e-6)
        b_idx = pos[ok]
        rel = ret24[ok] - btc_ret24[b_idx]
        z_mat[idx_s, b_idx] = rel / vol24[ok]

    # На каждом 4-часовом баре выбираем лидера и аутсайдера
    sig_per_sym = {s: np.zeros(len(assets[s].c), dtype=np.int8) for s in alt_syms}
    ts_maps = {s: {int(t): i for i, t in enumerate(assets[s].ts)} for s in alt_syms}

    scan_bars = np.nonzero((btc.hour_utc % 4) == 0)[0]
    for bi in scan_bars:
        col = z_mat[:, bi]
        valid = np.nonzero(np.isfinite(col))[0]
        if len(valid) < 4:
            continue
        top_local = valid[int(np.argmax(col[valid]))]
        bot_local = valid[int(np.argmin(col[valid]))]
        t_ms = int(btc_ts[bi])
        if col[top_local] >= z_thresh:
            sym = alt_syms[top_local]
            ai = ts_maps[sym].get(t_ms)
            if ai is not None:
                sig_per_sym[sym][ai] = 1
        if col[bot_local] <= -z_thresh:
            sym = alt_syms[bot_local]
            ai = ts_maps[sym].get(t_ms)
            if ai is not None:
                sig_per_sym[sym][ai] = -1

    return {
        s: StrategySignalSpec("cross_sectional_momentum", sig_per_sym[s], 2.2, 3.8, 36, n_params=2)
        for s in alt_syms
    }


def _passes_filters(
    asset: AssetData,
    i: int,
    side: int,
    strategy_id: str,
    take_atr_mult: float,
    cfg: BacktestConfig,
    btc_bot_regime: np.ndarray,
    btc_v2_regime: np.ndarray,
    btc_macro_1d: np.ndarray,
    btc_d1_dir: np.ndarray,
) -> tuple[bool, str]:
    """Проверяет все активные фильтры на баре i. Возвращает (approved, reject_reason)."""
    is_trend = strategy_id in TREND_FAMILY
    is_mr = strategy_id in MEAN_REV_FAMILY

    # 1. Режимный фильтр
    if cfg.regime_mode == "bot_v1":
        reg = int(btc_bot_regime[i])
        if is_trend and reg in (0, 3):  # flat или panic
            return False, "regime_gate"
        if is_mr and strategy_id != "funding_carry" and reg != 0:
            return False, "regime_gate"
    elif cfg.regime_mode == "v2_pct":
        reg = int(asset.v2_regime[i])
        if is_trend and reg in (0, 2):  # LOW_VOL_RANGE или HIGH_VOL_SPIKE
            return False, "regime_gate"
        if is_mr and strategy_id != "funding_carry" and reg != 0:
            return False, "regime_gate"
    elif cfg.regime_mode == "no_spike_only":
        if int(asset.v2_regime[i]) == 2 or int(btc_bot_regime[i]) == 3:
            return False, "regime_spike"

    # 2. MTF и Макро-фильтр
    if cfg.mtf_mode in ("4h", "4h_and_1d") and is_trend:
        m4 = int(asset.mtf_4h[i])
        if (side > 0 and m4 < 0) or (side < 0 and m4 > 0):
            return False, "mtf_4h_conflict"
    if cfg.mtf_mode in ("1d", "4h_and_1d") and is_trend:
        d1 = int(asset.d1_dir[i])
        bm = int(btc_macro_1d[i])
        bd = int(btc_d1_dir[i])
        if bm == 2:  # macro_stress — запрет агрессивных трендовых входов
            return False, "macro_stress"
        if (side > 0 and (d1 < 0 or bd < 0)) or (side < 0 and (d1 > 0 or bd > 0)):
            return False, "macro_1d_conflict"

    # 3. Fee-to-Edge фильтр (как в bot/risk.py)
    if cfg.fee_edge_filter and strategy_id != "funding_carry" and take_atr_mult > 0:
        fee_one_way = cfg.perp_maker_bps if cfg.maker_first else cfg.perp_taker_bps
        cost_bps = max(1.0, 2.0 * fee_one_way + 3.0)  # +3 bps типовой спред
        take_bps = (asset.atr14[i] * take_atr_mult / max(asset.c[i], 1e-12)) * 1e4
        if take_bps < cfg.min_edge_to_cost * cost_bps:
            return False, "low_edge_to_cost"

    # 4. Косвенные рыночные фильтры (Funding / Basis / Spot Share / Taker Flow)
    if cfg.indirect_mode != "none":
        fr = asset.funding_rate[i]
        # Не платим экстремальный невыгодный фандинг (>0.05%/8ч) и не входим в перегретый базис
        if cfg.indirect_mode in ("anti_crowd", "full_indirect"):
            if side * fr > 0.0005:
                return False, "adverse_funding"
            if side * asset.basis_z[i] > 2.2:
                return False, "overheated_basis"
        if cfg.indirect_mode in ("spot_and_flow", "full_indirect"):
            # Агрессивный поток ордеров не должен сильно противоречить входу (аналог OBI)
            if side * asset.taker_imb[i] < -0.35:
                return False, "adverse_taker_flow"
            # Для трендовых лонгов желательно, чтобы спот не был «мёртвым» (если данные спота есть)
            sp = asset.spot_vol_share[i]
            if is_trend and np.isfinite(sp) and sp < 0.08:
                return False, "perp_only_squeeze"

    # 5. Временной фильтр (UTC-сессии)
    if cfg.utc_filter == "us_eu_active":
        hr = int(asset.hour_utc[i])
        if hr < 7 or hr > 21:
            return False, "dead_utc_hour"
    elif cfg.utc_filter == "weekdays_only":
        if int(asset.dow_utc[i]) >= 5:
            return False, "weekend_chop"

    return True, ""


def simulate_asset_strategy(
    asset: AssetData,
    spec: StrategySignalSpec,
    cfg: BacktestConfig,
    btc_bot_regime: np.ndarray,
    btc_v2_regime: np.ndarray,
    btc_macro_1d: np.ndarray,
    btc_d1_dir: np.ndarray,
    btc_vol_scalar: np.ndarray,
    start_ts: int = 0,
    end_ts: int = 10**18,
    collect_filter_stats: bool = False,
) -> tuple[list[TradeRecord], dict[str, int]]:
    """Прогоняет одну стратегию на одном активе в окне [start_ts, end_ts) и возвращает сделки + статистику отказов."""
    n = len(asset.c)
    if n < 100:
        return [], {}

    i_start = int(np.searchsorted(asset.ts, start_ts, side="left"))
    i_end = int(np.searchsorted(asset.ts, end_ts, side="left"))
    i_start = max(55, i_start)
    i_end = min(n - 2, i_end)
    if i_end <= i_start + 10:
        return [], {}

    sig_dir = spec.directions
    is_trend = spec.strategy_id in TREND_FAMILY
    # Комиссии на вход и выход (в долях, не в %)
    entry_fee = (cfg.perp_maker_bps if cfg.maker_first else cfg.perp_taker_bps) / 1e4
    entry_slip = (1.0 if cfg.maker_first else cfg.slippage_bps) / 1e4
    exit_fee = cfg.perp_taker_bps / 1e4
    exit_slip = cfg.slippage_bps / 1e4

    trades: list[TradeRecord] = []
    rejects: dict[str, int] = {}

    o, h, l, c = asset.o, asset.h, asset.l, asset.c
    atr = asset.atr14
    ts = asset.ts
    fev = asset.funding_event

    consec_losses = 0
    cooldown_until_i = -1
    i = i_start

    while i < i_end:
        side = int(sig_dir[i])
        if side == 0:
            i += 1
            continue

        if cfg.cooldown_losses > 0 and i < cooldown_until_i:
            if collect_filter_stats:
                rejects["cooldown"] = rejects.get("cooldown", 0) + 1
            i += 1
            continue

        a_now = float(atr[i])
        if a_now <= 0.0:
            i += 1
            continue

        ok, rej = _passes_filters(
            asset, i, side, spec.strategy_id, spec.take_atr_mult, cfg,
            btc_bot_regime, btc_v2_regime, btc_macro_1d, btc_d1_dir,
        )
        if not ok:
            if collect_filter_stats:
                rejects[rej] = rejects.get(rej, 0) + 1
            i += 1
            continue

        # Вход строго по открытию следующей свечи i + 1 (без lookahead)
        entry_i = i + 1
        entry_px = float(o[entry_i]) * (1.0 + side * entry_slip)
        if entry_px <= 0.0:
            i += 1
            continue

        stop_dist = a_now * spec.stop_atr_mult
        stop_px = entry_px - side * stop_dist
        if stop_px <= 0.0:
            i += 1
            continue
        take_px = entry_px + side * a_now * spec.take_atr_mult if spec.take_atr_mult > 0 else 0.0
        exit_limit_i = min(i_end, entry_i + spec.horizon_bars)

        # Состояние позиции
        rem_frac = 1.0
        realized_gross = 0.0
        realized_cost = entry_fee + entry_slip
        funding_acc = 0.0
        partial_done = False
        mfe_px = entry_px
        mae_px = entry_px
        exit_reason = "horizon"
        exit_px_final = float(c[entry_i])
        j = entry_i

        # Пороги трейлинга
        if cfg.trailing_mode == "bot_trail":
            be_mult, pt_mult, tr_act_mult, tr_dist_mult = 1.5, 2.5, 2.0, 2.5
        elif cfg.trailing_mode == "wide_trail":
            be_mult, pt_mult, tr_act_mult, tr_dist_mult = 2.0, 3.0, 2.5, 3.0
        else:
            be_mult, pt_mult, tr_act_mult, tr_dist_mult = 0.0, 0.0, 0.0, 0.0

        while j <= exit_limit_i:
            bj_h, bj_l, bj_c = float(h[j]), float(l[j]), float(c[j])
            # Обновляем MAE/MFE
            if side > 0:
                if bj_h > mfe_px:
                    mfe_px = bj_h
                if bj_l < mae_px:
                    mae_px = bj_l
            else:
                if bj_l < mfe_px:
                    mfe_px = bj_l
                if bj_h > mae_px:
                    mae_px = bj_h

            # 8h фандинг (если на этот час приходится расчёт фандинга)
            if cfg.include_funding and j > entry_i and fev[j] != 0.0:
                # Если rate > 0: лонги платят (-rate), шорты получают (+rate)
                funding_acc += -side * float(fev[j]) * rem_frac

            # 1) Проверка стопа (консервативно: если в одном баре задеты и SL и TP, сначала считаем SL)
            hit_sl = (bj_l <= stop_px) if side > 0 else (bj_h >= stop_px)
            if hit_sl:
                fill_px = stop_px * (1.0 - side * exit_slip)
                realized_gross += rem_frac * side * (fill_px / entry_px - 1.0)
                realized_cost += rem_frac * (exit_fee + exit_slip)
                exit_px_final = fill_px
                if partial_done:
                    exit_reason = "partial+trail"
                elif cfg.trailing_mode != "fixed" and side * (stop_px - entry_px) > 0:
                    exit_reason = "trailing_stop"
                else:
                    exit_reason = "stop"
                rem_frac = 0.0
                break

            # 2) Проверка Partial TP (50% на +2.5 ATR / +3.0 ATR для трендовых в режиме трейлинга)
            cur_atr = float(atr[j]) if atr[j] > 0 else a_now
            if cfg.trailing_mode != "fixed" and is_trend and not partial_done:
                pt_px = entry_px + side * pt_mult * cur_atr
                hit_pt = (bj_h >= pt_px) if side > 0 else (bj_l <= pt_px)
                if hit_pt:
                    realized_gross += 0.5 * side * (pt_px / entry_px - 1.0)
                    realized_cost += 0.5 * (exit_fee + 0.0001)
                    rem_frac = 0.5
                    partial_done = True
                    take_px = 0.0  # вторую половину ведём трейлингом

            # 3) Проверка полного TP
            if take_px > 0.0:
                hit_tp = (bj_h >= take_px) if side > 0 else (bj_l <= take_px)
                if hit_tp:
                    realized_gross += rem_frac * side * (take_px / entry_px - 1.0)
                    realized_cost += rem_frac * (exit_fee + 0.0001)
                    exit_px_final = take_px
                    exit_reason = "take_profit"
                    rem_frac = 0.0
                    break

            # 4) Обновление безубытка и Chandelier Trail ПОСЛЕ оценки бара (для следующего бара — без lookahead)
            if cfg.trailing_mode != "fixed" and cur_atr > 0.0:
                gain_c = side * (bj_c - entry_px)
                if gain_c >= be_mult * cur_atr:
                    be_px = entry_px * (1.0 + side * 0.0015)
                    if (side > 0 and be_px > stop_px) or (side < 0 and be_px < stop_px):
                        stop_px = be_px
                if is_trend and (partial_done or side * (mfe_px - entry_px) >= tr_act_mult * cur_atr):
                    trail_px = mfe_px - side * tr_dist_mult * cur_atr
                    if (side > 0 and trail_px > stop_px) or (side < 0 and trail_px < stop_px):
                        stop_px = trail_px

            # 5) Закрытие по горизонту
            if j == exit_limit_i:
                fill_px = bj_c * (1.0 - side * exit_slip)
                realized_gross += rem_frac * side * (fill_px / entry_px - 1.0)
                realized_cost += rem_frac * (exit_fee + exit_slip)
                exit_px_final = fill_px
                exit_reason = "partial+horizon" if partial_done else "horizon"
                rem_frac = 0.0
                break

            j += 1

        net_ret = realized_gross - realized_cost + funding_acc
        # R-кратность относительно исходного стопа (stop_dist / entry_px)
        risk_frac = max(1e-5, stop_dist / entry_px)
        r_mult = net_ret / risk_frac

        mae_pct = side * (mae_px - entry_px) / entry_px * 100.0
        mfe_pct = side * (mfe_px - entry_px) / entry_px * 100.0
        vscale = float(btc_vol_scalar[i]) if cfg.vol_targeting else 1.0

        trades.append(TradeRecord(
            symbol=asset.symbol,
            strategy_id=spec.strategy_id,
            side=side,
            entry_ts=int(ts[entry_i]),
            exit_ts=int(ts[min(j, n - 1)]),
            entry_px=entry_px,
            exit_px=exit_px_final,
            bars_held=max(1, j - entry_i + 1),
            gross_ret_pct=realized_gross * 100.0,
            cost_pct=realized_cost * 100.0,
            funding_pct=funding_acc * 100.0,
            net_ret_pct=net_ret * 100.0,
            r_multiple=r_mult,
            vol_scale=vscale,
            mae_pct=mae_pct,
            mfe_pct=mfe_pct,
            exit_reason=exit_reason,
            bot_regime=int(btc_bot_regime[i]),
            v2_regime=int(asset.v2_regime[i]),
            macro_1d=int(btc_macro_1d[i]),
            hour_utc=int(asset.hour_utc[i]),
            dow_utc=int(asset.dow_utc[i]),
            year_utc=int(asset.year_utc[i]),
            funding_rate=float(asset.funding_rate[i]),
            basis_bps=float(asset.basis_bps[i]),
            spot_vol_share=float(asset.spot_vol_share[i]) if np.isfinite(asset.spot_vol_share[i]) else -1.0,
            taker_imb=float(asset.taker_imb[i]),
        ))

        if net_ret < 0.0:
            consec_losses += 1
            if cfg.cooldown_losses > 0 and consec_losses >= cfg.cooldown_losses:
                cooldown_until_i = j + cfg.cooldown_bars
                consec_losses = 0
        else:
            consec_losses = 0

        # Следующий сигнал ищем после закрытия текущей позиции
        i = j + 1

    return trades, rejects


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def deflated_sharpe_ratio(returns: np.ndarray, n_trials: int = 1) -> float:
    """Deflated Sharpe Ratio (Bailey & Lopez de Prado) — поправка на множественное тестирование."""
    n = len(returns)
    if n < 10:
        return 0.0
    sd = float(np.std(returns, ddof=1))
    if sd <= 1e-12:
        return 0.0
    sr = float(np.mean(returns)) / sd
    z = (returns - np.mean(returns)) / sd
    skew = float(np.mean(z ** 3))
    kurt = float(np.mean(z ** 4))
    sr_star = math.sqrt(max(0.0, 2.0 * math.log(max(1, n_trials)))) * math.sqrt(1.0 / max(1, n - 1)) if n_trials > 1 else 0.0
    denom_sq = max(1e-6, 1.0 - skew * sr + ((kurt - 1.0) / 4.0) * (sr ** 2))
    stat = (sr - sr_star) * math.sqrt(n - 1) / math.sqrt(denom_sq)
    return float(_norm_cdf(stat))


def compute_metrics(
    trades: list[TradeRecord],
    *,
    risk_per_trade_pct: float = 1.0,
    n_trials: int = 1,
    years_span: float = 1.0,
) -> dict:
    """Считает полный набор торговых и риск-метрик по списку сделок (в R-риск модели 1% на стоп)."""
    if not trades:
        return {
            "n": 0, "win_rate": 0.0, "net_ret_pct": 0.0, "cagr_pct": 0.0,
            "max_dd_pct": 0.0, "calmar": 0.0, "pf": 0.0, "sharpe": 0.0,
            "dsr": 0.0, "avg_r": 0.0, "avg_net_pct": 0.0, "avg_cost_pct": 0.0,
            "avg_funding_pct": 0.0, "avg_bars": 0.0, "ret_per_bar_bps": 0.0,
            "med_mae_pct": 0.0, "med_mfe_pct": 0.0, "max_loss_streak": 0,
            "max_dd_trades": 0, "top1_share": 0.0,
        }

    # Сортируем по времени закрытия для честной кривой капитала
    ordered = sorted(trades, key=lambda t: t.exit_ts)
    # Доходность на капитал в каждой сделке: risk_per_trade_pct * vol_scale * r_multiple (ограничиваем макс плечом 20% номинала)
    eq_rets = np.empty(len(ordered), dtype=np.float64)
    r_arr = np.empty(len(ordered), dtype=np.float64)
    net_arr = np.empty(len(ordered), dtype=np.float64)
    for k, tr in enumerate(ordered):
        # В реальном боте notional <= 20% equity, risk = 1% equity * vol_scale
        # Ограничиваем max impact на сделку: если стоп очень узкий (<5%), cap = 20% * net_ret_pct
        eq_r = (risk_per_trade_pct / 100.0) * tr.vol_scale * tr.r_multiple
        cap_r = 0.20 * tr.vol_scale * (tr.net_ret_pct / 100.0)
        # Берём меньшую по модулю величину (точно как min(caps) в bot/risk.py!)
        eq_rets[k] = cap_r if abs(cap_r) < abs(eq_r) else eq_r
        r_arr[k] = tr.r_multiple
        net_arr[k] = tr.net_ret_pct

    eq = 1.0
    peak = 1.0
    max_dd = 0.0
    dd_len = 0
    max_dd_len = 0
    loss_streak = 0
    max_loss_streak = 0
    for r in eq_rets:
        eq *= max(0.05, 1.0 + r)
        if eq >= peak:
            peak = eq
            dd_len = 0
        else:
            dd_len += 1
            if dd_len > max_dd_len:
                max_dd_len = dd_len
            dd = (peak - eq) / peak * 100.0
            if dd > max_dd:
                max_dd = dd
        if r < 0:
            loss_streak += 1
            if loss_streak > max_loss_streak:
                max_loss_streak = loss_streak
        else:
            loss_streak = 0

    total_ret_pct = (eq - 1.0) * 100.0
    yrs = max(0.15, years_span)
    cagr = ((eq ** (1.0 / yrs)) - 1.0) * 100.0 if eq > 0 else -100.0
    calmar = cagr / max(0.5, max_dd)

    wins = eq_rets[eq_rets > 0]
    losses = eq_rets[eq_rets < 0]
    win_rate = float(len(wins) / len(eq_rets) * 100.0)
    gross_win = float(np.sum(wins)) if len(wins) else 0.0
    gross_loss = float(np.abs(np.sum(losses))) if len(losses) else 0.0
    pf = gross_win / gross_loss if gross_loss > 1e-12 else (9.99 if gross_win > 0 else 0.0)

    sd = float(np.std(eq_rets, ddof=1)) if len(eq_rets) > 1 else 0.0
    trades_per_year = len(eq_rets) / yrs
    sharpe = (float(np.mean(eq_rets)) / sd) * math.sqrt(max(1.0, trades_per_year)) if sd > 1e-12 else 0.0
    dsr = deflated_sharpe_ratio(eq_rets, n_trials=n_trials)

    total_pos_profit = float(np.sum(eq_rets))
    top1_share = (float(np.max(eq_rets)) / total_pos_profit) if total_pos_profit > 1e-9 else 0.0

    bars = np.array([t.bars_held for t in ordered], dtype=np.float64)
    avg_bars = float(np.mean(bars))
    ret_per_bar_bps = float(np.mean(net_arr) / max(1.0, avg_bars) * 100.0)

    return {
        "n": len(ordered),
        "win_rate": round(win_rate, 1),
        "net_ret_pct": round(total_ret_pct, 2),
        "cagr_pct": round(cagr, 2),
        "max_dd_pct": round(max_dd, 2),
        "calmar": round(calmar, 2),
        "pf": round(min(9.99, pf), 2),
        "sharpe": round(sharpe, 2),
        "dsr": round(dsr, 3),
        "avg_r": round(float(np.mean(r_arr)), 3),
        "avg_net_pct": round(float(np.mean(net_arr)), 3),
        "avg_cost_pct": round(float(np.mean([t.cost_pct for t in ordered])), 3),
        "avg_funding_pct": round(float(np.mean([t.funding_pct for t in ordered])), 3),
        "avg_bars": round(avg_bars, 1),
        "ret_per_bar_bps": round(ret_per_bar_bps, 2),
        "med_mae_pct": round(float(np.median([t.mae_pct for t in ordered])), 2),
        "med_mfe_pct": round(float(np.median([t.mfe_pct for t in ordered])), 2),
        "max_loss_streak": int(max_loss_streak),
        "max_dd_trades": int(max_dd_len),
        "top1_share": round(top1_share, 2),
    }


def simulate_concurrent_portfolio(
    trades: list[TradeRecord],
    *,
    max_positions: int = 5,
    max_same_dir: int = 4,
    risk_per_trade_pct: float = 1.0,
    daily_loss_limit_pct: float = 3.0,
    cooldown_losses: int = 3,
    cooldown_hours: int = 4,
    years_span: float = 1.0,
) -> dict:
    """Портфельная симуляция с одновременным лимитом позиций, защитой от синхронного залипания и дневным стопом."""
    if not trades:
        return {"accepted": 0, "skipped_cap": 0, "max_concurrent_stops_24h": 0, **compute_metrics([])}

    ordered = sorted(trades, key=lambda t: (t.entry_ts, t.symbol))
    active: list[TradeRecord] = []
    accepted: list[TradeRecord] = []
    skipped_cap = 0
    skipped_cooldown = 0

    consec_losses = 0
    cooldown_until_ts = 0
    stop_timestamps: list[int] = []

    for tr in ordered:
        # Освобождаем уже закрытые к моменту entry_ts позиции
        still_open: list[TradeRecord] = []
        closed_now: list[TradeRecord] = []
        for p in active:
            if p.exit_ts <= tr.entry_ts:
                closed_now.append(p)
            else:
                still_open.append(p)
        active = still_open
        for cp in sorted(closed_now, key=lambda x: x.exit_ts):
            if cp.net_ret_pct < 0:
                consec_losses += 1
                if cp.exit_reason == "stop":
                    stop_timestamps.append(cp.exit_ts)
                if cooldown_losses > 0 and consec_losses >= cooldown_losses:
                    cooldown_until_ts = max(cooldown_until_ts, cp.exit_ts + cooldown_hours * 3_600_000)
                    consec_losses = 0
            else:
                consec_losses = 0

        if tr.entry_ts < cooldown_until_ts:
            skipped_cooldown += 1
            continue
        if len(active) >= max_positions:
            skipped_cap += 1
            continue
        if any(p.symbol == tr.symbol for p in active):
            skipped_cap += 1
            continue
        same_dir = sum(1 for p in active if p.side == tr.side)
        if same_dir >= max_same_dir:
            skipped_cap += 1
            continue

        active.append(tr)
        accepted.append(tr)

    for cp in active:
        if cp.net_ret_pct < 0 and cp.exit_reason == "stop":
            stop_timestamps.append(cp.exit_ts)

    # Синхронность стопов: макс. число стопов в скользящем 24-часовом окне
    stop_timestamps.sort()
    max_sync_stops = 0
    left = 0
    for right, t in enumerate(stop_timestamps):
        while t - stop_timestamps[left] > 86_400_000:
            left += 1
        max_sync_stops = max(max_sync_stops, right - left + 1)

    m = compute_metrics(accepted, risk_per_trade_pct=risk_per_trade_pct, years_span=years_span)
    m["accepted"] = len(accepted)
    m["skipped_cap"] = skipped_cap
    m["skipped_cooldown"] = skipped_cooldown
    m["max_concurrent_stops_24h"] = max_sync_stops
    return m
