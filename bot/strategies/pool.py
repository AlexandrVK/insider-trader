"""Пул стратегий: EMA, MACD, Donchian, RSI, Bollinger, Momentum, Flat, Random."""
from __future__ import annotations

from typing import Optional, Sequence

from ..config import StrategiesCfg
from ..market.indicators import (
    bb_width_series,
    bollinger,
    candle_flow_imbalance,
    closes,
    detect_regime,
    detect_v2_regime,
    donchian,
    macd,
    percentile_rank_last,
    rsi,
)
from ..models import Candle, Signal
from .base import Strategy
from .baseline import EmaTrendStrategy, RandomEntryStrategy


class MacdTrendStrategy(Strategy):
    id, version, n_params = "macd_trend", "1.0", 3

    def __init__(self, fast: int = 12, slow: int = 26, signal: int = 9, timeframe: str = "1h"):
        self.fast, self.slow, self.signal, self.timeframe = fast, slow, signal, timeframe
        self.min_candles = slow + signal + 15

    def generate(self, symbol: str, candles: Sequence[Candle], now: float) -> Optional[Signal]:
        if len(candles) < self.min_candles:
            return None
        line, _, hist = macd(closes(candles), self.fast, self.slow, self.signal)
        up, dn = hist[-2] <= 0 and hist[-1] > 0, hist[-2] >= 0 and hist[-1] < 0
        if not (up or dn):
            return None
        return Signal(
            strategy_id=self.id, strategy_version=self.version, symbol=symbol,
            direction="long" if up else "short", confidence=0.55, timeframe=self.timeframe,
            horizon_min=36 * 60, stop_atr_mult=2.2, take_atr_mult=3.8, ts=now,
            regime=detect_regime(candles),
            thesis=f"MACD({self.fast},{self.slow},{self.signal}) пересечение {'вверх' if up else 'вниз'}",
            evidence=[f"hist={hist[-1]:.5f}", f"line={line[-1]:.5f}"],
            invalidation="обратное пересечение MACD / ATR-стоп",
        )


class DonchianBreakoutStrategy(Strategy):
    id, version, n_params = "donchian_breakout", "1.0", 1

    def __init__(self, period: int = 20, timeframe: str = "1h"):
        self.period, self.timeframe = period, timeframe
        self.min_candles = period + 10

    def generate(self, symbol: str, candles: Sequence[Candle], now: float) -> Optional[Signal]:
        if len(candles) < self.min_candles:
            return None
        lo, hi = donchian(candles, self.period)
        last = candles[-1].c
        d = "long" if last > hi > 0 else ("short" if last < lo and lo > 0 else None)
        if not d:
            return None
        return Signal(
            strategy_id=self.id, strategy_version=self.version, symbol=symbol, direction=d, confidence=0.58,
            timeframe=self.timeframe, horizon_min=48 * 60, stop_atr_mult=2.5, take_atr_mult=4.5, ts=now,
            regime=detect_regime(candles),
            thesis=f"Пробой канала Дончиана({self.period}) {'вверх' if d == 'long' else 'вниз'}",
            evidence=[f"close={last:.4f}", f"hi={hi:.4f}", f"lo={lo:.4f}"],
            invalidation="возврат внутрь канала / ATR-стоп",
        )


class RsiMeanReversionStrategy(Strategy):
    id, version, n_params = "rsi_mean_rev", "1.0", 3

    def __init__(self, period: int = 14, oversold: float = 30.0, overbought: float = 70.0, timeframe: str = "1h"):
        self.period, self.oversold, self.overbought, self.timeframe = period, oversold, overbought, timeframe
        self.min_candles = period + 20

    def generate(self, symbol: str, candles: Sequence[Candle], now: float) -> Optional[Signal]:
        if len(candles) < self.min_candles:
            return None
        regime = detect_regime(candles)
        if regime == "panic":
            return None
        r = rsi(closes(candles), self.period)
        d = "long" if r[-2] < self.oversold <= r[-1] else ("short" if r[-2] > self.overbought >= r[-1] else None)
        if not d:
            return None
        return Signal(
            strategy_id=self.id, strategy_version=self.version, symbol=symbol, direction=d, confidence=0.52,
            timeframe=self.timeframe, horizon_min=24 * 60, stop_atr_mult=1.8, take_atr_mult=2.5, ts=now,
            regime=regime, thesis=f"Возврат RSI({self.period}) из экстремума",
            evidence=[f"rsi_prev={r[-2]:.1f}", f"rsi_now={r[-1]:.1f}"], invalidation="ATR-стоп",
        )


class BollingerMeanReversionStrategy(Strategy):
    id, version, n_params = "bb_mean_rev", "1.0", 2

    def __init__(self, period: int = 20, k: float = 2.0, timeframe: str = "1h"):
        self.period, self.k, self.timeframe = period, k, timeframe
        self.min_candles = period + 15

    def generate(self, symbol: str, candles: Sequence[Candle], now: float) -> Optional[Signal]:
        if len(candles) < self.min_candles:
            return None
        regime = detect_regime(candles)
        if regime == "panic":
            return None
        c = closes(candles)
        lo, mid, hi = bollinger(c, self.period, self.k)
        d = "long" if c[-2] < lo[-2] and c[-1] >= lo[-1] else ("short" if c[-2] > hi[-2] and c[-1] <= hi[-1] else None)
        if not d:
            return None
        return Signal(
            strategy_id=self.id, strategy_version=self.version, symbol=symbol, direction=d, confidence=0.53,
            timeframe=self.timeframe, horizon_min=24 * 60, stop_atr_mult=1.8, take_atr_mult=2.4, ts=now,
            regime=regime, thesis=f"Возврат внутрь Bollinger({self.period},{self.k})",
            evidence=[f"close={c[-1]:.4f}", f"mid={mid[-1]:.4f}"], invalidation="ATR-стоп",
        )


class MomentumStrategy(Strategy):
    id, version, n_params = "momentum", "1.0", 2

    def __init__(self, lookback: int = 24, threshold_pct: float = 2.5, timeframe: str = "1h"):
        self.lookback, self.threshold_pct, self.timeframe = lookback, threshold_pct, timeframe
        self.min_candles = lookback + 10

    def generate(self, symbol: str, candles: Sequence[Candle], now: float) -> Optional[Signal]:
        if len(candles) < self.min_candles:
            return None
        c = closes(candles)
        ret = (c[-1] / c[-1 - self.lookback] - 1.0) * 100.0
        prev = (c[-2] / c[-2 - self.lookback] - 1.0) * 100.0
        d = "long" if prev < self.threshold_pct <= ret else ("short" if prev > -self.threshold_pct >= ret else None)
        if not d:
            return None
        return Signal(
            strategy_id=self.id, strategy_version=self.version, symbol=symbol, direction=d, confidence=0.56,
            timeframe=self.timeframe, horizon_min=36 * 60, stop_atr_mult=2.2, take_atr_mult=3.5, ts=now,
            regime=detect_regime(candles), thesis=f"Импульс за {self.lookback} свечей: {ret:+.2f}%",
            evidence=[f"ret={ret:+.2f}%"], invalidation="ATR-стоп",
        )


class FlatStrategy(Strategy):
    id, version, n_params = "flat", "1.0", 0

    def __init__(self, timeframe: str = "1h"):
        self.timeframe = timeframe
        self.min_candles = 1

    def generate(self, symbol: str, candles: Sequence[Candle], now: float) -> Optional[Signal]:
        return None


class CrossSectionalMomentumStrategy(Strategy):
    """Этап B: кросс-секционный моментум к BTC (ранжирование всех пар универсума в движке)."""
    id, version, n_params = "cross_sectional_momentum", "1.0", 2

    def __init__(self, timeframe: str = "1h"):
        self.timeframe = timeframe
        self.min_candles = 30

    def generate(self, symbol: str, candles: Sequence[Candle], now: float) -> Optional[Signal]:
        # Сигналы генерируются кросс-секционно по всему универсуму в TradingEngine._run_cross_sectional()
        return None


class FundingCarryStrategy(Strategy):
    """Этап B: деривативная альфа — сбор высокого фандинга / контр-перегрев перпов."""
    id, version, n_params = "funding_carry", "1.0", 2

    def __init__(self, timeframe: str = "1h"):
        self.timeframe = timeframe
        self.min_candles = 30

    def generate(self, symbol: str, candles: Sequence[Candle], now: float) -> Optional[Signal]:
        # Сигналы генерируются по ставкам фандинга перпов в TradingEngine._run_funding_carry()
        return None


class VolSqueezeBreakoutStrategy(Strategy):
    """v3.0 Ядро №1: выход из сжатия волатильности (BB Width < 30 перцентиля за 30д) + подтверждение потока."""
    id, version, n_params = "vol_squeeze_breakout", "1.0", 3

    def __init__(self, bb_period: int = 20, bb_k: float = 2.0, squeeze_pct: float = 30.0, flow_min: float = 0.08, timeframe: str = "1h"):
        self.bb_period = bb_period
        self.bb_k = bb_k
        self.squeeze_pct = squeeze_pct
        self.flow_min = flow_min
        self.timeframe = timeframe
        self.min_candles = 80

    def generate(self, symbol: str, candles: Sequence[Candle], now: float) -> Optional[Signal]:
        if len(candles) < self.min_candles:
            return None
        c = closes(candles)
        lo, mid, hi = bollinger(c, self.bb_period, self.bb_k)
        if not (hi[-1] > 0 and lo[-1] > 0):
            return None
        bbw = bb_width_series(c, self.bb_period, self.bb_k)
        # Проверяем, было ли сжатие BB Width (< 30-го перцентиля за окно до 30д) на одном из 3 предыдущих баров
        was_squeezed = False
        min_rank = 100.0
        for shift in (1, 2, 3):
            sub = bbw[self.bb_period:len(bbw) - shift]
            if len(sub) >= 30:
                rk = percentile_rank_last(sub, 720)
                min_rank = min(min_rank, rk)
                if rk < self.squeeze_pct:
                    was_squeezed = True
        if not was_squeezed:
            return None

        flow = candle_flow_imbalance(candles[-1])
        d = None
        if c[-1] > hi[-1] and flow >= self.flow_min:
            d = "long"
        elif c[-1] < lo[-1] and flow <= -self.flow_min:
            d = "short"
        if not d:
            return None

        v2_reg = detect_v2_regime(candles)
        return Signal(
            strategy_id=self.id,
            strategy_version=self.version,
            symbol=symbol,
            direction=d,
            confidence=0.62,
            timeframe=self.timeframe,
            horizon_min=72 * 60,
            stop_atr_mult=2.2,
            take_atr_mult=4.8,
            ts=now,
            regime=v2_reg,
            thesis=f"Пробой сжатия волатильности BB({self.bb_period},{self.bb_k}) {'вверх' if d == 'long' else 'вниз'} (rank={min_rank:.0f}%, flow={flow:+.2f})",
            evidence=[f"bb_rank={min_rank:.1f}%", f"flow={flow:+.2f}", f"close={c[-1]:.4f}", f"v2_reg={v2_reg}"],
            invalidation="возврат внутрь канала / ATR-стоп",
        )


TREND_STRATEGIES = {
    "vol_squeeze_breakout", "cross_sectional_momentum", "cascade_ignition",
    "ema_trend", "macd_trend", "donchian_breakout", "momentum",
}
MEAN_REV_STRATEGIES = {"rsi_mean_rev", "bb_mean_rev"}


def build_strategies(cfg: StrategiesCfg) -> list[Strategy]:
    tf = cfg.timeframe
    reg = {
        "vol_squeeze_breakout": lambda: VolSqueezeBreakoutStrategy(20, 2.0, 30.0, 0.08, tf),
        "cross_sectional_momentum": lambda: CrossSectionalMomentumStrategy(tf),
        "flat": lambda: FlatStrategy(tf),
        "random_benchmark": lambda: RandomEntryStrategy(cfg.random_prob, cfg.random_seed, tf),
        # Легаси-стратегии оставлены в реестре для обратной совместимости тестов (отключены в config.yaml)
        "ema_trend": lambda: EmaTrendStrategy(cfg.ema_fast, cfg.ema_slow, tf),
        "macd_trend": lambda: MacdTrendStrategy(12, 26, 9, tf),
        "donchian_breakout": lambda: DonchianBreakoutStrategy(20, tf),
        "rsi_mean_rev": lambda: RsiMeanReversionStrategy(14, 30.0, 70.0, tf),
        "bb_mean_rev": lambda: BollingerMeanReversionStrategy(20, 2.0, tf),
        "momentum": lambda: MomentumStrategy(24, 2.5, tf),
        "funding_carry": lambda: FundingCarryStrategy(tf),
    }
    return [reg[name]() for name in cfg.enabled if name in reg]
