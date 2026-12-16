"""Конфигурация: config.yaml + переменные окружения (.env). Режим только paper."""
from __future__ import annotations

import os
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator


class CapitalCfg(BaseModel):
    initial_usdt: float = Field(10000.0, gt=0)


class ExchangeCfg(BaseModel):
    candidates: list[str] = ["bybit", "okx", "binance", "kucoin", "gate", "kraken"]
    primary: str = "auto"
    timeout_s: float = 15.0
    probe_symbol: str = "BTC/USDT"
    use_websocket: bool = False
    min_backups: int = 1


class UniverseCfg(BaseModel):
    quote: str = "USDT"
    size: int = Field(12, ge=1)
    min_quote_volume_usd: float = 20e6
    max_spread_bps: float = 8.0
    min_depth_usd: float = 50_000.0
    min_history_days: int = 90
    refresh_minutes: int = 60
    exclude_symbols: list[str] = []
    wash_volume_ratio: float = 0.35


class InstrumentsCfg(BaseModel):
    spot: bool = True
    perp: bool = True
    max_leverage: float = Field(2.0, ge=1.0, le=5.0)


class ExecutionCfg(BaseModel):
    taker_fee_bps: float = 10.0
    maker_fee_bps: float = 4.0
    perp_taker_fee_bps: float = 5.0
    perp_maker_fee_bps: float = 2.0
    latency_ms: int = 300
    max_slippage_bps: float = 30.0
    max_participation: float = 0.25
    min_fill_ratio: float = 0.5
    min_notional_usd: float = 10.0


class RiskCfg(BaseModel):
    risk_per_trade_pct: float = 1.0
    max_position_pct: float = 25.0
    max_positions: int = 4
    max_same_dir_positions: int = 2
    max_gross_exposure_pct: float = 100.0
    max_cluster_positions: int = 2
    max_cluster_exposure_pct: float = 35.0
    corr_threshold: float = 0.8
    daily_loss_limit_pct: float = 4.0
    weekly_loss_limit_pct: float = 9.0
    max_drawdown_pct: float = 20.0
    cb_dd_24h_pct: float = 3.5
    cb_stops_24h: int = 4
    cb_pause_hours: float = 12.0
    cooldown_losses: int = 3
    cooldown_minutes: int = 240
    max_data_age_sec: float = 180.0
    max_spread_bps: float = 15.0
    max_gap_pct: float = 8.0
    max_divergence_bps: float = 80.0
    max_funding_rate_abs: float = 0.0005
    default_stop_atr_mult: float = 2.0
    blackout_minutes: int = 30
    blackout_windows: list[list[float]] = []


class StrategiesCfg(BaseModel):
    enabled: list[str] = [
        "vol_squeeze_breakout",
        "cross_sectional_momentum",
        "flat",
        "random_benchmark",
    ]
    allocations: dict[str, float] = {}
    ema_fast: int = 20
    ema_slow: int = 50
    timeframe: str = "1h"
    random_prob: float = 0.03
    random_seed: int = 42
    exploration_floor: float = 0.10
    rebalance_days: float = 3.0


class FeaturesCfg(BaseModel):
    """Переключатели всех торговых и аналитических технологий (управляются также из веб-панели)."""
    # Этап A — качество сигналов, сопровождение и исполнение
    regime_gating: bool = True
    v2_regime_matrix: bool = True
    mtf_filter: bool = True
    trailing_stop: bool = True
    fee_edge_filter: bool = True
    obi_filter: bool = True
    indirect_filters: bool = True
    maker_first: bool = True
    closed_loop_learning: bool = True
    # Этап B — некоррелированные крипто-факторы, циклы и портфельный риск
    funding_alpha: bool = False
    cross_sectional_momentum: bool = True
    vol_targeting: bool = True
    meso_cycles: bool = True
    storm_mode: bool = True
    # Этап C — лёгкий ML (Meta-Labeling; выкл. по умолчанию в v3.2.0: на 7-летнем WF режет OOS Sharpe 1.47 -> 0.32)
    meta_labeling: bool = False
    # Внешние контуры
    ai_review: bool = False
    copytrading: bool = True
    # Пороговые параметры технологий
    min_edge_to_cost: float = 3.0
    obi_veto_threshold: float = 0.65
    indirect_obi_veto: float = 0.45
    indirect_basis_max_bps: float = 25.0
    target_annual_vol: float = 0.35
    storm_btc_drop_12h_pct: float = 5.0
    storm_btc_max_drop_72h_pct: float = 20.0
    storm_risk_scale: float = 0.75
    storm_pause_longs: bool = True
    storm_pause_shorts: bool = True
    xsec_block_long_btc_drop_72h_pct: float = 6.0
    vs_short_stress_mult: float = 0.50
    meta_label_min_trades: int = 40

    def toggle_dict(self) -> dict[str, bool]:
        return {
            k: bool(getattr(self, k))
            for k in (
                "regime_gating", "v2_regime_matrix", "mtf_filter", "trailing_stop",
                "fee_edge_filter", "obi_filter", "indirect_filters", "maker_first",
                "closed_loop_learning", "funding_alpha", "cross_sectional_momentum",
                "vol_targeting", "meso_cycles", "storm_mode", "meta_labeling", "ai_review", "copytrading",
            )
        }


class AiCfg(BaseModel):
    enabled: bool = True
    cache_ttl_sec: int = 900


class CopyTradingCfg(BaseModel):
    enabled: bool = True
    provider: str = "hyperliquid"
    refresh_hours: int = 24
    tracked_max: int = 25
    min_consensus: int = 3
    consensus_window_min: int = 240
    signal_cooldown_hours: float = 12.0
    copy_delay_min: int = 3
    min_decisive: int = 15
    min_score: float = 0.5


class VerdictCfg(BaseModel):
    min_weeks: float = 6.0
    min_trades: int = 100
    min_sharpe: float = 1.0
    max_drawdown_pct: float = 12.0
    min_profit_factor: float = 1.3


class StorageCfg(BaseModel):
    db_path: str = "data/bot.db"
    log_dir: str = "logs"
    report_dir: str = "reports"
    heartbeat_file: str = "data/heartbeat.json"


class MonitoringCfg(BaseModel):
    heartbeat_sec: int = 30
    snapshot_minutes: int = 15
    loop_interval_sec: float = 30.0
    health_max_age_sec: int = 180
    log_level: str = "INFO"


class Settings(BaseModel):
    mode: str = "paper"
    capital: CapitalCfg = CapitalCfg()
    exchange: ExchangeCfg = ExchangeCfg()
    universe: UniverseCfg = UniverseCfg()
    timeframes: list[str] = ["15m", "1h", "4h", "1d"]
    instruments: InstrumentsCfg = InstrumentsCfg()
    execution: ExecutionCfg = ExecutionCfg()
    risk: RiskCfg = RiskCfg()
    strategies: StrategiesCfg = StrategiesCfg()
    features: FeaturesCfg = FeaturesCfg()
    ai: AiCfg = AiCfg()
    copytrading: CopyTradingCfg = CopyTradingCfg()
    verdict: VerdictCfg = VerdictCfg()
    storage: StorageCfg = StorageCfg()
    monitoring: MonitoringCfg = MonitoringCfg()

    @field_validator("mode")
    @classmethod
    def _paper_only(cls, v: str) -> str:
        if v != "paper":
            raise ValueError("поддерживается только mode: paper (реальная торговля в проекте отключена)")
        return v

    @model_validator(mode="after")
    def _checks(self):
        if self.strategies.timeframe not in self.timeframes:
            raise ValueError("timeframe стратегий должен быть в списке timeframes")
        if self.risk.max_drawdown_pct <= self.risk.weekly_loss_limit_pct:
            raise ValueError("max_drawdown_pct должен быть больше weekly_loss_limit_pct")
        return self


def load_dotenv(path: str | Path = ".env") -> None:
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip("\"'"))


def load_config(path: str | Path = "config.yaml", env_file: str | Path = ".env") -> Settings:
    load_dotenv(env_file)
    p = Path(path)
    data = yaml.safe_load(p.read_text(encoding="utf-8")) if p.exists() else {}
    return Settings(**(data or {}))
