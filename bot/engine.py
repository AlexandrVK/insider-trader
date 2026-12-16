"""Торговый движок (paper): единый сбор рыночных данных + параллельная арена виртуальных счетов."""
from __future__ import annotations

import asyncio
import json
import logging
import math
import time
import uuid
from typing import Callable, Optional

import numpy as np

from .accounts import (
    DEFAULT_ACCOUNT_ID,
    build_features_cfg,
    ensure_default_accounts,
    normalize_weights,
)
from .analysis.ai import AIAnalystSuite, AnalystSignal, LLMProvider
from .config import FeaturesCfg, Settings
from .copytrading.hyperliquid import HyperliquidCopySource
from .data.news import RSS_FEEDS, fetch_fear_and_greed, fetch_fred_series, fetch_rss
from .data.onchain import fetch_btc_mempool_fees, fetch_defillama_tvl
from .db import Database
from .exchange.adapter import ExchangeAdapter, Unavailable
from .execution.base import Executor, OrderRequest
from .execution.paper import PaperExecutor
from .journal import Journal
from .market.data import TF_SEC, MarketData
from .market.indicators import (
    atr,
    candle_flow_imbalance,
    closes,
    detect_macro_1d,
    detect_pump_shock,
    detect_regime,
    detect_storm_shock,
    detect_v2_regime,
    detect_vol_compression_cycle,
    donchian,
    ema,
    log_returns,
    rsi,
)
from .market.universe import UniverseResult, select_universe
from .ml.meta_labeler import MetaLabeler, extract_features
from .models import MarketContext, OrderBook, Signal
from .notify.telegram import TelegramNotifier
from .portfolio import Portfolio, Position
from .risk import RiskEngine
from .signals.aggregator import SignalAggregator
from .sources.registry import SourceRegistry
from .strategies.meta_selector import MetaSelector
from .strategies.pool import MEAN_REV_STRATEGIES, TREND_STRATEGIES, build_strategies

log = logging.getLogger("bot.engine")


class VirtualAccount:
    """Изолированный виртуальный счёт (портфель, риск-движок, настройки модулей и весов стратегий)."""

    def __init__(
        self,
        row: dict,
        cfg: Settings,
        db: Database,
        strategies: list,
        clock: Callable[[], float],
    ):
        self.id: str = str(row["id"])
        self.name: str = str(row["name"])
        self.description: str = str(row.get("description") or "")
        self.enabled: bool = bool(row.get("enabled", 1))
        self.sort_order: int = int(row.get("sort_order", 0))
        self.created_ts: float = float(row.get("created_ts") or 0.0)
        self.weight_mode: str = str(row.get("weight_mode") or "meta")
        if self.weight_mode not in ("meta", "fixed"):
            self.weight_mode = "meta"
        self.cfg = cfg
        self.db = db
        self.clock = clock
        self.strategy_ids = [s.id for s in strategies]

        saved_feats = self._parse_json(row.get("features_json"))
        self.features: FeaturesCfg = build_features_cfg(cfg.features, saved_feats)

        saved_weights = self._parse_json(row.get("weights_json"))
        self.fixed_weights: dict[str, float] = (
            normalize_weights(saved_weights, self.strategy_ids)
            if saved_weights
            else {sid: round(1.0 / len(self.strategy_ids), 4) for sid in self.strategy_ids}
        )

        self.meta = MetaSelector(
            db,
            self.strategy_ids,
            n_params_map={s.id: getattr(s, "n_params", 2) for s in strategies},
            exploration_floor=cfg.strategies.exploration_floor,
            rebalance_days=cfg.strategies.rebalance_days,
            clock=clock,
            account_id=self.id,
        )

        if self.weight_mode == "fixed":
            alloc = dict(self.fixed_weights)
        elif self.id == DEFAULT_ACCOUNT_ID and cfg.strategies.allocations:
            alloc = dict(cfg.strategies.allocations)
        else:
            alloc = dict(self.meta.weights)

        self.pf = Portfolio(db, cfg.capital.initial_usdt, alloc, clock, account_id=self.id)
        self.journal = Journal(db, clock, account_id=self.id)
        self.risk = RiskEngine(cfg, self.pf, self.journal, clock, features=self.features)
        self.aggregator = SignalAggregator()
        self.aggregator.calibrator.load_from_db(db, key=self._cal_key())
        self.meta_labeler = MetaLabeler(min_trades=self.features.meta_label_min_trades)
        self.meta_labeler.fit_from_db(db, account_id=self.id)

        snap_row = db.one("SELECT MAX(ts) AS ts FROM snapshots WHERE account_id=?", (self.id,))
        self._last_snapshot: float = float(snap_row["ts"]) if (snap_row and snap_row["ts"] is not None) else 0.0
        self._halt_notified: bool = False
        self.stats = {"signals": 0, "rejected": 0, "opened": 0, "closed": 0}
        self.reconcile()

    @staticmethod
    def _parse_json(raw: Optional[str]) -> dict:
        if not raw:
            return {}
        try:
            data = json.loads(raw)
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _cal_key(self) -> str:
        return "calibrator_bins" if self.id == DEFAULT_ACCOUNT_ID else f"acct:{self.id}:calibrator_bins"

    def feature_enabled(self, name: str) -> bool:
        return bool(getattr(self.features, name, False))

    def features_state(self) -> dict[str, bool]:
        return self.features.toggle_dict()

    def set_feature(self, name: str, enabled: bool) -> dict[str, bool]:
        valid = self.features.toggle_dict()
        if name not in valid:
            raise ValueError(f"неизвестная технология: {name}")
        setattr(self.features, name, bool(enabled))
        state = self.features.toggle_dict()
        payload = json.dumps(state, ensure_ascii=False)
        self.db.execute("UPDATE accounts SET features_json=? WHERE id=?", (payload, self.id))
        if self.id == DEFAULT_ACCOUNT_ID:
            setattr(self.cfg.features, name, bool(enabled))
            self.db.set_meta("features_json", payload)
        self.db.log_risk_event(
            "feature_toggle", {"feature": name, "enabled": bool(enabled)}, self.clock(), account_id=self.id
        )
        return state

    def set_weights(self, weight_mode: str, weights: Optional[dict[str, float]] = None) -> dict:
        mode = str(weight_mode or "").strip().lower()
        if mode not in ("meta", "fixed"):
            raise ValueError(f"неизвестный режим весов: {weight_mode}")
        self.weight_mode = mode
        if weights is not None:
            self.fixed_weights = normalize_weights(weights, self.strategy_ids)
        if self.weight_mode == "fixed":
            self.pf.allocations = dict(self.fixed_weights)
        else:
            self.pf.allocations = dict(self.meta.weights)
        self.db.execute(
            "UPDATE accounts SET weight_mode=?, weights_json=? WHERE id=?",
            (self.weight_mode, json.dumps(self.fixed_weights, ensure_ascii=False), self.id),
        )
        self.db.log_risk_event(
            "weights_update",
            {"weight_mode": self.weight_mode, "weights": self.pf.allocations},
            self.clock(),
            account_id=self.id,
        )
        return {"weight_mode": self.weight_mode, "weights": dict(self.pf.allocations)}

    def set_enabled(self, enabled: bool) -> bool:
        self.enabled = bool(enabled)
        self.db.execute("UPDATE accounts SET enabled=? WHERE id=?", (int(self.enabled), self.id))
        self.db.log_risk_event("account_toggle", {"enabled": self.enabled}, self.clock(), account_id=self.id)
        return self.enabled

    def sync_allocations(self, regime: str) -> None:
        if self.weight_mode == "fixed":
            self.pf.allocations = dict(self.fixed_weights)
        else:
            self.pf.allocations = self.meta.update_weights(regime=regime)

    def accepts_strategy(self, strategy_id: str) -> bool:
        if strategy_id == "copy_hyperliquid":
            return self.feature_enabled("copytrading")
        if strategy_id == "cascade_ignition":
            return self.feature_enabled("storm_mode")
        if self.weight_mode == "fixed":
            return self.fixed_weights.get(strategy_id, 0.0) > 0.0
        return True

    def reconcile(self) -> None:
        open_ids = {p.bet_id for p in self.pf.positions.values()}
        for b in self.db.query("SELECT id FROM bets WHERE status='open' AND account_id=?", (self.id,)):
            if b["id"] not in open_ids:
                self.db.execute("UPDATE bets SET status='lost_state' WHERE id=?", (b["id"],))

    def equity(self, prices: dict[str, float]) -> float:
        return self.pf.equity(prices)

    def snapshot(self, prices: dict[str, float], snapshot_minutes: int, now: float, force: bool = False) -> None:
        if not force and self._last_snapshot and 0 <= (now - self._last_snapshot) < snapshot_minutes * 60:
            return
        eq = self.equity(prices)
        self.db.execute(
            "INSERT OR REPLACE INTO snapshots (account_id, ts, equity, cash, exposure, drawdown, strategy_pnl_json) "
            "VALUES (?,?,?,?,?,?,?)",
            (
                self.id,
                now,
                eq,
                self.pf.cash,
                self.pf.exposure(prices),
                self.pf.drawdown(eq),
                json.dumps(self.pf.strategy_pnl(prices)),
            ),
        )
        self._last_snapshot = now


class TradingEngine:
    def __init__(
        self,
        cfg: Settings,
        db: Database,
        hub: ExchangeAdapter,
        clock: Callable[[], float] = time.time,
        sleep: Callable = asyncio.sleep,
        executor: Optional[Executor] = None,
        stream=None,
    ):
        self.cfg, self.db, self.hub, self.clock = cfg, db, hub, clock
        self.strategies = build_strategies(cfg.strategies)
        self.strategy_ids = [s.id for s in self.strategies]

        # Гарантируем наличие всех дефолтных виртуальных счетов (main сохраняет всю историю)
        rows = ensure_default_accounts(db, cfg, self.strategy_ids, now=clock())
        self.accounts: dict[str, VirtualAccount] = {}
        self.account_order: list[str] = []
        for r in rows:
            acct = VirtualAccount(r, cfg, db, self.strategies, clock)
            self.accounts[acct.id] = acct
            self.account_order.append(acct.id)
        if DEFAULT_ACCOUNT_ID not in self.accounts:
            raise RuntimeError("отсутствует основной виртуальный счёт 'main'")
        self.main: VirtualAccount = self.accounts[DEFAULT_ACCOUNT_ID]

        # Общие сервисы и кэши рыночных данных (1 запрос на все счета)
        self.md = MarketData(hub, db, clock, stream=stream)
        self._ob_cache: dict[str, tuple[float, OrderBook]] = {}
        self._ctx_cache: dict[tuple, MarketContext] = {}
        self._ai_raw_cache: dict[tuple[str, str], tuple[float, list[AnalystSignal]]] = {}
        self._funding_cache: dict[str, tuple[float, float]] = {}

        self.executor = executor or PaperExecutor(
            db, self._fetch_order_book_cached, cfg.execution, clock, sleep
        )
        self.sources = SourceRegistry(db, clock=clock)
        self.sources.register_defaults()
        self.llm = LLMProvider(cache_ttl_sec=cfg.ai.cache_ttl_sec) if cfg.ai.enabled else None
        if self.llm is not None:
            self.llm.attach_db(db)
        self.ai_suite = AIAnalystSuite(self.llm)
        self.copy_source = (
            HyperliquidCopySource(
                cfg.copytrading.tracked_max,
                cfg.copytrading.min_score,
                cfg.copytrading.copy_delay_min,
                min_consensus=cfg.copytrading.min_consensus,
                consensus_window_min=cfg.copytrading.consensus_window_min,
                signal_cooldown_hours=cfg.copytrading.signal_cooldown_hours,
            )
            if cfg.copytrading.enabled
            else None
        )
        self.notifier = TelegramNotifier()
        self.universe: Optional[UniverseResult] = None
        self._uni_ts = 0.0
        self.prices: dict[str, float] = {}
        self._next_poll: dict[tuple, float] = {}
        self._bar_done: dict[tuple, int] = {}
        self._last_xsec_ts = self._load_timer("timer:last_xsec_ts")
        self._last_funding_scan_ts = self._load_timer("timer:last_funding_scan_ts")
        self._btc_vol_scalar_val = 1.0
        self._btc_annual_vol = 0.0
        self._last_regime = ""
        self._last_v2_regime = "TRANSITIONAL"
        self._last_macro_1d = "sideways"
        self._vol_compressed = False
        self._vol_ratio_7_30 = 1.0
        self._vol_ratio_30_90 = 1.0
        self._storm_active = False
        self._pump_active = False
        self._btc_ret_12h_pct = 0.0
        self._btc_ret_72h_pct = 0.0
        self._cycle_calc_1h_ts = 0
        self._cycle_calc_1d_ts = 0
        self._mkt_funding_samples: list[tuple[float, float]] = self._load_mkt_funding_samples()
        self._mkt_funding_7d = self._calc_mkt_funding_7d()
        self._last_mkt_funding_ts = self._load_timer("timer:last_mkt_funding_ts")

        # Кэш внешних данных (новости, макро, ончейн, копитрейдинг)
        self._last_ext_ts = 0.0
        self._last_copy_refresh_ts = 0.0
        self._last_copy_poll_ts = 0.0
        self._headlines: list[tuple[str, str]] = []  # (source_id, title)
        self._fear_greed: Optional[int] = None
        self._fed_rate: Optional[float] = None
        self._tvl_chg_pct: Optional[float] = None
        self._btc_fee_sat: Optional[float] = None

        self.stats = {"cycles": 0, "signals": 0, "rejected": 0, "opened": 0, "closed": 0, "errors": 0}
        self.last_cycle_ts = 0.0

    # Обратная совместимость: атрибуты основного счёта 'main'
    @property
    def pf(self) -> Portfolio:
        return self.main.pf

    @property
    def meta(self) -> MetaSelector:
        return self.main.meta

    @property
    def journal(self) -> Journal:
        return self.main.journal

    @property
    def risk(self) -> RiskEngine:
        return self.main.risk

    @property
    def aggregator(self) -> SignalAggregator:
        return self.main.aggregator

    @property
    def meta_labeler(self) -> MetaLabeler:
        return self.main.meta_labeler

    @property
    def _last_snapshot(self) -> float:
        return self.main._last_snapshot

    @_last_snapshot.setter
    def _last_snapshot(self, val: float) -> None:
        self.main._last_snapshot = val

    def get_account(self, account_id: Optional[str] = None) -> VirtualAccount:
        aid = (account_id or DEFAULT_ACCOUNT_ID).strip() or DEFAULT_ACCOUNT_ID
        if aid not in self.accounts:
            raise ValueError(f"неизвестный виртуальный счёт: {aid}")
        return self.accounts[aid]

    def active_accounts(self) -> list[VirtualAccount]:
        return [self.accounts[aid] for aid in self.account_order if self.accounts[aid].enabled]

    def any_account_feature(self, name: str) -> bool:
        return any(a.feature_enabled(name) for a in self.active_accounts())

    def _load_timer(self, key: str) -> float:
        raw = self.db.get_meta(key)
        if not raw:
            return 0.0
        try:
            return float(raw)
        except (TypeError, ValueError):
            return 0.0

    def _save_timer(self, key: str, ts: float) -> None:
        self.db.set_meta(key, str(float(ts)))

    def _load_mkt_funding_samples(self) -> list[tuple[float, float]]:
        raw = self.db.get_meta("mkt_funding_samples_json")
        if not raw:
            return []
        try:
            data = json.loads(raw)
            if isinstance(data, list):
                return [(float(t), float(r)) for t, r in data if isinstance(t, (int, float)) and isinstance(r, (int, float))]
        except Exception:
            pass
        return []

    def _calc_mkt_funding_7d(self) -> float:
        if not self._mkt_funding_samples:
            return 0.0
        return float(sum(r for _, r in self._mkt_funding_samples) / len(self._mkt_funding_samples))

    async def _update_market_funding_7d(self, now: float) -> float:
        """Раз в 4 часа обновляет скользящий 7-дневный средний фандинг по рынку (мезо-цикл капитуляции)."""
        if not self.any_account_feature("meso_cycles") or not self.universe or not self.cfg.instruments.perp:
            return self._mkt_funding_7d
        if self._last_mkt_funding_ts and 0 <= (now - self._last_mkt_funding_ts) < 4 * 3600:
            return self._mkt_funding_7d
        self._last_mkt_funding_ts = now
        self._save_timer("timer:last_mkt_funding_ts", now)
        rates: list[float] = []
        for sym in self.universe.symbols[:10]:
            perp = self.hub.perp_symbol(sym)
            if not perp:
                continue
            try:
                rates.append(await self._fetch_funding_cached(perp))
            except Exception:
                continue
        if rates:
            avg_now = float(sum(rates) / len(rates))
            cutoff = now - 7 * 86400.0
            self._mkt_funding_samples = [(t, r) for t, r in self._mkt_funding_samples if t >= cutoff]
            self._mkt_funding_samples.append((now, avg_now))
            self._mkt_funding_samples = self._mkt_funding_samples[-60:]
            self._mkt_funding_7d = self._calc_mkt_funding_7d()
            self.db.set_meta("mkt_funding_samples_json", json.dumps(self._mkt_funding_samples))
        return self._mkt_funding_7d

    def feature_enabled(self, name: str, account_id: str = DEFAULT_ACCOUNT_ID) -> bool:
        return self.get_account(account_id).feature_enabled(name)

    def features_state(self, account_id: str = DEFAULT_ACCOUNT_ID) -> dict[str, bool]:
        return self.get_account(account_id).features_state()

    def set_feature(self, name: str, enabled: bool, account_id: str = DEFAULT_ACCOUNT_ID) -> dict[str, bool]:
        acct = self.get_account(account_id)
        state = acct.set_feature(name, enabled)
        if name == "copytrading" and enabled and self.copy_source is None:
            self.copy_source = HyperliquidCopySource(
                self.cfg.copytrading.tracked_max,
                self.cfg.copytrading.min_score,
                self.cfg.copytrading.copy_delay_min,
                min_consensus=self.cfg.copytrading.min_consensus,
                consensus_window_min=self.cfg.copytrading.consensus_window_min,
                signal_cooldown_hours=self.cfg.copytrading.signal_cooldown_hours,
            )
        if name == "ai_review" and enabled and self.llm is None:
            self.llm = LLMProvider(cache_ttl_sec=self.cfg.ai.cache_ttl_sec)
            self.llm.attach_db(self.db)
            self.ai_suite = AIAnalystSuite(self.llm)
        return state

    def set_account_weights(
        self, account_id: str, weight_mode: str, weights: Optional[dict[str, float]] = None
    ) -> dict:
        return self.get_account(account_id).set_weights(weight_mode, weights)

    def set_account_enabled(self, account_id: str, enabled: bool) -> bool:
        return self.get_account(account_id).set_enabled(enabled)

    def reconcile(self) -> None:
        for acct in self.accounts.values():
            acct.reconcile()

    def save_all(self) -> None:
        for acct in self.accounts.values():
            acct.pf.save()

    async def _fetch_order_book_cached(self, sym: str) -> OrderBook:
        """Кэширует стакан на 2.5с, чтобы параллельные счета не делали повторные запросы на биржу."""
        now = self.clock()
        hit = self._ob_cache.get(sym)
        if hit and 0 <= (now - hit[0]) < 2.5:
            return hit[1]
        ob = await self.hub.fetch_order_book(sym, 50)
        self._ob_cache[sym] = (now, ob)
        return ob

    async def _fetch_funding_cached(self, exec_sym: str) -> float:
        now = self.clock()
        hit = self._funding_cache.get(exec_sym)
        if hit and 0 <= (now - hit[0]) < 60.0:
            return hit[1]
        fr = await self.hub.fetch_funding_rate(exec_sym)
        rate = fr.rate if fr else 0.0
        self._funding_cache[exec_sym] = (now, rate)
        return rate

    async def _notify(self, text: str) -> None:
        if self.notifier.enabled:
            try:
                await asyncio.to_thread(self.notifier.send, text)
            except Exception:
                pass

    async def _safe(self, name: str, fn) -> None:
        try:
            await fn()
        except Unavailable as e:
            log.warning("шаг пропущен: биржи недоступны", extra={"step": name, "error": str(e)[:200]})
        except Exception:
            self.stats["errors"] += 1
            log.exception("ошибка шага цикла", extra={"step": name})

    def equity(self, account_id: str = DEFAULT_ACCOUNT_ID) -> float:
        return self.get_account(account_id).equity(self.prices)

    async def refresh_universe(self, force: bool = False) -> None:
        now = self.clock()
        if not force and self.universe and now - self._uni_ts < self.cfg.universe.refresh_minutes * 60:
            return
        self.universe = await select_universe(
            self.hub, self.cfg.universe, now, require_perp=bool(self.cfg.instruments.perp)
        )
        self._uni_ts = now
        self.db.set_meta("universe", self.universe.to_json())

    def _symbols(self) -> list[str]:
        syms = list(self.universe.symbols) if self.universe else []
        seen = set(syms)
        for acct in self.accounts.values():
            for p in acct.pf.positions.values():
                if p.symbol not in seen:
                    syms.append(p.symbol)
                    seen.add(p.symbol)
        return syms

    async def refresh_data(self) -> None:
        now = self.clock()
        sem = asyncio.Semaphore(4)
        tf_set = {s.timeframe for s in self.strategies}
        if self.any_account_feature("mtf_filter") and "4h" in self.cfg.timeframes:
            tf_set.add("4h")
        tfs = sorted(tf_set)

        async def one(sym: str, tf: str):
            key = (sym, tf)
            if now < self._next_poll.get(key, 0):
                return
            async with sem:
                try:
                    if tf == "1d":
                        lim = 400
                    elif tf == "4h":
                        lim = 120
                    else:
                        lim = 760 if sym == "BTC/USDT" else 420
                    await self.md.refresh_candles(sym, tf, lim)
                    sec = TF_SEC[tf]
                    self._next_poll[key] = (now // sec + 1) * sec + 5
                except Unavailable:
                    self._next_poll[key] = now + 30
                except Exception:
                    self.stats["errors"] += 1
                    self._next_poll[key] = now + 60

        jobs = [one(s, tf) for s in self._symbols() for tf in tfs]
        if "1d" in self.cfg.timeframes and (self.any_account_feature("v2_regime_matrix") or self.any_account_feature("meso_cycles")):
            jobs.append(one("BTC/USDT", "1d"))
        await asyncio.gather(*jobs)

    async def refresh_external_data(self) -> None:
        """Раз в 15 минут обновляет бесплатные новости, макро и ончейн с соблюдением лимитов SourceRegistry."""
        if not (self.cfg.ai.enabled and self.any_account_feature("ai_review")):
            return
        now = self.clock()
        if now - self._last_ext_ts < 900.0:
            return
        self._last_ext_ts = now

        # 1. RSS-новости с дедупликацией
        for feed_key, url in RSS_FEEDS.items():
            sid = f"{feed_key}_rss"
            if sid in self.sources.sources and not self.sources.can_request(sid):
                continue
            try:
                items = await asyncio.to_thread(fetch_rss, sid, url, 8)
                for it in items:
                    if not self.sources.is_duplicate(it.title):
                        self._headlines.append((sid, it.title))
                self._headlines = self._headlines[-80:]
            except Exception:
                self.sources.record_failure(sid)

        # 2. Fear & Greed
        if self.sources.can_request("alternative_me_fng"):
            try:
                fng = await asyncio.to_thread(fetch_fear_and_greed)
                if fng:
                    self._fear_greed = fng["value"]
            except Exception:
                self.sources.record_failure("alternative_me_fng")

        # 3. FRED (если задан бесплатный ключ)
        if self.sources.can_request("fred"):
            try:
                val = await asyncio.to_thread(fetch_fred_series, "DFF")
                if val is not None:
                    self._fed_rate = val
            except Exception:
                self.sources.record_failure("fred")

        # 4. DeFiLlama TVL & mempool.space BTC fees
        if self.sources.can_request("defillama"):
            try:
                tvl = await asyncio.to_thread(fetch_defillama_tvl)
                if tvl:
                    self._tvl_chg_pct = tvl["change_24h_pct"]
            except Exception:
                self.sources.record_failure("defillama")

        if self.sources.can_request("mempool_space"):
            try:
                fees = await asyncio.to_thread(fetch_btc_mempool_fees)
                if fees:
                    self._btc_fee_sat = fees["fastest_sat_vb"]
            except Exception:
                self.sources.record_failure("mempool_space")

    async def poll_copytrading(self) -> None:
        """Обновляет список трейдеров Hyperliquid раз в сутки и опрашивает их позиции раз в минуту."""
        if not self.copy_source or not self.any_account_feature("copytrading"):
            return
        now = self.clock()
        refresh_sec = self.cfg.copytrading.refresh_hours * 3600
        if now - self._last_copy_refresh_ts >= refresh_sec:
            if self.sources.can_request("hyperliquid_copy"):
                try:
                    tracked = await asyncio.to_thread(self.copy_source.refresh_traders)
                    self._last_copy_refresh_ts = now
                    log.info("Hyperliquid copytrading: обновлено трейдеров", extra={"count": len(tracked)})
                except Exception as e:
                    # Повторная попытка через 15 минут вместо суточного простоя при разовом сбое
                    self._last_copy_refresh_ts = now - max(0.0, refresh_sec - 900.0)
                    self.sources.record_failure("hyperliquid_copy")
                    log.warning("Hyperliquid refresh_traders ошибка, повтор через 15м", extra={"error": str(e)[:120]})
                    return

        if not self.copy_source.tracked or (now - self._last_copy_poll_ts < 60.0):
            return
        self._last_copy_poll_ts = now
        if not self.sources.can_request("hyperliquid_copy"):
            return
        try:
            copy_signals = await asyncio.to_thread(self.copy_source.poll_signals, now)
        except Exception:
            self.sources.record_failure("hyperliquid_copy")
            return

        uni_syms = set(self.universe.symbols) if self.universe else set()
        for sig in copy_signals:
            # Разрешаем любую ликвидную монету с перп-контрактом на бирже (не только топ-12 универсума)
            if sig.symbol not in uni_syms:
                if not self.hub.perp_symbol(sig.symbol):
                    continue
                if len(self.md.closed_candles(sig.symbol, sig.timeframe, 20)) < 16:
                    try:
                        await self.md.refresh_candles(sig.symbol, sig.timeframe, 60)
                    except Exception:
                        continue
            for acct in self.active_accounts():
                if acct.feature_enabled("copytrading"):
                    await self._handle_signal_for(acct, sig, now)

    def _open_perp_symbols(self) -> list[str]:
        syms: list[str] = []
        seen: set[str] = set()
        for acct in self.accounts.values():
            for p in acct.pf.positions.values():
                if p.exec_symbol and p.exec_symbol != p.symbol and p.exec_symbol not in seen:
                    syms.append(p.exec_symbol)
                    seen.add(p.exec_symbol)
        return syms

    async def update_marks(self) -> None:
        syms = self._symbols()
        if not syms:
            return
        tickers = await self.hub.fetch_tickers(syms)
        self.md.ingest_tickers(tickers)
        for s, t in tickers.items():
            if t.mid > 0:
                self.prices[s] = t.mid

        # Отдельно обновляем тикеры открытых перп-позиций (spot и swap нельзя смешивать в одном fetch_tickers)
        perp_syms = self._open_perp_symbols()
        perp_set = set(perp_syms)
        for k in [k for k in self.prices if ":" in k and k not in perp_set]:
            del self.prices[k]
        if not perp_syms:
            return
        perp_tickers: dict = {}
        try:
            perp_tickers = await self.hub.fetch_tickers(perp_syms)
        except Exception as e:
            log.debug("batch fetch_tickers для перпов не удался, фоллбэк на fetch_ticker", extra={"error": str(e)[:120]})
        if perp_tickers:
            self.md.ingest_tickers(perp_tickers)
            for s, t in perp_tickers.items():
                if t.mid > 0:
                    self.prices[s] = t.mid
        for es in perp_syms:
            t_batch = perp_tickers.get(es)
            if t_batch and t_batch.mid > 0:
                continue
            try:
                t = await self.hub.fetch_ticker(es)
                if t.mid > 0:
                    self.md.ingest_tickers({es: t})
                    self.prices[es] = t.mid
                    continue
            except Exception:
                pass
            # Если перп-тикер недоступен — удаляем устаревший ключ, чтобы сработал fallback на свежий спот p.symbol
            self.prices.pop(es, None)

    def _mtf_trend(self, symbol: str) -> int:
        """Направление старшего таймфрейма 4h по EMA20/EMA50: +1 (вверх), -1 (вниз), 0 (нейтрально)."""
        cs4 = self.md.closed_candles(symbol, "4h", 70)
        if len(cs4) < 55:
            return 0
        c = closes(cs4)
        e20, e50 = float(ema(c, 20)[-1]), float(ema(c, 50)[-1])
        if e50 <= 0:
            return 0
        ratio = e20 / e50 - 1.0
        if ratio > 0.002:
            return 1
        if ratio < -0.002:
            return -1
        return 0

    def _update_vol_targeting(self) -> float:
        """Этап B: Portfolio Volatility Targeting на базе реализованной 48h волатильности BTC."""
        btc_cs = self.md.closed_candles("BTC/USDT", self.cfg.strategies.timeframe, 60)
        if len(btc_cs) < 30:
            self._btc_vol_scalar_val = 1.0
            return 1.0
        rets = log_returns(closes(btc_cs[-49:]))
        if len(rets) < 20:
            self._btc_vol_scalar_val = 1.0
            return 1.0
        bars_per_year = 365.0 * 86400.0 / TF_SEC.get(self.cfg.strategies.timeframe, 3600)
        ann_vol = float(np.std(rets, ddof=1)) * math.sqrt(bars_per_year)
        self._btc_annual_vol = round(ann_vol, 4)
        if ann_vol <= 1e-6:
            self._btc_vol_scalar_val = 1.0
            return 1.0
        scalar = max(0.35, min(1.25, self.cfg.features.target_annual_vol / ann_vol))
        self._btc_vol_scalar_val = round(scalar, 3)
        return self._btc_vol_scalar_val

    async def manage_positions(self) -> None:
        now = self.clock()
        for acct in self.accounts.values():
            await self._manage_positions_for(acct, now)

    async def _manage_positions_for(self, acct: VirtualAccount, now: float) -> None:
        trailing_on = acct.feature_enabled("trailing_stop")
        for p in list(acct.pf.positions.values()):
            px = self.prices.get(p.exec_symbol) or self.prices.get(p.symbol)
            if not px:
                continue
            acct.pf.update_extremes(p.id, px, px)

            # Начисление / списание 8-часового фандинга для открытых перп-позиций
            if p.instrument == "perp" and now - p.last_funding_ts >= 8 * 3600:
                try:
                    rate = await self._fetch_funding_cached(p.exec_symbol)
                    acct.pf.apply_funding(p.id, rate, px, now)
                except Exception:
                    pass

            # Этап A: Breakeven + Partial Take-Profit (50%) + Chandelier Trailing Stop
            if trailing_on:
                cs = self.md.closed_candles(p.symbol, self.cfg.strategies.timeframe, 30)
                cur_atr = atr(cs, 14) if len(cs) >= 16 else abs(p.entry_px - p.stop_px) / 2.0
                if cur_atr > 0:
                    gain = p.side * (px - p.entry_px)
                    # 1) Перевод в безубыток после +1.5 ATR (+0.25% на споте для покрытия комиссий/спреда, +0.15% на перпе)
                    be_buf = 0.0025 if p.instrument == "spot" else 0.0015
                    if gain >= 1.5 * cur_atr:
                        be_px = p.entry_px * (1.0 + p.side * be_buf)
                        if (p.side > 0 and be_px > p.stop_px) or (p.side < 0 and be_px < p.stop_px):
                            p.stop_px = be_px

                    # 2) Для трендовых стратегий и copy_hyperliquid: частичная фиксация 50% на +2.5 ATR и Chandelier Trailing Stop
                    if p.strategy_id in TREND_STRATEGIES or p.strategy_id == "copy_hyperliquid":
                        partial_key = f"partial:{p.id}"
                        partial_done = self.db.get_meta(partial_key) == "1"
                        if not partial_done and gain >= 2.5 * cur_atr and p.qty * px >= self.cfg.execution.min_notional_usd * 2.2:
                            await self._close(acct, p, px, "partial_tp", now, qty=p.qty * 0.5)
                            self.db.set_meta(partial_key, "1")
                            partial_done = True
                            if p.id in acct.pf.positions:
                                p.take_px = 0.0  # даём второй половине забрать длинный тренд по трейлингу
                        if partial_done or p.side * (p.mfe_px - p.entry_px) >= 2.0 * cur_atr:
                            trail_px = p.mfe_px - p.side * 2.5 * cur_atr
                            if (p.side > 0 and trail_px > p.stop_px) or (p.side < 0 and trail_px < p.stop_px):
                                p.stop_px = trail_px

            if p.id not in acct.pf.positions:
                continue
            reason = None
            if (p.side > 0 and px <= p.stop_px) or (p.side < 0 and px >= p.stop_px):
                reason = "trailing_stop" if (trailing_on and p.side * (p.stop_px - p.entry_px) > 0) else "stop"
            elif p.take_px and ((p.side > 0 and px >= p.take_px) or (p.side < 0 and px <= p.take_px)):
                reason = "take_profit"
            elif p.horizon_ts and now >= p.horizon_ts:
                reason = "horizon"
            if reason:
                await self._close(acct, p, px, reason, now)

    def _record_closed_learning(self, acct: VirtualAccount, pos: Position, bet_row: dict, exit_px: float, now: float) -> None:
        """Этап A/C: замыкает обратную связь в ConfidenceCalibrator, SourceRegistry (main) и переобучает MetaLabeler."""
        if not acct.feature_enabled("closed_loop_learning"):
            return
        try:
            blob = json.loads(bet_row.get("signals_json") or "{}")
        except Exception:
            blob = {}
        sig_blob = blob.get("signal") or {}
        raw_conf = float(sig_blob.get("confidence", 0.5))
        if not sig_blob.get("benchmark"):
            acct.aggregator.calibrator.record(raw_conf, pos.realized_pnl > 0)
            acct.aggregator.calibrator.save_to_db(self.db, key=acct._cal_key())
            # Общий SourceRegistry обновляем только с эталонного счёта main, чтобы не множить вес одной новости в 8 раз
            if acct.id == DEFAULT_ACCOUNT_ID:
                sources = json.loads(bet_row.get("source_ids_json") or "[]")
                pos_ret_pct = (exit_px / pos.entry_px - 1.0) * 100.0 if pos.entry_px else 0.0
                btc_cs = self.md.closed_candles("BTC/USDT", self.cfg.strategies.timeframe, 48)
                btc_ret_pct = 0.0
                if len(btc_cs) >= 2:
                    bars = max(1, min(len(btc_cs) - 1, int((now - pos.entry_ts) / 3600) or 1))
                    btc_ret_pct = (btc_cs[-1].c / btc_cs[-1 - bars].c - 1.0) * 100.0
                horizon_min = int(sig_blob.get("horizon_min", 24 * 60))
                for src_id in sources:
                    self.sources.record_outcome(src_id, pos.symbol, pos.side, horizon_min, pos_ret_pct, btc_ret_pct)
        if acct.feature_enabled("meta_labeling"):
            acct.meta_labeler.fit_from_db(self.db, account_id=acct.id)

    async def _close(
        self,
        acct: VirtualAccount,
        p: Position,
        px: float,
        reason: str,
        now: float,
        qty: Optional[float] = None,
    ) -> None:
        close_qty = min(qty, p.qty) if qty is not None else p.qty
        if close_qty <= 0:
            return
        prefix = "" if acct.id == DEFAULT_ACCOUNT_ID else f"{acct.id}:"
        attempt = self.db.one("SELECT COUNT(*) AS n FROM orders WHERE client_id LIKE ?", (f"{prefix}exit:{p.id}:%",))["n"]
        req = OrderRequest(
            client_id=f"{prefix}exit:{p.id}:{attempt}",
            symbol=p.exec_symbol,
            instrument=p.instrument,
            side="sell" if p.side > 0 else "buy",
            qty=close_qty,
            ref_price=px,
            strategy_id=p.strategy_id,
            bet_id=p.bet_id,
            reduce_only=True,
            reason=reason,
            maker_preferred=bool(acct.feature_enabled("maker_first") and reason in ("take_profit", "partial_tp")),
            account_id=acct.id,
        )
        res = await self.executor.submit(req)
        if res.qty <= 0:
            return
        entry_notional = p.qty * p.entry_px
        bet_row = self.db.one("SELECT fees, notional, signals_json, source_ids_json FROM bets WHERE id=?", (p.bet_id,)) or {
            "fees": 0.0,
            "notional": entry_notional,
            "signals_json": "{}",
            "source_ids_json": "[]",
        }
        with self.db.tx():
            pos, _, full = acct.pf.close_position(p.id, res.qty, res.avg_px, res.fee, reason, now)
            if full:
                mae = pos.side * (pos.mae_px - pos.entry_px) / pos.entry_px * 100
                mfe = pos.side * (pos.mfe_px - pos.entry_px) / pos.entry_px * 100
                acct.journal.close_bet(
                    pos.bet_id,
                    res.avg_px,
                    now,
                    reason,
                    pos.realized_pnl,
                    bet_row["notional"] or entry_notional,
                    mae,
                    mfe,
                    (bet_row["fees"] or 0.0) + res.fee,
                    pos.funding_paid,
                )
            acct.pf.save(closed=[pos] if full else None)
        if full:
            acct.stats["closed"] += 1
            if acct.id == DEFAULT_ACCOUNT_ID:
                self.stats["closed"] += 1
            self._record_closed_learning(acct, pos, bet_row, res.avg_px, now)
            if acct.id == DEFAULT_ACCOUNT_ID:
                await self._notify(
                    f"CLOSE {pos.symbol} ({'LONG' if pos.side > 0 else 'SHORT'}) | "
                    f"PnL: {pos.realized_pnl:+.2f} USDT | reason: {reason} | strat: {pos.strategy_id}"
                )

    def _run_ai_analysts_cached(self, sig: Signal, now: float) -> list[AnalystSignal]:
        """Вызывает 4 ИИ-аналитиков один раз на пару (symbol, direction) с TTL = ai.cache_ttl_sec."""
        key = (sig.symbol, sig.direction)
        hit = self._ai_raw_cache.get(key)
        if hit and 0 <= (now - hit[0]) < max(60.0, float(self.cfg.ai.cache_ttl_sec)):
            return hit[1]
        base_coin = sig.symbol.split("/")[0].lower()
        rel_items = [
            (sid, title)
            for sid, title in self._headlines
            if base_coin in title.lower() or "bitcoin" in title.lower() or "crypto" in title.lower()
        ]
        headlines = [t for _, t in rel_items[-10:]]
        src_ids = sorted({sid for sid, _ in rel_items[-10:]}) or ["local_lexicon"]
        ai_signals = [
            self.ai_suite.analyze_news(sig.symbol, headlines, src_ids),
            self.ai_suite.analyze_macro(sig.symbol, self._fear_greed, self._fed_rate),
            self.ai_suite.analyze_onchain(sig.symbol, self._tvl_chg_pct, self._btc_fee_sat),
            self.ai_suite.risk_critic(sig.symbol, sig.direction, headlines),
        ]
        self._ai_raw_cache[key] = (now, ai_signals)
        return ai_signals

    def _run_ai_review_for(self, acct: VirtualAccount, sig: Signal, now: float) -> Optional[Signal]:
        ai_signals = self._run_ai_analysts_cached(sig, now)
        src_weights = self.sources.sample_weights()
        return acct.aggregator.aggregate(sig, ai_signals, source_weights=src_weights)

    async def _collect_cross_sectional_signals(self, now: float, regime: str) -> list[Signal]:
        """Этап B: кросс-секционный моментум с BTC-нейтрализацией (раз в 4 часа, 1 расчёт на все счета)."""
        if not self.any_account_feature("cross_sectional_momentum") or not self.universe:
            return []
        if "cross_sectional_momentum" not in self.cfg.strategies.enabled:
            return []
        if self._last_xsec_ts and 0 <= (now - self._last_xsec_ts) < 4 * 3600:
            return []
        tf = self.cfg.strategies.timeframe
        btc_cs = self.md.closed_candles("BTC/USDT", tf, 30)
        if len(btc_cs) < 25:
            return []
        self._last_xsec_ts = now
        self._save_timer("timer:last_xsec_ts", now)
        btc_ret = btc_cs[-1].c / btc_cs[-25].c - 1.0
        scored: list[tuple[float, str, float]] = []
        for sym in self.universe.symbols:
            if sym == "BTC/USDT":
                continue
            cs = self.md.closed_candles(sym, tf, 30)
            if len(cs) < 25:
                continue
            c = closes(cs[-25:])
            vol = float(np.std(log_returns(c))) * math.sqrt(24.0)
            # Защита от привязанных токенов/стейблкоинов: 24h волатильность должна быть >= 0.3%
            if vol < 0.003:
                continue
            rel = (c[-1] / c[0] - 1.0) - btc_ret
            z = rel / vol
            scored.append((z, sym, rel * 100.0))
        if len(scored) < 4:
            return []
        scored.sort(key=lambda x: -x[0])
        out: list[Signal] = []
        top_z, top_sym, top_rel = scored[0]
        bot_z, bot_sym, bot_rel = scored[-1]
        if top_z >= 1.1:
            out.append(Signal(
                strategy_id="cross_sectional_momentum", strategy_version="1.0", symbol=top_sym,
                direction="long", confidence=min(0.75, 0.52 + 0.08 * top_z), timeframe=tf,
                horizon_min=36 * 60, stop_atr_mult=2.2, take_atr_mult=3.8, ts=now, regime=regime,
                thesis=f"Кросс-секционный лидер к BTC: rel={top_rel:+.2f}% (z={top_z:+.2f})",
                evidence=[f"rel_btc={top_rel:+.2f}%", f"z={top_z:+.2f}"],
                invalidation="потеря относительной силы / ATR-стоп",
            ))
        if bot_z <= -1.1:
            out.append(Signal(
                strategy_id="cross_sectional_momentum", strategy_version="1.0", symbol=bot_sym,
                direction="short", confidence=min(0.75, 0.52 + 0.08 * abs(bot_z)), timeframe=tf,
                horizon_min=36 * 60, stop_atr_mult=2.2, take_atr_mult=3.8, ts=now, regime=regime,
                thesis=f"Кросс-секционный аутсайдер к BTC: rel={bot_rel:+.2f}% (z={bot_z:+.2f})",
                evidence=[f"rel_btc={bot_rel:+.2f}%", f"z={bot_z:+.2f}"],
                invalidation="разворот силы к BTC / ATR-стоп",
            ))
        return out

    async def _collect_funding_carry_signals(self, now: float, regime: str) -> list[Signal]:
        """Этап B: деривативная альфа — вход в сторону получения экстремального фандинга (раз в 4 часа)."""
        if not self.any_account_feature("funding_alpha") or not self.universe or not self.cfg.instruments.perp:
            return []
        if "funding_carry" not in self.cfg.strategies.enabled:
            return []
        if self._last_funding_scan_ts and 0 <= (now - self._last_funding_scan_ts) < 4 * 3600:
            return []
        self._last_funding_scan_ts = now
        self._save_timer("timer:last_funding_scan_ts", now)
        tf = self.cfg.strategies.timeframe
        out: list[Signal] = []
        for sym in self.universe.symbols[:8]:
            perp = self.hub.perp_symbol(sym)
            if not perp:
                continue
            try:
                rate = await self._fetch_funding_cached(perp)
            except Exception:
                continue
            if abs(rate) < 0.0003:  # >= 0.03% за 8ч (~33% годовых)
                continue
            cs = self.md.closed_candles(sym, tf, 30)
            if len(cs) < 20:
                continue
            r_now = float(rsi(closes(cs), 14)[-1])
            if rate >= 0.0003 and r_now >= 55.0:
                direction = "short"
            elif rate <= -0.0003 and r_now <= 45.0:
                direction = "long"
            else:
                continue
            out.append(Signal(
                strategy_id="funding_carry", strategy_version="1.0", symbol=sym,
                direction=direction, confidence=min(0.74, 0.55 + abs(rate) * 200.0), timeframe=tf,
                horizon_min=48 * 60, stop_atr_mult=2.5, take_atr_mult=3.2, ts=now, regime=regime,
                thesis=f"Funding carry/crowding ({rate:+.4%}/8ч, RSI={r_now:.1f})",
                evidence=[f"funding={rate:+.4%}", f"rsi={r_now:.1f}"],
                invalidation="нормализация фандинга / ATR-стоп",
            ))
        return out

    async def _collect_storm_cascade_signals(self, now: float, regime: str, mtf_cache: dict[str, int]) -> list[Signal]:
        """v3.1 Штормовой рукав `cascade_ignition` (SW2+NoLongs): работает ТОЛЬКО при активном StormDetector."""
        if not self._storm_active or not self.any_account_feature("storm_mode") or not self.universe or not self.cfg.instruments.perp:
            return []
        tf = self.cfg.strategies.timeframe
        out: list[Signal] = []
        for sym in self.universe.symbols:
            if sym == "BTC/USDT":
                continue
            perp = self.hub.perp_symbol(sym)
            if not perp:
                continue
            cs = self.md.closed_candles(sym, tf, 90)
            if len(cs) < 80:
                continue
            key = ("cascade_ignition", sym)
            done = self._bar_done.get(key)
            if done is None:
                m = self.db.get_meta(f"bar:cascade_ignition:{sym}")
                done = int(m) if m else 0
            if cs[-1].ts <= done:
                continue
            self._bar_done[key] = cs[-1].ts
            self.db.set_meta(f"bar:cascade_ignition:{sym}", str(cs[-1].ts))

            lo24, _ = donchian(cs, 24)
            c_now = float(cs[-1].c)
            if lo24 <= 0 or c_now >= lo24:
                continue
            flow = candle_flow_imbalance(cs[-1])
            if flow > -0.12:
                continue
            r_now = float(rsi(closes(cs), 14)[-1])
            if not math.isfinite(r_now) or r_now <= 28.0:
                continue
            mtf = mtf_cache.get(sym)
            if mtf is None:
                mtf = self._mtf_trend(sym)
                mtf_cache[sym] = mtf
            if mtf > 0:
                continue
            try:
                rate = await self._fetch_funding_cached(perp)
            except Exception:
                rate = 0.0
            # Фандинг >= -0.01% означает, что толпа ещё не капитулировала (есть топливо ликвидаций)
            if rate < -0.0001:
                continue

            out.append(Signal(
                strategy_id="cascade_ignition",
                strategy_version="1.0",
                symbol=sym,
                direction="short",
                confidence=0.66,
                timeframe=tf,
                horizon_min=24 * 60,
                stop_atr_mult=2.0,
                take_atr_mult=4.0,
                ts=now,
                regime=regime,
                thesis=(
                    f"Штормовой каскад: BTC 12h={self._btc_ret_12h_pct:+.1f}%, "
                    f"пробой 24h лоу ({c_now:.4f} < {lo24:.4f}), flow={flow:+.2f}, RSI={r_now:.1f}"
                ),
                evidence=[
                    f"btc_12h={self._btc_ret_12h_pct:+.2f}%",
                    f"btc_72h={self._btc_ret_72h_pct:+.2f}%",
                    f"flow={flow:+.2f}",
                    f"rsi={r_now:.1f}",
                    f"funding={rate:+.4%}",
                ],
                invalidation="вынос выше локального ATR-стопа / завершение шторма",
            ))
        return out

    def _v2_regime_multiplier(self, strategy_id: str, v2_reg: str, macro_1d: str, direction: str = "") -> float:
        """v3.0/v3.2 Матрица адаптации риска по микро-режиму 1h (`v2_regime`) и макрофазе 1d (`macro_1d`)."""
        if strategy_id == "copy_hyperliquid":
            return 0.5 if macro_1d == "macro_stress" else 1.0
        if strategy_id == "cascade_ignition":
            return 0.85 if macro_1d == "macro_stress" else 1.0
        # 1) Макрофаза 1d BTC: в Macro Stress лонги пробоев на паузе, шорты VolSqueeze разрешены на 0.5x,
        # cross_sectional работает на 0.5x (лонги при BTC 72h <= -6% блокирует RiskEngine).
        macro_mult = 1.0
        if macro_1d == "macro_stress":
            if strategy_id == "cross_sectional_momentum":
                macro_mult = 0.5
            elif strategy_id == "vol_squeeze_breakout" and direction == "short" and self.cfg.features.vs_short_stress_mult > 0:
                return float(self.cfg.features.vs_short_stress_mult)
            else:
                return 0.0
        elif macro_1d == "bull_trend" and strategy_id == "cross_sectional_momentum":
            macro_mult = 0.5

        # 2) Микро-режим 1h (`v2_regime`)
        if strategy_id == "vol_squeeze_breakout":
            if v2_reg in ("LOW_VOL_RANGE", "TRENDING"):
                micro_mult = 1.0
            elif v2_reg == "TRANSITIONAL":
                micro_mult = 0.75
            else:  # HIGH_VOL_SPIKE
                micro_mult = 0.50
        elif strategy_id == "cross_sectional_momentum":
            if macro_1d == "macro_stress":
                micro_mult = 1.0
            elif v2_reg == "TRENDING":
                micro_mult = 1.0
            elif v2_reg == "TRANSITIONAL" and macro_1d == "bear_trend":
                micro_mult = 0.75
            else:
                return 0.0
        else:
            micro_mult = 0.0 if v2_reg == "HIGH_VOL_SPIKE" else 1.0
        return macro_mult * micro_mult

    def _meso_risk_multiplier(self, strategy_id: str, direction: str) -> float:
        """v3.0 Два доказанных мезо-цикла: капитуляция фандинга 7d + двухмасштабное сжатие волатильности BTC."""
        if strategy_id == "copy_hyperliquid":
            return 1.0
        mult = 1.0
        # 1) Рыночная капитуляция по 7d фандингу (< -0.005%) -> режем риск шортов вдвое (кроме cascade_ignition)
        if direction == "short" and self._mkt_funding_7d < -0.00005 and strategy_id != "cascade_ignition":
            mult *= 0.50
        # 2) Многомасштабное сжатие волатильности BTC (7d/30d < 0.85 и 30d/90d < 0.90) -> буст +25% для vol_squeeze
        if strategy_id == "vol_squeeze_breakout" and self._vol_compressed:
            mult *= 1.25
        return mult

    async def _dispatch_bar_signal(self, sig: Signal, now: float, regime: str, mtf_cache: dict[str, int], v2_reg: str = "") -> None:
        for acct in self.active_accounts():
            if not acct.accepts_strategy(sig.strategy_id):
                continue
            acct.stats["signals"] += 1
            if acct.id == DEFAULT_ACCOUNT_ID:
                self.stats["signals"] += 1

            # v3.0/v3.2 Матрица режимов (`v2_regime` 1h + `macro_1d` BTC) или классический `regime_gating`
            if acct.feature_enabled("v2_regime_matrix") and not sig.benchmark:
                sym_v2 = v2_reg or sig.regime or self._last_v2_regime
                rmult = self._v2_regime_multiplier(sig.strategy_id, sym_v2, self._last_macro_1d, sig.direction)
                if rmult <= 0.0:
                    acct.stats["rejected"] += 1
                    if acct.id == DEFAULT_ACCOUNT_ID:
                        self.stats["rejected"] += 1
                    acct.journal.reject(sig, [f"v2_regime_gate: {sig.strategy_id} пауза в {sym_v2}/{self._last_macro_1d}"], None)
                    continue
            elif acct.feature_enabled("regime_gating") and not sig.benchmark and regime:
                if sig.strategy_id in TREND_STRATEGIES and regime in ("flat", "panic"):
                    acct.stats["rejected"] += 1
                    if acct.id == DEFAULT_ACCOUNT_ID:
                        self.stats["rejected"] += 1
                    acct.journal.reject(sig, [f"regime_gate: {sig.strategy_id} отключена в {regime}"], None)
                    continue
                if sig.strategy_id in MEAN_REV_STRATEGIES and regime != "flat":
                    acct.stats["rejected"] += 1
                    if acct.id == DEFAULT_ACCOUNT_ID:
                        self.stats["rejected"] += 1
                    acct.journal.reject(sig, [f"regime_gate: {sig.strategy_id} только в flat (сейчас {regime})"], None)
                    continue

            # Этап A: MTF-фильтр старшего таймфрейма 4h для трендовых стратегий (кроме cross_sectional)
            if acct.feature_enabled("mtf_filter") and not sig.benchmark and sig.strategy_id in TREND_STRATEGIES and sig.strategy_id != "cross_sectional_momentum":
                mtf = mtf_cache.get(sig.symbol)
                if mtf is None:
                    mtf = self._mtf_trend(sig.symbol)
                    mtf_cache[sig.symbol] = mtf
                if (sig.direction == "long" and mtf < 0) or (sig.direction == "short" and mtf > 0):
                    acct.stats["rejected"] += 1
                    if acct.id == DEFAULT_ACCOUNT_ID:
                        self.stats["rejected"] += 1
                    acct.journal.reject(sig, [f"mtf_4h_conflict: 4h={mtf:+d}"], None)
                    continue

            await self._handle_signal_for(acct, sig, now, count_signal=False, mtf_cache=mtf_cache, v2_reg=v2_reg)

    async def generate_and_trade(self) -> None:
        if not self.universe:
            return
        now = self.clock()
        btc_cs = self.md.closed_candles("BTC/USDT", self.cfg.strategies.timeframe, 760)
        btc_1d = self.md.closed_candles("BTC/USDT", "1d", 400) if "1d" in self.cfg.timeframes else []
        ts_1h = btc_cs[-1].ts if btc_cs else 0
        ts_1d = btc_1d[-1].ts if btc_1d else 0
        if ts_1h and ts_1h != self._cycle_calc_1h_ts:
            self._cycle_calc_1h_ts = ts_1h
            self._last_regime = detect_regime(btc_cs)
            self._last_v2_regime = detect_v2_regime(btc_cs)
            self._vol_compressed, self._vol_ratio_7_30, self._vol_ratio_30_90 = detect_vol_compression_cycle(btc_cs, btc_1d)
            prev_storm = self._storm_active
            prev_pump = self._pump_active
            self._storm_active, self._btc_ret_12h_pct, self._btc_ret_72h_pct = detect_storm_shock(
                btc_cs,
                self.cfg.features.storm_btc_drop_12h_pct,
                self.cfg.features.storm_btc_max_drop_72h_pct,
            )
            self._pump_active = detect_pump_shock(
                btc_cs,
                self.cfg.features.storm_btc_drop_12h_pct,
                self.cfg.features.storm_btc_max_drop_72h_pct,
            )
            if self._storm_active != prev_storm or self._pump_active != prev_pump:
                self.db.log_risk_event(
                    "storm_mode_change",
                    {
                        "storm_active": self._storm_active,
                        "pump_active": self._pump_active,
                        "btc_ret_12h_pct": self._btc_ret_12h_pct,
                        "btc_ret_72h_pct": self._btc_ret_72h_pct,
                    },
                    now,
                    account_id=DEFAULT_ACCOUNT_ID,
                )
        if ts_1d and ts_1d != self._cycle_calc_1d_ts:
            self._cycle_calc_1d_ts = ts_1d
            self._last_macro_1d = detect_macro_1d(btc_1d)
        regime = self._last_regime
        await self._update_market_funding_7d(now)
        self._update_vol_targeting()

        active = self.active_accounts()
        for acct in active:
            acct.sync_allocations(regime)

        mtf_cache: dict[str, int] = {}

        # 1. Базовые свечные стратегии вычисляются ОДИН раз и раздаются во все активные счета
        for strat in self.strategies:
            for sym in self.universe.symbols:
                cs = self.md.closed_candles(sym, strat.timeframe, 420)
                if len(cs) < strat.min_candles:
                    continue
                key = (strat.id, sym)
                done = self._bar_done.get(key)
                if done is None:
                    m = self.db.get_meta(f"bar:{strat.id}:{sym}")
                    done = int(m) if m else 0
                if cs[-1].ts <= done:
                    continue
                self._bar_done[key] = cs[-1].ts
                self.db.set_meta(f"bar:{strat.id}:{sym}", str(cs[-1].ts))
                sig = strat.generate(sym, cs, now)
                if sig is None:
                    continue
                sym_v2 = detect_v2_regime(cs) if cs else self._last_v2_regime
                await self._dispatch_bar_signal(sig, now, regime, mtf_cache, v2_reg=sym_v2)

        # 2. Кросс-секционный моментум (раз в 4ч)
        for sig in await self._collect_cross_sectional_signals(now, regime):
            sym_cs = self.md.closed_candles(sig.symbol, self.cfg.strategies.timeframe, 420)
            sym_v2 = detect_v2_regime(sym_cs) if sym_cs else self._last_v2_regime
            for acct in active:
                if not (acct.feature_enabled("cross_sectional_momentum") and acct.accepts_strategy(sig.strategy_id)):
                    continue
                if acct.feature_enabled("v2_regime_matrix"):
                    rmult = self._v2_regime_multiplier(sig.strategy_id, sym_v2, self._last_macro_1d, sig.direction)
                    if rmult <= 0.0:
                        acct.stats["signals"] += 1
                        acct.stats["rejected"] += 1
                        if acct.id == DEFAULT_ACCOUNT_ID:
                            self.stats["signals"] += 1
                            self.stats["rejected"] += 1
                        acct.journal.reject(sig, [f"v2_regime_gate: xsec пауза в {sym_v2}/{self._last_macro_1d}"], None)
                        continue
                await self._handle_signal_for(acct, sig, now, mtf_cache=mtf_cache, v2_reg=sym_v2)

        # 3. Штормовой рукав `cascade_ignition` (ТОЛЬКО когда StormDetector=ON, после ядра A — выделенный 5-й слот)
        for sig in await self._collect_storm_cascade_signals(now, regime, mtf_cache):
            sym_cs = self.md.closed_candles(sig.symbol, self.cfg.strategies.timeframe, 420)
            sym_v2 = detect_v2_regime(sym_cs) if sym_cs else self._last_v2_regime
            for acct in active:
                if acct.feature_enabled("storm_mode") and acct.accepts_strategy(sig.strategy_id):
                    await self._handle_signal_for(acct, sig, now, mtf_cache=mtf_cache, v2_reg=sym_v2)

        # 4. Funding Carry (раз в 4ч — только если стратегия явно включена)
        for sig in await self._collect_funding_carry_signals(now, regime):
            for acct in active:
                if acct.feature_enabled("funding_alpha") and acct.accepts_strategy(sig.strategy_id):
                    await self._handle_signal_for(acct, sig, now, mtf_cache=mtf_cache)

    async def _get_market_context_cached(
        self, symbol: str, timeframe: str, inst: str, cluster: str, exec_sym: str
    ) -> MarketContext:
        ckey = (symbol, timeframe, inst, exec_sym)
        base = self._ctx_cache.get(ckey)
        if base is None:
            base = await self.md.context(symbol, timeframe, inst, cluster, book_symbol=exec_sym)
            if inst == "perp":
                base.funding_rate = await self._fetch_funding_cached(exec_sym)
                spot_px = self.prices.get(symbol)
                if spot_px and spot_px > 0 and base.price > 0:
                    base.basis_bps = (base.price / spot_px - 1.0) * 1e4
            self._ctx_cache[ckey] = base
        # Возвращаем копию, чтобы per-account поля (mtf_trend, vol_scalar, ml_*) не перемешивались
        return MarketContext(**{k: (dict(v) if isinstance(v, dict) else v) for k, v in base.__dict__.items()})

    async def _handle_signal_for(
        self,
        acct: VirtualAccount,
        sig: Signal,
        now: float,
        *,
        count_signal: bool = True,
        mtf_cache: Optional[dict[str, int]] = None,
        v2_reg: str = "",
    ) -> None:
        if count_signal:
            acct.stats["signals"] += 1
            if acct.id == DEFAULT_ACCOUNT_ID:
                self.stats["signals"] += 1

        # Прогон через ИИ-аналитиков (общий кэш LLM) и локальный агрегатор счёта
        if self.cfg.ai.enabled and acct.feature_enabled("ai_review") and not sig.benchmark:
            try:
                merged = await asyncio.to_thread(self._run_ai_review_for, acct, sig, now)
                if merged is None:
                    acct.stats["rejected"] += 1
                    if acct.id == DEFAULT_ACCOUNT_ID:
                        self.stats["rejected"] += 1
                    acct.journal.reject(sig, ["ai_veto_or_conflict"], None)
                    return
                sig = merged
            except Exception as e:
                log.warning("ИИ-проверка пропущена из-за ошибки", extra={"error": str(e)[:120]})

        # v3.2 Perp-First: на 7-летнем бэктесте (с реальным фандингом) перпы для лонгов и шортов
        # экономят 50% комиссий (2/5 bps против 4/10 bps на споте) и дают +0.19 Sharpe / +3.3% CAGR.
        # На спот откатываемся только если перпы выключены или у монеты нет перп-контракта.
        perp_sym = self.hub.perp_symbol(sig.symbol) if self.cfg.instruments.perp else None
        if sig.strategy_id == "funding_carry" or sig.direction == "short" or not self.cfg.instruments.spot:
            inst, exec_sym = "perp", perp_sym
        elif perp_sym is not None:
            inst, exec_sym = "perp", perp_sym
        else:
            inst, exec_sym = "spot", sig.symbol
        cluster = self.universe.clusters.get(sig.symbol, "") if self.universe else ""
        if exec_sym is None:
            acct.stats["rejected"] += 1
            if acct.id == DEFAULT_ACCOUNT_ID:
                self.stats["rejected"] += 1
            acct.journal.reject(sig, ["perp_unavailable"], None)
            return
        try:
            ctx = await self._get_market_context_cached(sig.symbol, sig.timeframe, inst, cluster, exec_sym)
        except Unavailable as e:
            acct.stats["rejected"] += 1
            if acct.id == DEFAULT_ACCOUNT_ID:
                self.stats["rejected"] += 1
            acct.journal.reject(sig, [f"no_market_data: {str(e)[:80]}"], None)
            return

        if acct.feature_enabled("mtf_filter"):
            if mtf_cache is not None and sig.symbol in mtf_cache:
                ctx.mtf_trend = mtf_cache[sig.symbol]
            else:
                ctx.mtf_trend = self._mtf_trend(sig.symbol)
                if mtf_cache is not None:
                    mtf_cache[sig.symbol] = ctx.mtf_trend
        else:
            ctx.mtf_trend = 0

        ctx.vol_scalar = self._btc_vol_scalar_val if acct.feature_enabled("vol_targeting") else 1.0
        ctx.v2_regime = v2_reg or self._last_v2_regime
        ctx.macro_1d = self._last_macro_1d
        ctx.storm_active = self._storm_active
        ctx.pump_active = self._pump_active
        ctx.btc_ret_72h_pct = self._btc_ret_72h_pct
        ctx.regime_risk_mult = (
            self._v2_regime_multiplier(sig.strategy_id, ctx.v2_regime, ctx.macro_1d, sig.direction)
            if (acct.feature_enabled("v2_regime_matrix") and not sig.benchmark)
            else 1.0
        )
        ctx.meso_risk_mult = (
            self._meso_risk_multiplier(sig.strategy_id, sig.direction)
            if (acct.feature_enabled("meso_cycles") and not sig.benchmark)
            else 1.0
        )
        feats = extract_features(
            confidence=sig.confidence,
            direction=sig.direction,
            regime=sig.regime or self._last_regime,
            mtf_trend=ctx.mtf_trend,
            obi=ctx.obi,
            funding_rate=ctx.funding_rate,
            spread_bps=ctx.spread_bps,
            atr=ctx.atr,
            price=ctx.price,
        )
        ctx.ml_features = feats
        if acct.feature_enabled("meta_labeling") and not sig.benchmark:
            prob, scale = acct.meta_labeler.predict_scale(feats)
            ctx.ml_prob, ctx.ml_scale = prob, scale
        else:
            ctx.ml_prob, ctx.ml_scale = None, 1.0

        dec = acct.risk.evaluate(sig, ctx, self.prices)
        if not dec.approved:
            acct.stats["rejected"] += 1
            if acct.id == DEFAULT_ACCOUNT_ID:
                self.stats["rejected"] += 1
            acct.journal.reject(sig, dec.reasons, ctx, dec.checks)
            return

        bet_id = uuid.uuid4().hex
        prefix = "" if acct.id == DEFAULT_ACCOUNT_ID else f"{acct.id}:"
        req = OrderRequest(
            client_id=f"{prefix}entry:{bet_id}",
            symbol=exec_sym,
            instrument=inst,
            side="buy" if sig.direction == "long" else "sell",
            qty=dec.qty,
            ref_price=ctx.price,
            strategy_id=sig.strategy_id,
            bet_id=bet_id,
            reason=sig.thesis[:100],
            maker_preferred=bool(acct.feature_enabled("maker_first") and not sig.benchmark),
            account_id=acct.id,
        )
        res = await self.executor.submit(req)
        if res.qty <= 0:
            acct.stats["rejected"] += 1
            if acct.id == DEFAULT_ACCOUNT_ID:
                self.stats["rejected"] += 1
            acct.journal.reject(sig, [f"exec: {res.reject_reason}"], ctx, dec.checks)
            return

        side = 1 if sig.direction == "long" else -1
        try:
            with self.db.tx():
                acct.journal.open_bet(bet_id, sig, dec, ctx, res.avg_px, res.qty, res.fee, res.slippage_bps)
                acct.pf.open_position(
                    bet_id=bet_id,
                    strategy_id=sig.strategy_id,
                    symbol=sig.symbol,
                    exec_symbol=exec_sym,
                    cluster=cluster,
                    instrument=inst,
                    side=side,
                    qty=res.qty,
                    px=res.avg_px,
                    fee=res.fee,
                    stop_px=dec.stop_px,
                    take_px=dec.take_px,
                    leverage=dec.leverage,
                    horizon_ts=now + sig.horizon_min * 60,
                    ts=now,
                )
                acct.pf.save()
        except ValueError as e:
            acct.stats["rejected"] += 1
            if acct.id == DEFAULT_ACCOUNT_ID:
                self.stats["rejected"] += 1
            acct.journal.reject(sig, [f"portfolio: {e}"], ctx, dec.checks)
            return

        acct.stats["opened"] += 1
        if acct.id == DEFAULT_ACCOUNT_ID:
            self.stats["opened"] += 1
        self.prices[exec_sym] = res.avg_px or ctx.price
        if acct.id == DEFAULT_ACCOUNT_ID:
            await self._notify(
                f"OPEN {sig.symbol} ({sig.direction.upper()}, {inst}) | px={res.avg_px:.4f} | "
                f"sl={dec.stop_px:.4f} | strat={sig.strategy_id} | ai={sig.ai_assisted}"
            )

    def snapshot(self, force: bool = False) -> None:
        now = self.clock()
        mins = self.cfg.monitoring.snapshot_minutes
        for acct in self.accounts.values():
            if acct.enabled or acct.id == DEFAULT_ACCOUNT_ID or force:
                acct.snapshot(self.prices, mins, now, force=force)

    async def cycle(self) -> None:
        self._ctx_cache.clear()
        await self._safe("universe", self.refresh_universe)
        await self._safe("data", self.refresh_data)
        await self._safe("external", self.refresh_external_data)
        await self._safe("marks", self.update_marks)
        for acct in self.accounts.values():
            acct.risk.update_state(self.prices)
            if acct.pf.halted and not acct._halt_notified:
                acct._halt_notified = True
                if acct.id == DEFAULT_ACCOUNT_ID:
                    await self._notify(f"HALT: {acct.pf.halt_reason}")
            elif not acct.pf.halted:
                acct._halt_notified = False
        await self._safe("positions", self.manage_positions)
        await self._safe("copytrading", self.poll_copytrading)
        await self._safe("trade", self.generate_and_trade)
        self.snapshot()
        self.save_all()
        self.stats["cycles"] += 1
        self.last_cycle_ts = self.clock()

    async def run(self, stop: asyncio.Event) -> None:
        interval = self.cfg.monitoring.loop_interval_sec
        while not stop.is_set():
            await self.cycle()
            try:
                await asyncio.wait_for(stop.wait(), timeout=interval)
            except asyncio.TimeoutError:
                pass
        self.snapshot(force=True)
        self.save_all()
