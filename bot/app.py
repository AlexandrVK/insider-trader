"""Запуск бота: S3-восстановление, веб-панель ($PORT + /health), автовыбор биржи, мульти-счётный движок, heartbeat, бэкапы."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import signal
import time
from pathlib import Path
from typing import Callable, Optional

from . import __version__
from .accounts import DEFAULT_ACCOUNT_ID
from .config import Settings
from .db import Database
from .engine import TradingEngine
from .exchange.adapter import CcxtAdapter, ExchangeAdapter
from .exchange.hub import ExchangeHub, NoExchangeAvailable, autoselect, probe_summary
from .logging_setup import setup_logging
from .market.feeds import PriceStream
from .monitoring import heartbeat_loop
from .report import build_accounts_leaderboard, build_daily_delta, build_report
from .storage_s3 import S3SyncManager, is_render, s3_backup_loop
from .supervisor import Supervisor
from .web import run_web_server

log = logging.getLogger("bot.app")


async def build_hub(cfg: Settings, db: Database, stop: asyncio.Event,
                    factory: Optional[Callable[[str], ExchangeAdapter]] = None) -> Optional[ExchangeHub]:
    factory = factory or (lambda i: CcxtAdapter(i, cfg.exchange.timeout_s))
    delay = 5.0
    while not stop.is_set():
        try:
            hub, results = await autoselect(factory, cfg.exchange.candidates, cfg.exchange.probe_symbol, cfg.exchange.timeout_s * 1.5,
                                            cfg.exchange.min_backups, on_event=lambda k, d: db.log_risk_event(k, d),
                                            stop_early=is_render())
            if cfg.exchange.primary != "auto" and not hub.set_primary(cfg.exchange.primary):
                log.warning("заданная primary-биржа не прошла пробу, используется лучшая")
            db.set_meta("exchange_probe", probe_summary(results))
            db.set_meta("exchange_primary", hub.exchange_id)
            return hub
        except NoExchangeAvailable as e:
            log.error("ни одна биржа недоступна, повтор", extra={"error": str(e)[:300], "in_s": delay})
            try:
                await asyncio.wait_for(stop.wait(), timeout=delay)
            except asyncio.TimeoutError:
                pass
            delay = min(delay * 2, 300)
    return None


def _install_signals(loop: asyncio.AbstractEventLoop, stop: asyncio.Event) -> None:
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop.set)
        except (NotImplementedError, RuntimeError):
            signal.signal(sig, lambda *_: loop.call_soon_threadsafe(stop.set))


async def run_bot(cfg: Settings, *, hub_factory=None, clock=time.time, stop: Optional[asyncio.Event] = None,
                  install_signals: bool = True, sleep=asyncio.sleep) -> Optional[TradingEngine]:
    setup_logging(cfg.storage.log_dir, cfg.monitoring.log_level)
    stop = stop or asyncio.Event()
    if install_signals:
        _install_signals(asyncio.get_running_loop(), stop)

    s3_sync = S3SyncManager(cfg.storage.db_path, remote_name="bot.db")
    s3_sync.restore_on_startup()
    db = Database(cfg.storage.db_path)

    state_holder: dict = {"engine": None, "hub": None, "phase": "selecting_exchange"}
    sup = Supervisor(stop)

    def _live_leaderboard(eng: Optional[TradingEngine]) -> list[dict]:
        if eng is None:
            return build_accounts_leaderboard(db, cfg)
        live_eq = {aid: a.equity(eng.prices) for aid, a in eng.accounts.items()}
        live_open = {aid: len(a.pf.positions) for aid, a in eng.accounts.items()}
        lb = build_accounts_leaderboard(db, cfg, live_equities=live_eq, live_open_counts=live_open)
        for row in lb:
            a = eng.accounts.get(row["id"])
            if a is not None:
                row["enabled"] = a.enabled
                row["weight_mode"] = a.weight_mode
                row["features"] = a.features_state()
                row["weights"] = dict(a.pf.allocations)
        return lb

    def payload(account_id: str = DEFAULT_ACCOUNT_ID) -> dict:
        eng: Optional[TradingEngine] = state_holder["engine"]
        hub: Optional[ExchangeHub] = state_holder["hub"]
        aid = (account_id or DEFAULT_ACCOUNT_ID).strip() or DEFAULT_ACCOUNT_ID
        if eng is None:
            return {
                "version": __version__,
                "phase": state_holder["phase"],
                "account_id": DEFAULT_ACCOUNT_ID,
                "active_account": {
                    "id": DEFAULT_ACCOUNT_ID,
                    "name": "Основной — все модули + MetaSelector",
                    "description": "",
                    "enabled": True,
                    "weight_mode": "meta",
                    "fixed_weights": {},
                },
                "accounts": _live_leaderboard(None),
                "initial_capital": cfg.capital.initial_usdt,
                "equity": cfg.capital.initial_usdt,
                "regime": "",
                "features": cfg.features.toggle_dict(),
                "ml": {"active": False, "samples": 0, "min_trades": cfg.features.meta_label_min_trades, "train_acc_pct": 0.0, "last_prob": None, "blocked": 0},
                "vol_targeting": {"btc_annual_vol": 0.0, "vol_scalar": 1.0},
                "storm": {"active": False, "pump_active": False, "btc_ret_12h_pct": 0.0, "btc_ret_72h_pct": 0.0},
                "ai": {
                    "enabled": cfg.ai.enabled,
                    "last_provider": "",
                    "last_model": "",
                    "llm_ok": 0,
                    "llm_fail": 0,
                },
                "s3": s3_sync.status(),
            }
        if aid not in eng.accounts:
            aid = DEFAULT_ACCOUNT_ID
        acct = eng.accounts[aid]
        eq = acct.equity(eng.prices)
        now = time.time()
        open_pos = []
        for p in acct.pf.positions.values():
            mk = eng.prices.get(p.exec_symbol, eng.prices.get(p.symbol, p.entry_px))
            open_pos.append({
                "symbol": p.symbol,
                "instrument": p.instrument,
                "side": "LONG" if p.side > 0 else "SHORT",
                "strategy_id": p.strategy_id,
                "entry_px": round(p.entry_px, 6),
                "mark_px": round(mk, 6),
                "stop_px": round(p.stop_px, 6),
                "take_px": round(p.take_px, 6) if p.take_px else 0,
                "upnl": round(p.unrealized(mk), 2),
                "entry_ts": p.entry_ts,
            })
        strat_pnl = acct.pf.strategy_pnl(eng.prices)
        strategies_view = [
            {
                "id": s.id,
                "weight": acct.pf.weight(s.id),
                "fixed_weight": acct.fixed_weights.get(s.id, 0.0),
                "pnl": strat_pnl.get(s.id, 0.0),
            }
            for s in eng.strategies
        ]
        recent_trades = db.query(
            "SELECT exit_ts, symbol, side, strategy_id, entry_px, exit_px, pnl, fees, exit_reason "
            "FROM bets WHERE status='closed' AND account_id=? ORDER BY exit_ts DESC LIMIT 20",
            (aid,),
        )
        recent_rej = [
            {"ts": r["ts"], "symbol": r["symbol"], "side": r["side"], "strategy_id": r["strategy_id"],
             "reasons": ", ".join(json.loads(r["reasons_json"] or "[]"))}
            for r in db.query(
                "SELECT ts, symbol, side, strategy_id, reasons_json FROM rejected_signals WHERE account_id=? ORDER BY ts DESC LIMIT 15",
                (aid,),
            )
        ]
        recent_ev = [
            {"ts": e["ts"], "kind": e["kind"], "detail": (e["detail_json"] or "")[:160]}
            for e in db.query(
                "SELECT ts, kind, detail_json FROM risk_events WHERE account_id=? ORDER BY ts DESC LIMIT 15",
                (aid,),
            )
        ]
        agg = db.one(
            "SELECT COALESCE(SUM(pnl), 0) AS net_pnl, COALESCE(SUM(fees), 0) AS fees, "
            "COALESCE(SUM(funding), 0) AS funding, COUNT(*) AS n FROM bets WHERE status='closed' AND account_id=?",
            (aid,),
        ) or {"net_pnl": 0.0, "fees": 0.0, "funding": 0.0, "n": 0}
        realized_pnl = float(agg["net_pnl"] or 0.0)
        fees_total = float(agg["fees"] or 0.0) + sum(p.fees_paid for p in acct.pf.positions.values())
        funding_total = float(agg["funding"] or 0.0) + sum(p.funding_paid for p in acct.pf.positions.values())
        gross_pnl = realized_pnl + float(agg["fees"] or 0.0) + float(agg["funding"] or 0.0)
        acct_stats = dict(acct.stats)
        acct_stats["cycles"] = eng.stats["cycles"]
        acct_stats["errors"] = eng.stats["errors"]
        return {
            "version": __version__,
            "phase": "running",
            "account_id": aid,
            "active_account": {
                "id": acct.id,
                "name": acct.name,
                "description": acct.description,
                "enabled": acct.enabled,
                "weight_mode": acct.weight_mode,
                "fixed_weights": dict(acct.fixed_weights),
            },
            "accounts": _live_leaderboard(eng),
            "initial_capital": acct.pf.initial_capital,
            "equity": round(eq, 2),
            "realized_pnl": round(realized_pnl, 2),
            "gross_pnl_before_fees": round(gross_pnl, 2),
            "fees_total": round(fees_total, 2),
            "funding_total": round(funding_total, 2),
            "n_trades": int(agg["n"] or 0),
            "drawdown_pct": round(acct.pf.drawdown(eq) * 100.0, 2),
            "positions": len(open_pos),
            "open_positions": open_pos,
            "strategies": strategies_view,
            "recent_trades": recent_trades,
            "recent_rejected": recent_rej,
            "recent_events": recent_ev,
            "exchange": hub.exchange_id if hub else "",
            "regime": eng._last_regime,
            "v2_regime": eng._last_v2_regime,
            "macro_1d": eng._last_macro_1d,
            "meso": {
                "mkt_funding_7d": round(eng._mkt_funding_7d, 6),
                "vol_compressed": eng._vol_compressed,
                "vol_ratio_7_30": eng._vol_ratio_7_30,
                "vol_ratio_30_90": eng._vol_ratio_30_90,
            },
            "features": acct.features_state(),
            "ml": acct.meta_labeler.status(),
            "vol_targeting": {
                "btc_annual_vol": eng._btc_annual_vol,
                "vol_scalar": eng._btc_vol_scalar_val if acct.feature_enabled("vol_targeting") else 1.0,
            },
            "storm": {
                "active": eng._storm_active,
                "pump_active": eng._pump_active,
                "btc_ret_12h_pct": eng._btc_ret_12h_pct,
                "btc_ret_72h_pct": eng._btc_ret_72h_pct,
            },
            "halted": acct.pf.halted,
            "halt_reason": acct.pf.halt_reason,
            "paused": acct.pf.paused_until > now,
            "stats": acct_stats,
            "ai": {
                "enabled": bool(eng.llm) and acct.feature_enabled("ai_review"),
                "last_provider": eng.llm.last_provider if eng.llm else "",
                "last_model": eng.llm.last_model if eng.llm else "",
                "llm_ok": eng.llm.llm_ok_count if eng.llm else 0,
                "llm_fail": eng.llm.llm_fail_count if eng.llm else 0,
            },
            "s3": s3_sync.status(),
            "tasks": sup.status,
            "last_cycle_ts": eng.last_cycle_ts,
        }

    def render_report(account_id: str = DEFAULT_ACCOUNT_ID) -> str:
        res = build_report(db, cfg, account_id=account_id)
        return Path(res["paths"]["md"]).read_text(encoding="utf-8")

    def build_agent_report(account_id: str = DEFAULT_ACCOUNT_ID) -> dict:
        aid = (account_id or DEFAULT_ACCOUNT_ID).strip() or DEFAULT_ACCOUNT_ID
        st = payload(aid)
        aid = st.get("account_id", DEFAULT_ACCOUNT_ID)
        rep = build_report(db, cfg, account_id=aid)
        md_text = Path(rep["paths"]["md"]).read_text(encoding="utf-8")
        eng: Optional[TradingEngine] = state_holder["engine"]
        trades_50 = db.query(
            "SELECT exit_ts, symbol, instrument, side, strategy_id, ai_assisted, regime, entry_px, exit_px, pnl, pnl_pct, fees, funding, mae_pct, mfe_pct, exit_reason "
            "FROM bets WHERE status='closed' AND account_id=? ORDER BY exit_ts DESC LIMIT 50",
            (aid,),
        )
        leaderboard = _live_leaderboard(eng)
        live_eq = {k: a.equity(eng.prices) for k, a in eng.accounts.items()} if eng else None
        live_open = {k: len(a.pf.positions) for k, a in eng.accounts.items()} if eng else None
        delta_24h = build_daily_delta(
            db,
            cfg,
            account_id=aid,
            live_equities=live_eq,
            live_open_positions=st.get("open_positions") or [],
            live_open_counts=live_open,
        )
        if eng is not None:
            for row in delta_24h.get("arena", []):
                a = eng.accounts.get(row["id"])
                if a is not None:
                    row["enabled"] = a.enabled
        return {
            "version": __version__,
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "account_id": aid,
            "status": st,
            "leaderboard": leaderboard,
            "delta_24h": delta_24h,
            "report": {
                "verdict_category": rep["verdict_category"],
                "verdict": rep["verdict"],
                "return_pct": round(rep["return_pct"], 4),
                "days": round(rep["days"], 3),
                "strategy_stats": rep["stats"],
            },
            "source_ranking": eng.sources.ranking() if eng else [],
            "recent_trades_50": trades_50,
            "report_markdown": md_text,
        }

    def handle_feature(name: str, enabled: bool, account_id: str = DEFAULT_ACCOUNT_ID) -> dict:
        eng: Optional[TradingEngine] = state_holder["engine"]
        if eng is None:
            valid = cfg.features.toggle_dict()
            if name not in valid:
                raise ValueError(f"неизвестная технология: {name}")
            setattr(cfg.features, name, bool(enabled))
            state = cfg.features.toggle_dict()
            db.set_meta("features_json", json.dumps(state, ensure_ascii=False))
            return state
        return eng.set_feature(name, enabled, account_id=account_id)

    def handle_weights(account_id: str, weight_mode: str, weights: Optional[dict] = None) -> dict:
        eng: Optional[TradingEngine] = state_holder["engine"]
        if eng is None:
            raise ValueError("движок ещё запускается")
        return eng.set_account_weights(account_id, weight_mode, weights)

    def handle_cmd(action: str, account_id: str = DEFAULT_ACCOUNT_ID, extra: Optional[dict] = None) -> str:
        eng: Optional[TradingEngine] = state_holder["engine"]
        if action == "backup":
            ok = s3_sync.backup_now(db, force=True)
            return "бэкап выполнен" if ok else "S3 отключён или ошибка бэкапа"
        if eng is None:
            return "движок ещё запускается"
        acct = eng.get_account(account_id)
        if action == "pause":
            acct.pf.paused_until = time.time() + 365 * 86400
            acct.pf.pause_reason = "ручная пауза через веб-панель"
            acct.pf.save()
            return f"счёт {acct.id} поставлен на паузу"
        if action == "resume":
            acct.pf.paused_until = 0.0
            acct.pf.pause_reason = ""
            acct.pf.save()
            return f"счёт {acct.id}: работа продолжена"
        if action == "reset_halt":
            acct.risk.reset_halt(eng.prices)
            acct.pf.save()
            return f"счёт {acct.id}: риск-стоп и пауза сброшены"
        if action == "toggle_account":
            enabled = bool((extra or {}).get("enabled", not acct.enabled))
            eng.set_account_enabled(acct.id, enabled)
            return f"счёт {acct.id}: {'включён' if enabled else 'выключен'}"
        raise ValueError(f"неизвестная команда: {action}")

    web_enabled = is_render() or os.getenv("WEB_ENABLED", "true").lower() in ("1", "true", "yes")
    tasks: list[asyncio.Task] = []
    if web_enabled:
        tasks.append(asyncio.create_task(sup.supervise(
            "web",
            lambda: run_web_server(
                stop,
                payload,
                render_report,
                handle_cmd,
                feature_fn=handle_feature,
                agent_report_fn=build_agent_report,
                weights_fn=handle_weights,
            ),
        )))

    hub = await build_hub(cfg, db, stop, hub_factory)
    if hub is None:
        stop.set()
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        db.close()
        return None

    engine = TradingEngine(cfg, db, hub, clock, sleep=sleep)
    state_holder.update({"engine": engine, "hub": hub, "phase": "running"})

    async def ws_manager():
        if not cfg.exchange.use_websocket:
            return
        while not stop.is_set() and not engine.universe:
            await asyncio.sleep(1)
        if stop.is_set():
            return
        stream = PriceStream(hub.exchange_id, list(engine.universe.symbols))
        engine.md.stream = stream
        await stream.run(stop)

    tasks.extend([
        asyncio.create_task(sup.supervise("engine", lambda: engine.run(stop))),
        asyncio.create_task(sup.supervise("heartbeat", lambda: heartbeat_loop(stop, cfg.storage.heartbeat_file,
                                                                              cfg.monitoring.heartbeat_sec, payload))),
        asyncio.create_task(sup.supervise("s3_backup", lambda: s3_backup_loop(stop, s3_sync, db, interval_sec=3600.0))),
        asyncio.create_task(sup.supervise("websocket", ws_manager)),
    ])

    await stop.wait()
    for t in tasks:
        t.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    engine.snapshot(force=True)
    engine.save_all()
    s3_sync.backup_now(db)
    await hub.close()
    db.close()
    return engine
