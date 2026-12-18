import pytest

from bot.analysis.ai import AIAnalystSuite, LLMProvider, local_lexicon_sentiment
from bot.backtest.walkforward import run_backtest, walk_forward_validate
from bot.config import Settings
from bot.copytrading.hyperliquid import HyperliquidCopySource, _iter_leaderboard_rows, wilson_lower_bound
from bot.db import Database
from bot.exchange.fake import FakeExchange
from bot.execution.base import OrderRequest
from bot.execution.paper import PaperExecutor
from bot.journal import Journal
from bot.market.indicators import bollinger, detect_regime, macd, rsi
from bot.ml.meta_labeler import MetaLabeler, extract_features
from bot.models import MarketContext, OrderBook, Signal
from bot.portfolio import Portfolio
from bot.report import build_report, evaluate_verdict, trade_stats
from bot.risk import RiskEngine
from bot.signals.aggregator import ConfidenceCalibrator, SignalAggregator
from bot.simulate import sim_settings, simulate
from bot.sources.registry import SourceRegistry
from bot.storage_s3 import S3SyncManager
from bot.strategies.baseline import EmaTrendStrategy
from bot.strategies.meta_selector import CUSUMDetector, MetaSelector, deflated_sharpe_ratio


@pytest.mark.asyncio
async def test_stage1_simulation_and_recovery(tmp_path):
    cfg = sim_settings(Settings())
    db_path = str(tmp_path / "sim.db")
    cfg.storage.db_path = db_path
    db = Database(db_path)
    eng, clk = await simulate(cfg, days=2.0, step_sec=600, db=db)
    assert eng.stats["cycles"] > 0
    assert eng.stats["errors"] == 0
    rep = build_report(db, cfg, str(tmp_path / "reports"), now=clk.now)
    assert rep["verdict_category"] == "не доказано"


@pytest.mark.asyncio
async def test_stage2_indicators_walkforward_and_meta():
    fake = FakeExchange(seed=5, days=35)
    candles = await fake.fetch_ohlcv("BTC/USDT", "1h", limit=600)
    assert 0 <= rsi([c.c for c in candles])[-1] <= 100
    assert detect_regime(candles) in ("trend", "flat", "high_vol", "panic")
    bt = run_backtest(EmaTrendStrategy(10, 30, "1h"), "BTC/USDT", candles)
    assert bt.trades >= 0
    wf = walk_forward_validate(lambda p: EmaTrendStrategy(p["f"], p["s"], "1h"),
                               [{"f": 10, "s": 30}, {"f": 20, "s": 50}], "BTC/USDT", candles, 220, 100)
    assert wf["folds"] >= 2

    db = Database(":memory:")
    ms = MetaSelector(db, ["ema_trend", "rsi_mean_rev", "flat"])
    w = ms.update_weights(regime="trend", force=True)
    assert abs(sum(w.values()) - 1.0) < 1e-3
    det = CUSUMDetector(threshold=3.0, drift=0.2)
    for _ in range(5):
        det.update(-1.0, 100.0)
    assert det.degraded
    assert deflated_sharpe_ratio([1.0, 1.2, 0.9, 1.1, 1.3], n_trials=1) > 0.5


def test_stage3_ai_fallback_and_aggregator():
    d, conf, _ = local_lexicon_sentiment(["Bitcoin ETF approved with massive inflows", "Institutional adoption rally"])
    assert d == "long" and conf > 0.5

    suite = AIAnalystSuite(llm=None)
    s_news = suite.analyze_news("BTC/USDT", ["Exchange hack and exploit reported", "SEC lawsuit ban"], ["coindesk_rss"])
    assert s_news.direction == "short"
    s_critic = suite.risk_critic("BTC/USDT", "long", ["Exchange hack and exploit reported", "SEC lawsuit ban"])
    assert s_critic.direction == "flat"

    cal = ConfidenceCalibrator()
    for _ in range(10):
        cal.record(0.7, True)
    assert cal.calibrate(0.7) > 0.6

    agg = SignalAggregator(cal)
    base = Signal(strategy_id="ema_trend", symbol="BTC/USDT", direction="long", confidence=0.6)
    assert agg.aggregate(base, [s_critic]) is None


def test_stage4_source_registry():
    db = Database(":memory:")
    reg = SourceRegistry(db)
    reg.register_defaults()
    assert reg.can_request("coindesk_rss")
    assert not reg.is_duplicate("Bitcoin surges past 70000 after ETF inflows")
    assert reg.is_duplicate("Bitcoin surges past 70000 after ETF inflows!")
    reg.record_outcome("coindesk_rss", "ETH/USDT", 1, 60, 2.5, 1.0)
    w = reg.sample_weights(seed=1)
    assert abs(sum(w.values()) - 1.0) < 0.02
    assert len(reg.ranking()) >= 5


def test_stage5_copytrading_scoring():
    assert wilson_lower_bound(16, 20) > 0.55
    src = HyperliquidCopySource()
    assert src.score_trader_history(18, 20, market_baseline=0.5) > 0.6
    assert src.score_trader_history(18, 20, market_baseline=0.95) < 0.35
    payload = b'{"leaderboardRows":[{"ethAddress":"0x1","accountValue":"100000"},{"ethAddress":"0x2","accountValue":"250000"}]}'
    chunks = [payload[i:i + 17] for i in range(0, len(payload), 17)]
    rows = list(_iter_leaderboard_rows(chunks))
    assert [r["ethAddress"] for r in rows] == ["0x1", "0x2"]


def test_stage6_verdict_thresholds():
    cfg = Settings()
    good_rows = [{"pnl": 25.0 if i % 3 else -10.0, "fees": 1.0, "mae_pct": -0.5, "mfe_pct": 1.2} for i in range(120)]
    st = trade_stats(good_rows)
    cat, _ = evaluate_verdict(st, days=50.0, dd_pct=6.0, cfg=cfg)
    assert cat == "статистически подтверждено"
    cat_small, _ = evaluate_verdict(st, days=10.0, dd_pct=6.0, cfg=cfg)
    assert cat_small == "не доказано"


def test_compact_s3_snapshot_strips_candles(tmp_path):
    import sqlite3
    db_path = tmp_path / "test.db"
    db = Database(db_path)
    db.set_meta("keep_me", "yes")
    db.executemany(
        "INSERT INTO candles (exchange, symbol, timeframe, ts, o, h, l, c, v) VALUES (?,?,?,?,?,?,?,?,?)",
        [("bybit", "BTC/USDT", "1h", i * 3600000, 100.0, 101.0, 99.0, 100.5, 10.0) for i in range(500)],
    )
    raw = S3SyncManager._compact_snapshot_bytes(db_path, db=db)
    out = tmp_path / "restored.db"
    out.write_bytes(raw)
    con = sqlite3.connect(str(out))
    try:
        assert con.execute("SELECT COUNT(*) FROM candles").fetchone()[0] == 0
        assert con.execute("SELECT value FROM meta WHERE key='keep_me'").fetchone()[0] == "yes"
    finally:
        con.close()
    # В живой БД свечи не удалены
    assert db.one("SELECT COUNT(*) AS n FROM candles")["n"] == 500
    db.close()


@pytest.mark.asyncio
async def test_stages_abc_risk_maker_and_meta_labeler(tmp_path):
    cfg = Settings()
    db = Database(tmp_path / "abc.db")
    pf = Portfolio(db, 10000.0, {"ema_trend": 0.5, "funding_carry": 0.5})
    risk = RiskEngine(cfg, pf, Journal(db))

    # 1. Fee-edge filter блокирует сделку с малым ATR относительно издержек
    sig = Signal(strategy_id="ema_trend", symbol="BTC/USDT", direction="long", confidence=0.6, stop_atr_mult=2.0, take_atr_mult=2.0)
    tiny_atr_ctx = MarketContext(symbol="BTC/USDT", price=100000.0, atr=30.0, spread_bps=5.0, data_age_sec=1.0, depth_usd=500000.0, instrument="spot")
    dec_low = risk.evaluate(sig, tiny_atr_ctx, {"BTC/USDT": 100000.0})
    assert not dec_low.approved and any("low_edge_to_cost" in r for r in dec_low.reasons)

    # 2. OBI filter блокирует лонг в сильную стену продавцов
    wall_ctx = MarketContext(symbol="BTC/USDT", price=100000.0, atr=1500.0, spread_bps=2.0, data_age_sec=1.0, depth_usd=500000.0, instrument="spot", obi=-0.8)
    dec_obi = risk.evaluate(sig, wall_ctx, {"BTC/USDT": 100000.0})
    assert not dec_obi.approved and any("adverse_obi" in r for r in dec_obi.reasons)

    # 3. Sign-aware funding: высокий положительный фандинг разрешён для SHORT (мы получаем фандинг), но запрещён для LONG
    sh_sig = Signal(strategy_id="funding_carry", symbol="BTC/USDT", direction="short", confidence=0.65, stop_atr_mult=2.0, take_atr_mult=3.0)
    fund_ctx = MarketContext(symbol="BTC/USDT", price=100000.0, atr=1500.0, spread_bps=2.0, data_age_sec=1.0, depth_usd=500000.0, instrument="perp", funding_rate=0.002)
    assert risk.evaluate(sh_sig, fund_ctx, {"BTC/USDT": 100000.0}).approved
    lg_sig = Signal(strategy_id="funding_carry", symbol="BTC/USDT", direction="long", confidence=0.65, stop_atr_mult=2.0, take_atr_mult=3.0)
    assert not risk.evaluate(lg_sig, fund_ctx, {"BTC/USDT": 100000.0}).approved

    # 4. Maker-First исполнение использует maker-комиссию
    ob = OrderBook(ts=1.0, bids=[(99.9, 100.0)], asks=[(100.1, 100.0)])
    async def book_fn(_s): return ob
    async def no_sleep(_t): return None
    ex = PaperExecutor(db, book_fn, cfg.execution, sleep=no_sleep)
    res = await ex.submit(OrderRequest(client_id="m1", symbol="BTC/USDT", instrument="perp", side="buy", qty=1.0, ref_price=100.0, strategy_id="ema_trend", bet_id="b1", maker_preferred=True))
    assert res.status == "filled" and res.fills[0].liquidity == "maker" and abs(res.avg_px - 99.9) < 1e-6

    # 5. Meta-Labeler (Этап C) обучается и разделяет сильные/слабые контексты
    ml = MetaLabeler(min_trades=20)
    X, y = [], []
    for i in range(40):
        good = i % 2 == 0
        f = extract_features(
            confidence=0.75 if good else 0.45, direction="long", regime="trend" if good else "flat",
            mtf_trend=1 if good else -1, obi=0.4 if good else -0.4, funding_rate=0.0,
            spread_bps=2.0, atr=1000.0, price=100000.0,
        )
        X.append(f)
        y.append(1 if good else 0)
    assert ml.fit(X, y) and ml.active and ml.train_acc >= 90.0
    p_good, sc_good = ml.predict_scale(X[0])
    p_bad, sc_bad = ml.predict_scale(X[1])
    assert p_good > 0.7 and sc_good > 0.8
    assert p_bad < 0.3 and sc_bad == 0.0
    db.close()


def test_persistence_across_compact_s3_restart(tmp_path):
    db_path = tmp_path / "live.db"
    db1 = Database(db_path)
    # 1) Галочки технологий
    db1.set_meta("features_json", '{"regime_gating": false, "meta_labeling": true}')
    # 2) Калибратор уверенности
    cal1 = ConfidenceCalibrator()
    for _ in range(8):
        cal1.record(0.72, True)
    cal1.save_to_db(db1)
    # 3) Thompson Sampling источников
    reg1 = SourceRegistry(db1)
    reg1.register_defaults()
    for _ in range(5):
        reg1.record_outcome("coindesk_rss", "BTC/USDT", 1, 60, 2.0, 0.5)
    # 4) Телеметрия LLM
    llm1 = LLMProvider()
    llm1.attach_db(db1)
    llm1.last_provider, llm1.last_model, llm1.llm_ok_count = "Groq", "llama-3.3-70b", 7
    llm1._save_stats()

    # Имитируем компактный S3-бэкап + восстановление в новую чистую БД после рестарта Render
    raw = S3SyncManager._compact_snapshot_bytes(db_path, db=db1)
    db1.close()

    restored_path = tmp_path / "restored.db"
    restored_path.write_bytes(raw)
    db2 = Database(restored_path)

    assert '"regime_gating": false' in (db2.get_meta("features_json") or "")
    cal2 = ConfidenceCalibrator()
    cal2.load_from_db(db2)
    assert cal2.calibrate(0.72) > 0.65

    reg2 = SourceRegistry(db2)
    reg2.register_defaults()
    assert reg2.sources["coindesk_rss"].alpha == 7.0  # 2.0 prior + 5 hits

    llm2 = LLMProvider()
    llm2.attach_db(db2)
    assert llm2.last_provider == "Groq" and llm2.last_model == "llama-3.3-70b" and llm2.llm_ok_count == 7
    db2.close()


@pytest.mark.asyncio
async def test_timers_and_meta_rebalance_persist_across_restart(tmp_path):
    from bot.engine import TradingEngine

    db_path = tmp_path / "timers.db"
    now = [1_800_000_000.0]
    clk = lambda: now[0]
    cfg = sim_settings(Settings())
    cfg.storage.db_path = str(db_path)

    db1 = Database(db_path)
    fake = FakeExchange(seed=7, days=10, clock=clk)
    eng1 = TradingEngine(cfg, db1, fake, clock=clk)
    eng1.set_account_weights("main", "meta")

    # 1) Первичный ребаланс MetaSelector + таймеры сканеров и снимка
    w1 = eng1.meta.update_weights(regime="trend")
    assert eng1.meta.last_rebalance_ts == now[0]
    eng1._last_xsec_ts = now[0]
    eng1._save_timer("timer:last_xsec_ts", now[0])
    eng1._last_funding_scan_ts = now[0]
    eng1._save_timer("timer:last_funding_scan_ts", now[0])
    eng1.snapshot()
    reb_before = db1.one("SELECT COUNT(*) AS n FROM risk_events WHERE kind='meta_rebalance' AND account_id='main'")["n"]
    snaps_before = db1.one("SELECT COUNT(*) AS n FROM snapshots WHERE account_id='main'")["n"]
    snaps_total_before = db1.one("SELECT COUNT(*) AS n FROM snapshots")["n"]
    assert reb_before == 1 and snaps_before == 1 and snaps_total_before == len(eng1.accounts)

    # Компактный S3-бэкап + восстановление через 10 минут
    raw = S3SyncManager._compact_snapshot_bytes(db_path, db=db1)
    db1.close()

    now[0] += 600.0
    restored_path = tmp_path / "timers_restored.db"
    restored_path.write_bytes(raw)
    db2 = Database(restored_path)
    eng2 = TradingEngine(cfg, db2, fake, clock=clk)

    # После рестарта веса и таймеры восстановлены, лишнего ребаланса и снимка нет
    assert eng2.meta.weights == w1
    assert eng2.pf.allocations == w1
    assert eng2.meta.last_rebalance_ts == now[0] - 600.0
    assert eng2._last_xsec_ts == now[0] - 600.0
    assert eng2._last_funding_scan_ts == now[0] - 600.0
    assert eng2._last_snapshot == now[0] - 600.0

    w2 = eng2.meta.update_weights(regime="trend")
    assert w2 == w1
    assert db2.one("SELECT COUNT(*) AS n FROM risk_events WHERE kind='meta_rebalance' AND account_id='main'")["n"] == reb_before

    eng2.snapshot()
    assert db2.one("SELECT COUNT(*) AS n FROM snapshots WHERE account_id='main'")["n"] == snaps_before
    assert db2.one("SELECT COUNT(*) AS n FROM snapshots")["n"] == snaps_total_before

    # Через 3+ дня ребаланс снова срабатывает, а изменение набора стратегий сбрасывает старые веса
    now[0] += cfg.strategies.rebalance_days * 86400.0 + 10.0
    eng2.meta.update_weights(regime="trend")
    assert db2.one("SELECT COUNT(*) AS n FROM risk_events WHERE kind='meta_rebalance' AND account_id='main'")["n"] == reb_before + 1

    ms_changed = MetaSelector(db2, ["ema_trend", "flat"], clock=clk)
    assert ms_changed.last_rebalance_ts == 0.0
    db2.close()


def test_web_strict_json_sanitizes_nan_and_inf():
    import json
    from bot.web import _strict_json_dumps

    payload = {
        "strategy_stats": {
            "macd_trend": {
                "n": 2,
                "ci_lo": float("nan"),
                "ci_hi": float("nan"),
                "profit_factor": float("inf"),
                "neg_inf": float("-inf"),
                "sharpe": 1.25,
            }
        },
        "list_vals": [1.0, float("nan"), float("inf")],
        "text_keeps_word": "ci_lo: NaN Infinity",
    }
    raw = _strict_json_dumps(payload)

    def _reject_nonstandard(token: str):
        raise ValueError(f"Non-standard JSON token: {token}")

    parsed = json.loads(raw, parse_constant=_reject_nonstandard)
    st = parsed["strategy_stats"]["macd_trend"]
    assert st["ci_lo"] is None and st["ci_hi"] is None
    assert st["profit_factor"] is None and st["neg_inf"] is None
    assert st["sharpe"] == 1.25
    assert parsed["list_vals"] == [1.0, None, None]
    assert parsed["text_keeps_word"] == "ci_lo: NaN Infinity"


def test_web_panel_contains_tooltips_for_all_features(tmp_path):
    import re
    import shutil
    import subprocess
    from bot.config import FeaturesCfg
    from bot.web import PANEL_HTML

    assert 'id="ftip"' in PANEL_HTML
    assert "showTip(" in PANEL_HTML
    assert 'id="acctSel"' in PANEL_HTML
    assert 'id="lb"' in PANEL_HTML
    assert 'id="wMode"' in PANEL_HTML
    assert "saveWeights(" in PANEL_HTML
    for key in FeaturesCfg().toggle_dict():
        assert f"'{key}'" in PANEL_HTML
    # Проверка валидности встроенного JS (защита от ошибок экранирования кавычек в тройной строке)
    m = re.search(r"<script>(.*)</script>", PANEL_HTML, re.S)
    assert m is not None
    if shutil.which("node"):
        js_file = tmp_path / "panel.js"
        js_file.write_text(m.group(1), encoding="utf-8")
        res = subprocess.run(["node", "--check", str(js_file)], capture_output=True, text=True)
        assert res.returncode == 0, f"JS syntax error in PANEL_HTML:\n{res.stderr}"


def test_v2_to_v3_migration_preserves_main_and_starts_new_accounts_clean(tmp_path):
    import json
    import sqlite3
    from bot.engine import TradingEngine
    from bot.report import build_accounts_leaderboard

    db_path = tmp_path / "legacy_v2.db"
    con = sqlite3.connect(str(db_path))
    con.executescript(
        """
        CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
        CREATE TABLE candles (exchange TEXT NOT NULL, symbol TEXT NOT NULL, timeframe TEXT NOT NULL, ts INTEGER NOT NULL,
            o REAL, h REAL, l REAL, c REAL, v REAL, PRIMARY KEY (exchange, symbol, timeframe, ts));
        CREATE TABLE orders (id TEXT PRIMARY KEY, client_id TEXT NOT NULL UNIQUE, ts REAL, symbol TEXT, instrument TEXT,
            side TEXT, type TEXT, qty REAL, status TEXT, strategy_id TEXT, bet_id TEXT, reason TEXT, req_json TEXT);
        CREATE TABLE fills (id TEXT PRIMARY KEY, order_id TEXT, ts REAL, symbol TEXT, side TEXT, price REAL, qty REAL,
            fee REAL, slippage_bps REAL, ref_price REAL, liquidity TEXT);
        CREATE TABLE positions (id TEXT PRIMARY KEY, bet_id TEXT, strategy_id TEXT, symbol TEXT, exec_symbol TEXT,
            cluster TEXT, instrument TEXT, side INTEGER, qty REAL, entry_px REAL, entry_ts REAL, stop_px REAL,
            take_px REAL, margin REAL, leverage REAL, fees_paid REAL, funding_paid REAL, mae_px REAL, mfe_px REAL,
            horizon_ts REAL, status TEXT, last_funding_ts REAL, close_ts REAL, close_px REAL, exit_reason TEXT, realized_pnl REAL);
        CREATE TABLE portfolio_state (id INTEGER PRIMARY KEY, cash REAL, initial_capital REAL, peak_equity REAL,
            halted INTEGER, halt_reason TEXT, paused_until REAL, pause_reason TEXT, day_start_ts REAL,
            day_start_equity REAL, week_start_ts REAL, week_start_equity REAL, updated_ts REAL);
        CREATE TABLE bets (id TEXT PRIMARY KEY, ts REAL, symbol TEXT, instrument TEXT, side TEXT, strategy_id TEXT,
            strategy_version TEXT, benchmark INTEGER, ai_assisted INTEGER DEFAULT 0, signals_json TEXT, source_ids_json TEXT,
            regime TEXT, entry_px REAL, stop_px REAL, take_px REAL, horizon_min INTEGER, qty REAL, notional REAL, fees REAL,
            slippage_bps REAL, rationale TEXT, status TEXT, exit_px REAL, exit_ts REAL, exit_reason TEXT, pnl REAL,
            pnl_pct REAL, mae_pct REAL, mfe_pct REAL, funding REAL);
        CREATE TABLE rejected_signals (id TEXT PRIMARY KEY, ts REAL, strategy_id TEXT, symbol TEXT, side TEXT,
            reasons_json TEXT, signal_json TEXT, context_json TEXT);
        CREATE TABLE snapshots (ts REAL PRIMARY KEY, equity REAL, cash REAL, exposure REAL, drawdown REAL, strategy_pnl_json TEXT);
        CREATE TABLE risk_events (id TEXT PRIMARY KEY, ts REAL, kind TEXT, detail_json TEXT);
        CREATE TABLE source_evals (id TEXT PRIMARY KEY, source_id TEXT, ts REAL, symbol TEXT, direction INTEGER,
            horizon_min INTEGER, forward_ret_pct REAL, btc_ret_pct REAL, adj_ret_pct REAL, hit INTEGER);
        """
    )
    now_ts = 1_796_000_000.0
    con.execute("INSERT INTO meta VALUES ('schema_version', '2')")
    con.execute("INSERT INTO meta VALUES ('features_json', ?)", (json.dumps({"obi_filter": False}),))
    con.execute(
        "INSERT INTO portfolio_state VALUES (1, 9850.5, 10000.0, 10020.0, 0, '', 0.0, '', ?, 10000.0, ?, 10000.0, ?)",
        (now_ts - 3600, now_ts - 86400, now_ts),
    )
    con.execute(
        "INSERT INTO positions VALUES ('p1','b_open','macd_trend','BTC/USDT','BTC/USDT:USDT','c1','perp',-1,0.01,60000.0,?,62000.0,57000.0,300.0,2.0,0.3,0.0,60000.0,60000.0,?,'open',?,0.0,0.0,'',0.0)",
        (now_ts - 1800, now_ts + 86400, now_ts - 1800),
    )
    con.execute(
        "INSERT INTO bets VALUES ('b_open',?,'BTC/USDT','perp','short','macd_trend','1.0',0,1,'{}','[]','trend',60000.0,62000.0,57000.0,1440,0.01,600.0,0.3,1.0,'test','open',NULL,NULL,NULL,NULL,NULL,NULL,NULL,0.0)",
        (now_ts - 1800,),
    )
    con.execute(
        "INSERT INTO bets VALUES ('b_closed',?,'ETH/USDT','spot','long','macd_trend','1.0',0,1,'{}','[]','trend',2000.0,1900.0,2200.0,1440,0.1,200.0,0.4,1.0,'test','closed',2080.0,?,'take_profit',7.6,3.8,-0.5,4.1,0.0)",
        (now_ts - 7200, now_ts - 3600),
    )
    con.execute("INSERT INTO snapshots VALUES (?, 9990.5, 9850.5, 600.0, 0.003, '{}')", (now_ts - 900,))
    con.commit()
    con.close()

    # Открываем через v3 Database + TradingEngine -> срабатывает однократный чистый старт Арены v3.0
    clk = lambda: now_ts
    cfg = sim_settings(Settings())
    db = Database(db_path)
    fake = FakeExchange(seed=3, days=10, clock=clk)
    eng = TradingEngine(cfg, db, fake, clock=clk)

    # 1) Чистый старт v3.0: созданы 5 новых счетов, каждый с $10,000 и 0 сделок
    assert len(eng.accounts) == 5
    assert db.get_meta("arena_generation") == "v3_alpha_clean"
    for aid, acct in eng.accounts.items():
        assert abs(acct.pf.cash - 10000.0) < 1e-6
        assert len(acct.pf.positions) == 0
        assert db.one("SELECT COUNT(*) AS n FROM bets WHERE account_id=?", (aid,))["n"] == 0
        assert db.one("SELECT COUNT(*) AS n FROM snapshots WHERE account_id=?", (aid,))["n"] == 0

    # 2) Изоляция ручных настроек и весов между счетами + сохранение через S3-бэкап (повторный рестарт НЕ сбрасывает!)
    eng.set_feature("meso_cycles", False, account_id="alpha_core_base")
    eng.set_account_weights("alpha_core_base", "fixed", {"vol_squeeze_breakout": 0.7, "cross_sectional_momentum": 0.3})
    assert eng.feature_enabled("meso_cycles", "alpha_core_base") is False
    assert eng.feature_enabled("meso_cycles", "main") is True
    assert eng.feature_enabled("ai_review", "alpha_with_ai") is True
    assert eng.feature_enabled("ai_review", "main") is False
    assert eng.feature_enabled("copytrading", "copytrading_live") is True
    assert abs(eng.accounts["alpha_core_base"].fixed_weights["vol_squeeze_breakout"] - 0.7) < 1e-3

    # Симулируем изменение капитала на main и проверяем, что после S3-рестарта оно СОХРАНЯЕТСЯ
    eng.main.pf.cash = 10125.5
    eng.main.pf.save()
    lb = build_accounts_leaderboard(db, cfg)
    assert len(lb) == 5

    raw = S3SyncManager._compact_snapshot_bytes(db_path, db=db)
    db.close()

    restored_path = tmp_path / "restored_v3.db"
    restored_path.write_bytes(raw)
    db2 = Database(restored_path)
    eng2 = TradingEngine(cfg, db2, fake, clock=clk)
    assert abs(eng2.main.pf.cash - 10125.5) < 1e-6
    assert eng2.feature_enabled("meso_cycles", "alpha_core_base") is False
    assert abs(eng2.accounts["alpha_core_base"].fixed_weights["vol_squeeze_breakout"] - 0.7) < 1e-3
    db2.close()


@pytest.mark.asyncio
async def test_multi_account_arena_shared_feed_and_reports(tmp_path):
    cfg = sim_settings(Settings())
    db_path = str(tmp_path / "arena.db")
    cfg.storage.db_path = db_path
    db = Database(db_path)
    eng, clk = await simulate(cfg, days=2.5, step_sec=1800, seed=11, db=db)
    assert eng.stats["errors"] == 0
    assert len(eng.accounts) == 5
    # У каждого счёта свои снимки
    for aid in eng.accounts:
        cnt = db.one("SELECT COUNT(*) AS n FROM snapshots WHERE account_id=?", (aid,))["n"]
        assert cnt > 0
    # Отчёт содержит сводку арены из 5 счетов
    rep = build_report(db, cfg, str(tmp_path / "reports"), now=clk.now, account_id="alpha_core_base")
    assert rep["account_id"] == "alpha_core_base"
    assert len(rep["leaderboard"]) == 5
    md_text = open(rep["paths"]["md"], encoding="utf-8").read()
    assert "Сравнение виртуальных счетов (Арена)" in md_text
    assert "`alpha_core_base`" in md_text and "`main`" in md_text
    db.close()


@pytest.mark.asyncio
async def test_v3_vol_squeeze_cycles_indirect_maker_tp_and_circuit_breaker(tmp_path):
    from bot.market.indicators import detect_macro_1d, detect_v2_regime, detect_vol_compression_cycle
    from bot.models import Candle
    from bot.strategies.pool import VolSqueezeBreakoutStrategy

    # 1) VolSqueezeBreakoutStrategy: после периода сжатия волатильности генерирует пробойный сигнал с потоком
    candles = []
    px = 100.0
    # 70 баров умеренной волатильности, затем 25 баров сильного сжатия, затем пробой вверх с сильным закрытием
    for i in range(70):
        step = 1.5 if (i % 2 == 0) else -1.5
        o = px
        c = px + step
        candles.append(Candle(i * 3600_000, o, max(o, c) + 1.0, min(o, c) - 1.0, c, 1000.0))
        px = c
    for i in range(70, 95):
        o = px
        c = px + (0.05 if i % 2 == 0 else -0.05)
        candles.append(Candle(i * 3600_000, o, max(o, c) + 0.05, min(o, c) - 0.05, c, 1000.0))
        px = c
    # Пробойная свеча вверх с закрытием у самого максимума (flow ~ +0.95)
    candles.append(Candle(95 * 3600_000, px, px + 3.0, px - 0.1, px + 2.95, 5000.0))

    strat = VolSqueezeBreakoutStrategy()
    sig = strat.generate("SOL/USDT", candles, now=95 * 3600.0)
    assert sig is not None and sig.direction == "long" and sig.strategy_id == "vol_squeeze_breakout"
    assert detect_v2_regime(candles) in ("LOW_VOL_RANGE", "TRENDING", "HIGH_VOL_SPIKE", "TRANSITIONAL")

    # 2) detect_macro_1d: падение на -20% за 7 дней -> macro_stress
    d_cs = [Candle(i * 86400_000, 100.0, 101.0, 99.0, 100.0, 1000.0) for i in range(60)]
    d_cs.append(Candle(60 * 86400_000, 100.0, 100.0, 78.0, 80.0, 5000.0))
    assert detect_macro_1d(d_cs) == "macro_stress"
    comp, vr1, vr2 = detect_vol_compression_cycle(candles, d_cs)
    assert isinstance(comp, bool) and vr1 > 0 and vr2 > 0

    # 3) RiskEngine v3: indirect_filters (basis & flow), max_same_dir_positions=2, circuit breaker
    cfg = Settings()
    db = Database(tmp_path / "v3_risk.db")
    now = [1_800_000_000.0]
    pf = Portfolio(db, 10000.0, {"vol_squeeze_breakout": 0.6, "cross_sectional_momentum": 0.4}, clock=lambda: now[0])
    risk = RiskEngine(cfg, pf, Journal(db, clock=lambda: now[0]), clock=lambda: now[0])

    s_lg = Signal(strategy_id="vol_squeeze_breakout", symbol="SOL/USDT", direction="long", confidence=0.62, stop_atr_mult=2.2, take_atr_mult=4.8)
    # Перегретый базис (> 25 bps) блокируется indirect_filters
    ctx_basis = MarketContext(symbol="SOL/USDT", price=100.0, atr=2.0, spread_bps=2.0, data_age_sec=1.0, depth_usd=500000.0, instrument="perp", obi=0.1, basis_bps=35.0)
    dec_b = risk.evaluate(s_lg, ctx_basis, {"SOL/USDT": 100.0})
    assert not dec_b.approved and any("indirect_overheated_basis" in r for r in dec_b.reasons)

    # Встречный поток (obi = -0.50 < -0.45) блокируется indirect_filters
    ctx_flow = MarketContext(symbol="SOL/USDT", price=100.0, atr=2.0, spread_bps=2.0, data_age_sec=1.0, depth_usd=500000.0, instrument="perp", obi=-0.50, basis_bps=2.0)
    dec_f = risk.evaluate(s_lg, ctx_flow, {"SOL/USDT": 100.0})
    assert not dec_f.approved and any("indirect_adverse_flow" in r for r in dec_f.reasons)

    # Лимит max_same_dir_positions=2: открываем 2 лонга, 3-й лонг блокируется
    pf.open_position(bet_id="b1", strategy_id="vol_squeeze_breakout", symbol="ETH/USDT", exec_symbol="ETH/USDT:USDT", cluster="c1", instrument="perp", side=1, qty=0.1, px=2000.0, fee=0.1, stop_px=1900.0, take_px=2200.0, leverage=2.0, horizon_ts=now[0] + 3600)
    pf.open_position(bet_id="b2", strategy_id="vol_squeeze_breakout", symbol="AVAX/USDT", exec_symbol="AVAX/USDT:USDT", cluster="c2", instrument="perp", side=1, qty=5.0, px=30.0, fee=0.1, stop_px=28.0, take_px=35.0, leverage=2.0, horizon_ts=now[0] + 3600)
    ctx_ok = MarketContext(symbol="SOL/USDT", price=100.0, atr=2.0, spread_bps=2.0, data_age_sec=1.0, depth_usd=500000.0, instrument="perp", obi=0.2, basis_bps=2.0)
    dec_dir = risk.evaluate(s_lg, ctx_ok, {"SOL/USDT": 100.0, "ETH/USDT:USDT": 2000.0, "AVAX/USDT:USDT": 30.0})
    assert not dec_dir.approved and any("max_same_dir" in r for r in dec_dir.reasons)

    # 4) Maker-выход для take_profit / partial_tp при maker_preferred=True
    ob = OrderBook(ts=1.0, bids=[(99.9, 100.0)], asks=[(100.1, 100.0)])
    async def book_fn(_s): return ob
    async def no_sleep(_t): return None
    ex = PaperExecutor(db, book_fn, cfg.execution, sleep=no_sleep)
    res_tp = await ex.submit(OrderRequest(client_id="tp1", symbol="SOL/USDT", instrument="perp", side="sell", qty=1.0, ref_price=100.0, strategy_id="vol_squeeze_breakout", bet_id="b1", reduce_only=True, reason="take_profit", maker_preferred=True))
    assert res_tp.status == "filled" and res_tp.fills[0].liquidity == "maker" and abs(res_tp.avg_px - 100.1) < 1e-6

    # 5) Портфельный стоп-кран при падении >= 3.5% (и < 4.0% дневного лимита) за 24ч -> пауза 12ч
    db.execute("INSERT INTO snapshots (account_id, ts, equity, cash, exposure, drawdown, strategy_pnl_json) VALUES (?,?,?,?,?,?,?)", ("main", now[0] - 3600, 10000.0, 10000.0, 0.0, 0.0, "{}"))
    # Текущий equity = cash + margin(100 + 75) = cash + 175 -> при cash=9450 equity=9625 (-3.75%)
    pf.cash = 9450.0
    info = risk.update_state({"ETH/USDT:USDT": 2000.0, "AVAX/USDT:USDT": 30.0})
    assert pf.paused_until >= now[0] + 11.9 * 3600 and "стоп-кран 24ч" in pf.pause_reason

    # 6) v3.0.1 Автофильтр универсума: отсекает стейблкоины (USDG, RLUSD, peg ~$1) и токенизированные акции (XNVDA)
    from bot.market.universe import _eligible, _is_pegged_stable
    mock_mkts = {
        "BTC/USDT": {"spot": True, "quote": "USDT", "base": "BTC", "active": True},
        "XRP/USDT": {"spot": True, "quote": "USDT", "base": "XRP", "active": True},
        "USDG/USDT": {"spot": True, "quote": "USDT", "base": "USDG", "active": True},
        "RLUSD/USDT": {"spot": True, "quote": "USDT", "base": "RLUSD", "active": True},
        "XNVDA/USDT": {"spot": True, "quote": "USDT", "base": "XNVDA", "active": True},
    }
    elig = _eligible(mock_mkts, cfg.universe)
    assert "BTC/USDT" in elig and "XRP/USDT" in elig
    assert "USDG/USDT" not in elig and "RLUSD/USDT" not in elig and "XNVDA/USDT" not in elig
    assert _is_pegged_stable([1.0001 + (i % 2) * 0.0002 for i in range(30)]) is True
    assert _is_pegged_stable([1.0 + (i % 2) * 0.06 for i in range(30)]) is False
    db.close()


def test_v31_storm_detector_pause_longs_and_dedicated_slot(tmp_path):
    from bot.market.indicators import detect_pump_shock, detect_storm_shock
    from bot.models import Candle

    # 1) detect_storm_shock & detect_pump_shock: спокойный рынок -> False, -6% -> storm, +6% -> pump, капитуляция -25% -> False
    calm = [Candle(i * 3600_000, 100.0, 100.5, 99.5, 100.0, 1000.0) for i in range(80)]
    active, r12, r72 = detect_storm_shock(calm, 5.0, 20.0)
    assert active is False and abs(r12) < 1e-6
    assert detect_pump_shock(calm, 5.0, 20.0) is False

    pump = list(calm)
    pump[-1] = Candle(79 * 3600_000, 102.0, 106.5, 101.8, 106.0, 6000.0)  # +6% за 12ч
    assert detect_pump_shock(pump, 5.0, 20.0) is True

    shock = list(calm)
    shock[-1] = Candle(79 * 3600_000, 96.0, 96.2, 93.5, 94.0, 5000.0)  # -6% за 12ч и 72ч
    active, r12, r72 = detect_storm_shock(shock, 5.0, 20.0)
    assert active is True and r12 <= -5.0 and r72 > -20.0

    capit = list(calm)
    for i in range(10, 80):
        px = 100.0 - (i - 10) * 0.35  # падает к ~75.5 (-24.5% за 72ч)
        capit[i] = Candle(i * 3600_000, px + 0.3, px + 0.5, px - 0.5, px, 5000.0)
    capit[-1] = Candle(79 * 3600_000, 74.0, 74.2, 70.0, 70.0, 9000.0)
    active, r12, r72 = detect_storm_shock(capit, 5.0, 20.0)
    assert active is False and r72 <= -20.0

    # 2) RiskEngine v3.1: при storm_active=True блокирует LONG, но разрешает 5-й выделенный штормовой слот cascade_ignition
    cfg = Settings()
    assert cfg.features.target_annual_vol == 0.35
    assert cfg.risk.risk_per_trade_pct == 1.0
    assert cfg.risk.max_position_pct == 25.0
    assert cfg.features.storm_mode is True

    db = Database(tmp_path / "v31_storm.db")
    now = 1_800_000_000.0
    pf = Portfolio(db, 10000.0, {"vol_squeeze_breakout": 0.6, "cross_sectional_momentum": 0.4}, clock=lambda: now)
    risk = RiskEngine(cfg, pf, Journal(db, clock=lambda: now), clock=lambda: now)

    # Открываем 4 базовые позиции (2 лонга + 2 шорта — все 4 базовых слота заняты!)
    pf.open_position(bet_id="p1", strategy_id="vol_squeeze_breakout", symbol="ETH/USDT", exec_symbol="ETH/USDT:USDT", cluster="c1", instrument="perp", side=1, qty=0.5, px=2000.0, fee=0.1, stop_px=1900.0, take_px=2200.0, leverage=2.0, horizon_ts=now + 3600)
    pf.open_position(bet_id="p2", strategy_id="cross_sectional_momentum", symbol="SOL/USDT", exec_symbol="SOL/USDT:USDT", cluster="c2", instrument="perp", side=1, qty=10.0, px=100.0, fee=0.1, stop_px=95.0, take_px=110.0, leverage=2.0, horizon_ts=now + 3600)
    pf.open_position(bet_id="p3", strategy_id="vol_squeeze_breakout", symbol="AVAX/USDT", exec_symbol="AVAX/USDT:USDT", cluster="c3", instrument="perp", side=-1, qty=30.0, px=30.0, fee=0.1, stop_px=32.0, take_px=26.0, leverage=2.0, horizon_ts=now + 3600)
    pf.open_position(bet_id="p4", strategy_id="cross_sectional_momentum", symbol="LINK/USDT", exec_symbol="LINK/USDT:USDT", cluster="c4", instrument="perp", side=-1, qty=50.0, px=15.0, fee=0.1, stop_px=16.0, take_px=13.0, leverage=2.0, horizon_ts=now + 3600)

    prices = {"ETH/USDT:USDT": 2000.0, "SOL/USDT:USDT": 100.0, "AVAX/USDT:USDT": 30.0, "LINK/USDT:USDT": 15.0, "NEAR/USDT": 5.0}

    # В шторм базовый LONG блокируется storm_pause_longs
    s_lg = Signal(strategy_id="cross_sectional_momentum", symbol="NEAR/USDT", direction="long", confidence=0.65, stop_atr_mult=2.2, take_atr_mult=3.8)
    ctx_st = MarketContext(symbol="NEAR/USDT", price=5.0, atr=0.15, spread_bps=2.0, data_age_sec=1.0, depth_usd=500000.0, instrument="perp", obi=-0.2, basis_bps=0.0, storm_active=True)
    dec_lg = risk.evaluate(s_lg, ctx_st, prices)
    assert not dec_lg.approved and "storm_pause_longs" in dec_lg.reasons

    # v3.1.1 (E1b): при резком пампе BTC (pump_active=True) базовый SHORT блокируется storm_pause_shorts
    s_sh = Signal(strategy_id="cross_sectional_momentum", symbol="NEAR/USDT", direction="short", confidence=0.65, stop_atr_mult=2.2, take_atr_mult=3.8)
    ctx_pmp = MarketContext(symbol="NEAR/USDT", price=5.0, atr=0.15, spread_bps=2.0, data_age_sec=1.0, depth_usd=500000.0, instrument="perp", obi=-0.2, basis_bps=0.0, pump_active=True)
    dec_sh = risk.evaluate(s_sh, ctx_pmp, prices)
    assert not dec_sh.approved and "storm_pause_shorts" in dec_sh.reasons

    # А штормовой SHORT cascade_ignition ПРОХОДИТ в выделенный 5-й слот (даже когда 4 базовых слота и 2 шорта уже заняты!)
    s_st = Signal(strategy_id="cascade_ignition", symbol="NEAR/USDT", direction="short", confidence=0.66, stop_atr_mult=2.0, take_atr_mult=4.0)
    dec_st = risk.evaluate(s_st, ctx_st, prices)
    assert dec_st.approved and dec_st.notional > 0 and dec_st.checks.get("storm_active") is True

    # Второй одновременный шорт cascade_ignition блокируется (лимит 1 штормовой слот)
    pf.open_position(bet_id="p5", strategy_id="cascade_ignition", symbol="NEAR/USDT", exec_symbol="NEAR/USDT:USDT", cluster="c5", instrument="perp", side=-1, qty=100.0, px=5.0, fee=0.1, stop_px=5.3, take_px=4.4, leverage=2.0, horizon_ts=now + 3600)
    s_st2 = Signal(strategy_id="cascade_ignition", symbol="ADA/USDT", direction="short", confidence=0.66, stop_atr_mult=2.0, take_atr_mult=4.0)
    ctx_st2 = MarketContext(symbol="ADA/USDT", price=0.5, atr=0.02, spread_bps=2.0, data_age_sec=1.0, depth_usd=500000.0, instrument="perp", obi=-0.2, basis_bps=0.0, storm_active=True)
    dec_st2 = risk.evaluate(s_st2, ctx_st2, {**prices, "NEAR/USDT:USDT": 5.0, "ADA/USDT": 0.5})
    assert not dec_st2.approved and any("max_storm_positions" in r for r in dec_st2.reasons)
    db.close()


def test_v312_copytrading_rolling_consensus_aggregator_and_rss():
    from bot.analysis.ai import AnalystSignal
    from bot.data.news import RSS_FEEDS

    # 1) RSS: CoinDesk (постоянный 429) убран из активных лент, decrypt_rss зарегистрирован в SourceRegistry
    assert "coindesk" not in RSS_FEEDS
    assert "cointelegraph" in RSS_FEEDS and "decrypt" in RSS_FEEDS
    reg = SourceRegistry(Database(":memory:"))
    reg.register_defaults()
    assert reg.can_request("decrypt_rss")

    # 2) HyperliquidCopySource: скользящее 4ч окно (входы в разные минуты), доливка >= 1.25x,
    # пропуск HIP-3 (xyz:NVDA), анти-конфликт и 12ч кулдаун
    src = HyperliquidCopySource(tracked_max=5, min_consensus=3, consensus_window_min=240, signal_cooldown_hours=12.0)
    src.tracked = [{"addr": f"0xtrader{i:02d}aaaa"} for i in range(1, 6)]
    states = {t["addr"]: {} for t in src.tracked}
    src.fetch_positions = lambda addr: dict(states[addr])

    t0 = 1_800_000_000.0
    # Первый тик инициализирует _prev_positions — сигналов нет
    assert src.poll_signals(t0) == []

    # Трейдер 1 открывает ETH short (+ HIP-3 акция xyz:NVDA должна игнорироваться)
    states[src.tracked[0]["addr"]] = {"ETH": -10.0, "xyz:NVDA": -100.0}
    assert src.poll_signals(t0 + 60) == []

    # Через 30 минут трейдер 2 открывает ETH short (раньше это терялось из-за 60с окна!)
    states[src.tracked[1]["addr"]] = {"ETH": -20.0}
    assert src.poll_signals(t0 + 1800) == []

    # Трейдер 3 изначально держал -10 ETH на тике 2, затем через 1 час долился на +50% (-15 ETH) -> 3-й голос!
    states[src.tracked[2]["addr"]] = {"ETH": -10.0}
    # На этом тике трейдер 3 открыл новую позицию -> 3 голоса ETH short -> сигнал!
    sigs = src.poll_signals(t0 + 3600)
    assert len(sigs) == 1
    assert sigs[0].symbol == "ETH/USDT" and sigs[0].direction == "short" and len(sigs[0].evidence) == 3

    # Повторный сигнал по ETH в пределах 12ч кулдауна блокируется
    states[src.tracked[3]["addr"]] = {"ETH": -5.0}
    assert src.poll_signals(t0 + 4200) == []

    # Доливка >= 1.25x на новой монете (SOL) работает как голос, но конфликт (2 long vs 3 short -> short, 3 vs 3 -> нет)
    states[src.tracked[0]["addr"]]["SOL"] = 10.0
    states[src.tracked[1]["addr"]]["SOL"] = 10.0
    states[src.tracked[2]["addr"]]["SOL"] = -10.0
    states[src.tracked[3]["addr"]]["SOL"] = -10.0
    states[src.tracked[4]["addr"]]["SOL"] = -10.0
    # 3 short vs 2 long -> побеждает short (строгое большинство)
    sigs_sol = src.poll_signals(t0 + 5000)
    assert len(sigs_sol) == 1 and sigs_sol[0].symbol == "SOL/USDT" and sigs_sol[0].direction == "short"

    # 3) SignalAggregator: нейтральные (flat) аналитики не размывают базовый сигнал в ложное вето
    agg = SignalAggregator(ConfidenceCalibrator())
    base = Signal(strategy_id="cross_sectional_momentum", symbol="NEAR/USDT", direction="short", confidence=0.60)
    ai_neutral = [
        AnalystSignal(analyst="news_event", asset="NEAR/USDT", direction="flat", confidence=0.5, thesis="нейтрально", source_ids=["cointelegraph_rss"]),
        AnalystSignal(analyst="macro", asset="NEAR/USDT", direction="long", confidence=0.58, thesis="F&G<=25", source_ids=["alternative_me_fng"]),
        AnalystSignal(analyst="onchain_flow", asset="NEAR/USDT", direction="flat", confidence=0.5, thesis="норма", source_ids=["defillama"]),
        AnalystSignal(analyst="risk_critic", asset="NEAR/USDT", direction="short", confidence=0.5, thesis="ок", source_ids=["risk_critic"]),
    ]
    merged = agg.aggregate(base, ai_neutral, source_weights=reg.sample_weights(seed=1))
    assert merged is not None and merged.direction == "short" and merged.ai_assisted is True

    # При этом жёсткое вето risk_critic (flat, conf >= 0.75) по-прежнему блокирует сделку
    ai_veto = [
        AnalystSignal(analyst="risk_critic", asset="NEAR/USDT", direction="flat", confidence=0.80, thesis="критический риск", source_ids=["risk_critic"]),
    ]
    assert agg.aggregate(base, ai_veto) is None


def test_v313_perp_mark_prices_update_and_stop_trigger(tmp_path):
    """Регрессия: exec_symbol перп-позиций (SOL/USDT:USDT) обновляется в update_marks() отдельно от спота,
    триггерит стоп/MAE без рестарта, чистится после закрытия и откатывается на спот при сбое перп-тикера."""
    import asyncio
    from bot.engine import TradingEngine
    from bot.exchange.adapter import BadSymbol
    from bot.market.universe import UniverseResult

    cfg = sim_settings(Settings(storage={"db_path": str(tmp_path / "perp_marks.db")}))
    db = Database(cfg.storage.db_path)
    t_now = [1_800_000_000.0]
    ex = FakeExchange(clock=lambda: t_now[0], days=5)
    ex.paths["SOL/USDT"][:] = 100.0

    batch_calls: list[list[str]] = []
    orig_fetch_tickers = ex.fetch_tickers
    orig_fetch_ticker = ex.fetch_ticker
    fail_perp = [False]

    async def spy_fetch_tickers(symbols=None):
        syms = list(symbols or [])
        batch_calls.append(syms)
        # Спот и перп не должны смешиваться в одном batch-запросе (ограничение Bybit/OKX)
        has_spot = any(":" not in s for s in syms)
        has_perp = any(":" in s for s in syms)
        assert not (has_spot and has_perp), f"Смешанный batch fetch_tickers: {syms}"
        if fail_perp[0] and has_perp:
            raise BadSymbol("perp batch unavailable")
        return await orig_fetch_tickers(symbols)

    async def spy_fetch_ticker(symbol):
        if fail_perp[0] and ":" in symbol:
            raise BadSymbol("perp ticker unavailable")
        return await orig_fetch_ticker(symbol)

    ex.fetch_tickers = spy_fetch_tickers
    ex.fetch_ticker = spy_fetch_ticker

    async def no_sleep(_s):
        pass

    eng = TradingEngine(cfg, db, ex, clock=lambda: t_now[0], sleep=no_sleep)
    eng.universe = UniverseResult(["BTC/USDT", "SOL/USDT"], {"BTC/USDT": "c0", "SOL/USDT": "c1"}, {}, t_now[0])

    async def run():
        # 1) Перп-шорт открывается по 100, стоп 104, self.prices["SOL/USDT:USDT"] сначала равен цене входа 100
        acct = eng.main
        bet_id = "bet_perp_stop_1"
        sig = Signal(strategy_id="cross_sectional_momentum", symbol="SOL/USDT", direction="short", confidence=0.65, stop_atr_mult=2.0, take_atr_mult=3.5)
        ctx = MarketContext(symbol="SOL/USDT", price=100.0, atr=2.0, spread_bps=2.0, data_age_sec=1.0, depth_usd=500000.0, instrument="perp")
        dec = acct.risk.evaluate(sig, ctx, {"SOL/USDT": 100.0})
        assert dec.approved
        acct.journal.open_bet(bet_id, sig, dec, ctx, 100.0, 5.0, 0.1, 0.0)
        acct.pf.open_position(
            bet_id=bet_id, strategy_id="cross_sectional_momentum", symbol="SOL/USDT", exec_symbol="SOL/USDT:USDT",
            cluster="c1", instrument="perp", side=-1, qty=5.0, px=100.0, fee=0.1,
            stop_px=104.0, take_px=93.0, leverage=2.0, horizon_ts=t_now[0] + 36 * 3600, ts=t_now[0],
        )
        eng.prices["SOL/USDT:USDT"] = 100.0

        # Цена уходит вверх к 102 (внутри стопа) -> update_marks должен обновить SOL/USDT:USDT и зафиксировать MAE=-2%
        ex.paths["SOL/USDT"][:] = 102.0
        await eng.update_marks()
        assert eng.prices["SOL/USDT:USDT"] == pytest.approx(102.0)
        await eng.manage_positions()
        assert len(acct.pf.positions) == 1

        # Цена пробивает стоп 104 -> 105 -> должен сработать stop, а не висеть до horizon!
        ex.paths["SOL/USDT"][:] = 105.0
        await eng.update_marks()
        assert eng.prices["SOL/USDT:USDT"] == pytest.approx(105.0)
        await eng.manage_positions()
        assert len(acct.pf.positions) == 0
        row = db.one("SELECT exit_reason, mae_pct FROM bets WHERE id=?", (bet_id,))
        assert row["exit_reason"] == "stop"
        assert row["mae_pct"] < -4.0

        # На следующем update_marks закрытый ключ SOL/USDT:USDT очищается
        await eng.update_marks()
        assert "SOL/USDT:USDT" not in eng.prices

        # 2) Фоллбэк: если перп-тикеры на бирже недоступны, протухшая цена удаляется и стоп срабатывает по споту
        ex.paths["SOL/USDT"][:] = 100.0
        bet_id2 = "bet_perp_fallback_2"
        acct.journal.open_bet(bet_id2, sig, dec, ctx, 100.0, 5.0, 0.1, 0.0)
        acct.pf.open_position(
            bet_id=bet_id2, strategy_id="cross_sectional_momentum", symbol="SOL/USDT", exec_symbol="SOL/USDT:USDT",
            cluster="c1", instrument="perp", side=-1, qty=5.0, px=100.0, fee=0.1,
            stop_px=104.0, take_px=93.0, leverage=2.0, horizon_ts=t_now[0] + 36 * 3600, ts=t_now[0],
        )
        eng.prices["SOL/USDT:USDT"] = 100.0
        fail_perp[0] = True
        ex.paths["SOL/USDT"][:] = 106.0
        await eng.update_marks()
        assert "SOL/USDT:USDT" not in eng.prices
        assert eng.prices["SOL/USDT"] == pytest.approx(106.0)
        await eng.manage_positions()
        assert len(acct.pf.positions) == 0
        row2 = db.one("SELECT exit_reason, mae_pct FROM bets WHERE id=?", (bet_id2,))
        assert row2["exit_reason"] == "stop"
        assert row2["mae_pct"] < -5.0

    asyncio.run(run())
    db.close()


def test_v320_perp_longs_vs_stress_shorts_btc72_guard_and_copy_risk(tmp_path):
    """v3.2.0: Perp-First для лонгов, VolSqueeze SHORT 0.5x в macro_stress, блок лонгов XSec/Copy при BTC 72h <= -6%,
    снятие обходов copy_hyperliquid (storm/stress/no scale_in/hybrid 0.25/partial TP) и отключение MetaLabeler."""
    import asyncio
    import json
    from bot.accounts import ensure_default_accounts
    from bot.engine import TradingEngine
    from bot.exchange.fake import FakeExchange
    from bot.market.universe import UniverseResult
    from bot.simulate import sim_settings

    # 1) _v2_regime_multiplier: VolSqueeze SHORT разрешён на 0.5x в macro_stress, LONG заблокирован;
    #    copy_hyperliquid режется до 0.5x в macro_stress.
    cfg = sim_settings(Settings(storage={"db_path": str(tmp_path / "v320.db")}))
    db = Database(cfg.storage.db_path)
    t_now = [1_800_000_000.0]
    ex = FakeExchange(clock=lambda: t_now[0], days=5)

    async def no_sleep(_s):
        pass

    eng = TradingEngine(cfg, db, ex, clock=lambda: t_now[0], sleep=no_sleep)
    eng.universe = UniverseResult(["BTC/USDT", "SOL/USDT"], {"BTC/USDT": "c0", "SOL/USDT": "c1"}, {}, t_now[0])
    assert eng._v2_regime_multiplier("vol_squeeze_breakout", "TRENDING", "macro_stress", "short") == pytest.approx(0.5)
    assert eng._v2_regime_multiplier("vol_squeeze_breakout", "TRENDING", "macro_stress", "long") == 0.0
    assert eng._v2_regime_multiplier("copy_hyperliquid", "TRENDING", "macro_stress", "long") == pytest.approx(0.5)
    assert eng._v2_regime_multiplier("copy_hyperliquid", "TRENDING", "bull_trend", "long") == pytest.approx(1.0)

    # 2) RiskEngine: BTC 72h <= -6% блокирует LONG для cross_sectional_momentum и copy_hyperliquid (но НЕ SHORT);
    #    storm_pause_longs теперь действует и на copy_hyperliquid!
    acct = eng.get_account("main")
    prices = {"HYPE/USDT": 64.0, "BTC/USDT": 43000.0}
    ctx_down72 = MarketContext(
        symbol="HYPE/USDT", price=64.0, atr=1.2, spread_bps=2.0, data_age_sec=1.0,
        depth_usd=500000.0, instrument="perp", obi=0.1, basis_bps=0.0,
        storm_active=False, btc_ret_72h_pct=-10.5,
    )
    sig_xsec_l = Signal(strategy_id="cross_sectional_momentum", symbol="HYPE/USDT", direction="long", confidence=0.65, stop_atr_mult=2.2, take_atr_mult=3.8)
    dec_xl = acct.risk.evaluate(sig_xsec_l, ctx_down72, prices)
    assert not dec_xl.approved and any("btc_72h_downtrend_no_longs" in r for r in dec_xl.reasons)

    sig_xsec_s = Signal(strategy_id="cross_sectional_momentum", symbol="HYPE/USDT", direction="short", confidence=0.65, stop_atr_mult=2.2, take_atr_mult=3.8)
    dec_xs = acct.risk.evaluate(sig_xsec_s, ctx_down72, prices)
    assert dec_xs.approved

    sig_copy_l = Signal(strategy_id="copy_hyperliquid", symbol="HYPE/USDT", direction="long", confidence=0.70, stop_atr_mult=2.0, take_atr_mult=3.5)
    dec_cl = acct.risk.evaluate(sig_copy_l, ctx_down72, prices)
    assert not dec_cl.approved and any("btc_72h_downtrend_no_longs" in r for r in dec_cl.reasons)

    ctx_storm = MarketContext(
        symbol="HYPE/USDT", price=64.0, atr=1.2, spread_bps=2.0, data_age_sec=1.0,
        depth_usd=500000.0, instrument="perp", obi=0.1, basis_bps=0.0,
        storm_active=True, btc_ret_72h_pct=-4.0,
    )
    dec_cs = acct.risk.evaluate(sig_copy_l, ctx_storm, prices)
    assert not dec_cs.approved and "storm_pause_longs" in dec_cs.reasons

    # 3) Perp-First: лонг-сигнал открывается на перпе (когда перп-контракт доступен)
    async def check_perp_long():
        await eng.refresh_data()
        await eng.update_marks()
        eng._btc_ret_72h_pct = 0.0
        eng._storm_active = False
        eng._last_macro_1d = "bull_trend"
        sig_l = Signal(strategy_id="cross_sectional_momentum", symbol="SOL/USDT", direction="long", confidence=0.65, stop_atr_mult=2.2, take_atr_mult=3.8)
        await eng._handle_signal_for(acct, sig_l, t_now[0])
        pos_list = [p for p in acct.pf.positions.values() if p.symbol == "SOL/USDT"]
        assert len(pos_list) == 1 and pos_list[0].instrument == "perp" and pos_list[0].exec_symbol == "SOL/USDT:USDT"

    asyncio.run(check_perp_long())

    # 4) HyperliquidCopySource: добор (scale_in) существующего лонга больше НЕ считается новым голосом
    src = HyperliquidCopySource(tracked_max=5, min_consensus=3, consensus_window_min=240, signal_cooldown_hours=12.0)
    src.tracked = [{"addr": f"0xwhale{i:02d}bbbb"} for i in range(1, 5)]
    states = {t["addr"]: {"ZEC": 10.0} for t in src.tracked}
    src.fetch_positions = lambda addr: dict(states[addr])
    assert src.poll_signals(1_800_000_000.0) == []
    # Все 4 кита усредняют/доливают уже открытый лонг ZEC на +50% -> сигналов быть НЕ должно
    for a in states:
        states[a]["ZEC"] = 15.0
    assert src.poll_signals(1_800_000_600.0) == []

    # 5) Вес copy_hyperliquid в гибриде снижен до 0.25, а миграция v3.2.0 отключает meta_labeling
    assert eng.get_account("alpha_plus_copy").pf.weight("copy_hyperliquid") == pytest.approx(0.25)
    assert eng.get_account("copytrading_live").pf.weight("copy_hyperliquid") == pytest.approx(1.0)
    assert eng.feature_enabled("meta_labeling", "main") is False
    assert eng.feature_enabled("storm_mode", "copytrading_live") is True
    assert eng.feature_enabled("v2_regime_matrix", "copytrading_live") is True

    # Повторный запуск ensure_default_accounts не перетирает ручные изменения после миграции v3.2.0
    eng.set_feature("meta_labeling", True, "main")
    ensure_default_accounts(db, cfg, [s.id for s in eng.strategies])
    row_main = db.one("SELECT features_json FROM accounts WHERE id='main'")
    assert json.loads(row_main["features_json"])["meta_labeling"] is True
    db.close()


def test_build_daily_delta_separates_24h_from_global(tmp_path):
    from bot.accounts import ensure_default_accounts
    from bot.report import build_daily_delta

    cfg = sim_settings(Settings())
    cfg.storage.db_path = str(tmp_path / "daily_delta.db")
    db = Database(cfg.storage.db_path)
    ensure_default_accounts(db, cfg, ["vol_squeeze_breakout", "cross_sectional_momentum", "flat"])

    now = 1_800_100_000.0
    t_old = now - 48 * 3600.0
    t_base = now - 25 * 3600.0
    t_recent = now - 6 * 3600.0

    for aid, eq_prev, eq_now in [("main", 10000.0, 9950.0), ("copytrading_live", 10100.0, 10250.0)]:
        db.execute(
            "INSERT OR REPLACE INTO portfolio_state (account_id, cash, initial_capital, peak_equity, halted, updated_ts) "
            "VALUES (?, ?, 10000.0, ?, 0, ?)",
            (aid, eq_now, max(10000.0, eq_now), now),
        )
        db.execute(
            "INSERT INTO snapshots (account_id, ts, equity, cash, exposure, drawdown, strategy_pnl_json) VALUES (?, ?, ?, ?, 0, 0, '{}')",
            (aid, t_base, eq_prev, eq_prev),
        )
        db.execute(
            "INSERT INTO snapshots (account_id, ts, equity, cash, exposure, drawdown, strategy_pnl_json) VALUES (?, ?, ?, ?, 0, 0, '{}')",
            (aid, now - 300.0, eq_now, eq_now),
        )

    # Старая сделка (48ч назад — не должна попасть в 24ч) и свежие сделки (6ч назад)
    db.execute(
        "INSERT INTO bets (id, ts, symbol, instrument, side, strategy_id, benchmark, ai_assisted, regime, "
        "entry_px, exit_px, exit_ts, exit_reason, status, pnl, pnl_pct, fees, funding, mae_pct, mfe_pct, account_id) "
        "VALUES ('b_old', ?, 'BTC/USDT', 'perp', 'long', 'copy_hyperliquid', 0, 0, 'trend', 90000, 91000, ?, 'take_profit', 'closed', 100.0, 1.0, 1.0, 0.0, 0.2, 1.2, 'copytrading_live')",
        (t_old - 3600, t_old),
    )
    db.execute(
        "INSERT INTO bets (id, ts, symbol, instrument, side, strategy_id, benchmark, ai_assisted, regime, "
        "entry_px, exit_px, exit_ts, exit_reason, status, pnl, pnl_pct, fees, funding, mae_pct, mfe_pct, account_id) "
        "VALUES ('b_new1', ?, 'ETH/USDT', 'perp', 'long', 'copy_hyperliquid', 0, 0, 'trend', 3000, 3150, ?, 'take_profit', 'closed', 180.0, 2.0, 2.0, 0.5, 0.3, 2.4, 'copytrading_live')",
        (t_recent - 3600, t_recent),
    )
    db.execute(
        "INSERT INTO bets (id, ts, symbol, instrument, side, strategy_id, benchmark, ai_assisted, regime, "
        "entry_px, exit_px, exit_ts, exit_reason, status, pnl, pnl_pct, fees, funding, mae_pct, mfe_pct, account_id) "
        "VALUES ('b_new2', ?, 'SOL/USDT', 'perp', 'short', 'copy_hyperliquid', 0, 0, 'range', 200, 204, ?, 'stop_loss', 'closed', -30.0, -0.5, 1.0, 0.0, 0.8, 0.1, 'copytrading_live')",
        (t_recent - 1800, t_recent + 600),
    )
    db.execute(
        "INSERT INTO rejected_signals (id, ts, strategy_id, symbol, side, reasons_json, account_id) VALUES ('r_old', ?, 'copy_hyperliquid', 'BTC/USDT', 'long', '[\"fee_edge: low\"]', 'copytrading_live')",
        (t_old,),
    )
    db.execute(
        "INSERT INTO rejected_signals (id, ts, strategy_id, symbol, side, reasons_json, account_id) VALUES ('r_new', ?, 'copy_hyperliquid', 'ETH/USDT', 'long', '[\"storm_pause_longs: active\"]', 'copytrading_live')",
        (t_recent,),
    )
    db.execute(
        "INSERT INTO risk_events (id, ts, kind, detail_json, account_id) VALUES ('e_new', ?, 'storm_pause', '{\"btc_12h\": -6.1}', 'copytrading_live')",
        (t_recent,),
    )

    live_open = [
        {"symbol": "HYPE/USDT", "instrument": "perp", "side": "LONG", "strategy_id": "copy_hyperliquid",
         "entry_px": 50.0, "mark_px": 51.0, "stop_px": 48.0, "take_px": 55.0, "upnl": 20.0, "entry_ts": t_recent},
        {"symbol": "AVAX/USDT", "instrument": "perp", "side": "SHORT", "strategy_id": "copy_hyperliquid",
         "entry_px": 30.0, "mark_px": 29.5, "stop_px": 32.0, "take_px": 27.0, "upnl": 10.0, "entry_ts": t_old},
    ]

    delta = build_daily_delta(
        db, cfg, account_id="copytrading_live", now=now,
        live_equities={"main": 9950.0, "copytrading_live": 10250.0},
        live_open_positions=live_open,
        live_open_counts={"main": 0, "copytrading_live": 2},
    )
    p = delta["primary"]
    assert p["id"] == "copytrading_live"
    assert p["baseline_source"] == "snapshot_24h"
    assert p["equity_prev"] == pytest.approx(10100.0)
    assert p["equity_now"] == pytest.approx(10250.0)
    assert p["delta_equity"] == pytest.approx(150.0)
    assert p["closed_trades_24h"] == 2
    assert p["wins_24h"] == 1 and p["losses_24h"] == 1 and p["win_rate_24h"] == pytest.approx(50.0)
    assert p["realized_pnl_24h"] == pytest.approx(150.0)
    assert p["fees_24h"] == pytest.approx(3.0)
    assert len(p["closed_trades"]) == 2
    assert p["new_open_positions_24h"] == 1
    assert len(p["opened_positions"]) == 1 and p["opened_positions"][0]["symbol"] == "HYPE/USDT"
    assert p["rejected_24h_count"] == 1 and p["rejected_by_reason"][0]["reason"] == "storm_pause_longs"
    assert p["risk_events_24h_count"] == 1 and p["risk_events"][0]["kind"] == "storm_pause"

    # Арена отсортирована по 24ч доходности: copytrading_live выше main
    arena_by_id = {r["id"]: r for r in delta["arena"]}
    assert delta["arena"][0]["id"] == "copytrading_live"
    assert arena_by_id["main"]["delta_equity"] == pytest.approx(-50.0)
    assert arena_by_id["copytrading_live"]["rank_now"] == 1
    db.close()








