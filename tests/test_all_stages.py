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

    # Открываем через v3 Database + TradingEngine
    clk = lambda: now_ts
    cfg = sim_settings(Settings())
    db = Database(db_path)
    fake = FakeExchange(seed=3, days=10, clock=clk)
    eng = TradingEngine(cfg, db, fake, clock=clk)

    # 1) main сохранил весь прогресс
    assert len(eng.accounts) == 8
    assert abs(eng.main.pf.cash - 9850.5) < 1e-6
    assert "p1" in eng.main.pf.positions
    assert eng.main.feature_enabled("obi_filter") is False
    assert db.one("SELECT COUNT(*) AS n FROM bets WHERE account_id='main' AND status='closed'")["n"] == 1
    assert db.one("SELECT COUNT(*) AS n FROM snapshots WHERE account_id='main'")["n"] == 1

    # 2) Все новые счета стартуют с чистого листа ($10,000, 0 сделок, 0 позиций, 0 снимков)
    for aid, acct in eng.accounts.items():
        if aid == "main":
            continue
        assert abs(acct.pf.cash - 10000.0) < 1e-6
        assert len(acct.pf.positions) == 0
        assert db.one("SELECT COUNT(*) AS n FROM bets WHERE account_id=?", (aid,))["n"] == 0
        assert db.one("SELECT COUNT(*) AS n FROM snapshots WHERE account_id=?", (aid,))["n"] == 0

    # 3) Изоляция ручных настроек и весов между счетами + сохранение через S3-бэкап
    eng.set_feature("ai_review", False, account_id="sandbox")
    eng.set_account_weights("sandbox", "fixed", {"macd_trend": 0.7, "ema_trend": 0.3})
    assert eng.feature_enabled("ai_review", "sandbox") is False
    assert eng.feature_enabled("ai_review", "active_full") is True
    assert abs(eng.accounts["sandbox"].fixed_weights["macd_trend"] - 0.7) < 1e-3
    assert abs(eng.accounts["sandbox"].fixed_weights["ema_trend"] - 0.3) < 1e-3

    lb = build_accounts_leaderboard(db, cfg)
    assert len(lb) == 8
    main_lb = next(x for x in lb if x["id"] == "main")
    raw_lb = next(x for x in lb if x["id"] == "raw_algo")
    assert main_lb["n_trades"] == 1 and raw_lb["n_trades"] == 0

    raw = S3SyncManager._compact_snapshot_bytes(db_path, db=db)
    db.close()

    restored_path = tmp_path / "restored_v3.db"
    restored_path.write_bytes(raw)
    db2 = Database(restored_path)
    eng2 = TradingEngine(cfg, db2, fake, clock=clk)
    assert abs(eng2.main.pf.cash - 9850.5) < 1e-6
    assert "p1" in eng2.main.pf.positions
    assert eng2.feature_enabled("ai_review", "sandbox") is False
    assert abs(eng2.accounts["sandbox"].fixed_weights["macd_trend"] - 0.7) < 1e-3
    db2.close()


@pytest.mark.asyncio
async def test_multi_account_arena_shared_feed_and_reports(tmp_path):
    cfg = sim_settings(Settings())
    db_path = str(tmp_path / "arena.db")
    cfg.storage.db_path = db_path
    db = Database(db_path)
    eng, clk = await simulate(cfg, days=2.5, step_sec=1800, seed=11, db=db)
    assert eng.stats["errors"] == 0
    assert len(eng.accounts) == 8
    # У каждого счёта свои снимки
    for aid in eng.accounts:
        cnt = db.one("SELECT COUNT(*) AS n FROM snapshots WHERE account_id=?", (aid,))["n"]
        assert cnt > 0
    # Отчёт содержит сводку арены из 8 счетов
    rep = build_report(db, cfg, str(tmp_path / "reports"), now=clk.now, account_id="raw_algo")
    assert rep["account_id"] == "raw_algo"
    assert len(rep["leaderboard"]) == 8
    md_text = open(rep["paths"]["md"], encoding="utf-8").read()
    assert "Сравнение виртуальных счетов (Арена)" in md_text
    assert "`raw_algo`" in md_text and "`main`" in md_text
    db.close()




