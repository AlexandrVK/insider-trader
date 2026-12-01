"""Полный локальный исследовательский прогон: Walk-Forward + Holdout + Ablation + Косвенные признаки + Портфель.

Запуск:
    python -m research.run_analysis

Результаты сохраняются в `reports/`:
    - `reports/strategies_ranking.csv` — полный рейтинг всех (стратегия × профиль) с Train / WF-OOS / Holdout / DSR / MaxDD
    - `reports/best_configs.json`      — готовые конфигурации топ-кандидатов для Paper Trading Arena
    - `reports/ai_analysis_packet.md`  — компактный структурированный отчёт для анализа в Antigravity и/или веб-Gemini
"""
from __future__ import annotations

import csv
import json
import logging
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .backtester import (
    BacktestConfig,
    StrategySignalSpec,
    TradeRecord,
    build_cross_sectional_signals,
    compute_metrics,
    generate_strategy_signals,
    simulate_asset_strategy,
    simulate_concurrent_portfolio,
)
from .features import (
    AssetData,
    BOT_REGIME_NAMES,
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
log = logging.getLogger("research.run_analysis")

REPORTS_DIR = ROOT_DIR / "reports"
MANIFEST_PATH = HISTORY_DIR / "manifest.json"


def utc_ms(date_str: str) -> int:
    dt = datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000)


# Строго хронологические волны + неприкосновенный Holdout (финальный экзамен)
WAVES = [
    ("W1_2020_21_Bull", utc_ms("2020-01-01"), utc_ms("2022-01-01"), 2.0),
    ("W2_2022_Bear",    utc_ms("2022-01-01"), utc_ms("2023-01-01"), 1.0),
    ("W3_2023_Chop",    utc_ms("2023-01-01"), utc_ms("2024-01-01"), 1.0),
    ("W4_2024_Bull",    utc_ms("2024-01-01"), utc_ms("2025-01-01"), 1.0),
    ("W5_2025_26_OOS",  utc_ms("2025-01-01"), utc_ms("2026-05-01"), 1.33),
]
TRAIN_START = utc_ms("2020-01-01")
TRAIN_END = utc_ms("2025-01-01")        # 5 лет обучения (бык + медведь + флэт + бык)
WF_OOS_START = utc_ms("2025-01-01")
WF_OOS_END = utc_ms("2026-05-01")       # 1.33 года промежуточного OOS
HOLDOUT_START = utc_ms("2026-05-01")    # ~6-7 мес неприкосновенного Holdout
HOLDOUT_END = utc_ms("2027-01-01")

SINGLE_STRATEGIES = [
    # Текущие стратегии бота
    "ema_trend",
    "macd_trend",
    "donchian_20",
    "rsi_mean_rev",
    "bb_mean_rev",
    "momentum_24",
    "funding_carry",
    # Расширенные эталонные параметры
    "ema_trend_slow",
    "donchian_40",
    "donchian_55",
    "rsi_extreme",
    "momentum_48",
    # Новые стратегии на базе косвенных признаков (Futures + Spot + Funding + Basis + Orderflow)
    "donchian_spot_led",
    "vol_squeeze_breakout",
    "basis_funding_rev",
]

PROFILES: dict[str, BacktestConfig] = {
    "raw_fixed": BacktestConfig(
        regime_mode="none", mtf_mode="none", trailing_mode="fixed",
        fee_edge_filter=False, vol_targeting=False, indirect_mode="none",
    ),
    "bot_current": BacktestConfig(
        regime_mode="bot_v1", mtf_mode="4h", trailing_mode="bot_trail",
        fee_edge_filter=True, vol_targeting=True, indirect_mode="none",
    ),
    "bot_fixed_rr": BacktestConfig(
        regime_mode="bot_v1", mtf_mode="4h", trailing_mode="fixed",
        fee_edge_filter=True, vol_targeting=False, indirect_mode="none",
    ),
    "v2_wide_trail": BacktestConfig(
        regime_mode="v2_pct", mtf_mode="4h", trailing_mode="wide_trail",
        fee_edge_filter=True, vol_targeting=True, indirect_mode="none",
    ),
    "macro_1d_fixed": BacktestConfig(
        regime_mode="no_spike_only", mtf_mode="4h_and_1d", trailing_mode="fixed",
        fee_edge_filter=True, vol_targeting=False, indirect_mode="none",
    ),
    "indirect_4h_fixed": BacktestConfig(
        regime_mode="none", mtf_mode="4h", trailing_mode="fixed",
        fee_edge_filter=True, vol_targeting=False, indirect_mode="full_indirect",
    ),
    "macro_indirect_fixed": BacktestConfig(
        regime_mode="no_spike_only", mtf_mode="4h_and_1d", trailing_mode="fixed",
        fee_edge_filter=True, vol_targeting=False, indirect_mode="full_indirect",
    ),
    "macro_indirect_wide": BacktestConfig(
        regime_mode="no_spike_only", mtf_mode="4h_and_1d", trailing_mode="wide_trail",
        fee_edge_filter=True, vol_targeting=True, indirect_mode="full_indirect",
        cooldown_losses=3, cooldown_bars=4,
    ),
}


def align_btc_context(asset: AssetData, btc: AssetData, btc_vscale: np.ndarray) -> tuple:
    """Выравнивает контекст BTC к временной шкале монеты (строго каузально)."""
    if asset.symbol == btc.symbol:
        return btc.bot_regime, btc.v2_regime, btc.macro_1d, btc.d1_dir, btc_vscale
    b_bot = align_asof(asset.ts, btc.ts, btc.bot_regime.astype(np.float64), 0.0).astype(np.int8)
    b_v2 = align_asof(asset.ts, btc.ts, btc.v2_regime.astype(np.float64), 3.0).astype(np.int8)
    b_mac = align_asof(asset.ts, btc.ts, btc.macro_1d.astype(np.float64), 0.0).astype(np.int8)
    b_dir = align_asof(asset.ts, btc.ts, btc.d1_dir.astype(np.float64), 0.0).astype(np.int8)
    b_vs = align_asof(asset.ts, btc.ts, btc_vscale, 1.0)
    return b_bot, b_v2, b_mac, b_dir, b_vs


def filter_trades_by_ts(trades: list[TradeRecord], t0: int, t1: int) -> list[TradeRecord]:
    return [t for t in trades if t0 <= t.entry_ts < t1]


def md_table(headers: list[str], rows: list[list], aligns: Optional[list[str]] = None) -> str:
    if not aligns:
        aligns = ["l"] + ["r"] * (len(headers) - 1)
    sep = ["---:" if a == "r" else ":---" for a in aligns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(sep) + " |",
    ]
    for r in rows:
        lines.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(lines)


def run_full_analysis() -> None:
    t0 = time.time()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"Не найден {MANIFEST_PATH}. Сначала запустите: python -m research.data_loader")
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    symbols: list[str] = manifest["symbols"]

    log.info("Загрузка и расчёт каузальных признаков для %d монет (USD-M Futures + Spot + Funding + Premium)...", len(symbols))
    assets: dict[str, AssetData] = {}
    for sym in symbols:
        a = load_asset(sym, dataset="futures_um", tf="1h")
        if a is not None:
            assets[sym] = a
            log.info(
                "  %-10s %6d баров (%d..%d) | funding_nz=%5.1f%% | basis_nz=%5.1f%% | spot_overlap=%5.1f%%",
                sym, len(a.ts), int(a.year_utc[0]), int(a.year_utc[-1]),
                float(np.mean(a.funding_rate != 0.0) * 100),
                float(np.mean(a.basis_bps != 0.0) * 100),
                float(np.mean(np.isfinite(a.spot_vol_share)) * 100),
            )

    if "BTC/USDT" not in assets:
        raise RuntimeError("BTC/USDT не загружен — невозможен расчёт рыночного контекста.")

    btc = assets["BTC/USDT"]
    btc_vscale = compute_btc_vol_scalar(btc, target_annual_vol=0.20)
    btc_ctx_map = {sym: align_btc_context(a, btc, btc_vscale) for sym, a in assets.items()}

    # Определяем реальную дату конца данных для точного Holdout years_span
    max_ts_ms = max(int(a.ts[-1]) for a in assets.values())
    holdout_years = max(0.25, (max_ts_ms - HOLDOUT_START) / (365.25 * 86_400_000.0))
    total_years = max(1.0, (max_ts_ms - TRAIN_START) / (365.25 * 86_400_000.0))
    log.info("Охват Futures: 2020-01-01 .. %s (%.2f лет; Holdout с 2026-05-01 = %.2f лет)",
             datetime.fromtimestamp(max_ts_ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d"), total_years, holdout_years)

    # Предрасчёт сырых сигналов всех стратегий на всех монетах
    log.info("Генерация сырых сигналов стратегий...")
    all_specs: dict[str, dict[str, StrategySignalSpec]] = {}
    for sid in SINGLE_STRATEGIES:
        all_specs[sid] = {sym: generate_strategy_signals(a, sid) for sym, a in assets.items()}
    all_specs["cross_sectional_momentum"] = build_cross_sectional_signals(assets, z_thresh=1.1)
    all_strategy_ids = SINGLE_STRATEGIES + ["cross_sectional_momentum"]

    # =========================================================================
    # 1. МАССОВЫЙ ПРОГОН МАТРИЦЫ: (СТРАТЕГИЯ × ПРОФИЛЬ)
    # =========================================================================
    n_trials = len(all_strategy_ids) * len(PROFILES)
    log.info("Запуск матрицы бэктестов: %d стратегий × %d профилей = %d прогонов...", len(all_strategy_ids), len(PROFILES), n_trials)

    ranking_rows: list[dict] = []
    trades_cache: dict[tuple[str, str], list[TradeRecord]] = {}
    rejects_cache: dict[tuple[str, str], dict[str, int]] = {}

    for sid in all_strategy_ids:
        spec_map = all_specs[sid]
        for pname, cfg in PROFILES.items():
            combo_trades: list[TradeRecord] = []
            combo_rej: dict[str, int] = defaultdict(int)
            for sym, spec in spec_map.items():
                a = assets[sym]
                b_bot, b_v2, b_mac, b_dir, b_vs = btc_ctx_map[sym]
                tr, rj = simulate_asset_strategy(
                    a, spec, cfg, b_bot, b_v2, b_mac, b_dir, b_vs,
                    start_ts=TRAIN_START, end_ts=HOLDOUT_END,
                    collect_filter_stats=(pname in ("bot_current", "macro_indirect_fixed", "macro_indirect_wide")),
                )
                combo_trades.extend(tr)
                for k, v in rj.items():
                    combo_rej[k] += v

            trades_cache[(sid, pname)] = combo_trades
            rejects_cache[(sid, pname)] = dict(combo_rej)

            tr_train = filter_trades_by_ts(combo_trades, TRAIN_START, TRAIN_END)
            tr_wf = filter_trades_by_ts(combo_trades, WF_OOS_START, WF_OOS_END)
            tr_hold = filter_trades_by_ts(combo_trades, HOLDOUT_START, HOLDOUT_END)

            m_all = compute_metrics(combo_trades, n_trials=n_trials, years_span=total_years)
            m_tr = compute_metrics(tr_train, n_trials=n_trials, years_span=5.0)
            m_wf = compute_metrics(tr_wf, n_trials=1, years_span=1.33)
            m_ho = compute_metrics(tr_hold, n_trials=1, years_span=holdout_years)

            # Устойчивость по 5 волнам Walk-Forward (до Holdout)
            pos_waves = 0
            valid_waves = 0
            wave_sharpes = []
            for _, ws, we, wy in WAVES:
                wt = filter_trades_by_ts(combo_trades, ws, we)
                if len(wt) >= 5:
                    valid_waves += 1
                    wm = compute_metrics(wt, years_span=wy)
                    wave_sharpes.append(wm["sharpe"])
                    if wm["net_ret_pct"] > 0:
                        pos_waves += 1

            # Композитный скор ОТБИРАЕТСЯ СТРОГО ПО TRAIN + WF_OOS (Holdout НЕ участвует в ранжировании!)
            # Это защищает Holdout от утечки отбора!
            overfit_gap = max(0.0, m_tr["sharpe"] - m_wf["sharpe"])
            wave_ratio = pos_waves / max(1, valid_waves)
            if m_tr["n"] < 40 or m_wf["n"] < 15:
                select_score = -99.0
            else:
                select_score = (
                    0.45 * min(m_tr["sharpe"], 3.0)
                    + 0.55 * min(m_wf["sharpe"], 3.0)
                    + 0.60 * wave_ratio
                    + 0.40 * m_tr["dsr"]
                    - 0.015 * m_tr["max_dd_pct"]
                    - 0.25 * overfit_gap
                )

            ranking_rows.append({
                "strategy": sid,
                "profile": pname,
                "select_score": round(select_score, 3),
                "n_all": m_all["n"],
                "n_train": m_tr["n"],
                "n_wf_oos": m_wf["n"],
                "n_holdout": m_ho["n"],
                "train_ret_pct": m_tr["net_ret_pct"],
                "train_sharpe": m_tr["sharpe"],
                "train_dsr": m_tr["dsr"],
                "train_pf": m_tr["pf"],
                "train_dd_pct": m_tr["max_dd_pct"],
                "wf_ret_pct": m_wf["net_ret_pct"],
                "wf_sharpe": m_wf["sharpe"],
                "wf_pf": m_wf["pf"],
                "wf_dd_pct": m_wf["max_dd_pct"],
                "holdout_ret_pct": m_ho["net_ret_pct"],
                "holdout_sharpe": m_ho["sharpe"],
                "holdout_pf": m_ho["pf"],
                "holdout_dd_pct": m_ho["max_dd_pct"],
                "pos_waves": f"{pos_waves}/{valid_waves}",
                "win_rate": m_all["win_rate"],
                "avg_r": m_all["avg_r"],
                "avg_net_pct": m_all["avg_net_pct"],
                "avg_cost_pct": m_all["avg_cost_pct"],
                "avg_funding_pct": m_all["avg_funding_pct"],
                "avg_bars": m_all["avg_bars"],
                "ret_per_bar_bps": m_all["ret_per_bar_bps"],
                "med_mae_pct": m_all["med_mae_pct"],
                "med_mfe_pct": m_all["med_mfe_pct"],
                "max_loss_streak": m_all["max_loss_streak"],
                "calmar_all": m_all["calmar"],
                "cagr_all": m_all["cagr_pct"],
                "max_dd_all": m_all["max_dd_pct"],
            })

    ranking_rows.sort(key=lambda r: r["select_score"], reverse=True)

    # Сохраняем полный CSV рейтинг
    csv_path = REPORTS_DIR / "strategies_ranking.csv"
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(ranking_rows[0].keys()))
        w.writeheader()
        w.writerows(ranking_rows)
    log.info("Сохранён полный рейтинг: %s (%d строк)", csv_path, len(ranking_rows))

    # =========================================================================
    # 2. ABLATION STUDY (вклад КАЖДОГО отдельного фильтра на базовых стратегиях)
    # =========================================================================
    log.info("Проведение Ablation Study (вклад каждого модуля/фильтра по отдельности)...")
    ablation_strats = ["ema_trend", "macd_trend", "donchian_20", "donchian_40", "rsi_mean_rev", "bb_mean_rev", "momentum_24"]
    ablation_variants: list[tuple[str, BacktestConfig]] = [
        ("0_raw_baseline",      BacktestConfig(regime_mode="none", mtf_mode="none", trailing_mode="fixed", fee_edge_filter=False)),
        ("+fee_edge_3x",        BacktestConfig(regime_mode="none", mtf_mode="none", trailing_mode="fixed", fee_edge_filter=True)),
        ("+regime_bot_v1",      BacktestConfig(regime_mode="bot_v1", mtf_mode="none", trailing_mode="fixed", fee_edge_filter=True)),
        ("+regime_v2_pct",      BacktestConfig(regime_mode="v2_pct", mtf_mode="none", trailing_mode="fixed", fee_edge_filter=True)),
        ("+no_spike_only",      BacktestConfig(regime_mode="no_spike_only", mtf_mode="none", trailing_mode="fixed", fee_edge_filter=True)),
        ("+mtf_4h",             BacktestConfig(regime_mode="none", mtf_mode="4h", trailing_mode="fixed", fee_edge_filter=True)),
        ("+macro_1d",           BacktestConfig(regime_mode="none", mtf_mode="1d", trailing_mode="fixed", fee_edge_filter=True)),
        ("+mtf_4h_and_1d",      BacktestConfig(regime_mode="none", mtf_mode="4h_and_1d", trailing_mode="fixed", fee_edge_filter=True)),
        ("+bot_trail (BE1.5)",  BacktestConfig(regime_mode="none", mtf_mode="none", trailing_mode="bot_trail", fee_edge_filter=True)),
        ("+wide_trail (BE2.0)", BacktestConfig(regime_mode="none", mtf_mode="none", trailing_mode="wide_trail", fee_edge_filter=True)),
        ("+indirect_anti_crd",  BacktestConfig(regime_mode="none", mtf_mode="none", trailing_mode="fixed", fee_edge_filter=True, indirect_mode="anti_crowd")),
        ("+indirect_spot_flow", BacktestConfig(regime_mode="none", mtf_mode="none", trailing_mode="fixed", fee_edge_filter=True, indirect_mode="spot_and_flow")),
        ("+vol_targeting",      BacktestConfig(regime_mode="none", mtf_mode="none", trailing_mode="fixed", fee_edge_filter=True, vol_targeting=True)),
        ("+utc_07_21_only",     BacktestConfig(regime_mode="none", mtf_mode="none", trailing_mode="fixed", fee_edge_filter=True, utc_filter="us_eu_active")),
        ("+weekdays_only",      BacktestConfig(regime_mode="none", mtf_mode="none", trailing_mode="fixed", fee_edge_filter=True, utc_filter="weekdays_only")),
        ("+cooldown_3L",        BacktestConfig(regime_mode="none", mtf_mode="none", trailing_mode="fixed", fee_edge_filter=True, cooldown_losses=3, cooldown_bars=4)),
    ]

    ablation_summary: list[list] = []
    # Замеряем агрегированный эффект по пулу из 7 базовых стратегий на Train+WF_OOS (до Holdout!)
    base_metrics = None
    for vname, vcfg in ablation_variants:
        all_t: list[TradeRecord] = []
        for sid in ablation_strats:
            for sym, spec in all_specs[sid].items():
                b_bot, b_v2, b_mac, b_dir, b_vs = btc_ctx_map[sym]
                tr, _ = simulate_asset_strategy(
                    assets[sym], spec, vcfg, b_bot, b_v2, b_mac, b_dir, b_vs,
                    start_ts=TRAIN_START, end_ts=WF_OOS_END,
                )
                all_t.extend(tr)
        m = compute_metrics(all_t, years_span=6.33)
        if base_metrics is None:
            base_metrics = m
        d_sh = m["sharpe"] - base_metrics["sharpe"]
        d_dd = m["max_dd_pct"] - base_metrics["max_dd_pct"]
        ablation_summary.append([
            vname, m["n"], f"{m['win_rate']:.1f}%", f"{m['avg_r']:+.3f}",
            f"{m['pf']:.2f}", f"{m['sharpe']:.2f} ({d_sh:+.2f})",
            f"{m['max_dd_pct']:.1f}% ({d_dd:+.1f}%)", f"{m['med_mae_pct']:.2f}% / {m['med_mfe_pct']:.2f}%",
        ])

    # =========================================================================
    # 3. АТРИБУЦИЯ ФИЛЬТРОВ: СКОЛЬКО ПЛЮСОВЫХ VS МИНУСОВЫХ СДЕЛОК ОТРЕЗАЛИ?
    # =========================================================================
    # Берём сырые сделки 6 трендовых+флэт стратегий бота на Train+WF_OOS и проверяем, какие из них отрезал бы каждый фильтр
    raw_pool_trades: list[TradeRecord] = []
    for sid in ("ema_trend", "macd_trend", "donchian_20", "donchian_40", "momentum_24"):
        raw_pool_trades.extend(filter_trades_by_ts(trades_cache[(sid, "raw_fixed")], TRAIN_START, WF_OOS_END))

    # Строим быстрый индекс признаков по (symbol, entry_ts) -> bar_i (entry_i - 1)
    sym_ts_idx = {sym: {int(t): idx for idx, t in enumerate(a.ts)} for sym, a in assets.items()}
    filter_attr_rows: list[list] = []
    filter_checks = [
        ("bot_v1 regime_gate (flat/panic)", lambda a, bi, side, b_bot, b_v2, b_mac, b_dir: int(b_bot[bi]) in (0, 3)),
        ("v2_pct regime_gate (range/spike)", lambda a, bi, side, b_bot, b_v2, b_mac, b_dir: int(a.v2_regime[bi]) in (0, 2)),
        ("v2_pct HIGH_VOL_SPIKE only",      lambda a, bi, side, b_bot, b_v2, b_mac, b_dir: int(a.v2_regime[bi]) == 2),
        ("MTF 4h conflict",                 lambda a, bi, side, b_bot, b_v2, b_mac, b_dir: (side > 0 and int(a.mtf_4h[bi]) < 0) or (side < 0 and int(a.mtf_4h[bi]) > 0)),
        ("Macro 1d conflict / stress",      lambda a, bi, side, b_bot, b_v2, b_mac, b_dir: int(b_mac[bi]) == 2 or (side > 0 and int(b_dir[bi]) < 0) or (side < 0 and int(b_dir[bi]) > 0)),
        ("Adverse Funding (>0.05%/8h)",     lambda a, bi, side, b_bot, b_v2, b_mac, b_dir: side * float(a.funding_rate[bi]) > 0.0005),
        ("Overheated Basis (z > 2.2)",      lambda a, bi, side, b_bot, b_v2, b_mac, b_dir: side * float(a.basis_z[bi]) > 2.2),
        ("Adverse Taker Flow (<-0.35)",     lambda a, bi, side, b_bot, b_v2, b_mac, b_dir: side * float(a.taker_imb[bi]) < -0.35),
        ("Dead UTC hours (22..06 UTC)",     lambda a, bi, side, b_bot, b_v2, b_mac, b_dir: int(a.hour_utc[bi]) < 7 or int(a.hour_utc[bi]) > 21),
        ("Weekends (Sat/Sun UTC)",          lambda a, bi, side, b_bot, b_v2, b_mac, b_dir: int(a.dow_utc[bi]) >= 5),
    ]
    for fname, fn in filter_checks:
        blk_r, pass_r = [], []
        for tr in raw_pool_trades:
            a = assets[tr.symbol]
            ei = sym_ts_idx[tr.symbol].get(tr.entry_ts)
            if ei is None or ei <= 0:
                continue
            bi = ei - 1
            b_bot, b_v2, b_mac, b_dir, _ = btc_ctx_map[tr.symbol]
            if fn(a, bi, tr.side, b_bot, b_v2, b_mac, b_dir):
                blk_r.append(tr.r_multiple)
            else:
                pass_r.append(tr.r_multiple)
        if blk_r and pass_r:
            b_arr, p_arr = np.asarray(blk_r), np.asarray(pass_r)
            blk_loss_pct = float(np.mean(b_arr < 0) * 100)
            verdict = "ПОЛЕЗЕН" if float(np.mean(p_arr)) > float(np.mean(b_arr)) + 0.015 else (
                "ВРЕДИТ" if float(np.mean(b_arr)) > float(np.mean(p_arr)) + 0.015 else "НЕЙТРАЛЕН"
            )
            filter_attr_rows.append([
                fname, len(blk_r), f"{len(blk_r) / (len(blk_r) + len(pass_r)) * 100:.1f}%",
                f"{blk_loss_pct:.1f}%", f"{float(np.mean(b_arr)):+.3f}R", f"{float(np.mean(p_arr)):+.3f}R", verdict,
            ])

    # =========================================================================
    # 4. ТОП-КАНДИДАТЫ (ВЫБРАНЫ БЕЗ ПОДСМАТРИВАНИЯ В HOLDOUT) + ДЕТАЛЬНЫЙ РАЗБОР
    # =========================================================================
    # Берём лучшие уникальные стратегии (не более 1 лучшего профиля на стратегию)
    seen_s = set()
    top_unique: list[dict] = []
    for row in ranking_rows:
        if row["strategy"] not in seen_s and row["select_score"] > -50:
            seen_s.add(row["strategy"])
            top_unique.append(row)
        if len(top_unique) >= 8:
            break

    # Разбивка по волнам (2020-2026 + Holdout) для топ-6 уникальных стратегий
    wave_rows: list[list] = []
    all_waves_with_ho = WAVES + [("HOLDOUT_2026", HOLDOUT_START, HOLDOUT_END, holdout_years)]
    for cand in top_unique[:6]:
        trs = trades_cache[(cand["strategy"], cand["profile"])]
        cells = [f"{cand['strategy']} ({cand['profile']})"]
        for _, ws, we, wy in all_waves_with_ho:
            wt = filter_trades_by_ts(trs, ws, we)
            wm = compute_metrics(wt, years_span=wy)
            cells.append(f"{wm['net_ret_pct']:+.1f}% (n={wm['n']}, PF={wm['pf']:.2f})" if wm["n"] >= 3 else f"n={wm['n']}")
        wave_rows.append(cells)

    # Разбивка по микро-режимам v2 и макрофазам 1d для топ-5 стратегий (на всей истории до Holdout)
    regime_rows: list[list] = []
    macro_rows: list[list] = []
    for cand in top_unique[:6]:
        trs = filter_trades_by_ts(trades_cache[(cand["strategy"], cand["profile"])], TRAIN_START, WF_OOS_END)
        r_cells = [f"{cand['strategy']} ({cand['profile']})"]
        for rid in (0, 1, 2, 3):
            sub = [t for t in trs if t.v2_regime == rid]
            if len(sub) >= 5:
                avg_r = float(np.mean([t.r_multiple for t in sub]))
                wr = float(np.mean([t.net_ret_pct > 0 for t in sub]) * 100)
                r_cells.append(f"{avg_r:+.3f}R ({wr:.0f}%, n={len(sub)})")
            else:
                r_cells.append(f"n={len(sub)}")
        regime_rows.append(r_cells)

        m_cells = [f"{cand['strategy']} ({cand['profile']})"]
        for mid in (1, -1, 0, 2):  # bull, bear, sideways, stress
            sub = [t for t in trs if t.macro_1d == mid]
            if len(sub) >= 5:
                avg_r = float(np.mean([t.r_multiple for t in sub]))
                wr = float(np.mean([t.net_ret_pct > 0 for t in sub]) * 100)
                m_cells.append(f"{avg_r:+.3f}R ({wr:.0f}%, n={len(sub)})")
            else:
                m_cells.append(f"n={len(sub)}")
        macro_rows.append(m_cells)

    # =========================================================================
    # 5. MAE / MFE И ПРИЧИНЫ ВЫХОДА (ответ: режет ли трейлинг прибыль?)
    # =========================================================================
    exit_rows: list[list] = []
    for sid in ("ema_trend", "macd_trend", "donchian_20", "donchian_40", "rsi_mean_rev", "funding_carry", "donchian_spot_led", "vol_squeeze_breakout"):
        for pname in ("bot_current", "macro_indirect_fixed", "macro_indirect_wide"):
            trs = filter_trades_by_ts(trades_cache[(sid, pname)], TRAIN_START, WF_OOS_END)
            if len(trs) < 20:
                continue
            by_reason = defaultdict(list)
            for t in trs:
                by_reason[t.exit_reason].append(t.r_multiple)
            reasons_txt = ", ".join(
                f"{k}:{len(v)}({np.mean(v):+.2f}R)"
                for k, v in sorted(by_reason.items(), key=lambda x: -len(x[1]))[:4]
            )
            mae_p75 = float(np.percentile([t.mae_pct for t in trs], 25))  # 75% сделок не падают глубже этого
            mfe_p75 = float(np.percentile([t.mfe_pct for t in trs], 75))
            exit_rows.append([
                f"{sid} / {pname}", len(trs),
                f"{float(np.mean([t.r_multiple for t in trs])):+.3f}R",
                f"{float(np.median([t.mae_pct for t in trs])):.2f}% (p75={mae_p75:.2f}%)",
                f"{float(np.median([t.mfe_pct for t in trs])):.2f}% (p75={mfe_p75:.2f}%)",
                reasons_txt,
            ])

    # =========================================================================
    # 6. СЕЗОННОСТЬ UTC (ЧАСЫ И ДНИ НЕДЕЛИ: СВЕРКА TRAIN VS OOS!)
    # =========================================================================
    # Используем сделки топ-3 стратегий (без UTC-фильтра), чтобы проверить устойчивые окна
    top3_trades_tr: list[TradeRecord] = []
    top3_trades_oos: list[TradeRecord] = []
    for cand in top_unique[:3]:
        trs = trades_cache[(cand["strategy"], cand["profile"])]
        top3_trades_tr.extend(filter_trades_by_ts(trs, TRAIN_START, TRAIN_END))
        top3_trades_oos.extend(filter_trades_by_ts(trs, WF_OOS_START, WF_OOS_END))

    utc_hour_blocks = [
        ("00-03 UTC (Азия старт)",   range(0, 4)),
        ("04-07 UTC (Азия/Лондон)",  range(4, 8)),
        ("08-11 UTC (Европа)",       range(8, 12)),
        ("12-15 UTC (Открытие США)", range(12, 16)),
        ("16-19 UTC (США пик)",      range(16, 20)),
        ("20-23 UTC (Закрытие США)", range(20, 24)),
    ]
    utc_rows: list[list] = []
    for label, hrs in utc_hour_blocks:
        t_tr = [t.r_multiple for t in top3_trades_tr if t.hour_utc in hrs]
        t_oo = [t.r_multiple for t in top3_trades_oos if t.hour_utc in hrs]
        tr_avg = float(np.mean(t_tr)) if t_tr else 0.0
        oo_avg = float(np.mean(t_oo)) if t_oo else 0.0
        same_sign = "УСТОЙЧИВО" if (tr_avg * oo_avg > 0 and abs(tr_avg) > 0.02) else "ШУМ"
        utc_rows.append([label, len(t_tr), f"{tr_avg:+.3f}R", len(t_oo), f"{oo_avg:+.3f}R", same_sign])

    dow_names = ["Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Вс"]
    dow_rows: list[list] = []
    for d in range(7):
        t_tr = [t.r_multiple for t in top3_trades_tr if t.dow_utc == d]
        t_oo = [t.r_multiple for t in top3_trades_oos if t.dow_utc == d]
        tr_avg = float(np.mean(t_tr)) if t_tr else 0.0
        oo_avg = float(np.mean(t_oo)) if t_oo else 0.0
        same_sign = "УСТОЙЧИВО" if (tr_avg * oo_avg > 0 and abs(tr_avg) > 0.02) else "ШУМ"
        dow_rows.append([dow_names[d], len(t_tr), f"{tr_avg:+.3f}R", len(t_oo), f"{oo_avg:+.3f}R", same_sign])

    # =========================================================================
    # 7. СИЛА КОСВЕННЫХ ПРИЗНАКОВ (FUNDING / BASIS / SPOT SHARE / TAKER FLOW)
    # =========================================================================
    # Проверяем прогностическую ценность косвенных признаков на сырых трендовых сделках (Train vs OOS)
    raw_tr = filter_trades_by_ts(raw_pool_trades, TRAIN_START, TRAIN_END)
    raw_oo = filter_trades_by_ts(raw_pool_trades, WF_OOS_START, WF_OOS_END)

    indirect_rows: list[list] = []
    ind_buckets = [
        ("Funding: платим много (side*fr > +0.03%)", lambda t: t.side * t.funding_rate > 0.0003),
        ("Funding: нейтральный (|fr| <= 0.03%)",     lambda t: abs(t.funding_rate) <= 0.0003),
        ("Funding: ПОЛУЧАЕМ (side*fr < -0.01%)",     lambda t: t.side * t.funding_rate < -0.0001),
        ("Basis: сильный перегрев (side*basis > +8bp)", lambda t: t.side * t.basis_bps > 8.0),
        ("Basis: нейтральный (|basis| <= 8bp)",      lambda t: abs(t.basis_bps) <= 8.0),
        ("Basis: дисконт в нашу сторону (<-8bp)",    lambda t: t.side * t.basis_bps < -8.0),
        ("Spot Vol Share < 15% (рынок на плечах)",   lambda t: 0.0 <= t.spot_vol_share < 0.15),
        ("Spot Vol Share 15..35% (сбалансирован)",   lambda t: 0.15 <= t.spot_vol_share <= 0.35),
        ("Spot Vol Share > 35% (ведёт спот)",        lambda t: t.spot_vol_share > 0.35),
        ("Taker Flow с нами (side*imb > +0.15)",     lambda t: t.side * t.taker_imb > 0.15),
        ("Taker Flow нейтральный (|imb| <= 0.15)",   lambda t: abs(t.taker_imb) <= 0.15),
        ("Taker Flow против нас (side*imb < -0.15)", lambda t: t.side * t.taker_imb < -0.15),
    ]
    for label, cond in ind_buckets:
        a_tr = [t.r_multiple for t in raw_tr if cond(t)]
        a_oo = [t.r_multiple for t in raw_oo if cond(t)]
        v_tr = float(np.mean(a_tr)) if len(a_tr) >= 10 else 0.0
        v_oo = float(np.mean(a_oo)) if len(a_oo) >= 10 else 0.0
        wr_tr = float(np.mean([x > 0 for x in a_tr]) * 100) if a_tr else 0.0
        wr_oo = float(np.mean([x > 0 for x in a_oo]) * 100) if a_oo else 0.0
        cons = "ПОДТВЕРЖДЁН" if (v_tr * v_oo > 0 and abs(v_tr) > 0.015 and abs(v_oo) > 0.015) else "СМЕШАННО"
        indirect_rows.append([label, len(a_tr), f"{v_tr:+.3f}R ({wr_tr:.0f}%)", len(a_oo), f"{v_oo:+.3f}R ({wr_oo:.0f}%)", cons])

    # =========================================================================
    # 8. РАЗБИВКА ПО МОНЕТАМ (на топ-3 стратегиях)
    # =========================================================================
    coin_rows: list[list] = []
    all_top3 = [t for cand in top_unique[:3] for t in trades_cache[(cand["strategy"], cand["profile"])]]
    for sym in sorted(assets.keys()):
        ct = [t for t in all_top3 if t.symbol == sym]
        if not ct:
            continue
        ct_tr = filter_trades_by_ts(ct, TRAIN_START, WF_OOS_END)
        ct_ho = filter_trades_by_ts(ct, HOLDOUT_START, HOLDOUT_END)
        mt = compute_metrics(ct_tr, years_span=max(0.5, (min(WF_OOS_END, int(assets[sym].ts[-1])) - max(TRAIN_START, int(assets[sym].ts[0]))) / (365.25 * 86_400_000)))
        mh = compute_metrics(ct_ho, years_span=holdout_years)
        coin_rows.append([
            sym, int(assets[sym].year_utc[0]), mt["n"], f"{mt['win_rate']:.1f}%",
            f"{mt['avg_r']:+.3f}R", f"{mt['pf']:.2f}", f"{mt['sharpe']:.2f}",
            f"{mh['net_ret_pct']:+.1f}% (n={mh['n']})",
        ])

    # =========================================================================
    # 9. ПОРТФЕЛЬНАЯ СИМУЛЯЦИЯ (С ЛИМИТАМИ БОТА: MAX 5 ПОЗИЦИЙ, COOLDOWN, СИНХРОННОСТЬ)
    # =========================================================================
    log.info("Запуск портфельной симуляции топ-кандидатов и ансамблей...")
    port_candidates: list[tuple[str, list[TradeRecord]]] = []
    for cand in top_unique[:4]:
        lbl = f"Single: {cand['strategy']} ({cand['profile']})"
        port_candidates.append((lbl, trades_cache[(cand["strategy"], cand["profile"])]))

    # Ансамбль 1: Топ-3 диверсифицированные стратегии (выбраны строго по Train+WF_OOS!)
    ens_top3 = [t for cand in top_unique[:3] for t in trades_cache[(cand["strategy"], cand["profile"])]]
    port_candidates.append(("Ensemble_Top3_Unique", ens_top3))

    # Ансамбль 2: Текущий стек бота (`bot_current` по 6 базовым стратегиям) для честного сравнения!
    bot_now_trades = [
        t for sid in ("ema_trend", "macd_trend", "donchian_20", "rsi_mean_rev", "bb_mean_rev", "momentum_24", "cross_sectional_momentum", "funding_carry")
        for t in trades_cache[(sid, "bot_current")]
    ]
    port_candidates.append(("Baseline_Bot_Current_All8", bot_now_trades))

    # Ансамбль 3: Текущий стек бота без трейлинга (`bot_fixed_rr`)
    bot_fixed_trades = [
        t for sid in ("ema_trend", "macd_trend", "donchian_20", "rsi_mean_rev", "bb_mean_rev", "momentum_24", "cross_sectional_momentum", "funding_carry")
        for t in trades_cache[(sid, "bot_fixed_rr")]
    ]
    port_candidates.append(("Baseline_Bot_FixedRR_All8", bot_fixed_trades))

    port_rows: list[list] = []
    for pname, ptrades in port_candidates:
        p_tr = simulate_concurrent_portfolio(filter_trades_by_ts(ptrades, TRAIN_START, TRAIN_END), years_span=5.0)
        p_wf = simulate_concurrent_portfolio(filter_trades_by_ts(ptrades, WF_OOS_START, WF_OOS_END), years_span=1.33)
        p_ho = simulate_concurrent_portfolio(filter_trades_by_ts(ptrades, HOLDOUT_START, HOLDOUT_END), years_span=holdout_years)
        port_rows.append([
            pname,
            f"{p_tr['net_ret_pct']:+.1f}% (DD {p_tr['max_dd_pct']:.1f}%, Sh {p_tr['sharpe']:.2f}, n={p_tr['accepted']})",
            f"{p_wf['net_ret_pct']:+.1f}% (DD {p_wf['max_dd_pct']:.1f}%, Sh {p_wf['sharpe']:.2f}, n={p_wf['accepted']})",
            f"{p_ho['net_ret_pct']:+.1f}% (DD {p_ho['max_dd_pct']:.1f}%, Sh {p_ho['sharpe']:.2f}, n={p_ho['accepted']})",
            f"{p_tr['max_loss_streak']}L / {p_tr['max_concurrent_stops_24h']} ст/24ч",
        ])

    # =========================================================================
    # 10. 9-ЛЕТНЯЯ ПРОВЕРКА НА СПОТЕ (2017-2026 LONG-ONLY ДЛЯ КРУПНЫХ МАКРОЦИКЛОВ)
    # =========================================================================
    log.info("Проверка 9-летней спотовой истории (2017-2026, long-only макроциклы)...")
    spot_long_syms = ["BTC/USDT", "ETH/USDT", "BNB/USDT", "XRP/USDT", "LTC/USDT", "ADA/USDT"]
    spot_assets: dict[str, AssetData] = {}
    for sym in spot_long_syms:
        sa = load_asset(sym, dataset="spot", tf="1h")
        if sa is not None:
            spot_assets[sym] = sa
    spot_rows: list[list] = []
    if "BTC/USDT" in spot_assets:
        sbtc = spot_assets["BTC/USDT"]
        sbtc_vs = compute_btc_vol_scalar(sbtc, 0.20)
        sctx = {sym: align_btc_context(a, sbtc, sbtc_vs) for sym, a in spot_assets.items()}
        s_cfg = BacktestConfig(
            regime_mode="no_spike_only", mtf_mode="4h_and_1d", trailing_mode="fixed",
            fee_edge_filter=True, perp_maker_bps=4.0, perp_taker_bps=10.0, include_funding=False,
        )
        for sid in ("ema_trend", "ema_trend_slow", "donchian_40", "donchian_55", "macd_trend", "vol_squeeze_breakout"):
            st_all: list[TradeRecord] = []
            for sym, sa in spot_assets.items():
                sp = generate_strategy_signals(sa, sid)
                # На споте только LONG
                sp.directions = np.where(sp.directions > 0, 1, 0).astype(np.int8)
                b_bot, b_v2, b_mac, b_dir, b_vs = sctx[sym]
                tr, _ = simulate_asset_strategy(sa, sp, s_cfg, b_bot, b_v2, b_mac, b_dir, b_vs, start_ts=utc_ms("2017-09-01"), end_ts=HOLDOUT_END)
                st_all.extend(tr)
            # Разбиваем на эпохи: 2017-2019, 2020-2021, 2022-2023, 2024-2026
            epochs = [
                ("2017-19", utc_ms("2017-09-01"), utc_ms("2020-01-01"), 2.3),
                ("2020-21", utc_ms("2020-01-01"), utc_ms("2022-01-01"), 2.0),
                ("2022-23", utc_ms("2022-01-01"), utc_ms("2024-01-01"), 2.0),
                ("2024-26", utc_ms("2024-01-01"), HOLDOUT_END, 2.9),
            ]
            m_tot = compute_metrics(st_all, years_span=9.2)
            row = [sid, m_tot["n"], f"{m_tot['cagr_pct']:+.1f}%", f"{m_tot['max_dd_pct']:.1f}%", f"{m_tot['sharpe']:.2f}"]
            for _, es, ee, ey in epochs:
                em = compute_metrics(filter_trades_by_ts(st_all, es, ee), years_span=ey)
                row.append(f"{em['net_ret_pct']:+.1f}% (Sh {em['sharpe']:.2f})")
            spot_rows.append(row)

    # =========================================================================
    # 11. СОХРАНЕНИЕ best_configs.json И ai_analysis_packet.md
    # =========================================================================
    best_configs = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "selection_protocol": "Выбор строго по Train (2020-2024) + WF_OOS (2025-2026-04) + волновой устойчивости + DSR. Holdout (с 2026-05) не участвовал в отборе.",
        "top_candidates": [
            {
                "rank": idx + 1,
                "strategy": c["strategy"],
                "profile": c["profile"],
                "profile_params": PROFILES[c["profile"]].__dict__,
                "metrics": {
                    "select_score": c["select_score"],
                    "train_sharpe": c["train_sharpe"],
                    "train_dsr": c["train_dsr"],
                    "wf_oos_sharpe": c["wf_sharpe"],
                    "holdout_sharpe": c["holdout_sharpe"],
                    "holdout_ret_pct": c["holdout_ret_pct"],
                    "holdout_dd_pct": c["holdout_dd_pct"],
                    "pos_waves": c["pos_waves"],
                    "max_dd_all": c["max_dd_all"],
                },
            }
            for idx, c in enumerate(top_unique[:5])
        ],
    }
    best_path = REPORTS_DIR / "best_configs.json"
    best_path.write_text(json.dumps(best_configs, ensure_ascii=False, indent=2), encoding="utf-8")

    # Формируем компактный аналитический пакет для Antigravity / веб-Gemini
    md_parts: list[str] = []
    md_parts.append(f"# Аналитический пакет исторического бэктеста `crypto-bot` ({datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')})\n")
    md_parts.append(
        "> **Назначение:** Компактная сводка 7-летнего USD-M Futures + 9-летнего Spot бэктеста с Walk-Forward волнами, "
        "неприкосновенным Holdout, Ablation-тестом фильтров и анализом косвенных рыночных признаков (Funding, Basis, Spot Share, Taker Orderflow).\n"
        "> Файл самодостаточен: его можно разбирать как в Antigravity, так и напрямую в диалоговом Gemini.\n"
    )

    # Блок 1: Качество данных
    md_parts.append("## 1. Аудит скачанных архивов Binance Public Data\n")
    ds_by_type = defaultdict(list)
    for d in manifest["datasets"]:
        ds_by_type[d["dataset"]].append(d)
    audit_rows = []
    for ds_name in ("futures_um", "spot", "premium_index", "funding_rate"):
        items = ds_by_type.get(ds_name, [])
        if not items:
            continue
        tot_rows = sum(x["rows"] for x in items)
        us_fix = sum(x["microsec_rows_fixed"] for x in items)
        gaps = sum(x["gap_count"] for x in items)
        min_start = min(x["start_utc"] for x in items)
        max_end = max(x["end_utc"] for x in items)
        audit_rows.append([ds_name, len(items), f"{tot_rows:,}", min_start[:10], max_end[:10], gaps, f"{us_fix:,}"])
    md_parts.append(md_table(
        ["Датасет", "Монет", "Всего записей", "Начало", "Конец", "Дыр", "Починено µs (2025+)"],
        audit_rows,
    ))
    md_parts.append(
        f"\n- **Протокол честного отбора:** `Train` = 2020-01..2024-12 (5 лет), `WF_OOS` = 2025-01..2026-04 (1.33 г.), "
        f"**`HOLDOUT` (не участвовал в ранжировании!)** = 2026-05..{datetime.fromtimestamp(max_ts_ms/1000, tz=timezone.utc).strftime('%Y-%m-%d')} ({holdout_years:.2f} г.).\n"
        f"- **Издержки перпов:** Maker `2 bps` + `1 bps` проскальзывание на вход, Taker `5 bps` + `4 bps` проскальзывание на выход + реальный 8-часовой фандинг.\n"
    )

    # Блок 2: Топ-15 комбинаций (Стратегия × Профиль)
    md_parts.append("\n## 2. Топ-18 комбинаций (отранжированы строго по Train + WF_OOS + DSR, Holdout показан как экзамен)\n")
    top18_rows = []
    for r in ranking_rows[:18]:
        top18_rows.append([
            f"{r['strategy']} | {r['profile']}",
            r["select_score"],
            r["pos_waves"],
            f"{r['train_sharpe']:.2f} / {r['train_dsr']:.2f}",
            f"{r['train_ret_pct']:+.1f}% (DD {r['train_dd_pct']:.1f}%)",
            f"{r['wf_ret_pct']:+.1f}% (Sh {r['wf_sharpe']:.2f})",
            f"{r['holdout_ret_pct']:+.1f}% (Sh {r['holdout_sharpe']:.2f}, n={r['n_holdout']})",
            f"{r['win_rate']:.0f}% / {r['avg_r']:+.3f}R",
        ])
    md_parts.append(md_table(
        ["Стратегия | Профиль", "Score", "Волны+", "Train Sh/DSR", "Train Ret (DD)", "WF_OOS Ret (Sh)", "HOLDOUT (Экзамен)", "Win% / AvgR"],
        top18_rows,
    ))

    # Сравнение текущих стратегий бота в профиле bot_current vs их лучшем профиле
    md_parts.append("\n### Сравнение всех стратегий в текущем профиле бота (`bot_current`) vs лучший найденный профиль\n")
    by_strat = defaultdict(list)
    for r in ranking_rows:
        by_strat[r["strategy"]].append(r)
    comp_rows = []
    for sid in all_strategy_ids:
        cur = next((x for x in by_strat[sid] if x["profile"] == "bot_current"), None)
        best = max(by_strat[sid], key=lambda x: x["select_score"])
        cur_txt = f"Sh {cur['train_sharpe']:.2f}/{cur['wf_sharpe']:.2f} | HO {cur['holdout_ret_pct']:+.1f}%" if cur else "-"
        best_txt = f"**{best['profile']}**: Sh {best['train_sharpe']:.2f}/{best['wf_sharpe']:.2f} | HO {best['holdout_ret_pct']:+.1f}% (волны {best['pos_waves']})"
        comp_rows.append([sid, cur_txt, best_txt])
    md_parts.append(md_table(["Стратегия", "Сейчас (`bot_current`: Tr/WF | HO)", "Лучший профиль (Tr/WF | HO)"], comp_rows, ["l", "l", "l"]))

    # Блок 3: Walk-Forward по волнам
    md_parts.append("\n## 3. Устойчивость топ-6 стратегий по историческим волнам (2020–2026 + Holdout)\n")
    md_parts.append(md_table(
        ["Стратегия (профиль)", "W1 20-21 Бык", "W2 22 Медведь", "W3 23 Флэт", "W4 24 Бык", "W5 25-26 OOS", "HOLDOUT 26"],
        wave_rows,
    ))

    # Блок 4: Ablation Study и Атрибуция фильтров
    md_parts.append("\n## 4. Ablation Study — честный вклад каждого фильтра (пул 7 базовых стратегий, Train + WF_OOS)\n")
    md_parts.append(md_table(
        ["Модуль / Фильтр", "Сделок", "Win%", "Avg R", "PF", "Sharpe (Δ)", "MaxDD (Δ)", "Med MAE / MFE"],
        ablation_summary,
    ))

    md_parts.append("\n### Атрибуция фильтров (сколько убыточных vs прибыльных сделок отрезал каждый фильтр на сырых тренд-входах)\n")
    md_parts.append(md_table(
        ["Фильтр", "Отрезано", "Доля", "% убыт. среди отрезанных", "AvgR отрезанных", "AvgR пропущенных", "Вердикт"],
        filter_attr_rows,
    ))

    # Блок 5: Режимы и Макрофазы
    md_parts.append("\n## 5. Поведение топ-6 стратегий в микро-режимах (`1h`) и макрофазах (`1d`)\n")
    md_parts.append("### Микро-режимы (`v2_regime` на 1h)\n")
    md_parts.append(md_table(
        ["Стратегия", "LOW_VOL_RANGE", "TRENDING", "HIGH_VOL_SPIKE", "TRANSITIONAL"],
        regime_rows,
    ))
    md_parts.append("\n### Макрофазы (`macro_1d` BTC на 1d)\n")
    md_parts.append(md_table(
        ["Стратегия", "Bull Trend", "Bear Trend", "Sideways", "Macro Stress"],
        macro_rows,
    ))

    # Блок 6: MAE/MFE и причины выхода
    md_parts.append("\n## 6. Анализ MAE / MFE и причин выхода (нужен ли ранний безубыток/трейлинг?)\n")
    md_parts.append(md_table(
        ["Стратегия / Профиль", "Сделок", "Avg R", "MAE med (p75)", "MFE med (p75)", "Причины выхода: n (AvgR)"],
        exit_rows,
    ))

    # Блок 7: Косвенные признаки
    md_parts.append("\n## 7. Ценность косвенных рыночных признаков (Funding / Basis / Spot Share / Taker Flow)\n")
    md_parts.append(md_table(
        ["Косвенный признак (на сырых тренд-входах)", "N Train", "Train AvgR (Win%)", "N OOS", "OOS AvgR (Win%)", "Устойчивость"],
        indirect_rows,
    ))

    # Блок 8: Временная сезонность UTC
    md_parts.append("\n## 8. Временные окна (UTC часы и дни недели — сверка Train vs OOS)\n")
    md_parts.append(md_table(["Окно UTC", "N Train", "Train AvgR", "N OOS", "OOS AvgR", "Вывод"], utc_rows))
    md_parts.append("\n")
    md_parts.append(md_table(["День недели", "N Train", "Train AvgR", "N OOS", "OOS AvgR", "Вывод"], dow_rows))

    # Блок 9: По монетам
    md_parts.append("\n## 9. Разбивка по монетам (на пуле топ-3 стратегий)\n")
    md_parts.append(md_table(
        ["Пара", "С года", "Сделок (Tr+WF)", "Win%", "Avg R", "PF", "Sharpe", "Holdout Ret (n)"],
        coin_rows,
    ))

    # Блок 10: Портфельная симуляция с реальными лимитами бота
    md_parts.append("\n## 10. Портфельная симуляция (лимиты бота: max 5 позиций, max 4 в одну сторону, 1% риск, cooldown 3L)\n")
    md_parts.append(md_table(
        ["Портфель / Кандидат", "Train (2020-2024)", "WF_OOS (2025-26Q1)", "HOLDOUT (2026-05+)", "Стрик / Синхр. стопы"],
        port_rows,
    ))

    # Блок 11: 9-летний спот
    if spot_rows:
        md_parts.append("\n## 11. 9-летняя проверка на Spot (2017–2026, Long-Only, 6 старейших монет)\n")
        md_parts.append(md_table(
            ["Стратегия (Spot Long)", "Сделок", "CAGR", "MaxDD", "Sharpe", "2017-19", "2020-21", "2022-23", "2024-26"],
            spot_rows,
        ))

    packet_path = REPORTS_DIR / "ai_analysis_packet.md"
    packet_path.write_text("\n".join(md_parts), encoding="utf-8")
    log.info("Готово за %.1f сек! Пакет анализа: %s", time.time() - t0, packet_path)


if __name__ == "__main__":
    run_full_analysis()
