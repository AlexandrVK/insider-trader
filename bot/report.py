"""Этап 6: полноценная оценка, статистический вердикт, Monte Carlo, bootstrap CI, атрибуция PnL, арена счетов, MD/HTML/CSV."""
from __future__ import annotations

import csv
import html
import json
import math
import time
from collections import Counter
from pathlib import Path
from typing import Optional

import numpy as np

from .accounts import DEFAULT_ACCOUNT_ID
from .config import Settings, load_config
from .db import Database


def max_drawdown(values: list[float]) -> float:
    peak, dd = 0.0, 0.0
    for v in values:
        peak = max(peak, v)
        if peak > 0:
            dd = max(dd, (peak - v) / peak)
    return dd * 100.0


def bootstrap_expectancy_ci(pnls: list[float], n_boot: int = 500, seed: int = 42) -> tuple[float, float]:
    if len(pnls) < 5:
        return (float("nan"), float("nan"))
    arr = np.asarray(pnls, dtype=float)
    rng = np.random.default_rng(seed)
    means = [float(np.mean(rng.choice(arr, size=len(arr), replace=True))) for _ in range(n_boot)]
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def monte_carlo_percentile(pnls: list[float], n_sim: int = 500, seed: int = 42) -> float:
    if len(pnls) < 5:
        return 50.0
    arr = np.asarray(pnls, dtype=float)
    actual = float(np.sum(arr))
    rng = np.random.default_rng(seed)
    sims = [float(np.sum(np.abs(arr) * rng.choice([-1.0, 1.0], size=len(arr)))) for _ in range(n_sim)]
    return float(np.mean([1.0 if actual > s else 0.0 for s in sims]) * 100.0)


def trade_stats(rows: list[dict]) -> dict:
    pnl = [float(r["pnl"] or 0.0) for r in rows]
    n = len(pnl)
    if n == 0:
        return {"n": 0}
    arr = np.asarray(pnl, dtype=float)
    wins = arr[arr > 0]
    losses = arr[arr <= 0]
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    down_std = float(np.std(losses, ddof=1)) if len(losses) > 1 else 0.0
    sharpe = (mean / std * math.sqrt(n)) if std > 1e-12 else 0.0
    sortino = (mean / down_std * math.sqrt(n)) if down_std > 1e-12 else 0.0
    gl = float(-np.sum(losses))
    pf = (float(np.sum(wins)) / gl) if gl > 0 else (float("inf") if len(wins) else 0.0)
    ci_lo, ci_hi = bootstrap_expectancy_ci(pnl)
    max_single_share = (float(np.max(wins)) / float(np.sum(arr))) if len(wins) and np.sum(arr) > 0 else 1.0
    return {
        "n": n,
        "win_rate": len(wins) / n * 100.0,
        "total": float(np.sum(arr)),
        "expectancy": mean,
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "profit_factor": pf,
        "sharpe": sharpe,
        "sortino": sortino,
        "mc_percentile": monte_carlo_percentile(pnl),
        "max_single_trade_share": max_single_share,
        "fees": sum(float(r["fees"] or 0.0) for r in rows),
        "mae_pct": sum(float(r["mae_pct"] or 0.0) for r in rows) / n,
        "mfe_pct": sum(float(r["mfe_pct"] or 0.0) for r in rows) / n,
    }


def evaluate_verdict(all_real_stats: dict, days: float, dd_pct: float, cfg: Settings) -> tuple[str, str]:
    v = cfg.verdict
    n = all_real_stats.get("n", 0)
    weeks = days / 7.0
    if weeks < v.min_weeks or n < v.min_trades:
        return (
            "не доказано",
            f"Недостаточно данных: {n} сделок за {weeks:.1f} нед. (пороги: >= {v.min_trades} сделок и >= {v.min_weeks} нед.).",
        )
    ok_sharpe = all_real_stats["sharpe"] > v.min_sharpe
    ok_dd = dd_pct < v.max_drawdown_pct
    ok_pf = all_real_stats["profit_factor"] > v.min_profit_factor
    ok_ci = not math.isnan(all_real_stats["ci_lo"]) and all_real_stats["ci_lo"] > 0
    ok_conc = all_real_stats["max_single_trade_share"] < 0.45

    if ok_sharpe and ok_dd and ok_pf and ok_ci and ok_conc:
        return (
            "статистически подтверждено",
            f"Sharpe={all_real_stats['sharpe']:.2f}, PF={all_real_stats['profit_factor']:.2f}, "
            f"DD={dd_pct:.1f}%, CI_lo={all_real_stats['ci_lo']:.2f} > 0, MC={all_real_stats['mc_percentile']:.0f}%.",
        )
    if all_real_stats["total"] > 0 and ok_dd and all_real_stats["profit_factor"] > 1.05:
        return (
            "обнадёживающе",
            f"Положительный результат (PnL={all_real_stats['total']:.2f}, PF={all_real_stats['profit_factor']:.2f}), "
            "но не все статистические пороги пройдены.",
        )
    return (
        "не доказано",
        f"Стратегии не превосходят пороги (Sharpe={all_real_stats['sharpe']:.2f}, PF={all_real_stats['profit_factor']:.2f}, DD={dd_pct:.1f}%).",
    )


def build_accounts_leaderboard(db: Database, cfg: Settings, live_equities: Optional[dict[str, float]] = None,
                               live_open_counts: Optional[dict[str, int]] = None) -> list[dict]:
    """Строит сводку всех виртуальных счетов для сравнения на веб-панели и в отчётах."""
    accts = db.query("SELECT * FROM accounts ORDER BY sort_order ASC, id ASC")
    if not accts:
        accts = [{
            "id": DEFAULT_ACCOUNT_ID,
            "name": "Основной",
            "description": "",
            "enabled": 1,
            "weight_mode": "meta",
            "weights_json": "{}",
            "features_json": "{}",
        }]

    out: list[dict] = []
    for a in accts:
        aid = a["id"]
        snaps = db.query("SELECT ts, equity FROM snapshots WHERE account_id=? ORDER BY ts", (aid,))
        bets = db.query("SELECT * FROM bets WHERE status='closed' AND account_id=?", (aid,))
        real_bets = [b for b in bets if not b.get("benchmark")]
        st_all = trade_stats(bets)
        st_real = trade_stats(real_bets)

        ps = db.one("SELECT initial_capital, cash FROM portfolio_state WHERE account_id=?", (aid,))
        eq0 = float(ps["initial_capital"]) if (ps and ps.get("initial_capital")) else cfg.capital.initial_usdt
        if live_equities and aid in live_equities:
            eq1 = float(live_equities[aid])
        elif snaps:
            eq1 = float(snaps[-1]["equity"])
        elif ps and ps.get("cash") is not None:
            eq1 = float(ps["cash"])
        else:
            eq1 = eq0

        dd = max_drawdown([eq0] + [float(s["equity"]) for s in snaps] + [eq1])
        ret_pct = (eq1 / eq0 - 1.0) * 100.0 if eq0 > 0 else 0.0
        days = ((snaps[-1]["ts"] - snaps[0]["ts"]) / 86400.0) if len(snaps) >= 2 else 0.0
        if live_open_counts and aid in live_open_counts:
            open_cnt = int(live_open_counts[aid])
        else:
            open_row = db.one("SELECT COUNT(*) AS n FROM positions WHERE status='open' AND account_id=?", (aid,))
            open_cnt = int(open_row["n"] if open_row else 0)

        pf_val = st_real.get("profit_factor", 0.0) if st_real.get("n") else st_all.get("profit_factor", 0.0)
        if not math.isfinite(pf_val):
            pf_val = None
        sharpe_val = st_real.get("sharpe", 0.0) if st_real.get("n") else st_all.get("sharpe", 0.0)
        wr_val = st_real.get("win_rate", 0.0) if st_real.get("n") else st_all.get("win_rate", 0.0)

        try:
            feats = json.loads(a.get("features_json") or "{}")
        except Exception:
            feats = {}
        try:
            weights = json.loads(a.get("weights_json") or "{}")
        except Exception:
            weights = {}

        out.append({
            "id": aid,
            "name": a.get("name") or aid,
            "description": a.get("description") or "",
            "enabled": bool(a.get("enabled", 1)),
            "weight_mode": a.get("weight_mode") or "meta",
            "initial_capital": round(eq0, 2),
            "equity": round(eq1, 2),
            "return_pct": round(ret_pct, 3),
            "realized_pnl": round(float(st_all.get("total", 0.0)), 2),
            "real_pnl": round(float(st_real.get("total", 0.0)), 2),
            "fees": round(float(st_all.get("fees", 0.0)), 2),
            "n_trades": int(st_all.get("n", 0)),
            "real_trades": int(st_real.get("n", 0)),
            "win_rate": round(float(wr_val), 1),
            "profit_factor": round(float(pf_val), 2) if pf_val is not None else None,
            "sharpe": round(float(sharpe_val), 2),
            "max_drawdown_pct": round(dd, 2),
            "open_positions": open_cnt,
            "days": round(days, 2),
            "features": feats,
            "weights": weights,
        })
    return out


def build_report(
    db: Database,
    cfg: Settings,
    out_dir: Optional[str] = None,
    now: Optional[float] = None,
    account_id: str = DEFAULT_ACCOUNT_ID,
    include_leaderboard: bool = True,
) -> dict:
    now = now or time.time()
    out = Path(out_dir or cfg.storage.report_dir)
    out.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M", time.gmtime(now))
    aid = (account_id or DEFAULT_ACCOUNT_ID).strip() or DEFAULT_ACCOUNT_ID

    acct_row = db.one("SELECT * FROM accounts WHERE id=?", (aid,))
    acct_name = (acct_row["name"] if acct_row else aid)

    snaps = db.query("SELECT ts, equity, cash, exposure, drawdown FROM snapshots WHERE account_id=? ORDER BY ts", (aid,))
    bets = db.query("SELECT * FROM bets WHERE status='closed' AND account_id=?", (aid,))
    real_bets = [b for b in bets if not b.get("benchmark")]
    ai_bets = [b for b in real_bets if b.get("ai_assisted")]
    no_ai_bets = [b for b in real_bets if not b.get("ai_assisted")]

    by_s: dict[str, list] = {}
    for b in bets:
        by_s.setdefault(b["strategy_id"], []).append(b)
    stats = {sid: trade_stats(rows) for sid, rows in by_s.items()}
    real_agg = trade_stats(real_bets)

    t0 = snaps[0]["ts"] if snaps else now
    t1 = snaps[-1]["ts"] if snaps else now
    days = (t1 - t0) / 86400.0
    ps = db.one("SELECT initial_capital FROM portfolio_state WHERE account_id=?", (aid,))
    eq0 = float(ps["initial_capital"]) if (ps and ps.get("initial_capital")) else cfg.capital.initial_usdt
    eq1 = snaps[-1]["equity"] if snaps else eq0
    dd = max_drawdown([eq0] + [s["equity"] for s in snaps])
    ret = (eq1 / eq0 - 1.0) * 100.0 if eq0 > 0 else 0.0
    calmar = (ret / dd) if dd > 0 else 0.0
    category, detail = evaluate_verdict(real_agg, days, dd, cfg)

    rej = Counter()
    for r in db.query("SELECT reasons_json FROM rejected_signals WHERE account_id=?", (aid,)):
        for reason in json.loads(r["reasons_json"]):
            rej[reason.split(":")[0]] += 1

    leaderboard = build_accounts_leaderboard(db, cfg) if include_leaderboard else []

    L = [
        f"# Отчёт paper-торговли — счёт `{aid}` ({acct_name}) · {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime(now))}", "",
        "> Бумажная торговля (paper). Обещаний прибыли нет. Бэктест LLM ненадёжен — учитывается только forward-тест.", "",
        f"## Вердикт: **{category.upper()}**",
        detail, "",
        "## Сводка портфеля",
        f"- Счёт: `{aid}` — {acct_name}",
        f"- Период: {days:.1f} дн. ({len(snaps)} снимков)",
        f"- Капитал: {eq0:,.2f} -> {eq1:,.2f} USDT ({ret:+.2f}%)",
        f"- Max Drawdown: {dd:.2f}% | Calmar: {calmar:.2f}",
        f"- Закрытых сделок (всего / без бенчмарка): {len(bets)} / {len(real_bets)}",
        f"- Атрибуция ИИ: с ИИ ({len(ai_bets)} сд., PnL={sum(b['pnl'] or 0 for b in ai_bets):.2f}) "
        f"vs без ИИ ({len(no_ai_bets)} сд., PnL={sum(b['pnl'] or 0 for b in no_ai_bets):.2f})", "",
    ]

    if len(leaderboard) > 1:
        L += [
            "## Сравнение виртуальных счетов (Арена)",
            "| Счёт | Описание | Режим весов | Капитал $ | Доход % | Net PnL $ | Сделок | Win% | PF | Sharpe | Max DD% |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for row in sorted(leaderboard, key=lambda x: (-x["return_pct"], x["id"])):
            pf_s = f"{row['profit_factor']:.2f}" if row["profit_factor"] is not None else "inf"
            st_flag = "" if row["enabled"] else " [выкл]"
            L.append(
                f"| `{row['id']}`{st_flag} | {row['name']} | {row['weight_mode']} | {row['equity']:.2f} | "
                f"{row['return_pct']:+.2f}% | {row['realized_pnl']:+.2f} | {row['n_trades']} | "
                f"{row['win_rate']:.1f} | {pf_s} | {row['sharpe']:.2f} | {row['max_drawdown_pct']:.2f}% |"
            )
        L.append("")

    L += [
        "## По стратегиям",
        "| Стратегия | Сделок | Win% | PnL USDT | Ожидание | Sharpe | Sortino | PF | MC% |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for sid, st in sorted(stats.items()):
        L.append(
            f"| {sid} | {st['n']} | {st['win_rate']:.1f} | {st['total']:.2f} | {st['expectancy']:.2f} | "
            f"{st['sharpe']:.2f} | {st['sortino']:.2f} | {st['profit_factor']:.2f} | {st['mc_percentile']:.0f} |"
        )
    if not stats:
        L.append("| (закрытых сделок пока нет) | 0 | - | - | - | - | - | - | - |")

    L += ["", "## Отклонённые сигналы", ""] + ([f"- {k}: {v}" for k, v in rej.most_common()] or ["- нет"])
    md_text = "\n".join(L)

    suffix = "" if aid == DEFAULT_ACCOUNT_ID else f"_{aid}"
    md_path = out / f"report_{stamp}{suffix}.md"
    md_path.write_text(md_text, encoding="utf-8")

    html_path = out / f"report_{stamp}{suffix}.html"
    html_path.write_text(
        f"<!doctype html><html lang='ru'><meta charset='utf-8'><title>Report {stamp} ({aid})</title>"
        f"<body style='font-family:system-ui;max-width:1020px;margin:24px auto;background:#111;color:#eee;padding:16px'>"
        f"<pre style='white-space:pre-wrap'>{html.escape(md_text)}</pre></body></html>",
        encoding="utf-8",
    )

    csv_path = out / f"trades_{stamp}{suffix}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["account_id", "id", "symbol", "instrument", "side", "strategy", "ai_assisted", "entry_px", "exit_px", "pnl", "fees", "exit_reason"])
        for b in bets:
            w.writerow([aid, b["id"], b["symbol"], b["instrument"], b["side"], b["strategy_id"], b.get("ai_assisted", 0),
                        b["entry_px"], b["exit_px"], b["pnl"], b["fees"], b["exit_reason"]])

    return {
        "account_id": aid,
        "paths": {"md": str(md_path), "html": str(html_path), "trades_csv": str(csv_path)},
        "stats": stats,
        "leaderboard": leaderboard,
        "verdict_category": category,
        "verdict": f"{category}: {detail}",
        "return_pct": ret,
        "days": days,
    }


if __name__ == "__main__":
    cfg = load_config("config.yaml")
    db = Database(cfg.storage.db_path)
    res = build_report(db, cfg)
    print(Path(res["paths"]["md"]).read_text(encoding="utf-8"))
