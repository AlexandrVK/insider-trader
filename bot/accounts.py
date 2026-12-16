"""Конфигурация виртуальных счетов (Paper Trading Arena): пресеты, валидация весов и хранение в БД."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Optional

from .config import FeaturesCfg, Settings
from .db import Database

DEFAULT_ACCOUNT_ID = "main"
ARENA_GENERATION = "v3_alpha_clean"

ALPHA_CORE_WEIGHTS: dict[str, float] = {
    "vol_squeeze_breakout": 0.60,
    "cross_sectional_momentum": 0.40,
    "flat": 0.0,
    "random_benchmark": 0.0,
}

COPY_ONLY_WEIGHTS: dict[str, float] = {
    "vol_squeeze_breakout": 0.0,
    "cross_sectional_momentum": 0.0,
    "flat": 1.0,
    "random_benchmark": 0.0,
}


@dataclass
class AccountSpec:
    id: str
    name: str
    description: str
    weight_mode: str = "fixed"  # "meta" | "fixed"
    weights: dict[str, float] = field(default_factory=dict)
    feature_overrides: dict[str, bool] = field(default_factory=dict)
    enabled: bool = True
    sort_order: int = 0


def default_account_specs() -> list[AccountSpec]:
    """5 сфокусированных счетов Арены v3.0 (только доказанные стратегии + чистый forward-тест Copytrading и LLM)."""
    alpha_base_feats = {
        "regime_gating": True,
        "v2_regime_matrix": True,
        "mtf_filter": True,
        "trailing_stop": True,
        "fee_edge_filter": True,
        "obi_filter": True,
        "indirect_filters": True,
        "maker_first": True,
        "closed_loop_learning": True,
        "funding_alpha": False,
        "cross_sectional_momentum": True,
        "vol_targeting": True,
        "meso_cycles": True,
        "storm_mode": True,
        "meta_labeling": False,
        "ai_review": False,
        "copytrading": False,
    }
    return [
        AccountSpec(
            id="main",
            name="Alpha Meso v3.1 — эталон (Vol35 + StormDetector)",
            description="Победитель 7-летнего Walk-Forward + Holdout: VolSqueeze 60% + XSec 40% (Vol35, risk 1.0%, cap 25%), v2-режимы, 2 мезо-цикла, StormDetector (в обвал >=5%/12ч блок лонгов + выдел. 5-й штормовой слот cascade_ignition), Maker-First.",
            weight_mode="fixed",
            weights=dict(ALPHA_CORE_WEIGHTS),
            feature_overrides=dict(alpha_base_feats),
            sort_order=0,
        ),
        AccountSpec(
            id="alpha_core_base",
            name="Alpha Core — чистый A/B без мезо-циклов",
            description="Идентичен main (VolSqueeze 60% + XSec 40%, v2-режимы + косвенные фильтры), но без мезо-циклов — честное живое A/B-сравнение вклада мезо-циклов.",
            weight_mode="fixed",
            weights=dict(ALPHA_CORE_WEIGHTS),
            feature_overrides={**alpha_base_feats, "meso_cycles": False},
            sort_order=1,
        ),
        AccountSpec(
            id="alpha_with_ai",
            name="Alpha Meso + ИИ-аналитики (LLM A/B тест)",
            description="Идентичен main, но с включённым каскадом 4 ИИ-аналитиков (Groq/AnyModel/OpenRouter) — живая проверка, добавляет ли LLM профит поверх чистой математики.",
            weight_mode="fixed",
            weights=dict(ALPHA_CORE_WEIGHTS),
            feature_overrides={**alpha_base_feats, "ai_review": True},
            sort_order=2,
        ),
        AccountSpec(
            id="copytrading_live",
            name="Hyperliquid Копитрейдинг (чистый forward-тест)",
            description="Изолированный тест согласованных входов топ-трейдеров Hyperliquid с жёстким RiskEngine, Perp-First, Maker-First, StormDetector, 0.5x в macro_stress и стоп-краном.",
            weight_mode="fixed",
            weights=dict(COPY_ONLY_WEIGHTS),
            feature_overrides={
                **alpha_base_feats,
                "v2_regime_matrix": True,
                "mtf_filter": False,
                "indirect_filters": False,
                "cross_sectional_momentum": False,
                "meso_cycles": False,
                "storm_mode": True,
                "copytrading": True,
            },
            sort_order=3,
        ),
        AccountSpec(
            id="alpha_plus_copy",
            name="Гибрид — Alpha Meso + Hyperliquid Копитрейдинг",
            description="Объединение лучшего доказанного квант-ядра (VolSqueeze 60% + XSec 40% + мезо-циклы) с сигналами топ-трейдеров Hyperliquid в одном портфеле.",
            weight_mode="fixed",
            weights=dict(ALPHA_CORE_WEIGHTS),
            feature_overrides={**alpha_base_feats, "copytrading": True},
            sort_order=4,
        ),
    ]


def normalize_weights(raw: dict[str, float], strategy_ids: list[str]) -> dict[str, float]:
    """Нормализует неотрицательные веса по списку strategy_ids (сумма = 1.0)."""
    cleaned: dict[str, float] = {}
    for sid in strategy_ids:
        val = float(raw.get(sid, 0.0) or 0.0)
        cleaned[sid] = max(0.0, val)
    total = sum(cleaned.values())
    if total <= 1e-12:
        non_flat = [s for s in strategy_ids if s not in ("flat", "random_benchmark")] or list(strategy_ids)
        w = round(1.0 / len(non_flat), 4)
        return {s: (w if s in non_flat else 0.0) for s in strategy_ids}
    return {s: round(v / total, 4) for s, v in cleaned.items()}


def build_features_cfg(base: FeaturesCfg, overrides: Optional[dict[str, bool]] = None) -> FeaturesCfg:
    """Создаёт независимую копию FeaturesCfg с применёнными переопределениями."""
    feat = base.model_copy(deep=True)
    if overrides:
        valid = feat.toggle_dict()
        for k, v in overrides.items():
            if k in valid:
                setattr(feat, k, bool(v))
    return feat


def _reset_legacy_arena_for_v3(db: Database) -> None:
    """Однократный чистый старт Арены v3.0: удаляет устаревшие счета/сделки v2, сохраняя кэш свечей и оценки источников."""
    with db.tx():
        for tbl in (
            "accounts", "portfolio_state", "positions", "bets",
            "orders", "fills", "rejected_signals", "snapshots", "risk_events",
        ):
            db.execute(f"DELETE FROM {tbl}")
        # Сбрасываем старые таймеры, веса и калибратор, но оставляем schema_version и телеметрию LLM
        db.execute(
            "DELETE FROM meta WHERE key LIKE 'bar:%' OR key LIKE 'partial:%' "
            "OR key LIKE 'timer:%' OR key LIKE 'meta_%' OR key LIKE 'acct:%' "
            "OR key IN ('features_json', 'calibrator_bins', 'mkt_funding_samples_json')"
        )
        db.set_meta("arena_generation", ARENA_GENERATION)


def ensure_default_accounts(db: Database, cfg: Settings, strategy_ids: list[str], now: Optional[float] = None) -> list[dict]:
    """Гарантирует наличие чистой 5-счётной Арены v3.0 (при первом запуске поверх старой БД v2 выполняет чистый старт)."""
    ts = now if now is not None else time.time()
    gen = db.get_meta("arena_generation")
    if gen != ARENA_GENERATION:
        _reset_legacy_arena_for_v3(db)

    existing = {r["id"]: r for r in db.query("SELECT * FROM accounts")}
    base_feats = cfg.features.toggle_dict()
    need_v320_mig = db.get_meta("migration:v320_features") != "1"

    with db.tx():
        for spec in default_account_specs():
            if spec.id in existing:
                # Бесшовная миграция новых флагов (например, storm_mode v3.1 / v3.2) без сброса истории и ручных правок
                try:
                    cur_feats = json.loads(existing[spec.id].get("features_json") or "{}")
                except Exception:
                    cur_feats = {}
                changed = False
                for fk, fval in spec.feature_overrides.items():
                    if fk in base_feats and fk not in cur_feats:
                        cur_feats[fk] = bool(fval)
                        changed = True
                if need_v320_mig:
                    # Однократная миграция v3.2.0: отключаем доказанно вредный meta_labeling (OOS Sh 1.47 -> 0.32)
                    # и включаем storm_mode + v2_regime_matrix для защиты copytrading_live в macro_stress/обвалах
                    if cur_feats.get("meta_labeling") is not False:
                        cur_feats["meta_labeling"] = False
                        changed = True
                    if spec.id == "copytrading_live":
                        for fk in ("storm_mode", "v2_regime_matrix"):
                            if cur_feats.get(fk) is not True:
                                cur_feats[fk] = True
                                changed = True
                if changed:
                    db.execute(
                        "UPDATE accounts SET features_json=? WHERE id=?",
                        (json.dumps(cur_feats, ensure_ascii=False), spec.id),
                    )
                continue
            feats = dict(base_feats)
            feats.update({k: bool(v) for k, v in spec.feature_overrides.items() if k in base_feats})

            if spec.weight_mode == "fixed":
                weights = normalize_weights(spec.weights, strategy_ids)
            else:
                weights = {}

            db.execute(
                "INSERT INTO accounts (id, name, description, enabled, weight_mode, weights_json, features_json, created_ts, sort_order) "
                "VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    spec.id,
                    spec.name,
                    spec.description,
                    int(spec.enabled),
                    spec.weight_mode,
                    json.dumps(weights, ensure_ascii=False),
                    json.dumps(feats, ensure_ascii=False),
                    ts,
                    spec.sort_order,
                ),
            )
        if need_v320_mig:
            db.set_meta("migration:v320_features", "1")

    return db.query("SELECT * FROM accounts ORDER BY sort_order ASC, id ASC")
