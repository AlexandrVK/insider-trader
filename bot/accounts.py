"""Конфигурация виртуальных счетов (Paper Trading Arena): пресеты, валидация весов и хранение в БД."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Optional

from .config import FeaturesCfg, Settings
from .db import Database

DEFAULT_ACCOUNT_ID = "main"

EQUAL_ACTIVE_WEIGHTS: dict[str, float] = {
    "ema_trend": 0.12,
    "macd_trend": 0.12,
    "donchian_breakout": 0.12,
    "rsi_mean_rev": 0.12,
    "bb_mean_rev": 0.12,
    "momentum": 0.12,
    "cross_sectional_momentum": 0.12,
    "funding_carry": 0.12,
    "flat": 0.0,
    "random_benchmark": 0.04,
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
    """8 осмысленных виртуальных счетов, каждый проверяет отдельную торговую гипотезу."""
    return [
        AccountSpec(
            id="main",
            name="Основной — все модули + MetaSelector",
            description="Текущий эталонный счёт с авто-ребалансом MetaSelector (сохраняет всю историю).",
            weight_mode="meta",
            weights={},
            feature_overrides={},
            sort_order=0,
        ),
        AccountSpec(
            id="raw_algo",
            name="Чистый алгоритм — без фильтров и ИИ",
            description="Прямая торговля базовыми стратегиями с равными весами без доп. фильтров, ИИ и карантина.",
            weight_mode="fixed",
            weights=dict(EQUAL_ACTIVE_WEIGHTS),
            feature_overrides={
                "regime_gating": False,
                "mtf_filter": False,
                "trailing_stop": False,
                "fee_edge_filter": False,
                "obi_filter": False,
                "maker_first": True,
                "closed_loop_learning": False,
                "funding_alpha": True,
                "cross_sectional_momentum": True,
                "vol_targeting": False,
                "meta_labeling": False,
                "ai_review": False,
                "copytrading": False,
            },
            sort_order=1,
        ),
        AccountSpec(
            id="quant_no_ai",
            name="Квант без ИИ — фильтры A+B, равные веса",
            description="Все технические фильтры этапов A+B+C включены, LLM-вето отключено, 100% капитала в работе.",
            weight_mode="fixed",
            weights=dict(EQUAL_ACTIVE_WEIGHTS),
            feature_overrides={
                "regime_gating": True,
                "mtf_filter": True,
                "trailing_stop": True,
                "fee_edge_filter": True,
                "obi_filter": True,
                "maker_first": True,
                "closed_loop_learning": True,
                "funding_alpha": True,
                "cross_sectional_momentum": True,
                "vol_targeting": False,
                "meta_labeling": True,
                "ai_review": False,
                "copytrading": True,
            },
            sort_order=2,
        ),
        AccountSpec(
            id="active_full",
            name="Активный — все модули + ИИ, без карантина 73%",
            description="Полный стек модулей и ИИ-аналитиков, но равные веса стратегий вместо 73% кэша в flat.",
            weight_mode="fixed",
            weights=dict(EQUAL_ACTIVE_WEIGHTS),
            feature_overrides={
                "regime_gating": True,
                "mtf_filter": True,
                "trailing_stop": True,
                "fee_edge_filter": True,
                "obi_filter": True,
                "maker_first": True,
                "closed_loop_learning": True,
                "funding_alpha": True,
                "cross_sectional_momentum": True,
                "vol_targeting": False,
                "meta_labeling": True,
                "ai_review": True,
                "copytrading": True,
            },
            sort_order=3,
        ),
        AccountSpec(
            id="trend_focus",
            name="Тренд-фокус — MACD 40% / EMA 30% / Donchian 30%",
            description="Концентрация на трендовых стратегиях с MTF 4h и трейлингом, без шумовых контртрендов.",
            weight_mode="fixed",
            weights={
                "ema_trend": 0.30,
                "macd_trend": 0.40,
                "donchian_breakout": 0.30,
                "rsi_mean_rev": 0.0,
                "bb_mean_rev": 0.0,
                "momentum": 0.0,
                "cross_sectional_momentum": 0.0,
                "funding_carry": 0.0,
                "flat": 0.0,
                "random_benchmark": 0.0,
            },
            feature_overrides={
                "regime_gating": True,
                "mtf_filter": True,
                "trailing_stop": True,
                "fee_edge_filter": True,
                "obi_filter": True,
                "maker_first": True,
                "closed_loop_learning": True,
                "funding_alpha": True,
                "cross_sectional_momentum": False,
                "vol_targeting": False,
                "meta_labeling": True,
                "ai_review": False,
                "copytrading": False,
            },
            sort_order=4,
        ),
        AccountSpec(
            id="meanrev_alpha",
            name="Флэт и альфа — RSI / BB / Funding / XSec",
            description="Контртренд (RSI+BB без жёсткого regime_gate) + кросс-моментум к BTC и сбор фандинга.",
            weight_mode="fixed",
            weights={
                "ema_trend": 0.0,
                "macd_trend": 0.0,
                "donchian_breakout": 0.0,
                "rsi_mean_rev": 0.25,
                "bb_mean_rev": 0.25,
                "momentum": 0.0,
                "cross_sectional_momentum": 0.25,
                "funding_carry": 0.25,
                "flat": 0.0,
                "random_benchmark": 0.0,
            },
            feature_overrides={
                "regime_gating": False,
                "mtf_filter": False,
                "trailing_stop": False,
                "fee_edge_filter": True,
                "obi_filter": True,
                "maker_first": True,
                "closed_loop_learning": True,
                "funding_alpha": True,
                "cross_sectional_momentum": True,
                "vol_targeting": False,
                "meta_labeling": True,
                "ai_review": False,
                "copytrading": False,
            },
            sort_order=5,
        ),
        AccountSpec(
            id="fixed_rr",
            name="Жёсткий SL/TP — без трейлинга и безубытка",
            description="Проверка гипотезы, что безубыток/трейлинг выбивает прибыльные сделки раньше тейка.",
            weight_mode="fixed",
            weights=dict(EQUAL_ACTIVE_WEIGHTS),
            feature_overrides={
                "regime_gating": True,
                "mtf_filter": True,
                "trailing_stop": False,
                "fee_edge_filter": True,
                "obi_filter": True,
                "maker_first": True,
                "closed_loop_learning": True,
                "funding_alpha": True,
                "cross_sectional_momentum": True,
                "vol_targeting": False,
                "meta_labeling": True,
                "ai_review": True,
                "copytrading": True,
            },
            sort_order=6,
        ),
        AccountSpec(
            id="sandbox",
            name="Ручной полигон — свободные настройки",
            description="Свободный счёт для ручных экспериментов с галочками и весами стратегий.",
            weight_mode="fixed",
            weights=dict(EQUAL_ACTIVE_WEIGHTS),
            feature_overrides={
                "vol_targeting": False,
            },
            sort_order=7,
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
        # Фолбэк: равные веса на все стратегии кроме flat
        non_flat = [s for s in strategy_ids if s != "flat"] or list(strategy_ids)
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


def ensure_default_accounts(db: Database, cfg: Settings, strategy_ids: list[str], now: Optional[float] = None) -> list[dict]:
    """Создаёт недостающие дефолтные счета в таблице accounts, не затирая уже сохранённые настройки."""
    ts = now if now is not None else time.time()
    existing = {r["id"]: r for r in db.query("SELECT * FROM accounts")}
    base_feats = cfg.features.toggle_dict()

    # Для main подхватываем существующий meta['features_json'] при первом создании записи accounts
    main_legacy_raw = db.get_meta("features_json")
    main_legacy_feats: dict[str, bool] = {}
    if main_legacy_raw:
        try:
            parsed = json.loads(main_legacy_raw)
            if isinstance(parsed, dict):
                main_legacy_feats = {k: bool(v) for k, v in parsed.items() if k in base_feats}
        except Exception:
            pass

    with db.tx():
        for spec in default_account_specs():
            if spec.id in existing:
                continue
            feats = dict(base_feats)
            if spec.id == DEFAULT_ACCOUNT_ID and main_legacy_feats:
                feats.update(main_legacy_feats)
            else:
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

    return db.query("SELECT * FROM accounts ORDER BY sort_order ASC, id ASC")
