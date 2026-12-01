"""Загрузчик максимальной доступной истории с Binance Public Data (data.binance.vision).

Скачивает и верифицирует все 4 вида данных для выбранных пар:
  1. USD-M Futures 1h klines (OHLCV + quote_volume + taker_buy_quote — прокси CVD/ордерфлоу)
  2. USD-M Futures 8h fundingRate (реальные исторические ставки фандинга)
  3. USD-M Futures 1h premiumIndexKlines (исторический базис/премия перпа к споту)
  4. Spot 1h klines (максимальная история с 2017 г. + спотовый объём для доли спот/перп)

Особенности:
  - Автоматически обнаруживает доступные месячные и последние дневные ZIP-архивы через S3 XML-листинг.
  - Нормализует timestamp в UTC миллисекунды (включая переход Binance Spot на микросекунды с 2025 г.).
  - Проверяет дубликаты, пропуски, нулевые/аномальные свечи и сохраняет быстрый кэш в `data/history/*.npz`
    и сводку качества в `data/history/manifest.json`.
  - Не требует pandas/pyarrow — работает на чистом numpy + aiohttp (уже в `.venv`).
"""
from __future__ import annotations

import asyncio
import csv
import glob
import io
import json
import logging
import sqlite3
import sys
import time
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import aiohttp
import numpy as np

# Кодировка UTF-8 в консоли Windows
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
log = logging.getLogger("research.data_loader")

S3_LIST_URL = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
CDN_BASE_URL = "https://data.binance.vision"
S3_NS = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}

ROOT_DIR = Path(__file__).resolve().parent.parent
HISTORY_DIR = ROOT_DIR / "data" / "history"
MANIFEST_PATH = HISTORY_DIR / "manifest.json"

# Базовые ликвидные мейджоры с длинной историей (защита от survivorship bias)
CORE_MAJORS = [
    "BTC/USDT",
    "ETH/USDT",
    "SOL/USDT",
    "BNB/USDT",
    "XRP/USDT",
    "DOGE/USDT",
    "ADA/USDT",
    "AVAX/USDT",
    "LINK/USDT",
    "LTC/USDT",
    "NEAR/USDT",
    "AAVE/USDT",
    "ZEC/USDT",
    "SUI/USDT",
    "HYPE/USDT",
]

KLINE_FIELDS = (
    "ts",               # int64 UTC ms (open time)
    "o", "h", "l", "c", # float64 OHLC
    "v",                # float64 base volume
    "qv",               # float64 quote volume (USDT)
    "tbv",              # float64 taker buy base volume
    "tbqv",             # float64 taker buy quote volume
    "trades",           # float64 trade count
)


@dataclass
class DatasetAudit:
    dataset: str
    symbol: str
    binance_symbol: str
    rows: int
    start_utc: str
    end_utc: str
    files_loaded: int
    duplicates_removed: int
    bad_rows_dropped: int
    gap_count: int
    max_gap_hours: float
    microsec_rows_fixed: int
    npz_path: str


def to_binance_sym(symbol: str) -> str:
    return symbol.replace("/", "").replace(":USDT", "").upper()


def discover_bot_symbols() -> list[str]:
    """Извлекает пары, реально использовавшиеся ботом (отчёты + локальная БД), и дополняет мейджорами."""
    found: set[str] = set()
    for p in glob.glob(str(ROOT_DIR / "reports" / "remote_report_*.json")):
        try:
            data = json.loads(Path(p).read_text(encoding="utf-8"))
            st = data.get("status") or {}
            for key in ("open_positions", "recent_trades", "recent_rejected"):
                for row in st.get(key) or []:
                    sym = row.get("symbol")
                    if sym and "/" in sym:
                        found.add(sym.split(":")[0])
            for row in data.get("recent_trades_50") or []:
                sym = row.get("symbol")
                if sym and "/" in sym:
                    found.add(sym.split(":")[0])
        except Exception:
            continue

    db_path = ROOT_DIR / "data" / "bot.db"
    if db_path.exists():
        try:
            con = sqlite3.connect(str(db_path))
            for tbl in ("candles", "bets"):
                try:
                    for (sym,) in con.execute(f"SELECT DISTINCT symbol FROM {tbl}"):
                        if sym and "/" in sym:
                            found.add(sym.split(":")[0])
                except Exception:
                    pass
            con.close()
        except Exception:
            pass

    # Объединяем: сначала все пары бота, потом базовые мейджоры (без дубликатов, сохраняя порядок)
    merged: list[str] = []
    for sym in sorted(found) + CORE_MAJORS:
        if sym not in merged:
            merged.append(sym)
    return merged


def normalize_ts_ms(raw_ts: int) -> tuple[int, bool]:
    """Приводит метку времени к UTC миллисекундам (фиксит микросекунды Binance Spot с 2025 г.)."""
    if raw_ts >= 100_000_000_000_000:  # >= 1e14 -> микросекунды (16 знаков)
        return raw_ts // 1000, True
    if raw_ts < 10_000_000_000:  # секунды (10 знаков)
        return raw_ts * 1000, False
    return raw_ts, False


async def list_s3_zips(session: aiohttp.ClientSession, prefix: str) -> list[str]:
    """Возвращает отсортированный список всех .zip ключей в префиксе Binance Public Data S3."""
    keys: list[str] = []
    token: Optional[str] = None
    while True:
        params = {"list-type": "2", "prefix": prefix, "max-keys": "1000"}
        if token:
            params["continuation-token"] = token
        for attempt in range(4):
            try:
                async with session.get(S3_LIST_URL, params=params, timeout=aiohttp.ClientTimeout(total=25)) as resp:
                    if resp.status != 200:
                        await asyncio.sleep(0.5 * (attempt + 1))
                        continue
                    text = await resp.text()
                root = ET.fromstring(text)
                for el in root.findall(".//s:Key", S3_NS):
                    if el.text and el.text.endswith(".zip"):
                        keys.append(el.text)
                trunc = root.find("s:IsTruncated", S3_NS)
                if trunc is not None and trunc.text == "true":
                    nxt = root.find("s:NextContinuationToken", S3_NS)
                    token = nxt.text if nxt is not None else None
                else:
                    token = None
                break
            except Exception:
                await asyncio.sleep(0.5 * (attempt + 1))
        if not token:
            break
    keys.sort()
    return keys


def filter_trailing_daily(monthly_keys: list[str], daily_keys: list[str]) -> list[str]:
    """Берёт только те daily-файлы, которые строго новее последнего доступного monthly-файла."""
    if not daily_keys:
        return []
    if not monthly_keys:
        return daily_keys[-45:]
    # Имя файла вида BTCUSDT-1h-2026-10.zip -> '2026-10'
    last_m = monthly_keys[-1].rsplit(".", 1)[0].split("-")[-2:]
    if len(last_m) != 2:
        return daily_keys[-31:]
    ym_cut = f"{last_m[0]}-{last_m[1]}"
    out = []
    for k in daily_keys:
        parts = k.rsplit(".", 1)[0].split("-")
        if len(parts) >= 3:
            ym = f"{parts[-3]}-{parts[-2]}"
            if ym > ym_cut:
                out.append(k)
    return out


async def fetch_zip_bytes(
    session: aiohttp.ClientSession, sem: asyncio.Semaphore, key: str
) -> Optional[bytes]:
    url = f"{CDN_BASE_URL}/{key}"
    async with sem:
        for attempt in range(4):
            try:
                async with session.get(url, timeout=aiohttp.ClientTimeout(total=30)) as resp:
                    if resp.status == 200:
                        return await resp.read()
                    if resp.status == 404:
                        return None
            except Exception:
                pass
            await asyncio.sleep(0.4 * (attempt + 1))
    return None


def parse_kline_zip(raw_zip: bytes, allow_nonpositive_price: bool = False) -> tuple[list[tuple], int, int]:
    """Парсит ZIP со свечами Binance (поддерживает CSV с заголовком и без, ms и us)."""
    rows: list[tuple] = []
    bad = 0
    us_fixed = 0
    try:
        with zipfile.ZipFile(io.BytesIO(raw_zip)) as zf:
            for name in zf.namelist():
                if not name.endswith(".csv"):
                    continue
                with zf.open(name) as f:
                    text = io.TextIOWrapper(f, encoding="utf-8", errors="ignore")
                    reader = csv.reader(text)
                    for row in reader:
                        if not row or len(row) < 11:
                            continue
                        first = row[0].strip()
                        if not first or not first[0].isdigit():
                            continue  # заголовок open_time,...
                        try:
                            ts_raw = int(float(first))
                            ts, fixed = normalize_ts_ms(ts_raw)
                            if fixed:
                                us_fixed += 1
                            o = float(row[1])
                            h = float(row[2])
                            l = float(row[3])
                            c = float(row[4])
                            v = float(row[5])
                            qv = float(row[7])
                            trades = float(row[8])
                            tbv = float(row[9])
                            tbqv = float(row[10])
                            if h < l or (not allow_nonpositive_price and (o <= 0 or h <= 0 or l <= 0 or c <= 0)):
                                bad += 1
                                continue
                            rows.append((ts, o, h, l, c, v, qv, tbv, tbqv, trades))
                        except Exception:
                            bad += 1
    except Exception:
        bad += 1
    return rows, bad, us_fixed


def parse_funding_zip(raw_zip: bytes) -> tuple[list[tuple[int, float]], int, int]:
    """Парсит ZIP со ставками фандинга Binance USD-M Futures."""
    rows: list[tuple[int, float]] = []
    bad = 0
    us_fixed = 0
    try:
        with zipfile.ZipFile(io.BytesIO(raw_zip)) as zf:
            for name in zf.namelist():
                if not name.endswith(".csv"):
                    continue
                with zf.open(name) as f:
                    text = io.TextIOWrapper(f, encoding="utf-8", errors="ignore")
                    reader = csv.reader(text)
                    for row in reader:
                        if not row or len(row) < 3:
                            continue
                        first = row[0].strip()
                        if not first or not first[0].isdigit():
                            continue
                        try:
                            ts_raw = int(float(first))
                            ts, fixed = normalize_ts_ms(ts_raw)
                            if fixed:
                                us_fixed += 1
                            rate = float(row[2])
                            if not np.isfinite(rate) or abs(rate) > 0.25:
                                bad += 1
                                continue
                            rows.append((ts, rate))
                        except Exception:
                            bad += 1
    except Exception:
        bad += 1
    return rows, bad, us_fixed


def ms_to_utc(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M")


async def download_kline_dataset(
    session: aiohttp.ClientSession,
    sem: asyncio.Semaphore,
    dataset: str,
    symbol: str,
    tf: str = "1h",
    refresh: bool = False,
) -> Optional[DatasetAudit]:
    """Загружает максимальную историю свечей (futures_um / spot / premium_index) и сохраняет в .npz."""
    bsym = to_binance_sym(symbol)
    out_dir = HISTORY_DIR / dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / f"{bsym}_{tf}.npz"
    audit_path = out_dir / f"{bsym}_{tf}.audit.json"

    if npz_path.exists() and audit_path.exists() and not refresh:
        try:
            d = json.loads(audit_path.read_text(encoding="utf-8"))
            log.info("[CACHE] %-14s %-10s %6d баров (%s .. %s)", dataset, symbol, d["rows"], d["start_utc"], d["end_utc"])
            return DatasetAudit(**d)
        except Exception:
            pass

    if dataset == "futures_um":
        m_pfx = f"data/futures/um/monthly/klines/{bsym}/{tf}/"
        d_pfx = f"data/futures/um/daily/klines/{bsym}/{tf}/"
    elif dataset == "spot":
        m_pfx = f"data/spot/monthly/klines/{bsym}/{tf}/"
        d_pfx = f"data/spot/daily/klines/{bsym}/{tf}/"
    elif dataset == "premium_index":
        m_pfx = f"data/futures/um/monthly/premiumIndexKlines/{bsym}/{tf}/"
        d_pfx = f"data/futures/um/daily/premiumIndexKlines/{bsym}/{tf}/"
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    monthly_keys, daily_keys = await asyncio.gather(
        list_s3_zips(session, m_pfx),
        list_s3_zips(session, d_pfx),
    )
    keys = monthly_keys + filter_trailing_daily(monthly_keys, daily_keys)
    if not keys:
        log.warning("[MISS]  %-14s %-10s — архивы не найдены на Binance", dataset, symbol)
        return None

    blobs = await asyncio.gather(*(fetch_zip_bytes(session, sem, k) for k in keys))
    all_rows: list[tuple] = []
    bad_total = 0
    us_total = 0
    loaded = 0
    for b in blobs:
        if not b:
            continue
        loaded += 1
        r, bad, us = parse_kline_zip(b, allow_nonpositive_price=(dataset == "premium_index"))
        all_rows.extend(r)
        bad_total += bad
        us_total += us

    if not all_rows:
        log.warning("[EMPTY] %-14s %-10s — не удалось распарсить свечи", dataset, symbol)
        return None

    # Сортировка и удаление дубликатов по ts
    all_rows.sort(key=lambda x: x[0])
    dedup: list[tuple] = []
    prev_ts = -1
    dups = 0
    for row in all_rows:
        if row[0] == prev_ts:
            dups += 1
            dedup[-1] = row  # оставляем более свежую запись
        else:
            dedup.append(row)
            prev_ts = row[0]

    ts = np.array([r[0] for r in dedup], dtype=np.int64)
    o = np.array([r[1] for r in dedup], dtype=np.float64)
    h = np.array([r[2] for r in dedup], dtype=np.float64)
    l = np.array([r[3] for r in dedup], dtype=np.float64)
    c = np.array([r[4] for r in dedup], dtype=np.float64)
    v = np.array([r[5] for r in dedup], dtype=np.float64)
    qv = np.array([r[6] for r in dedup], dtype=np.float64)
    tbv = np.array([r[7] for r in dedup], dtype=np.float64)
    tbqv = np.array([r[8] for r in dedup], dtype=np.float64)
    trades = np.array([r[9] for r in dedup], dtype=np.float64)

    # Проверка дыр (для 1h ожидаемый шаг 3_600_000 мс)
    step_ms = 3_600_000 if tf == "1h" else (900_000 if tf == "15m" else 14_400_000)
    diffs = np.diff(ts) if len(ts) > 1 else np.array([], dtype=np.int64)
    gaps = diffs[diffs > step_ms]
    gap_count = int(len(gaps))
    max_gap_h = float(np.max(gaps) / 3_600_000.0) if gap_count > 0 else 0.0

    np.savez_compressed(
        npz_path,
        ts=ts, o=o, h=h, l=l, c=c, v=v, qv=qv, tbv=tbv, tbqv=tbqv, trades=trades,
    )
    audit = DatasetAudit(
        dataset=dataset,
        symbol=symbol,
        binance_symbol=bsym,
        rows=int(len(ts)),
        start_utc=ms_to_utc(int(ts[0])),
        end_utc=ms_to_utc(int(ts[-1])),
        files_loaded=loaded,
        duplicates_removed=dups,
        bad_rows_dropped=bad_total,
        gap_count=gap_count,
        max_gap_hours=round(max_gap_h, 2),
        microsec_rows_fixed=us_total,
        npz_path=str(npz_path.relative_to(ROOT_DIR)).replace("\\", "/"),
    )
    audit_path.write_text(json.dumps(asdict(audit), ensure_ascii=False, indent=2), encoding="utf-8")
    log.info(
        "[OK]    %-14s %-10s %6d баров (%s .. %s) | files=%d gaps=%d(max=%.1fh) us_fix=%d",
        dataset, symbol, audit.rows, audit.start_utc, audit.end_utc,
        loaded, gap_count, max_gap_h, us_total,
    )
    return audit


async def download_funding_dataset(
    session: aiohttp.ClientSession,
    sem: asyncio.Semaphore,
    symbol: str,
    refresh: bool = False,
) -> Optional[DatasetAudit]:
    """Загружает максимальную историю 8-часовых ставок фандинга USD-M Futures."""
    bsym = to_binance_sym(symbol)
    out_dir = HISTORY_DIR / "funding_rate"
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / f"{bsym}.npz"
    audit_path = out_dir / f"{bsym}.audit.json"

    if npz_path.exists() and audit_path.exists() and not refresh:
        try:
            d = json.loads(audit_path.read_text(encoding="utf-8"))
            log.info("[CACHE] %-14s %-10s %6d запис (%s .. %s)", "funding_rate", symbol, d["rows"], d["start_utc"], d["end_utc"])
            return DatasetAudit(**d)
        except Exception:
            pass

    pfx = f"data/futures/um/monthly/fundingRate/{bsym}/"
    keys = await list_s3_zips(session, pfx)
    if not keys:
        log.warning("[MISS]  %-14s %-10s — фандинг не найден", "funding_rate", symbol)
        return None

    blobs = await asyncio.gather(*(fetch_zip_bytes(session, sem, k) for k in keys))
    all_rows: list[tuple[int, float]] = []
    bad_total = 0
    us_total = 0
    loaded = 0
    for b in blobs:
        if not b:
            continue
        loaded += 1
        r, bad, us = parse_funding_zip(b)
        all_rows.extend(r)
        bad_total += bad
        us_total += us

    if not all_rows:
        return None

    all_rows.sort(key=lambda x: x[0])
    dedup: list[tuple[int, float]] = []
    prev_ts = -1
    dups = 0
    for row in all_rows:
        if row[0] == prev_ts:
            dups += 1
            dedup[-1] = row
        else:
            dedup.append(row)
            prev_ts = row[0]

    ts = np.array([r[0] for r in dedup], dtype=np.int64)
    rate = np.array([r[1] for r in dedup], dtype=np.float64)
    diffs = np.diff(ts) if len(ts) > 1 else np.array([], dtype=np.int64)
    gaps = diffs[diffs > 8 * 3_600_000 + 60_000]
    gap_count = int(len(gaps))
    max_gap_h = float(np.max(gaps) / 3_600_000.0) if gap_count > 0 else 0.0

    np.savez_compressed(npz_path, ts=ts, rate=rate)
    audit = DatasetAudit(
        dataset="funding_rate",
        symbol=symbol,
        binance_symbol=bsym,
        rows=int(len(ts)),
        start_utc=ms_to_utc(int(ts[0])),
        end_utc=ms_to_utc(int(ts[-1])),
        files_loaded=loaded,
        duplicates_removed=dups,
        bad_rows_dropped=bad_total,
        gap_count=gap_count,
        max_gap_hours=round(max_gap_h, 2),
        microsec_rows_fixed=us_total,
        npz_path=str(npz_path.relative_to(ROOT_DIR)).replace("\\", "/"),
    )
    audit_path.write_text(json.dumps(asdict(audit), ensure_ascii=False, indent=2), encoding="utf-8")
    log.info(
        "[OK]    %-14s %-10s %6d запис (%s .. %s) | files=%d gaps=%d",
        "funding_rate", symbol, audit.rows, audit.start_utc, audit.end_utc, loaded, gap_count,
    )
    return audit


async def download_all(symbols: Optional[list[str]] = None, tf: str = "1h", refresh: bool = False, concurrency: int = 20) -> dict:
    t0 = time.time()
    syms = symbols or discover_bot_symbols()
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    log.info("Старт загрузки максимальных архивов Binance Public Data для %d пар: %s", len(syms), ", ".join(syms))

    sem = asyncio.Semaphore(concurrency)
    connector = aiohttp.TCPConnector(limit=concurrency + 4, ttl_dns_cache=300)
    headers = {"User-Agent": "crypto-bot-research/1.0"}
    audits: list[DatasetAudit] = []

    async with aiohttp.ClientSession(connector=connector, headers=headers) as session:
        # Обрабатываем по 3 монеты параллельно, чтобы не перегружать пул и равномерно видеть прогресс
        for idx in range(0, len(syms), 3):
            batch = syms[idx:idx + 3]
            tasks = []
            for sym in batch:
                tasks.append(download_kline_dataset(session, sem, "futures_um", sym, tf=tf, refresh=refresh))
                tasks.append(download_kline_dataset(session, sem, "spot", sym, tf=tf, refresh=refresh))
                tasks.append(download_kline_dataset(session, sem, "premium_index", sym, tf=tf, refresh=refresh))
                tasks.append(download_funding_dataset(session, sem, sym, refresh=refresh))
            results = await asyncio.gather(*tasks)
            for r in results:
                if r is not None:
                    audits.append(r)

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "timeframe": tf,
        "elapsed_sec": round(time.time() - t0, 1),
        "symbols": syms,
        "datasets": [asdict(a) for a in audits],
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info("Загрузка завершена за %.1f сек. Загружено %d наборов данных. Манифест: %s", manifest["elapsed_sec"], len(audits), MANIFEST_PATH)
    return manifest


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Загрузка максимальной истории Binance Public Data (Futures, Spot, Premium, Funding)")
    p.add_argument("--tf", default="1h", help="Таймфрейм свечей (по умолчанию 1h)")
    p.add_argument("--refresh", action="store_true", help="Перекачать уже закэшированные файлы")
    p.add_argument("--symbols", nargs="*", default=None, help="Явный список пар (например BTC/USDT ETH/USDT)")
    p.add_argument("--concurrency", type=int, default=20, help="Число одновременных HTTP-соединений")
    args = p.parse_args()
    asyncio.run(download_all(symbols=args.symbols, tf=args.tf, refresh=args.refresh, concurrency=args.concurrency))
