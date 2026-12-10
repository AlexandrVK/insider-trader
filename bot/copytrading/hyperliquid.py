"""Копитрейдинг (Этап 5): CopySource и Hyperliquid public API (адаптировано из insider-trade)."""
from __future__ import annotations

import codecs
import gc
import json
import math
import threading
import time
from abc import ABC, abstractmethod
from typing import Iterable, Iterator

import requests

from ..models import Signal

INFO_URL = "https://api.hyperliquid.xyz/info"
LEADERBOARD_URL = "https://stats-data.hyperliquid.xyz/Mainnet/leaderboard"


def wilson_lower_bound(hits: int, n: int, z: float = 1.96) -> float:
    if n <= 0:
        return 0.0
    p = hits / n
    return (p + z * z / (2 * n) - z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)) / (1 + z * z / n)


class RateLimiter:
    def __init__(self, per_min: float):
        self.rate, self.cap = per_min / 60.0, float(per_min)
        self.tokens, self.t, self.lock = float(per_min), time.time(), threading.Lock()

    def take(self, weight: float) -> None:
        weight = min(weight, self.cap)
        while True:
            with self.lock:
                now = time.time()
                self.tokens = min(self.cap, self.tokens + (now - self.t) * self.rate)
                self.t = now
                if self.tokens >= weight:
                    self.tokens -= weight
                    return
                wait = (weight - self.tokens) / self.rate
            time.sleep(min(wait, 2.0))


def _iter_leaderboard_rows(chunks: Iterable[bytes]) -> Iterator[dict]:
    """Потоковый парсер массива leaderboardRows (файл ~40 МБ) без загрузки всех 45k+ записей в RAM."""
    dec = json.JSONDecoder()
    utf8 = codecs.getincrementaldecoder("utf-8")(errors="ignore")
    buf = ""
    in_rows = False
    for chunk in chunks:
        if not chunk:
            continue
        buf += utf8.decode(chunk, final=False)
        if not in_rows:
            idx = buf.find('"leaderboardRows"')
            if idx == -1:
                buf = buf[-64:]
                continue
            br = buf.find("[", idx)
            if br == -1:
                continue
            buf = buf[br + 1:]
            in_rows = True
        pos = 0
        n = len(buf)
        while pos < n:
            while pos < n and buf[pos] in " \r\n\t,":
                pos += 1
            if pos >= n:
                break
            if buf[pos] == "]":
                return
            try:
                row, end = dec.raw_decode(buf, pos)
            except json.JSONDecodeError:
                break
            pos = end
            if isinstance(row, dict):
                yield row
        buf = buf[pos:]
    tail = utf8.decode(b"", final=True)
    if in_rows and (buf or tail):
        buf += tail
        pos, n = 0, len(buf)
        while pos < n:
            while pos < n and buf[pos] in " \r\n\t,":
                pos += 1
            if pos >= n or buf[pos] == "]":
                break
            try:
                row, end = dec.raw_decode(buf, pos)
            except json.JSONDecodeError:
                break
            pos = end
            if isinstance(row, dict):
                yield row


class CopySource(ABC):
    @abstractmethod
    def refresh_traders(self) -> list[dict]: ...

    @abstractmethod
    def poll_signals(self, now: float) -> list[Signal]: ...


class HyperliquidCopySource(CopySource):
    def __init__(
        self,
        tracked_max: int = 25,
        min_score: float = 0.5,
        copy_delay_min: int = 3,
        min_consensus: int = 3,
        consensus_window_min: int = 240,
        signal_cooldown_hours: float = 12.0,
    ):
        self.tracked_max = max(3, int(tracked_max))
        self.min_score = min_score
        self.copy_delay_min = copy_delay_min
        self.min_consensus = max(2, int(min_consensus))
        self.consensus_window_sec = max(60.0, float(consensus_window_min) * 60.0)
        self.signal_cooldown_sec = max(60.0, float(signal_cooldown_hours) * 3600.0)
        self.limiter = RateLimiter(400)
        self.session = requests.Session()
        self.tracked: list[dict] = []
        self._prev_positions: dict[str, dict[str, float]] = {}
        self._recent_entries: dict[tuple[str, str], dict[str, float]] = {}
        self._last_signal_ts: dict[str, float] = {}

    def _post(self, payload: dict, weight: float = 2.0) -> dict:
        self.limiter.take(weight)
        r = self.session.post(INFO_URL, json=payload, timeout=15)
        r.raise_for_status()
        return r.json()

    def score_trader_history(self, hits: int, total: int, market_baseline: float = 0.5) -> float:
        return max(0.0, round(wilson_lower_bound(hits, total) - max(0.0, market_baseline - 0.5), 4))

    def refresh_traders(self) -> list[dict]:
        active_cands = []
        fallback_cands = []
        with self.session.get(LEADERBOARD_URL, timeout=30, stream=True) as r:
            r.raise_for_status()
            for row in _iter_leaderboard_rows(r.iter_content(chunk_size=65536)):
                acc = float(row.get("accountValue") or 0)
                if acc < 50_000:
                    continue
                m_pnl, m_roi, m_vlm = 0.0, 0.0, 0.0
                w_pnl, w_roi, w_vlm = 0.0, 0.0, 0.0
                d_vlm, a_pnl = 0.0, 0.0
                for w_name, vals in row.get("windowPerformances", []):
                    if w_name == "month":
                        m_pnl, m_roi, m_vlm = float(vals["pnl"]), float(vals["roi"]), float(vals.get("vlm") or 0)
                    elif w_name == "week":
                        w_pnl, w_roi, w_vlm = float(vals["pnl"]), float(vals["roi"]), float(vals.get("vlm") or 0)
                    elif w_name == "day":
                        d_vlm = float(vals.get("vlm") or 0)
                    elif w_name == "allTime":
                        a_pnl = float(vals["pnl"])
                turnover = m_vlm / acc if acc else 0.0
                w_turn = w_vlm / acc if acc else 0.0
                if m_pnl <= 0 or a_pnl <= 0 or m_roi < 0.05 or turnover < 1.0 or turnover > 1500.0:
                    continue
                # Отдаём приоритет активным прибыльным трейдерам (не спящим китам с turnover ~1x),
                # оценивая ROI + устойчивость по неделе/месяцу вместо сырого долларового PnL
                if w_pnl > 0 and 5.0 <= turnover <= 500.0 and w_turn >= 1.0 and d_vlm > 0:
                    score = round(
                        min(m_roi, 3.0)
                        * (1.0 + min(max(w_roi, 0.0), 1.0))
                        * math.log1p(min(m_pnl, 500_000.0))
                        / (1.0 + turnover / 300.0),
                        4,
                    )
                    active_cands.append({
                        "addr": row["ethAddress"], "account": acc, "month_pnl": m_pnl,
                        "turnover": round(turnover, 1), "score": score,
                    })
                else:
                    consistency = (1.0 if w_pnl > 0 else 0.6) * (1.0 / (1.0 + turnover / 400.0))
                    score = round(math.log1p(min(m_pnl, 500_000.0)) * min(m_roi, 2.0) * consistency, 4)
                    fallback_cands.append({
                        "addr": row["ethAddress"], "account": acc, "month_pnl": m_pnl,
                        "turnover": round(turnover, 1), "score": score,
                    })
        active_cands.sort(key=lambda x: -x["score"])
        if len(active_cands) >= min(5, self.tracked_max):
            selected = active_cands[: self.tracked_max]
        else:
            fallback_cands.sort(key=lambda x: -x["score"])
            selected = (active_cands + fallback_cands)[: self.tracked_max]
        self.tracked = selected
        keep_addrs = {t["addr"] for t in selected}
        self._prev_positions = {a: p for a, p in self._prev_positions.items() if a in keep_addrs}
        del active_cands, fallback_cands
        gc.collect()
        return self.tracked

    def fetch_positions(self, addr: str) -> dict[str, float]:
        d = self._post({"type": "clearinghouseState", "user": addr}, weight=2.0)
        out: dict[str, float] = {}
        for ap in d.get("assetPositions", []):
            p = ap["position"]
            szi = float(p["szi"])
            if szi:
                out[p["coin"]] = szi
        return out

    def poll_signals(self, now: float) -> list[Signal]:
        touched_syms: set[str] = set()
        for t in self.tracked:
            addr = t["addr"]
            try:
                cur = self.fetch_positions(addr)
            except Exception:
                continue
            prev = self._prev_positions.get(addr)
            self._prev_positions[addr] = cur
            if prev is None:
                continue
            for coin, szi in cur.items():
                if not coin or ":" in coin:  # пропускаем токенизированные акции HIP-3 (xyz:NVDA и т.п.)
                    continue
                old = prev.get(coin, 0.0)
                is_open_or_flip = (old == 0.0 and szi != 0.0) or (old * szi < 0)
                is_scale_in = (old != 0.0 and old * szi > 0 and abs(szi) >= abs(old) * 1.25)
                if not (is_open_or_flip or is_scale_in):
                    continue
                direction = "long" if szi > 0 else "short"
                sym = f"{coin}/USDT"
                self._recent_entries.setdefault((sym, direction), {})[addr[:10]] = now
                # При развороте трейдера убираем его устаревший голос в обратную сторону
                opp_map = self._recent_entries.get((sym, "short" if direction == "long" else "long"))
                if opp_map:
                    opp_map.pop(addr[:10], None)
                touched_syms.add(sym)

        # Очищаем просроченные голоса вне скользящего окна консенсуса
        cutoff = now - self.consensus_window_sec
        for key in list(self._recent_entries.keys()):
            voters = {a: ts for a, ts in self._recent_entries[key].items() if ts >= cutoff}
            if voters:
                self._recent_entries[key] = voters
            else:
                del self._recent_entries[key]

        signals: list[Signal] = []
        for sym in sorted(touched_syms):
            if now - self._last_signal_ts.get(sym, 0.0) < self.signal_cooldown_sec:
                continue
            lg = sorted(self._recent_entries.get((sym, "long"), {}).keys())
            sh = sorted(self._recent_entries.get((sym, "short"), {}).keys())
            if len(lg) >= self.min_consensus and len(lg) > len(sh):
                direction, addrs = "long", lg
            elif len(sh) >= self.min_consensus and len(sh) > len(lg):
                direction, addrs = "short", sh
            else:
                continue
            self._last_signal_ts[sym] = now
            win_h = self.consensus_window_sec / 3600.0
            signals.append(Signal(
                strategy_id="copy_hyperliquid", strategy_version="1.1", symbol=sym,
                direction=direction, confidence=min(0.80, 0.52 + 0.06 * len(addrs)),
                timeframe="1h", horizon_min=24 * 60, stop_atr_mult=2.0, take_atr_mult=3.5,
                ts=now, thesis=f"Hyperliquid copy ({win_h:.0f}ч окно): {len(addrs)} трейдеров открыли {direction}",
                evidence=addrs, sources=["hyperliquid_copy"],
            ))
        return signals
