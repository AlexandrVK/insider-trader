"""Веб-панель состояния бота на aiohttp:
- GET/HEAD /health и GET /favicon.ico — без пароля (для Render и UptimeRobot);
- Локально (не Render): авторизация полностью отключена (слушаем только 127.0.0.1);
- На Render: форма входа /login с ОДНИМ полем пароля (без логина) и подписанной cookie-сессией (как в insider-trade);
- Поддержка арены виртуальных счетов: выпадающий список, лидерборд, per-account модули и ручные веса стратегий."""
from __future__ import annotations

import asyncio
import collections
import hashlib
import hmac
import html
import inspect
import json
import logging
import math
import os
import secrets
import time
from typing import Any, Callable, Optional

from aiohttp import web

from .storage_s3 import is_render

log = logging.getLogger("bot.web")

SESSION_HOURS = 12


def _sanitize_json(obj: Any) -> Any:
    """Заменяет невалидные для RFC 8259 JSON значения NaN/Infinity на None."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def _strict_json_dumps(obj: Any) -> str:
    return json.dumps(_sanitize_json(obj), ensure_ascii=False, allow_nan=False)


def _call_with_account(fn: Callable, account_id: str, *args):
    """Вызывает коллбэк, передавая account_id, если функция принимает его."""
    sig = inspect.signature(fn)
    if "account_id" in sig.parameters:
        return fn(*args, account_id=account_id)
    params = list(sig.parameters.values())
    if len(params) > len(args):
        return fn(*args, account_id)
    return fn(*args)


ICON_SVG = (
    "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'>"
    "<rect width='32' height='32' rx='6' fill='#111'/>"
    "<path d='M5 22l7-8 5 5 10-12' fill='none' stroke='#2ecc71' stroke-width='3' "
    "stroke-linecap='round' stroke-linejoin='round'/></svg>"
)

LOGIN_HTML = """<!doctype html><html lang="ru"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<link rel="icon" href="/favicon.ico" type="image/svg+xml">
<title>Вход — Crypto Bot</title>
<style>
body{font-family:system-ui,-apple-system,sans-serif;background:#111;color:#eee;display:flex;height:100vh;align-items:center;justify-content:center;margin:0}
form{background:#1c1c1c;padding:24px;border-radius:8px;width:280px;border:1px solid #2a2a2a}
input,button{width:100%;padding:10px;margin-top:10px;box-sizing:border-box;border-radius:4px;border:1px solid #444;background:#111;color:#eee}
button{background:#2a6;border:0;cursor:pointer;font-weight:600}
.e{color:#f66;margin-top:10px;font-size:13px}
</style></head><body>
<form method="post" action="/login">
  <b>Autonomous Crypto Bot</b>
  <input type="password" name="password" placeholder="Пароль" autofocus required>
  <button type="submit">Войти</button>
  __ERR__
</form></body></html>"""

PANEL_HTML = """<!doctype html><html lang="ru"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<link rel="icon" href="/favicon.ico" type="image/svg+xml">
<title>Crypto Bot (Paper Arena)</title>
<style>
body{font-family:system-ui,-apple-system,sans-serif;background:#111;color:#ddd;margin:0;padding:16px;max-width:1200px;margin:auto}
h1{font-size:18px;margin:0 0 12px}h2{font-size:15px;margin:22px 0 8px;color:#9ab}
.cards{display:flex;flex-wrap:wrap;gap:8px;margin-bottom:12px}
.c{background:#1c1c1c;padding:10px 14px;border-radius:6px;min-width:125px;border:1px solid #262626}
.c b{display:block;font-size:17px;color:#fff}.c span{font-size:12px;color:#888}
button,a.b{background:#2a3a4a;color:#fff;border:0;padding:8px 12px;border-radius:4px;cursor:pointer;margin:2px;font-size:13px;text-decoration:none;display:inline-block}
button:hover,a.b:hover{background:#364b60}button.r{background:#6a2a2a}button.r:hover{background:#823333}
button.ok{background:#246a44}button.ok:hover{background:#2e8455}
table{border-collapse:collapse;width:100%;font-size:12px;background:#161616;border-radius:6px;overflow:hidden}
td,th{border-bottom:1px solid #262626;padding:6px 8px;text-align:left}th{color:#888;background:#1c1c1c}
.g{color:#5c5}.x{color:#e55}.m{color:#888}
.w{background:#4a3a10;padding:8px 12px;border-radius:4px;font-size:13px;margin-bottom:10px}
.t{overflow-x:auto}
.acct-bar{background:#171d24;border:1px solid #2c3e52;border-radius:8px;padding:12px 14px;margin:10px 0 14px}
.acct-row{display:flex;flex-wrap:wrap;gap:10px;align-items:center}
.acct-row label{font-size:13px;color:#9cf;font-weight:600}
.acct-row select{flex:1;min-width:260px;max-width:560px;padding:8px 10px;border-radius:5px;border:1px solid #3c546e;background:#0e1319;color:#fff;font-size:13px;font-weight:600}
.acct-desc{margin-top:6px;font-size:12px;color:#aeb9c6}
.acct-toggle{display:inline-flex;align-items:center;gap:6px;font-size:12px;color:#ddd;cursor:pointer;background:#1d2834;padding:6px 10px;border-radius:5px;border:1px solid #2d3f54}
.acct-toggle input{accent-color:#2ecc71;width:15px;height:15px;cursor:pointer}
.lb-row{cursor:pointer}.lb-row:hover{background:#1f2833}.lb-active{background:#1e3044 !important}
.wbar{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin:6px 0 8px;font-size:12px;background:#161616;padding:8px 10px;border-radius:6px;border:1px solid #262626}
.wbar select{padding:5px 8px;border-radius:4px;border:1px solid #3c546e;background:#0e1319;color:#fff;font-size:12px}
.winp{width:68px;padding:4px 6px;border-radius:4px;border:1px solid #38495c;background:#0f141a;color:#fff;font-size:12px;text-align:right}
.winp:disabled{opacity:.45;cursor:not-allowed}
.fg{display:grid;grid-template-columns:repeat(auto-fill,minmax(260px,1fr));gap:8px;margin-bottom:12px}
.fi{background:#161616;border:1px solid #262626;border-radius:6px;padding:8px 10px;display:flex;gap:8px;align-items:flex-start;cursor:pointer;position:relative}
.fi:hover{border-color:#4b6584;background:#1a2028}
.fi input{margin-top:3px;width:16px;height:16px;accent-color:#2ecc71;cursor:pointer;flex:0 0 auto}
.fi>div{flex:1;min-width:0}
.fi b{font-size:13px;color:#eee;display:block;padding-right:18px}.fi small{font-size:11px;color:#888;display:block;margin-top:2px}
.tag{display:inline-block;font-size:10px;padding:1px 5px;border-radius:3px;margin-right:4px;background:#243447;color:#9cf}
.tag-off{background:#472424;color:#f99}
.q{position:absolute;top:7px;right:8px;width:16px;height:16px;line-height:16px;text-align:center;border-radius:50%;font-size:11px;font-weight:700;background:#243447;color:#9cf}
#ftip{position:fixed;z-index:9999;display:none;pointer-events:none;max-width:360px;background:#0d141c;color:#e6edf3;border:1px solid #3b5570;border-radius:8px;padding:10px 12px;box-shadow:0 8px 24px rgba(0,0,0,.65);font-size:12px;line-height:1.45}
#ftip .ft-h{font-weight:700;color:#fff;margin-bottom:4px;font-size:13px}
#ftip .ft-t{color:#9cf;font-size:11px;margin-bottom:6px}
#ftip .ft-p{margin:4px 0;color:#d0d7de}
#ftip .ft-off{margin-top:6px;padding-top:6px;border-top:1px solid #243447;color:#f2cc60;font-size:11px}
</style></head><body>
<h1>Autonomous Crypto Bot v__VERSION__ <small class="m">· paper arena (виртуальные счета 24/7)</small></h1>
__WARN__
<p>
  <button id="bp" onclick="cmd(S.paused?'resume':'pause')">Пауза</button>
  <button onclick="cmd('backup')">Бэкап в S3</button>
  <button class="r" onclick="if(confirm('Сбросить риск-стоп и паузу для выбранного счёта?'))cmd('reset_halt')">Сброс риск-стопа</button>
  <a class="b" id="lnkReport" href="/report">Отчёт (MD/HTML)</a>
  <a class="b" id="lnkJson" href="/analytics.json" download>Скачать JSON</a>
  <a class="b" id="lnkApi" href="/api/agent/report" download>Отчёт API (JSON)</a>
  <button onclick="load()">Обновить</button>
  __LOGOUT__
  <span id="msg" class="m" style="margin-left:8px"></span>
</p>

<div class="acct-bar">
  <div class="acct-row">
    <label for="acctSel">Виртуальный счёт:</label>
    <select id="acctSel" onchange="selectAccount(this.value)"></select>
    <label class="acct-toggle" title="Включить или отключить торговлю для выбранного виртуального счёта">
      <input type="checkbox" id="acctEnabled" onchange="toggleAccountEnabled(this.checked)">
      <span>Счёт активен</span>
    </label>
  </div>
  <div class="acct-desc" id="acctDesc"></div>
</div>

<div class="cards" id="cards"></div>

<h2>Сравнение виртуальных счетов (Арена · кликните строку для переключения)</h2>
<div class="t" id="lb"></div>

<h2>Технологии и модули выбранного счёта (вкл/выкл · наведите для справки)</h2><div class="fg" id="feats"></div>
<div id="ftip" role="tooltip"></div>

<h2>Веса стратегий и PnL выбранного счёта</h2>
<div class="wbar">
  <span>Режим весов:</span>
  <select id="wMode" onchange="onWeightModeChange()">
    <option value="meta">Авто (MetaSelector)</option>
    <option value="fixed">Ручные веса (%)</option>
  </select>
  <button class="ok" id="btnSaveW" onclick="saveWeights()">Сохранить веса</button>
  <button id="btnEqualW" onclick="fillEqualWeights()">Равные (активные)</button>
  <span id="wSum" class="m"></span>
</div>
<div class="t" id="strats"></div>

<h2>Открытые позиции</h2><div class="t" id="pos"></div>
<h2>Последние закрытые сделки</h2><div class="t" id="trades"></div>
<h2>Последние отклонённые сигналы</h2><div class="t" id="rej"></div>
<h2>События риск-контура</h2><div class="t" id="ev"></div>

<script>
const $=id=>document.getElementById(id);
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const tm=t=>t?new Date(t*1000).toLocaleString():'-';
const tbl=(h,rows)=>'<table><tr>'+h.map(x=>'<th>'+esc(x)+'</th>').join('')+'</tr>'+
  (rows.length?rows.map(r=>'<tr>'+r.map(x=>'<td>'+(x&&x.h?x.h:esc(x))+'</td>').join('')+'</tr>').join(''):'<tr><td colspan="'+h.length+'" class="m">нет данных</td></tr>')+'</table>';
const pn=v=>({h:'<span class="'+(Number(v)>=0?'g':'x')+'">'+esc(Number(v).toFixed(2))+'</span>'});
const pnp=v=>({h:'<span class="'+(Number(v)>=0?'g':'x')+'">'+(Number(v)>=0?'+':'')+esc(Number(v).toFixed(2))+'%</span>'});

const FEAT_META=[
  ['regime_gating','A','Режимный фильтр v1','Легаси-фильтр (flat/trend/high_vol/panic)',
   'Regime Gating v1 — базовый фильтр рыночного режима (ADX, волатильность, паника)',
   'Разрешает контртрендовые стратегии (RSI/Bollinger) только во флэте (ADX < 22) и блокирует их в тренде, высокой волатильности и панике. При активной v2_regime_matrix используется новая матрица v3.',
   'Если выключить: легаси-фильтр режимов отключается.'],
  ['v2_regime_matrix','v3','Матрица циклов v2 + 1d','Адаптация риска по 1h перцентилю ATR и 1d Macro Stress',
   'v2 Regime Matrix + 1d Macro Cycle — доказанная на 7 годах двухуровневая адаптация',
   'Классифицирует 1h на LOW_VOL_RANGE / TRENDING / HIGH_VOL_SPIKE (>=80 перц. ATR) / TRANSITIONAL и 1d BTC на Bull / Bear / Sideways / Macro Stress. В Macro Stress ставит пробои на паузу и оставляет только Cross-Sectional (0.5x); в Bull Trend режет XSec до 0.5x.',
   'Если выключить: бот перестаёт адаптировать риск по перцентилям волатильности и отключать пробои в Macro Stress.'],
  ['mtf_filter','A','MTF-фильтр 4h','Сверка трендовых входов со старшим трендом 4h EMA',
   'Multi-Timeframe Filter — фильтр старшего таймфрейма (4h EMA20/EMA50)',
   'Проверяет направление 4h-графика (порог ±0.2% между EMA20 и EMA50) для трендовых пробоев на 1h (кроме cross_sectional). Стоит ДО ИИ-аналитиков, отсекая контртренд и экономя квоту LLM.',
   'Если выключить: вырастет число входов против 4-часового тренда и расход ИИ-запросов.'],
  ['trailing_stop','A','Безубыток + Chandelier','Перевод в БУ (+1.5 ATR), 50% TP (Maker) и трейлинг',
   'Breakeven + Partial TP (Maker) + Chandelier Trailing Stop',
   'При движении позиции в плюс на +1.5 ATR переводит стоп в безубыток (+0.25% спот / +0.15% перп), фиксирует 50% объёма на +2.5 ATR пассивным Maker-ордером и ведёт остаток скользящим стопом Chandelier.',
   'Если выключить: позиции будут закрываться только по исходным жёстким стопу и тейку без частичной фиксации.'],
  ['fee_edge_filter','A','Фильтр комиссий ≥3x','Отсев сделок с малым потенциалом к издержкам',
   'Fee-to-Edge Filter — отношение потенциала сделки к комиссиям и спреду',
   'Сравнивает расстояние до тейк-профита с полными издержками входа/выхода (2× комиссия + спред) и блокирует входы с запасом меньше 3.0x.',
   'Если выключить: бот начнёт брать узкие движения, где комиссии могут съедать всю прибыль.'],
  ['obi_filter','A','Стакан (OBI фильтр)','Блокировка входа против сильной стены в стакане',
   'Order Book Imbalance — дисбаланс топ-10 уровней биржевого стакана',
   'Оценивает перевес лимитных заявок на покупку vs продажу. Если против направления входа стоит крупная стена (|OBI| > 0.65), сделка отклоняется.',
   'Если выключить: бот перестанет учитывать локальные стены заявок в стакане при открытии позиции.'],
  ['indirect_filters','v3','Косвенные фильтры','Поток ордеров (OBI < -0.45), Basis > 25bp, Funding > 0.05%',
   'Indirect Market Filters — подтверждённые на 7 годах косвенные признаки рынка',
   'Отсекает токсичные входы против агрессивного потока (signed OBI < -0.45), при перегретом базисе перп/спот (>25 bps) и невыгодном высоком фандинге (>0.05%/8ч).',
   'Если выключить: бот начнёт входить против потока ордеров и на экстремальном перегреве деривативов.'],
  ['maker_first','A','Maker-First (вход + TP)','Пассивный лимитный вход и Maker-выход по TP/Partial TP',
   'Maker-First Execution — приоритет пассивных лимитных ордеров (вход + фиксация TP)',
   'Снижает суммарные издержки с ~20 bps до ~8-12 bps (2 bps перп / 4 bps спот) за счёт лимитного входа и пассивного Maker-выхода на take_profit и partial_tp.',
   'Если выключить: все входы и выходы идут рыночными taker-ордерами — на 7-летнем стресс-тесте издержки >20 bps съедают преимущество.'],
  ['closed_loop_learning','A','Самообучение + CUSUM','Калибратор уверенности, Thompson Sampling, возврат CUSUM',
   'Closed-Loop Learning — замкнутый контур адаптации по реальным сделкам',
   'Калибрует уверенность ИИ (ConfidenceCalibrator), обновляет байесовские веса источников (Thompson Sampling) и включает детектор деградации CUSUM с 7-дневным возвратом.',
   'Если выключить: веса источников и калибровка уверенности перестанут адаптироваться к фактическим исходам.'],
  ['funding_alpha','B','Funding Carry (архив)','Сбор фандинга (отключён по итогам 7-летнего бэктеста)',
   'Funding Carry — легаси-стратегия сбора фандинга',
   'В v3.0 отключена по умолчанию (отрицательный Sharpe на 7-летнем бэктесте); защита от невыгодного фандинга перенесена в indirect_filters.',
   'Если включить: активирует сканер funding_carry (если стратегия включена в конфиге).'],
  ['cross_sectional_momentum','B','Кросс-моментум к BTC','Лонг лидеров и шорт аутсайдеров (диверсификатор v3)',
   'Cross-Sectional Momentum — относительная сила альткоинов к BTC',
   'Раз в 4 часа ранжирует топ-12 монет относительно BTC/USDT. Вторая опора ядра v3: зарабатывает в Bear Trend и Macro Stress, хеджируя пробойные стратегии.',
   'Если выключить: 4-часовой сканер кросс-секционного моментума перестаёт генерировать сигналы.'],
  ['vol_targeting','B','Volatility Targeting','Масштаб риска (0.35–1.25x) по волатильности BTC (цель 35%)',
   'Portfolio Volatility Targeting — таргетирование 35% годовой крипто-волатильности (v3.1)',
   'По 48-часовой волатильности BTC масштабирует размер новых позиций в пределах 0.35x–1.25x. Цель 35% (подтверждено на 7 годах) устраняет излишнее сжатие риска на крипте и поднимает CAGR до 16–31%.',
   'Если выключить: размер позиции рассчитывается без поправки на общую волатильность BTC (множитель 1.0x).'],
  ['meso_cycles','v3','Мезо-циклы (7d/30d/90d)','Защита шортов при капитуляции фандинга + буст сжатия Vol',
   'Structural Meso-Cycles — 2 доказанных на 7 годах структурных цикла',
   '1) При отрицательном 7-дневном среднем фандинге рынка (< -0.005%) режет риск шортов вдвое (защита от шорт-сквизов). 2) При двухмасштабном сжатии волатильности BTC (7d/30d < 0.85 и 30d/90d < 0.90) усиливает vol_squeeze на +25%.',
   'Если выключить: бот работает как чистый Alpha Core без мезо-корректировок риска.'],
  ['storm_mode','v3.1','StormDetector (±5%/12ч)','Обвал BTC <=-5%: блок LG + слот C; памп >=+5%: блок SH',
   'StormDetector — двусторонний детектор шоков ±5%/12ч (SW2+NoLongs + E1b)',
   'В обычном рынке (~96% времени) не вмешивается в ядро A. При обвале BTC <=-5%/12ч (72ч>-20%) блокирует новые лонги и открывает 5-й слот cascade_ignition (риск 0.75x). При вертикальном пампе BTC >=+5%/12ч (72ч<+20%) блокирует новые шорты (защита от шорт-сквиза).',
   'Если выключить: бот работает строго на чистом ядре A (4 слота) без штормового переключения и без блокировки лонгов/шортов в шоки.'],
  ['meta_labeling','C','ML Meta-Labeling','Оценка P(win) по контексту и скейлинг позиции',
   'ML Meta-Labeling — логистическая регрессия вероятности успеха сигнала',
   'Оценивает P(win) по режиму, MTF, OBI, фандингу, спреду и ATR; режет слабые сигналы и масштабирует размер. Автоматически ждёт 40 закрытых сделок и до этого не мешает.',
   'Если выключить: ML-фильтрация и скейлинг не включатся даже после накопления 40 сделок.'],
  ['ai_review','ИИ','ИИ-аналитики (LLM)','Каскад Groq → AnyModel → OpenRouter → лексикон',
   'AI Multi-Analyst Review — 4 ИИ-аналитика (News, Macro, On-chain, Risk Critic)',
   'Прогоняет каждый сигнал (кроме random_benchmark) через каскад LLM (единый кэш на все счета) и агрегатор; может скорректировать уверенность или наложить вето.',
   'Если выключить: этот счёт переходит на чистую алгоритмическую торговлю без ИИ-вето.'],
  ['copytrading','Copy','Hyperliquid Копитрейдинг','Консенсус ≥3 активных трейдеров Hyperliquid за 4ч',
   'Hyperliquid Copytrading — отбор 25 активных трейдеров и скользящий консенсус 4ч',
   'Раз в сутки отбирает до 25 активных прибыльных трейдеров (day/week/month/allTime, оборот 5–500x) и раз в минуту опрашивает их позиции; при согласованном входе/доливке ≥3 трейдеров за 4ч (без конфликта направлений) шлёт сигнал в риск-контур.',
   'Если выключить: этот счёт игнорирует сигналы копитрейдинга Hyperliquid.']
];
const FEAT_MAP=Object.fromEntries(FEAT_META.map(x=>[x[0],x]));
let tipKey='';
function posTip(ev){
  const t=$('ftip');if(!t||t.style.display==='none')return;
  const pad=12,tw=t.offsetWidth||320,th=t.offsetHeight||120;
  let x=ev.clientX+14,y=ev.clientY-th-14;
  if(x+tw+pad>window.innerWidth)x=Math.max(pad,window.innerWidth-tw-pad);
  if(y<pad)y=Math.min(window.innerHeight-th-pad,ev.clientY+18);
  t.style.left=x+'px';t.style.top=y+'px';
}
function showTip(k,ev){
  const m=FEAT_MAP[k],t=$('ftip');if(!m||!t)return;
  tipKey=k;
  const on=(S.features||{})[k]!==false;
  t.innerHTML='<div class="ft-h">'+esc(m[2])+' <span class="tag">'+(on?'ВКЛ':'ВЫКЛ')+'</span></div>'+
    '<div class="ft-t">'+esc(m[4])+'</div>'+
    '<div class="ft-p">'+esc(m[5])+'</div>'+
    '<div class="ft-off">'+esc(m[6])+'</div>';
  t.style.display='block';
  posTip(ev);
}
function hideTip(){tipKey='';const t=$('ftip');if(t)t.style.display='none';}

let S={};
const urlAcct=new URLSearchParams(location.search).get('account');
let curAccount=urlAcct||localStorage.getItem('cb_account')||'main';
let weightsDirty=false;

function updateLinks(){
  const q='?account='+encodeURIComponent(curAccount);
  $('lnkReport').href='/report'+q;
  $('lnkJson').href='/analytics.json'+q;
  $('lnkApi').href='/api/agent/report'+q;
}
function selectAccount(aid){
  if(!aid)return;
  curAccount=aid;
  weightsDirty=false;
  try{localStorage.setItem('cb_account',aid);}catch(e){}
  updateLinks();
  load();
}
async function toggleAccountEnabled(enabled){
  $('msg').textContent='Обновляю статус счёта…';
  try{
    const r=await fetch('/api/cmd',{method:'POST',headers:{'Content-Type':'application/json','X-Requested-With':'fetch'},
      body:JSON.stringify({action:'toggle_account',account_id:curAccount,enabled})});
    if(r.status===401){location='/login';return}
    const d=await r.json();
    $('msg').textContent=d.result||d.error||'ok';
    load();
  }catch(e){$('msg').textContent='Ошибка: '+e}
}
async function toggleFeat(k,el){
  $('msg').textContent='Сохраняю '+k+' для '+curAccount+'…';
  try{
    const r=await fetch('/api/features',{method:'POST',headers:{'Content-Type':'application/json','X-Requested-With':'fetch'},
      body:JSON.stringify({account_id:curAccount,feature:k,enabled:el.checked})});
    if(r.status===401){location='/login';return}
    const d=await r.json();
    if(!r.ok){el.checked=!el.checked;$('msg').textContent=d.error||'ошибка';return}
    $('msg').textContent='['+curAccount+'] '+k+': '+(el.checked?'включено':'выключено');
    load();
  }catch(e){el.checked=!el.checked;$('msg').textContent='Ошибка: '+e}
}
function updateWeightSum(){
  const mode=$('wMode').value;
  const inputs=[...document.querySelectorAll('.winp')];
  inputs.forEach(inp=>{inp.disabled=(mode!=='fixed');});
  if(mode!=='fixed'){
    $('wSum').textContent='MetaSelector рассчитывает веса автоматически (каждые 3 дня)';
    return;
  }
  const sum=inputs.reduce((a,inp)=>a+(Number(inp.value)||0),0);
  $('wSum').textContent='Сумма: '+sum.toFixed(1)+'% (при сохранении нормализуется к 100%)';
}
function onWeightModeChange(){
  weightsDirty=true;
  updateWeightSum();
}
function fillEqualWeights(){
  $('wMode').value='fixed';
  weightsDirty=true;
  const inputs=[...document.querySelectorAll('.winp')];
  const active=inputs.filter(i=>i.dataset.sid!=='flat'&&i.dataset.sid!=='random_benchmark');
  const each=active.length?Math.round(100/active.length):0;
  inputs.forEach(inp=>{
    const sid=inp.dataset.sid;
    inp.value=(sid==='flat'||sid==='random_benchmark')?'0':String(each);
  });
  updateWeightSum();
}
async function saveWeights(){
  const mode=$('wMode').value;
  const weights={};
  document.querySelectorAll('.winp').forEach(inp=>{
    weights[inp.dataset.sid]=Math.max(0,Number(inp.value)||0)/100.0;
  });
  $('msg').textContent='Сохраняю веса для '+curAccount+'…';
  try{
    const r=await fetch('/api/weights',{method:'POST',headers:{'Content-Type':'application/json','X-Requested-With':'fetch'},
      body:JSON.stringify({account_id:curAccount,weight_mode:mode,weights})});
    if(r.status===401){location='/login';return}
    const d=await r.json();
    if(!r.ok){$('msg').textContent=d.error||'ошибка сохранения весов';return}
    weightsDirty=false;
    $('msg').textContent='['+curAccount+'] веса сохранены ('+mode+')';
    load();
  }catch(e){$('msg').textContent='Ошибка: '+e}
}
function renderStrategies(){
  const aa=S.active_account||{};
  const mode=aa.weight_mode||'meta';
  if(!weightsDirty){
    $('wMode').value=mode;
  }
  const curMode=$('wMode').value;
  const rows=(S.strategies||[]).map(x=>{
    const fw=x.fixed_weight!=null?x.fixed_weight:x.weight;
    const pct=(Number(fw||0)*100).toFixed(1);
    return [
      x.id,
      (Number(x.weight||0)*100).toFixed(1)+'%',
      {h:'<input class="winp" type="number" min="0" max="100" step="1" data-sid="'+esc(x.id)+'" value="'+esc(pct)+'" '+(curMode!=='fixed'?'disabled':'')+' oninput="weightsDirty=true;updateWeightSum()">'},
      pn(x.pnl)
    ];
  });
  if(!weightsDirty){
    $('strats').innerHTML=tbl(['Стратегия','Активный вес %','Ручной вес %','PnL $'],rows);
    updateWeightSum();
  }
}
function renderLeaderboard(accts){
  const sorted=[...(accts||[])].sort((a,b)=>(b.return_pct-a.return_pct)||a.id.localeCompare(b.id));
  const hdr=['Счёт','Название','Режим','Капитал $','Доход %','Net PnL $','Сделок','Win%','PF','Max DD%','Поз.'];
  let html='<table><tr>'+hdr.map(x=>'<th>'+esc(x)+'</th>').join('')+'</tr>';
  if(!sorted.length){
    html+='<tr><td colspan="'+hdr.length+'" class="m">нет данных</td></tr>';
  }else{
    for(const a of sorted){
      const cls='lb-row'+(a.id===curAccount?' lb-active':'');
      const badge=a.enabled?'':' <span class="tag tag-off">ВЫКЛ</span>';
      const pf=a.profit_factor==null?'∞':Number(a.profit_factor).toFixed(2);
      const retCls=Number(a.return_pct)>=0?'g':'x';
      const pnlCls=Number(a.realized_pnl)>=0?'g':'x';
      html+='<tr class="'+cls+'" data-acct="'+esc(a.id)+'">'+
        '<td><b>'+esc(a.id)+'</b>'+badge+'</td>'+
        '<td>'+esc(a.name)+'</td>'+
        '<td>'+esc(a.weight_mode==='meta'?'авто':'ручн.')+'</td>'+
        '<td>'+Number(a.equity||0).toFixed(2)+'</td>'+
        '<td><span class="'+retCls+'">'+(Number(a.return_pct)>=0?'+':'')+Number(a.return_pct||0).toFixed(2)+'%</span></td>'+
        '<td><span class="'+pnlCls+'">'+Number(a.realized_pnl||0).toFixed(2)+'</span></td>'+
        '<td>'+esc(a.n_trades||0)+'</td>'+
        '<td>'+Number(a.win_rate||0).toFixed(1)+'%</td>'+
        '<td>'+esc(pf)+'</td>'+
        '<td>'+Number(a.max_drawdown_pct||0).toFixed(2)+'%</td>'+
        '<td>'+esc(a.open_positions||0)+'</td></tr>';
    }
  }
  html+='</table>';
  $('lb').innerHTML=html;
}
async function load(){
  try{
    updateLinks();
    const r=await fetch('/api/status?account='+encodeURIComponent(curAccount),{headers:{'X-Requested-With':'fetch'}});
    if(r.status===401){location='/login';return}
    if(!r.ok)return;
    S=await r.json();
    if(S.account_id)curAccount=S.account_id;

    // Выпадающий список виртуальных счетов
    const accts=S.accounts||[];
    const sel=$('acctSel');
    sel.innerHTML=accts.map(a=>{
      const ret=(Number(a.return_pct)>=0?'+':'')+Number(a.return_pct||0).toFixed(2)+'%';
      const off=a.enabled?'':' [ВЫКЛ]';
      return '<option value="'+esc(a.id)+'"'+(a.id===curAccount?' selected':'')+'>'+
        esc(a.name)+' ('+ret+', '+(a.n_trades||0)+' сд.)'+off+'</option>';
    }).join('');
    const aa=S.active_account||{};
    $('acctEnabled').checked=aa.enabled!==false;
    $('acctDesc').textContent=(aa.description||'')+(aa.weight_mode?' · Режим весов: '+(aa.weight_mode==='meta'?'Авто MetaSelector':'Ручные веса'):'');

    renderLeaderboard(accts);

    const eq=S.equity??0, init=S.initial_capital??10000;
    const ret=((eq/init-1)*100).toFixed(2);
    const stText=S.halted?'РИСК-СТОП':S.paused?'ПАУЗА':(aa.enabled===false?'ВЫКЛ':(S.phase||'работает'));
    const s3=S.s3||{};
    const s3Text=s3.enabled?('S3: '+s3.saves+' ('+s3.uploaded_mb+' MB)'):'Локально';
    const ai=S.ai||{};
    const aiText=ai.enabled?(ai.last_provider?(ai.last_provider+' ('+ai.llm_ok+' ok)'):'вкл (локально)'):'выкл для счёта';
    const ml=S.ml||{};
    const mlText=ml.active?('активен ('+ml.train_acc_pct+'%)'):('сбор '+Number(ml.samples||0)+'/'+Number(ml.min_trades||40));
    const vt=S.vol_targeting||{};
    const st=S.storm||{};
    const stormText=st.active?('ШТОРМ A+C ('+Number(st.btc_ret_12h_pct||0).toFixed(1)+'%)'):(st.pump_active?('ПАМП блок SH (+'+Number(st.btc_ret_12h_pct||0).toFixed(1)+'%)'):('НОРМА A ('+Number(st.btc_ret_12h_pct||0).toFixed(1)+'%)'));
    const cd=[
      ['Капитал $', eq.toFixed(2)],
      ['Доход, %', ret+'%'],
      ['Net PnL $', Number(S.realized_pnl??0).toFixed(2)],
      ['Gross PnL $', Number(S.gross_pnl_before_fees??0).toFixed(2)],
      ['Комиссии $', Number(S.fees_total??0).toFixed(2)],
      ['Просадка, %', (S.drawdown_pct??0).toFixed(2)+'%'],
      ['Открыто поз.', (S.open_positions||[]).length],
      ['Закрыто сд.', S.n_trades??(S.stats||{}).closed??0],
      ['Биржа / Режим', (S.exchange||'-')+' / '+(S.regime||'-')],
      ['Шторм (12ч BTC)', stormText],
      ['Vol-скаляр', (vt.vol_scalar??1).toFixed(2)+'x'],
      ['ML Meta-Label', mlText],
      ['ИИ', aiText],
      ['Статус', stText],
      ['Последний цикл', tm(S.last_cycle_ts)],
      ['Хранилище', s3Text]
    ];
    $('cards').innerHTML=cd.map(c=>'<div class="c"><b>'+esc(c[1])+'</b><span>'+esc(c[0])+'</span></div>').join('');
    $('bp').textContent=S.paused?'Продолжить':'Пауза';

    const fm=S.features||{};
    $('feats').innerHTML=FEAT_META.map(([k,st,name,desc])=>{
      const on=fm[k]!==false;
      return '<label class="fi" data-tip="'+esc(k)+'"><input type="checkbox" data-feat="'+esc(k)+'" '+(on?'checked':'')+' onchange="toggleFeat(this.dataset.feat,this)"><div><b><span class="tag">'+esc(st)+'</span>'+esc(name)+'</b><small>'+esc(desc)+'</small></div><span class="q" aria-hidden="true">?</span></label>';
    }).join('');

    renderStrategies();

    $('pos').innerHTML=tbl(
      ['Символ','Инстр.','Сторона','Стратегия','Вход','Текущая','Стоп','Тейк','uPnL $','Открыта'],
      (S.open_positions||[]).map(p=>[p.symbol,p.instrument,p.side,p.strategy_id,p.entry_px,p.mark_px,p.stop_px,p.take_px||'-',pn(p.upnl),tm(p.entry_ts)])
    );
    $('trades').innerHTML=tbl(
      ['Закрыта','Символ','Сторона','Стратегия','Вход','Выход','PnL $','Комиссии','Причина'],
      (S.recent_trades||[]).map(t=>[tm(t.exit_ts),t.symbol,t.side,t.strategy_id,t.entry_px,t.exit_px,pn(t.pnl),Number(t.fees||0).toFixed(2),t.exit_reason])
    );
    $('rej').innerHTML=tbl(
      ['Время','Символ','Сторона','Стратегия','Причины'],
      (S.recent_rejected||[]).map(r=>[tm(r.ts),r.symbol,r.side,r.strategy_id,r.reasons])
    );
    $('ev').innerHTML=tbl(
      ['Время','Событие','Детали'],
      (S.recent_events||[]).map(e=>[tm(e.ts),e.kind,e.detail])
    );
  }catch(e){$('msg').textContent='Ошибка обновления: '+e}
}
async function cmd(action){
  $('msg').textContent='Выполняю…';
  try{
    const r=await fetch('/api/cmd',{method:'POST',headers:{'Content-Type':'application/json','X-Requested-With':'fetch'},
      body:JSON.stringify({action,account_id:curAccount})});
    if(r.status===401){location='/login';return}
    const d=await r.json();
    $('msg').textContent=d.result||d.error||'ok';
    load();
  }catch(e){$('msg').textContent='Ошибка: '+e}
}
const lbEl=$('lb');
if(lbEl){
  lbEl.addEventListener('click',e=>{const tr=e.target.closest('tr[data-acct]');if(tr&&tr.dataset.acct)selectAccount(tr.dataset.acct);});
}
const featsEl=$('feats');
if(featsEl){
  featsEl.addEventListener('mouseover',e=>{const c=e.target.closest('.fi');if(c&&c.dataset.tip)showTip(c.dataset.tip,e);});
  featsEl.addEventListener('mousemove',e=>{if(tipKey)posTip(e);});
  featsEl.addEventListener('mouseout',e=>{const c=e.target.closest('.fi');if(c&&(!e.relatedTarget||!c.contains(e.relatedTarget)))hideTip();});
}
load();
setInterval(()=>{if(!document.hidden)load()},30000);
</script></body></html>"""


async def run_web_server(
    stop: asyncio.Event,
    status_fn: Callable[..., dict],
    report_fn: Callable[..., str],
    cmd_fn: Optional[Callable[..., str]] = None,
    host: Optional[str] = None,
    port: Optional[int] = None,
    feature_fn: Optional[Callable[..., dict]] = None,
    agent_report_fn: Optional[Callable[..., dict]] = None,
    weights_fn: Optional[Callable[..., dict]] = None,
) -> None:
    render = is_render()
    bind_host = host or ("0.0.0.0" if render else "127.0.0.1")
    bind_port = port or int(os.getenv("PORT", "8080"))

    # Локально пароль НЕ спрашивается; на Render требуется ADMIN_PASSWORD >= 12 символов
    pwd = os.getenv("ADMIN_PASSWORD", "")
    api_token = os.getenv("REPORT_API_TOKEN", "").strip() or pwd
    auth_on = render
    locked = render and len(pwd) < 12
    secret = (os.getenv("SESSION_SECRET", "") or hashlib.sha256(("sess|" + pwd).encode()).hexdigest()).encode()
    fails: dict[str, list[float]] = collections.defaultdict(list)
    all_fails: list[float] = []

    def _sig(payload: str) -> str:
        return hmac.new(secret, payload.encode(), hashlib.sha256).hexdigest()

    def _make_token() -> str:
        p = f"{int(time.time()) + SESSION_HOURS * 3600}.{secrets.token_hex(8)}"
        return f"{p}.{_sig(p)}"

    def _authed(req: web.Request) -> bool:
        if not auth_on:
            return True
        tok = req.cookies.get("session", "")
        p, _, sig = tok.rpartition(".")
        try:
            return bool(p) and hmac.compare_digest(sig, _sig(p)) and int(p.split(".")[0]) > time.time()
        except ValueError:
            return False

    def _bearer_authed(req: web.Request) -> bool:
        if not auth_on:
            return True
        if len(api_token) < 12:
            return False
        hdr = req.headers.get("Authorization", "")
        if not hdr.startswith("Bearer "):
            return False
        given = hdr[7:].strip()
        if not given:
            return False
        return hmac.compare_digest(
            hashlib.sha256(given.encode()).digest(),
            hashlib.sha256(api_token.encode()).digest(),
        )

    def _client_ip(req: web.Request) -> str:
        fwd = req.headers.get("X-Forwarded-For", "").split(",")[0].strip()
        return fwd or (req.remote or "unknown")

    def _is_locked_out(ip: str) -> bool:
        now = time.time()
        fails[ip] = [t for t in fails[ip] if now - t < 900]
        all_fails[:] = [t for t in all_fails if now - t < 900]
        return len(fails[ip]) >= 5 or len(all_fails) >= 30

    def _req_account(req: web.Request) -> str:
        return (req.query.get("account") or "main").strip() or "main"

    app = web.Application()

    async def handle_health(_req: web.Request) -> web.Response:
        return web.Response(text="Crypto bot is alive!", status=200)

    async def handle_favicon(_req: web.Request) -> web.Response:
        return web.Response(text=ICON_SVG, content_type="image/svg+xml", headers={"Cache-Control": "public, max-age=86400"})

    async def handle_login_get(_req: web.Request) -> web.Response:
        if not auth_on:
            raise web.HTTPFound("/")
        if locked:
            return web.Response(text="Админка отключена: задайте ADMIN_PASSWORD (>= 12 символов).", status=503)
        return web.Response(text=LOGIN_HTML.replace("__ERR__", ""), content_type="text/html")

    async def handle_login_post(req: web.Request) -> web.Response:
        if not auth_on:
            raise web.HTTPFound("/")
        if locked:
            return web.Response(text="Админка отключена: задайте ADMIN_PASSWORD (>= 12 символов).", status=503)
        ip = _client_ip(req)
        if _is_locked_out(ip):
            return web.Response(
                text=LOGIN_HTML.replace("__ERR__", '<div class="e">Слишком много попыток. Подождите 15 минут.</div>'),
                content_type="text/html", status=429,
            )
        form = await req.post()
        given = str(form.get("password", ""))
        ok = hmac.compare_digest(hashlib.sha256(given.encode()).digest(), hashlib.sha256(pwd.encode()).digest())
        if not ok:
            fails[ip].append(time.time())
            all_fails.append(time.time())
            await asyncio.sleep(1.0)
            return web.Response(
                text=LOGIN_HTML.replace("__ERR__", '<div class="e">Неверный пароль</div>'),
                content_type="text/html", status=401,
            )
        resp = web.HTTPSeeOther("/")
        resp.set_cookie(
            "session", _make_token(), max_age=SESSION_HOURS * 3600,
            httponly=True, secure=render, samesite="Strict",
        )
        return resp

    async def handle_logout(_req: web.Request) -> web.Response:
        resp = web.HTTPSeeOther("/login" if auth_on else "/")
        resp.del_cookie("session")
        return resp

    async def handle_status(req: web.Request) -> web.Response:
        if locked or not _authed(req):
            return web.json_response({"error": "unauthorized"}, status=401)
        aid = _req_account(req)
        return web.json_response(_call_with_account(status_fn, aid), dumps=_strict_json_dumps)

    async def handle_analytics(req: web.Request) -> web.Response:
        if locked or not _authed(req):
            return web.json_response({"error": "unauthorized"}, status=401)
        aid = _req_account(req)
        stamp = time.strftime(f"analytics_{aid}_%Y%m%d_%H%M.json", time.gmtime())
        return web.json_response(
            _call_with_account(status_fn, aid),
            headers={"Content-Disposition": f'attachment; filename="{stamp}"'},
            dumps=_strict_json_dumps,
        )

    async def handle_features(req: web.Request) -> web.Response:
        if locked or not _authed(req):
            return web.json_response({"error": "unauthorized"}, status=401)
        if req.headers.get("X-Requested-With") != "fetch":
            return web.json_response({"error": "forbidden"}, status=403)
        if not feature_fn:
            return web.json_response({"error": "feature toggles disabled"}, status=400)
        try:
            body = await req.json()
            aid = str(body.get("account_id") or "main").strip() or "main"
            state = await asyncio.to_thread(
                _call_with_account, feature_fn, aid, str(body.get("feature", "")), bool(body.get("enabled", False))
            )
            return web.json_response({"account_id": aid, "features": state})
        except Exception as e:
            return web.json_response({"error": str(e)}, status=400)

    async def handle_weights(req: web.Request) -> web.Response:
        if locked or not _authed(req):
            return web.json_response({"error": "unauthorized"}, status=401)
        if req.headers.get("X-Requested-With") != "fetch":
            return web.json_response({"error": "forbidden"}, status=403)
        if not weights_fn:
            return web.json_response({"error": "weights editing disabled"}, status=400)
        try:
            body = await req.json()
            aid = str(body.get("account_id") or "main").strip() or "main"
            mode = str(body.get("weight_mode") or "fixed").strip()
            weights = body.get("weights")
            if weights is not None and not isinstance(weights, dict):
                raise ValueError("weights должен быть словарём")
            res = await asyncio.to_thread(weights_fn, aid, mode, weights)
            return web.json_response({"account_id": aid, **res})
        except Exception as e:
            return web.json_response({"error": str(e)}, status=400)

    async def handle_agent_report(req: web.Request) -> web.Response:
        ip = _client_ip(req)
        if auth_on and _is_locked_out(ip):
            return web.json_response({"error": "too_many_attempts"}, status=429)
        if locked:
            return web.json_response({"error": "admin_password_not_configured"}, status=503)
        if not (_authed(req) or _bearer_authed(req)):
            if req.headers.get("Authorization"):
                fails[ip].append(time.time())
                all_fails.append(time.time())
            return web.json_response({"error": "unauthorized"}, status=401)
        aid = _req_account(req)
        if agent_report_fn:
            data = await asyncio.to_thread(_call_with_account, agent_report_fn, aid)
        else:
            md = await asyncio.to_thread(_call_with_account, report_fn, aid)
            data = {"status": _call_with_account(status_fn, aid), "report_markdown": md}
        if req.path.endswith(".md"):
            return web.Response(text=str(data.get("report_markdown", "")), content_type="text/markdown", charset="utf-8")
        return web.json_response(data, dumps=_strict_json_dumps)

    async def handle_cmd(req: web.Request) -> web.Response:
        if locked or not _authed(req):
            return web.json_response({"error": "unauthorized"}, status=401)
        if req.headers.get("X-Requested-With") != "fetch":
            return web.json_response({"error": "forbidden"}, status=403)
        if not cmd_fn:
            return web.json_response({"error": "commands disabled"}, status=400)
        try:
            body = await req.json()
            action = str(body.get("action", ""))
            aid = str(body.get("account_id") or "main").strip() or "main"
            sig = inspect.signature(cmd_fn)
            if "extra" in sig.parameters:
                res = await asyncio.to_thread(cmd_fn, action, aid, body)
            elif "account_id" in sig.parameters or len(sig.parameters) >= 2:
                res = await asyncio.to_thread(cmd_fn, action, aid)
            else:
                res = await asyncio.to_thread(cmd_fn, action)
            return web.json_response({"result": res})
        except Exception as e:
            return web.json_response({"error": str(e)}, status=400)

    async def handle_report(req: web.Request) -> web.Response:
        if locked:
            return web.Response(text="Админка отключена: задайте ADMIN_PASSWORD (>= 12 символов).", status=503)
        if not _authed(req):
            raise web.HTTPSeeOther("/login")
        aid = _req_account(req)
        md = await asyncio.to_thread(_call_with_account, report_fn, aid)
        body = (
            "<!doctype html><html lang='ru'><meta charset='utf-8'><title>Crypto Bot Report</title>"
            "<body style='font-family:system-ui;max-width:1020px;margin:24px auto;background:#111;color:#eee;padding:16px'>"
            f"<p><a href='/?account={html.escape(aid)}' style='color:#6cf'>&larr; Назад к панели</a></p>"
            f"<pre style='white-space:pre-wrap'>{html.escape(md)}</pre></body></html>"
        )
        return web.Response(text=body, content_type="text/html")

    async def handle_index(req: web.Request) -> web.Response:
        if locked:
            return web.Response(text="Админка отключена: задайте ADMIN_PASSWORD (>= 12 символов).", status=503)
        if not _authed(req):
            raise web.HTTPSeeOther("/login")
        st = _call_with_account(status_fn, _req_account(req))
        warn = ""
        if not render:
            warn += '<div class="w">Локальный режим: авторизация отключена (сервис слушает только 127.0.0.1).</div>'
        if render and not (st.get("s3") or {}).get("enabled"):
            warn += '<div class="w">Внимание: на Render S3 не настроен — база данных пропадёт при рестарте. Проверьте S3_* переменные.</div>'
        logout_btn = '<form method="post" action="/logout" style="display:inline"><button type="submit">Выйти</button></form>' if auth_on else ""
        page = (
            PANEL_HTML
            .replace("__VERSION__", html.escape(str(st.get("version", ""))))
            .replace("__WARN__", warn)
            .replace("__LOGOUT__", logout_btn)
        )
        return web.Response(text=page, content_type="text/html")

    app.router.add_route("GET", "/health", handle_health)
    app.router.add_route("HEAD", "/health", handle_health)
    app.router.add_get("/favicon.ico", handle_favicon)
    app.router.add_get("/login", handle_login_get)
    app.router.add_post("/login", handle_login_post)
    app.router.add_post("/logout", handle_logout)
    app.router.add_get("/", handle_index)
    app.router.add_get("/api/status", handle_status)
    app.router.add_get("/status", handle_status)
    app.router.add_post("/api/cmd", handle_cmd)
    app.router.add_post("/api/features", handle_features)
    app.router.add_post("/api/weights", handle_weights)
    app.router.add_get("/api/agent/report", handle_agent_report)
    app.router.add_get("/api/agent/report.md", handle_agent_report)
    app.router.add_get("/report", handle_report)
    app.router.add_get("/analytics.json", handle_analytics)

    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    site = web.TCPSite(runner, bind_host, bind_port)
    await site.start()
    log.info("Веб-панель запущена", extra={"host": bind_host, "port": bind_port, "auth": auth_on})
    try:
        await stop.wait()
    finally:
        await runner.cleanup()
