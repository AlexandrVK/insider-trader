/**
 * TechRadar — ежедневный мониторинг и строгий анти-шумовой отбор новых
 * количественных технологий трейдинга для Crypto Bot (только облако Google).
 *
 * Архитектура:
 * - Таблица Google Sheets: "CryptoBot_TechRadar" (ID в ScriptProperties: TECH_RADAR_SHEET_ID)
 *   1. Bot_Tech_Base   — актуальная база технологий бота (автосинхронизируется из BOT_TECH_BASE_SEED)
 *   2. Sources_Config  — источники RSS / API / URL (можно редактировать и добавлять вручную)
 *   3. Checked_History — журнал проверенных публикаций (защита от повторного анализа)
 * - Отдельный утренний триггер runDailyTechRadar() собирает и анализирует статьи,
 *   сохраняя готовый дайджест дня в ScriptProperties (TECH_RADAR_LAST_DIGEST_JSON).
 * - Основной отчёт sendDailyBotReport() читает готовый дайджест за <0.1с (в try/catch),
 *   поэтому TechRadar никогда не ломает и не замедляет ежедневную отправку статистики.
 */

const TECH_RADAR_SHEET_NAME = 'CryptoBot_TechRadar';
const TECH_RADAR_SHEET_ID_PROP = 'TECH_RADAR_SHEET_ID';
const TECH_RADAR_DIGEST_PROP = 'TECH_RADAR_LAST_DIGEST_JSON';
const TECH_RADAR_DEFAULT_SHEET_ID = '1OGWe4oWRb3fNZIijs8BXDQ_Sp_Yt3LONYCI-gYio0JM'; // Таблица CryptoBot_TechRadar

const TECH_RADAR_MAX_CANDIDATES_PER_RUN = 18;
const TECH_RADAR_BATCH_SIZE = 6;
const TECH_RADAR_LOOKBACK_HOURS_RSS = 48;
const TECH_RADAR_LOOKBACK_HOURS_SLOW = 168; // 7 дней для редких блогов и релизов

// Канонический реестр технологий бота (синхронизируется с вкладкой Bot_Tech_Base)
const BOT_TECH_BASE_SEED = [
  ['BOT-01', 'Стратегии', 'Vol Squeeze Breakout (vol_squeeze_breakout) [Ядро v3, 60%]', 'bot/strategies/pool.py, bot/market/indicators.py', 'Выход из сжатия BB Width (<30-го перцентиля за 30д) с подтверждением внутрисвечного потока; победитель 7-летнего WF+Holdout (5/5 волн, DSR 0.60, +0.102R).', '2026-12-01'],
  ['BOT-02', 'Стратегии', 'Cross-Sectional Momentum (cross_sectional_momentum) [Ядро v3.2, 40%]', 'bot/engine.py, bot/risk.py, bot/strategies/pool.py', 'Кросс-секционный фактор относительной силы топ-12 к BTC/USDT раз в 4h; в v3.2.0 одиночные LONG блокируются при затяжном падении BTC <= -6% за 72ч (доказано на 7л WF+Holdout).', '2026-12-16'],
  ['BOT-03', 'Стратегии', 'Легаси-стратегии (отключены в v3.0)', 'bot/strategies/pool.py, config.yaml', 'ema_trend, macd_trend, donchian_breakout, rsi_mean_rev, bb_mean_rev, momentum и funding_carry отключены в config.yaml после 7-летнего бэктеста (отрицательное/нулевое матожидание).', '2026-12-01'],
  ['BOT-04', 'Стратегии', 'Flat & Random Benchmark (flat, random_benchmark)', 'bot/strategies/pool.py, bot/strategies/meta_selector.py', 'Буфер кэша (flat) и случайный контрольный бенчмарк для статистической проверки реального edge.', '2026-12-01'],
  ['BOT-05', 'Циклы и режимы', 'Матрица циклов v2 + 1d Macro 400д (v2_regime_matrix) [v3.2]', 'bot/market/indicators.py, bot/engine.py', 'Строго каузальная 1h разметка + 1d BTC макрофаза по окну 400д (полный годовой перцентиль волатильности). В Macro Stress: лонги пробоев на паузе, шорты VolSqueeze разрешены на 0.5x, XSec и copy_hyperliquid работают с риском 0.5x.', '2026-12-16'],
  ['BOT-06', 'Циклы и режимы', 'Структурные мезо-циклы (meso_cycles: Fund7d + Vol 7/30/90)', 'bot/market/indicators.py, bot/engine.py', '2 доказанных на 7 годах мезо-цикла: 1) при рыночной капитуляции 7d фандинга (< -0.005%) риск шортов режется вдвое; 2) при двухмасштабном сжатии волатильности BTC (7d/30d < 0.85 & 30d/90d < 0.90) буст +25% для vol_squeeze.', '2026-12-01'],
  ['BOT-07', 'Фильтры сигналов', 'Косвенные рыночные фильтры (indirect_filters)', 'bot/risk.py, bot/engine.py', 'Подтверждённые на Train+OOS фильтры: вето против потока стакана (signed OBI < -0.45), блокировка перегретого базиса перп/спот (> 25 bps) и невыгодного фандинга (> 0.05%/8ч).', '2026-12-07'],
  ['BOT-08', 'Фильтры сигналов', 'Multi-Timeframe Filter 4h (mtf_filter)', 'bot/engine.py, bot/market/indicators.py', 'Сверка 1h трендовых пробоев с 4h EMA(20)/EMA(50) (±0.2%) до вызова LLM.', '2026-12-01'],
  ['BOT-09', 'Фильтры сигналов', 'Order Book Imbalance & Fee-to-Edge >=3x (obi_filter, fee_edge_filter)', 'bot/risk.py, bot/models.py', 'Блокировка входа против крупной стены в топ-10 стакана (|OBI| > 0.65) и проверка запаса до тейка >= 3.0x полных издержек (2x комиссия + спред).', '2026-12-01'],
  ['BOT-10', 'Мета-управление', 'MetaSelector (DSR + CUSUM + Карантин + Exploration)', 'bot/strategies/meta_selector.py', 'Опциональная режимная аллокация весов стратегий с Deflated Sharpe Ratio, CUSUM-детектором деградации и exploration >= 10%.', '2026-12-01'],
  ['BOT-11', 'Исполнение', 'PaperExecutor + Perp-First + Maker-First (вход + TP/Partial TP) [v3.2]', 'bot/execution/paper.py, bot/engine.py', 'Бумажный матчинг по стакану (300ms, проскальзывание, 8h фандинг), Perp-First для лонгов и шортов (2/5 bps вместо 4/10 bps спота: +0.19 Sharpe / +3.3% CAGR на 7л с реальным фандингом) + Maker-ордера на вход и TP.', '2026-12-16'],
  ['BOT-12', 'Сопровождение', 'Breakeven + 50% Partial TP (Maker) + Chandelier Trailing Stop [v3.2]', 'bot/engine.py', 'Перевод стопа в безубыток на +1.5 ATR (+0.15% перп / +0.25% спот), фиксация 50% на +2.5 ATR Maker-ордером и Chandelier Trailing Stop для трендовых стратегий и copy_hyperliquid.', '2026-12-16'],
  ['BOT-13', 'Риск-менеджмент', 'RiskEngine v3.2 (1.0% риск, cap 25%, 4+1 слот, BTC72 guard, стоп-кран)', 'bot/risk.py, bot/market/universe.py, config.yaml', 'Риск 1.0%, cap 25%, 4+1 штормовой слот, стоп-кран (-3.5%/4 стопа за 24ч -> 12ч пауза), кластеры >= 0.8, блок лонгов XSec/Copy при BTC 72h <= -6%, единое действие StormDetector и на copy_hyperliquid.', '2026-12-16'],
  ['BOT-14', 'Риск-менеджмент', 'Volatility Targeting v3.1 (vol_targeting, цель 35% годовых)', 'bot/engine.py, bot/risk.py, config.yaml', 'Динамическое масштабирование размера позиций (0.35x-1.25x) по реализованной 48h волатильности BTC к крипто-цели 35% годовых (устраняет излишнее сжатие риска, 16-31% CAGR на 7-летнем бэктесте).', '2026-12-07'],
  ['BOT-15', 'ML / Самообучение', 'ML Meta-Labeling (ОТКЛЮЧЁН в v3.2.0 по итогам 7л WF)', 'bot/ml/meta_labeler.py, config.yaml', 'Бинарная L2-регрессия P(win) отключена по умолчанию (миграция v3.2.0): на 7-летнем Walk-Forward резала OOS Sharpe с 1.47 до 0.32 из-за отсечения трендовых сделок с асимметричным R:R и естественным WinRate ~45%.', '2026-12-16'],
  ['BOT-16', 'ML / Самообучение', 'Closed-Loop Learning (ConfidenceCalibrator + Thompson Sampling)', 'bot/signals/aggregator.py, bot/sources/registry.py', 'Калибровка уверенности ИИ по корзинам точности и байесовский Thompson Sampling весов источников с сохранением в SQLite/S3.', '2026-12-01'],
  ['BOT-17', 'ИИ-аналитика', 'Мультиагентный LLM-каскад (4 аналитика + Fallback)', 'bot/analysis/ai.py, bot/signals/aggregator.py', '4 ИИ-аналитика (News/Event, Macro, On-chain, Risk Critic с вето), каскад Groq -> AnyModel -> OpenRouter -> локальный лексикон; агрегатор учитывает веса source_ids из Thompson Sampling и не размывает сигнал нейтральными (flat) голосами. Тестируется в A/B-счёте alpha_with_ai.', '2026-12-10'],
  ['BOT-18', 'Копитрейдинг', 'Hyperliquid Copytrading v1.2 (Fresh Open/Flip + Storm/Stress Guard) [v3.2]', 'bot/copytrading/hyperliquid.py, bot/engine.py, bot/risk.py, bot/portfolio.py', 'Активный топ-25 трейдеров Hyperliquid, скользящее 4ч окно консенсуса (>=3) только по новым входам/разворотам (убрано усреднение scale_in), подчиняется StormDetector/BTC72 guard, 0.5x риск в macro_stress, частичный TP 50% + трейлинг, вес в гибриде снижен до 25%.', '2026-12-16'],
  ['BOT-19', 'Данные и Биржи', 'ExchangeHub Failover + Universe Auto-Selection v3.0.1', 'bot/exchange/hub.py, bot/market/universe.py, bot/market/data.py', 'Автоподбор и failover между 6 биржами, отбор топ-12 крипто-пар с перп-контрактом (объём > $20M, спред < 8 bps, глубина > $50k), автофильтр стейблкоинов (peg ~$1, vol < 0.5%) и токенизированных акций (XNVDA и др.), кэш до 800 свечей без lookahead.', '2026-12-07'],
  ['BOT-20', 'Данные и Биржи', 'Внешние источники (RSS, Fear&Greed, DeFiLlama, Mempool, FRED)', 'bot/data/news.py, bot/data/onchain.py, bot/sources/registry.py', 'Бесплатные RSS (CoinTelegraph, Decrypt, Google News — CoinDesk убран из активного опроса из-за постоянного HTTP 429), Alternative.me Fear & Greed, DeFiLlama TVL, mempool.space комиссии BTC, FRED макро-серии.', '2026-12-10'],
  ['BOT-21', 'Бэктест и Оценка', 'Локальная Research Lab v3.1 (7л Futures + 9л Spot, Storm Lab, Dec Crash Replay)', 'research/data_loader.py, research/features.py, research/backtester.py, research/portfolio_sim.py, research/meso_cycles.py, research/lead_lag_and_gaps.py, research/storm_lab.py, research/test_storm_switcher.py', 'Полный локальный бэктест-контур на архивах Binance Public Data (Futures, Spot, Funding, Basis): бар-за-баром MtM симулятор, 5 волн WF, Holdout, Full15 контроль, Ablation, Lead-Lag, Storm Lab и реплей реальных обвалов на свечах OKX.', '2026-12-07'],
  ['BOT-22', 'Бэктест и Оценка', 'Multi-Account Paper Trading Arena v3.2 (5 сфокусированных счетов)', 'bot/accounts.py, bot/engine.py, bot/web.py, bot/report.py', 'Арена v3.2 (main, alpha_core_base, alpha_with_ai, copytrading_live с Storm/Stress защитой, alpha_plus_copy с 25% долей копитрейдинга), бесшовная миграция v3.2.0 без сброса сделок, Perp-First и персистентность в S3.', '2026-12-16'],
  ['BOT-23', 'Инфраструктура', 'SQLite WAL + S3/Backblaze B2 Backup + GAS Daily AI Audit', 'bot/db.py, bot/storage_s3.py, bot/web.py, gas-report/Код.js', 'Персистентность в SQLite WAL (схема v3 + arena_generation v3_alpha_clean), ежечасный сжатый бэкап в S3 (SHA-256 дедуп), защищённый /api/agent/report и ежедневный ИИ-аудит через Google Apps Script на Gmail.', '2026-12-01'],
  ['BOT-24', 'Циклы и режимы', 'Двусторонний StormDetector ±5%/12ч + BTC72 -6% Guard + Cascade Ignition [v3.2]', 'bot/market/indicators.py, bot/engine.py, bot/risk.py, bot/web.py', 'Двусторонний детектор шоков (±5%/12ч -> блок лонгов/шортов, включая copy_hyperliquid, + 5-й слот cascade_ignition 0.75x) + защита от лонгов XSec/Copy при затяжном падении BTC <= -6%/72ч.', '2026-12-16']
];

const SOURCES_CONFIG_SEED = [
  [true, 'RSS', 'arXiv q-fin.TR (Trading & Microstructure)', 'https://rss.arxiv.org/rss/q-fin.TR', 'Свежие статьи по торговым стратегиям, стакану, исполнению и микроструктуре'],
  [true, 'RSS', 'arXiv q-fin.PM (Portfolio Management)', 'https://rss.arxiv.org/rss/q-fin.PM', 'Аллокация капитала, волатильность, факторы, оптимизация портфеля'],
  [true, 'RSS', 'arXiv q-fin.RM (Risk Management)', 'https://rss.arxiv.org/rss/q-fin.RM', 'Контроль просадок, хвостовые риски, корреляции, стоп-механизмы'],
  [true, 'RSS', 'arXiv q-fin.ST (Statistical Finance)', 'https://rss.arxiv.org/rss/q-fin.ST', 'Статистические свойства рынков, режимы, смена распределений'],
  [true, 'RSS', 'arXiv q-fin.CP (Computational Finance)', 'https://rss.arxiv.org/rss/q-fin.CP', 'Вычислительные финансы, численные методы и ML в трейдинге'],
  [true, 'RSS', 'Quantpedia Research Blog', 'https://quantpedia.com/feed/', 'Обзоры воспроизводимых количественных стратегий с бэктестами и метриками'],
  [true, 'RSS', 'Quantocracy (Quant Aggregator)', 'https://quantocracy.com/feed/', 'Курируемый агрегатор инженерных quant-блогов и исследований'],
  [true, 'RSS', 'Robot Wealth (Quant & Crypto Perps)', 'https://robotwealth.com/feed/', 'Практические исследования крипто-перпов, фандинга, моментума и риска'],
  [true, 'RSS', 'Alpha Architect (Quant Factors)', 'https://alphaarchitect.com/feed/', 'Строгие количественные исследования факторов, тренда и контроля просадок'],
  [true, 'RSS', 'Coin Metrics (State of the Network)', 'https://coinmetrics.substack.com/feed', 'Количественные исследования крипторынка, ликвидности, фандинга и ончейн-микроструктуры'],
  [true, 'RSS', 'PyPI ccxt Releases', 'https://pypi.org/rss/project/ccxt/releases.xml', 'Новые релизы ключевой биржевой библиотеки ccxt (лёгкий RSS PyPI, без GitHub)'],
  [false, 'URL', 'Ручная ссылка (пример — замените и поставьте TRUE)', 'https://example.com/article', 'Можно добавлять любые отдельные статьи/исследования и включать Активен = TRUE']
];

// Пре-фильтр релевантности (отсеивает неторговые финансы до отправки в LLM)
const TECH_RADAR_INCLUDE_RE = /\b(crypto|bitcoin|btc|eth|perpetual|funding|order\s*book|limit\s*order|microstructure|slippage|execution|market\s*making|momentum|mean\s*reversion|stat\s*arb|arbitrage|volatility|drawdown|tail\s*risk|stop\s*loss|position\s*sizing|kelly|regime|change\s*point|cusum|backtest|walk[\s-]*forward|meta[\s-]*label|sharpe|portfolio|factor|cross[\s-]*sectional|alpha|liquidity|spread|imbalance|ccxt|algorithmic\s*trading|quantitative\s*trading|reinforcement\s*learning|forecasting|time\s*series)\b/i;
const TECH_RADAR_EXCLUDE_RE = /\b(mortgage|insurance|pension|corporate\s*governance|real\s*estate|housing|bank\s*supervision|central\s*bank\s*speech|climate\s*risk|esg\s*rating|credit\s*card|student\s*loan|tax\s*policy)\b/i;

/**
 * Однократная настройка: привязывает (или создаёт) таблицу CryptoBot_TechRadar,
 * синхронизирует Bot_Tech_Base и создаёт ежедневный утренний триггер runDailyTechRadar.
 */
function setupTechRadar() {
  const ss = getOrCreateTechRadarSpreadsheet_();
  syncBotTechBaseSheet_(ss);
  ensureTechRadarTrigger_();
  Logger.log('TechRadar готов. Таблица: ' + ss.getUrl());
  return ss.getUrl();
}

/**
 * Ежедневный запуск мониторинга (вешается на отдельный утренний триггер).
 * Забирает свежие публикации, фильтрует через LLM, пишет в Checked_History
 * и сохраняет дайджест дня в ScriptProperties для sendDailyBotReport().
 */
function runDailyTechRadar(options) {
  const opts = options || {};
  const dryRun = Boolean(opts.dryRun);
  const maxSources = opts.maxSources ? Number(opts.maxSources) : 999;
  const maxCandidates = opts.maxCandidates ? Number(opts.maxCandidates) : TECH_RADAR_MAX_CANDIDATES_PER_RUN;

  const props = PropertiesService.getScriptProperties();
  const groqKey = (props.getProperty('GROQ_API_KEY') || '').trim();
  const geminiKey = (props.getProperty('GEMINI_API_KEY') || '').trim();
  const groqModel = (props.getProperty('GROQ_MODEL') || '').trim();
  const geminiModel = (props.getProperty('GEMINI_MODEL') || '').trim();

  if (!groqKey && !geminiKey) {
    throw new Error('TechRadar: задайте GROQ_API_KEY или GEMINI_API_KEY в свойствах скрипта.');
  }

  const ss = getOrCreateTechRadarSpreadsheet_();
  syncBotTechBaseSheet_(ss);

  const techBase = readBotTechBase_(ss);
  const sources = readActiveSources_(ss).slice(0, maxSources);
  const historySet = readCheckedHistorySet_(ss);

  const tz = Session.getScriptTimeZone();
  const now = new Date();
  const dateStr = Utilities.formatDate(now, tz, 'yyyy-MM-dd HH:mm');

  const rawItems = [];
  const sourceErrors = [];

  sources.forEach(function (src) {
    try {
      const items = fetchTechRadarSource_(src, now);
      items.forEach(function (it) {
        const key = normalizeArticleKey_(it.url || it.title);
        if (!key || historySet[key]) return;
        historySet[key] = true; // защита от дублей между источниками
        it.hashKey = key;
        rawItems.push(it);
      });
    } catch (e) {
      sourceErrors.push(src.name + ': ' + e.message);
    }
  });

  // Шаг 1: детерминированный пре-фильтр (0 токенов LLM)
  const candidates = [];
  const autoRejected = [];

  rawItems.forEach(function (it) {
    const isManualUrl = it.sourceType === 'URL';
    const text = (it.title + ' ' + it.summary).trim();
    if (!isManualUrl && TECH_RADAR_EXCLUDE_RE.test(text) && !TECH_RADAR_INCLUDE_RE.test(text)) {
      autoRejected.push({
        item: it,
        verdict: 'REJECT_PREFILTER',
        reason: 'Непрофильная тематика (отсечено пре-фильтром)'
      });
      return;
    }
    if (!isManualUrl && !TECH_RADAR_INCLUDE_RE.test(text)) {
      autoRejected.push({
        item: it,
        verdict: 'REJECT_PREFILTER',
        reason: 'Нет пересечения с алготрейдингом/крипто-микроструктурой'
      });
      return;
    }
    candidates.push(it);
  });

  const toEvaluate = candidates.slice(0, maxCandidates);
  const historyRowsToAppend = [];

  autoRejected.forEach(function (r) {
    historyRowsToAppend.push([dateStr, r.item.url || r.item.hashKey, r.item.title.slice(0, 240), r.verdict, r.reason]);
  });

  // Шаг 2: строгий LLM-отбор батчами
  const techBaseCompact = techBase.map(function (t) {
    return '- [' + t.id + '] ' + t.category + ' / ' + t.name + ': ' + t.description;
  }).join('\n');

  const approved = [];
  let llmModelUsed = '';
  const llmErrors = [];

  for (let i = 0; i < toEvaluate.length; i += TECH_RADAR_BATCH_SIZE) {
    const batch = toEvaluate.slice(i, i + TECH_RADAR_BATCH_SIZE);
    const prompt = buildTechRadarPrompt_(techBaseCompact, batch);
    const llmRes = callTechRadarLlm_(groqKey, groqModel, geminiKey, geminiModel, prompt);

    if (!llmRes.ok) {
      llmErrors.push(llmRes.error);
      continue;
    }
    llmModelUsed = llmRes.model;

    const parsed = parseTechRadarJson_(llmRes.text);
    const byId = {};
    (parsed.decisions || []).forEach(function (d) {
      byId[Number(d.idx)] = d;
    });

    batch.forEach(function (it, idxInBatch) {
      const dec = byId[idxInBatch + 1];
      if (!dec) {
        historyRowsToAppend.push([dateStr, it.url || it.hashKey, it.title.slice(0, 240), 'REJECT', 'LLM не выделил подтверждённого решения']);
        return;
      }
      const verdict = String(dec.verdict || 'REJECT').toUpperCase() === 'PASS' ? 'PASS' : 'REJECT';
      const reason = String(dec.reason || '').trim() || (verdict === 'PASS' ? 'Подтверждённое решение' : 'Отсеяно фильтром');
      historyRowsToAppend.push([dateStr, it.url || it.hashKey, it.title.slice(0, 240), verdict, reason.slice(0, 400)]);

      if (verdict === 'PASS') {
        approved.push({
          title: String(dec.proposed_name || it.title).trim(),
          source: it.sourceName,
          url: it.url,
          benefit: String(dec.benefit || reason).trim(),
          evidence: String(dec.evidence || '').trim(),
          risks: String(dec.risks || '').trim(),
          antigravity_prompt: String(dec.antigravity_prompt || '').trim()
        });
      }
    });
  }

  if (!dryRun && historyRowsToAppend.length) {
    appendCheckedHistory_(ss, historyRowsToAppend);
  }

  const digest = {
    generated_at: dateStr,
    generated_ts: now.getTime(),
    sheet_url: ss.getUrl(),
    sources_checked: sources.length,
    raw_items: rawItems.length,
    evaluated_by_llm: toEvaluate.length,
    approved: approved,
    model: llmModelUsed,
    source_errors: sourceErrors,
    llm_errors: llmErrors,
    dry_run: dryRun
  };

  if (!dryRun) {
    props.setProperty(TECH_RADAR_DIGEST_PROP, JSON.stringify(digest));
  }

  Logger.log('TechRadar завершён: проверено источников=' + sources.length +
    ', новых материалов=' + rawItems.length +
    ', в LLM=' + toEvaluate.length +
    ', одобрено=' + approved.length +
    ', ошибок источников=' + sourceErrors.length +
    ', ошибок LLM=' + llmErrors.length);
  if (sourceErrors.length) {
    Logger.log('Ошибки источников:\n - ' + sourceErrors.join('\n - '));
  }
  if (llmErrors.length) {
    Logger.log('Ошибки LLM:\n - ' + llmErrors.join('\n - '));
  }
  return digest;
}

/**
 * Тестовый прогон без спама на почту (проверяет 2 источника, до 4 кандидатов).
 */
function testTechRadarDryRun() {
  const res = runDailyTechRadar({ dryRun: true, maxSources: 2, maxCandidates: 4 });
  Logger.log(JSON.stringify(res, null, 2));
  return res;
}

/**
 * Безопасно читает свежий дайджест TechRadar (за последние 36 часов) для вставки в ежедневное письмо.
 * Никогда не бросает исключений наружу.
 */
function getLatestTechRadarDigestSafe_() {
  try {
    const props = PropertiesService.getScriptProperties();
    const raw = props.getProperty(TECH_RADAR_DIGEST_PROP);
    if (!raw) return null;
    const digest = JSON.parse(raw);
    if (!digest || !digest.generated_ts) return null;
    const ageHours = (Date.now() - Number(digest.generated_ts)) / 3600000;
    if (ageHours > 36) return null;
    return digest;
  } catch (e) {
    return null;
  }
}

/**
 * Форматирует блок TechRadar для plain-text версии письма.
 */
function formatTechRadarPlain_(digest) {
  if (!digest) return '';
  const items = digest.approved || [];
  if (!items.length) {
    return '\n\nМониторинг технологий: за сутки ничего реально нового и подтверждённого не найдено.';
  }
  const blocks = items.map(function (it, idx) {
    return [
      (idx + 1) + '. Вот, я нашёл, давай добавим: ' + it.title,
      '   Польза для бота: ' + it.benefit,
      it.evidence ? '   Подтверждающие данные: ' + it.evidence : '',
      it.risks ? '   Риски и ограничения: ' + it.risks : '',
      it.url ? '   Источник (' + it.source + '): ' + it.url : '',
      it.antigravity_prompt ? '   Промпт для Antigravity:\n   ' + it.antigravity_prompt : ''
    ].filter(Boolean).join('\n');
  });
  return '\n\n=== МОНИТОРИНГ ТЕХНОЛОГИЙ (TECH RADAR) ===\n' + blocks.join('\n\n');
}

/**
 * Форматирует блок TechRadar для HTML-версии письма.
 */
function formatTechRadarHtml_(digest) {
  if (!digest) return '';
  const items = digest.approved || [];
  if (!items.length) {
    return (
      '<p style="margin:14px 0 4px;font-size:12px;color:#666;">' +
      'Мониторинг технологий: за сутки ничего реально нового и подтверждённого не найдено.' +
      (digest.sheet_url ? ' · <a href="' + escHtml_(digest.sheet_url) + '" style="color:#0b57d0;">Таблица TechRadar</a>' : '') +
      '</p>'
    );
  }

  const cards = items.map(function (it) {
    return (
      '<div style="margin:12px 0;padding:14px 16px;background:#eef6ff;border:1px solid #93c5fd;border-left:5px solid #1d4ed8;border-radius:8px;">' +
      '<div style="font-size:15px;font-weight:700;color:#1e3a8a;margin-bottom:8px;">Вот, я нашёл, давай добавим: ' + escHtml_(it.title) + '</div>' +
      '<div style="font-size:13px;color:#1f2937;margin-bottom:6px;"><b>Польза для бота:</b> ' + escHtml_(it.benefit) + '</div>' +
      (it.evidence ? '<div style="font-size:13px;color:#1f2937;margin-bottom:6px;"><b>Подтверждающие данные:</b> ' + escHtml_(it.evidence) + '</div>' : '') +
      (it.risks ? '<div style="font-size:13px;color:#7c2d12;margin-bottom:8px;"><b>Риски и ограничения:</b> ' + escHtml_(it.risks) + '</div>' : '') +
      (it.url ? '<div style="font-size:12px;color:#4b5563;margin-bottom:8px;">Источник (' + escHtml_(it.source) + '): <a href="' + escHtml_(it.url) + '" style="color:#0b57d0;">' + escHtml_(it.url) + '</a></div>' : '') +
      (it.antigravity_prompt
        ? '<div style="margin-top:8px;font-size:12px;font-weight:600;color:#1e3a8a;">Готовый промпт для Antigravity (скопируйте и вставьте):</div>' +
          '<pre style="margin:4px 0 0;padding:10px;background:#ffffff;border:1px dashed #60a5fa;border-radius:6px;font-size:12px;white-space:pre-wrap;color:#111;">' +
          escHtml_(it.antigravity_prompt) + '</pre>'
        : '') +
      '</div>'
    );
  }).join('');

  return (
    '<hr style="border:none;border-top:1px solid #e5e7eb;margin:20px 0;">' +
    '<h3 style="margin:0 0 8px;font-size:15px;color:#1e3a8a;">Tech Radar — найденные рабочие технологии</h3>' +
    cards +
    (digest.sheet_url
      ? '<p style="font-size:11px;color:#666;margin-top:6px;">База и история проверок: <a href="' + escHtml_(digest.sheet_url) + '" style="color:#0b57d0;">CryptoBot_TechRadar</a></p>'
      : '')
  );
}

// ======================= ВНУТРЕННИЕ ФУНКЦИИ =======================

function getOrCreateTechRadarSpreadsheet_() {
  const props = PropertiesService.getScriptProperties();
  let sheetId = (props.getProperty(TECH_RADAR_SHEET_ID_PROP) || TECH_RADAR_DEFAULT_SHEET_ID || '').trim();

  if (sheetId) {
    try {
      const existing = SpreadsheetApp.openById(sheetId);
      ensureTechRadarTabs_(existing);
      return existing;
    } catch (e) {
      Logger.log('Не удалось открыть таблицу по ID ' + sheetId + ': ' + e.message);
    }
  }

  const ss = SpreadsheetApp.create(TECH_RADAR_SHEET_NAME);
  ensureTechRadarTabs_(ss);
  props.setProperty(TECH_RADAR_SHEET_ID_PROP, ss.getId());
  return ss;
}

function ensureTechRadarTabs_(ss) {
  let techSheet = ss.getSheetByName('Bot_Tech_Base');
  if (!techSheet) {
    const first = ss.getSheets()[0];
    if (first && first.getLastRow() === 0) {
      first.setName('Bot_Tech_Base');
      techSheet = first;
    } else {
      techSheet = ss.insertSheet('Bot_Tech_Base');
    }
  }
  if (techSheet.getLastRow() === 0) {
    techSheet.appendRow(['ID', 'Категория', 'Технология', 'Файлы/модули бота', 'Краткое описание', 'Дата обновления']);
    techSheet.getRange(1, 1, 1, 6).setFontWeight('bold').setBackground('#e8f0fe');
    techSheet.setFrozenRows(1);
  }

  let srcSheet = ss.getSheetByName('Sources_Config');
  if (!srcSheet) {
    srcSheet = ss.insertSheet('Sources_Config');
  }
  if (srcSheet.getLastRow() === 0) {
    srcSheet.appendRow(['Активен', 'Тип (RSS/API/URL)', 'Название', 'Ссылка/Запрос', 'Комментарий']);
    srcSheet.getRange(1, 1, 1, 5).setFontWeight('bold').setBackground('#e6f4ea');
    srcSheet.setFrozenRows(1);
    srcSheet.getRange(2, 1, SOURCES_CONFIG_SEED.length, 5).setValues(SOURCES_CONFIG_SEED);
  }

  let histSheet = ss.getSheetByName('Checked_History');
  if (!histSheet) {
    histSheet = ss.insertSheet('Checked_History');
  }
  if (histSheet.getLastRow() === 0) {
    histSheet.appendRow(['Дата', 'Хеш/Ссылка', 'Заголовок', 'Вердикт', 'Причина/Краткий вывод']);
    histSheet.getRange(1, 1, 1, 5).setFontWeight('bold').setBackground('#fef7e0');
    histSheet.setFrozenRows(1);
  }
}

/**
 * Синхронизирует канонические строки BOT-* из BOT_TECH_BASE_SEED в лист Bot_Tech_Base,
 * сохраняя любые дополнительные строки, добавленные пользователем вручную.
 */
function syncBotTechBaseSheet_(ss) {
  const sheet = ss.getSheetByName('Bot_Tech_Base');
  if (!sheet) return;
  const lastRow = sheet.getLastRow();
  const existing = lastRow > 1 ? sheet.getRange(2, 1, lastRow - 1, 6).getValues() : [];

  const manualRows = existing.filter(function (row) {
    const id = String(row[0] || '').trim();
    return id && id.indexOf('BOT-') !== 0;
  });

  const merged = BOT_TECH_BASE_SEED.concat(manualRows);
  if (lastRow > 1) {
    sheet.getRange(2, 1, lastRow - 1, 6).clearContent();
  }
  if (merged.length) {
    sheet.getRange(2, 1, merged.length, 6).setValues(merged);
  }
}

function readBotTechBase_(ss) {
  const sheet = ss.getSheetByName('Bot_Tech_Base');
  if (!sheet || sheet.getLastRow() < 2) return [];
  return sheet.getRange(2, 1, sheet.getLastRow() - 1, 6).getValues()
    .filter(function (r) { return String(r[2] || '').trim() !== ''; })
    .map(function (r) {
      return {
        id: String(r[0] || '').trim(),
        category: String(r[1] || '').trim(),
        name: String(r[2] || '').trim(),
        files: String(r[3] || '').trim(),
        description: String(r[4] || '').trim()
      };
    });
}

function readActiveSources_(ss) {
  const sheet = ss.getSheetByName('Sources_Config');
  if (!sheet || sheet.getLastRow() < 2) return [];
  return sheet.getRange(2, 1, sheet.getLastRow() - 1, 5).getValues()
    .filter(function (r) {
      const flag = r[0];
      const active = flag === true || String(flag).toUpperCase() === 'TRUE' || String(flag) === '1' || String(flag).toLowerCase() === 'да';
      return active && String(r[3] || '').trim() !== '';
    })
    .map(function (r) {
      return {
        type: String(r[1] || 'RSS').trim().toUpperCase(),
        name: String(r[2] || 'Unnamed').trim(),
        url: String(r[3] || '').trim(),
        comment: String(r[4] || '').trim()
      };
    });
}

function readCheckedHistorySet_(ss) {
  const sheet = ss.getSheetByName('Checked_History');
  const set = {};
  if (!sheet || sheet.getLastRow() < 2) return set;
  const rows = sheet.getRange(2, 2, sheet.getLastRow() - 1, 1).getValues();
  rows.forEach(function (r) {
    const key = normalizeArticleKey_(r[0]);
    if (key) set[key] = true;
  });
  return set;
}

function appendCheckedHistory_(ss, rows) {
  const sheet = ss.getSheetByName('Checked_History');
  if (!sheet || !rows.length) return;
  const startRow = sheet.getLastRow() + 1;
  sheet.getRange(startRow, 1, rows.length, 5).setValues(rows);
}

function fetchTechRadarSource_(src, now) {
  const resp = UrlFetchApp.fetch(src.url, {
    method: 'get',
    muteHttpExceptions: true,
    followRedirects: true,
    headers: {
      'User-Agent': 'Mozilla/5.0 (compatible; CryptoBotTechRadar/1.0; +https://script.google.com)',
      'Accept': 'application/rss+xml, application/xml, text/xml, application/json, */*'
    }
  });
  const code = resp.getResponseCode();
  if (code < 200 || code >= 300) {
    throw new Error('HTTP ' + code);
  }
  const body = resp.getContentText('UTF-8');

  if (src.type === 'API') {
    return parseApiSource_(src, body, now);
  }
  if (src.type === 'URL') {
    return parseSingleUrlSource_(src, body);
  }
  return parseRssOrAtom_(src, body, now);
}

function parseRssOrAtom_(src, xmlText, now) {
  const isSlowBlog = src.url.indexOf('arxiv.org') === -1;
  const cutoffMs = now.getTime() - (isSlowBlog ? TECH_RADAR_LOOKBACK_HOURS_SLOW : TECH_RADAR_LOOKBACK_HOURS_RSS) * 3600000;
  const items = [];

  try {
    const doc = XmlService.parse(xmlText);
    const root = doc.getRootElement();
    const rootName = root.getName().toLowerCase();
    const ns = root.getNamespace();

    if (rootName === 'feed') {
      const entries = root.getChildren('entry', ns);
      entries.slice(0, 25).forEach(function (entry) {
        const title = cleanText_(getChildTextAnyNs_(entry, ['title']));
        const summary = cleanText_(getChildTextAnyNs_(entry, ['summary', 'content'])).slice(0, 500);
        const pubStr = getChildTextAnyNs_(entry, ['updated', 'published']);
        const linkEl = entry.getChild('link', ns);
        const url = linkEl && linkEl.getAttribute('href') ? linkEl.getAttribute('href').getValue() : '';
        if (!title) return;
        if (pubStr && !isFreshDate_(pubStr, cutoffMs)) return;
        items.push({ sourceName: src.name, sourceType: src.type, title: title, url: url, summary: summary });
      });
    } else {
      const channel = root.getChild('channel', ns) || root;
      let nodes = channel.getChildren('item', ns);
      if (!nodes.length) nodes = root.getChildren('item', ns);
      nodes.slice(0, 30).forEach(function (node) {
        const title = cleanText_(getChildTextAnyNs_(node, ['title']));
        const url = cleanText_(getChildTextAnyNs_(node, ['link', 'guid']));
        const summary = cleanText_(getChildTextAnyNs_(node, ['description', 'encoded'])).slice(0, 500);
        const pubStr = getChildTextAnyNs_(node, ['pubDate', 'date']);
        if (!title) return;
        if (pubStr && !isFreshDate_(pubStr, cutoffMs)) return;
        items.push({ sourceName: src.name, sourceType: src.type, title: title, url: url, summary: summary });
      });
    }
    return items;
  } catch (xmlErr) {
    // Fallback-парсер на случай строгих ошибок XmlService в WordPress/Substack RSS
    const itemMatches = String(xmlText || '').match(/<item\b[\s\S]*?<\/item>/gi) || [];
    if (!itemMatches.length) {
      throw xmlErr;
    }
    itemMatches.slice(0, 30).forEach(function (block) {
      const title = cleanText_(extractTag_(block, 'title'));
      const url = cleanText_(extractTag_(block, 'link') || extractTag_(block, 'guid'));
      const summary = cleanText_(extractTag_(block, 'description')).slice(0, 500);
      const pubStr = cleanText_(extractTag_(block, 'pubDate') || extractTag_(block, 'dc:date'));
      if (!title) return;
      if (pubStr && !isFreshDate_(pubStr, cutoffMs)) return;
      items.push({ sourceName: src.name, sourceType: src.type, title: title, url: url, summary: summary });
    });
    return items;
  }
}

function extractTag_(xmlBlock, tag) {
  const re = new RegExp('<' + tag + '[^>]*>([\\s\\S]*?)<\\/' + tag + '>', 'i');
  const m = String(xmlBlock || '').match(re);
  if (!m) return '';
  return m[1].replace(/^<!\[CDATA\[/, '').replace(/\]\]>$/, '').trim();
}

function parseApiSource_(src, body, now) {
  const data = JSON.parse(body);
  // PyPI JSON API (например https://pypi.org/pypi/ccxt/json)
  if (data && data.info && data.info.name && data.info.version) {
    const version = String(data.info.version);
    const files = (data.releases && data.releases[version]) || [];
    const uploadStr = files.length ? (files[0].upload_time_iso_8601 || files[0].upload_time) : '';
    const cutoffMs = now.getTime() - TECH_RADAR_LOOKBACK_HOURS_SLOW * 3600000;
    if (uploadStr && !isFreshDate_(uploadStr, cutoffMs)) return [];
    return [{
      sourceName: src.name,
      sourceType: src.type,
      title: data.info.name + ' v' + version + ' release',
      url: data.info.release_url || src.url + '#' + version,
      summary: cleanText_(data.info.summary || '') + ' ' + cleanText_(String(data.info.description || '').slice(0, 350))
    }];
  }
  return [];
}

function parseSingleUrlSource_(src, html) {
  const titleMatch = html.match(/<title[^>]*>([\s\S]*?)<\/title>/i);
  const title = cleanText_(titleMatch ? titleMatch[1] : src.name);
  const stripped = cleanText_(html.replace(/<script[\s\S]*?<\/script>/gi, ' ').replace(/<style[\s\S]*?<\/style>/gi, ' ').replace(/<[^>]+>/g, ' '));
  return [{
    sourceName: src.name,
    sourceType: src.type,
    title: title || src.name,
    url: src.url,
    summary: stripped.slice(0, 600)
  }];
}

function buildTechRadarPrompt_(techBaseCompact, candidates) {
  const listText = candidates.map(function (c, i) {
    return (
      '[' + (i + 1) + '] ' + c.title + '\n' +
      'Источник: ' + c.sourceName + '\n' +
      'URL: ' + c.url + '\n' +
      'Описание: ' + (c.summary || '(нет описания)')
    );
  }).join('\n\n');

  return [
    'Ты — строгий руководитель количественных исследований (Head of Quant Research) для крипто paper-trading бота (1h таймфрейм, топ-12 USDT-пар, спот+перпы, лимит RAM 512 МБ).',
    'Твоя задача — ЖЁСТКИЙ АНТИ-ШУМОВОЙ ОТБОР. Пропускай ТОЛЬКО действительно сильные, воспроизводимые, математически и эмпирически подтверждённые технологии, которых ЕЩЁ НЕТ в боте.',
    '',
    '=== ЧТО УЖЕ РЕАЛИЗОВАНО В БОТЕ (СТРОГО ОТСЕКАТЬ ДУБЛИ И ВАРИАЦИИ) ===',
    techBaseCompact,
    '',
    '=== ЖЁСТКИЕ КРИТЕРИИ ОТСЕВА (REJECT) ===',
    '1. Всё, что уже есть в списке выше (или тривиальный тюнинг уже существующих индикаторов).',
    '2. Хайп, «секретные индикаторы», маркетинг, общие рассуждения без конкретной методологии.',
    '3. Статьи без воспроизводимого алгоритма, без цифр/тестов или без учёта комиссий/проскальзывания/рисков.',
    '4. Слишком тяжёлые решения (требуют GPU, HFT-тикеров <100ms, платных институциональных данных).',
    '5. Релизы библиотек без критически важных новых торговых возможностей (мелкие багфиксы -> REJECT).',
    'В 90-95% дней ВСЕ кандидаты должны получать REJECT — это нормально и желательно.',
    '',
    '=== КАНДИДАТЫ ДЛЯ ПРОВЕРКИ ===',
    listText,
    '',
    'Верни СТРОГО валидный JSON без пояснений вокруг:',
    '{',
    '  "decisions": [',
    '    {',
    '      "idx": 1,',
    '      "verdict": "REJECT" | "PASS",',
    '      "reason": "краткая причина на русском (1 предложение)",',
    '      "proposed_name": "короткое понятное название (только если PASS)",',
    '      "benefit": "простое человеческое объяснение пользы для бота без трейдерских лекций (только если PASS)",',
    '      "evidence": "конкретные цифры/методология/тесты из материала (только если PASS)",',
    '      "risks": "ключевые риски и ограничения при внедрении (только если PASS)",',
    '      "antigravity_prompt": "короткий готовый промпт на русском для вставки в Antigravity: что именно добавить в crypto-bot, с флагом в features и тестами (только если PASS)"',
    '    }',
    '  ]',
    '}'
  ].join('\n');
}

function callTechRadarLlm_(groqKey, groqModel, geminiKey, geminiModel, prompt) {
  const errors = [];
  if (groqKey) {
    const gRes = callGroqWithFallback_(groqKey, groqModel, prompt);
    if (gRes.ok) return gRes;
    errors.push('[Groq] ' + gRes.error);
  }
  if (geminiKey) {
    const mRes = callGeminiWithFallback_(geminiKey, geminiModel, prompt);
    if (mRes.ok) return mRes;
    errors.push('[Gemini] ' + mRes.error);
  }
  return { ok: false, error: errors.join('\n') || 'Нет доступных LLM' };
}

function parseTechRadarJson_(text) {
  const cleaned = String(text || '').replace(/```json\s*/gi, '').replace(/```/g, '').trim();
  const match = cleaned.match(/\{[\s\S]*\}/);
  if (!match) return { decisions: [] };
  try {
    return JSON.parse(match[0]);
  } catch (e) {
    return { decisions: [] };
  }
}

function ensureTechRadarTrigger_() {
  const triggers = ScriptApp.getProjectTriggers();
  triggers.forEach(function (t) {
    if (t.getHandlerFunction() === 'runDailyTechRadar') {
      ScriptApp.deleteTrigger(t);
    }
  });
  ScriptApp.newTrigger('runDailyTechRadar')
    .timeBased()
    .everyDays(1)
    .atHour(5) // Окно 05:00–06:00 (до основного отчёта в 06:00–07:00)
    .create();
}

function getChildTextAnyNs_(el, names) {
  const children = el.getChildren();
  for (let i = 0; i < names.length; i++) {
    const target = names[i].toLowerCase();
    for (let j = 0; j < children.length; j++) {
      if (children[j].getName().toLowerCase() === target) {
        return children[j].getText() || '';
      }
    }
  }
  return '';
}

function isFreshDate_(dateStr, cutoffMs) {
  const ts = Date.parse(dateStr);
  if (isNaN(ts)) return true;
  return ts >= cutoffMs;
}

function cleanText_(s) {
  return String(s || '')
    .replace(/<[^>]+>/g, ' ')
    .replace(/&nbsp;/gi, ' ')
    .replace(/&amp;/gi, '&')
    .replace(/&lt;/gi, '<')
    .replace(/&gt;/gi, '>')
    .replace(/&quot;/gi, '"')
    .replace(/\s+/g, ' ')
    .trim();
}

function normalizeArticleKey_(s) {
  const raw = String(s || '').trim().toLowerCase().replace(/\/+$/, '');
  if (!raw) return '';
  return raw.slice(0, 300);
}
