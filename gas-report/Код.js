/**
 * Ежедневный ИИ-аудит Crypto Bot с отправкой на Gmail.
 * Каскад LLM: Groq (основной, с автоподбором моделей) -> Gemini (резервный).
 *
 * Свойства скрипта (Настройки проекта -> Свойства скрипта):
 *   BOT_URL            - https://insider-trader.onrender.com (по умолчанию)
 *   BOT_TOKEN          - REPORT_API_TOKEN или ADMIN_PASSWORD
 *   GROQ_API_KEY       - основной ключ Groq (gsk_...)
 *   GEMINI_API_KEY     - резервный ключ Gemini (AIza...)
 *   RECIPIENT_EMAIL    - (опционально) email получателя
 *   PRIMARY_ACCOUNT_ID - (опционально) основной счёт отчёта (по умолчанию copytrading_live)
 *   GROQ_MODEL         - (опционально) фиксированная модель Groq
 *   GEMINI_MODEL       - (опционально) фиксированная модель Gemini
 */

const DEFAULT_PRIMARY_ACCOUNT_ID = 'copytrading_live';
const OUTPERFORM_EPS_PCT = 0.005;
const LAST_REPORT_SNAPSHOT_PROP = 'LAST_REPORT_SNAPSHOT_JSON';
const DAILY_WINDOW_HOURS = 24;

function sendDailyBotReport() {
  const props = PropertiesService.getScriptProperties();
  const baseUrl = (props.getProperty('BOT_URL') || 'https://insider-trader.onrender.com').replace(/\/+$/, '');
  const botToken = (props.getProperty('BOT_TOKEN') || '').trim();
  const groqKey = (props.getProperty('GROQ_API_KEY') || '').trim();
  const geminiKey = (props.getProperty('GEMINI_API_KEY') || '').trim();
  const groqModel = (props.getProperty('GROQ_MODEL') || '').trim();
  const geminiModel = (props.getProperty('GEMINI_MODEL') || '').trim();
  const recipient = (props.getProperty('RECIPIENT_EMAIL') || Session.getEffectiveUser().getEmail() || '').trim();
  const primaryAccountId = (props.getProperty('PRIMARY_ACCOUNT_ID') || DEFAULT_PRIMARY_ACCOUNT_ID).trim() || DEFAULT_PRIMARY_ACCOUNT_ID;

  if (!botToken) {
    throw new Error('Задайте свойство скрипта BOT_TOKEN (REPORT_API_TOKEN или ADMIN_PASSWORD).');
  }
  if (!groqKey && !geminiKey) {
    throw new Error('Задайте хотя бы один ключ: GROQ_API_KEY или GEMINI_API_KEY.');
  }
  if (!recipient) {
    throw new Error('Задайте свойство скрипта RECIPIENT_EMAIL (ваш Gmail).');
  }

  const tz = Session.getScriptTimeZone();
  const now = new Date();
  const nowMs = now.getTime();
  const nowStr = Utilities.formatDate(now, tz, 'yyyy-MM-dd HH:mm');
  const fileStamp = Utilities.formatDate(now, tz, 'yyyyMMdd_HHmm');

  // 1. Будим Render на случай холодного старта
  try {
    UrlFetchApp.fetch(baseUrl + '/health', { muteHttpExceptions: true });
  } catch (e) {}

  // 2. Забираем полный JSON-отчёт по основному счёту (copytrading_live) с Render
  const reportUrl = baseUrl + '/api/agent/report?account=' + encodeURIComponent(primaryAccountId);
  const botResp = UrlFetchApp.fetch(reportUrl, {
    method: 'get',
    headers: {
      'Authorization': 'Bearer ' + botToken,
      'Accept': 'application/json'
    },
    muteHttpExceptions: true
  });

  const botCode = botResp.getResponseCode();
  const botRaw = botResp.getContentText('UTF-8');

  if (botCode !== 200) {
    MailApp.sendEmail(
      recipient,
      '[CryptoBot] ОШИБКА получения отчёта (HTTP ' + botCode + ') — ' + nowStr,
      'Не удалось получить отчёт с ' + reportUrl + '\n' +
      'HTTP статус: ' + botCode + '\n\nОтвет сервера:\n' + botRaw.slice(0, 2000)
    );
    return;
  }

  const data = safeParseJson_(botRaw);
  const st = data.status || {};
  const md = data.report_markdown || '(пустой отчёт)';
  const actualAccountId = String(data.account_id || st.account_id || primaryAccountId);
  const leaderboard = (data.leaderboard && data.leaderboard.length) ? data.leaderboard : (st.accounts || []);
  const arenaInfo = evaluateArenaLeader_(leaderboard, actualAccountId, st);

  // 3. Собираем суточную дельту (24ч) и глобальные сводки
  const prevSnapshot = loadPrevReportSnapshot_(props);
  const dailyDelta = resolveDailyDelta_(data, st, arenaInfo, prevSnapshot, nowMs);
  const dailyContext = buildDailyContext_(dailyDelta, tz);
  const statusLines = buildStatusLines_(data, st, nowStr, arenaInfo);
  const analyticsContext = buildAnalyticsContext_(data, st, arenaInfo);

  // 4. Каскад LLM: Groq (основной) -> Gemini (резерв)
  let aiResult = { ok: false, error: '' };
  const allErrors = [];
  let groqFailureReason = '';

  if (groqKey) {
    const groqPrompt = buildPrompt_(statusLines, dailyContext, analyticsContext, md, 9000, arenaInfo, st, dailyDelta);
    const groqRes = callGroqWithFallback_(groqKey, groqModel, groqPrompt);
    if (groqRes.ok) {
      aiResult = groqRes;
    } else {
      groqFailureReason = groqRes.error;
      allErrors.push('[Groq]\n' + groqRes.error);
    }
  }

  if (!aiResult.ok && geminiKey) {
    const gemPrompt = buildPrompt_(statusLines, dailyContext, analyticsContext, md, 28000, arenaInfo, st, dailyDelta);
    const gemRes = callGeminiWithFallback_(geminiKey, geminiModel, gemPrompt);
    if (gemRes.ok) {
      aiResult = gemRes;
      if (groqKey) {
        aiResult.fallbackNote = 'сработал резерв после сбоя Groq';
        aiResult.groqFailureReason = groqFailureReason;
      }
    } else {
      allErrors.push('[Gemini]\n' + gemRes.error);
    }
  }

  if (!aiResult.ok) {
    aiResult.error = allErrors.join('\n\n') || 'Нет доступных LLM-провайдеров.';
  }

  const aiSections = aiResult.ok
    ? splitAiAuditSections_(aiResult.text)
    : { dailyText: '', globalText: '', splitOk: false };

  // 5. Подхватываем готовый дайджест TechRadar (если утренний триггер уже отработал)
  const techRadarDigest = (typeof getLatestTechRadarDigestSafe_ === 'function')
    ? getLatestTechRadarDigestSafe_()
    : null;
  const techRadarPlain = (typeof formatTechRadarPlain_ === 'function')
    ? formatTechRadarPlain_(techRadarDigest)
    : '';
  const techRadarHtml = (typeof formatTechRadarHtml_ === 'function')
    ? formatTechRadarHtml_(techRadarDigest)
    : '';

  // 6. Формируем и отправляем письмо в Gmail (Часть 1: за 24ч, Часть 2: глобальный отчёт)
  const alertTag = st.halted ? ' [РИСК-СТОП]' : (st.paused ? ' [ПАУЗА]' : '');
  const leaderTag = arenaInfo.hasBetterAccount
    ? ' [ЛУЧШЕ ' + actualAccountId + ': ' + arenaInfo.topChallenger.id + ' ' + fmtSignedPct_(arenaInfo.topChallenger.return_pct) + ']'
    : '';
  const radarTag = (techRadarDigest && techRadarDigest.approved && techRadarDigest.approved.length)
    ? ' [+TechRadar: ' + techRadarDigest.approved.length + ']'
    : '';
  const primaryRetStr = fmtSignedPct_(arenaInfo.primaryReturnPct);
  const dp = dailyDelta.primary || {};
  const dailyRetTag = dp.delta_return_pct != null
    ? fmtSignedPct_(dp.delta_return_pct)
    : fmtSignedNum_(dp.realized_pnl_24h) + '$';
  const dailyTradesTag = (dp.closed_trades_24h || 0) + ' сд.';
  const subject = '[CryptoBot AI]' + alertTag + leaderTag + radarTag + ' ' + actualAccountId +
    ' | 24ч: ' + dailyRetTag + ' (' + dailyTradesTag + ') | Всего: ' + primaryRetStr +
    ' | ' + nowStr + ' | Eq: ' + fmtNum_(st.equity);
  const modelLabel = aiResult.ok
    ? aiResult.model + (aiResult.fallbackNote ? ' (' + aiResult.fallbackNote + ')' : '')
    : 'нет';

  const leaderAlertPlain = buildLeaderAlertPlain_(arenaInfo);
  const dailySectionPlain = buildDailySectionPlain_(dailyDelta, aiResult, aiSections, tz);
  const arenaTablePlain = buildArenaTablePlain_(arenaInfo);
  const globalAiPlain = aiResult.ok
    ? '\n\n=== ГЛОБАЛЬНЫЙ ИИ-АУДИТ ОСНОВНОГО СЧЁТА ' + actualAccountId + ' (' + modelLabel + ') ===\n\n' + (aiSections.globalText || aiResult.text)
    : '\n\n=== ВНИМАНИЕ: ВСЕ ИИ-ПРОВАЙДЕРЫ НЕДОСТУПНЫ ===\n' + aiResult.error;

  const plainBody = [
    leaderAlertPlain,
    dailySectionPlain,
    '\n\n================================================================\n' +
    'ЧАСТЬ 2. ГЛОБАЛЬНЫЙ ОТЧЁТ (ЗА ВЕСЬ ПЕРИОД)\n' +
    '================================================================\n',
    arenaTablePlain,
    globalAiPlain,
    '\n\n=== ПОЛНЫЙ СТАТУС ЗА ВЕСЬ ПЕРИОД (' + actualAccountId + ') ===\n' + statusLines,
    techRadarPlain,
    '\n\nПолный Markdown-отчёт по счёту ' + actualAccountId + ' прикреплён во вложении (report_' + actualAccountId + '_' + fileStamp + '.md).'
  ].filter(Boolean).join('');

  const htmlBody = buildHtmlEmail_(
    aiResult,
    aiSections,
    modelLabel,
    statusLines,
    nowStr,
    baseUrl,
    techRadarHtml,
    arenaInfo,
    st,
    data,
    dailyDelta,
    tz
  );
  const mdAttachment = Utilities.newBlob(md, 'text/markdown; charset=utf-8', 'report_' + actualAccountId + '_' + fileStamp + '.md');

  MailApp.sendEmail({
    to: recipient,
    subject: subject,
    body: plainBody,
    htmlBody: htmlBody,
    attachments: [mdAttachment]
  });

  // 7. Сохраняем компактный снапшот для отслеживания смен состояний и fallback-дельты
  saveReportSnapshot_(props, data, st, arenaInfo, nowMs);
}

// Алиас для обратной совместимости с ранее созданными триггерами
function sendDailyGeminiBotReport() {
  return sendDailyBotReport();
}

function evaluateArenaLeader_(leaderboard, primaryId, st) {
  const sorted = (leaderboard || []).slice().sort(function (a, b) {
    const diff = (Number(b.return_pct) || 0) - (Number(a.return_pct) || 0);
    if (diff !== 0) return diff;
    return String(a.id || '').localeCompare(String(b.id || ''));
  });

  let primaryRow = null;
  let primaryRank = 0;
  for (let i = 0; i < sorted.length; i++) {
    if (sorted[i].id === primaryId) {
      primaryRow = sorted[i];
      primaryRank = i + 1;
      break;
    }
  }

  const initCap = Number(st.initial_capital) || 10000;
  const eq = Number(st.equity != null ? st.equity : initCap);
  const fallbackRet = initCap > 0 ? ((eq / initCap) - 1) * 100 : 0;

  if (!primaryRow) {
    const aa = st.active_account || {};
    primaryRow = {
      id: primaryId,
      name: aa.name || primaryId,
      enabled: aa.enabled !== false,
      weight_mode: aa.weight_mode || 'fixed',
      equity: eq,
      return_pct: fallbackRet,
      realized_pnl: Number(st.realized_pnl) || 0,
      n_trades: Number(st.n_trades) || 0,
      win_rate: 0,
      profit_factor: null,
      max_drawdown_pct: Number(st.drawdown_pct) || 0,
      open_positions: (st.open_positions || []).length
    };
  }

  const primaryReturnPct = Number(primaryRow.return_pct) || 0;
  const primaryEquity = Number(primaryRow.equity) || eq;

  const outperformers = sorted.filter(function (a) {
    return a.id !== primaryId &&
      a.enabled !== false &&
      (Number(a.return_pct) || 0) > (primaryReturnPct + OUTPERFORM_EPS_PCT);
  }).map(function (a) {
    const ret = Number(a.return_pct) || 0;
    const eqVal = Number(a.equity) || 0;
    const trades = Number(a.n_trades) || 0;
    const openPos = Number(a.open_positions) || 0;
    return Object.assign({}, a, {
      delta_pct: ret - primaryReturnPct,
      delta_equity: eqVal - primaryEquity,
      has_activity: trades > 0 || openPos > 0
    });
  });

  return {
    sorted: sorted,
    primaryId: primaryId,
    primaryRow: primaryRow,
    primaryName: primaryRow.name || primaryId,
    primaryReturnPct: primaryReturnPct,
    primaryEquity: primaryEquity,
    primaryRank: primaryRank || 1,
    totalAccounts: sorted.length || 1,
    outperformers: outperformers,
    topChallenger: outperformers.length ? outperformers[0] : null,
    hasBetterAccount: outperformers.length > 0
  };
}

function buildStatusLines_(data, st, nowStr, arenaInfo) {
  const closedCount = st.n_trades != null
    ? st.n_trades
    : (st.stats && st.stats.closed != null ? st.stats.closed : '-');

  const tasksSummary = st.tasks
    ? Object.keys(st.tasks).map(function (k) {
        const t = st.tasks[k] || {};
        return k + ':' + (t.running ? 'ok' : 'stopped') + (t.restarts ? '(restarts=' + t.restarts + ')' : '');
      }).join(', ')
    : '-';

  const rep = data.report || {};
  const rankLine = arenaInfo
    ? (arenaInfo.primaryRank + ' из ' + arenaInfo.totalAccounts +
        (arenaInfo.hasBetterAccount
          ? ' (ОБОГНАЛ: ' + arenaInfo.topChallenger.id + ' ' + fmtSignedPct_(arenaInfo.topChallenger.return_pct) + ')'
          : ' (лидер Арены)'))
    : '-';

  return [
    'Время: ' + nowStr,
    'Основной счёт: ' + (arenaInfo ? arenaInfo.primaryId + ' — ' + arenaInfo.primaryName : (st.account_id || '-')),
    'Место в Арене: ' + rankLine,
    'Версия бота: ' + (data.version || st.version || '-'),
    'Период (дней): ' + fmtNum_(rep.days) + ' | Доходность (%): ' + fmtSignedPct_(rep.return_pct),
    'Вердикт статистики: ' + (rep.verdict || '-'),
    'Биржа / Режим рынка: ' + (st.exchange || '-') + ' / ' + (st.regime || '-'),
    'Капитал (USDT): ' + fmtNum_(st.equity) + ' (старт: ' + fmtNum_(st.initial_capital) + ')',
    'Реализованный Net PnL (USDT): ' + fmtNum_(st.realized_pnl),
    'Gross PnL до комиссий (USDT): ' + fmtNum_(st.gross_pnl_before_fees),
    'Комиссии (USDT): ' + fmtNum_(st.fees_total) + ' | Фандинг (USDT): ' + fmtNum_(st.funding_total),
    'Просадка (%): ' + fmtNum_(st.drawdown_pct),
    'Открытых позиций: ' + ((st.open_positions || []).length) + ' | Закрытых сделок: ' + closedCount,
    'Статус: ' + (st.halted ? ('РИСК-СТОП (' + (st.halt_reason || '-') + ')') : (st.paused ? 'ПАУЗА' : (st.phase || 'работает'))),
    'Volatility Targeting: ' + (st.vol_targeting ? JSON.stringify(st.vol_targeting) : '-'),
    'ИИ-каскад бота: ' + (st.ai ? JSON.stringify(st.ai) : '-'),
    'ML Meta-Labeler: ' + (st.ml ? JSON.stringify(st.ml) : '-'),
    'S3-бэкап: ' + (st.s3 ? JSON.stringify(st.s3) : '-'),
    'Фоновые задачи: ' + tasksSummary,
    'Флаги технологий (features): ' + (st.features ? JSON.stringify(st.features) : '-')
  ].join('\n');
}

function buildAnalyticsContext_(data, st, arenaInfo) {
  const sections = [];
  const repStats = (data.report && data.report.strategy_stats) || {};
  const strategies = st.strategies || [];
  const openPos = st.open_positions || [];
  const trades = data.recent_trades_50 || [];
  const rejected = st.recent_rejected || [];
  const sources = data.source_ranking || [];
  const primaryId = arenaInfo ? arenaInfo.primaryId : (st.account_id || DEFAULT_PRIMARY_ACCOUNT_ID);
  const isCopyPrimary = primaryId === 'copytrading_live';

  // 0. Краткий статус лидерства в Арене (таблица остальных счетов рендерится в письме отдельно)
  if (arenaInfo && arenaInfo.sorted && arenaInfo.sorted.length > 1) {
    if (arenaInfo.hasBetterAccount) {
      const chLines = arenaInfo.outperformers.map(function (a) {
        return '- ' + a.id + ' (' + a.name + '): ' + fmtSignedPct_(a.return_pct) +
          ' (опережает ' + primaryId + ' на +' + fmtNum_(a.delta_pct) + ' п.п. / ' +
          (a.delta_equity >= 0 ? '+' : '') + fmtNum_(a.delta_equity) + ' USDT; сделок=' + (a.n_trades || 0) +
          ', открытых=' + (a.open_positions || 0) + (a.has_activity ? '' : ', пока без сделок') + ')';
      });
      sections.push(
        '=== СТАТУС ЛИДЕРСТВА В АРЕНЕ ===\n' +
        'ВНИМАНИЕ: основной счёт ' + primaryId + ' (' + fmtSignedPct_(arenaInfo.primaryReturnPct) + ') ОБОГНАЛИ:\n' +
        chLines.join('\n')
      );
    } else {
      sections.push(
        '=== СТАТУС ЛИДЕРСТВА В АРЕНЕ ===\n' +
        'Основной счёт ' + primaryId + ' (' + fmtSignedPct_(arenaInfo.primaryReturnPct) + ') занимает 1-е место из ' +
        arenaInfo.totalAccounts + ' счетов (никто из остальных счетов его не обогнал).'
      );
    }
  }

  // 1. Стратегии и статистика (для copytrading_live показываем только активные/торговавшие, без нулевых 1h-стратегий)
  const relevantStrategyIds = {};
  Object.keys(repStats).forEach(function (sid) { relevantStrategyIds[sid] = true; });
  strategies.forEach(function (s) {
    const w = Number(s.weight) || 0;
    const p = Number(s.pnl) || 0;
    if (!isCopyPrimary || w > 0 || p !== 0 || relevantStrategyIds[s.id]) {
      relevantStrategyIds[s.id] = true;
    }
  });
  const stratMap = {};
  strategies.forEach(function (s) { stratMap[s.id] = s; });
  const stratIds = Object.keys(relevantStrategyIds);
  if (stratIds.length) {
    const lines = stratIds.map(function (sid) {
      const s = stratMap[sid] || {};
      const m = repStats[sid] || {};
      const parts = [sid];
      if (s.weight != null) parts.push('weight=' + fmtNum_((Number(s.weight) || 0) * 100) + '%');
      if (s.pnl != null) parts.push('live_pnl=' + fmtNum_(s.pnl));
      const closedN = m.n != null ? m.n : (m.trades != null ? m.trades : m.n_trades);
      const closedTotal = m.total != null ? m.total : m.pnl;
      if (closedN != null) parts.push('closed=' + closedN);
      if (m.win_rate != null) parts.push('win%=' + fmtNum_(m.win_rate));
      if (closedTotal != null) parts.push('closed_pnl=' + fmtNum_(closedTotal));
      if (m.expectancy != null) parts.push('exp=' + fmtNum_(m.expectancy));
      if (m.sharpe != null) parts.push('sharpe=' + fmtNum_(m.sharpe));
      if (m.sortino != null) parts.push('sortino=' + fmtNum_(m.sortino));
      if (m.profit_factor != null) parts.push('PF=' + fmtNum_(m.profit_factor));
      if (m.mc_percentile != null) parts.push('MC%=' + fmtNum_(m.mc_percentile));
      if (m.ci_lo != null && m.ci_hi != null) parts.push('CI=[' + fmtNum_(m.ci_lo) + ';' + fmtNum_(m.ci_hi) + ']');
      return '- ' + parts.join(' | ');
    });
    sections.push('=== АКТИВНЫЕ СТРАТЕГИИ / СИГНАЛЫ СЧЁТА ' + primaryId + ' ===\n' + lines.join('\n'));
  }

  // 2. Открытые позиции
  if (openPos.length) {
    const posLines = openPos.map(function (p) {
      return '- ' + p.symbol + ' (' + p.instrument + ') ' + p.side +
        ' | strat=' + p.strategy_id +
        ' | entry=' + p.entry_px + ' mark=' + p.mark_px +
        ' | stop=' + p.stop_px + ' take=' + (p.take_px || '-') +
        ' | uPnL=' + fmtNum_(p.upnl);
    });
    sections.push('=== ОТКРЫТЫЕ ПОЗИЦИИ (' + primaryId + ') ===\n' + posLines.join('\n'));
  } else {
    sections.push('=== ОТКРЫТЫЕ ПОЗИЦИИ (' + primaryId + ') ===\nнет');
  }

  // 3. Агрегация последних 50 закрытых сделок (по стратегиям, символам, сторонам, режимам, ИИ, причинам выхода)
  if (trades.length) {
    const byStrat = {};
    const bySymbol = {};
    const bySide = {};
    const byRegime = {};
    const byExit = {};
    const aiAgg = { withAi: { n: 0, wins: 0, pnl: 0 }, noAi: { n: 0, wins: 0, pnl: 0 } };

    trades.forEach(function (t) {
      const sid = t.strategy_id || 'unknown';
      const sym = t.symbol || 'unknown';
      const side = t.side || 'unknown';
      const reg = t.regime || 'unknown';
      const ex = t.exit_reason || 'unknown';
      const pnl = Number(t.pnl) || 0;
      const fees = Number(t.fees) || 0;
      const mae = Number(t.mae_pct) || 0;
      const mfe = Number(t.mfe_pct) || 0;
      const isWin = pnl > 0 ? 1 : 0;

      if (!byStrat[sid]) byStrat[sid] = { n: 0, wins: 0, pnl: 0, fees: 0, maeSum: 0, mfeSum: 0 };
      byStrat[sid].n++;
      byStrat[sid].wins += isWin;
      byStrat[sid].pnl += pnl;
      byStrat[sid].fees += fees;
      byStrat[sid].maeSum += mae;
      byStrat[sid].mfeSum += mfe;

      if (!bySymbol[sym]) bySymbol[sym] = { n: 0, wins: 0, pnl: 0 };
      bySymbol[sym].n++;
      bySymbol[sym].wins += isWin;
      bySymbol[sym].pnl += pnl;

      if (!bySide[side]) bySide[side] = { n: 0, wins: 0, pnl: 0 };
      bySide[side].n++;
      bySide[side].wins += isWin;
      bySide[side].pnl += pnl;

      if (!byRegime[reg]) byRegime[reg] = { n: 0, wins: 0, pnl: 0 };
      byRegime[reg].n++;
      byRegime[reg].wins += isWin;
      byRegime[reg].pnl += pnl;

      byExit[ex] = (byExit[ex] || 0) + 1;

      const bucket = t.ai_assisted ? aiAgg.withAi : aiAgg.noAi;
      bucket.n++;
      bucket.wins += isWin;
      bucket.pnl += pnl;
    });

    const stratSummary = Object.keys(byStrat).map(function (sid) {
      const b = byStrat[sid];
      return '- ' + sid + ': n=' + b.n +
        ', win=' + Math.round((b.wins / b.n) * 100) + '%' +
        ', pnl=' + fmtNum_(b.pnl) +
        ', fees=' + fmtNum_(b.fees) +
        ', avgMAE=' + fmtNum_(b.maeSum / b.n) + '%' +
        ', avgMFE=' + fmtNum_(b.mfeSum / b.n) + '%';
    }).join('\n');

    const symSummary = Object.keys(bySymbol).sort(function (a, b) {
      return bySymbol[b].pnl - bySymbol[a].pnl;
    }).map(function (sym) {
      const b = bySymbol[sym];
      return sym + '(n=' + b.n + ', win=' + Math.round((b.wins / b.n) * 100) + '%, pnl=' + fmtNum_(b.pnl) + ')';
    }).join(', ');

    const sideSummary = Object.keys(bySide).map(function (side) {
      const b = bySide[side];
      return side + ': n=' + b.n + ', win=' + Math.round((b.wins / b.n) * 100) + '%, pnl=' + fmtNum_(b.pnl);
    }).join(' | ');

    const regSummary = Object.keys(byRegime).map(function (reg) {
      const b = byRegime[reg];
      return '- ' + reg + ': n=' + b.n + ', win=' + Math.round((b.wins / b.n) * 100) + '%, pnl=' + fmtNum_(b.pnl);
    }).join('\n');

    const exitSummary = Object.keys(byExit).map(function (ex) {
      return ex + '=' + byExit[ex];
    }).join(', ');

    const aiLine = 'С ИИ: n=' + aiAgg.withAi.n + ', pnl=' + fmtNum_(aiAgg.withAi.pnl) +
      ' | Без ИИ: n=' + aiAgg.noAi.n + ', pnl=' + fmtNum_(aiAgg.noAi.pnl);

    const recentList = trades.slice(0, 15).map(function (t) {
      return '- ' + t.symbol + ' ' + t.side + ' | ' + t.strategy_id +
        ' | reg=' + (t.regime || '-') + ' | ai=' + (t.ai_assisted ? '1' : '0') +
        ' | pnl=' + fmtNum_(t.pnl) + ' (fee=' + fmtNum_(t.fees) + ')' +
        ' | MAE=' + fmtNum_(t.mae_pct) + '% MFE=' + fmtNum_(t.mfe_pct) + '%' +
        ' | exit=' + (t.exit_reason || '-');
    }).join('\n');

    sections.push(
      '=== СВОДКА ПО ПОСЛЕДНИМ ' + trades.length + ' ЗАКРЫТЫМ СДЕЛКАМ (' + primaryId + ') ===\n' +
      'По стратегиям:\n' + stratSummary + '\n' +
      'По направлениям: ' + sideSummary + '\n' +
      'По монетам: ' + symSummary + '\n' +
      'По режимам рынка:\n' + regSummary + '\n' +
      'Атрибуция ИИ: ' + aiLine + '\n' +
      'Причины выхода: ' + exitSummary + '\n' +
      'Последние сделки (до 15):\n' + recentList
    );
  } else {
    sections.push('=== ЗАКРЫТЫЕ СДЕЛКИ (' + primaryId + ') ===\nзакрытых сделок пока нет');
  }

  // 4. Отклонённые сигналы (проверка фильтров features)
  if (rejected.length) {
    const rejLines = rejected.slice(0, 20).map(function (r) {
      return '- ' + (r.symbol || '-') + ' ' + (r.side || '-') +
        ' | strat=' + (r.strategy_id || '-') +
        ' | reason=' + (r.reasons || '-');
    });
    sections.push('=== ПОСЛЕДНИЕ ОТКЛОНЁННЫЕ СИГНАЛЫ (' + primaryId + ') ===\n' + rejLines.join('\n'));
  }

  // 5. Рейтинг источников (Thompson Sampling + Hyperliquid)
  if (sources.length) {
    const srcLines = sources.map(function (s) {
      return '- ' + s.source_id + ' (' + s.kind + ', on=' + Boolean(s.enabled) + '): ' +
        'hit_rate=' + fmtNum_((Number(s.bayes_hit_rate) || 0) * 100) + '%, samples=' + (s.samples || 0);
    });
    sections.push('=== РЕЙТИНГ ИСТОЧНИКОВ (THOMPSON SAMPLING) ===\n' + srcLines.join('\n'));
  }

  return sections.join('\n\n');
}

function buildPrompt_(statusLines, dailyContext, analyticsContext, md, maxMdChars, arenaInfo, st, dailyDelta) {
  const primaryId = arenaInfo ? arenaInfo.primaryId : DEFAULT_PRIMARY_ACCOUNT_ID;
  const primaryName = arenaInfo ? arenaInfo.primaryName : primaryId;
  const activeDesc = (st && st.active_account && st.active_account.description) ? st.active_account.description : '';
  const isCopyPrimary = primaryId === 'copytrading_live';
  const feats = (st && st.features) || {};
  const metaEnabled = feats.meta_labeling === true;

  const passportLines = isCopyPrimary
    ? [
        '- Основной счёт отчёта: `copytrading_live` (' + primaryName + ').',
        '- Это чистый forward-тест копитрейдинга топ-трейдеров Hyperliquid (`strategy_id=copy_hyperliquid`, источник `hyperliquid_copy`).',
        '- Раз в сутки бот отбирает до 25 активных прибыльных трейдеров (day/week/month/allTime, оборот 5–500x) и раз в минуту опрашивает их позиции; при согласованном новом входе/развороте >= 3 трейдеров за скользящее 4ч окно (без конфликта направлений и без scale_in) сигнал идёт в RiskEngine.',
        '- Вес `flat=100%` (и нули у `vol_squeeze_breakout`, `cross_sectional_momentum`) — это ШТАТНАЯ конфигурация: алго-стратегии намеренно выключены, чтобы тестировать чистый копитрейдинг.',
        '- Флаги `ai_review=false`, `mtf_filter=false`, `indirect_filters=false`, `meso_cycles=false`, `meta_labeling=' + String(metaEnabled) + '` — намеренные настройки; НЕ предлагай их включать без веской причины.',
        '- Активная защита исполнения: RiskEngine, Perp-First, `maker_first` (вход + TP), `trailing_stop` (БУ +1.5 ATR, 50% TP +2.5 ATR, Chandelier), `fee_edge_filter` (>=3x), `obi_filter`, `vol_targeting`, `storm_mode` (±5%/12ч + BTC72 -6% guard), `v2_regime_matrix` (0.5x риск в `macro_stress`), портфельный стоп-кран (-3.5% / 4 стопа за 24ч -> пауза 12ч).'
      ]
    : [
        '- Основной счёт отчёта: `' + primaryId + '` (' + primaryName + ').' + (activeDesc ? ' ' + activeDesc : ''),
        '- Арена v3.2 использует доказанное квант-ядро (`vol_squeeze_breakout` + `cross_sectional_momentum`) и/или копитрейдинг Hyperliquid (`copy_hyperliquid`).',
        '- `meta_labeling=' + String(metaEnabled) + '` (в v3.2.0 отключён по итогам 7-летнего Walk-Forward).'
      ];

  const auditSection3 = isCopyPrimary
    ? [
        '## 3. Аудит сделок и качества исполнения копитрейдинга (за весь период)',
        '- Разбери эффективность `copy_hyperliquid`: распределение по монетам и направлениям (long/short), открытые позиции, причины выхода (stop_loss, take_profit, partial_tp, trailing_stop и др.), соотношение MAE/MFE.',
        '- Кратко оцени подключённые модули исполнения и фильтрации: `maker_first` + `fee_edge_filter` (доля комиссий), `trailing_stop`, `obi_filter`, `vol_targeting`, `storm_mode`, `v2_regime_matrix`, `closed_loop_learning`, рейтинг источника `hyperliquid_copy` и отклонённые сигналы.',
        '- Если сделок < 10, явно отметь, что выборка ранняя и делать жёсткие выводы рано.'
      ]
    : [
        '## 3. Аудит алгоритмов и подключённых технологий (за весь период)',
        '- Сделай компактную таблицу по активным стратегиям основного счёта и кратко оцени качество исполнения (комиссии, MAE/MFE, фильтры, источники).'
      ];

  // Вырезаем из markdown-вложения блок таблицы Арены, чтобы LLM не дублировал его в своём ответе
  const mdClean = String(md || '').replace(/## Сравнение виртуальных счетов \(Арена\)[\s\S]*?(?=\n## |$)/, '').trim();
  const windowDesc = (dailyDelta && dailyDelta.windowLabel) ? dailyDelta.windowLabel : 'за последние 24 часа';

  return [
    'Ты — старший количественный аналитик алгоритмической крипто-торговли (paper trading 24/7).',
    'Проведи предметный, лаконичный аудит ОСНОВНОГО счёта `' + primaryId + '` на русском языке, строго опираясь только на переданные цифры (ничего не выдумывай).',
    '',
    '=== ВАЖНОЕ ПРАВИЛО РАЗДЕЛЕНИЯ И ФОКУСА ===',
    '- Ответ ДОЛЖЕН быть строго разделён на ДВЕ независимые части с точными маркерами-разделителями:',
    '  1) между `=== DAILY_24H_START ===` и `=== DAILY_24H_END ===` — ТОЛЬКО то, что изменилось ' + windowDesc + ' (без повторения всей глобальной истории).',
    '  2) между `=== GLOBAL_AUDIT_START ===` и `=== GLOBAL_AUDIT_END ===` — ТОЛЬКО глобальный аудит за весь период работы счёта `' + primaryId + '`.',
    '- Детально анализируй ТОЛЬКО основной счёт `' + primaryId + '`.',
    '- По остальным виртуальным счетам Арены НЕ рисуй таблицы сравнения счетов (они уже добавлены в письмо отдельно для 24ч и для всего периода).',
    '- Другие счета упомяни кратко (1 строкой), только если кто-то существенно обогнал `' + primaryId + '` за сутки или в общем зачёте.',
    '',
    '=== ПАСПОРТ АРХИТЕКТУРЫ ОСНОВНОГО СЧЁТА ==='
  ].concat(passportLines).concat([
    '',
    '=== СТРОГИЙ ФОРМАТ ОТВЕТА ===',
    '=== DAILY_24H_START ===',
    '### Что изменилось ' + windowDesc + ' (' + primaryId + ')',
    '- 3–6 коротких буллетов: изменение капитала/PnL за сутки, разбор конкретных закрытых и новых открытых сделок за 24ч (если сделок не было — объясни причину по режиму рынка, StormDetector или отклонённым сигналам за 24ч), суточные риск-события/смены режима и ключевое движение по Арене за 24ч.',
    '- Не дублируй здесь общие метрики за весь период.',
    '=== DAILY_24H_END ===',
    '',
    '=== GLOBAL_AUDIT_START ===',
    '## 1. Главный итог за весь период (' + primaryId + ')',
    '- 2–3 предложения: общее состояние счёта `' + primaryId + '` с начала работы, работает ли штатно, есть ли критические алармы. Если какой-то другой счёт обогнал `' + primaryId + '` в общем рейтинге, отметь это здесь одной строкой.',
    '',
    '## 2. Ключевые метрики и качество статистики (за весь период)',
    '- Капитал, Доходность %, Net PnL vs Gross PnL, влияние комиссий и фандинга, просадка, Win%, PF, Sharpe/Sortino/MC (если есть), статистический вердикт.',
    ''
  ]).concat(auditSection3).concat([
    '',
    '## 4. Варианты действий',
    '- Раздели строго на 3 коротких подпункта:',
    '  1. **Что переключить сейчас** — ЖЁСТКОЕ ПРАВИЛО: если период работы < 3 дней ИЛИ всего сделок (закрытых + открытых) < 20, НЕ предлагай отключать/переключать технологии (кроме явной аварии: 0 сделок > 24ч при активном рынке, постоянные ошибки API или риск-стоп). При штатной работе на ранней стадии напиши: "Сейчас ничего не переключать — идёт базовый сбор статистики".',
    '  2. **Что наблюдать / проверить на будущее** (конкретные гипотезы по исполнению, стопам, фильтрам или отбору трейдеров Hyperliquid).',
    '  3. **Что пока НЕ трогать** (намеренно выключенные для чистоты теста модули и штатные механизмы).',
    '=== GLOBAL_AUDIT_END ===',
    '',
    dailyContext,
    '',
    '=== ГЛОБАЛЬНЫЙ СТАТУС ЗА ВЕСЬ ПЕРИОД (' + primaryId + ') ===',
    statusLines,
    '',
    analyticsContext,
    '',
    '=== ИСХОДНЫЙ ОТЧЁТ ОСНОВНОГО СЧЁТА (MARKDOWN) ===',
    mdClean.slice(0, maxMdChars)
  ]).join('\n');
}

function getGroqModels_(apiKey, customModel) {
  const skip = ['whisper', 'guard', 'tts', 'orpheus', 'compound'];
  const preferred = ['llama-3.3-70b', 'gpt-oss-120b', 'qwen', 'gpt-oss-20b', 'llama-3.1-8b'];
  const fallback = ['llama-3.3-70b-versatile', 'llama-3.1-8b-instant'];
  const result = [];
  if (customModel) result.push(customModel);

  try {
    const resp = UrlFetchApp.fetch('https://api.groq.com/openai/v1/models', {
      method: 'get',
      headers: { 'Authorization': 'Bearer ' + apiKey },
      muteHttpExceptions: true
    });
    if (resp.getResponseCode() === 200) {
      const list = (JSON.parse(resp.getContentText('UTF-8')).data || [])
        .filter(function (m) {
          const id = String(m.id || '').toLowerCase();
          return m.active !== false && !skip.some(function (s) { return id.indexOf(s) !== -1; });
        })
        .map(function (m) { return m.id; });

      list.sort(function (a, b) {
        const ia = preferred.findIndex(function (p) { return a.toLowerCase().indexOf(p) !== -1; });
        const ib = preferred.findIndex(function (p) { return b.toLowerCase().indexOf(p) !== -1; });
        return (ia === -1 ? preferred.length : ia) - (ib === -1 ? preferred.length : ib);
      });

      list.slice(0, 4).forEach(function (m) {
        if (result.indexOf(m) === -1) result.push(m);
      });
    }
  } catch (e) {}

  fallback.forEach(function (m) {
    if (result.indexOf(m) === -1) result.push(m);
  });
  return result;
}

function callGroqWithFallback_(apiKey, customModel, prompt) {
  const models = getGroqModels_(apiKey, customModel);
  const errors = [];

  for (let i = 0; i < models.length; i++) {
    const model = models[i];
    try {
      const resp = UrlFetchApp.fetch('https://api.groq.com/openai/v1/chat/completions', {
        method: 'post',
        contentType: 'application/json',
        headers: { 'Authorization': 'Bearer ' + apiKey },
        payload: JSON.stringify({
          model: model,
          temperature: 0.2,
          max_tokens: 4096,
          messages: [
            { role: 'system', content: 'Ты — старший количественный аналитик крипто-бота. Пиши чётко, структурно и честно на русском языке.' },
            { role: 'user', content: prompt }
          ]
        }),
        muteHttpExceptions: true
      });
      const code = resp.getResponseCode();
      const body = resp.getContentText('UTF-8');
      if (code === 200) {
        const json = JSON.parse(body);
        const rawText = (json.choices && json.choices[0] && json.choices[0].message && json.choices[0].message.content) || '';
        const text = rawText.replace(/<think>[\s\S]*?<\/think>/g, '').trim();
        if (text) return { ok: true, model: 'Groq / ' + model, text: text };
        errors.push(model + ': пустой ответ');
      } else {
        errors.push(model + ': HTTP ' + code + ' ' + body.slice(0, 200));
      }
    } catch (e) {
      errors.push(model + ': ' + e.message);
    }
  }
  return { ok: false, error: errors.join('\n') };
}

function callGeminiWithFallback_(apiKey, customModel, prompt) {
  const models = [];
  if (customModel) models.push(customModel);
  ['gemini-flash-latest', 'gemini-2.5-flash', 'gemini-2.5-flash-lite'].forEach(function (m) {
    if (models.indexOf(m) === -1) models.push(m);
  });

  const errors = [];
  for (let i = 0; i < models.length; i++) {
    const model = models[i];
    const url = 'https://generativelanguage.googleapis.com/v1beta/models/' + encodeURIComponent(model) + ':generateContent';
    try {
      const resp = UrlFetchApp.fetch(url, {
        method: 'post',
        contentType: 'application/json',
        headers: { 'x-goog-api-key': apiKey },
        payload: JSON.stringify({
          contents: [{ role: 'user', parts: [{ text: prompt }] }],
          generationConfig: { temperature: 0.2, maxOutputTokens: 4096 }
        }),
        muteHttpExceptions: true
      });
      const code = resp.getResponseCode();
      const body = resp.getContentText('UTF-8');
      if (code === 200) {
        const json = JSON.parse(body);
        const parts = (json.candidates && json.candidates[0] && json.candidates[0].content && json.candidates[0].content.parts) || [];
        const text = parts.map(function (p) { return p.text || ''; }).join('\n').trim();
        if (text) return { ok: true, model: 'Gemini / ' + model, text: text };
        errors.push(model + ': пустой ответ');
      } else {
        errors.push(model + ': HTTP ' + code + ' ' + body.slice(0, 200));
      }
    } catch (e) {
      errors.push(model + ': ' + e.message);
    }
  }
  return { ok: false, error: errors.join('\n') };
}

function safeParseJson_(raw) {
  const sanitized = String(raw || '').replace(
    /"(?:\\.|[^"\\])*"|-?\b(?:Infinity|NaN)\b/g,
    function (match) {
      return match.charAt(0) === '"' ? match : 'null';
    }
  );
  return JSON.parse(sanitized);
}

function fmtNum_(v) {
  if (v === null || v === undefined || v === '') return '-';
  const n = Number(v);
  return isNaN(n) ? String(v) : n.toFixed(2);
}

function fmtNum1_(v) {
  if (v === null || v === undefined || v === '') return '-';
  const n = Number(v);
  return isNaN(n) ? String(v) : n.toFixed(1);
}

function fmtSignedPct_(v) {
  if (v === null || v === undefined || v === '') return '-';
  const n = Number(v);
  if (isNaN(n)) return String(v);
  return (n >= 0 ? '+' : '') + n.toFixed(2) + '%';
}

function fmtSignedNum_(v) {
  if (v === null || v === undefined || v === '') return '-';
  const n = Number(v);
  if (isNaN(n)) return String(v);
  return (n >= 0 ? '+' : '') + n.toFixed(2);
}

function fmtTsShort_(tsSec, tz) {
  const n = Number(tsSec);
  if (!n || isNaN(n)) return '-';
  try {
    return Utilities.formatDate(new Date(n * 1000), tz || Session.getScriptTimeZone(), 'MM-dd HH:mm');
  } catch (e) {
    return '-';
  }
}

function fmtRankDelta_(delta) {
  const n = Number(delta);
  if (!n || isNaN(n)) return '';
  return n > 0 ? ('▲' + n) : ('▼' + Math.abs(n));
}

function loadPrevReportSnapshot_(props) {
  try {
    const raw = (props.getProperty(LAST_REPORT_SNAPSHOT_PROP) || '').trim();
    if (!raw) return null;
    return JSON.parse(raw);
  } catch (e) {
    return null;
  }
}

function saveReportSnapshot_(props, data, st, arenaInfo, nowMs) {
  try {
    const snap = {
      ts: Math.floor((nowMs || Date.now()) / 1000),
      account_id: arenaInfo ? arenaInfo.primaryId : DEFAULT_PRIMARY_ACCOUNT_ID,
      version: String(data.version || st.version || ''),
      regime: String(st.regime || ''),
      v2_regime: String(st.v2_regime || ''),
      macro_1d: String(st.macro_1d || ''),
      storm_active: Boolean(st.storm && st.storm.active),
      pump_active: Boolean(st.storm && st.storm.pump_active),
      halted: Boolean(st.halted),
      paused: Boolean(st.paused),
      primary_rank: arenaInfo ? arenaInfo.primaryRank : 1,
      top_leader_id: (arenaInfo && arenaInfo.sorted && arenaInfo.sorted.length) ? arenaInfo.sorted[0].id : '',
      primary: {
        equity: arenaInfo ? arenaInfo.primaryEquity : (Number(st.equity) || 0),
        return_pct: arenaInfo ? arenaInfo.primaryReturnPct : 0,
        realized_pnl: Number(st.realized_pnl) || 0,
        n_trades: Number(st.n_trades) || 0,
        drawdown_pct: Number(st.drawdown_pct) || 0,
        open_positions: (st.open_positions || []).length
      },
      arena: (arenaInfo && arenaInfo.sorted ? arenaInfo.sorted : []).map(function (a, idx) {
        return {
          id: a.id,
          equity: Number(a.equity) || 0,
          return_pct: Number(a.return_pct) || 0,
          realized_pnl: Number(a.realized_pnl) || 0,
          n_trades: Number(a.n_trades) || 0,
          open_positions: Number(a.open_positions) || 0,
          rank: idx + 1
        };
      })
    };
    props.setProperty(LAST_REPORT_SNAPSHOT_PROP, JSON.stringify(snap));
  } catch (e) {}
}

function computeStateChanges_(data, st, arenaInfo, prevSnapshot, nowSec) {
  const changes = [];
  if (!prevSnapshot || prevSnapshot.account_id !== (arenaInfo ? arenaInfo.primaryId : '')) {
    return changes;
  }
  const curVer = String(data.version || st.version || '');
  if (prevSnapshot.version && curVer && prevSnapshot.version !== curVer) {
    changes.push('Версия бота: ' + prevSnapshot.version + ' → ' + curVer);
  }
  const curReg = [st.v2_regime || st.regime || '', st.macro_1d || ''].filter(Boolean).join(' / ');
  const prevReg = [prevSnapshot.v2_regime || prevSnapshot.regime || '', prevSnapshot.macro_1d || ''].filter(Boolean).join(' / ');
  if (prevReg && curReg && prevReg !== curReg) {
    changes.push('Режим рынка: ' + prevReg + ' → ' + curReg);
  }
  const curStorm = Boolean(st.storm && st.storm.active);
  const curPump = Boolean(st.storm && st.storm.pump_active);
  if (Boolean(prevSnapshot.storm_active) !== curStorm) {
    changes.push('StormDetector (обвал): ' + (curStorm ? 'АКТИВИРОВАН' : 'снят'));
  }
  if (Boolean(prevSnapshot.pump_active) !== curPump) {
    changes.push('StormDetector (памп): ' + (curPump ? 'АКТИВИРОВАН' : 'снят'));
  }
  const curHalt = Boolean(st.halted);
  const curPause = Boolean(st.paused);
  if (Boolean(prevSnapshot.halted) !== curHalt) {
    changes.push('Риск-стоп: ' + (curHalt ? 'ВКЛЮЧЁН (' + (st.halt_reason || '-') + ')' : 'снят'));
  }
  if (Boolean(prevSnapshot.paused) !== curPause) {
    changes.push('Пауза торговли: ' + (curPause ? 'ВКЛЮЧЕНА' : 'снята'));
  }
  if (arenaInfo) {
    const prevRank = Number(prevSnapshot.primary_rank) || 0;
    if (prevRank && arenaInfo.primaryRank && prevRank !== arenaInfo.primaryRank) {
      changes.push('Место ' + arenaInfo.primaryId + ' в Арене: #' + prevRank + ' → #' + arenaInfo.primaryRank);
    }
    const curLeader = arenaInfo.sorted && arenaInfo.sorted.length ? arenaInfo.sorted[0].id : '';
    if (prevSnapshot.top_leader_id && curLeader && prevSnapshot.top_leader_id !== curLeader) {
      changes.push('Смена лидера Арены: ' + prevSnapshot.top_leader_id + ' → ' + curLeader);
    }
  }
  return changes;
}

function resolveDailyDelta_(data, st, arenaInfo, prevSnapshot, nowMs) {
  const nowSec = Math.floor((nowMs || Date.now()) / 1000);
  const primaryId = arenaInfo ? arenaInfo.primaryId : DEFAULT_PRIMARY_ACCOUNT_ID;
  const stateChanges = computeStateChanges_(data, st, arenaInfo, prevSnapshot, nowSec);
  const prevAgeHours = (prevSnapshot && prevSnapshot.ts)
    ? Math.max(0.1, (nowSec - Number(prevSnapshot.ts)) / 3600)
    : null;

  // 1. Предпочтительный источник: точная 24ч дельта с бэкенда (/api/agent/report -> delta_24h)
  if (data && data.delta_24h && data.delta_24h.primary) {
    const bd = data.delta_24h;
    const winH = Number(bd.window_hours) || DAILY_WINDOW_HOURS;
    return {
      source: 'backend_24h',
      sourceLabel: 'SQLite 24ч (бэкенд)',
      windowHours: winH,
      windowLabel: 'за последние ' + winH + ' часа',
      hasBaseline: true,
      primary: bd.primary,
      arena: Array.isArray(bd.arena) ? bd.arena : [],
      stateChanges: stateChanges,
      prevAgeHours: prevAgeHours
    };
  }

  // 2. Fallback (до деплоя бэкенда): фильтрация сделок/событий за 24ч + сравнение с прошлым снапшотом GAS
  const cutoffSec = nowSec - DAILY_WINDOW_HOURS * 3600;
  const allTrades = data.recent_trades_50 || [];
  const closed24h = allTrades.filter(function (t) {
    return Number(t.exit_ts || 0) >= cutoffSec;
  });
  let wins = 0;
  let pnl24h = 0;
  let fees24h = 0;
  let funding24h = 0;
  closed24h.forEach(function (t) {
    const p = Number(t.pnl) || 0;
    if (p > 0) wins++;
    pnl24h += p;
    fees24h += Number(t.fees) || 0;
    funding24h += Number(t.funding) || 0;
  });
  const nClosed = closed24h.length;
  const opened24h = (st.open_positions || []).filter(function (p) {
    return Number(p.entry_ts || 0) >= cutoffSec;
  });
  const rej24h = (st.recent_rejected || []).filter(function (r) {
    return Number(r.ts || 0) >= cutoffSec;
  });
  const rejCounts = {};
  rej24h.forEach(function (r) {
    const raw = String(r.reasons || '');
    raw.split(',').forEach(function (part) {
      const key = part.trim().split(':')[0].trim();
      if (key) rejCounts[key] = (rejCounts[key] || 0) + 1;
    });
  });
  const rejByReason = Object.keys(rejCounts).map(function (k) {
    return { reason: k, count: rejCounts[k] };
  }).sort(function (a, b) { return b.count - a.count; }).slice(0, 10);

  const ev24h = (st.recent_events || []).filter(function (e) {
    return Number(e.ts || 0) >= cutoffSec;
  });

  const hasSnap = Boolean(prevSnapshot && prevSnapshot.primary && prevSnapshot.account_id === primaryId);
  const eqNow = arenaInfo ? arenaInfo.primaryEquity : (Number(st.equity) || 0);
  const retNow = arenaInfo ? arenaInfo.primaryReturnPct : 0;
  const prevEq = hasSnap ? Number(prevSnapshot.primary.equity) : null;
  const prevRet = hasSnap ? Number(prevSnapshot.primary.return_pct) : null;
  const deltaEq = hasSnap ? (eqNow - prevEq) : null;
  const deltaRetPct = (hasSnap && prevEq > 0) ? (((eqNow / prevEq) - 1) * 100) : null;
  const deltaRetPp = hasSnap ? (retNow - prevRet) : null;

  const prevArenaMap = {};
  if (prevSnapshot && Array.isArray(prevSnapshot.arena)) {
    prevSnapshot.arena.forEach(function (a) { prevArenaMap[a.id] = a; });
  }

  const arenaRows = (arenaInfo && arenaInfo.sorted ? arenaInfo.sorted : []).map(function (a, idx) {
    const pa = prevArenaMap[a.id] || null;
    const curEq = Number(a.equity) || 0;
    const curRet = Number(a.return_pct) || 0;
    const pEq = pa ? Number(pa.equity) : null;
    const dEq = pa ? (curEq - pEq) : null;
    const dRet = (pa && pEq > 0) ? (((curEq / pEq) - 1) * 100) : null;
    const dPnl = pa ? ((Number(a.realized_pnl) || 0) - (Number(pa.realized_pnl) || 0)) : (a.id === primaryId ? pnl24h : null);
    const dTrades = pa ? Math.max(0, (Number(a.n_trades) || 0) - (Number(pa.n_trades) || 0)) : (a.id === primaryId ? nClosed : null);
    const rankNow = idx + 1;
    const rankPrev = pa ? (Number(pa.rank) || rankNow) : rankNow;
    return {
      id: a.id,
      name: a.name || a.id,
      enabled: a.enabled !== false,
      equity_prev: pEq,
      equity_now: curEq,
      delta_equity: dEq,
      delta_return_pct: dRet,
      delta_return_pp: pa ? (curRet - (Number(pa.return_pct) || 0)) : null,
      return_pct_now: curRet,
      realized_pnl_24h: dPnl,
      fees_24h: a.id === primaryId ? fees24h : null,
      closed_trades_24h: dTrades,
      wins_24h: a.id === primaryId ? wins : null,
      losses_24h: a.id === primaryId ? (nClosed - wins) : null,
      win_rate_24h: (a.id === primaryId && nClosed > 0) ? ((wins / nClosed) * 100) : null,
      new_open_positions_24h: a.id === primaryId ? opened24h.length : null,
      open_positions: Number(a.open_positions) || 0,
      rank_prev: rankPrev,
      rank_now: rankNow,
      rank_delta: rankPrev - rankNow
    };
  });

  if (hasSnap) {
    arenaRows.sort(function (a, b) {
      const da = a.delta_return_pct == null ? -9999 : a.delta_return_pct;
      const db = b.delta_return_pct == null ? -9999 : b.delta_return_pct;
      if (db !== da) return db - da;
      return String(a.id).localeCompare(String(b.id));
    });
  }

  return {
    source: hasSnap ? 'gas_snapshot' : 'trades_24h_only',
    sourceLabel: hasSnap
      ? ('снапшот GAS (~' + fmtNum1_(prevAgeHours) + 'ч назад)')
      : 'по таймстемпам 24ч (база Арены появится со следующего письма или после деплоя)',
    windowHours: DAILY_WINDOW_HOURS,
    windowLabel: hasSnap && prevAgeHours != null
      ? ('за последние ~' + Math.round(prevAgeHours) + ' ч (с прошлого письма)')
      : 'за последние 24 часа',
    hasBaseline: hasSnap,
    primary: {
      id: primaryId,
      name: arenaInfo ? arenaInfo.primaryName : primaryId,
      equity_prev: prevEq,
      equity_now: eqNow,
      delta_equity: deltaEq,
      delta_return_pct: deltaRetPct,
      delta_return_pp: deltaRetPp,
      return_pct_now: retNow,
      realized_pnl_24h: pnl24h,
      gross_pnl_24h: pnl24h + fees24h + funding24h,
      fees_24h: fees24h,
      funding_24h: funding24h,
      closed_trades_24h: nClosed,
      wins_24h: wins,
      losses_24h: nClosed - wins,
      win_rate_24h: nClosed > 0 ? ((wins / nClosed) * 100) : null,
      new_open_positions_24h: opened24h.length,
      open_positions: (st.open_positions || []).length,
      rank_prev: hasSnap ? (Number(prevSnapshot.primary_rank) || arenaInfo.primaryRank) : (arenaInfo ? arenaInfo.primaryRank : 1),
      rank_now: arenaInfo ? arenaInfo.primaryRank : 1,
      rank_delta: hasSnap ? ((Number(prevSnapshot.primary_rank) || arenaInfo.primaryRank) - arenaInfo.primaryRank) : 0,
      closed_trades: closed24h,
      opened_positions: opened24h,
      rejected_24h_count: rej24h.length,
      rejected_by_reason: rejByReason,
      recent_rejected: rej24h.slice(0, 15),
      risk_events_24h_count: ev24h.length,
      risk_events: ev24h.slice(0, 20)
    },
    arena: arenaRows,
    stateChanges: stateChanges,
    prevAgeHours: prevAgeHours
  };
}

function buildDailyContext_(dailyDelta, tz) {
  const dp = (dailyDelta && dailyDelta.primary) || {};
  const lines = [
    '=== ИЗМЕНЕНИЯ ' + String((dailyDelta && dailyDelta.windowLabel) || 'за последние 24 часа').toUpperCase() +
      ' (' + (dp.id || DEFAULT_PRIMARY_ACCOUNT_ID) + ') ===',
    'Источник расчёта: ' + ((dailyDelta && dailyDelta.sourceLabel) || '-'),
    'Капитал 24ч: ' +
      (dp.equity_prev != null ? (fmtNum_(dp.equity_prev) + ' -> ' + fmtNum_(dp.equity_now) + ' USDT') : (fmtNum_(dp.equity_now) + ' USDT (нет вчерашнего снимка)')) +
      (dp.delta_equity != null ? (' | Δ=' + fmtSignedNum_(dp.delta_equity) + ' USDT (' + fmtSignedPct_(dp.delta_return_pct) + ')') : ''),
    'Закрытых сделок за 24ч: ' + (dp.closed_trades_24h || 0) +
      (dp.closed_trades_24h ? (' (W/L: ' + (dp.wins_24h || 0) + '/' + (dp.losses_24h || 0) + ', Win%=' + fmtNum1_(dp.win_rate_24h) + '%)') : '') +
      ' | Net PnL 24ч: ' + fmtSignedNum_(dp.realized_pnl_24h) + ' USDT | Комиссии 24ч: ' + fmtNum_(dp.fees_24h) + ' USDT',
    'Новых открытых позиций за 24ч: ' + (dp.new_open_positions_24h || 0) + ' (всего открытых сейчас: ' + (dp.open_positions || 0) + ')',
    'Отклонённых сигналов за 24ч: ' + (dp.rejected_24h_count || 0) + ' | Риск-событий за 24ч: ' + (dp.risk_events_24h_count || 0)
  ];

  if (dailyDelta && dailyDelta.stateChanges && dailyDelta.stateChanges.length) {
    lines.push('Изменения состояния с прошлого письма:\n- ' + dailyDelta.stateChanges.join('\n- '));
  }

  const arena24 = (dailyDelta && dailyDelta.arena) || [];
  if (arena24.length > 1) {
    lines.push('Динамика Арены за 24ч:');
    arena24.forEach(function (a) {
      const dRet = a.delta_return_pct != null ? fmtSignedPct_(a.delta_return_pct) : '-';
      const dEq = a.delta_equity != null ? (fmtSignedNum_(a.delta_equity) + '$') : '-';
      const dTr = a.closed_trades_24h != null ? a.closed_trades_24h : '-';
      const rDelta = fmtRankDelta_(a.rank_delta);
      lines.push(
        '- ' + a.id + ': Δ24ч=' + dRet + ' (' + dEq + '), сделок_24ч=' + dTr +
        ', NetPnL_24ч=' + (a.realized_pnl_24h != null ? fmtSignedNum_(a.realized_pnl_24h) + '$' : '-') +
        ', место=#' + (a.rank_now || '-') + (rDelta ? ' (' + rDelta + ')' : '')
      );
    });
  }

  const trades24 = dp.closed_trades || [];
  if (trades24.length) {
    lines.push('Закрытые сделки за 24ч (до 20):');
    trades24.slice(0, 20).forEach(function (t) {
      lines.push(
        '- [' + fmtTsShort_(t.exit_ts, tz) + '] ' + t.symbol + ' ' + t.side +
        ' | ' + t.strategy_id + ' | pnl=' + fmtSignedNum_(t.pnl) + ' (fee=' + fmtNum_(t.fees) + ')' +
        ' | MAE=' + fmtNum_(t.mae_pct) + '% MFE=' + fmtNum_(t.mfe_pct) + '% | exit=' + (t.exit_reason || '-')
      );
    });
  } else {
    lines.push('Закрытые сделки за 24ч: нет');
  }

  const opened24 = dp.opened_positions || [];
  if (opened24.length) {
    lines.push('Новые открытые позиции за 24ч:');
    opened24.forEach(function (p) {
      lines.push(
        '- [' + fmtTsShort_(p.entry_ts, tz) + '] ' + p.symbol + ' (' + (p.instrument || '-') + ') ' + p.side +
        ' | strat=' + p.strategy_id + ' | entry=' + p.entry_px + ' mark=' + p.mark_px + ' | uPnL=' + fmtSignedNum_(p.upnl)
      );
    });
  }

  const rejReasons = dp.rejected_by_reason || [];
  if (rejReasons.length) {
    lines.push('Топ причин отклонений за 24ч: ' + rejReasons.map(function (r) {
      return r.reason + '=' + r.count;
    }).join(', '));
  }

  const riskEvs = dp.risk_events || [];
  if (riskEvs.length) {
    lines.push('Риск-события за 24ч:');
    riskEvs.slice(0, 10).forEach(function (e) {
      lines.push('- [' + fmtTsShort_(e.ts, tz) + '] ' + e.kind + ': ' + (e.detail || '-'));
    });
  }

  return lines.join('\n');
}

function splitAiAuditSections_(rawText) {
  const text = String(rawText || '').trim();
  if (!text) return { dailyText: '', globalText: '', splitOk: false };

  // 1. Строгий разбор по маркерам === DAILY_24H_START === / === GLOBAL_AUDIT_START ===
  const dailyMatch = text.match(/={2,}\s*DAILY_24H_START\s*={2,}([\s\S]*?)={2,}\s*DAILY_24H_END\s*={2,}/i);
  const globalMatch = text.match(/={2,}\s*GLOBAL_AUDIT_START\s*={2,}([\s\S]*?)(?:={2,}\s*GLOBAL_AUDIT_END\s*={2,}|$)/i);
  if (dailyMatch && globalMatch) {
    return {
      dailyText: dailyMatch[1].trim(),
      globalText: globalMatch[1].trim(),
      splitOk: true
    };
  }

  // 2. Мягкий разбор, если модель убрала закрывающий тег DAILY_24H_END, но поставила GLOBAL_AUDIT_START
  const cleaned = text.replace(/={2,}\s*(?:DAILY_24H_START|DAILY_24H_END|GLOBAL_AUDIT_END)\s*={2,}/gi, '').trim();
  const splitByGlobalMarker = cleaned.split(/={2,}\s*GLOBAL_AUDIT_START\s*={2,}/i);
  if (splitByGlobalMarker.length >= 2 && splitByGlobalMarker[0].trim() && splitByGlobalMarker[1].trim()) {
    return {
      dailyText: splitByGlobalMarker[0].trim(),
      globalText: splitByGlobalMarker.slice(1).join('\n').trim(),
      splitOk: true
    };
  }

  // 3. Fallback по Markdown-заголовку "## 1. Главный итог"
  const headingIdx = cleaned.search(/^##\s*1\.\s*Главный итог/im);
  if (headingIdx > 20) {
    return {
      dailyText: cleaned.slice(0, headingIdx).trim(),
      globalText: cleaned.slice(headingIdx).trim(),
      splitOk: true
    };
  }

  return { dailyText: '', globalText: cleaned, splitOk: false };
}

function buildArena24hTablePlain_(dailyDelta) {
  const rows = (dailyDelta && dailyDelta.arena) || [];
  if (!rows.length) return '';
  const primaryId = (dailyDelta.primary && dailyDelta.primary.id) || DEFAULT_PRIMARY_ACCOUNT_ID;
  const lines = [
    '--- Динамика Арены (' + (dailyDelta.windowLabel || 'за последние 24 часа') + ') ---',
    'Счёт | Δ Капитал $ | Δ Доход 24ч % | Net PnL 24ч $ | Сделок 24ч | Win% 24ч | Новых поз. | Место'
  ];
  rows.forEach(function (a) {
    const marks = [];
    if (a.id === primaryId) marks.push('ОСНОВНОЙ');
    if (a.enabled === false) marks.push('ВЫКЛ');
    const tag = marks.length ? ' [' + marks.join(', ') + ']' : '';
    const rDelta = fmtRankDelta_(a.rank_delta);
    lines.push(
      a.id + tag + ' | ' +
      fmtSignedNum_(a.delta_equity) + ' | ' +
      fmtSignedPct_(a.delta_return_pct) + ' | ' +
      fmtSignedNum_(a.realized_pnl_24h) + ' | ' +
      (a.closed_trades_24h != null ? a.closed_trades_24h : '-') + ' | ' +
      (a.win_rate_24h != null ? fmtNum1_(a.win_rate_24h) + '%' : '-') + ' | ' +
      (a.new_open_positions_24h != null ? a.new_open_positions_24h : '-') + ' | #' +
      (a.rank_now || '-') + (rDelta ? ' (' + rDelta + ')' : '')
    );
  });
  return lines.join('\n');
}

function buildDailySectionPlain_(dailyDelta, aiResult, aiSections, tz) {
  const dp = (dailyDelta && dailyDelta.primary) || {};
  const lines = [
    '================================================================',
    'ЧАСТЬ 1. ИЗМЕНЕНИЯ ' + String((dailyDelta && dailyDelta.windowLabel) || 'за последние 24 часа').toUpperCase(),
    '================================================================',
    'Основной счёт: ' + (dp.id || DEFAULT_PRIMARY_ACCOUNT_ID) + ' | Источник: ' + ((dailyDelta && dailyDelta.sourceLabel) || '-'),
    'Капитал: ' +
      (dp.equity_prev != null ? (fmtNum_(dp.equity_prev) + ' -> ' + fmtNum_(dp.equity_now) + ' $') : (fmtNum_(dp.equity_now) + ' $')) +
      (dp.delta_equity != null ? (' (Δ ' + fmtSignedNum_(dp.delta_equity) + ' $ / ' + fmtSignedPct_(dp.delta_return_pct) + ')') : ''),
    'Сделки за 24ч: закрыто ' + (dp.closed_trades_24h || 0) +
      (dp.closed_trades_24h ? (' (Win ' + (dp.wins_24h || 0) + ' / Loss ' + (dp.losses_24h || 0) + ', Win% ' + fmtNum1_(dp.win_rate_24h) + '%)') : '') +
      ' | Net PnL 24ч: ' + fmtSignedNum_(dp.realized_pnl_24h) + ' $ | Комиссии: ' + fmtNum_(dp.fees_24h) + ' $',
    'Новых открытых позиций за 24ч: ' + (dp.new_open_positions_24h || 0) + ' (всего открыто: ' + (dp.open_positions || 0) + ')' +
      ' | Отклонено сигналов: ' + (dp.rejected_24h_count || 0) + ' | Риск-событий: ' + (dp.risk_events_24h_count || 0)
  ];

  if (dailyDelta && dailyDelta.stateChanges && dailyDelta.stateChanges.length) {
    lines.push('\nИзменения состояния:');
    dailyDelta.stateChanges.forEach(function (c) { lines.push('  • ' + c); });
  }

  const arena24Plain = buildArena24hTablePlain_(dailyDelta);
  if (arena24Plain) lines.push('\n' + arena24Plain);

  const trades24 = dp.closed_trades || [];
  if (trades24.length) {
    lines.push('\nЗакрытые сделки за 24ч:');
    trades24.slice(0, 15).forEach(function (t) {
      lines.push(
        '  - [' + fmtTsShort_(t.exit_ts, tz) + '] ' + t.symbol + ' ' + t.side +
        ' | ' + t.strategy_id + ' | PnL: ' + fmtSignedNum_(t.pnl) + '$ (fee ' + fmtNum_(t.fees) + '$) | ' + (t.exit_reason || '-')
      );
    });
  }

  const opened24 = dp.opened_positions || [];
  if (opened24.length) {
    lines.push('\nНовые открытые позиции за 24ч:');
    opened24.forEach(function (p) {
      lines.push(
        '  - [' + fmtTsShort_(p.entry_ts, tz) + '] ' + p.symbol + ' ' + p.side +
        ' | ' + p.strategy_id + ' | entry=' + p.entry_px + ' mark=' + p.mark_px + ' | uPnL=' + fmtSignedNum_(p.upnl) + '$'
      );
    });
  }

  if (!trades24.length && !opened24.length && !(dp.risk_events || []).length) {
    lines.push('\nЗа последние 24 часа новых закрытых/открытых сделок и риск-событий не было.');
  }

  if (dp.rejected_by_reason && dp.rejected_by_reason.length) {
    lines.push('Отклонённые сигналы за 24ч: ' + dp.rejected_by_reason.map(function (r) {
      return r.reason + ' (' + r.count + ')';
    }).join(', '));
  }

  if (dp.risk_events && dp.risk_events.length) {
    lines.push('\nРиск-события за 24ч:');
    dp.risk_events.slice(0, 10).forEach(function (e) {
      lines.push('  - [' + fmtTsShort_(e.ts, tz) + '] ' + e.kind + ': ' + (e.detail || '-'));
    });
  }

  if (aiResult && aiResult.ok && aiSections && aiSections.dailyText) {
    lines.push('\n--- ИИ-разбор за последние 24 часа ---\n' + aiSections.dailyText);
  }

  return lines.join('\n');
}

function buildArena24hTableHtml_(dailyDelta, baseUrl) {
  const rows = (dailyDelta && dailyDelta.arena) || [];
  if (!rows.length) return '';
  const primaryId = (dailyDelta.primary && dailyDelta.primary.id) || DEFAULT_PRIMARY_ACCOUNT_ID;
  const headers = ['Счёт', 'Δ Капитал $', 'Δ Доход 24ч', 'Net PnL 24ч $', 'Сделок 24ч', 'Win% 24ч', 'Новых поз.', 'Место'];
  const thStyle = 'border:1px solid #cbd5e1;background:#f1f5f9;padding:6px 7px;text-align:left;font-size:11px;color:#334155;white-space:nowrap;';
  const thNumStyle = 'border:1px solid #cbd5e1;background:#f1f5f9;padding:6px 7px;text-align:right;font-size:11px;color:#334155;white-space:nowrap;';

  let html =
    '<div style="margin:12px 0 14px;">' +
    '<div style="font-size:13px;font-weight:700;color:#0f172a;margin-bottom:6px;">Динамика Арены ' +
    escHtml_(dailyDelta.windowLabel || 'за последние 24 часа') + '</div>' +
    '<div style="overflow-x:auto;">' +
    '<table style="border-collapse:collapse;width:100%;font-size:12px;">' +
    '<tr>' + headers.map(function (h, idx) {
      return '<th style="' + (idx >= 1 ? thNumStyle : thStyle) + '">' + escHtml_(h) + '</th>';
    }).join('') + '</tr>';

  rows.forEach(function (a) {
    const isPrimary = a.id === primaryId;
    const rowBg = isPrimary ? '#eff6ff' : '#ffffff';
    const td = 'border:1px solid #e2e8f0;padding:6px 7px;vertical-align:middle;background:' + rowBg + ';';
    const tdNum = td + 'text-align:right;white-space:nowrap;';
    const acctUrl = baseUrl + '/?account=' + encodeURIComponent(a.id);

    const badges = [];
    if (isPrimary) {
      badges.push('<span style="display:inline-block;margin-left:4px;padding:1px 5px;border-radius:4px;background:#1d4ed8;color:#fff;font-size:10px;font-weight:600;">ОСНОВНОЙ</span>');
    }
    if (a.enabled === false) {
      badges.push('<span style="display:inline-block;margin-left:4px;padding:1px 5px;border-radius:4px;background:#e5e7eb;color:#4b5563;font-size:10px;font-weight:600;">ВЫКЛ</span>');
    }

    const dEq = a.delta_equity;
    const dRet = a.delta_return_pct;
    const dPnl = a.realized_pnl_24h;
    const eqColor = dEq == null ? '#64748b' : (dEq > 0.004 ? '#15803d' : (dEq < -0.004 ? '#b91c1c' : '#475569'));
    const retColor = dRet == null ? '#64748b' : (dRet > 0.004 ? '#15803d' : (dRet < -0.004 ? '#b91c1c' : '#475569'));
    const pnlColor = dPnl == null ? '#64748b' : (dPnl > 0.004 ? '#15803d' : (dPnl < -0.004 ? '#b91c1c' : '#475569'));
    const rDelta = Number(a.rank_delta) || 0;
    const rankBadge = rDelta > 0
      ? ' <span style="color:#15803d;font-weight:700;">▲' + rDelta + '</span>'
      : (rDelta < 0 ? ' <span style="color:#b91c1c;font-weight:700;">▼' + Math.abs(rDelta) + '</span>' : '');

    html +=
      '<tr>' +
      '<td style="' + td + 'white-space:nowrap;"><a href="' + escHtml_(acctUrl) + '" style="color:#111;font-weight:700;text-decoration:none;">' + escHtml_(a.id) + '</a>' + badges.join('') + '</td>' +
      '<td style="' + tdNum + 'font-weight:600;color:' + eqColor + ';">' + escHtml_(fmtSignedNum_(dEq)) + '</td>' +
      '<td style="' + tdNum + 'font-weight:700;color:' + retColor + ';">' + escHtml_(fmtSignedPct_(dRet)) + '</td>' +
      '<td style="' + tdNum + 'font-weight:600;color:' + pnlColor + ';">' + escHtml_(fmtSignedNum_(dPnl)) + '</td>' +
      '<td style="' + tdNum + '">' + escHtml_(a.closed_trades_24h != null ? a.closed_trades_24h : '-') + '</td>' +
      '<td style="' + tdNum + '">' + escHtml_(a.win_rate_24h != null ? fmtNum1_(a.win_rate_24h) + '%' : '-') + '</td>' +
      '<td style="' + tdNum + '">' + escHtml_(a.new_open_positions_24h != null ? a.new_open_positions_24h : '-') + '</td>' +
      '<td style="' + tdNum + '">#' + escHtml_(a.rank_now || '-') + rankBadge + '</td>' +
      '</tr>';
  });

  html += '</table></div></div>';
  return html;
}

function buildDailySectionHtml_(dailyDelta, aiResult, aiSections, baseUrl, tz) {
  const dp = (dailyDelta && dailyDelta.primary) || {};
  const primaryId = dp.id || DEFAULT_PRIMARY_ACCOUNT_ID;

  const dEq = dp.delta_equity;
  const dRet = dp.delta_return_pct;
  const dEqColor = dEq == null ? '#334155' : (dEq >= 0 ? '#15803d' : '#b91c1c');
  const dPnlColor = (Number(dp.realized_pnl_24h) || 0) >= 0 ? '#15803d' : '#b91c1c';

  const capMain = dEq != null
    ? (escHtml_(fmtSignedNum_(dEq)) + ' $ (' + escHtml_(fmtSignedPct_(dRet)) + ')')
    : 'нет базы 24ч';
  const capSub = dp.equity_prev != null
    ? (escHtml_(fmtNum_(dp.equity_prev)) + ' → ' + escHtml_(fmtNum_(dp.equity_now)) + ' $')
    : ('Текущий: ' + escHtml_(fmtNum_(dp.equity_now)) + ' $');

  const tradesMain = escHtml_(dp.closed_trades_24h || 0) + ' сд. · ' +
    '<span style="color:' + dPnlColor + ';">' + escHtml_(fmtSignedNum_(dp.realized_pnl_24h)) + ' $</span>';
  const tradesSub = dp.closed_trades_24h
    ? ('W/L: ' + escHtml_(dp.wins_24h || 0) + '/' + escHtml_(dp.losses_24h || 0) +
      ' · Win ' + escHtml_(fmtNum1_(dp.win_rate_24h)) + '% · Fee ' + escHtml_(fmtNum_(dp.fees_24h)) + '$')
    : 'Закрытий за сутки не было';

  const posMain = '+' + escHtml_(dp.new_open_positions_24h || 0) + ' новых';
  const posSub = 'Открыто сейчас: ' + escHtml_(dp.open_positions || 0);

  const filtMain = escHtml_(dp.rejected_24h_count || 0) + ' откл. · ' + escHtml_(dp.risk_events_24h_count || 0) + ' риск';
  const filtSub = (dp.rejected_by_reason && dp.rejected_by_reason.length)
    ? ('Топ: ' + escHtml_(dp.rejected_by_reason[0].reason) + ' (' + escHtml_(dp.rejected_by_reason[0].count) + ')')
    : 'Без риск-триггеров';

  const kpiCell = 'width:25%;border:1px solid #dbeafe;background:#ffffff;border-radius:6px;padding:8px 10px;vertical-align:top;';
  const kpiTable =
    '<table style="width:100%;border-collapse:separate;border-spacing:6px 0;margin:0 -6px 12px;">' +
    '<tr>' +
    '<td style="' + kpiCell + '"><div style="font-size:11px;color:#64748b;">Δ Капитал 24ч</div>' +
      '<div style="font-size:15px;font-weight:700;color:' + dEqColor + ';margin:2px 0;">' + capMain + '</div>' +
      '<div style="font-size:11px;color:#475569;">' + capSub + '</div></td>' +
    '<td style="' + kpiCell + '"><div style="font-size:11px;color:#64748b;">Закрыто / Net PnL 24ч</div>' +
      '<div style="font-size:15px;font-weight:700;color:#0f172a;margin:2px 0;">' + tradesMain + '</div>' +
      '<div style="font-size:11px;color:#475569;">' + tradesSub + '</div></td>' +
    '<td style="' + kpiCell + '"><div style="font-size:11px;color:#64748b;">Позиции за 24ч</div>' +
      '<div style="font-size:15px;font-weight:700;color:#0f172a;margin:2px 0;">' + posMain + '</div>' +
      '<div style="font-size:11px;color:#475569;">' + posSub + '</div></td>' +
    '<td style="' + kpiCell + '"><div style="font-size:11px;color:#64748b;">Фильтры / Риск 24ч</div>' +
      '<div style="font-size:15px;font-weight:700;color:#0f172a;margin:2px 0;">' + filtMain + '</div>' +
      '<div style="font-size:11px;color:#475569;">' + filtSub + '</div></td>' +
    '</tr></table>';

  let changesHtml = '';
  if (dailyDelta && dailyDelta.stateChanges && dailyDelta.stateChanges.length) {
    changesHtml =
      '<div style="background:#fefce8;border:1px solid #fde047;border-radius:6px;padding:8px 12px;margin:0 0 12px;font-size:12px;color:#713f12;">' +
      '<b>Изменения состояния с прошлого письма:</b><ul style="margin:4px 0 0 18px;padding:0;">' +
      dailyDelta.stateChanges.map(function (c) { return '<li style="margin:2px 0;">' + escHtml_(c) + '</li>'; }).join('') +
      '</ul></div>';
  }

  const arena24Html = buildArena24hTableHtml_(dailyDelta, baseUrl);

  // Закрытые сделки за 24ч
  let tradesHtml = '';
  const trades24 = dp.closed_trades || [];
  if (trades24.length) {
    const thS = 'border:1px solid #cbd5e1;background:#f8fafc;padding:5px 7px;text-align:left;font-size:11px;color:#475569;';
    const thN = 'border:1px solid #cbd5e1;background:#f8fafc;padding:5px 7px;text-align:right;font-size:11px;color:#475569;';
    tradesHtml =
      '<div style="margin:10px 0 12px;">' +
      '<div style="font-size:13px;font-weight:700;color:#0f172a;margin-bottom:5px;">Закрытые сделки ' + escHtml_(primaryId) + ' за 24ч (' + trades24.length + ')</div>' +
      '<div style="overflow-x:auto;"><table style="border-collapse:collapse;width:100%;font-size:12px;">' +
      '<tr><th style="' + thS + '">Время</th><th style="' + thS + '">Монета</th><th style="' + thS + '">Сторона</th>' +
      '<th style="' + thS + '">Стратегия</th><th style="' + thN + '">Net PnL $</th><th style="' + thN + '">Комиссия</th>' +
      '<th style="' + thS + '">Выход</th></tr>' +
      trades24.slice(0, 15).map(function (t) {
        const pVal = Number(t.pnl) || 0;
        const pCol = pVal >= 0 ? '#15803d' : '#b91c1c';
        const tdS = 'border:1px solid #e2e8f0;padding:5px 7px;background:#fff;';
        const tdN = tdS + 'text-align:right;white-space:nowrap;';
        return '<tr>' +
          '<td style="' + tdS + 'white-space:nowrap;color:#64748b;">' + escHtml_(fmtTsShort_(t.exit_ts, tz)) + '</td>' +
          '<td style="' + tdS + 'font-weight:600;">' + escHtml_(t.symbol) + '</td>' +
          '<td style="' + tdS + '">' + escHtml_(t.side) + '</td>' +
          '<td style="' + tdS + 'color:#475569;">' + escHtml_(t.strategy_id) + '</td>' +
          '<td style="' + tdN + 'font-weight:700;color:' + pCol + ';">' + escHtml_(fmtSignedNum_(pVal)) + '</td>' +
          '<td style="' + tdN + 'color:#64748b;">' + escHtml_(fmtNum_(t.fees)) + '</td>' +
          '<td style="' + tdS + 'color:#475569;">' + escHtml_(t.exit_reason || '-') + '</td>' +
          '</tr>';
      }).join('') +
      '</table></div></div>';
  }

  // Новые открытые позиции за 24ч
  let openedHtml = '';
  const opened24 = dp.opened_positions || [];
  if (opened24.length) {
    openedHtml =
      '<div style="margin:8px 0 12px;font-size:12px;">' +
      '<div style="font-size:13px;font-weight:700;color:#0f172a;margin-bottom:4px;">Новые открытые позиции за 24ч (' + opened24.length + ')</div>' +
      '<ul style="margin:0 0 0 18px;padding:0;color:#334155;">' +
      opened24.map(function (p) {
        const uCol = (Number(p.upnl) || 0) >= 0 ? '#15803d' : '#b91c1c';
        return '<li style="margin:3px 0;">[' + escHtml_(fmtTsShort_(p.entry_ts, tz)) + '] <b>' + escHtml_(p.symbol) + '</b> ' +
          escHtml_(p.side) + ' (' + escHtml_(p.strategy_id) + ') · вход ' + escHtml_(p.entry_px) +
          ' / тек. ' + escHtml_(p.mark_px) + ' · uPnL: <b style="color:' + uCol + ';">' + escHtml_(fmtSignedNum_(p.upnl)) + ' $</b></li>';
      }).join('') +
      '</ul></div>';
  }

  // Отклонения и риск-события за 24ч
  let eventsHtml = '';
  const evParts = [];
  if (dp.rejected_by_reason && dp.rejected_by_reason.length) {
    evParts.push(
      '<div><b>Отклонённые сигналы за 24ч (' + escHtml_(dp.rejected_24h_count || 0) + '):</b> ' +
      dp.rejected_by_reason.map(function (r) {
        return '<code style="background:#f1f5f9;padding:1px 5px;border-radius:3px;">' + escHtml_(r.reason) + ': ' + escHtml_(r.count) + '</code>';
      }).join(' ') + '</div>'
    );
  }
  if (dp.risk_events && dp.risk_events.length) {
    evParts.push(
      '<div style="margin-top:6px;"><b>Риск-события за 24ч:</b><ul style="margin:3px 0 0 18px;padding:0;">' +
      dp.risk_events.slice(0, 10).map(function (e) {
        return '<li style="margin:2px 0;">[' + escHtml_(fmtTsShort_(e.ts, tz)) + '] <b>' + escHtml_(e.kind) + '</b>: ' + escHtml_(e.detail || '-') + '</li>';
      }).join('') +
      '</ul></div>'
    );
  }
  if (evParts.length) {
    eventsHtml = '<div style="margin:8px 0 12px;font-size:12px;color:#334155;">' + evParts.join('') + '</div>';
  }

  const quietHtml = (!trades24.length && !opened24.length && !(dp.risk_events && dp.risk_events.length))
    ? '<div style="margin:6px 0 10px;padding:8px 10px;background:#ffffff;border:1px dashed #cbd5e1;border-radius:6px;font-size:12px;color:#475569;">За последние 24 часа по счёту <code>' + escHtml_(primaryId) + '</code> новых закрытых/открытых сделок и риск-событий не было.</div>'
    : '';

  let aiDailyHtml = '';
  if (aiResult && aiResult.ok && aiSections && aiSections.dailyText) {
    aiDailyHtml =
      '<div style="margin-top:12px;padding:12px 14px;background:#ffffff;border:1px solid #bfdbfe;border-left:4px solid #2563eb;border-radius:6px;line-height:1.55;font-size:13.5px;color:#1e293b;">' +
      mdToHtml_(aiSections.dailyText) +
      '</div>';
  }

  return (
    '<div style="background:#f8fafc;border:1px solid #bfdbfe;border-top:4px solid #2563eb;border-radius:8px;padding:14px 16px;margin:0 0 22px;">' +
    '<div style="margin-bottom:10px;">' +
      '<span style="display:inline-block;padding:2px 8px;border-radius:999px;background:#2563eb;color:#ffffff;font-size:11px;font-weight:700;letter-spacing:0.3px;">ЧАСТЬ 1 · ЗА ПОСЛЕДНИЕ 24 ЧАСА</span>' +
      ' <span style="font-size:11px;color:#64748b;margin-left:6px;">Источник: ' + escHtml_((dailyDelta && dailyDelta.sourceLabel) || '-') + '</span>' +
    '</div>' +
    kpiTable +
    changesHtml +
    arena24Html +
    tradesHtml +
    openedHtml +
    eventsHtml +
    quietHtml +
    aiDailyHtml +
    '</div>'
  );
}

function buildLeaderAlertPlain_(arenaInfo) {
  if (!arenaInfo || !arenaInfo.hasBetterAccount) return '';
  const lines = [
    '================================================================',
    'ВНИМАНИЕ: ДРУГОЙ СЧЁТ ОБОГНАЛ ОСНОВНОЙ (' + arenaInfo.primaryId + ': ' + fmtSignedPct_(arenaInfo.primaryReturnPct) + ')',
    '================================================================'
  ];
  arenaInfo.outperformers.forEach(function (a) {
    const pf = a.profit_factor == null ? 'inf' : fmtNum_(a.profit_factor);
    const noActNote = a.has_activity ? '' : ' [пока без сделок — основной счёт в минусе]';
    lines.push(
      '- ' + a.id + ' (' + a.name + '): ' + fmtSignedPct_(a.return_pct) +
      ' (лучше на +' + fmtNum_(a.delta_pct) + ' п.п. / ' + fmtSignedNum_(a.delta_equity) + ' $)' +
      ' | Капитал: ' + fmtNum_(a.equity) + ' $' +
      ' | Net PnL: ' + fmtNum_(a.realized_pnl) + ' $' +
      ' | Сделок: ' + (a.n_trades || 0) +
      ' | Win%: ' + fmtNum1_(a.win_rate) + '%' +
      ' | PF: ' + pf +
      ' | Max DD: ' + fmtNum_(a.max_drawdown_pct) + '%' +
      ' | Поз.: ' + (a.open_positions || 0) + noActNote
    );
  });
  return lines.join('\n') + '\n\n';
}

function buildArenaTablePlain_(arenaInfo) {
  if (!arenaInfo || !arenaInfo.sorted || !arenaInfo.sorted.length) return '';
  const lines = [
    '=== СРАВНЕНИЕ ВИРТУАЛЬНЫХ СЧЕТОВ (АРЕНА) ===',
    'Счёт | Название | Режим | Капитал $ | Доход % | Net PnL $ | Сделок | Win% | PF | Max DD% | Поз.'
  ];
  arenaInfo.sorted.forEach(function (a) {
    const mode = a.weight_mode === 'meta' ? 'авто' : 'ручн.';
    const pf = a.profit_factor == null ? '∞' : fmtNum_(a.profit_factor);
    const marks = [];
    if (a.id === arenaInfo.primaryId) marks.push('ОСНОВНОЙ');
    if (a.id !== arenaInfo.primaryId && a.enabled !== false && (Number(a.return_pct) || 0) > arenaInfo.primaryReturnPct + OUTPERFORM_EPS_PCT) {
      marks.push('ЛУЧШЕ');
    }
    if (a.enabled === false) marks.push('ВЫКЛ');
    const tag = marks.length ? ' [' + marks.join(', ') + ']' : '';
    lines.push(
      a.id + tag + ' | ' + a.name + ' | ' + mode + ' | ' +
      fmtNum_(a.equity) + ' | ' + fmtSignedPct_(a.return_pct) + ' | ' + fmtNum_(a.realized_pnl) + ' | ' +
      (a.n_trades || 0) + ' | ' + fmtNum1_(a.win_rate) + '% | ' + pf + ' | ' +
      fmtNum_(a.max_drawdown_pct) + '% | ' + (a.open_positions || 0)
    );
  });
  return lines.join('\n');
}

function buildLeaderAlertHtml_(arenaInfo, baseUrl) {
  if (!arenaInfo || !arenaInfo.hasBetterAccount) return '';
  const items = arenaInfo.outperformers.map(function (a) {
    const pf = a.profit_factor == null ? '∞' : fmtNum_(a.profit_factor);
    const acctUrl = baseUrl + '/?account=' + encodeURIComponent(a.id);
    const noActNote = a.has_activity
      ? ''
      : ' <span style="color:#92400e;font-style:italic;">(пока без сделок — основной счёт в минусе)</span>';
    return (
      '<li style="margin:6px 0;">' +
      '<a href="' + escHtml_(acctUrl) + '" style="color:#92400e;font-weight:700;text-decoration:underline;">' + escHtml_(a.id) + '</a> ' +
      '<span style="color:#78350f;">(' + escHtml_(a.name) + ')</span>: ' +
      '<b style="color:#15803d;">' + escHtml_(fmtSignedPct_(a.return_pct)) + '</b> ' +
      '(опережает <code>' + escHtml_(arenaInfo.primaryId) + '</code> на <b>+' + escHtml_(fmtNum_(a.delta_pct)) + ' п.п.</b> / ' +
      '<b>' + escHtml_(fmtSignedNum_(a.delta_equity)) + ' $</b>) · ' +
      'Капитал: ' + escHtml_(fmtNum_(a.equity)) + ' $ · ' +
      'Net PnL: ' + escHtml_(fmtNum_(a.realized_pnl)) + ' $ · ' +
      'Сделок: ' + escHtml_(a.n_trades || 0) + ' · ' +
      'Win%: ' + escHtml_(fmtNum1_(a.win_rate)) + '% · ' +
      'PF: ' + escHtml_(pf) + ' · ' +
      'Max DD: ' + escHtml_(fmtNum_(a.max_drawdown_pct)) + '%' +
      noActNote +
      '</li>'
    );
  }).join('');

  return (
    '<div style="background:#fffbeb;border:2px solid #f59e0b;border-radius:8px;padding:12px 14px;margin:0 0 16px;">' +
    '<div style="font-size:15px;font-weight:700;color:#92400e;margin-bottom:6px;">' +
    '⚡ Внимание: другой счёт показал результат лучше, чем ' + escHtml_(arenaInfo.primaryId) +
    ' (' + escHtml_(fmtSignedPct_(arenaInfo.primaryReturnPct)) + ')' +
    '</div>' +
    '<ul style="margin:4px 0 0 18px;padding:0;font-size:13px;line-height:1.45;color:#451a03;">' +
    items +
    '</ul>' +
    '</div>'
  );
}

function buildArenaTableHtml_(arenaInfo, baseUrl) {
  if (!arenaInfo || !arenaInfo.sorted || !arenaInfo.sorted.length) return '';
  const headers = ['Счёт', 'Название', 'Режим', 'Капитал $', 'Доход %', 'Net PnL $', 'Сделок', 'Win%', 'PF', 'Max DD%', 'Поз.'];
  const thStyle = 'border:1px solid #d1d5db;background:#f3f4f6;padding:6px 7px;text-align:left;font-size:11px;color:#374151;white-space:nowrap;';
  const thNumStyle = 'border:1px solid #d1d5db;background:#f3f4f6;padding:6px 7px;text-align:right;font-size:11px;color:#374151;white-space:nowrap;';

  let html =
    '<div style="margin:0 0 18px;">' +
    '<h3 style="margin:0 0 8px;font-size:15px;color:#1a365d;">Сравнение виртуальных счетов (Арена)' +
    (arenaInfo.hasBetterAccount
      ? ''
      : ' <span style="font-size:12px;font-weight:500;color:#15803d;">· ' + escHtml_(arenaInfo.primaryId) +
        (arenaInfo.primaryRank === 1
          ? ' — лидер (1 из ' + escHtml_(arenaInfo.totalAccounts) + ')'
          : ' — лидер среди активных счетов') +
        '</span>') +
    '</h3>' +
    '<div style="overflow-x:auto;">' +
    '<table style="border-collapse:collapse;width:100%;font-size:12px;">' +
    '<tr>' + headers.map(function (h, idx) {
      return '<th style="' + (idx >= 3 ? thNumStyle : thStyle) + '">' + escHtml_(h) + '</th>';
    }).join('') + '</tr>';

  arenaInfo.sorted.forEach(function (a) {
    const isPrimary = a.id === arenaInfo.primaryId;
    const isBetter = !isPrimary && a.enabled !== false && (Number(a.return_pct) || 0) > (arenaInfo.primaryReturnPct + OUTPERFORM_EPS_PCT);
    const rowBg = isPrimary ? '#eff6ff' : (isBetter ? '#fef3c7' : '#ffffff');
    const td = 'border:1px solid #e5e7eb;padding:6px 7px;vertical-align:top;background:' + rowBg + ';';
    const tdNum = td + 'text-align:right;white-space:nowrap;';

    const acctUrl = baseUrl + '/?account=' + encodeURIComponent(a.id);
    const badges = [];
    if (isPrimary) {
      badges.push('<span style="display:inline-block;margin-left:4px;padding:1px 5px;border-radius:4px;background:#1d4ed8;color:#fff;font-size:10px;font-weight:600;">ОСНОВНОЙ</span>');
    }
    if (isBetter) {
      badges.push('<span style="display:inline-block;margin-left:4px;padding:1px 5px;border-radius:4px;background:#d97706;color:#fff;font-size:10px;font-weight:600;">▲ ЛУЧШЕ</span>');
    }
    if (a.enabled === false) {
      badges.push('<span style="display:inline-block;margin-left:4px;padding:1px 5px;border-radius:4px;background:#e5e7eb;color:#4b5563;font-size:10px;font-weight:600;">ВЫКЛ</span>');
    }

    const retVal = Number(a.return_pct) || 0;
    const pnlVal = Number(a.realized_pnl) || 0;
    const retColor = retVal >= 0 ? '#15803d' : '#b91c1c';
    const pnlColor = pnlVal >= 0 ? '#15803d' : '#b91c1c';
    const pf = a.profit_factor == null ? '∞' : fmtNum_(a.profit_factor);
    const mode = a.weight_mode === 'meta' ? 'авто' : 'ручн.';

    html +=
      '<tr>' +
      '<td style="' + td + 'white-space:nowrap;"><a href="' + escHtml_(acctUrl) + '" style="color:#111;font-weight:700;text-decoration:none;">' + escHtml_(a.id) + '</a>' + badges.join('') + '</td>' +
      '<td style="' + td + 'color:#374151;">' + escHtml_(a.name) + '</td>' +
      '<td style="' + td + 'white-space:nowrap;color:#4b5563;">' + escHtml_(mode) + '</td>' +
      '<td style="' + tdNum + '">' + escHtml_(fmtNum_(a.equity)) + '</td>' +
      '<td style="' + tdNum + 'font-weight:700;color:' + retColor + ';">' + escHtml_(fmtSignedPct_(retVal)) + '</td>' +
      '<td style="' + tdNum + 'font-weight:600;color:' + pnlColor + ';">' + escHtml_(fmtNum_(pnlVal)) + '</td>' +
      '<td style="' + tdNum + '">' + escHtml_(a.n_trades || 0) + '</td>' +
      '<td style="' + tdNum + '">' + escHtml_(fmtNum1_(a.win_rate)) + '%</td>' +
      '<td style="' + tdNum + '">' + escHtml_(pf) + '</td>' +
      '<td style="' + tdNum + '">' + escHtml_(fmtNum_(a.max_drawdown_pct)) + '%</td>' +
      '<td style="' + tdNum + '">' + escHtml_(a.open_positions || 0) + '</td>' +
      '</tr>';
  });

  html += '</table></div></div>';
  return html;
}

function escHtml_(s) {
  return String(s || '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function inlineMd_(s) {
  return escHtml_(s)
    .replace(/\*\*(.+?)\*\*/g, '<b>$1</b>')
    .replace(/`([^`]+)`/g, '<code style="background:#f1f3f5;padding:1px 4px;border-radius:3px;">$1</code>');
}

function mdToHtml_(text) {
  const lines = String(text || '').replace(/\r\n/g, '\n').split('\n');
  const out = [];
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];

    // Markdown-таблица
    if (/^\s*\|.+\|\s*$/.test(line) && i + 1 < lines.length && /^\s*\|[\s:\-|]+\|\s*$/.test(lines[i + 1])) {
      const parseRow = function (r) {
        return r.trim().replace(/^\|/, '').replace(/\|$/, '').split('|').map(function (c) { return c.trim(); });
      };
      const headers = parseRow(line);
      i += 2;
      const rows = [];
      while (i < lines.length && /^\s*\|.+\|\s*$/.test(lines[i])) {
        rows.push(parseRow(lines[i]));
        i++;
      }
      let tbl = '<div style="overflow-x:auto;margin:10px 0;"><table style="border-collapse:collapse;width:100%;font-size:12px;">';
      tbl += '<tr>' + headers.map(function (h) {
        return '<th style="border:1px solid #d1d5db;background:#f3f4f6;padding:6px 8px;text-align:left;">' + inlineMd_(h) + '</th>';
      }).join('') + '</tr>';
      rows.forEach(function (r) {
        tbl += '<tr>' + r.map(function (c) {
          return '<td style="border:1px solid #e5e7eb;padding:6px 8px;vertical-align:top;">' + inlineMd_(c) + '</td>';
        }).join('') + '</tr>';
      });
      tbl += '</table></div>';
      out.push(tbl);
      continue;
    }

    if (/^###\s+/.test(line)) {
      out.push('<h3 style="margin:14px 0 6px;color:#1a365d;font-size:15px;">' + inlineMd_(line.replace(/^###\s+/, '')) + '</h3>');
    } else if (/^##\s+/.test(line)) {
      out.push('<h2 style="margin:16px 0 8px;color:#1a365d;font-size:16px;border-bottom:1px solid #e5e7eb;padding-bottom:4px;">' + inlineMd_(line.replace(/^##\s+/, '')) + '</h2>');
    } else if (/^#\s+/.test(line)) {
      out.push('<h2 style="margin:16px 0 8px;color:#111;font-size:17px;">' + inlineMd_(line.replace(/^#\s+/, '')) + '</h2>');
    } else if (/^\s*[-*]\s+/.test(line)) {
      out.push('<div style="margin:3px 0 3px 12px;">• ' + inlineMd_(line.replace(/^\s*[-*]\s+/, '')) + '</div>');
    } else if (line.trim() === '') {
      out.push('<div style="height:6px;"></div>');
    } else {
      out.push('<div style="margin:3px 0;">' + inlineMd_(line) + '</div>');
    }
    i++;
  }

  return out.join('\n');
}

function buildHtmlEmail_(aiResult, aiSections, modelLabel, statusLines, nowStr, baseUrl, techRadarHtml, arenaInfo, st, data, dailyDelta, tz) {
  const primaryId = arenaInfo ? arenaInfo.primaryId : DEFAULT_PRIMARY_ACCOUNT_ID;
  const primaryName = arenaInfo ? arenaInfo.primaryName : primaryId;
  const primaryPanelUrl = baseUrl + '/?account=' + encodeURIComponent(primaryId);
  const leaderAlertHtml = buildLeaderAlertHtml_(arenaInfo, baseUrl);
  const dailySectionHtml = buildDailySectionHtml_(dailyDelta, aiResult, aiSections, baseUrl, tz);
  const arenaTableHtml = buildArenaTableHtml_(arenaInfo, baseUrl);
  const rep = (data && data.report) || {};
  const globalPeriodLabel = rep.days != null
    ? ('период ' + fmtNum1_(rep.days) + ' дн. · сделок: ' + (st.n_trades != null ? st.n_trades : '-'))
    : ('сделок: ' + (st.n_trades != null ? st.n_trades : '-'));

  let globalAiBlock = '';
  if (aiResult.ok) {
    const groqNote = aiResult.groqFailureReason
      ? '<div style="margin-top:8px;padding:8px 10px;background:#fff8e1;border:1px solid #ffe082;border-radius:4px;font-size:11px;color:#6d4c00;">' +
        '<b>Причина переключения с Groq на Gemini:</b><br>' + escHtml_(aiResult.groqFailureReason).replace(/\n/g, '<br>') + '</div>'
      : '';
    const globalText = (aiSections && aiSections.globalText) ? aiSections.globalText : aiResult.text;
    globalAiBlock =
      '<div style="line-height:1.55;font-size:14px;color:#222;">' + mdToHtml_(globalText) + '</div>' +
      '<p style="font-size:11px;color:#777;margin-top:12px;">Провайдер / модель: ' + escHtml_(modelLabel) + '</p>' +
      groqNote;
  } else {
    globalAiBlock =
      '<div style="background:#fff3cd;border:1px solid #ffeeba;padding:12px;border-radius:6px;color:#856404;">' +
      '<b>Все ИИ-провайдеры временно недоступны:</b>' +
      '<pre style="white-space:pre-wrap;font-size:12px;">' + escHtml_(aiResult.error) + '</pre></div>';
  }

  return (
    '<div style="font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;max-width:860px;margin:0 auto;padding:16px;">' +
    '<h2 style="margin:0 0 4px;color:#111;">Аналитика Crypto Bot · <code>' + escHtml_(primaryId) + '</code></h2>' +
    '<p style="margin:0 0 14px;color:#666;font-size:13px;">' +
    escHtml_(primaryName) + ' · ' + escHtml_(nowStr) + ' · ' +
    '<a href="' + escHtml_(primaryPanelUrl) + '" style="color:#0b57d0;">Открыть веб-панель</a></p>' +
    leaderAlertHtml +
    dailySectionHtml +
    '<div style="background:#ffffff;border:1px solid #cbd5e1;border-top:4px solid #1e293b;border-radius:8px;padding:14px 16px;margin:0 0 18px;">' +
      '<div style="margin-bottom:12px;">' +
        '<span style="display:inline-block;padding:2px 8px;border-radius:999px;background:#1e293b;color:#ffffff;font-size:11px;font-weight:700;letter-spacing:0.3px;">ЧАСТЬ 2 · ГЛОБАЛЬНЫЙ ОТЧЁТ (ЗА ВЕСЬ ПЕРИОД)</span>' +
        ' <span style="font-size:11px;color:#64748b;margin-left:6px;">' + escHtml_(globalPeriodLabel) + '</span>' +
      '</div>' +
      arenaTableHtml +
      '<hr style="border:none;border-top:1px solid #e5e7eb;margin:14px 0;">' +
      globalAiBlock +
      '<hr style="border:none;border-top:1px solid #e5e7eb;margin:18px 0 12px;">' +
      '<h3 style="margin:0 0 8px;font-size:14px;color:#444;">Полная сводка статуса за весь период (' + escHtml_(primaryId) + ')</h3>' +
      '<pre style="background:#f8f9fa;border:1px solid #e5e7eb;padding:12px;border-radius:6px;font-size:12px;white-space:pre-wrap;color:#222;margin:0;">' +
      escHtml_(statusLines) + '</pre>' +
    '</div>' +
    (techRadarHtml || '') +
    '<p style="font-size:12px;color:#666;margin-top:14px;">Полный исходный Markdown-отчёт по счёту <code>' + escHtml_(primaryId) + '</code> прикреплён к письму во вложении.</p>' +
    '</div>'
  );
}
