const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => [...document.querySelectorAll(selector)];
const colors = ['#81b5ff', '#ad93ff', '#65d7cc', '#f0c679', '#f187a7', '#78c7ff'];
const sampleAssets = [
  { ticker: 'SPY', weight: 35 }, { ticker: 'QQQ', weight: 25 },
  { ticker: 'TLT', weight: 20 }, { ticker: 'GLD', weight: 20 },
];
let portfolioState = { values: [], risk: null, assets: [], period: 'ALL', sort: { key: 'asset', ascending: true } };
let selectedPpoRunId = null;
const CSV_ANALYSIS_MAX_MB = 25;
let statementPreviewUrl = null;
const statementForm = $('#statement-form');
const statementFile = $('#statement-file');
const statementMessage = $('#statement-message');
const statementResult = $('#statement-result');
const statementPreview = $('#statement-preview');

function clearStatementPreview() {
  if (statementPreviewUrl) URL.revokeObjectURL(statementPreviewUrl);
  statementPreviewUrl = null;
  statementPreview.removeAttribute('src');
  statementPreview.hidden = true;
  statementResult.hidden = true;
}

statementFile.addEventListener('change', () => {
  clearStatementPreview();
  statementMessage.className = 'form-message';
  statementMessage.textContent = 'Review the selected file before entering your holdings.';
});
statementForm.addEventListener('submit', (event) => {
  event.preventDefault();
  clearStatementPreview();
  const file = statementFile.files[0];
  const allowed = ['application/pdf', 'image/png', 'image/jpeg', 'image/webp'];
  if (!file || !allowed.includes(file.type) || file.size > 10 * 1024 * 1024) {
    statementMessage.className = 'form-message error';
    statementMessage.textContent = 'Choose a PDF, PNG, JPEG or WebP file no larger than 10 MB.';
    return;
  }
  $('#statement-name').textContent = file.name;
  if (file.type.startsWith('image/')) {
    statementPreviewUrl = URL.createObjectURL(file);
    statementPreview.src = statementPreviewUrl;
    statementPreview.hidden = false;
  }
  statementResult.hidden = false;
  statementMessage.className = 'form-message';
  statementMessage.textContent = 'File selected locally. No data has been extracted or sent to the server.';
});
$('#statement-clear').addEventListener('click', () => {
  statementForm.reset();
  clearStatementPreview();
  statementMessage.className = 'form-message';
  statementMessage.textContent = 'Files stay in this browser and are not saved or uploaded.';
});
$('#statement-edit').addEventListener('click', () => {
  $('#allocation-form').scrollIntoView({ behavior: 'smooth', block: 'start' });
  $('#allocation-rows [data-ticker]')?.focus();
});
$('#csv-analysis-message').textContent = `Any CSV up to ${CSV_ANALYSIS_MAX_MB} MB can be inspected. A date column plus Close, Adjusted Close, Price, or Value enables a price chart.`;

const money = (value) => Number.isFinite(Number(value)) ? Number(value).toLocaleString('en-IN', { style: 'currency', currency: 'USD', maximumFractionDigits: 0 }) : '--';
const percent = (value) => Number.isFinite(Number(value)) ? `${(Number(value) * 100).toFixed(2)}%` : '--';
const number = (value) => Number.isFinite(Number(value)) ? Number(value).toFixed(2) : '--';
const escapeHtml = (value) => String(value ?? '').replace(/[&<>'"]/g, (character) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', "'": '&#39;', '"': '&quot;' }[character]));

function showView(view) {
  $$('.view').forEach((element) => element.classList.toggle('active', element.id === view));
  $$('#navigation button').forEach((button) => button.classList.toggle('active', button.dataset.view === view));
  history.replaceState(null, '', `#${view}`);
}

$$('#navigation button').forEach((button) => button.addEventListener('click', () => {
  showView(button.dataset.view);
  if (button.dataset.view === 'india') loadIndiaData();
}));
showView(location.hash.slice(1) || 'overview');

$('#sidebar-toggle').addEventListener('click', (event) => {
  const collapsed = document.body.classList.toggle('sidebar-collapsed');
  event.currentTarget.setAttribute('aria-expanded', String(!collapsed));
  event.currentTarget.setAttribute('aria-label', collapsed ? 'Expand sidebar' : 'Collapse sidebar');
  event.currentTarget.title = collapsed ? 'Expand sidebar' : 'Collapse sidebar';
});

$$('[data-shortcut]').forEach((button) => button.addEventListener('click', () => {
  const view = button.dataset.shortcut;
  showView(view);
  if (view === 'india') loadIndiaData();
  document.getElementById(view)?.scrollIntoView({ behavior: 'smooth', block: 'start' });
}));

$$('[data-tabs] button').forEach((button) => button.addEventListener('click', () => {
  const tab = button.dataset.tab;
  $$('[data-tabs] button').forEach((item) => item.classList.toggle('active', item === button));
  $$('[data-tab-panel]').forEach((panel) => panel.classList.toggle('active', panel.dataset.tabPanel === tab));
}));

async function request(url, options) {
  const response = await fetch(url, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.detail || 'The requested data is unavailable.');
  return data;
}

function detectCsvDelimiter(text) {
  const firstLine = text.split(/\r?\n/, 1)[0] || '';
  return [',', ';', '\t', '|'].reduce((best, delimiter) => (
    firstLine.split(delimiter).length > firstLine.split(best).length ? delimiter : best
  ), ',');
}

function parseCsv(text, delimiter = detectCsvDelimiter(text)) {
  const rows = []; let row = []; let field = ''; let quoted = false;
  for (let index = 0; index < text.length; index += 1) {
    const character = text[index]; const next = text[index + 1];
    if (character === '"' && quoted && next === '"') { field += '"'; index += 1; }
    else if (character === '"') quoted = !quoted;
    else if (character === delimiter && !quoted) { row.push(field.trim()); field = ''; }
    else if ((character === '\n' || character === '\r') && !quoted) {
      if (character === '\r' && next === '\n') index += 1;
      row.push(field.trim()); if (row.some((value) => value)) rows.push(row); row = []; field = '';
    } else field += character;
  }
  row.push(field.trim()); if (row.some((value) => value)) rows.push(row);
  return rows;
}

function findColumn(headers, candidates) {
  const normalized = headers.map((header) => header.toLowerCase().replace(/[^a-z0-9]/g, ''));
  const position = normalized.findIndex((header) => candidates.includes(header));
  return position < 0 ? -1 : position;
}

function sampleSeries(series, maximumPoints = 1200) {
  if (series.length <= maximumPoints) return series;
  const step = (series.length - 1) / (maximumPoints - 1);
  return Array.from({ length: maximumPoints }, (_, index) => series[Math.round(index * step)]);
}

function renderCsvAnalysis(filename, headers, rows) {
  const result = $('#csv-analysis-result');
  const summary = $('#csv-analysis-summary');
  const dateIndex = findColumn(headers, ['date', 'datetime', 'timestamp', 'time']);
  const valueIndex = findColumn(headers, ['adjustedclose', 'adjclose', 'close', 'price', 'value', 'nav']);
  const symbolIndex = findColumn(headers, ['symbol', 'ticker', 'asset', 'security']);
  const numericColumns = headers.filter((_, index) => rows.some((row) => Number.isFinite(Number(String(row[index] || '').replace(/,/g, '')))));
  summary.innerHTML = [
    ['File', filename], ['Rows detected', rows.length], ['Columns', headers.length],
    ['Available fields', headers.join(', ')], ['Numeric columns', numericColumns.join(', ') || 'None detected'],
  ].map(([label, value]) => `<div class="result-row"><span>${escapeHtml(label)}</span><strong>${escapeHtml(value)}</strong></div>`).join('');
  const previewHeaders = headers.slice(0, 8); const previewRows = rows.slice(0, 8);
  $('#csv-analysis-table thead').innerHTML = `<tr>${previewHeaders.map((header) => `<th>${escapeHtml(header)}</th>`).join('')}</tr>`;
  $('#csv-analysis-table tbody').innerHTML = previewRows.map((row) => `<tr>${previewHeaders.map((_, index) => `<td>${escapeHtml(row[index] || '')}</td>`).join('')}</tr>`).join('');
  if (dateIndex >= 0 && valueIndex >= 0) {
    let series = rows.map((row) => ({ date: row[dateIndex], value: Number(String(row[valueIndex] || '').replace(/,/g, '')), symbol: row[symbolIndex] || '' }))
      .filter((point) => !Number.isNaN(new Date(point.date).getTime()) && Number.isFinite(point.value))
      .sort((left, right) => new Date(left.date) - new Date(right.date));
    let selectedSymbol = '';
    if (symbolIndex >= 0) {
      const counts = series.reduce((total, point) => { total[point.symbol] = (total[point.symbol] || 0) + 1; return total; }, {});
      selectedSymbol = Object.entries(counts).sort((left, right) => right[1] - left[1])[0]?.[0] || '';
      series = series.filter((point) => point.symbol === selectedSymbol);
    }
    const chartSeries = sampleSeries(series);
    if (chartSeries.length >= 2) {
      drawChart('#csv-analysis-chart', chartSeries);
      summary.insertAdjacentHTML('beforeend', `<div class="result-row"><span>Chart series</span><strong>${escapeHtml(selectedSymbol || headers[valueIndex])}: ${series.length.toLocaleString()} points${chartSeries.length < series.length ? ` (sampled to ${chartSeries.length.toLocaleString()})` : ''}</strong></div>`);
    } else $('#csv-analysis-chart').innerHTML = '<div class="chart-empty">A compatible price series needs at least two valid dated rows.</div>';
  } else $('#csv-analysis-chart').innerHTML = '<div class="chart-empty">No chart created. Add a Date column and a Close, Adjusted Close, Price, Value, or NAV column to view a series.</div>';
  result.hidden = false;
}

$('#csv-analysis-form').addEventListener('submit', async (event) => {
  event.preventDefault();
  const file = $('#csv-analysis-file').files[0]; const message = $('#csv-analysis-message'); const button = $('#csv-analysis-button');
  if (!file) { message.className = 'form-message error'; message.textContent = 'Choose a CSV file first.'; return; }
  if (file.size > CSV_ANALYSIS_MAX_MB * 1024 * 1024) { message.className = 'form-message error'; message.textContent = `For browser performance, use a CSV of ${CSV_ANALYSIS_MAX_MB} MB or smaller. Filter or split larger files first.`; return; }
  button.disabled = true; message.className = 'form-message'; message.textContent = 'Analysing your CSV locally...';
  try {
    const parsed = parseCsv(await file.text());
    if (parsed.length < 2) throw new Error('The CSV needs a header row and at least one data row.');
    const headers = parsed[0]; const rows = parsed.slice(1).filter((row) => row.length === headers.length);
    if (!headers.length || !rows.length) throw new Error('No usable rows were found in this CSV.');
    renderCsvAnalysis(file.name, headers, rows); message.className = 'form-message success'; message.textContent = 'CSV analysis completed. The file was not sent to the server or used for training.';
  } catch (error) { message.className = 'form-message error'; message.textContent = error.message; }
  finally { button.disabled = false; }
});

function currentAssets() {
  return $$('.allocation-row').map((row) => ({
    ticker: row.querySelector('[data-ticker]').value.trim().toUpperCase(),
    weight: Number(row.querySelector('[data-weight]').value) || 0,
  })).filter((asset) => asset.ticker);
}

function renderAllocation() {
  const assets = currentAssets();
  const total = assets.reduce((sum, item) => sum + item.weight, 0);
  let cursor = 0;
  const segments = assets.map((asset, index) => {
    const start = cursor;
    cursor += total ? (asset.weight / total) * 360 : 0;
    return `${colors[index % colors.length]} ${start}deg ${cursor}deg`;
  });
  $('#allocation-chart').style.background = segments.length ? `conic-gradient(${segments.join(',')})` : '#21372a';
  $('#allocation-total').textContent = `${total.toFixed(0)}%`;
  $('#allocation-legend').innerHTML = assets.length ? assets.map((asset, index) => `<button type="button" class="legend-row" data-allocation-index="${index}" aria-label="Edit allocation for ${escapeHtml(asset.ticker)}"><span><i class="legend-dot" style="background:${colors[index % colors.length]}"></i>${escapeHtml(asset.ticker)}</span><b>${asset.weight.toFixed(1)}%</b></button>`).join('') : '<span class="empty-inline">No target weights entered.</span>';
  $$('#allocation-legend [data-allocation-index]').forEach((button) => button.addEventListener('click', () => {
    showView('analysis');
    $$('.allocation-row').filter((row) => row.querySelector('[data-ticker]').value.trim())[Number(button.dataset.allocationIndex)]?.querySelector('[data-weight]')?.focus();
  }));
}

function addAsset(asset = { ticker: '', weight: '' }) {
  const row = document.createElement('div');
  row.className = 'allocation-row';
  row.innerHTML = `<input data-ticker aria-label="Asset ticker" maxlength="10" placeholder="Ticker" value="${escapeHtml(asset.ticker)}"><input data-weight aria-label="Asset target weight percentage" type="number" min="0" max="100" step="0.1" placeholder="Weight %" value="${asset.weight}"><button class="remove-button" type="button" aria-label="Remove asset">x</button>`;
  row.querySelectorAll('input').forEach((input) => input.addEventListener('input', renderAllocation));
  row.querySelector('button').addEventListener('click', () => { row.remove(); renderAllocation(); });
  $('#allocation-rows').append(row);
}

sampleAssets.forEach(addAsset);
renderAllocation();
$('#add-asset').addEventListener('click', () => addAsset());

function portfolioPayload() {
  const assets = currentAssets();
  const total = assets.reduce((sum, item) => sum + item.weight, 0);
  if (!assets.length || Math.abs(total - 100) > 0.01) throw new Error('Add one or more assets and make target weights total exactly 100%.');
  const start = $('#analysis-start').value;
  const end = $('#analysis-end').value;
  if (!start || !end || start >= end) throw new Error('Choose a valid start date before the end date.');
  return {
    tickers: assets.map((asset) => asset.ticker),
    weights: Object.fromEntries(assets.map((asset) => [asset.ticker, asset.weight / 100])),
    start_date: start,
    end_date: end,
    initial_investment: Number($('#analysis-capital').value),
  };
}

function valueRows(rawValues) {
  return rawValues.map((item) => ({ date: String(item.datadate ?? item.index ?? item.date ?? ''), value: Number(item.value ?? item.portfolio_values ?? 0) })).filter((item) => item.date && Number.isFinite(item.value));
}

function filterValues(values) {
  if (portfolioState.period === 'ALL' || values.length < 2) return values;
  const days = { '1M': 31, '3M': 92, '6M': 184, '1Y': 366 }[portfolioState.period];
  const last = new Date(values[values.length - 1].date).getTime();
  return values.filter((item) => new Date(item.date).getTime() >= last - days * 86400000);
}

function drawChart(containerSelector, values) {
  const container = $(containerSelector);
  const data = filterValues(values);
  if (data.length < 2) { container.innerHTML = '<div class="chart-empty">No compatible portfolio value series is available for this period.</div>'; return; }
  const width = 900, height = 270, pad = { top: 18, right: 20, bottom: 32, left: 64 };
  const min = Math.min(...data.map((item) => item.value));
  const max = Math.max(...data.map((item) => item.value));
  const range = max - min || 1;
  const point = (item, index) => ({ x: pad.left + index * ((width - pad.left - pad.right) / (data.length - 1)), y: pad.top + (max - item.value) * ((height - pad.top - pad.bottom) / range) });
  const points = data.map(point);
  const polyline = points.map((item) => `${item.x.toFixed(2)},${item.y.toFixed(2)}`).join(' ');
  const area = `${pad.left},${height - pad.bottom} ${polyline} ${points[points.length - 1].x},${height - pad.bottom}`;
  const ticks = [0, .5, 1].map((ratio) => { const y = pad.top + ratio * (height - pad.top - pad.bottom); const value = max - ratio * range; return `<g><line x1="${pad.left}" x2="${width - pad.right}" y1="${y}" y2="${y}" stroke="#20352a" stroke-width="1"/><text x="4" y="${y + 4}" fill="#92a397" font-size="10">${money(value)}</text></g>`; }).join('');
  container.innerHTML = `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="Portfolio value over time"><defs><linearGradient id="portfolioFill" x1="0" x2="0" y1="0" y2="1"><stop offset="0%" stop-color="#31d78a" stop-opacity=".26"/><stop offset="100%" stop-color="#31d78a" stop-opacity="0"/></linearGradient></defs>${ticks}<polygon points="${area}" fill="url(#portfolioFill)"/><polyline points="${polyline}" fill="none" stroke="#31d78a" stroke-width="2.5" stroke-linejoin="round" stroke-linecap="round"/><line id="chart-guide" x1="0" x2="0" y1="${pad.top}" y2="${height - pad.bottom}" stroke="#8ddfb0" opacity="0"/></svg>`;
  const svg = container.querySelector('svg'); const guide = svg.querySelector('#chart-guide'); const tooltip = $('#chart-tooltip');
  if (containerSelector === '#performance-chart' || containerSelector === '#analysis-chart') {
    const controls = document.createElement('div');
    controls.className = 'chart-zoom-controls';
    controls.innerHTML = '<button type="button" data-zoom="in" aria-label="Zoom in on recent chart data">Zoom in</button><button type="button" data-zoom="reset">Reset zoom</button>';
    controls.querySelector('[data-zoom="in"]').addEventListener('click', () => drawChart(containerSelector, data.slice(-Math.max(2, Math.ceil(data.length / 2)))));
    controls.querySelector('[data-zoom="reset"]').addEventListener('click', () => drawChart(containerSelector, portfolioState.values));
    container.append(controls);
  }
  svg.addEventListener('mousemove', (event) => { const box = svg.getBoundingClientRect(); const x = (event.clientX - box.left) * width / box.width; const index = Math.max(0, Math.min(data.length - 1, Math.round((x - pad.left) / (width - pad.left - pad.right) * (data.length - 1)))); const selected = points[index]; guide.setAttribute('x1', selected.x); guide.setAttribute('x2', selected.x); guide.setAttribute('opacity', '1'); tooltip.hidden = false; tooltip.style.left = `${event.clientX + 12}px`; tooltip.style.top = `${event.clientY + 12}px`; tooltip.innerHTML = `${escapeHtml(data[index].date)}<strong>${money(data[index].value)}</strong>`; });
  svg.addEventListener('mouseleave', () => { guide.setAttribute('opacity', '0'); tooltip.hidden = true; });
}

const indiaCurrency = (value) => Number.isFinite(Number(value))
  ? Number(value).toLocaleString('en-IN', { style: 'currency', currency: 'INR', maximumFractionDigits: 2 })
  : '--';
let indiaSymbols = [];

function indiaMessage(selector, message, error = false) {
  const element = $(selector);
  element.className = error ? 'form-message error' : 'form-message';
  element.textContent = message;
}

function renderIndiaStatus(status) {
  const validation = status.validation || {};
  const provenance = status.provenance || {};
  const quality = validation.quality || {};
  const entries = [
    ['Data source', provenance.provider || 'Not recorded'],
    ['Source detail', provenance.source || 'Not recorded'],
    ['Rows validated', status.row_count],
    ['Observed date range', `${status.date_range.start_date} to ${status.date_range.end_date}`],
    ['Last recorded retrieval', provenance.retrieval_timestamp || 'Not recorded'],
    ['Price adjustment', provenance.adjustment_methodology || 'Not recorded'],
    ['Permission status', provenance.license_permission_status || 'unverified'],
    ['CSV validation', validation.valid ? 'Passed' : 'Failed'],
    ['Training ready', status.training_ready ? 'Yes' : 'No'],
    ['Data quality', quality ? `Completeness ${quality.completeness}% | accuracy ${quality.accuracy}% | duplicates ${validation.duplicate_rows}` : 'No quality report'],
    ['Validation issues', (validation.issues || []).join('; ') || 'None'],
    ['Training blockers', (validation.training_readiness_reasons || []).join('; ') || 'None'],
  ];
  $('#india-data-status').innerHTML = entries.map(([label, value]) => `<div class="result-row"><span>${escapeHtml(label)}</span><strong>${escapeHtml(value)}</strong></div>`).join('');
  $('#india-backtest-status').textContent = status.training_ready
    ? 'Dataset readiness checks pass, but an India backtest evaluator is not currently exposed. No saved synthetic PPO model is used for India.'
    : 'India environment backtesting is unavailable until the dataset passes its readiness requirements. No synthetic PPO model is used for India.';
}

function renderIndiaSymbolOptions(symbols) {
  indiaSymbols = symbols;
  const priceSelect = $('#india-symbol');
  const analyticsSelect = $('#india-analytics-symbols');
  const entries = symbols.map((item) => `<option value="${escapeHtml(item.symbol)}">${escapeHtml(item.symbol)} (${item.row_count} rows)</option>`).join('');
  priceSelect.innerHTML = entries;
  const mostComplete = [...symbols].sort((left, right) => right.row_count - left.row_count)[0];
  if (mostComplete) priceSelect.value = mostComplete.symbol;
  analyticsSelect.innerHTML = symbols.map((item) => `<option value="${escapeHtml(item.symbol)}"${item.row_count < 3 ? ' disabled' : ''}>${escapeHtml(item.symbol)} (${item.row_count} rows)</option>`).join('');
  const capable = symbols.filter((item) => item.row_count >= 3);
  capable.slice(0, 2).forEach((item) => {
    const option = [...analyticsSelect.options].find((candidate) => candidate.value === item.symbol);
    if (option) option.selected = true;
  });
  renderIndiaDateBounds();
}

function renderIndiaDateBounds() {
  const symbol = $('#india-symbol').value;
  const selected = indiaSymbols.find((item) => item.symbol === symbol);
  if (!selected) return;
  $('#india-start').min = selected.start_date;
  $('#india-start').max = selected.end_date;
  $('#india-end').min = selected.start_date;
  $('#india-end').max = selected.end_date;
  $('#india-start').value = selected.start_date;
  $('#india-end').value = selected.end_date;
}

async function loadIndiaData() {
  indiaMessage('#india-message', 'Loading local India status and available symbols...');
  try {
    const [status, symbolResult] = await Promise.all([
      request('/api/india/status'),
      request('/api/india/symbols'),
    ]);
    renderIndiaStatus(status);
    renderIndiaSymbolOptions(symbolResult.symbols || []);
    indiaMessage('#india-message', `${symbolResult.symbols.length} symbols have local price records. No provider or US-market database was queried.`);
    await loadIndiaFundamentalsSymbols();
    try {
      const backtest = await request('/api/india/portfolio/backtest/status');
      if (backtest.available) $('#india-backtest-status').textContent = backtest.message;
      else $('#india-backtest-status').textContent = backtest.message;
    } catch (error) {
      $('#india-backtest-status').textContent = `India backtest status unavailable: ${error.message}`;
    }
  } catch (error) {
    indiaMessage('#india-message', error.message, true);
    $('#india-data-status').innerHTML = `<span class="empty-inline">${escapeHtml(error.message)}</span>`;
    $('#india-symbol').innerHTML = '';
    $('#india-analytics-symbols').innerHTML = '';
  }
}

async function loadIndiaPrices() {
  const symbol = $('#india-symbol').value;
  const start = $('#india-start').value;
  const end = $('#india-end').value;
  if (!symbol || !start || !end || start > end) {
    indiaMessage('#india-price-message', 'Choose an available symbol and a date range within its recorded dates.', true);
    return;
  }
  indiaMessage('#india-price-message', 'Loading actual local India price rows...');
  try {
    const query = new URLSearchParams({ symbol, start_date: start, end_date: end });
    const data = await request(`/api/india/prices?${query}`);
    const rows = data.prices || [];
    if (!rows.length) throw new Error('No price rows were returned for these dates.');
    $('#india-price-table tbody').innerHTML = rows.map((row) => `<tr><td>${escapeHtml(row.Date)}</td><td>${indiaCurrency(row.Open)}</td><td>${indiaCurrency(row.High)}</td><td>${indiaCurrency(row.Low)}</td><td>${indiaCurrency(row.Close)}</td><td>${indiaCurrency(row['Adjusted Close'])}</td><td>${Number(row.Volume).toLocaleString('en-IN')}</td></tr>`).join('');
    drawIndiaChart('#india-price-chart', rows.map((row) => ({ date: row.Date, value: Number(row.Close) })));
    indiaMessage('#india-price-message', `${rows.length} observed rows for ${data.symbol}, ${data.start_date} to ${data.end_date}. Prices are taken directly from the validated India CSV.`);
  } catch (error) {
    $('#india-price-table tbody').innerHTML = '<tr><td colspan="7" class="empty-cell">No India price rows loaded.</td></tr>';
    $('#india-price-chart').innerHTML = `<div class="chart-empty">${escapeHtml(error.message)}</div>`;
    indiaMessage('#india-price-message', error.message, true);
  }
}

function drawIndiaChart(selector, values) {
  const container = $(selector);
  if (values.length < 2) {
    container.innerHTML = '<div class="chart-empty">At least two actual observations are needed to draw a price chart.</div>';
    return;
  }
  const data = sampleSeries(values);
  const width = 900, height = 270, pad = { top: 18, right: 20, bottom: 32, left: 76 };
  const min = Math.min(...data.map((item) => item.value));
  const max = Math.max(...data.map((item) => item.value));
  const range = max - min || 1;
  const points = data.map((item, index) => ({
    x: pad.left + index * ((width - pad.left - pad.right) / (data.length - 1)),
    y: pad.top + (max - item.value) * ((height - pad.top - pad.bottom) / range),
  }));
  const polyline = points.map((point) => `${point.x.toFixed(2)},${point.y.toFixed(2)}`).join(' ');
  const ticks = [0, .5, 1].map((ratio) => {
    const y = pad.top + ratio * (height - pad.top - pad.bottom);
    return `<g><line x1="${pad.left}" x2="${width - pad.right}" y1="${y}" y2="${y}" stroke="#20352a"/><text x="4" y="${y + 4}" fill="#92a397" font-size="10">${escapeHtml(indiaCurrency(max - ratio * range))}</text></g>`;
  }).join('');
  container.innerHTML = `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="Indian stock close price in rupees"><title>Actual India close prices from local CSV</title>${ticks}<polyline points="${polyline}" fill="none" stroke="#31d78a" stroke-width="2.5"/></svg>`;
}

async function loadIndiaAnalytics() {
  const message = $('#india-analytics-message');
  const symbols = [...$('#india-analytics-symbols').selectedOptions].map((option) => option.value);
  if (!symbols.length) {
    indiaMessage('#india-analytics-message', 'Select at least one symbol with three or more recorded rows.', true);
    return;
  }
  const start = $('#india-start').value;
  const end = $('#india-end').value;
  if (!start || !end || start >= end) {
    indiaMessage('#india-analytics-message', 'Choose a start date before the end date.', true);
    return;
  }
  const weight = 1 / symbols.length;
  const weights = Object.fromEntries(symbols.map((symbol) => [symbol, weight]));
  message.className = 'form-message';
  message.textContent = 'Calculating equal-weight analytics from actual overlapping adjusted-close prices...';
  try {
    const data = await request('/api/india/portfolio/analytics', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ symbols, weights, start_date: start, end_date: end }),
    });
    const metrics = data.performance;
    $('#india-analytics-result').innerHTML = [
      ['Assets and weights', Object.entries(data.weights).map(([name, value]) => `${name} ${percent(value)}`).join(', ')],
      ['Common price observations', data.observation_count],
      ['Initial investment', indiaCurrency(metrics.initial_investment)],
      ['Ending value', indiaCurrency(metrics.current_value)],
      ['Total return', percent(metrics.total_return)],
      ['Annualized return', percent(metrics.annualized_return)],
      ['Annualized volatility', percent(data.risk.annualized_volatility)],
      ['Maximum drawdown', percent(data.risk.maximum_drawdown)],
      ['Price basis', data.price_basis],
    ].map(([label, value]) => `<div class="result-row"><span>${escapeHtml(label)}</span><strong>${escapeHtml(value)}</strong></div>`).join('');
    drawIndiaChart('#india-analytics-chart', data.portfolio_values.map((item) => ({ date: item.date, value: Number(item.value) })));
    indiaMessage('#india-analytics-message', 'Calculated from actual India CSV observations using a fixed equal-weight portfolio. It is not an India-trained RL result.');
  } catch (error) {
    $('#india-analytics-result').innerHTML = `<span class="empty-inline">${escapeHtml(error.message)}</span>`;
    $('#india-analytics-chart').innerHTML = `<div class="chart-empty">${escapeHtml(error.message)}</div>`;
    indiaMessage('#india-analytics-message', error.message, true);
  }
}

async function loadIndiaFundamentalsSymbols() {
  try {
    const result = await request('/api/india/fundamentals');
    const select = $('#india-fundamentals-symbol');
    select.innerHTML = result.symbols.map((symbol) => `<option value="${escapeHtml(symbol)}">${escapeHtml(symbol)}</option>`).join('');
    if (result.symbols.length) await loadIndiaFundamentals();
    if (result.manifest?.limitations?.length) {
      $('#india-fundamentals-message').textContent = `CSV limitations: ${result.manifest.limitations.join(' ')}`;
    }
  } catch (error) {
    $('#india-fundamentals-result').innerHTML = `<span class="empty-inline">${escapeHtml(error.message)}</span>`;
    indiaMessage('#india-fundamentals-message', error.message, true);
  }
}

async function loadIndiaFundamentals() {
  const symbol = $('#india-fundamentals-symbol').value;
  if (!symbol) return;
  try {
    const result = await request(`/api/india/fundamentals?symbol=${encodeURIComponent(symbol)}`);
    const columns = ['Symbol', 'Reporting Period', 'Reporting Date', 'Currency', 'Units', 'Revenue', 'Net Profit', 'EPS', 'Source', 'Provenance Status'];
    const header = `<thead><tr>${columns.map((column) => `<th>${escapeHtml(column)}</th>`).join('')}</tr></thead>`;
    const body = result.records.map((record) => `<tr>${columns.map((column) => `<td>${escapeHtml(record[column] ?? '--')}</td>`).join('')}</tr>`).join('');
    $('#india-fundamentals-result').innerHTML = `<table>${header}<tbody>${body}</tbody></table>`;
    indiaMessage('#india-fundamentals-message', `${result.record_count} existing fundamentals record(s). Source values are unverified and missing financial fields remain blank.`);
  } catch (error) {
    $('#india-fundamentals-result').innerHTML = `<span class="empty-inline">${escapeHtml(error.message)}</span>`;
    indiaMessage('#india-fundamentals-message', error.message, true);
  }
}

$('#india-symbol').addEventListener('change', renderIndiaDateBounds);
$('#india-load-prices').addEventListener('click', loadIndiaPrices);
$('#india-run-analytics').addEventListener('click', loadIndiaAnalytics);
$('#india-load-fundamentals').addEventListener('click', loadIndiaFundamentals);
$('#india-fundamentals-symbol').addEventListener('change', loadIndiaFundamentals);
$('#india-refresh').addEventListener('click', loadIndiaData);

function renderRisk(risk) {
  const values = [['Volatility', percent(risk?.annualized_volatility)], ['Sharpe ratio', number(risk?.sharpe_ratio)], ['Max drawdown', percent(risk?.maximum_drawdown)], ['CVaR', percent(risk?.cvar)]];
  $('#risk-summary').innerHTML = values.map(([label, value]) => `<div><dt>${label}</dt><dd>${value}</dd></div>`).join('');
}

function renderPerformanceMetrics(performance) {
  const values = [['Current value', money(performance.current_value)], ['Total return', percent(performance.total_return)], ['Annualized return', percent(performance.annualized_return)]];
  $('#performance-metrics').innerHTML = values.map(([label, value]) => `<article><p>${label}</p><strong>${value}</strong></article>`).join('');
}

function renderAssets() {
  const assets = [...portfolioState.assets].sort((left, right) => { const key = portfolioState.sort.key; const a = key === 'asset' ? String(left.asset) : Number(left[key] ?? 0); const b = key === 'asset' ? String(right.asset) : Number(right[key] ?? 0); const result = a > b ? 1 : a < b ? -1 : 0; return portfolioState.sort.ascending ? result : -result; });
  const body = $('#asset-table tbody');
  body.innerHTML = assets.length ? assets.map((asset) => `<tr><td>${escapeHtml(asset.asset)}</td><td>${percent(asset.weight)}</td><td>${percent(asset.total_return)}</td><td>${percent(asset.annualized_volatility)}</td></tr>`).join('') : '<tr><td colspan="4" class="empty-cell">No asset analytics loaded.</td></tr>';
}

async function loadPortfolio() {
  const message = $('#form-message');
  try {
    const payload = portfolioPayload();
    message.className = 'form-message'; message.textContent = 'Loading stored historical data and calculating portfolio analytics...';
    const options = { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) };
    const [performance, risk, assets] = await Promise.all([request('/portfolio/performance', options), request('/portfolio/risk', options), request('/portfolio/assets', options)]);
    portfolioState.values = valueRows(performance.portfolio_values || []); portfolioState.risk = risk;
    portfolioState.assets = (assets.metrics || []).map((asset) => ({ asset: asset.tic ?? asset.index ?? asset.asset ?? '--', weight: payload.weights[asset.tic ?? asset.index ?? asset.asset] ?? 0, total_return: asset.total_return, annualized_volatility: asset.annualized_volatility }));
    drawChart('#analysis-chart', portfolioState.values); drawChart('#performance-chart', portfolioState.values); renderRisk(risk); renderPerformanceMetrics(performance); renderAssets();
    $('#performance-caption').textContent = `Stored historical portfolio values from ${payload.start_date} to ${payload.end_date}.`;
    $('#chart-range').textContent = `${portfolioState.values.length} observations`;
    $('#export-portfolio').disabled = false;
    message.textContent = 'Portfolio analytics loaded from existing backend data.';
    showView('analysis');
  } catch (error) { message.className = 'form-message error'; message.textContent = error.message; }
}

$('#allocation-form').addEventListener('submit', (event) => { event.preventDefault(); loadPortfolio(); });
$$('#period-filters button').forEach((button) => button.addEventListener('click', () => { portfolioState.period = button.dataset.period; $$('#period-filters button').forEach((item) => item.classList.toggle('active', item === button)); drawChart('#performance-chart', portfolioState.values); drawChart('#analysis-chart', portfolioState.values); }));
$$('#asset-table th').forEach((header) => header.addEventListener('click', () => { const key = header.dataset.sort; portfolioState.sort.ascending = portfolioState.sort.key === key ? !portfolioState.sort.ascending : true; portfolioState.sort.key = key; renderAssets(); }));

$('#export-portfolio').addEventListener('click', () => { const rows = [['date', 'portfolio_value'], ...portfolioState.values.map((item) => [item.date, item.value])]; const content = rows.map((row) => row.join(',')).join('\n'); const link = document.createElement('a'); link.href = URL.createObjectURL(new Blob([content], { type: 'text/csv' })); link.download = 'portfolio-performance.csv'; link.click(); URL.revokeObjectURL(link.href); });

async function loadPpoValidation() {
  const message = $('#ppo-validation-message'); const button = $('#load-ppo-validation');
  button.disabled = true; message.className = 'form-message'; message.textContent = 'Loading deterministic PPO validation and benchmark results...';
  try {
    const url = selectedPpoRunId ? `/api/ppo/runs/${encodeURIComponent(selectedPpoRunId)}/validation` : '/api/ppo/validation';
    const data = await request(url); const strategies = data.evaluation?.strategies;
    if (!strategies?.['Synthetic PPO']) throw new Error('The saved evaluation did not include the expected PPO metrics.');
    const ppo = strategies['Synthetic PPO'];
    $('#ppo-nav').textContent = money(ppo.final_portfolio_value); $('#equal-nav').textContent = money(strategies['Equal-weight']?.final_portfolio_value); $('#buyhold-nav').textContent = money(strategies['SPY buy-and-hold']?.final_portfolio_value); $('#ppo-cost').textContent = money(ppo.total_transaction_costs);
    $('#ppo-comparison').innerHTML = Object.entries(strategies).map(([name, metrics]) => `<div class="result-row"><span>${escapeHtml(name)}</span><strong>${money(metrics.final_portfolio_value)} | ${percent(metrics.cumulative_return)} | Sharpe ${number(metrics.sharpe_ratio)}</strong></div>`).join('');
    $('#ppo-weights').innerHTML = Object.entries(ppo.ending_weights || {}).sort((a, b) => b[1] - a[1]).map(([ticker, weight]) => `<div class="result-row"><span>${escapeHtml(ticker)}</span><strong>${percent(weight)}</strong></div>`).join('') || '<span class="empty-inline">No final allocation was returned.</span>';
    $('#ppo-scenario').textContent = `Scenario ${data.scenario_id} | seed ${data.scenario_seed} | ${data.steps} decisions`;
    $('#ppo-validation-results').hidden = false;
    $('#overview-nav').textContent = money(ppo.final_portfolio_value); $('#overview-return').textContent = percent(ppo.cumulative_return); $('#overview-sharpe').textContent = number(ppo.sharpe_ratio); $('#overview-drawdown').textContent = percent(ppo.maximum_drawdown);
    $('#overview-source').textContent = `Synthetic evaluation: ${data.scenario_id}`;
    $('#agent-summary').innerHTML = `<div class="summary-row"><span>PPO vs equal-weight NAV</span><b>${money(ppo.final_portfolio_value)} / ${money(strategies['Equal-weight']?.final_portfolio_value)}</b></div><div class="summary-row"><span>Transaction costs</span><b>${money(ppo.total_transaction_costs)}</b></div><div class="summary-row"><span>Evaluation decisions</span><b>${data.steps}</b></div>`;
    $('#rebalancing-summary').innerHTML = `<div class="summary-row"><span>One-way turnover</span><b>${number(ppo.portfolio_turnover)}</b></div><div class="summary-row"><span>Final allocation</span><b>${Object.keys(ppo.ending_weights || {}).length} assets</b></div>`;
    message.textContent = 'Saved PPO validation results loaded.';
  } catch (error) { message.className = 'form-message error'; message.textContent = error.message; } finally { button.disabled = false; }
}

$('#load-ppo-validation').addEventListener('click', loadPpoValidation);
$('#load-overview').addEventListener('click', loadPpoValidation);

async function pollTraining(runId) {
  const job = await request(`/api/ppo/runs/${encodeURIComponent(runId)}`);
  if (job.state === 'running') { $('#ppo-validation-message').textContent = 'Synthetic PPO training is running. Keep the server open; results load automatically after completion.'; window.setTimeout(() => pollTraining(runId).catch(trainingError), 2000); return; }
  $('#train-synthetic-ppo').disabled = false; $('#train-synthetic-ppo').textContent = 'Train synthetic PPO';
  if (job.state === 'completed') { selectedPpoRunId = runId; $('#ppo-validation-message').textContent = 'Training completed. Loading validation results...'; loadPpoValidation(); return; }
  throw new Error(job.log_tail || 'Synthetic PPO training did not complete.');
}
function trainingError(error) { $('#train-synthetic-ppo').disabled = false; $('#train-synthetic-ppo').textContent = 'Train synthetic PPO'; $('#ppo-validation-message').className = 'form-message error'; $('#ppo-validation-message').textContent = error.message || 'Synthetic PPO training failed.'; }
$('#train-synthetic-ppo').addEventListener('click', async () => { const button = $('#train-synthetic-ppo'); button.disabled = true; button.textContent = 'Starting...'; $('#ppo-validation-message').textContent = 'Creating an isolated synthetic-only PPO experiment...'; try { const job = await request('/api/ppo/runs', { method: 'POST' }); selectedPpoRunId = job.run_id; button.textContent = 'Training...'; await pollTraining(job.run_id); } catch (error) { trainingError(error); } });

$('#synthetic-form').addEventListener('submit', async (event) => { event.preventDefault(); const message = $('#synthetic-message'); message.className = 'form-message'; message.textContent = 'Generating scenario...'; try { const seed = encodeURIComponent($('#synthetic-seed').value); const sessions = encodeURIComponent($('#synthetic-sessions').value); const data = await request(`/api/synthetic/preview?seed=${seed}&sessions=${sessions}`); $('#synthetic-result').className = 'result-list'; $('#synthetic-result').innerHTML = [['Seed', data.seed], ['Sessions', data.sessions], ['Bull / bear / sideways', `${data.regime_counts.bull} / ${data.regime_counts.bear} / ${data.regime_counts.sideways}`], ['Benchmark growth', `${data.benchmark_growth}x`], ['VIX start / end', `${data.vix_start} / ${data.vix_end}`], ['Assets', data.assets.join(', ')]].map(([label, value]) => `<div class="result-row"><span>${label}</span><strong>${escapeHtml(value)}</strong></div>`).join(''); message.textContent = 'Synthetic scenario generated in memory. No model was trained.'; } catch (error) { message.className = 'form-message error'; message.textContent = error.message; } });

async function refreshDashboard() {
  $('#api-status').textContent = 'Refreshing'; $('#api-status').classList.remove('online');
  try { const status = await request('/api/status'); $('#api-status').textContent = `API online - ${status.mode}`; $('#api-status').classList.add('online'); } catch (error) { $('#api-status').textContent = 'API unavailable'; }
  await loadIndiaData();
}
$('#refresh-dashboard').addEventListener('click', refreshDashboard); refreshDashboard();
