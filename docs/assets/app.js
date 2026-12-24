// DE-LU fair value — charts and interaction.
// Plain ES module, no dependencies. All numbers come from assets/data.json,
// which scripts/build_site_data.py writes from the pipeline's own outputs.

const SVG_NS = 'http://www.w3.org/2000/svg';
const HOUR = 3600e3;
const DAY = 24 * HOUR;
const MON = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
const MINUS = '\u2212';

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

function S(tag, attrs = {}, parent) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (parent) parent.appendChild(node);
  return node;
}

function H(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text != null) node.textContent = text;
  return node;
}

// ── Formatting ──────────────────────────────────────────────

const num = (v, d = 2) => (v < 0 ? MINUS : '') + Math.abs(v).toFixed(d);
const signed = (v, d = 2) => (v > 0 ? '+' : v < 0 ? MINUS : '') + Math.abs(v).toFixed(d);
// Decimals for a forecast and its gap to the market: two, or as many as it takes for a
// gap that is not zero to stop reading as 0.00 (the data file carries four).
const gapDecimals = (v) => [2, 3, 4].find((d) => Number(Math.abs(v).toFixed(d)) !== 0) ?? 2;
const int = new Intl.NumberFormat('en-US');
const gw = (mw) => (mw / 1000).toFixed(1);
const hh = (d) => String(d.getUTCHours()).padStart(2, '0') + ':00';
const dayShort = (d) => `${d.getUTCDate()} ${MON[d.getUTCMonth()]}`;
const dayLong = (d) => `${dayShort(d)} ${d.getUTCFullYear()}`;
const stamp = (d) => `${dayLong(d)}, ${hh(d)} UTC`;

// ── Scales ──────────────────────────────────────────────────

const lin = (d0, d1, r0, r1) => (v) => r0 + ((v - d0) / (d1 - d0 || 1)) * (r1 - r0);

function niceStep(span, target) {
  const raw = (span || 1) / target;
  const pow = 10 ** Math.floor(Math.log10(raw));
  const m = raw / pow;
  return (m < 1.5 ? 1 : m < 3 ? 2 : m < 7 ? 5 : 10) * pow;
}

// Domain that hugs the data. An end snaps to a round tick when one is close,
// otherwise it keeps a small margin. Ticks are the round values inside.
function fitDomain(min, max, target = 5) {
  const span = max - min || 1;
  const step = niceStep(span, target);
  const pad = span * 0.06;
  const below = Math.floor(min / step) * step;
  const above = Math.ceil(max / step) * step;
  const lo = min - below <= step * 0.35 ? below : min - pad;
  const hi = above - max <= step * 0.35 ? above : max + pad;
  const ticks = [];
  for (let k = Math.ceil(lo / step - 1e-9); k * step <= hi + step * 1e-9; k++) ticks.push(k * step);
  const decimals = Number.isInteger(step) ? 0 : Number.isInteger(step * 10) ? 1 : 2;
  return { lo, hi, step, ticks, decimals };
}

// ── Signal rule (main.py and src/prompt_curve_signal.py) ────

function signalOf(diff, threshold) {
  if (threshold > 0) return diff > threshold ? 'long' : diff < -threshold ? 'short' : 'hold';
  return diff > 0 ? 'long' : 'short';
}
const SIGNAL_TEXT = { long: 'Long power', short: 'Short power', hold: 'Hold' };
const SIGNAL_ICON = { long: '#i-up', short: '#i-down', hold: '#i-flat' };

// ── Tooltip ─────────────────────────────────────────────────

function fillTip(tip, title, rows, foot) {
  tip.replaceChildren(H('div', 'tip-title', title));
  for (const row of rows) {
    if (row === 'sep') { tip.appendChild(H('div', 'tip-sep')); continue; }
    const line = H('div', 'tip-row');
    line.appendChild(H('span', `k ${row.key || 'none'}`));
    line.appendChild(H('span', null, row.label));
    line.appendChild(H('b', null, row.value));
    tip.appendChild(line);
  }
  if (foot) tip.appendChild(H('div', 'tip-foot', foot));
}

function placeTip(tip, host, px, py) {
  tip.hidden = false;
  const tw = tip.offsetWidth;
  const th = tip.offsetHeight;
  const hw = host.clientWidth;
  let left = px + 14;
  if (left + tw > hw) left = px - 14 - tw;
  left = clamp(left, 0, Math.max(0, hw - tw));
  const top = clamp(py - th / 2, 0, Math.max(0, host.clientHeight - th));
  tip.style.transform = `translate(${Math.round(left)}px, ${Math.round(top)}px)`;
}

// ── Boot ────────────────────────────────────────────────────

initTheme();

fetch('assets/data.json')
  .then((r) => { if (!r.ok) throw new Error(`data.json: ${r.status}`); return r.json(); })
  .then(start)
  .catch((err) => {
    console.error(err);
    const box = $('#chart-price');
    if (box) box.appendChild(H('p', 'noscript', 'The chart data could not be loaded. Reload the page to try again.'));
  });

function initTheme() {
  const root = document.documentElement;
  const btn = $('#theme-toggle');
  const current = () => root.dataset.theme || (matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light');
  btn.addEventListener('click', () => {
    const next = current() === 'dark' ? 'light' : 'dark';
    root.dataset.theme = next;
    try { localStorage.setItem('theme', next); } catch (e) { /* private mode */ }
  });
}

function start(data) {
  const T = data.test;
  const N = T.market.length;
  const t0 = Date.parse(T.start);
  const time = (i) => new Date(t0 + i * HOUR);
  const market = T.market;
  const model = T.model;
  const load = T.load;
  const wind = T.wind;
  const solar = T.solar;
  const net = load.map((v, i) => v - wind[i] - solar[i]);
  const diff = model.map((v, i) => v - market[i]);
  const last = N - 1;
  // One hour's forecast and its gap to the market, written with the same number of decimals.
  const gapText = (i) => {
    const d = gapDecimals(diff[i]);
    return { model: num(model[i], d), diff: signed(diff[i], d) };
  };

  let worst = 0;
  for (let i = 1; i < N; i++) if (Math.abs(diff[i]) > Math.abs(diff[worst])) worst = i;

  const state = { start: Math.max(0, N - 168), len: Math.min(168, N), pin: last, thr: 0 };

  // ── Static numbers ────────────────────────────────────────
  const bind = (key, text) => $$(`[data-bind="${key}"]`).forEach((n) => { n.textContent = text; });
  const maeModel = data.meta.mae_model;
  const maeBase = data.meta.mae_baseline;
  bind('mae-model', maeModel.toFixed(2));
  bind('mae-base', maeBase.toFixed(2));
  bind('mae-gain', String(Math.round((1 - maeModel / maeBase) * 100)));
  bind('n-test', int.format(N));
  bind('n-rows', int.format(data.meta.rows_after_cleaning));
  bind('last-when', stamp(time(last)));
  bind('last-market', num(market[last]));
  bind('last-model', gapText(last).model);
  bind('last-diff', gapText(last).diff);
  $$('[data-bar="mae-model"]').forEach((n) => n.style.setProperty('--w', `${((maeModel / maeBase) * 100).toFixed(1)}%`));
  {
    const sig = signalOf(diff[last], 0);
    const v = $('[data-bind="last-verdict"]');
    v.dataset.signal = sig;
    $('use', v).setAttribute('href', SIGNAL_ICON[sig]);
    $('strong', v).textContent = SIGNAL_TEXT[sig];
    $('span', v).textContent = sig === 'long' ? 'forecast above market' : 'forecast below market';
  }

  // ── Hero sparkline ────────────────────────────────────────
  function drawSpark() {
    const box = $('#hero-spark');
    const W = box.clientWidth;
    const Hh = box.clientHeight || 64;
    if (!W) return;
    const i0 = Math.max(0, N - 72);
    let lo = Infinity; let hi = -Infinity;
    for (let i = i0; i <= last; i++) { lo = Math.min(lo, market[i], model[i]); hi = Math.max(hi, market[i], model[i]); }
    const x = lin(i0, last, 2, W - 6);
    const y = lin(lo, hi, Hh - 5, 5);
    const svg = S('svg', { viewBox: `0 0 ${W} ${Hh}`, width: W, height: Hh });
    S('path', { class: 'line mid l-model', d: linePath(model, i0, last, x, y) }, svg);
    S('path', { class: 'line mid l-market', d: linePath(market, i0, last, x, y) }, svg);
    S('circle', { class: 'dot dot-model', cx: x(last), cy: y(model[last]), r: 3.5 }, svg);
    S('circle', { class: 'dot dot-market', cx: x(last), cy: y(market[last]), r: 3.5 }, svg);
    box.replaceChildren(svg);
  }

  function linePath(arr, i0, i1, x, y) {
    let d = '';
    for (let i = i0; i <= i1; i++) d += `${i === i0 ? 'M' : 'L'}${x(i).toFixed(1)} ${y(arr[i]).toFixed(1)}`;
    return d;
  }

  function areaPath(top, bottom, i0, i1, x, y) {
    let d = '';
    for (let i = i0; i <= i1; i++) d += `${i === i0 ? 'M' : 'L'}${x(i).toFixed(1)} ${y(top(i)).toFixed(1)}`;
    for (let i = i1; i >= i0; i--) d += `L${x(i).toFixed(1)} ${y(bottom(i)).toFixed(1)}`;
    return `${d}Z`;
  }

  // ── Time axis ─────────────────────────────────────────────
  function timeTicks(i0, i1, x, minGap) {
    const len = i1 - i0 + 1;
    const mode = len <= 72 ? 'h6' : len <= 24 * 12 ? 'day' : len <= 24 * 75 ? 'week' : 'month';
    const ticks = [];
    for (let i = i0; i <= i1; i++) {
      const d = time(i);
      const h = d.getUTCHours();
      if (mode === 'h6' && h % 6 === 0) ticks.push({ i, label: h === 0 ? dayShort(d) : hh(d), strong: h === 0 });
      else if (mode === 'day' && h === 0) ticks.push({ i, label: dayShort(d), strong: false });
      else if (mode === 'week' && h === 0 && d.getUTCDay() === 1) ticks.push({ i, label: dayShort(d), strong: false });
      else if (mode === 'month' && h === 0 && d.getUTCDate() === 1) ticks.push({ i, label: MON[d.getUTCMonth()], strong: true });
    }
    // A label at the left edge when the first regular tick is far away.
    if (mode !== 'h6' && (!ticks.length || x(ticks[0].i) - x(i0) > minGap)) {
      ticks.unshift({ i: i0, label: dayShort(time(i0)), strong: false, edge: true });
    }
    // Keep labels that have room; strong ones first.
    const placed = [];
    const fits = (px) => placed.every((q) => Math.abs(q - px) >= minGap);
    for (const pass of [true, false]) {
      for (const t of ticks) {
        if (!!t.strong !== pass) continue;
        const px = x(t.i);
        if (fits(px)) { placed.push(px); t.show = true; }
      }
    }
    return ticks;
  }

  function drawTimeAxis(svg, ticks, x, yBase, left, right) {
    S('line', { class: 'axisline', x1: left, x2: right, y1: yBase, y2: yBase }, svg);
    for (const t of ticks) {
      const px = x(t.i);
      if (!t.edge) S('line', { class: 'tickmark', x1: px, x2: px, y1: yBase, y2: yBase + (t.show ? 5 : 3) }, svg);
      if (t.show) {
        const anchor = t.edge || px < left + 24 ? 'start' : px > right - 24 ? 'end' : 'middle';
        const text = S('text', { x: px, y: yBase + 18, 'text-anchor': anchor, class: t.strong ? 'strong-tick' : '' }, svg);
        text.textContent = t.label;
      }
    }
  }

  // ── Explorer ──────────────────────────────────────────────
  const fig = $('#fig-explorer');
  const priceBox = $('#chart-price');
  const fundBox = $('#chart-fund');
  const tip = $('#tip');
  const readout = $('#range-readout');
  const tableDetails = $('#explorer-table');
  const M = { l: 42, r: 10, t: 10, b: 26 };
  const ex = { W: 0, x: null, yP: null, yF: null, pH: 0, fH: 0, cross: [] };

  function drawExplorer() {
    const W = priceBox.clientWidth;
    if (!W) return;
    const small = W < 560;
    const pH = small ? 240 : 310;
    const fH = small ? 160 : 200;
    const i0 = state.start;
    const i1 = state.start + state.len - 1;
    const left = M.l;
    const right = W - M.r;
    const x = lin(i0, i1, left, right);
    const perHour = (right - left) / state.len;
    const weight = perHour < 1 ? 'dense' : perHour < 2.5 ? 'medium' : '';
    const ticks = timeTicks(i0, i1, x, small ? 52 : 64);

    // Price panel
    let lo = Infinity; let hi = -Infinity;
    for (let i = i0; i <= i1; i++) { lo = Math.min(lo, market[i], model[i]); hi = Math.max(hi, market[i], model[i]); }
    const pd = fitDomain(lo, hi, small ? 4 : 5);
    const yP = lin(pd.lo, pd.hi, pH - M.b, M.t);
    const svgP = S('svg', { viewBox: `0 0 ${W} ${pH}`, width: W, height: pH, class: weight });
    for (const v of pd.ticks) {
      const py = yP(v);
      if (py > pH - M.b - 1) continue;
      S('line', { class: v === 0 ? 'axisline' : 'gridline', x1: left, x2: right, y1: py, y2: py }, svgP);
    }
    for (const v of pd.ticks) {
      const text = S('text', { x: left - 8, y: yP(v), dy: '0.32em', 'text-anchor': 'end' }, svgP);
      text.textContent = num(v, pd.decimals);
    }
    drawTimeAxis(svgP, ticks, x, pH - M.b, left, right);
    S('path', { class: 'line l-model', d: linePath(model, i0, i1, x, yP) }, svgP);
    S('path', { class: 'line l-market', d: linePath(market, i0, i1, x, yP) }, svgP);

    // Fundamentals panel: net load + wind + solar stack up to load
    let maxLoad = 0;
    for (let i = i0; i <= i1; i++) maxLoad = Math.max(maxLoad, load[i]);
    const fd = fitDomain(0, maxLoad / 1000, small ? 3 : 4);
    const yF = lin(fd.lo * 1000, fd.hi * 1000, fH - M.b, M.t);
    const svgF = S('svg', { viewBox: `0 0 ${W} ${fH}`, width: W, height: fH, class: weight });
    for (const v of fd.ticks) {
      const py = yF(v * 1000);
      if (py < fH - M.b - 1) S('line', { class: 'gridline', x1: left, x2: right, y1: py, y2: py }, svgF);
      const text = S('text', { x: left - 8, y: py, dy: '0.32em', 'text-anchor': 'end' }, svgF);
      text.textContent = v.toFixed(fd.decimals);
    }
    S('path', { class: 'a-net', d: areaPath((i) => net[i], () => 0, i0, i1, x, yF) }, svgF);
    S('path', { class: 'a-wind', d: areaPath((i) => net[i] + wind[i], (i) => net[i], i0, i1, x, yF) }, svgF);
    S('path', { class: 'a-solar', d: areaPath((i) => load[i], (i) => net[i] + wind[i], i0, i1, x, yF) }, svgF);
    S('path', { class: 'line l-load', d: linePath(load, i0, i1, x, yF) }, svgF);
    S('path', { class: 'line l-net', d: linePath(net, i0, i1, x, yF) }, svgF);
    drawTimeAxis(svgF, ticks, x, fH - M.b, left, right);

    // Pinned hour
    if (state.pin >= i0 && state.pin <= i1) {
      const px = x(state.pin);
      S('line', { class: 'pin-line', x1: px, x2: px, y1: M.t - 2, y2: pH - M.b }, svgP);
      const flagW = 30;
      const fx = clamp(px - flagW / 2, left, right - flagW);
      S('rect', { class: 'pin-flag', x: fx, y: M.t - 10, width: flagW, height: 14, rx: 1 }, svgP);
      const ft = S('text', { class: 'pin-flag-text', x: fx + flagW / 2, y: M.t + 0.5, 'text-anchor': 'middle' }, svgP);
      ft.textContent = 'PIN';
      S('line', { class: 'pin-line', x1: px, x2: px, y1: M.t, y2: fH - M.b }, svgF);
    }

    // Crosshair (hidden until hover)
    const crossP = S('g', { visibility: 'hidden' }, svgP);
    S('line', { class: 'cross', y1: M.t, y2: pH - M.b }, crossP);
    S('circle', { class: 'dot dot-model', r: 4 }, crossP);
    S('circle', { class: 'dot dot-market', r: 4 }, crossP);
    const crossF = S('g', { visibility: 'hidden' }, svgF);
    S('line', { class: 'cross', y1: M.t, y2: fH - M.b }, crossF);
    ex.cross = [crossP, crossF];

    for (const [svg, h] of [[svgP, pH], [svgF, fH]]) {
      S('rect', { class: 'hit', x: left, y: 0, width: right - left, height: h - M.b + 4 }, svg);
    }

    priceBox.replaceChildren(svgP);
    fundBox.replaceChildren(svgF);
    Object.assign(ex, { W, x, yP, yF, pH, fH });

    // Readout and controls
    let err = 0;
    for (let i = i0; i <= i1; i++) err += Math.abs(diff[i]);
    const a = time(i0);
    const b = time(i1);
    const sameMonth = a.getUTCMonth() === b.getUTCMonth();
    const span = sameMonth ? `${a.getUTCDate()}\u2013${dayLong(b)}` : `${dayShort(a)} \u2013 ${dayLong(b)}`;
    // The error and its unit stay on one line when the readout wraps.
    const mae = H('span', 'nowrap');
    mae.append('MAE in view ', H('b', null, (err / state.len).toFixed(2)), ' €/MWh');
    readout.replaceChildren(H('b', null, span), ` · ${int.format(state.len)} h · `, mae);
    $$('.seg button').forEach((btn) => {
      const want = btn.dataset.len === 'all' ? N : +btn.dataset.len;
      btn.setAttribute('aria-pressed', String(want === state.len));
    });
    const [prev, next] = $$('.range .stepper button');
    prev.disabled = state.start <= 0;
    next.disabled = state.start + state.len >= N;

    drawBrush();
    if (tableDetails.open) drawTable();
  }

  function hoverAt(i, clientY) {
    const px = ex.x(i);
    const [crossP, crossF] = ex.cross;
    crossP.setAttribute('visibility', 'visible');
    crossF.setAttribute('visibility', 'visible');
    const [lineP, dotModel, dotMarket] = crossP.children;
    lineP.setAttribute('x1', px); lineP.setAttribute('x2', px);
    dotModel.setAttribute('cx', px); dotModel.setAttribute('cy', ex.yP(model[i]));
    dotMarket.setAttribute('cx', px); dotMarket.setAttribute('cy', ex.yP(market[i]));
    const lineF = crossF.children[0];
    lineF.setAttribute('x1', px); lineF.setAttribute('x2', px);

    fillTip(tip, stamp(time(i)), [
      { key: 'market', label: 'Market', value: `${num(market[i])} €/MWh` },
      { key: 'model', label: 'Model', value: `${gapText(i).model} €/MWh` },
      { label: 'Model \u2212 market', value: gapText(i).diff },
      'sep',
      { label: 'Load', value: `${gw(load[i])} GW` },
      { key: 'solar', label: 'Solar', value: `${gw(solar[i])} GW` },
      { key: 'wind', label: 'Wind', value: `${gw(wind[i])} GW` },
      { key: 'net', label: 'Net load', value: `${gw(net[i])} GW` },
    ]);
    const figRect = fig.getBoundingClientRect();
    const boxRect = priceBox.getBoundingClientRect();
    placeTip(tip, fig, boxRect.left - figRect.left + px, clientY - figRect.top);
  }

  function hideHover() {
    ex.cross.forEach((g) => g.setAttribute('visibility', 'hidden'));
    tip.hidden = true;
  }

  function indexFromEvent(e, box) {
    const r = box.getBoundingClientRect();
    const px = (e.clientX - r.left) * (ex.W / r.width);
    const f = (px - M.l) / (ex.W - M.l - M.r);
    return clamp(Math.round(state.start + f * (state.len - 1)), state.start, state.start + state.len - 1);
  }

  for (const box of [priceBox, fundBox]) {
    box.addEventListener('pointermove', (e) => { if (ex.x) hoverAt(indexFromEvent(e, box), e.clientY); });
    box.addEventListener('pointerleave', (e) => { if (e.pointerType === 'mouse') hideHover(); });
    box.addEventListener('click', (e) => {
      if (!ex.x) return;
      const i = indexFromEvent(e, box);
      setPin(i);
      hoverAt(i, e.clientY);
    });
  }

  // ── Brush ─────────────────────────────────────────────────
  const brush = $('#brush');
  const br = { W: 0, x: null };

  function drawBrush() {
    const W = brush.clientWidth;
    const Hh = brush.clientHeight || 58;
    if (!W) return;
    const x = lin(0, last, 0, W);
    const bins = Math.max(40, Math.floor(W / 3));
    const per = N / bins;
    const pts = [];
    let lo = Infinity; let hi = -Infinity;
    for (let b = 0; b < bins; b++) {
      const a = Math.floor(b * per);
      const z = Math.max(a + 1, Math.floor((b + 1) * per));
      let s = 0;
      for (let i = a; i < z; i++) s += market[i];
      const v = s / (z - a);
      pts.push([(a + z - 1) / 2, v]);
      lo = Math.min(lo, v); hi = Math.max(hi, v);
    }
    const y = lin(lo, hi, Hh - 19, 6);
    const svg = S('svg', { viewBox: `0 0 ${W} ${Hh}`, width: W, height: Hh, 'aria-hidden': 'true' });
    const wx0 = x(state.start);
    const wx1 = x(state.start + state.len - 1);
    S('rect', { class: 'b-window', x: wx0, y: 0, width: Math.max(2, wx1 - wx0), height: Hh }, svg);
    for (let i = 0; i < N; i++) {
      const d = time(i);
      if (d.getUTCHours() === 0 && d.getUTCDate() === 1) {
        S('line', { class: 'b-tick', x1: x(i), x2: x(i), y1: 0, y2: Hh }, svg);
        const t = S('text', { x: x(i) + 5, y: Hh - 6 }, svg);
        t.textContent = MON[d.getUTCMonth()];
      }
    }
    const first = S('text', { x: 5, y: Hh - 6 }, svg);
    first.textContent = dayShort(time(0));
    S('path', { class: 'b-line', d: pts.map((p, k) => `${k ? 'L' : 'M'}${x(p[0]).toFixed(1)} ${y(p[1]).toFixed(1)}`).join('') }, svg);
    S('line', { class: 'b-pin', x1: x(state.pin), x2: x(state.pin), y1: 0, y2: Hh }, svg);
    S('line', { class: 'b-edge', x1: wx0, x2: wx0, y1: 0, y2: Hh }, svg);
    S('line', { class: 'b-edge', x1: Math.max(wx0 + 2, wx1), x2: Math.max(wx0 + 2, wx1), y1: 0, y2: Hh }, svg);
    brush.replaceChildren(svg);
    br.W = W; br.x = x;
    brush.setAttribute('aria-valuemax', String(N - state.len));
    brush.setAttribute('aria-valuenow', String(state.start));
    brush.setAttribute('aria-valuetext', `${stamp(time(state.start))} to ${stamp(time(state.start + state.len - 1))}`);
  }

  function setStart(v) {
    const next = clamp(Math.round(v), 0, N - state.len);
    if (next === state.start) return;
    state.start = next;
    schedule(drawExplorer);
  }

  {
    let grab = null;
    const idxAt = (e) => {
      const r = brush.getBoundingClientRect();
      return ((e.clientX - r.left) / r.width) * last;
    };
    brush.addEventListener('pointerdown', (e) => {
      const i = idxAt(e);
      const inside = i >= state.start && i <= state.start + state.len - 1;
      if (!inside) setStart(i - state.len / 2);
      grab = i - state.start;
      if (!inside) grab = state.len / 2;
      brush.setPointerCapture(e.pointerId);
      e.preventDefault();
    });
    brush.addEventListener('pointermove', (e) => { if (grab != null) setStart(idxAt(e) - grab); });
    const end = () => { grab = null; };
    brush.addEventListener('pointerup', end);
    brush.addEventListener('pointercancel', end);
    brush.addEventListener('keydown', (e) => {
      const stepSmall = state.len <= 48 ? 6 : 24;
      const map = { ArrowLeft: -stepSmall, ArrowRight: stepSmall, ArrowDown: -stepSmall, ArrowUp: stepSmall, PageUp: state.len, PageDown: -state.len, Home: -N, End: N };
      if (!(e.key in map)) return;
      e.preventDefault();
      setStart(state.start + map[e.key]);
    });
  }

  $$('.seg button').forEach((btn) => btn.addEventListener('click', () => {
    const len = btn.dataset.len === 'all' ? N : Math.min(N, +btn.dataset.len);
    const pinVisible = state.pin >= state.start && state.pin < state.start + state.len;
    const centre = pinVisible ? state.pin : state.start + state.len / 2;
    state.len = len;
    state.start = clamp(Math.round(centre - len / 2), 0, N - len);
    drawExplorer();
  }));
  $$('.range .stepper button').forEach((btn) => btn.addEventListener('click', () => setStart(state.start + +btn.dataset.step * state.len)));

  // ── Table view ────────────────────────────────────────────
  function drawTable() {
    const host = $('.table-scroll', tableDetails);
    const table = H('table', 'plain');
    const head = table.createTHead().insertRow();
    for (const label of ['Hour (UTC)', 'Market €/MWh', 'Model €/MWh', 'Model \u2212 market', 'Load MW', 'Wind MW', 'Solar MW', 'Net load MW']) {
      const th = H('th', null, label);
      th.scope = 'col';
      head.appendChild(th);
    }
    const body = table.createTBody();
    for (let i = state.start; i < state.start + state.len; i++) {
      const row = body.insertRow();
      if (i === state.pin) row.className = 'is-pinned';
      const d = time(i);
      const cells = [`${dayLong(d)} ${hh(d)}`, num(market[i]), gapText(i).model, gapText(i).diff, int.format(load[i]), int.format(wind[i]), int.format(solar[i]), int.format(net[i])];
      for (const c of cells) row.insertCell().textContent = c;
    }
    host.replaceChildren(table);
  }
  tableDetails.addEventListener('toggle', () => { if (tableDetails.open) drawTable(); });

  // ── Signal desk ───────────────────────────────────────────
  const dayBox = $('#chart-day');
  const dayHost = $('.desk-day');
  const tipDay = $('#tip-day');
  const thrInput = $('#thr');
  const thrOut = $('#thr-out');

  function dayRange(i) {
    const dayStart = Math.floor((t0 + i * HOUR) / DAY) * DAY;
    const a = Math.max(0, Math.round((dayStart - t0) / HOUR));
    const b = Math.min(last, Math.round((dayStart + DAY - HOUR - t0) / HOUR));
    return { a, b, dayStart };
  }

  function drawDesk() {
    const i = state.pin;
    const sig = signalOf(diff[i], state.thr);
    $('#desk-when').textContent = stamp(time(i));
    $('#desk-market').textContent = `${num(market[i])} €/MWh`;
    $('#desk-model').textContent = `${gapText(i).model} €/MWh`;
    $('#desk-diff').textContent = `${gapText(i).diff} €/MWh`;
    const verdict = $('#desk-verdict');
    verdict.dataset.signal = sig;
    $('use', verdict).setAttribute('href', SIGNAL_ICON[sig]);
    $('strong', verdict).textContent = SIGNAL_TEXT[sig];

    const { a, b, dayStart } = dayRange(i);
    $$('[data-pin]').forEach((btn) => {
      const v = btn.dataset.pin;
      if (v === 'last') btn.disabled = i === last;
      else if (v === '-24') btn.disabled = a === 0;
      else if (v === '24') btn.disabled = b === last;
      else btn.disabled = +v < 0 ? i === 0 : i === last;
    });

    $('#desk-day-label').textContent = dayLong(new Date(dayStart));

    const W = dayBox.clientWidth;
    if (W) {
      const small = W < 480;
      const Hh = small ? 190 : 210;
      const m = { l: 40, r: state.thr > 0 ? 40 : 10, t: 12, b: 28 };
      let peak = Math.max(2, state.thr * 1.25);
      for (let k = a; k <= b; k++) peak = Math.max(peak, Math.abs(diff[k]));
      const step = niceStep(peak * 2, 4);
      const top = Math.ceil(peak / step) * step;
      const y = lin(-top, top, Hh - m.b, m.t);
      const slot = (W - m.l - m.r) / 24;
      const xc = (hour) => m.l + slot * (hour + 0.5);
      const svg = S('svg', { viewBox: `0 0 ${W} ${Hh}`, width: W, height: Hh });

      for (let v = -top; v <= top + 1e-9; v += step) {
        const py = y(v);
        if (Math.abs(v) > 1e-9) S('line', { class: 'gridline', x1: m.l, x2: W - m.r, y1: py, y2: py }, svg);
        const text = S('text', { x: m.l - 8, y: py, dy: '0.32em', 'text-anchor': 'end' }, svg);
        text.textContent = Math.abs(v) < 1e-9 ? '0' : signed(v, step < 1 ? 1 : 0);
      }
      if (state.thr > 0) {
        S('rect', { class: 'band', x: m.l, y: y(state.thr), width: W - m.l - m.r, height: y(-state.thr) - y(state.thr) }, svg);
      }

      const bw = Math.min(24, Math.max(3, slot * 0.62));
      for (let k = a; k <= b; k++) {
        const hour = time(k).getUTCHours();
        const d = diff[k];
        const y0 = y(0);
        let y1 = y(d);
        if (Math.abs(y1 - y0) < 1) y1 = y0 + (d < 0 ? 1 : -1);
        const r = Math.min(4, bw / 2, Math.abs(y1 - y0));
        const xl = xc(hour) - bw / 2;
        const xr = xl + bw;
        const dir = y1 < y0 ? 1 : -1;
        const path = `M${xl} ${y0}V${y1 + dir * r}Q${xl} ${y1} ${xl + r} ${y1}H${xr - r}Q${xr} ${y1} ${xr} ${y1 + dir * r}V${y0}Z`;
        S('path', { class: `bar-${signalOf(d, state.thr)}`, d: path }, svg);
      }
      S('line', { class: 'axisline', x1: m.l, x2: W - m.r, y1: y(0), y2: y(0) }, svg);

      if (state.thr > 0) {
        for (const v of [state.thr, -state.thr]) {
          S('line', { class: 'ref', x1: m.l, x2: W - m.r, y1: y(v), y2: y(v) }, svg);
        }
        // Two labels when the lines are far enough apart to carry one each.
        const apart = y(-state.thr) - y(state.thr) >= 16;
        for (const v of apart ? [state.thr, -state.thr] : [0]) {
          const text = S('text', { class: 'note-text', x: W - m.r + 6, y: y(v), dy: '0.32em' }, svg);
          text.textContent = apart ? signed(v, 1) : `\u00b1${state.thr.toFixed(1)}`;
        }
      }

      const every = small ? 6 : 3;
      const pinHour = time(i).getUTCHours();
      for (let hour = 0; hour < 24; hour++) {
        const isPin = hour === pinHour;
        if (hour % every === 0 || isPin) {
          const near = !isPin && Math.abs(hour - pinHour) < (small ? 3 : 2) && hour % every === 0;
          if (!near) {
            const text = S('text', { x: xc(hour), y: Hh - m.b + 20, 'text-anchor': 'middle', class: isPin ? 'sel-text' : '' }, svg);
            text.textContent = String(hour).padStart(2, '0');
          }
        }
        if (isPin) {
          const cx = xc(hour);
          const ty = Hh - m.b + 3;
          S('path', { class: 'sel-mark', d: `M${cx} ${ty}l4.5 6h-9z` }, svg);
        }
      }

      for (let k = a; k <= b; k++) {
        const hour = time(k).getUTCHours();
        const hit = S('rect', { class: 'bar-hit', x: m.l + slot * hour, y: m.t, width: slot, height: Hh - m.t - m.b + 6 }, svg);
        hit.dataset.i = k;
      }
      dayBox.replaceChildren(svg);
      dayBox._geom = { xc, y, m };
    }

    // Counts: this day and the whole test set
    const count = (lo, hi) => {
      const c = { long: 0, short: 0, hold: 0 };
      for (let k = lo; k <= hi; k++) c[signalOf(diff[k], state.thr)]++;
      return c;
    };
    const say = (c) => {
      const parts = [`${int.format(c.long)} long`, `${int.format(c.short)} short`];
      if (state.thr > 0) parts.push(`${int.format(c.hold)} hold`);
      return parts.join(', ');
    };
    const hours = b - a + 1;
    $('#desk-summary').textContent =
      `${dayLong(new Date(dayStart))}${hours < 24 ? ` (${hours} hours in the test set)` : ''}: ${say(count(a, b))}. ` +
      `All ${int.format(N)} test hours: ${say(count(0, last))}.`;

    const t = state.thr;
    thrOut.textContent = `${t.toFixed(1)} €/MWh` + (t === 0 ? ' · the rule in main.py, no hold band' : t === 1 ? ' · the default in prompt_curve_signal.py' : '');
  }

  dayBox.addEventListener('pointermove', (e) => {
    const k = e.target?.dataset?.i;
    if (k == null) { tipDay.hidden = true; return; }
    const i = +k;
    const sig = signalOf(diff[i], state.thr);
    fillTip(tipDay, stamp(time(i)), [
      { key: 'market', label: 'Market', value: `${num(market[i])} €/MWh` },
      { key: 'model', label: 'Model', value: `${gapText(i).model} €/MWh` },
      { label: 'Model \u2212 market', value: gapText(i).diff },
    ], SIGNAL_TEXT[sig]);
    const host = dayHost.getBoundingClientRect();
    const box = dayBox.getBoundingClientRect();
    placeTip(tipDay, dayHost, box.left - host.left + dayBox._geom.xc(time(i).getUTCHours()), e.clientY - host.top);
  });
  dayBox.addEventListener('pointerleave', (e) => { if (e.pointerType === 'mouse') tipDay.hidden = true; });
  dayBox.addEventListener('click', (e) => {
    const k = e.target?.dataset?.i;
    if (k != null) setPin(+k, true);
  });

  $$('[data-pin]').forEach((btn) => btn.addEventListener('click', () => {
    const v = btn.dataset.pin;
    setPin(v === 'last' ? last : state.pin + +v, true);
  }));
  thrInput.addEventListener('input', () => { state.thr = +thrInput.value; drawDesk(); });

  {
    const d = time(worst);
    $('#miss-text').textContent =
      `On ${dayLong(d)} at ${hh(d)} UTC the market cleared at ${num(market[worst])} €/MWh and the model said ${num(model[worst])}. ` +
      `Wind output was ${gw(wind[worst])} GW.`;
    $('#miss-pin').addEventListener('click', () => {
      setPin(worst, true);
      $('#desk').scrollIntoView({ block: 'center', behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth' });
    });
  }

  function setPin(i, reveal) {
    state.pin = clamp(i, 0, last);
    if (reveal && (state.pin < state.start || state.pin >= state.start + state.len)) {
      state.start = clamp(Math.round(state.pin - state.len / 2), 0, N - state.len);
    }
    hideHover();
    drawExplorer();
    drawDesk();
  }

  // ── History chart ─────────────────────────────────────────
  const histBox = $('#chart-history');
  const histFig = $('#fig-history');
  const tipHist = $('#tip-history');
  const Hd = data.history;
  const h0 = Date.parse(`${Hd.start}T00:00:00Z`);
  const nDays = Hd.mean.length;
  const hist = { x: null, W: 0, cross: null, m: null };

  function drawHistory() {
    const W = histBox.clientWidth;
    if (!W) return;
    const small = W < 560;
    const Hh = small ? 246 : 296;
    const m = { l: 42, r: 10, t: 30, b: 26 };
    const left = m.l;
    const right = W - m.r;
    const x = lin(0, nDays - 1, left, right);
    const lo = Math.min(...Hd.min);
    const hi = Math.max(...Hd.max);
    const dom = fitDomain(lo, hi, 6);
    const y = lin(dom.lo, dom.hi, Hh - m.b, m.t);
    const svg = S('svg', { viewBox: `0 0 ${W} ${Hh}`, width: W, height: Hh });

    const split = (t0 - h0) / DAY;
    S('rect', { class: 'a-test', x: x(split), y: m.t, width: right - x(split), height: Hh - m.b - m.t }, svg);

    for (const v of dom.ticks) {
      const py = y(v);
      if (py < Hh - m.b - 1) S('line', { class: v === 0 ? 'axisline' : 'gridline', x1: left, x2: right, y1: py, y2: py }, svg);
      const text = S('text', { x: left - 8, y: py, dy: '0.32em', 'text-anchor': 'end' }, svg);
      text.textContent = num(v, dom.decimals);
    }

    // Quarter ticks
    S('line', { class: 'axisline', x1: left, x2: right, y1: Hh - m.b, y2: Hh - m.b }, svg);
    let lastLabel = -Infinity;
    for (let k = 0; k < nDays; k++) {
      const d = new Date(h0 + k * DAY);
      if (d.getUTCDate() !== 1) continue;
      const mo = d.getUTCMonth();
      const px = x(k);
      const quarter = mo % 3 === 0;
      S('line', { class: 'tickmark', x1: px, x2: px, y1: Hh - m.b, y2: Hh - m.b + (quarter ? 5 : 3) }, svg);
      // On a phone the first tick (October 2018) would read as "Oct 2019" next to the year label, so it stays bare.
      const bare = small && mo !== 0 && lastLabel === -Infinity && px < left + 24;
      if (quarter && !bare && px - lastLabel > (small ? 30 : 60) && px < right - 20) {
        const text = S('text', { x: px, y: Hh - m.b + 18, 'text-anchor': px < left + 24 ? 'start' : 'middle', class: mo === 0 ? 'strong-tick' : '' }, svg);
        const year = d.getUTCFullYear();
        if (small) text.textContent = mo === 0 ? String(year) : MON[mo];
        else text.textContent = mo === 0 || lastLabel === -Infinity ? `${MON[mo]} ${year}` : MON[mo];
        lastLabel = px;
      }
    }

    let top = '';
    let bottom = '';
    for (let k = 0; k < nDays; k++) top += `${k ? 'L' : 'M'}${x(k).toFixed(1)} ${y(Hd.max[k]).toFixed(1)}`;
    for (let k = nDays - 1; k >= 0; k--) bottom += `L${x(k).toFixed(1)} ${y(Hd.min[k]).toFixed(1)}`;
    S('path', { class: 'a-range', d: `${top}${bottom}Z` }, svg);
    S('path', { class: 'line thin l-market', d: Hd.mean.map((v, k) => `${k ? 'L' : 'M'}${x(k).toFixed(1)} ${y(v).toFixed(1)}`).join('') }, svg);

    // Train / test split
    // The split labels sit above the frame so they stay clear of the price extremes.
    S('line', { class: 'ref', x1: x(split), x2: x(split), y1: m.t - 20, y2: Hh - m.b }, svg);
    const trainText = S('text', { class: 'note-text', x: x(split) - 8, y: m.t - 9, 'text-anchor': 'end' }, svg);
    trainText.textContent = small ? 'Training' : 'Training, first 80 %';
    const testText = S('text', { class: 'note-text', x: x(split) + 8, y: m.t - 9 }, svg);
    testText.textContent = small ? 'Test' : 'Test, last 20 %';

    // The two extremes of the period
    const kMin = Hd.min.indexOf(lo);
    const kMax = Hd.max.indexOf(hi);
    const mark = (k, v, anchor, dx, withDate) => {
      S('circle', { class: 'dot dot-market', cx: x(k), cy: y(v), r: 4 }, svg);
      const text = S('text', { class: 'note-text', x: x(k) + dx, y: y(v) + 4, 'text-anchor': anchor }, svg);
      text.textContent = withDate ? `${num(v)} · ${dayLong(new Date(h0 + k * DAY))}` : num(v);
    };
    mark(kMin, lo, 'start', 9, true);
    mark(kMax, hi, 'end', -9, !small);   // on a phone the date would run across the split line

    const cross = S('line', { class: 'cross', y1: m.t, y2: Hh - m.b, visibility: 'hidden' }, svg);
    S('rect', { class: 'hit', x: left, y: 0, width: right - left, height: Hh - m.b + 4 }, svg);
    histBox.replaceChildren(svg);
    Object.assign(hist, { x, W, cross, m });
  }

  function hideHistory() {
    tipHist.hidden = true;
    if (hist.cross) hist.cross.setAttribute('visibility', 'hidden');
  }

  function showHistory(e) {
    if (!hist.x) return;
    const r = histBox.getBoundingClientRect();
    const px = (e.clientX - r.left) * (hist.W / r.width);
    const k = clamp(Math.round(((px - hist.m.l) / (hist.W - hist.m.l - hist.m.r)) * (nDays - 1)), 0, nDays - 1);
    const cx = hist.x(k);
    hist.cross.setAttribute('visibility', 'visible');
    hist.cross.setAttribute('x1', cx);
    hist.cross.setAttribute('x2', cx);
    fillTip(tipHist, dayLong(new Date(h0 + k * DAY)), [
      { key: 'market', label: 'Daily mean', value: `${num(Hd.mean[k])} €/MWh` },
      { label: 'Highest hour', value: num(Hd.max[k]) },
      { label: 'Lowest hour', value: num(Hd.min[k]) },
    ], h0 + k * DAY >= Math.floor(t0 / DAY) * DAY ? 'Test set' : 'Training set');
    const f = histFig.getBoundingClientRect();
    placeTip(tipHist, histFig, r.left - f.left + cx, e.clientY - f.top);
  }
  histBox.addEventListener('pointermove', showHistory);
  histBox.addEventListener('pointerdown', showHistory);
  histBox.addEventListener('pointerleave', (e) => { if (e.pointerType === 'mouse') hideHistory(); });

  // A touch has no "leave": values shown by a tap stay until the next tap outside that chart.
  document.addEventListener('pointerdown', (e) => {
    if (!priceBox.contains(e.target) && !fundBox.contains(e.target)) hideHover();
    if (!histBox.contains(e.target)) hideHistory();
    if (!dayBox.contains(e.target)) tipDay.hidden = true;
  });

  // ── Feature importance ────────────────────────────────────
  if (data.importance?.length) {
    const host = $('#importance');
    const max = Math.max(...data.importance.map((d) => d.importance));
    host.replaceChildren(...data.importance.map((d) => {
      const row = H('div', 'bar-row');
      row.setAttribute('role', 'listitem');
      const label = H('span', 'bar-label');
      label.appendChild(H('code', null, d.feature));
      const track = H('span', 'bar-track');
      const bar = H('span', 'bar bar-model');
      bar.style.setProperty('--w', `${((d.importance / max) * 100).toFixed(2)}%`);
      track.appendChild(bar);
      row.append(label, track, H('span', 'bar-value', d.importance.toFixed(3)));
      return row;
    }));
  }

  // ── Commentary log ────────────────────────────────────────
  {
    const names = [
      ['Explain electricity price drivers', 'Drivers'],
      ['You are an electricity market analyst', 'Drivers, analyst role'],
      ['Forecast price:', 'Signal'],
      ['Write a short electricity market summary', 'Summary'],
      ['Explain why these features', 'Features'],
    ];
    const entries = (data.llm_log || []).map((entry, k) => ({
      ...entry,
      title: (names.find(([prefix]) => entry.prompt.startsWith(prefix)) || [null, `Entry ${k + 1}`])[1],
    }));
    const tabs = $('.log-tabs');
    const panel = $('.log-panel');
    if (entries.length) {
      const show = (k, focus) => {
        $$('button', tabs).forEach((btn, j) => {
          btn.setAttribute('aria-selected', String(j === k));
          btn.tabIndex = j === k ? 0 : -1;
          if (j === k && focus) btn.focus();
        });
        $('.log-prompt', panel).textContent = entries[k].prompt;
        $('.log-output', panel).textContent = entries[k].output;
        panel.setAttribute('aria-labelledby', `log-tab-${k}`);
      };
      entries.forEach((entry, k) => {
        const btn = H('button', null, entry.title);
        btn.type = 'button';
        btn.id = `log-tab-${k}`;
        btn.setAttribute('role', 'tab');
        btn.addEventListener('click', () => show(k));
        btn.addEventListener('keydown', (e) => {
          const move = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[e.key];
          if (!move) return;
          e.preventDefault();
          show((k + move + entries.length) % entries.length, true);
        });
        tabs.appendChild(btn);
      });
      const first = entries.findIndex((e) => e.title === 'Signal');
      show(first < 0 ? 0 : first);
    }
  }

  // ── Draw and keep in step with the layout ─────────────────
  const pending = new Set();
  let frame = null;
  function schedule(fn) {
    pending.add(fn);
    if (frame) return;
    frame = requestAnimationFrame(() => {
      frame = null;
      const jobs = pending.has(drawAll) ? [drawAll] : [...pending];
      pending.clear();
      jobs.forEach((job) => job());
    });
  }

  function drawAll() {
    drawSpark();
    drawExplorer();
    drawHistory();
    drawDesk();
  }

  drawAll();
  let lastWidth = document.documentElement.clientWidth;
  new ResizeObserver(() => {
    const w = document.documentElement.clientWidth;
    if (w === lastWidth) return;
    lastWidth = w;
    schedule(drawAll);
  }).observe(document.documentElement);
  if (document.fonts?.ready) document.fonts.ready.then(drawAll);
}
