// DE-LU fair value — charts and interaction.
// Plain ES module, no dependencies. The numbers come from assets/data.json, which
// scripts/build_site_data.py writes from the pipeline's own outputs. The page itself
// applies the signal rule to every test hour and works out the errors shown per window.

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

// Text is written only when it changes, so a live region does not announce the same words again.
const setText = (node, text) => { if (node.textContent !== text) node.textContent = text; };

// A control that is switched off stays focusable (aria-disabled instead of disabled): a button
// that switches itself off, such as "Next hour" at the last hour, then keeps the keyboard focus.
const setOff = (btn, off) => btn.setAttribute('aria-disabled', String(!!off));
const isOff = (btn) => btn.getAttribute('aria-disabled') === 'true';

// Width of a chart label in the charts' own type (12px, see .chart text in site.css).
const labelWidth = (() => {
  let ctx = null;
  return (text, weight = 400) => {
    try {
      ctx = ctx || document.createElement('canvas').getContext('2d');
      ctx.font = `${weight} 12px "Plex Sans", system-ui, sans-serif`;
      return ctx.measureText(text).width;
    } catch (e) {
      return text.length * 6.7;
    }
  };
})();

// ── Formatting ──────────────────────────────────────────────

// Numbers are rounded the way it is done by hand: half away from zero on the decimal digits.
// toFixed alone works on the binary value, which sends 20.6775 down to 20.677 and 90.125 up to 90.13.
const roundTo = (v, d) => {
  const r = Number(`${Math.round(Number(`${Math.abs(v)}e${d}`))}e-${d}`);
  return Number.isFinite(r) ? (v < 0 ? -r : r) : Number(v.toFixed(d));
};
const num = (v, d = 2) => { const r = roundTo(v, d); return (r < 0 ? MINUS : '') + Math.abs(r).toFixed(d); };
const signed = (v, d = 2) => (roundTo(v, d) > 0 ? '+' : '') + num(v, d);
const int = new Intl.NumberFormat('en-US');
const gw = (mw) => num(mw / 1000, 1);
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

// span is the vertical range, in the host's coordinates, of the values the tooltip describes.
function placeTip(tip, host, px, py, span = [py, py]) {
  tip.hidden = false;
  const tw = tip.offsetWidth;
  const th = tip.offsetHeight;
  const hw = host.clientWidth;
  // What is on screen below the sticky header, in the host's coordinates.
  const box = host.getBoundingClientRect();
  const head = $('.site-head');
  const winTop = Math.max(0, head ? head.getBoundingClientRect().bottom : 0) + 4 - box.top;
  const winBottom = window.innerHeight - 4 - box.top;
  let left = px + 14;
  let top;
  if (left + tw > hw) left = px - 14 - tw;
  if (left >= 0) {
    // Beside the pointer, inside the figure. Where less of the figure than the tooltip's height is
    // on screen, it rises above the figure, as far as the header, to stay in the window.
    const hi = Math.min(host.clientHeight, winBottom) - th;
    const lo = Math.max(winTop, Math.min(0, hi));
    top = clamp(py - th / 2, lo, Math.max(lo, hi));
  } else {
    // No room on either side (a phone): above the values, or below them when there is no room
    // above. Here the tooltip may reach past the figure, but not past the window.
    left = clamp(px - tw / 2, 0, Math.max(0, hw - tw));
    const above = Math.min(py, span[0]) - 14 - th;
    top = above >= winTop ? above : Math.max(py, span[1]) + 14;
    top = clamp(top, winTop, Math.max(winTop, winBottom - th));
  }
  tip.style.transform = `translate(${Math.round(left)}px, ${Math.round(top)}px)`;
}

// ── Boot ────────────────────────────────────────────────────

initTheme();
initHeader();
syncScrollers();

// Has the reader moved the page before the data arrived? Then start() leaves it where it is.
let readerMoved = false;
for (const type of ['wheel', 'touchstart', 'pointerdown', 'keydown']) {
  window.addEventListener(type, () => { readerMoved = true; }, { once: true, passive: true, capture: true });
}

fetch('assets/data.json')
  .then((r) => { if (!r.ok) throw new Error(`data.json: ${r.status}`); return r.json(); })
  .then(start)
  .catch((err) => {
    console.error(err);
    // Back to the static form of the page: the stylesheet takes out what needs the data.
    document.documentElement.classList.add('static');
    const why = $('#load-why');
    if (why && location.protocol !== 'file:') why.textContent = 'The chart data could not be loaded. Reload the page to try again.';
    const tag = $('#desk-tag');
    if (tag) tag.textContent = 'Last hour';
  });

// Anchor jumps and the sticky section labels clear the header at its real height,
// which grows when the browser's text size is raised.
function initHeader() {
  const head = $('.site-head');
  if (!head || !('ResizeObserver' in window)) return;
  const root = document.documentElement;
  const fit = () => {
    const h = Math.round(head.getBoundingClientRect().height);
    // With large text, or on a phone held sideways, the header would take too much of the
    // window to stay pinned: there it scrolls away with the page.
    const free = h > window.innerHeight * 0.22;
    root.classList.toggle('head-free', free);
    root.style.setProperty('--head-h', free ? '0px' : `${h}px`);
  };
  new ResizeObserver(fit).observe(head);
  window.addEventListener('resize', fit);

  // On a phone the row of section links scrolls sideways. Its edge fades where more links follow,
  // and a link that takes the keyboard focus is brought into the row. Only the row is moved:
  // scrollIntoView would move the page as well.
  const nav = $('.head-nav');
  if (nav) {
    const edges = () => {
      const max = nav.scrollWidth - nav.clientWidth;
      nav.classList.toggle('more-start', nav.scrollLeft > 1);
      nav.classList.toggle('more-end', nav.scrollLeft < max - 1);
    };
    nav.addEventListener('scroll', edges, { passive: true });
    nav.addEventListener('focusin', (e) => {
      const link = e.target.closest('a');
      if (!link) return;
      const pad = parseFloat(getComputedStyle(nav).paddingLeft) || 0;
      const box = nav.getBoundingClientRect();
      const r = link.getBoundingClientRect();
      if (r.left < box.left + pad) nav.scrollLeft -= box.left + pad - r.left;
      else if (r.right > box.right - pad) nav.scrollLeft += r.right - (box.right - pad);
    });
    new ResizeObserver(edges).observe(nav);
  }

  // A link in the pinned header is in view already. When one takes the focus from the keyboard,
  // browsers still scroll the page to clear the room kept for the header; the page is put back.
  let tabFrom = null;
  document.addEventListener('keydown', (e) => { tabFrom = e.key === 'Tab' ? window.scrollY : null; }, true);
  document.addEventListener('pointerdown', () => { tabFrom = null; }, true);
  head.addEventListener('focusin', () => {
    if (tabFrom === null || root.classList.contains('head-free')) return;
    const y = tabFrom;
    const back = () => { if (Math.abs(window.scrollY - y) > 1) window.scrollTo({ top: y, behavior: 'instant' }); };
    back();
    requestAnimationFrame(() => { back(); requestAnimationFrame(back); });
  });
}

// A box that scrolls sideways can be reached and scrolled with the keyboard; one that fits is left alone.
function syncScrollers() {
  $$('[data-scroller]').forEach((box) => {
    if (box.scrollWidth > box.clientWidth + 1) {
      box.tabIndex = 0;
      box.setAttribute('role', 'region');
      box.setAttribute('aria-label', box.dataset.scroller);
    } else {
      box.removeAttribute('tabindex');
      box.removeAttribute('role');
      box.removeAttribute('aria-label');
    }
  });
}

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
  document.documentElement.classList.remove('static');
  $('#desk-tag').textContent = 'Pinned hour';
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
  // Forecast minus market, cleared of floating-point noise (both come from decimal text files).
  const diff = model.map((v, i) => Number((v - market[i]).toFixed(9)));
  const last = N - 1;
  // One hour's forecast and its gap to the market. The gap is taken from the forecast as printed,
  // so market, forecast and gap add up. Two decimals, or as many as it takes for the printed gap
  // to keep the sign of the real one and to fall on the same side of the threshold: a forecast
  // 0.002 above the market does not read as 0.00, and a gap of 1.004 does not read as 1.00
  // beside a threshold of 1.0.
  const gapText = (i, thr = 0) => {
    const side = (v, t) => (v > t ? 1 : v < -t ? -1 : 0);
    let out;
    for (const n of [2, 3, 4, 5, 6, 7, 8]) {
      const shown = roundTo(model[i], n);
      const gap = roundTo(shown - market[i], n);
      const text = { model: num(shown, n), diff: signed(gap, n) };
      if (side(gap, 0) === side(diff[i], 0) && side(gap, thr) === side(diff[i], thr)) return text;
      out = out || text;
    }
    return out;
  };

  let worst = 0;
  for (let i = 1; i < N; i++) if (Math.abs(diff[i]) > Math.abs(diff[worst])) worst = i;

  const state = { start: Math.max(0, N - 168), len: Math.min(168, N), pin: last, thr: 0 };

  // ── Static numbers ────────────────────────────────────────
  const bind = (key, text) => $$(`[data-bind="${key}"]`).forEach((n) => { n.textContent = text; });
  const maeModel = data.meta.mae_model;
  const maeBase = data.meta.mae_baseline;
  bind('mae-model', num(maeModel));
  bind('mae-base', num(maeBase));
  bind('mae-gain', String(Math.round((1 - maeModel / maeBase) * 100)));
  bind('n-test', int.format(N));
  bind('n-rows', int.format(data.meta.rows_after_cleaning));
  const lagOne = (data.importance || []).find((d) => d.feature === 'price_lag_1');
  if (lagOne) bind('imp-top', num(lagOne.importance, 3));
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
  function timeTicks(i0, i1, x, minGap, left, right) {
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
    // Keep labels that have room; strong ones first. A label near an edge is set flush with it,
    // so the test is on the space each label takes and not only on the distance between ticks.
    const placed = [];
    for (const pass of [true, false]) {
      for (const t of ticks) {
        if (!!t.strong !== pass) continue;
        const px = x(t.i);
        const w = labelWidth(t.label, t.strong ? 500 : 400);
        t.anchor = t.edge || px < left + 24 ? 'start' : px > right - 24 ? 'end' : 'middle';
        const from = t.anchor === 'start' ? px : t.anchor === 'end' ? px - w : px - w / 2;
        const to = from + w;
        if (placed.every((q) => Math.abs(q.px - px) >= minGap && (from - q.to >= 8 || q.from - to >= 8))) {
          placed.push({ px, from, to });
          t.show = true;
        }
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
        const text = S('text', { x: px, y: yBase + 18, 'text-anchor': t.anchor, class: t.strong ? 'strong-tick' : '' }, svg);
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
    const weight = perHour < 0.2 ? 'dense packed' : perHour < 1 ? 'dense' : perHour < 2.5 ? 'medium' : '';
    const ticks = timeTicks(i0, i1, x, small ? 52 : 64, left, right);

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
    tip.hidden = true;   // it belonged to the chart that was just replaced
    Object.assign(ex, { W, x, yP, yF, pH, fH });

    // Readout and controls
    let err = 0;
    for (let i = i0; i <= i1; i++) err += Math.abs(diff[i]);
    const a = time(i0);
    const b = time(i1);
    const sameMonth = a.getUTCMonth() === b.getUTCMonth();
    const span = sameMonth ? `${a.getUTCDate()}\u2013${dayLong(b)}` : `${dayShort(a)} \u2013 ${dayLong(b)}`;
    const hours = ` · ${int.format(state.len)} h`;
    const error = num(err / state.len);
    if (readout.textContent !== `${span}${hours} · MAE in view ${error} €/MWh`) {
      // The error and its unit stay on one line when the readout wraps.
      const mae = H('span', 'nowrap');
      mae.append('MAE in view ', H('b', null, error), ' €/MWh');
      readout.replaceChildren(H('b', null, span), hours, H('span', 'sep', ' · '), mae);
    }
    $$('.seg button').forEach((btn) => {
      const want = btn.dataset.len === 'all' ? N : +btn.dataset.len;
      btn.setAttribute('aria-pressed', String(want === state.len));
    });
    const [prev, next] = $$('.range .stepper button');
    setOff(prev, state.start <= 0);
    setOff(next, state.start + state.len >= N);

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
    const fundRect = fundBox.getBoundingClientRect();
    // The values under the pointer: the two price dots, or the load stack in the lower panel.
    const ys = clientY >= fundRect.top
      ? [fundRect.top - figRect.top + ex.yF(load[i]), fundRect.top - figRect.top + ex.yF(0)]
      : [boxRect.top - figRect.top + ex.yP(model[i]), boxRect.top - figRect.top + ex.yP(market[i])];
    placeTip(tip, fig, boxRect.left - figRect.left + px, clientY - figRect.top, [Math.min(...ys), Math.max(...ys)]);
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
    box.addEventListener('pointerleave', (e) => { if (e.pointerType !== 'touch') hideHover(); });
    box.addEventListener('pointercancel', hideHover);   // the touch became a scroll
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
    let down = null;   // the press in progress: where it began, what it took hold of
    const idxAt = (e) => {
      const r = brush.getBoundingClientRect();
      return ((e.clientX - r.left) / r.width) * last;
    };
    brush.addEventListener('pointerdown', (e) => {
      if (e.button !== 0) return;
      const i = idxAt(e);
      const inside = i >= state.start && i <= state.start + state.len - 1;
      down = { x: e.clientX, y: e.clientY, inside, grab: inside ? i - state.start : state.len / 2, start: state.start, moved: false };
      brush.setPointerCapture(e.pointerId);
    });
    brush.addEventListener('pointermove', (e) => {
      if (!down) return;
      if (!down.moved) {
        // A drag starts once the pointer has moved sideways; a vertical swipe is left to the page.
        const dx = Math.abs(e.clientX - down.x);
        const mouse = e.pointerType === 'mouse';
        if (dx < (mouse ? 3 : 8) || (!mouse && dx < Math.abs(e.clientY - down.y))) return;
        down.moved = true;
      }
      setStart(idxAt(e) - down.grab);
    });
    brush.addEventListener('pointerup', (e) => {
      // A press beside the window that did not become a drag centres the window there.
      if (down && !down.moved && !down.inside) setStart(idxAt(e) - state.len / 2);
      down = null;
    });
    // The browser took the gesture over (the page scrolls): the window goes back where it was.
    brush.addEventListener('pointercancel', () => {
      if (down && down.moved) setStart(down.start);
      down = null;
    });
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
  $$('.range .stepper button').forEach((btn) => btn.addEventListener('click', () => {
    if (!isOff(btn)) setStart(state.start + +btn.dataset.step * state.len);
  }));

  // ── Table view ────────────────────────────────────────────
  let tableKey = '';
  function markPinnedRow(host) {
    $('.is-pinned', host)?.classList.remove('is-pinned');
    $('.pin-tag', host)?.remove();
    const row = $('tbody', host)?.rows[state.pin - state.start];
    if (!row) return;
    // The pinned hour is marked in words as well as by colour.
    row.classList.add('is-pinned');
    row.cells[0].appendChild(H('span', 'pin-tag', 'pinned'));
  }

  // With all 3,475 hours listed, a rebuild takes a quarter of a second: the rows are kept while
  // the window stays the same, and a new pin only moves the mark.
  function drawTable() {
    const host = $('.table-scroll', tableDetails);
    const key = `${state.start}:${state.len}`;
    if (key === tableKey && host.firstChild) { markPinnedRow(host); return; }
    const table = H('table', 'plain');
    const caption = table.createCaption();
    caption.className = 'vh';
    caption.textContent = `Hours from ${stamp(time(state.start))} to ${stamp(time(state.start + state.len - 1))}`;
    const head = table.createTHead().insertRow();
    for (const label of ['Hour (UTC)', 'Market €/MWh', 'Model €/MWh', 'Model \u2212 market', 'Load MW', 'Wind MW', 'Solar MW', 'Net load MW']) {
      const th = H('th', null, label);
      th.scope = 'col';
      head.appendChild(th);
    }
    const body = table.createTBody();
    for (let i = state.start; i < state.start + state.len; i++) {
      const row = body.insertRow();
      const d = time(i);
      const cells = [`${dayLong(d)} ${hh(d)}`, num(market[i]), gapText(i).model, gapText(i).diff, int.format(load[i]), int.format(wind[i]), int.format(solar[i]), int.format(net[i])];
      for (const c of cells) row.insertCell().textContent = c;
    }
    host.replaceChildren(table);
    tableKey = key;
    markPinnedRow(host);
  }
  tableDetails.addEventListener('toggle', () => { if (tableDetails.open) drawTable(); });

  // ── Signal desk ───────────────────────────────────────────
  const dayBox = $('#chart-day');
  const dayHost = $('.desk-day');
  const tipDay = $('#tip-day');
  const thrInput = $('#thr');
  const thrOut = $('#thr-out');
  let announce = false;
  state.thr = +thrInput.value || 0;

  function dayRange(i) {
    const dayStart = Math.floor((t0 + i * HOUR) / DAY) * DAY;
    const a = Math.max(0, Math.round((dayStart - t0) / HOUR));
    const b = Math.min(last, Math.round((dayStart + DAY - HOUR - t0) / HOUR));
    return { a, b, dayStart };
  }

  function drawDesk() {
    const i = state.pin;
    const sig = signalOf(diff[i], state.thr);
    setText($('#desk-when'), stamp(time(i)));
    setText($('#desk-market'), `${num(market[i])} €/MWh`);
    const shown = gapText(i, state.thr);
    setText($('#desk-model'), `${shown.model} €/MWh`);
    setText($('#desk-diff'), `${shown.diff} €/MWh`);
    const verdict = $('#desk-verdict');
    verdict.dataset.signal = sig;
    $('use', verdict).setAttribute('href', SIGNAL_ICON[sig]);
    setText($('strong', verdict), SIGNAL_TEXT[sig]);
    // One line for screen readers, written after the reader's own action and not on a redraw.
    if (announce) {
      announce = false;
      setText($('#desk-live'), `${stamp(time(i))}: market ${num(market[i])}, model ${shown.model} €/MWh, ${SIGNAL_TEXT[sig]}`);
    }

    const { a, b, dayStart } = dayRange(i);
    $$('[data-pin]').forEach((btn) => {
      const v = btn.dataset.pin;
      if (v === 'last') setOff(btn, i === last);
      else if (v === '-24') setOff(btn, a === 0);
      else if (v === '24') setOff(btn, b === last);
      else setOff(btn, +v < 0 ? i === 0 : i === last);
    });

    setText($('#desk-day-label'), dayLong(new Date(dayStart)));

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
      tipDay.hidden = true;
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
    setText($('#desk-summary'),
      `${dayLong(new Date(dayStart))}${hours < 24 ? ` (${hours} hours in the test set)` : ''}: ${say(count(a, b))}. ` +
      `All ${int.format(N)} test hours: ${say(count(0, last))}.`);

    const t = state.thr;
    const note = t === 0 ? 'the rule in main.py, no hold band' : t === 1 ? 'the default in prompt_curve_signal.py' : '';
    setText(thrOut, `${t.toFixed(1)} €/MWh${note ? ` · ${note}` : ''}`);
    thrInput.setAttribute('aria-valuetext', `${t.toFixed(1)} €/MWh${note ? `, ${note}` : ''}`);
  }

  // Values of one hour of the day chart: on hover, and on a tap, which has no hover. The hour is
  // read from the position, because a touch keeps reporting the bar it started on.
  const dayHourAt = (e) => {
    const el = document.elementFromPoint(e.clientX, e.clientY);
    const k = el && dayBox.contains(el) ? el.dataset?.i : null;
    return k == null ? null : +k;
  };
  function showDay(i, clientY) {
    if (i == null) { tipDay.hidden = true; return; }
    const sig = signalOf(diff[i], state.thr);
    const shown = gapText(i, state.thr);
    fillTip(tipDay, stamp(time(i)), [
      { key: 'market', label: 'Market', value: `${num(market[i])} €/MWh` },
      { key: 'model', label: 'Model', value: `${shown.model} €/MWh` },
      { label: 'Model \u2212 market', value: shown.diff },
    ], SIGNAL_TEXT[sig]);
    const host = dayHost.getBoundingClientRect();
    const box = dayBox.getBoundingClientRect();
    const g = dayBox._geom;
    const ys = [box.top - host.top + g.y(0), box.top - host.top + g.y(diff[i])];
    placeTip(tipDay, dayHost, box.left - host.left + g.xc(time(i).getUTCHours()), clientY - host.top, [Math.min(...ys), Math.max(...ys)]);
  }
  dayBox.addEventListener('pointermove', (e) => showDay(dayHourAt(e), e.clientY));
  dayBox.addEventListener('pointerdown', (e) => showDay(dayHourAt(e), e.clientY));
  dayBox.addEventListener('pointerleave', (e) => { if (e.pointerType !== 'touch') tipDay.hidden = true; });
  dayBox.addEventListener('pointercancel', () => { tipDay.hidden = true; });
  dayBox.addEventListener('click', (e) => {
    const i = dayHourAt(e);
    if (i == null) return;
    setPin(i, true);
    showDay(i, e.clientY);   // the redraw took the tooltip down; it comes back for the pinned hour
  });

  $$('[data-pin]').forEach((btn) => btn.addEventListener('click', () => {
    if (isOff(btn)) return;
    const v = btn.dataset.pin;
    setPin(v === 'last' ? last : state.pin + +v, true);
  }));
  thrInput.addEventListener('input', () => {
    const before = signalOf(diff[state.pin], state.thr);
    state.thr = +thrInput.value;
    announce = signalOf(diff[state.pin], state.thr) !== before;
    drawDesk();
  });

  {
    const d = time(worst);
    $('#miss-text').textContent =
      `On ${dayLong(d)} at ${hh(d)} UTC the market price was ${num(market[worst])}\u00a0€/MWh and the forecast ${num(model[worst])}.`;
    $('#miss-pin').addEventListener('click', () => {
      setPin(worst, true);
      // Centred where the panel fits under the header, otherwise from its first line.
      const desk = $('#desk');
      const room = window.innerHeight - (parseFloat(getComputedStyle(document.documentElement).scrollPaddingTop) || 0);
      desk.scrollIntoView({
        block: desk.offsetHeight + 32 > room ? 'start' : 'center',
        behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth',
      });
    });
  }

  function setPin(i, reveal) {
    state.pin = clamp(i, 0, last);
    announce = true;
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

    // Month ticks, with a label on each quarter that has room for one
    S('line', { class: 'axisline', x1: left, x2: right, y1: Hh - m.b, y2: Hh - m.b }, svg);
    const quarters = [];
    for (let k = 0; k < nDays; k++) {
      const d = new Date(h0 + k * DAY);
      if (d.getUTCDate() !== 1) continue;
      const mo = d.getUTCMonth();
      const px = x(k);
      const quarter = mo % 3 === 0;
      S('line', { class: 'tickmark', x1: px, x2: px, y1: Hh - m.b, y2: Hh - m.b + (quarter ? 5 : 3) }, svg);
      if (!quarter || px > right - 20) continue;
      const first = !quarters.length;
      // On a phone the first tick (October 2018) would read as "Oct 2019" next to the year label, so it stays bare.
      if (small && first && mo !== 0) { quarters.push(null); continue; }
      const year = d.getUTCFullYear();
      const label = small ? (mo === 0 ? String(year) : MON[mo]) : (mo === 0 || first ? `${MON[mo]} ${year}` : MON[mo]);
      const w = labelWidth(label, mo === 0 ? 500 : 400);
      const anchor = px < left + 24 ? 'start' : 'middle';
      const from = anchor === 'start' ? px : px - w / 2;
      quarters.push({ px, label, anchor, from, to: from + w, strong: mo === 0 });
    }
    // The labels with a year go first; the others are kept where they clear what is already placed.
    const kept = [];
    for (const pass of [true, false]) {
      for (const q of quarters) {
        if (!q || q.strong !== pass) continue;
        if (!kept.every((p) => q.from - p.to >= 10 || p.from - q.to >= 10)) continue;
        kept.push(q);
        const text = S('text', { x: q.px, y: Hh - m.b + 18, 'text-anchor': q.anchor, class: q.strong ? 'strong-tick' : '' }, svg);
        text.textContent = q.label;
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
    trainText.textContent = small ? 'Training' : 'Training, first 80%';
    const testText = S('text', { class: 'note-text', x: x(split) + 8, y: m.t - 9 }, svg);
    testText.textContent = small ? 'Test' : 'Test, last 20%';

    // The two extremes of the period
    const kMin = Hd.min.indexOf(lo);
    const kMax = Hd.max.indexOf(hi);
    const mark = (k, v, anchor) => {
      S('circle', { class: 'dot dot-market', cx: x(k), cy: y(v), r: 4 }, svg);
      const at = x(k) + (anchor === 'start' ? 9 : -9);
      const dated = `${num(v)} · ${dayLong(new Date(h0 + k * DAY))}`;
      // The date is added where the label then stays inside the frame and clear of the split line.
      const w = labelWidth(dated);
      const from = anchor === 'start' ? at : at - w;
      const clear = from >= left && from + w <= right && (from > x(split) + 6 || from + w < x(split) - 6);
      const text = S('text', { class: 'note-text', x: at, y: y(v) + 4, 'text-anchor': anchor }, svg);
      text.textContent = clear ? dated : num(v);
    };
    mark(kMin, lo, 'start');
    mark(kMax, hi, 'end');

    const cross = S('line', { class: 'cross', y1: m.t, y2: Hh - m.b, visibility: 'hidden' }, svg);
    S('rect', { class: 'hit', x: left, y: 0, width: right - left, height: Hh - m.b + 4 }, svg);
    histBox.replaceChildren(svg);
    tipHist.hidden = true;
    Object.assign(hist, { x, y, W, cross, m });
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
    placeTip(tipHist, histFig, r.left - f.left + cx, e.clientY - f.top, [r.top - f.top + hist.y(Hd.max[k]), r.top - f.top + hist.y(Hd.min[k])]);
  }
  histBox.addEventListener('pointermove', showHistory);
  histBox.addEventListener('pointerdown', showHistory);
  histBox.addEventListener('pointerleave', (e) => { if (e.pointerType !== 'touch') hideHistory(); });
  histBox.addEventListener('click', showHistory);   // a pen without hover: leave comes before the click
  histBox.addEventListener('pointercancel', hideHistory);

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
      row.append(label, track, H('span', 'bar-value', num(d.importance, 3)));
      return row;
    }));
  }

  // ── QA table ──────────────────────────────────────────────
  // The table in the page is the report of the committed run; a rebuilt data file replaces it.
  if (data.qa?.stats) {
    const columns = ['price', 'load', 'wind', 'solar'];
    $$('#qa-table tr[data-stat]').forEach((row) => {
      const stat = data.qa.stats[row.dataset.stat];
      if (!stat) return;
      $$('td', row).forEach((cell, k) => {
        const v = stat[columns[k]];
        if (typeof v === 'number') cell.textContent = k === 0 ? num(v) : int.format(Math.round(v));
      });
    });
  }

  // ── Commentary log ────────────────────────────────────────
  {
    // The three prompts of the current module first, then the two older entries, then anything else.
    const names = [
      ['Forecast price:', 'Signal'],
      ['Write a short electricity market summary', 'Summary'],
      ['Explain why these features', 'Features'],
      ['Explain electricity price drivers', 'Drivers'],
      ['You are an electricity market analyst', 'Drivers, analyst role'],
    ];
    const entries = (data.llm_log || []).map((entry, k) => {
      const known = names.findIndex(([prefix]) => entry.prompt.startsWith(prefix));
      return { ...entry, order: known < 0 ? names.length + k : known, title: known < 0 ? `Entry ${k + 1}` : names[known][1] };
    }).sort((a, b) => a.order - b.order);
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
        btn.setAttribute('aria-controls', panel.id);
        btn.addEventListener('click', () => show(k));
        btn.addEventListener('keydown', (e) => {
          const to = { ArrowRight: k + 1, ArrowDown: k + 1, ArrowLeft: k - 1, ArrowUp: k - 1, Home: 0, End: entries.length - 1 }[e.key];
          if (to == null) return;
          e.preventDefault();
          show((to + entries.length) % entries.length, true);
        });
        tabs.appendChild(btn);
      });
      show(0);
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
    syncScrollers();
  }

  drawAll();
  // The address may name a section (…/#signal). The charts have just pushed it down, so the page goes
  // there again: one frame later, after the browser has made its own correction for the new heights.
  const arrival = performance.getEntriesByType?.('navigation')[0]?.type ?? 'navigate';
  const toSection = () => {
    // Not after a reload or a step back: there the browser restores the place the reader had.
    if (readerMoved || arrival !== 'navigate' || location.hash.length < 2) return;
    let target = null;
    try { target = document.getElementById(decodeURIComponent(location.hash.slice(1))); } catch (e) { /* not an id */ }
    if (target) target.scrollIntoView({ block: 'start', behavior: 'instant' });
  };
  const afterFrame = (fn) => requestAnimationFrame(() => requestAnimationFrame(fn));
  afterFrame(toSection);
  let lastWidth = document.documentElement.clientWidth;
  new ResizeObserver(() => {
    const w = document.documentElement.clientWidth;
    if (w === lastWidth) return;
    lastWidth = w;
    schedule(drawAll);
  }).observe(document.documentElement);
  if (document.fonts?.ready) document.fonts.ready.then(() => { drawAll(); afterFrame(toSection); });
}
