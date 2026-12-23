// How the cells are spread now: cells per node, or the values of a trait over the cells.
import { html, useRef, useEffect, useState, effect } from '../lib.js';
import { frame, info, ui } from '../store.js';
import { formatNumber } from '../ui.js';
import { css } from './colour.js';
import { lookingBack } from '../view/tools/lookback.js';
import { stage } from '../view/stage.js';

/** Bars of the numbers of cells per node (at most ~40 bars). */
export function cellsPerNode({ counts, shape }) {
  const per = shape.at(-1) * shape.at(-2), nodes = counts.length / per, sums = new Uint32Array(nodes);
  let top = 0;
  for (let node = 0, i = 0; node < nodes; node += 1) { let sum = 0; for (let k = 0; k < per; k += 1, i += 1) sum += counts[i]; sums[node] = sum; if (sum > top) top = sum; }
  const width = Math.max(1, Math.ceil((top + 1) / 40)), bars = new Array(Math.max(8, Math.ceil((top + 1) / width))).fill(0);
  for (const sum of sums) bars[Math.floor(sum / width)] += 1;
  return { bars: bars.map((n) => n / nodes), low: 0, width, whole: true };
}

export function valuesOf({ data }) {
  let low = Infinity, high = -Infinity;
  for (const v of data) { if (v < low) low = v; if (v > high) high = v; }
  if (!data.length) return { bars: [], low: 0, width: 1 };
  if (high - low < 1e-12) { const room = Math.abs(low) * 0.05 || 0.05; low -= room; high += room; }
  const bars = new Array(30).fill(0), width = (high - low) / 30;
  for (const v of data) bars[Math.min(29, Math.floor((v - low) / width))] += 1;
  return { bars: bars.map((n) => n / data.length), low, width };
}

/** `trait`: its name, or null for the cells per node. */
export function Histogram({ trait }) {
  const canvas = useRef(null), state = useRef(null);
  const [at, setAt] = useState(null);
  const { theme } = ui.value;
  useEffect(() => {
    const element = canvas.current;
    let timer = 0, drawn = 0;
    const draw = () => {
      timer = 0; drawn = performance.now();
      // a kept frame of the past has the cells, but not the traits of every cell
      const past = trait || lookingBack.peek() === null ? null : stage.shown.peek();
      const shown = past ?? frame.peek(), values = trait ? shown?.traitValues[trait] : null;
      if (!shown?.counts || (trait && !values)) return;
      state.current = trait ? valuesOf(values) : cellsPerNode(shown);
      paint(element, state.current, element.hover ?? null);
    };
    element.redraw = draw;
    const stop = effect(() => { void frame.value; void lookingBack.value; void stage.shown.value; if (!timer) timer = setTimeout(draw, Math.max(0, 150 - (performance.now() - drawn))); });
    const resize = new ResizeObserver(draw); resize.observe(element);
    return () => { stop(); clearTimeout(timer); resize.disconnect(); };
  }, [trait, theme]);
  const move = (event) => {
    const box = canvas.current.getBoundingClientRect(), now = state.current;
    if (!now?.bars.length) return;
    const index = Math.floor(((event.clientX - box.left - LEFT) / (box.width - LEFT - 6)) * now.bars.length);
    const inside = index >= 0 && index < now.bars.length;
    canvas.current.hover = inside ? index : null;
    const from = now.low + index * now.width;
    setAt(inside ? `${now.whole ? (now.width === 1 ? `${from} ${from === 1 ? 'cell' : 'cells'}` : `${from} to ${from + now.width - 1} cells`) : `${formatNumber(from, 3)} to ${formatNumber(from + now.width, 3)}`}: ${formatNumber(100 * now.bars[index], 3)} % of the ${trait ? 'cells' : 'nodes'}` : null);
    paint(canvas.current, now, canvas.current.hover);
  };
  return html`<div class="plot-at">${at}</div><div class="plot-body"><canvas class="histogram" ref=${canvas} role="img" aria-label=${trait ? `Distribution of ${trait}` : 'Distribution of cells per node'}
    onPointerMove=${move} onPointerLeave=${() => { canvas.current.hover = null; setAt(null); canvas.current.redraw?.(); }}></canvas></div>`;
}

const LEFT = 48;

/** The upper end of an axis from 0 that holds `value`, and the distance of its two or three marks. */
function niceTop(value) {
  const size = 10 ** Math.floor(Math.log10(value)), mark = [0.5, 1, 2, 2.5, 5].map((factor) => factor * size).find((step) => value / step <= 3) ?? 5 * size;
  return [mark * Math.ceil(value / mark - 1e-9), mark];
}

function paint(canvas, { bars, low, width, whole }, hover) {
  const ratio = devicePixelRatio || 1, w = canvas.clientWidth, h = canvas.clientHeight;
  if (!w || !bars.length) return;
  canvas.width = Math.round(w * ratio); canvas.height = Math.round(h * ratio);
  const ctx = canvas.getContext('2d'); ctx.scale(ratio, ratio);
  const [top, mark] = niceTop(Math.max(...bars) || 1), bottom = h - 22, height = bottom - 8, step = (w - LEFT - 6) / bars.length;
  ctx.font = `11px ${css('--font')}`; ctx.fillStyle = css('--ink-3'); ctx.strokeStyle = css('--line'); ctx.lineWidth = 1;
  ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
  for (let level = 0; level <= top * 1.001; level += mark) { const y = Math.round(bottom - (level / top) * height) + 0.5; ctx.beginPath(); ctx.moveTo(LEFT, y); ctx.lineTo(w - 6, y); ctx.stroke(); ctx.fillText(`${formatNumber(100 * level, 2)} %`, LEFT - 5, y); }
  ctx.textAlign = 'center'; ctx.textBaseline = 'top';
  const every = Math.max(1, Math.ceil(bars.length / 6));
  bars.forEach((_, i) => { if (i % every === 0) ctx.fillText(whole ? String(low + i * width) : formatNumber(low + i * width, 3), LEFT + (whole ? i + 0.5 : i) * step, bottom + 5); });
  const gap = step > 6 ? 2 : step > 3 ? 1 : 0;
  bars.forEach((value, i) => {
    if (!value) return;
    const y = bottom - Math.max(1, (value / top) * height), radius = Math.min(3, (step - gap) / 2);
    ctx.fillStyle = css('--data'); ctx.globalAlpha = hover === null || hover === i ? 1 : 0.55;
    ctx.beginPath(); ctx.roundRect(LEFT + i * step + gap / 2, y, step - gap, bottom - y, [radius, radius, 0, 0]); ctx.fill();
  });
  ctx.globalAlpha = 1;
}
