// One measurement over time: a line chart (uPlot) that follows the run without rendering components.
import uPlot from 'uplot';
import { html, useRef, useEffect, effect } from '../lib.js';
import { series, ui } from '../store.js';
import { lookingBack } from '../view/tools/lookback.js';
import { formatNumber } from '../ui.js';
import { css } from './colour.js';

const POINTS = 1200;       // more points than pixels only cost time
const INTERVAL = 90;       // ms between two redraws while the model runs
const linked = uPlot.sync('studio');

/** The data of `names` from step `from` on, thinned to about POINTS rows. */
export function select(names, from) {
  const { steps, values } = series;
  let first = 0;
  if (from > 0) { let last = steps.length; while (first < last) { const middle = (first + last) >> 1; if (steps[middle] < from) first = middle + 1; else last = middle; } }
  const stride = Math.max(1, Math.ceil((steps.length - first) / POINTS));
  const rows = [];
  for (let i = first; i < steps.length; i += stride) rows.push(i);
  if (rows.length && rows.at(-1) !== steps.length - 1) rows.push(steps.length - 1);
  return [rows.map((i) => steps[i]), ...names.map((name) => rows.map((i) => values[name]?.[i] ?? null))];
}

/** `lines`: `{name, colour, label}`; `spread`: `{name, fill}`, the measure drawn as a band of plus and minus its value. */
export function Timeline({ lines, spread, last, log, whole, unit, onCursor }) {
  const host = useRef(null), plot = useRef(null), props = useRef({});
  props.current = { last, onCursor };
  const names = lines.map((line) => line.name).join('|');
  const { theme } = ui.value;

  useEffect(() => {
    const element = host.current, ink = css('--ink-3'), grid = css('--line');
    const font = `11px ${css('--font')}`, first = spread ? 3 : 1;
    const spreadOf = (row, sign) => row[1].map((value, i) => (value === null || row[2][i] === null ? null : value + sign * row[2][i]));
    const options = {
      width: Math.max(80, element.clientWidth), height: element.clientHeight, legend: { show: false }, pxAlign: true, padding: [6, 14, 0, 0],
      cursor: { sync: { key: linked.key, setSeries: false }, drag: { x: false, y: false }, points: { size: 7, width: 2, stroke: css('--panel'), fill: (u, i) => u.series[i]._colour } , y: false },
      scales: { x: { time: false, range: (u, low, high) => (high > low ? [low, high] : [low ?? 0, (low ?? 0) + 1]) },
        y: { distr: log ? 3 : 1, range: log ? undefined : (u, low, high) => limits(low, high, unit) } },
      axes: [
        { stroke: ink, font, size: 22, gap: 3, grid: { show: false }, ticks: { show: false }, space: 60, values: (u, ticks) => ticks.map((v) => (Number.isInteger(v) ? short(v) : '')) },
        { stroke: ink, font, size: 42, gap: 4, grid: { stroke: grid, width: 1 }, ticks: { show: false }, space: 28, values: (u, ticks) => ticks.map((v) => (v === null || (whole && !Number.isInteger(v)) ? '' : short(v))) },
      ],
      // the band lies below the line, so its two edges come first
      series: [{}, ...(spread ? [-1, 1].map(() => ({ stroke: 'transparent', _colour: 'transparent', width: 0, points: { show: false } })) : []),
        ...lines.map((line) => ({ stroke: line.colour, _colour: line.colour, width: 2, points: { show: false }, spanGaps: true }))],
      bands: spread ? [{ series: [2, 1], fill: spread.fill }] : [],
      hooks: {
        setCursor: [(u) => props.current.onCursor?.(u.cursor.idx === null || u.cursor.idx === undefined ? null : { step: u.data[0][u.cursor.idx], values: lines.map((_, i) => u.data[i + first][u.cursor.idx]) })],
        draw: [(u) => { drawChanges(u, ink); drawPast(u, css('--warn')); }],
      },
    };
    const data = () => {
      const from = props.current.last ? (series.steps.at(-1) ?? 0) - props.current.last : 0;
      if (!spread) return select(lines.map((line) => line.name), from);
      const rows = select([lines[0].name, spread.name], from);
      return [rows[0], spreadOf(rows, -1), spreadOf(rows, 1), rows[1]];
    };
    const chart = plot.current = new uPlot(options, data(), element);
    let timer = 0, drawn = 0;
    const redraw = () => { timer = 0; drawn = performance.now(); chart.setData(data()); };
    const stop = effect(() => { void series.version.value; void lookingBack.value; if (!timer) timer = setTimeout(redraw, Math.max(0, INTERVAL - (performance.now() - drawn))); });
    const resize = new ResizeObserver(() => { if (element.clientWidth > 40) chart.setSize({ width: element.clientWidth, height: element.clientHeight }); });
    resize.observe(element);
    chart.refresh = redraw;
    return () => { stop(); clearTimeout(timer); resize.disconnect(); chart.destroy(); };
  }, [names, theme, log, spread?.name, lines.map((line) => line.colour).join()]);
  useEffect(() => { plot.current?.refresh?.(); }, [last]);
  return html`<div class="plot-body" ref=${host}></div>`;
}

const short = (value) => (Math.abs(value) >= 1e6 ? `${formatNumber(value / 1e6, 3)}M` : Math.abs(value) >= 1e4 ? `${formatNumber(value / 1e3, 3)}k` : formatNumber(value, 3));

function limits(low, high, unit) {
  if (low === null || high === null) return [0, 1];
  if (unit === 'fraction') return [0, 1];
  const bottom = low >= 0 && low < 0.5 * high ? 0 : low, room = (high - bottom || Math.abs(high) || 1) * 0.08;
  return [bottom === 0 ? 0 : bottom - room, high + room];
}

/** A line at the past step that the lattice shows. */
function drawPast(u, colour) {
  const step = lookingBack.peek();
  if (step === null || step < u.scales.x.min || step > u.scales.x.max) return;
  const { ctx, bbox } = u, x = Math.round(u.valToPos(step, 'x', true));
  ctx.save(); ctx.strokeStyle = colour; ctx.lineWidth = 1.5 * devicePixelRatio;
  ctx.beginPath(); ctx.moveTo(x, bbox.top); ctx.lineTo(x, bbox.top + bbox.height); ctx.stroke(); ctx.restore();
}

/** Dashed lines where the model was changed while it ran. */
function drawChanges(u, colour) {
  if (!series.changes.length) return;
  const { ctx, bbox } = u;
  ctx.save(); ctx.strokeStyle = colour; ctx.lineWidth = devicePixelRatio; ctx.setLineDash([3 * devicePixelRatio, 3 * devicePixelRatio]); ctx.globalAlpha = 0.7;
  for (const step of series.changes) {
    if (step < u.scales.x.min || step > u.scales.x.max) continue;
    const x = Math.round(u.valToPos(step, 'x', true));
    ctx.beginPath(); ctx.moveTo(x, bbox.top); ctx.lineTo(x, bbox.top + bbox.height); ctx.stroke();
  }
  ctx.restore();
}
