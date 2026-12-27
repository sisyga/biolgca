// The result of a comparison: a curve for one parameter, a phase diagram (heat map) for two.
import { html, useState } from '../lib.js';
import { formatNumber } from '../ui.js';
import { css } from './colour.js';

const M = { left: 62, right: 14, top: 12 };
/** The size of the drawing, in units of its letters: on a phone they would else be too small to read. */
const sizes = () => (innerWidth < 760 ? { W: 370, H: 350, lines: 2 } : { W: 560, H: 396, lines: 1 });
/** A label that fits below the axis: of “rule: parameter” the name of the rule is cut, the parameter stays. */
const short = (label) => {
  if (label.length <= 44) return label;
  const at = label.lastIndexOf(': '), name = at > 0 ? label.slice(at) : '', room = 43 - name.length;
  return room > 6 ? `${label.slice(0, room).trimEnd()}…${name}` : `${label.slice(at > 0 ? at + 2 : 0).slice(0, 43)}…`;
};

const ticks = (from, to) => {
  const size = 10 ** Math.floor(Math.log10((to - from) / 4 || 1)), step = [1, 2, 5, 10].map((f) => f * size).find((s) => (to - from) / s <= 5) ?? 10 * size;
  return Array.from({ length: Math.floor((to - from) / step + 1e-9) + 2 }, (_, i) => Number((Math.ceil(from / step - 1e-9) * step + i * step).toPrecision(8))).filter((v) => v <= to + 1e-9);
};

/** `range` names what the band shows, `single`: also a dot for every run. `onHover` and `onChoose` get the key of a group. */
export const SweepChart = ({ job, ...rest }) => (job.axes.length === 1 ? html`<${Curve} axis=${job.axes[0]} ...${rest} />` : html`<${PhaseDiagram} axes=${job.axes} ...${rest} />`);

/** What the marks stand for, as part of the picture. */
function Caption({ groups, range, single, H, lines }) {
  const n = Math.max(...groups.map((group) => group.results.length)), of = n === 1 ? '' : groups.every((group) => group.results.length === n) ? ` of ${n} runs` : ' of the runs';
  const words = n === 1 ? ['One run for each value.'] : range ? [`Line: mean${of}.${single ? ' Dots: single runs.' : ''}`, `Band: ${range}${range.startsWith('95') ? ' of the mean' : ''}.`] : [`Color: mean${of}.`];
  return (lines === 1 ? [words.join(' ')] : words).map((line, i) => html`<text x=${M.left} y=${H - 5 - 14 * (lines - 1 - i)}>${line}</text>`);
}

function Curve({ axis, groups, title, chosen, range, single, onChoose, onHover }) {
  const [hover, hovered] = useState(null), setHover = (key) => { hovered(key); onHover(key); }, { W, H, lines } = sizes(), bottomEdge = H - 48 - 14 * lines;
  const points = [...groups].sort((a, b) => a.values[0] - b.values[0]), runs = points.flatMap((group) => group.results), spread = Math.max(...runs) - Math.min(...runs);
  // of two runs, the interval may be so wide that nothing else would be seen: it is cut off then
  const all = [...runs, ...points.flatMap(({ mean, half }) => [Math.max(mean - half, Math.min(...runs) - spread / 2), Math.min(mean + half, Math.max(...runs) + spread / 2)])];
  const place = axis.log ? Math.log10 : (v) => v, [from, to] = [place(axis.values[0]), place(axis.values.at(-1))];
  const low = Math.min(...runs) >= 0 ? Math.max(0, Math.min(...all)) : Math.min(...all), high = Math.max(...all), bottom = low >= 0 && low < 0.6 * high ? 0 : low - (high - low || Math.abs(high) || 1) * 0.08, top = high + (high - bottom || 1) * 0.06;
  const px = (v) => M.left + 8 + ((place(v) - from) / (to - from || 1)) * (W - M.left - M.right - 16), py = (v) => bottomEdge - ((v - bottom) / (top - bottom)) * (bottomEdge - M.top);
  const nearest = (event) => { const box = event.currentTarget.getBoundingClientRect(), at = ((event.clientX - box.left) / box.width) * W; return points.reduce((best, group) => (Math.abs(px(group.values[0]) - at) < Math.abs(px(best.values[0]) - at) ? group : best)); };
  const marked = points.find((group) => group.key === (hover ?? chosen)), shown = axis.values.length > 9 && !axis.log ? ticks(axis.values[0], axis.values.at(-1)) : axis.values.filter((_, i) => i % Math.ceil(axis.values.length / 9) === 0);
  return html`<svg viewBox=${`0 0 ${W} ${H}`} role="img" aria-label=${`${title} against ${axis.label}`} onPointerMove=${(event) => setHover(nearest(event).key)} onPointerLeave=${() => setHover(null)} onClick=${(event) => onChoose(nearest(event).key)}>
    ${ticks(bottom, top).map((v) => html`<g><line x1=${M.left} x2=${W - M.right} y1=${py(v)} y2=${py(v)} stroke="var(--line)" /><text x=${M.left - 8} y=${py(v) + 4} text-anchor="end">${formatNumber(v, 3)}</text></g>`)}
    ${shown.map((v) => html`<text x=${px(v)} y=${bottomEdge + 18} text-anchor="middle">${formatNumber(v, 3)}</text>`)}
    <text class="title" x=${(W + M.left) / 2} y=${bottomEdge + 36} text-anchor="middle">${short(axis.label)}</text>
    ${marked && html`<line x1=${px(marked.values[0])} x2=${px(marked.values[0])} y1=${M.top} y2=${bottomEdge} stroke="var(--ink-3)" />`}
    <clipPath id="sweep-plot"><rect x=${M.left} y=${M.top} width=${W - M.left - M.right} height=${bottomEdge - M.top} /></clipPath>
    <polygon clip-path="url(#sweep-plot)" points=${[...points.map((group) => [group, 1]), ...[...points].reverse().map((group) => [group, -1])].map(([group, side]) => `${px(group.values[0])},${py(group.mean + side * group.half)}`).join(' ')} fill="var(--data)" opacity=".2" />
    ${single && points.flatMap((group) => group.results.map((v) => html`<circle cx=${px(group.values[0])} cy=${py(v)} r="3" fill="var(--ink-3)" opacity=".6" />`))}
    <polyline points=${points.map((group) => `${px(group.values[0])},${py(group.mean)}`).join(' ')} fill="none" stroke="var(--data)" stroke-width="2" stroke-linejoin="round" />
    ${points.map((group) => html`<circle cx=${px(group.values[0])} cy=${py(group.mean)} r=${marked === group ? 6.5 : 4.5} fill="var(--data)" stroke="var(--panel)" stroke-width="2" />`)}
    <${Caption} groups=${groups} range=${range} single=${single} H=${H} lines=${lines} />
  </svg>`;
}

const mix = (a, b, share) => a.map((v, i) => Math.round(v + (b[i] - v) * share));
const rgb = (name) => { const hex = css(name); return [1, 3, 5].map((start) => parseInt(hex.slice(start, start + 2), 16)); };
/** One hue from the panel to the accent colour, which works in both themes: more is further from the panel. */
export function ramp(share) {
  const [panel, accent, ink] = ['--panel-3', '--data', '--ink'].map(rgb);
  return `rgb(${(share < 0.7 ? mix(panel, accent, share / 0.7) : mix(accent, ink, ((share - 0.7) / 0.3) * 0.55)).join(' ')})`;
}

function PhaseDiagram({ axes: [across, up], groups, title, chosen, onChoose, onHover }) {
  const [hover, hovered] = useState(null), setHover = (key) => { hovered(key); onHover(key); }, { W, H, lines } = sizes(), bottomEdge = H - 48 - 14 * lines;
  const found = new Map(groups.map((group) => [group.key, group])), means = groups.map((group) => group.mean), low = Math.min(...means), high = Math.max(...means);
  const right = W - 66, w = (right - M.left) / across.values.length, h = (bottomEdge - M.top) / up.values.length;
  const some = (values) => values.map((v, i) => [v, i]).filter(([, i]) => i % Math.ceil(values.length / 8) === 0), marked = hover ?? chosen;
  return html`<svg viewBox=${`0 0 ${W} ${H}`} role="img" aria-label=${`${title} against ${across.label} and ${up.label}`} onPointerLeave=${() => setHover(null)}>
    ${up.values.flatMap((b, j) => across.values.map((a, i) => {
      const key = `${a}|${b}`, group = found.get(key), x = M.left + i * w, y = bottomEdge - (j + 1) * h;
      return html`<rect x=${x + 1} y=${y + 1} width=${Math.max(1, w - 2)} height=${Math.max(1, h - 2)} rx="2" fill=${group ? ramp((group.mean - low) / (high - low || 1)) : 'var(--panel-2)'}
        onPointerEnter=${() => setHover(key)} onClick=${() => group && onChoose(key)} />`;
    }))}
    ${marked && found.has(marked) && (() => { const [a, b] = found.get(marked).values, i = across.values.indexOf(a), j = up.values.indexOf(b); return html`<rect x=${M.left + i * w} y=${bottomEdge - (j + 1) * h} width=${w} height=${h} rx="3" fill="none" stroke="var(--ink)" stroke-width="2" pointer-events="none" />`; })()}
    ${some(across.values).map(([v, i]) => html`<text x=${M.left + (i + 0.5) * w} y=${bottomEdge + 17} text-anchor="middle">${formatNumber(v, 3)}</text>`)}
    ${some(up.values).map(([v, j]) => html`<text x=${M.left - 7} y=${bottomEdge - (j + 0.5) * h + 4} text-anchor="end">${formatNumber(v, 3)}</text>`)}
    <text class="title" x=${(right + M.left) / 2} y=${bottomEdge + 36} text-anchor="middle">${short(across.label)}</text>
    <text class="title" transform=${`translate(13 ${(bottomEdge + M.top) / 2}) rotate(-90)`} text-anchor="middle">${short(up.label)}</text>
    ${groups.length > 0 && html`<g>${Array.from({ length: 24 }, (_, i) => html`<rect x=${right + 14} y=${bottomEdge - ((i + 1) * (bottomEdge - M.top)) / 24} width="10" height=${(bottomEdge - M.top) / 24 + 0.5} fill=${ramp(i / 23)} />`)}
      ${[0, 0.5, 1].map((share) => html`<text x=${right + 28} y=${bottomEdge - share * (bottomEdge - M.top - 8)}>${formatNumber(low + share * (high - low), 2)}</text>`)}</g><${Caption} groups=${groups} H=${H} lines=${lines} />`}
  </svg>`;
}
