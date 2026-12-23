// Small pictures of what a rule does to a few cells: dots are cells, tails and arrows their directions.
import { html } from '../lib.js';
import { Icon } from '../icons.js';

const rad = (degrees) => (degrees * Math.PI) / 180;
const at = (x, y, angle, r) => [x + r * Math.cos(rad(angle)), y - r * Math.sin(rad(angle))];
/** An arrow from (x, y), `angle` in degrees, y up. */
function Arrow({ faint, both, ...place }) {
  const x = Number(place.x), y = Number(place.y), angle = Number(place.angle ?? 0), length = Number(place.length ?? 14);  // htm hands over text
  const [tx, ty] = at(x, y, angle, length), head = (hx, hy, a) => { const [ax, ay] = at(hx, hy, a + 150, 4.5), [bx, by] = at(hx, hy, a - 150, 4.5); return `M${ax} ${ay}L${hx} ${hy}L${bx} ${by}`; };
  const [sx, sy] = both ? at(x, y, angle + 180, length) : [x, y];
  return html`<path class=${faint ? 'pic-line faint' : 'pic-line'} d=${`M${sx} ${sy}L${tx} ${ty}${head(tx, ty, angle)}${both ? head(sx, sy, angle + 180) : ''}`} />`;
}
const Cell = ({ x, y, r = 3.6, kind = '' }) => html`<circle class=${`pic-cell ${kind}`} cx=${x} cy=${y} r=${r} />`;
const Mover = ({ x, y, angle, length = 13, faint, kind }) => html`<${Arrow} x=${x} y=${y} angle=${angle} length=${length} faint=${faint} /><${Cell} x=${x} y=${y} kind=${kind} />`;
const many = (list, render) => list.map((item, i) => render(...item, i));

const PICTURES = {
  random_walk: () => html`${many([[90], [30], [-30], [-90], [-150], [150]], (angle, i) => { const [x, y] = at(32, 24, angle, 6); return html`<${Arrow} x=${x} y=${y} angle=${angle} length=11 faint=${i % 2 === 1} />`; })}<${Cell} x=32 y=24 r=4.5 />`,
  polar_alignment: () => many([[12, 34, 24], [26, 17, 30], [30, 38, 28], [44, 24, 34], [46, 40, 26]], (x, y, angle) => html`<${Mover} x=${x} y=${y} angle=${angle} />`),
  nematic_alignment: () => many([[16, 15, 0], [32, 25, 0], [46, 14, 0], [18, 36, 0], [48, 36, 0]], (x, y, angle, i) => html`<${Mover} x=${x} y=${y} angle=${i % 2 ? 180 + angle : angle} length=11 />`),
  persistent_walk: () => html`<path class="pic-line faint" stroke-dasharray="2 4" d="M6 40L36 22" />${many([[6, 40], [21, 31]], (x, y) => html`<${Cell} x=${x} y=${y} kind="faint" />`)}<${Mover} x=36 y=22 angle=31 length=19 />`,
  aggregation: () => html`${many([[32, 24], [38, 20], [38, 28], [30, 31], [28, 18]], (x, y) => html`<${Cell} x=${x} y=${y} />`)}${many([[6, 10, -28], [6, 38, 28], [58, 8, 218], [58, 41, 142]], (x, y, angle) => html`<${Mover} x=${x} y=${y} angle=${angle} length=12 />`)}`,
  steric_repulsion: () => html`${many([[28, 21], [36, 21], [32, 28]], (x, y) => html`<${Cell} x=${x} y=${y} kind="faint" />`)}${many([[32, 11, 90], [45, 18, 25], [44, 33, -35], [20, 33, 215], [19, 18, 155]], (x, y, angle) => html`<${Mover} x=${x} y=${y} angle=${angle} length=10 />`)}`,
  chemotaxis: () => html`${[0, 1, 2, 3, 4, 5, 6, 7].map((i) => html`<rect class="pic-field" x=${i * 8} y="4" width="8" height="40" style=${{ opacity: 0.04 + i * 0.07 }} />`)}${many([[10, 14, 4], [22, 34, 10], [34, 18, -8]], (x, y, angle) => html`<${Mover} x=${x} y=${y} angle=${angle} length=15 />`)}`,
  directed_motion: () => html`${[10, 24, 38].map((y) => html`<path class="pic-line faint" d=${`M4 ${y}c10 -6 18 6 28 0s18 6 28 0`} />`)}${many([[16, 17, 0], [34, 31, 0]], (x, y, angle) => html`<${Mover} x=${x} y=${y} angle=${angle} length=16 />`)}`,
  contact_guidance: () => html`${[0, 1, 2, 3, 4].map((i) => html`<path class="pic-line faint" d=${`M${2 + i * 11} 44L${20 + i * 11} 4`} />`)}<${Arrow} x=32 y=24 angle=66 length=15 both /><${Cell} x=32 y=24 r=4.5 />`,
  resting_bias: () => html`<circle class="pic-ring" cx="32" cy="24" r="14" /><${Cell} x=28 y=24 /><${Cell} x=37 y=24 />`,
  resting: () => html`<circle class="pic-ring" cx="17" cy="24" r="10" /><${Cell} x=17 y=24 /><${Mover} x=40 y=24 angle=0 length=15 />`,
  go_or_rest: () => html`<${Mover} x=8 y=24 angle=0 length=13 /><path class="pic-line faint" d="M29 18h8m-3 -3l3 3l-3 3M37 30h-8m3 -3l-3 3l3 3" /><circle class="pic-ring" cx="52" cy="24" r="9" /><${Cell} x=49 y=24 r=3 /><${Cell} x=55.5 y=24 r=3 />`,
  birth_death: () => html`<${Cell} x=10 y=17 /><${Arrow} x=18 y=17 angle=0 length=12 faint /><${Cell} x=40 y=13 /><${Cell} x=47 y=20 /><${Cell} x=10 y=36 kind="faint" /><${Arrow} x=18 y=36 angle=0 length=12 faint /><path class="pic-line faint" d="M40 33l7 7m0 -7l-7 7" />`,
  'go_or_grow.growth': () => html`<circle class="pic-ring" cx="14" cy="24" r="9" /><${Cell} x=14 y=24 /><${Arrow} x=27 y=24 angle=0 length=9 faint /><circle class="pic-ring" cx="51" cy="24" r="10" /><${Cell} x=47 y=21 /><${Cell} x=54.5 y=27 />`,
  phenotype_switch: () => html`<${Cell} x=13 y=24 r=6 /><${Cell} x=51 y=24 r=6 kind="other" /><path class="pic-line" d="M23 17c5 -5 13 -5 18 0m-4.5 -.5l4.5 .5l.3 -4.6M41 31c-5 5 -13 5 -18 0m4.5 .5l-4.5 -.5l-.3 4.6" />`,
  trait_switch: () => html`<${Cell} x=13 y=24 r=6 kind="faint" /><${Arrow} x=24 y=24 angle=0 length=13 faint /><${Cell} x=51 y=24 r=6 /><path class="pic-line" d="M51 11v3M51 34v3M38 24h.1M62 24h.1" />`,
  pde: () => html`${[18, 13, 8].map((r, i) => html`<circle class="pic-field" cx="32" cy="24" r=${r} style=${{ opacity: 0.14 + i * 0.12 }} />`)}<${Cell} x=32 y=24 />${many([[45, 11, 45], [45, 37, -45], [19, 11, 135], [19, 37, 225]], (x, y, angle) => html`<${Arrow} x=${x} y=${y} angle=${angle} length=7 faint />`)}`,
  reorientation: () => html`<${Arrow} x=32 y=30 angle=145 length=20 faint /><${Arrow} x=32 y=30 angle=35 length=20 faint /><${Arrow} x=32 y=30 angle=72 length=23 /><${Cell} x=32 y=30 r=4.5 />`,
  excitable_medium: () => html`${[8, 15, 22].map((r) => html`<path class="pic-line" style=${{ opacity: 1.15 - r / 26 }} d=${`M${32 - r * 0.9} ${32 - r * 0.6}A${r} ${r} 0 0 1 ${32 + r * 0.9} ${32 - r * 0.6}`} />`)}<${Cell} x=32 y=34 />`,
  evolution: () => html`<path class="pic-line faint" d="M10 24h10M20 24V12h14M20 24v12h14M34 12V6h14M34 12v7h14M34 36h14" /><${Cell} x=10 y=24 kind="faint" /><${Cell} x=50 y=6 kind="other" /><${Cell} x=50 y=19 /><${Cell} x=50 y=36 kind="faint" />`,
};
PICTURES['go_or_grow.switch'] = PICTURES.go_or_rest;
PICTURES['custom.rest_or_align'] = PICTURES.polar_alignment;
PICTURES['jamming.influx'] = PICTURES.directed_motion;

/** The picture of a rule; its icon if there is none. */
export function Picture({ entry, width = 64 }) {
  const draw = PICTURES[entry.name] || (entry.group === 'evolution' ? PICTURES.evolution : null);
  return html`<span class="rx-picture" style=${{ width: `${width}px`, height: `${width * 0.75}px` }} aria-hidden="true">${draw ? html`<svg viewBox="0 0 64 48" width=${width} height=${width * 0.75}>${draw()}</svg>` : html`<${Icon} name=${entry.icon} size=${24} stroke=${1.5} />`}</span>`;
}

/** Blocks of a sentence, for "Create your own interaction" and, with `cue`, for "Create your own cue". */
export function BlocksPicture({ cue }) {
  const block = (x, y, w, color) => `M${x} ${y + 4}a4 4 0 0 1 4 -4h8l3 4h9l3 -4h${w - 31}a4 4 0 0 1 4 4v16a4 4 0 0 1 -4 4h${31 - w}l-3 4h-9l-3 -4h-8a4 4 0 0 1 -4 -4z|${color}`;
  const pill = (x, y, w) => html`<rect class="own-pill" x=${x} y=${y} width=${w} height="12" rx="6" />`;
  if (cue) return html`<svg class="own-picture" viewBox="0 0 230 74" aria-hidden="true">
    ${[block(6, 6, 206, 'var(--movement)'), block(20, 34, 198, 'var(--movement)')].map((item) => { const [d, color] = item.split('|'); return html`<path d=${d} style=${{ fill: color }} />`; })}
    ${pill(130, 12, 72)}${pill(112, 40, 96)}
    <g class="own-text"><text x="14" y="22">cells prefer to go</text><text x="28" y="50">with strength</text></g></svg>`;
  return html`<svg class="own-picture" viewBox="0 0 230 104" aria-hidden="true">
    ${[block(6, 6, 206, 'var(--sensing)'), block(20, 34, 198, 'var(--growth)'), block(20, 62, 160, 'var(--movement)')].map((item) => { const [d, color] = item.split('|'); return html`<path d=${d} style=${{ fill: color }} />`; })}
    ${pill(68, 12, 60)}${pill(136, 12, 28)}${pill(76, 40, 44)}${pill(150, 40, 54)}${pill(80, 68, 84)}
    <g class="own-text"><text x="14" y="22">for each</text><text x="28" y="50">divide</text><text x="124" y="50">with</text><text x="28" y="78">turn</text></g></svg>`;
}
