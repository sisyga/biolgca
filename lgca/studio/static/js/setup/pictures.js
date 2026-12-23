// Small drawings of lattices as SVG: one node with its channels, a patch of a lattice, what happens at the
// edge. They draw with the colour of the text around them (currentColor); only cells have colours of their own.
import { html } from '../lib.js';

const TAU = 2 * Math.PI;
const round = (value) => Math.round(value * 100) / 100;
const circle = (n, start = 0) => Array.from({ length: n }, (_, i) => [Math.cos(start + (TAU * i) / n), Math.sin(start + (TAU * i) / n)]);

/** Velocity vectors of a geometry, in the order of the channels (y and z point up). */
export function velocities(geometry) {
  if (geometry === 'lin') return [[1, 0], [-1, 0]];
  if (geometry === 'square') return circle(4);
  if (geometry === 'hex') return circle(6);
  if (geometry === 'cubic') return [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]];
  const around = [-1, 0, 1], all = [];
  for (const x of around) for (const y of around) for (const z of around) if (x || y || z) all.push([x, y, z]);
  return all;
}

/** A point in space seen a little from above and from the side: `[x, y (up), depth]`. */
export function project([x, y, z = 0]) {
  const a = 0.5, e = 0.36;
  const depth = -x * Math.sin(a) + y * Math.cos(a);
  return [x * Math.cos(a) + y * Math.sin(a), z * Math.cos(e) + depth * Math.sin(e), depth];
}

const polygon = (points) => points.map(([x, y]) => `${round(x)},${round(-y)}`).join(' ');

/** Outline of a node whose sides are at the distance `r` from its centre. */
function outline(geometry, r) {
  if (geometry === 'lin') return [[-r, -0.46 * r], [r, -0.46 * r], [r, 0.46 * r], [-r, 0.46 * r]];
  if (geometry === 'square') return [[-r, -r], [r, -r], [r, r], [-r, r]];
  return circle(6, TAU / 12).map(([x, y]) => [x * r * 1.1547, y * r * 1.1547]);
}

/** Edges of the cube around a 3D node: `[from, to, hidden]`. */
function cube(r) {
  const corners = [];
  for (const x of [-1, 1]) for (const y of [-1, 1]) for (const z of [-1, 1]) corners.push([x, y, z]);
  const edges = [];
  for (const a of corners) for (const b of corners) {
    if (a.reduce((sum, v, i) => sum + Math.abs(v - b[i]), 0) !== 2 || a.join() > b.join()) continue;
    const hidden = [a, b].some((p) => p[0] === -1 && p[1] === 1 && p[2] === -1);  // the corner behind the cube
    edges.push([project(a.map((v) => v * r)), project(b.map((v) => v * r)), hidden]);
  }
  return edges;
}

/** Places for `n` resting cells around the centre of the node, within the radius `space`. */
function restPlaces(n, space) {
  if (n === 1) return { places: [[0, 0]], r: Math.min(6.2, space * 0.5) };
  if (n <= 6) return { places: circle(n, TAU / 4).map(([x, y]) => [x * space * 0.6, y * space * 0.6]), r: Math.min(5.4, (space * 0.6 * Math.sin(Math.PI / n)) * 0.86) };
  if (n === 7) return { places: [[0, 0], ...circle(6, TAU / 4).map(([x, y]) => [x * space * 0.66, y * space * 0.66])], r: space * 0.28 };
  const golden = TAU * 0.381966;
  return { places: Array.from({ length: n }, (_, i) => { const d = space * 0.94 * Math.sqrt((i + 0.5) / n); return [d * Math.cos(i * golden), d * Math.sin(i * golden)]; }), r: (0.78 * space) / Math.sqrt(n) };
}

const slice = (x, y, r, i, n) => {
  const a = -TAU / 4 + (TAU * i) / n, b = a + TAU / n;
  return `M${round(x)} ${round(-y)}L${round(x + r * Math.cos(a))} ${round(-y + r * Math.sin(a))}A${round(r)} ${round(r)} 0 ${n < 2 ? 1 : 0} 1 ${round(x + r * Math.cos(b))} ${round(-y + r * Math.sin(b))}Z`;
};

/** One channel: an open ring, filled with the colour of the cells in it (a slice for each type of cell). */
function Channel({ x, y, r, counts, species, fade = 1, stroke, title, numbers }) {
  const total = counts.reduce((sum, n) => sum + n, 0), several = counts.length > 1;
  return html`<g opacity=${round(fade)}>${title && html`<title>${title}</title>`}
    ${total > 0 && html`<circle cx=${round(x)} cy=${round(-y)} r=${round(r * 1.75)} fill=${species[counts.findIndex((n) => n > 0)]?.color} opacity=".2" />`}
    <circle cx=${round(x)} cy=${round(-y)} r=${round(r)} fill="none" stroke="currentColor" stroke-width=${stroke} opacity=${total ? 0.35 : 0.62} />
    ${counts.map((n, i) => n > 0 && (several
      ? html`<path d=${slice(x, y, r, i, counts.length)} fill=${species[i]?.color} />`
      : html`<circle cx=${round(x)} cy=${round(-y)} r=${round(r)} fill=${species[i]?.color} />`))}
    ${several && r > 3.4 && counts.map((_, i) => html`<line x1=${round(x)} y1=${round(-y)} x2=${round(x + r * Math.sin((TAU * i) / counts.length))} y2=${round(-y - r * Math.cos((TAU * i) / counts.length))} stroke="currentColor" stroke-width=${stroke * 0.7} opacity=".4" />`)}
    ${(total > 1 || numbers) && total > 0 && !several && r > 4 && html`<text x=${round(x)} y=${round(-y + r * 0.42)} text-anchor="middle" font-size=${round(r * 1.25)} font-weight="650" fill="#06140f" stroke="none">${total}</text>`}
  </g>`;
}

const DEFAULT_CELLS = [{ name: 'cells', color: 'var(--cell-1)' }];

/**
 * One node with its channels: a place for a cell moving in each direction, resting places in the middle.
 * `occupied`: the cells in each channel, velocity channels first (numbers or booleans), or one such list per
 * type of cell; `species`: `[{name, color}]`; `size`: width in CSS pixels.
 */
export function NodePicture({ geometry = 'hex', rest = 0, occupied = [], size = 96, species = DEFAULT_CELLS, numbers = false, label, titles = true }) {
  const vectors = velocities(geometry), solid = vectors[0].length === 3, many = vectors.length > 6;
  const colours = species.length ? species : DEFAULT_CELLS;
  const lists = Array.isArray(occupied[0]) ? occupied : [occupied];
  const cells = (channel) => lists.map((list) => Number(list[channel] ?? 0));
  const line = Math.max(1, Math.min(2.6, 100 / size));  // about one pixel at any size
  const reach = solid ? (many ? 23 : 29) : 25, side = 35;
  const places = vectors.map((vector, index) => {
    const [x, y, depth] = solid ? project(vector) : [...vector, 0];
    return { x: x * reach, y: y * reach, depth, index };
  }).sort((a, b) => b.depth - a.depth);
  const socket = many ? 3.3 : rest > 12 ? 5.4 : 6.2;
  const space = solid ? (many ? 8 : 12) : 13.5, crowded = rest > 40;
  const resting = restPlaces(crowded ? 1 : rest, space);
  const restCounts = (index) => (crowded ? lists.map((list) => list.slice(vectors.length).reduce((sum, n) => sum + Number(n), 0)) : cells(vectors.length + index));
  const text = label ?? `A node with ${vectors.length} directions${rest ? ` and ${rest} rest ${rest === 1 ? 'channel' : 'channels'}` : ''}`;
  return html`<svg class="node-picture" viewBox=${geometry === 'lin' ? '-50 -20 100 40' : '-50 -50 100 100'} width=${size} height=${geometry === 'lin' ? size * 0.4 : size} role="img" aria-label=${text}>
    ${solid ? html`<g fill="none" stroke="currentColor" stroke-width=${line} stroke-linejoin="round">${cube(many ? 23 : 21).map(([a, b, hidden]) => html`
        <line x1=${round(a[0])} y1=${round(-a[1])} x2=${round(b[0])} y2=${round(-b[1])} opacity=${hidden ? 0.16 : 0.34} stroke-dasharray=${hidden ? `${2 * line} ${2 * line}` : undefined} />`)}</g>`
      : html`<polygon points=${polygon(outline(geometry, side))} fill="currentColor" fill-opacity=".05" stroke="currentColor" stroke-opacity=".34" stroke-width=${line} stroke-linejoin="round" />`}
    ${places.map(({ x, y, depth, index }) => {
      const length = Math.hypot(x, y) || 1, ux = x / length, uy = y / length;
      const from = Math.min(length * 0.55, rest ? space + 1 : 3), to = length - socket;
      const fade = solid ? 0.95 - 0.32 * Math.max(-0.4, depth) : 1;
      const tip = solid ? length + socket + 8 : 47, wing = 3.4;
      return html`${to > from && html`<line x1=${round(ux * from)} y1=${round(-uy * from)} x2=${round(ux * to)} y2=${round(-uy * to)} stroke="currentColor" stroke-width=${line} opacity=${round(0.4 * fade)} />`}
        ${!many && html`<line x1=${round(ux * (length + socket))} y1=${round(-uy * (length + socket))} x2=${round(ux * tip)} y2=${round(-uy * tip)} stroke="currentColor" stroke-width=${line} opacity=${round(0.6 * fade)} />`}
        ${!many && html`<path d=${`M${round(ux * (tip - wing) - uy * wing)} ${round(-(uy * (tip - wing) + ux * wing))}L${round(ux * tip)} ${round(-uy * tip)}L${round(ux * (tip - wing) + uy * wing)} ${round(-(uy * (tip - wing) - ux * wing))}`} fill="none" stroke="currentColor" stroke-width=${line * 1.25} stroke-linecap="round" stroke-linejoin="round" opacity=${round(0.75 * fade)} />`}
        <${Channel} x=${x} y=${y} r=${socket} counts=${cells(index)} species=${colours} fade=${fade} stroke=${line} numbers=${numbers} title=${titles ? `Channel ${index}: cells moving this way` : null} />`;
    })}
    ${rest > 0 && resting.places.map(([x, y], index) => html`<${Channel} x=${x} y=${y} r=${crowded ? 9 : resting.r} counts=${restCounts(index)} species=${colours} stroke=${line} numbers=${numbers} title=${titles ? (crowded ? `${rest} rest channels` : `Rest channel ${vectors.length + index}: cells that stay`) : null} />`)}
    ${crowded && html`<text x="0" y="18" text-anchor="middle" font-size="8" fill="currentColor">×${rest}</text>`}
  </svg>`;
}

/** A patch of a lattice: nodes and the links along which cells move. */
export function LatticePicture({ geometry = 'hex', size = 64, label }) {
  const points = [], links = [];
  if (geometry === 'lin') for (let x = -2; x <= 2; x += 1) points.push([x, 0, 0]);
  else if (geometry === 'square') for (let x = -2; x <= 2; x += 1) for (let y = -2; y <= 2; y += 1) points.push([x, y, 0]);
  else if (geometry === 'hex') for (let q = -2; q <= 2; q += 1) for (let s = -2; s <= 2; s += 1) { if (Math.abs(q + s) <= 2) points.push([q + s / 2, (s * Math.sqrt(3)) / 2, 0]); }
  else for (const x of [-1, 0, 1]) for (const y of [-1, 0, 1]) for (const z of [-1, 0, 1]) points.push([1.35 * x, 1.35 * y, 1.35 * z]);
  const solid = ['cubic', 'moore'].includes(geometry), unit = solid ? 1.35 : 1;
  const limit = geometry === 'moore' ? 1.45 * unit : 1.01 * unit;
  const at = (p) => (solid ? project(p) : [p[0], p[1], 0]).map((v) => v * (solid ? 16.5 : 19.5));
  points.forEach((a, i) => points.slice(i + 1).forEach((b) => { if (Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) <= limit) links.push([at(a), at(b), a]); }));
  const line = Math.max(1, 100 / size);
  return html`<svg class="lattice-picture" viewBox="-50 -50 100 100" width=${size} height=${size} role="img" aria-label=${label ?? `${geometry} lattice`}>
    ${links.map(([a, b]) => html`<line x1=${round(a[0])} y1=${round(-a[1])} x2=${round(b[0])} y2=${round(-b[1])} stroke="currentColor" stroke-width=${line * 0.8} opacity=${geometry === 'moore' ? 0.14 : 0.34} />`)}
    ${points.map((p) => { const [x, y, depth] = at(p); return html`<circle cx=${round(x)} cy=${round(-y)} r=${solid ? 3 - depth / 30 : 3.6} fill="currentColor" opacity=${solid ? 0.8 - depth / 90 : 0.85} />`; })}</svg>`;
}

/** What happens to a cell at the edge: `boundary` is periodic, reflecting or absorbing. */
export function BoundaryPicture({ boundary = 'periodic', width = 72, color = 'var(--cell-1)', label }) {
  const texts = { periodic: 'A cell that leaves on the right comes back on the left', reflecting: 'A cell bounces back from the wall', absorbing: 'A cell that crosses the edge is gone', inflow: 'Cells flow in from the edge' };
  const wall = boundary === 'reflecting' ? { 'stroke-width': 2.6, opacity: 0.9 } : { 'stroke-width': 1.3, opacity: 0.6, 'stroke-dasharray': boundary === 'absorbing' ? '1.2 3' : '4 3' };
  const move = (d, extra = {}) => html`<path d=${d} fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round" opacity=".75" ...${extra} />`;
  const cell = (x, y, opacity = 1) => html`<circle cx=${x} cy=${y} r="4.2" fill=${color} opacity=${opacity} />`;
  return html`<svg class="boundary-picture" viewBox="0 0 72 44" width=${width} height=${(width * 44) / 72} role="img" aria-label=${label ?? texts[boundary]}>
    <rect x="14" y="5" width="44" height="34" fill="currentColor" fill-opacity=".05" stroke="none" />
    <path d="M14 5H58M14 39H58" fill="none" stroke="currentColor" ...${wall} /><path d="M14 5V39M58 5V39" fill="none" stroke="currentColor" ...${wall} />
    ${boundary === 'periodic' && html`${move('M47 15H67m-3.4-3.2L67 15l-3.4 3.2')}${cell(42, 15)}${move('M4 29H21m-3.4-3.2L21 29l-3.4 3.2')}${cell(29, 29, 0.55)}`}
    ${boundary === 'reflecting' && html`${move('M34 13.6L54.5 21.5L37 28.6m1.6-4.2L37 28.6l4.4 1.3')}${cell(29, 12)}${cell(31, 31, 0.55)}`}
    ${boundary === 'absorbing' && html`${move('M41 22H56')}${move('M58 22H68m-3.4-3.2L68 22l-3.4 3.2', { 'stroke-dasharray': '2 2.4', opacity: 0.4 })}${cell(35, 22)}`}
    ${boundary === 'inflow' && html`${move('M4 15H24m-3.4-3.2L24 15l-3.4 3.2')}${move('M4 29H24m-3.4-3.2L24 29l-3.4 3.2')}${cell(31, 15)}${cell(31, 29)}`}
  </svg>`;
}
