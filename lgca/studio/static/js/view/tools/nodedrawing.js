// A node under the magnifier: its channels as they lie on the lattice, with the nodes around it.
import { html } from '../../lib.js';
import { coordinates, directionName, nearest, neighbour, position, indexOf } from './geometry.js';

const TURN = Math.acos(1 / 1.9);
const POOL = 9;              // more rest channels than this, over all types, are drawn together

/** A cell that points where it is going: a drop with its nose along +x. */
const drop = (r) => `M ${1.9 * r} 0 L ${r * Math.cos(TURN)} ${r * Math.sin(TURN)} A ${r} ${r} 0 1 1 ${r * Math.cos(TURN)} ${-r * Math.sin(TURN)} Z`;

/** Places for `n` small circles in the middle of a node: `[x, y, radius]`, in pixels for a node of size 92. */
function restPlaces(n) {
  if (n <= 1) return [[0, 0, 9]];
  if (n === 2) return [[-8, 0, 7], [8, 0, 7]];
  if (n === 3) return [0, 1, 2].map((i) => [9 * Math.sin((i * 2 * Math.PI) / 3), -9 * Math.cos((i * 2 * Math.PI) / 3), 6.4]);
  const ring = Array.from({ length: n - 1 }, (_, i) => [11.5 * Math.sin((i * 2 * Math.PI) / (n - 1)), -11.5 * Math.cos((i * 2 * Math.PI) / (n - 1)), Math.min(5, 30 / n)]);
  return [[0, 0, Math.min(5, 30 / n)], ...ring];
}

const outline = (geometry, u) => {
  if (geometry !== 'hex') return [[-u / 2, -u / 2], [u / 2, -u / 2], [u / 2, u / 2], [-u / 2, u / 2]].join(' ');
  const r = u / Math.sqrt(3);
  return [30, 90, 150, 210, 270, 330].map((a) => [r * Math.cos((a * Math.PI) / 180), r * Math.sin((a * Math.PI) / 180)].map((v) => v.toFixed(2))).join(' ');
};

/** One node: `counts` are its channels, species by species. `focus`: the node in the middle, with labels. */
function Node({ info, counts, colours, x, y, u, focus, dim, corner, arriving, hovered, onHover, onPick, label }) {
  const { velocitychannels: V, restchannels: R, n_species: S, K, c } = info, s = u / 92, numbers = !info.volume_exclusion, all = [...Array(S).keys()];
  const count = (species, channel) => counts?.[species * K + channel] ?? 0;
  /** The types of cells that sit in a channel; -1 stands for a free one. */
  const present = (channels) => { const list = all.map((species) => ({ species, n: channels.reduce((sum, channel) => sum + count(species, channel), 0) })).filter((item) => item.n); return list.length ? list : dim ? [] : [{ species: -1, n: 0 }]; };
  const cell = ({ species, n }, channel, content, [cx, cy, r]) => html`<g key=${`${channel}.${species}`} transform=${`translate(${cx.toFixed(2)} ${cy.toFixed(2)})`}
      class=${`ch ${n ? 'full' : 'empty'} ${focus && hovered?.channel === channel && hovered?.species === species ? 'on' : ''} ${arriving === channel && n ? 'arriving' : ''}`}
      style=${n ? { '--c': colours[species] } : undefined} onPointerEnter=${focus ? () => onHover({ species, channel }) : undefined}>
      ${focus && html`<circle r=${r * 1.7} class="hit" />`}${content}
      ${n > 0 && (numbers || n > 1) && r > 4 && html`<text class="n" dy=".35em" style=${{ fontSize: `${Math.max(7, r * (n > 99 ? 0.85 : 1.15))}px` }}>${n}</text>`}</g>`;
  const moving = [], resting = [];
  for (let channel = 0; channel < V; channel += 1) {
    const [vx, vy = 0] = c[channel], length = Math.hypot(vx, vy), ex = vx / length, ey = -vy / length, list = present([channel]), size = [0, 9, 7.6, 5.8][list.length] * s || 4.2 * s;
    list.forEach((item, i) => {
      const side = (i - (list.length - 1) / 2) * 2.1 * size, far = 0.29 * u;
      moving.push(cell(item, channel, html`<path d=${drop(size)} transform=${`rotate(${((Math.atan2(ey, ex) * 180) / Math.PI).toFixed(1)})`} />`, [ex * far - ey * side, ey * far + ex * side, size]));
    });
  }
  if (R > 0) {   // each rest channel on its own as long as they fit, otherwise the resting cells of a type together
    const slots = [];
    if (R * S > POOL) for (const item of present(Array.from({ length: R }, (_, i) => V + i))) slots.push({ item, channel: V });
    else for (let channel = V; channel < K; channel += 1) for (const item of present([channel])) slots.push({ item, channel });
    const places = restPlaces(slots.length);
    slots.forEach(({ item, channel }, i) => { const place = places[i].map((value) => value * s); resting.push(cell(item, channel, html`<circle r=${place[2]} />`, place)); });
  }
  return html`<g transform=${`translate(${x.toFixed(2)} ${y.toFixed(2)})`} class=${`node ${focus ? 'focus' : ''} ${dim ? 'dim' : ''} ${corner ? 'corner' : ''} ${counts ? '' : 'outside'}`}
    onClick=${onPick} role=${onPick ? 'button' : undefined} aria-label=${label}>
    <polygon points=${outline(info.geometry, u - (focus ? 0 : 2))} class="cellbody" />${resting}${moving}</g>`;
}

/** The node and the nodes around it, in 1D and 2D. `counts(index)` gives the channels of a node. */
export function NodeDrawing({ info, index, counts, colours, hovered, onHover, onPick, size = 264 }) {
  const { dims, geometry, c } = info, periodic = info.boundary === 'periodic' || info.boundary === 'pbc', flat = dims.length === 1;
  const u = size / 3, height = flat ? u + 8 : geometry === 'hex' ? u * (Math.sqrt(3) + 2 / Math.sqrt(3)) + 4 : size;
  const centre = position(coordinates(index, dims), geometry), around = [];
  const offsets = geometry === 'square' ? [-1, 0, 1].flatMap((dx) => [-1, 0, 1].map((dy) => [dx, dy])).filter(([dx, dy]) => dx || dy) : c;
  for (const [dx, dy = 0] of offsets) {
    const target = nearest([centre[0] + dx, ...(flat ? [] : [centre[1] + dy])], geometry), node = indexOf(target, dims, periodic);
    const back = c.findIndex(([vx, vy = 0]) => Math.hypot(vx + dx, vy + dy) < 0.01);
    around.push({ node, x: dx * u, y: -dy * u, arriving: back, corner: back < 0 });
  }
  return html`<svg class="node-drawing" width=${size} height=${height} viewBox=${`${-size / 2} ${-height / 2} ${size} ${height}`} role="img"
      aria-label="The node and its neighbours" onPointerLeave=${() => onHover(null)}>
    ${around.map(({ node, x, y, arriving, corner }) => html`<${Node} key=${`${x.toFixed(0)},${y.toFixed(0)}`} info=${info} counts=${node === null ? null : counts(node)} colours=${colours}
      x=${x} y=${y} u=${u} dim corner=${corner} arriving=${arriving} onPick=${node === null ? undefined : () => onPick(node)} label=${corner ? 'Look at this node' : 'Look at this neighbour'} />`)}
    <${Node} info=${info} counts=${counts(index)} colours=${colours} x=${0} y=${0} u=${u} focus hovered=${hovered} onHover=${onHover} /></svg>`;
}

/** A small picture of one node alone, for the film strip. */
export function NodeGlyph({ info, counts, colours, size = 64 }) {
  if (info.dims.length > 2) return null;
  const u = info.geometry === 'hex' ? size * 0.86 : size - 2;
  return html`<svg class="node-drawing glyph" width=${size} height=${size} viewBox=${`${-size / 2} ${-size / 2} ${size} ${size}`} aria-hidden="true">
    <${Node} info=${info} counts=${counts} colours=${colours} x=${0} y=${0} u=${u} focus onHover=${() => {}} /></svg>`;
}

/** What a channel holds and what happens next, in a sentence. */
export function channelText({ info, index, counts, names, species, channel }) {
  const { velocitychannels: V, K, restchannels: R, n_species: S } = info, pooled = R * S > POOL && channel >= V, here = counts(index);
  let n = 0;
  if (species >= 0) for (let i = channel; i < (pooled ? K : channel + 1); i += 1) n += here[species * K + i];
  const what = n === 0 ? 'free' : `${n} ${n === 1 ? 'cell' : 'cells'}${S > 1 ? ` of ${names[species]}` : ''}`;
  if (channel >= V) return `${pooled ? 'Rest channels' : `Rest channel${R > 1 ? ` ${channel - V + 1}` : ''}`}: ${what}.${n ? ' Resting cells stay on the node.' : ''}`;
  const direction = directionName(info.c[channel]), target = neighbour(index, channel, info);
  if (!n) return `Channel “${direction}”: ${what}.`;
  return `Channel “${direction}”: ${what}. When the cells move, ${n === 1 ? 'it goes' : 'they go'} one node ${direction}${target === null ? ', where the lattice ends' : ''}.`;
}
