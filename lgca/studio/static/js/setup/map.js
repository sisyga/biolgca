// The map of the starting cells: the lattice with an example of the cells that a start gives, and the
// regions on top, which are moved and resized with the mouse or the arrow keys.
import { html, useRef, useState, useLayoutEffect, useEffect } from '../lib.js';
import { dimsOf, nodesOf, extents, radiusUnit, cellLimit, capacityOf } from './model.js';
import { random, gauss, way } from './patterns.js';
import { useThrottle } from './controls.js';

const clamp = (value, low, high) => Math.max(low, Math.min(high, value));
const tidy = (value) => Number(value.toFixed(5));
/** Two axes of the lattice as they are drawn: `[horizontal, vertical]`. */
export const PLANES = [{ value: 0, label: 'From above (x, y)', axes: [0, 1] }, { value: 1, label: 'From the front (x, z)', axes: [0, 2] }, { value: 2, label: 'From the side (y, z)', axes: [1, 2] }];

/** The box of a region on an axis, as fractions of the lattice. */
export function boxOf(region, space) {
  const size = extents(space);
  if (region.shape === 'disc') { const r = Math.max(region.radius * radiusUnit(space), 0.5); return size.map((n, axis) => [region.center[axis] - r / n, region.center[axis] + r / n]); }
  if (region.shape === 'rectangle') return size.map((_, axis) => [region.from[axis], region.to[axis]]);
  return size.map(() => [0, 1]);
}

/** Moves a region by whole nodes; `by` is in nodes, one number per axis. */
export function moveRegion(region, by, space) {
  const dims = dimsOf(space);
  if (region.shape === 'disc') return { ...region, center: region.center.map((v, axis) => (by[axis] ? tidy(clamp((Math.round(v * dims[axis] - 0.5 + by[axis]) + 0.5) / dims[axis], 0.5 / dims[axis], 1 - 0.5 / dims[axis])) : v)) };
  if (region.shape !== 'rectangle') return region;
  const shift = by.map((step, axis) => clamp(Math.round(step) / dims[axis], -region.from[axis], 1 - region.to[axis]));
  return { ...region, from: region.from.map((v, axis) => tidy(v + shift[axis])), to: region.to.map((v, axis) => tidy(v + shift[axis])) };
}
const resizeDisc = (region, nodes, space) => ({ ...region, radius: tidy(clamp(Math.round(nodes * 2) / 2, 0.5, Math.max(...extents(space))) / radiusUnit(space)) });
function resizeBox(region, edges, point, space) {
  const dims = dimsOf(space), from = [...region.from], to = [...region.to];
  for (const [axis, side] of edges) {
    const at = Math.round(clamp(point[axis], 0, 1) * dims[axis]) / dims[axis], least = 1 / dims[axis];
    if (side < 0) from[axis] = tidy(Math.min(at, to[axis] - least)); else to[axis] = tidy(Math.max(at, from[axis] + least));
  }
  return { ...region, from, to };
}

/** A number of cells with the given mean, the same for the same node: binomial over the channels, or Poisson. */
function cellsAt(mean, channels, node, species) {
  if (mean > 24) return Math.max(0, Math.round(mean + Math.sqrt(mean * Math.max(0, 1 - mean / channels)) * gauss(node, species)));
  const p = Math.min(1, mean / channels), u = random(node, species);
  if (p === 1) return channels;
  let n = 0, chance = channels === Infinity ? Math.exp(-mean) : (1 - p) ** channels, sum = chance;
  while (u > sum && n < 99) { n += 1; chance *= channels === Infinity ? mean / n : ((channels - n + 1) / n) * (p / (1 - p)); sum += chance; }
  return n;
}

/** Cells as they could lie at the start: an example that stays the same while regions move. */
function drawCells(context, width, height, model, regions, species, axes) {
  const { space } = model, dims = dimsOf(space), d = dims.length, size = extents(space);
  const [a, b] = d === 1 ? [0, null] : axes, depth = d === 3 ? 3 - axes[0] - axes[1] : null;
  const columns = Math.min(dims[a], Math.floor(width / 1.5)), rows = b === null ? 1 : Math.min(dims[b], Math.floor(height / 1.5));
  const whole = columns === dims[a] && rows === (b === null ? 1 : dims[b]), hex = space.geometry === 'hex' && whole && d === 2;
  const cw = width / (columns + (hex ? 0.5 : 0)), ch = height / rows, unit = radiusUnit(space);
  const scale = model.state.volume_exclusion ? cellLimit(model) : Math.max(capacityOf(model), ...regions.map((region) => region.density ?? 1));
  const colours = species.map((item) => item.color), amounts = new Float32Array(species.length), sure = new Float32Array(species.length);
  const single = Math.min(cw, ch) >= 4;
  context.globalCompositeOperation = 'lighter';
  for (let c = 0; c < columns; c += 1) for (let r = 0; r < rows; r += 1) {
    const point = Array(d).fill(0.5);
    point[a] = (c + 0.5) / columns; if (b !== null) point[b] = (r + 0.5) / rows;
    amounts.fill(0); sure.fill(0);
    for (const region of regions) {
      let part = 0;
      if (region.shape === 'everywhere') part = 1;
      else if (region.shape === 'rectangle') part = [a, b].every((axis) => axis === null || (point[axis] >= region.from[axis] && point[axis] < region.to[axis])) ? (depth === null ? 1 : region.to[depth] - region.from[depth]) : 0;
      else {
        const radius = Math.max(region.radius * unit, 0.5), flat = [a, b].reduce((sum, axis) => (axis === null ? sum : sum + (way(point[axis] - region.center[axis], space) * size[axis]) ** 2), 0);
        if (flat <= radius * radius) part = depth === null ? 1 : Math.min(1, (2 * Math.sqrt(radius * radius - flat)) / size[depth] + 0.15);
      }
      if (part === 1 && region.density === cellLimit(model, region.channels)) sure[region.species ?? 0] += region.density;  // full channels
      else if (part) amounts[region.species ?? 0] += region.density * (depth === null ? 1 : Math.sqrt(part));
    }
    for (let s = 0; s < amounts.length; s += 1) {
      const mean = amounts[s], left = model.state.volume_exclusion ? scale - sure[s] : Infinity;
      const n = Math.min(sure[s], scale) + (mean && left > 0 ? cellsAt(mean, left, c * rows + r, s) : 0);
      if (!n) continue;
      context.fillStyle = colours[s] ?? '#fff';
      context.globalAlpha = clamp(0.45 + (0.55 * n) / Math.max(scale, 1), 0, 1);
      const x = (c + 0.5 + (hex && r % 2 === 0 ? 0.5 : 0)) * cw, y = height - (r + 0.5) * ch;
      if (single) { context.beginPath(); context.arc(x, y, Math.min(cw, ch) * 0.42, 0, 7); context.fill(); } else context.fillRect(x - cw / 2, b === null ? 0 : y - ch / 2, cw + 0.2, ch + 0.2);
    }
  }
  context.globalCompositeOperation = 'source-over'; context.globalAlpha = 1;
}

/**
 * `regions` with the one at `selected` on top; `onSelect(index)`, `onChange(regions, done)`: while dragging at
 * most every 300 ms (lattices up to 20 000 nodes), and with `done` when the mouse is let go.
 */
export function StartMap({ model, regions, species, selected, onSelect, onChange, onRemove, plane = 0 }) {
  const { space } = model, dims = dimsOf(space), d = dims.length, size = extents(space), axes = d === 1 ? [0, null] : PLANES[plane].axes;
  const root = useRef(null), canvas = useRef(null), [room, setRoom] = useState(0), [draft, setDraft] = useState(null), drag = useRef(null);
  const later = useThrottle(300), shown = draft ?? regions, live = nodesOf(space) <= 20000;
  useLayoutEffect(() => {
    const watch = new ResizeObserver(([entry]) => setRoom(Math.floor(entry.contentRect.width)));
    watch.observe(root.current);
    return () => watch.disconnect();
  }, []);
  const ratio = d === 1 ? 0 : size[axes[1]] / size[axes[0]];
  const width = d === 1 ? room : Math.floor(Math.min(room, 264 / ratio)), height = d === 1 ? 44 : Math.round(width * ratio);
  useLayoutEffect(() => {
    if (!width) return;
    const pixels = Math.min(devicePixelRatio || 1, 2), element = canvas.current, context = element.getContext('2d');
    element.width = width * pixels; element.height = height * pixels; context.scale(pixels, pixels);
    drawCells(context, width, height, model, shown, species, axes);
  }, [width, height, shown, model, species, plane]);

  const place = (event) => {  // the mouse as fractions of the lattice
    const box = canvas.current.getBoundingClientRect(), point = Array(d).fill(0.5);
    point[axes[0]] = (event.clientX - box.left) / box.width;
    if (axes[1] !== null) point[axes[1]] = 1 - (event.clientY - box.top) / box.height;
    return point;
  };
  const begin = (event, index, work) => {
    if (event.button !== 0) return;
    event.preventDefault(); event.stopPropagation();
    event.currentTarget.closest('[tabindex]')?.focus({ preventScroll: true });
    onSelect(index);
    drag.current = { index, work, start: place(event), region: regions[index], pointer: event.pointerId };
    root.current.setPointerCapture(event.pointerId);
  };
  const move = (event) => {
    const state = drag.current;
    if (!state) return;
    const next = regions.map((region, index) => (index === state.index ? state.work(state.region, place(event), state.start) : region));
    if (JSON.stringify(next[state.index]) === JSON.stringify((draft ?? regions)[state.index])) return;
    state.moved = next; setDraft(next);
    if (live) later(() => onChange(next, false));
  };
  const end = () => {
    const state = drag.current;
    if (!state) return;
    drag.current = null; later.drop(); setDraft(null);
    if (state.moved) onChange(state.moved, true);
  };
  useEffect(() => {
    if (!draft) return undefined;
    const cancel = (event) => { if (event.key !== 'Escape' || !drag.current) return; event.stopPropagation(); event.preventDefault(); const { index, region } = drag.current; drag.current = null; later.drop(); setDraft(null); onChange(regions.map((item, i) => (i === index ? region : item)), true); };
    addEventListener('keydown', cancel, true);
    return () => removeEventListener('keydown', cancel, true);
  }, [draft]);

  const moving = (region, point, start) => moveRegion(region, point.map((v, axis) => Math.round((v - start[axis]) * dims[axis])), space);
  const sizing = (region, point) => resizeDisc(region, Math.hypot(...axes.map((axis) => (axis === null ? 0 : (point[axis] - region.center[axis]) * size[axis]))), space);
  const onKey = (event, index) => {
    const arrow = { ArrowLeft: [0, -1], ArrowRight: [0, 1], ArrowDown: [1, -1], ArrowUp: [1, 1] }[event.key], region = regions[index];
    const put = (next) => { event.preventDefault(); event.stopPropagation(); onChange(regions.map((item, i) => (i === index ? next : item)), false); };
    if (arrow && axes[arrow[0]] !== null) { const by = Array(d).fill(0); by[axes[arrow[0]]] = arrow[1] * (event.shiftKey ? 5 : 1); put(moveRegion(region, by, space)); }
    else if ((event.key === '+' || event.key === '-') && region.shape === 'disc') put(resizeDisc(region, region.radius * radiusUnit(space) + (event.key === '+' ? 1 : -1), space));
    else if (event.key === 'Delete' || event.key === 'Backspace') { event.preventDefault(); event.stopPropagation(); onRemove(index); }
    else if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); onSelect(index); }
  };
  const order = shown.map((_, index) => index).filter((index) => index !== selected && shown[index].shape !== 'everywhere');
  if (shown[selected] && shown[selected].shape !== 'everywhere') order.push(selected);
  const names = { disc: d === 3 ? 'Ball' : d === 1 ? 'Stretch' : 'Disc', rectangle: d === 3 ? 'Box' : d === 1 ? 'Stretch' : 'Rectangle' };
  return html`<div class="su-start-map" ref=${root} onPointerMove=${move} onPointerUp=${end} onPointerCancel=${end}>
    <div class="su-map-field" style=${{ width: `${width}px`, height: `${height}px` }}><canvas ref=${canvas} aria-hidden="true"></canvas>
      ${width > 0 && html`<svg width=${width} height=${height} viewBox=${`0 0 ${width} ${height}`}>
        ${order.map((index) => {
          const region = shown[index], active = index === selected, color = species[region.species ?? 0]?.color, box = boxOf(region, space);
          const x = box[axes[0]][0] * width, w = (box[axes[0]][1] - box[axes[0]][0]) * width, y = axes[1] === null ? 1 : (1 - box[axes[1]][1]) * height, h = axes[1] === null ? height - 2 : (box[axes[1]][1] - box[axes[1]][0]) * height;
          const round = region.shape === 'disc' && d > 1, grab = (event) => begin(event, index, moving);
          const shape = (cls, more, out = 0) => (round ? html`<ellipse class=${cls} cx=${x + w / 2} cy=${y + h / 2} rx=${w / 2 + out} ry=${h / 2 + out} ...${more} />` : html`<rect class=${cls} x=${x - out} y=${y} width=${w + 2 * out} height=${h} ...${more} />`);
          // edges are caught mostly from outside, so that a small region can still be taken in the middle and moved
          const inward = (length) => Math.min(4, length / 4);
          const clear = (length) => Math.max(0, 9 - length / 2);  // the handles of a small region stand beside it
          const edges = region.shape === 'rectangle' ? [[-1, 0], [1, 0], ...(d > 1 ? [[0, -1], [0, 1], [-1, -1], [1, -1], [-1, 1], [1, 1]] : [])] : [];
          return html`<g key=${index} class=${`su-region ${active ? 'active' : ''}`} style=${{ '--region': color }} tabindex="0" role="button" aria-label=${`${names[region.shape]} of ${species[region.species ?? 0]?.name}. Arrow keys move it, Delete removes it.`}
              onKeyDown=${(event) => onKey(event, index)} onFocus=${() => { if (!active) onSelect(index); }}>
            ${shape('su-body', { onPointerDown: grab })}
            ${region.shape === 'disc' && shape('su-rim', { onPointerDown: (event) => begin(event, index, sizing) }, 4.5 - inward(w))}
            ${edges.map(([sx, sy]) => { const work = (item, point) => resizeBox(item, [[axes[0], sx], [axes[1], sy]].filter(([axis, side]) => axis !== null && side), point, space), inX = inward(w), inY = inward(h);
              return html`<rect class="su-edge" style=${{ cursor: sx && sy ? (sx * sy > 0 ? 'nesw-resize' : 'nwse-resize') : sx ? 'ew-resize' : 'ns-resize' }} x=${sx < 0 ? x - 7 : sx > 0 ? x + w - inX : x + inX} y=${sy > 0 ? y - 7 : sy < 0 ? y + h - inY : y + inY}
                width=${sx ? 7 + inX : Math.max(0, w - 2 * inX)} height=${sy ? 7 + inY : Math.max(0, h - 2 * inY)} onPointerDown=${(event) => begin(event, index, work)} />`; })}
            ${active && (region.shape === 'disc' ? (d > 1 ? [[1, 0], [0, 1], [-1, 0], [0, -1]] : [[1, 0], [-1, 0]]) : d > 1 ? [[-1, -1], [1, -1], [-1, 1], [1, 1]] : [[-1, 0], [1, 0]]).map(([sx, sy]) => html`<circle class="su-handle" cx=${x + w / 2 + sx * (w / 2 + clear(w))} cy=${y + h / 2 - sy * (h / 2 + (d > 1 ? clear(h) : 0))} r="3.2" />`)}
          </g>`;
        })}</svg>`}</div></div>`;
}
