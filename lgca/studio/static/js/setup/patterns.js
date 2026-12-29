// Patterns of fields and traits: their values at a point (the same formulas as lgca/studio/documents.py) and
// a small picture of a field drawn in the browser.
import { html, useRef, useLayoutEffect } from '../lib.js';
import { catalogue } from '../store.js';
import { COLORMAPS, stops, sample } from '../view/colormaps.js';
import { dimsOf, extents, nodeRange, positionOf, radiusUnit } from './model.js';

export const VECTOR_PATTERNS = ['direction', 'radial', 'vortex'];
/** What the catalogue says about a pattern: label, parameters, icon. */
export const patternInfo = (name) => catalogue.value?.patterns?.find((item) => item.value === name) ?? { value: name, label: name, parameters: [] };
export const patternsOf = (kind) => (catalogue.value?.patterns ?? []).filter((item) => item.kind === kind);

/** A pattern with the defaults of the catalogue, keeping what it shares with the one before. */
export function newPattern(name, d, before = {}) {
  const pattern = { $pattern: name };
  for (const parameter of patternInfo(name).parameters) {
    const kept = before[parameter.name];
    pattern[parameter.name] = parameter.type === 'position' ? Array.from({ length: d }, (_, axis) => (Array.isArray(kept) ? kept[axis] ?? 0.5 : parameter.default ?? 0.5)) : kept !== undefined && !Array.isArray(kept) ? kept : parameter.default;
  }
  return pattern;
}

// What the server takes for values that a pattern leaves out (field_lines in lgca/studio/patterns.py).
const LEFT_OUT = {
  constant: { value: 1 }, gradient: { axis: 0, from: 0, to: 1 }, stripes: { axis: 0, period: 0.25, low: 0, high: 1 }, noise: { mean: 1, sd: 0.1 },
  area: { value: 1, base: 0 }, spot: { width: 0.1, height: 1, base: 0 }, direction: { angle: 0, strength: 1 }, radial: { strength: 1 }, vortex: { strength: 1 },
};
/** The pattern of a field with every value it needs: files written by hand may leave some out. */
export function fullPattern(value, d) {
  const left = LEFT_OUT[value?.$pattern];
  if (!left) return value;
  const full = { $pattern: value.$pattern, ...left, ...value };
  if ('axis' in left && !(full.axis >= 0 && full.axis < d)) full.axis = 0;
  if (value.$pattern === 'area') full.size = positionOf(value.size, d, 1);
  return ['spot', 'area', 'radial', 'vortex'].includes(value.$pattern) ? { ...full, center: positionOf(value.center, d, 0.5) } : full;
}

/** A number in [0, 1) that depends only on its arguments: previews do not flicker. */
export function random(i, seed = 0) {
  let h = Math.imul(i + 1, 374761393) ^ Math.imul(seed + 7, 668265263);
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
}
export const gauss = (i, seed) => Math.sqrt(-2 * Math.log(1 - random(i, seed))) * Math.cos(2 * Math.PI * random(i, seed + 91));

/** A difference of positions, on periodic lattices the shorter way around. */
export const way = (difference, space) => (space.boundary === 'periodic' ? difference - Math.round(difference) : difference);

/** Value of a scalar pattern at `point` (fractions of the lattice); `index` tells the nodes apart for noise. */
export function scalarAt(pattern, point, space, index = 0) {
  if (typeof pattern === 'number') return pattern;
  switch (pattern?.$pattern) {
    case 'constant': return pattern.value;
    case 'gradient': return pattern.from + (pattern.to - pattern.from) * (point[pattern.axis] ?? 0);
    case 'spot': {
      const size = extents(space), distance = Math.hypot(...point.map((v, axis) => way(v - (pattern.center?.[axis] ?? 0.5), space) * size[axis])) / radiusUnit(space);
      return pattern.base + pattern.height * Math.exp(-0.5 * (distance / Math.max(pattern.width, 1e-6)) ** 2);
    }
    case 'area': return point.every((v, axis) => { const n = dimsOf(space)[axis], [first, end] = nodeRange(pattern.center[axis] - pattern.size[axis] / 2, pattern.center[axis] + pattern.size[axis] / 2, n); return v * n >= first && v * n < end; }) ? pattern.value : pattern.base;
    case 'stripes': { const phase = (point[pattern.axis] ?? 0) / Math.max(pattern.period, 1e-6); return phase % 1 < 0.5 ? pattern.high : pattern.low; }
    case 'noise': { const v = pattern.mean + pattern.sd * gauss(index, 5); return pattern.mean >= 0 ? Math.max(0, v) : v; }
    default: return NaN;
  }
}

/** Direction and length of a vector pattern at `point`, in the plane (x, y up). */
export function vectorAt(pattern, point, space) {
  const strength = pattern?.strength ?? 1;
  if (pattern?.$pattern === 'direction') { const a = ((pattern.angle ?? 0) * Math.PI) / 180; return [strength * Math.cos(a), strength * Math.sin(a)]; }
  const size = extents(space), away = [0, 1].map((axis) => way((point[axis] ?? 0.5) - (pattern?.center?.[axis] ?? 0.5), space) * (size[axis] ?? 1));
  const length = Math.hypot(...away) || 1, unit = away.map((v) => (strength * v) / length);
  return pattern?.$pattern === 'vortex' ? [-unit[1], unit[0]] : unit;
}

/** Width and height of a drawing of the lattice in CSS pixels, true to its proportions. */
export function fitBox(space, width, height, axes = [0, 1]) {
  const size = extents(space);
  if (size.length === 1) return [width, Math.min(height, 40)];
  const ratio = size[axes[0]] / size[axes[1]], w = Math.min(width, height * ratio);
  return [Math.max(12, Math.round(w)), Math.max(12, Math.round(w / ratio))];
}

/**
 * A small picture of a field: colours for numbers, arrows for vectors. `array`: `{data, shape, min, max}` of
 * the running model, for fields that are not patterns.
 */
export function FieldPreview({ value, space, vector, array, width = 96, height = 64, colormap = 'viridis', label }) {
  const canvas = useRef(null), dims = dimsOf(space), [w, h] = fitBox(space, width, height);
  useLayoutEffect(() => {
    const ratio = Math.min(devicePixelRatio || 1, 2), element = canvas.current, context = element.getContext('2d');
    element.width = w * ratio; element.height = h * ratio;
    context.scale(ratio, ratio);
    if (vector) drawArrows(context, w, h, dims, space, value, array); else drawValues(context, w, h, dims, space, value, array, colormap);
  });
  return html`<canvas class="su-field-preview" ref=${canvas} style=${{ width: `${w}px`, height: `${h}px` }} role="img" aria-label=${label ?? 'Preview of the field'}></canvas>`;
}

function drawValues(context, w, h, dims, space, value, array, colormap) {
  const [nx, ny, nz] = [dims[0], dims[1] ?? 1, dims[2] ?? 1], columns = Math.min(nx, w), rows = ny === 1 ? 1 : Math.min(ny, h);
  const values = new Float32Array(columns * rows);
  let low = Infinity, high = -Infinity;
  for (let r = 0; r < rows; r += 1) for (let c = 0; c < columns; c += 1) {
    const x = Math.floor(((c + 0.5) * nx) / columns), y = Math.floor(((r + 0.5) * ny) / rows), z = Math.floor(nz / 2);
    let v;
    if (array) v = array.data[(x * ny + y) * nz + z];
    else v = scalarAt(value, [(x + 0.5) / nx, (y + 0.5) / ny, 0.5].slice(0, dims.length), space, x * ny + y);
    values[r * columns + c] = v;
    if (v < low) low = v; if (v > high) high = v;
  }
  if (!Number.isFinite(low)) { context.fillStyle = '#0a1116'; context.fillRect(0, 0, w, h); return; }
  // Zero stays dark unless the field has a sign, so that a preview of 1 everywhere is bright and of 0 dark.
  const from = Math.min(0, low), to = Math.max(high, from + 1e-9), colours = stops(COLORMAPS[colormap] ? colormap : 'viridis');
  const image = new ImageData(columns, rows);
  values.forEach((v, i) => { const [r, g, b] = sample(colours, (v - from) / (to - from)); const at = 4 * ((rows - 1 - Math.floor(i / columns)) * columns + (i % columns)); image.data.set([r, g, b, 255], at); });
  const small = Object.assign(document.createElement('canvas'), { width: columns, height: rows });
  small.getContext('2d').putImageData(image, 0, 0);
  context.imageSmoothingEnabled = true;
  context.drawImage(small, 0, 0, w, h);
}

function drawArrows(context, w, h, dims, space, value, array) {
  context.fillStyle = '#0a1116'; context.fillRect(0, 0, w, h);
  const step = 14, columns = Math.max(1, Math.floor(w / step)), rows = dims.length === 1 ? 1 : Math.max(1, Math.floor(h / step)), d = dims.length;
  const found = [];
  for (let r = 0; r < rows; r += 1) for (let c = 0; c < columns; c += 1) {
    const point = [(c + 0.5) / columns, 1 - (r + 0.5) / rows];
    let v;
    if (array) {
      const index = point.slice(0, d).reduce((sum, p, axis) => sum * dims[axis] + Math.min(dims[axis] - 1, Math.floor(p * dims[axis])), 0) * (d === 3 ? dims[2] : 1) + (d === 3 ? Math.floor(dims[2] / 2) : 0);
      v = [array.data[index * d], d > 1 ? array.data[index * d + 1] : 0];
    } else v = vectorAt(value, point, space);
    found.push([((c + 0.5) * w) / columns, ((r + 0.5) * h) / rows, ...v]);
  }
  const longest = Math.max(1e-9, ...found.map(([, , vx, vy]) => Math.hypot(vx, vy)));
  context.strokeStyle = '#ffc845'; context.lineWidth = 1.2; context.lineCap = 'round';
  for (const [x, y, vx, vy] of found) {
    const size = (0.4 * step) / longest, dx = vx * size, dy = -vy * size, length = Math.hypot(dx, dy);
    if (length < 0.8) continue;
    const ux = dx / length, uy = dy / length;
    context.beginPath(); context.moveTo(x - dx, y - dy); context.lineTo(x + dx, y + dy);
    context.moveTo(x + dx - 3 * ux - 2.2 * uy, y + dy - 3 * uy + 2.2 * ux); context.lineTo(x + dx, y + dy); context.lineTo(x + dx - 3 * ux + 2.2 * uy, y + dy - 3 * uy - 2.2 * ux);
    context.stroke();
  }
}
