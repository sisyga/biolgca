// Where nodes are and which ones are neighbours, in the numbering of the server (C order of `dims`).
// Pure functions of `info`; no drawing and no signals, so that they can be tested on their own.

const ROW = Math.sqrt(3) / 2;
const mod = (value, n) => ((value % n) + n) % n;

/** Number of nodes of a lattice. */
export const nodeCount = (dims) => dims.reduce((product, n) => product * n, 1);

/** Flat index -> coordinates along every axis. */
export function coordinates(index, dims) {
  const result = new Array(dims.length);
  for (let axis = dims.length - 1; axis >= 0; axis -= 1) { result[axis] = index % dims[axis]; index = Math.floor(index / dims[axis]); }
  return result;
}

/** Coordinates -> flat index, or null outside the lattice. `periodic`: opposite sides are joined. */
export function indexOf(coords, dims, periodic = false) {
  let index = 0;
  for (let axis = 0; axis < dims.length; axis += 1) {
    let value = coords[axis];
    if (value < 0 || value >= dims[axis]) { if (!periodic) return null; value = mod(value, dims[axis]); }
    index = index * dims[axis] + value;
  }
  return index;
}

/** Position of a node in units of the node spacing (y points up). */
export function position(coords, geometry) {
  return geometry === 'hex' ? [coords[0] + 0.5 * (mod(coords[1], 2) === 0), coords[1] * ROW] : [...coords];
}

/** Coordinates of the node nearest to a position (it may lie outside the lattice). */
export function nearest(point, geometry) {
  if (geometry !== 'hex') return point.map((value) => Math.round(value));
  let best = null, least = Infinity;
  const row = Math.round(point[1] / ROW);
  for (const y of [row - 1, row, row + 1]) {
    const shift = 0.5 * (mod(y, 2) === 0), x = Math.round(point[0] - shift);
    const distance = (x + shift - point[0]) ** 2 + (y * ROW - point[1]) ** 2;
    if (distance < least - 1e-9) { least = distance; best = [x, y]; }
  }
  return best;
}

const isPeriodic = (info) => info.boundary === 'periodic' || info.boundary === 'pbc';

/** The node that velocity channel `channel` of `index` points to, or null at an edge that is not periodic. */
export function neighbour(index, channel, info) {
  const from = position(coordinates(index, info.dims), info.geometry);
  const to = nearest(from.map((value, axis) => value + (info.c[channel][axis] ?? 0)), info.geometry);
  return indexOf(to, info.dims, isPeriodic(info));
}

/** The nodes within `radius` (in node spacings) of a node, with their distance. In 3D a ball. */
export function disc(index, radius, info) {
  const { dims, geometry } = info, centre = coordinates(index, dims), at = position(centre, geometry);
  const reach = dims.map((_, axis) => Math.ceil(radius / (geometry === 'hex' && axis === 1 ? ROW : 1)) + (geometry === 'hex' && axis === 0 ? 1 : 0));
  const nodes = [], distances = [], here = [...centre], wrap = isPeriodic(info), seen = new Set();
  const visit = (axis) => {
    if (axis === dims.length) {
      const distance = Math.hypot(...position(here, geometry).map((value, i) => value - at[i]));
      if (distance > radius + 1e-6) return;
      const node = indexOf(here, dims, wrap);
      if (node !== null && !seen.has(node)) { seen.add(node); nodes.push(node); distances.push(distance); }
      return;
    }
    for (let value = centre[axis] - reach[axis]; value <= centre[axis] + reach[axis]; value += 1) { here[axis] = value; visit(axis + 1); }
  };
  visit(0);
  return { nodes, distances };
}

/** The nodes on the straight line between two nodes, both included: strokes have no gaps, however fast the pointer. */
export function line(from, to, info) {
  if (from === null || from === to) return [to];
  const { dims, geometry } = info, a = position(coordinates(from, dims), geometry), b = position(coordinates(to, dims), geometry);
  const steps = Math.max(1, Math.ceil(2 * Math.hypot(...a.map((value, axis) => b[axis] - value)))), result = [];
  for (let step = 0; step <= steps; step += 1) {
    const node = indexOf(nearest(a.map((value, axis) => value + ((b[axis] - value) * step) / steps), geometry), dims);
    if (node !== null && result.at(-1) !== node) result.push(node);
  }
  return result;
}

const KEYS = { ArrowRight: [0, 1], ArrowLeft: [0, -1], ArrowUp: [1, 1], ArrowDown: [1, -1], PageUp: [2, 1], PageDown: [2, -1] };

/** The node that an arrow key leads to, `far` nodes on and at most to the edge; null for other keys. */
export function beside(index, key, dims, far = 1) {
  const [axis, way] = KEYS[key] ?? [];
  if (axis === undefined || axis >= dims.length) return null;
  const coords = coordinates(index, dims);
  coords[axis] = Math.max(0, Math.min(dims[axis] - 1, coords[axis] + way * far));
  return indexOf(coords, dims);
}

const EIGHT = ['right', 'up right', 'up', 'up left', 'left', 'down left', 'down', 'down right'];

/** A velocity channel in words: 'right', 'up left'; in 3D by its axes, e.g. '+x −z'. */
export function directionName(vector) {
  if (vector.length <= 2) return EIGHT[mod(Math.round(Math.atan2(vector[1] ?? 0, vector[0]) / (Math.PI / 4)), 8)];
  return vector.map((value, axis) => (Math.abs(value) < 1e-9 ? '' : `${value > 0 ? '+' : '−'}${'xyz'[axis]}`)).filter(Boolean).join(' ');
}

/** 'x 12, y 30' */
export const nodeName = (index, dims) => coordinates(index, dims).map((value, axis) => `${'xyz'[axis]} ${value}`).join(', ');
