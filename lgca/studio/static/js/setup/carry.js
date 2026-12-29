// What becomes of the starting cells and fields when the lattice changes: a seed in the middle stays a seed (and
// does not become a rod or a wall in 3D), a front stays a front, and the nodes stay as full as they were.
import { capacityOf, channelCount, dimsOf, extents, familyOf, GEOMETRIES, nodeRange, nodesOf, radiusUnit, restOf } from './model.js';

const round = (value) => Number(value.toPrecision(10));
const sum = (a, b) => a.reduce((total, v, axis) => total + v * (b[axis] ?? 0), 0);

// The directions of the velocity channels, as in the classes of the lattices.
const DIRECTIONS = {
  lin: [[1], [-1]],
  square: [[1, 0], [0, 1], [-1, 0], [0, -1]],
  hex: Array.from({ length: 6 }, (_, i) => [Math.cos((i * Math.PI) / 3), Math.sin((i * Math.PI) / 3)]),
  cubic: [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]],
  moore: [-1, 0, 1].flatMap((x) => [-1, 0, 1].flatMap((y) => [-1, 0, 1].map((z) => [x, y, z]))).filter((c) => c.some(Boolean)).map((c) => c.map((v) => v / Math.hypot(...c))),
};

/** The channel of the new lattice that points most nearly the same way; rest channels stay rest channels. */
function channelFor(channel, old, model) {
  const before = GEOMETRIES[old.space.geometry].v, now = GEOMETRIES[model.space.geometry].v, rest = restOf(model.state);
  if (channel >= before) return rest ? now + Math.min(channel - before, rest - 1) : 0;
  if (old.space.geometry === model.space.geometry) return channel;
  const way = DIRECTIONS[old.space.geometry][channel], fits = DIRECTIONS[model.space.geometry].map((other) => sum(way, other));
  return fits.findIndex((fit) => fit > Math.max(...fits) - 1e-9);
}

/** How much more a node holds than on the old lattice: starts are as crowded as before, seen by the rules. */
export function moreRoom(old, model, before = 'all', now = before) {
  if (familyOf(old.state) !== familyOf(model.state) || old.space.geometry === model.space.geometry) return 1;
  if (!model.state.volume_exclusion) return capacityOf(model) / capacityOf(old);
  return (channelCount(model, now) || 1) / (channelCount(old, before) || 1);
}
/** A density times that ratio; `nodes`, if the cells are all over the lattice: a sparse start keeps some 20 cells. */
export function scaled(density, ratio, most, nodes = Infinity) {
  if (ratio === 1) return Math.min(density, most);
  return Math.min(Number(Math.max(density * ratio, Math.min(density, 20 / nodes)).toPrecision(3)), most);
}

const oneNode = (region, dims) => region.from.every((low, axis) => { const [first, end] = nodeRange(low, region.to[axis], dims[axis]); return end - first === 1; });

/**
 * A box `{from, to}` on another lattice. A stretch keeps its share of an axis, but at least its size in nodes up to
 * a part of the axis: small seeds and thin layers do not vanish on the short axes of 3D lattices. Along a new
 * axis, a box away from all edges is as long as it was before, and any other goes from edge to edge.
 */
export function carryBox({ from, to, counted = false }, before, now) {
  const d = now.length, ranges = before.map((n, axis) => nodeRange(from[axis], to[axis], n));
  const full = (axis) => ranges[axis][0] === 0 && ranges[axis][1] === before[axis];
  const single = ranges.every(([first, end]) => end - first === 1), axes = before.map((_, axis) => axis);
  const seed = (counted && single) || (d !== before.length && axes.every((axis) => ranges[axis][0] > 0 && ranges[axis][1] < before[axis]));
  const low = [], high = [];
  // An area that only a lost axis bounds is turned: half of the lattice stays half of the lattice.
  const lost = axes.slice(d).find((axis) => !full(axis)), turned = lost !== undefined && axes.slice(0, d).every(full);
  const length = Math.round(ranges.reduce((product, [first, end]) => product * (end - first), 1) ** (1 / before.length));
  for (let axis = 0; axis < d; axis += 1) {
    const source = turned && axis === 0 ? lost : axis, n = now[axis];
    if (source >= before.length) {
      const nodes = seed ? Math.max(1, Math.min(length, Math.round(0.4 * n))) : n, first = Math.floor((n - nodes + 1) / 2);
      low.push(first / n); high.push((first + nodes) / n);
      continue;
    }
    const m = before[source], [first, end] = ranges[source], nodes = end - first;
    if (n === m || (nodes > 1 && d === before.length)) { low.push(from[source]); high.push(to[source]); continue; }
    const least = Math.min(nodes, Math.round((seed ? 0.4 : 0.1) * n)), size = nodes === 1 ? 1 : Math.max(1, least, Math.round((nodes * n) / m));
    const start = first === 0 ? 0 : end === m ? n - size : Math.min(n - size, Math.max(0, size === 1 ? Math.floor(((first + 0.5) * n) / m) : Math.round(((first + end) * n) / (2 * m) - size / 2)));
    low.push(start / n); high.push((start + size) / n);
  }
  return { from: low.map(round), to: high.map(round) };
}

/** The regions of the start of `old` on the lattice of `model`. */
export function carryRegions(regions, old, model) {
  const before = dimsOf(old.space), now = dimsOf(model.space), d = now.length;
  return regions.map((region) => {
    const next = { ...region }, { channels } = region;
    if (Array.isArray(channels)) next.channels = [...new Set(channels.map((channel) => channelFor(channel, old, model)))].sort((a, b) => a - b);
    else if (channels === 'rest' && !restOf(model.state)) next.channels = 'all';
    const most = model.state.volume_exclusion ? channelCount(model, next.channels) : Infinity;
    next.density = scaled(region.density, moreRoom(old, model, channels, next.channels), most, region.shape === 'everywhere' ? nodesOf(model.space) : Infinity);
    if (region.exact && next.density) next.density = Math.max(1, Math.round(next.density));
    if (region.shape === 'rectangle') Object.assign(next, carryBox({ ...region, counted: region.exact && oneNode(region, before) }, before, now));
    if (region.shape !== 'disc') return next;
    next.center = now.map((_, axis) => region.center[axis] ?? 0.5);
    const nodes = region.radius * radiusUnit(old.space), unit = radiusUnit(model.space);
    if (nodes < 0.51) {  // one node stays one node
      next.center = next.center.map((v, axis) => Number(((Math.min(now[axis] - 1, Math.floor(v * now[axis])) + 0.5) / now[axis]).toFixed(5)));
      next.radius = Number((0.5 / unit).toFixed(5));
    } else if (d !== before.length) next.radius = Number(Math.max(region.radius, Math.min(nodes / unit, 0.2)).toFixed(5));
    return next;
  });
}

/** A field on the lattice of `model`, or null if its values were given node by node and nothing is like them. */
export function carryField(value, old, model) {
  const before = dimsOf(old.space), now = dimsOf(model.space), d = now.length;
  if (value?.$array) {
    if (value.shape.slice(0, before.length).join() === now.join() && before.length === d) return value;
    return value.like ? carryField(value.like, old, model) : null;
  }
  if (!value?.$pattern) return value;
  const next = { ...value };
  if (value.$pattern === 'area') {
    const center = before.map((_, axis) => value.center?.[axis] ?? 0.5), size = before.map((_, axis) => value.size?.[axis] ?? 1);
    const box = carryBox({ from: center.map((v, axis) => v - size[axis] / 2), to: center.map((v, axis) => v + size[axis] / 2) }, before, now);
    next.center = box.from.map((v, axis) => round((v + box.to[axis]) / 2)); next.size = box.from.map((v, axis) => round(box.to[axis] - v));
  } else if (value.center) next.center = now.map((_, axis) => value.center[axis] ?? 0.5);
  if (value.axis >= d) next.axis = 0;
  return next;
}

/** The number of cells that the regions place, if chance has no part in it, else null. */
export function exactCells(regions, model) {
  const dims = dimsOf(model.space);
  let cells = 0;
  for (const region of regions) {
    const full = model.state.volume_exclusion && region.density === channelCount(model, region.channels);
    if (!region.exact && !full) return null;
    if (region.shape === 'disc' && region.radius * radiusUnit(model.space) >= 0.51) return null;
    const nodes = region.shape === 'disc' ? 1 : region.shape === 'everywhere' ? dims.reduce((a, b) => a * b, 1)
      : dims.reduce((product, n, axis) => { const [first, end] = nodeRange(region.from[axis], region.to[axis], n); return product * (end - first); }, 1);
    cells += nodes * region.density;
  }
  return cells;
}

/**
 * The size for another geometry, `standard` unless the model asks for more room along one axis: strips stay strips,
 * and a line with cells at its end becomes one, so that a front has a way to go.
 */
export function carryDims(geometry, old, regions, standard) {
  const before = dimsOf(old.space), { d, max } = GEOMETRIES[geometry];
  if (d === before.length) return before;
  const short = before.slice(1), widest = Math.max(1, ...short);
  const front = before.length === 1 && regions?.length > 0 && regions.every((region) => {
    if (region.shape !== 'rectangle') return false;
    const [first, end] = nodeRange(region.from[0], region.to[0], before[0]);
    return (first === 0) !== (end === before[0]) && end - first <= 0.2 * before[0];
  });
  if (d === 1) return before[0] >= 3 * widest ? [before[0]] : standard;
  if (!front && !(before.length > 1 && before[0] >= 3 * widest)) return standard;
  const width = Math.min(front ? 10 : Math.min(...short), Math.min(...standard));
  const room = Math.floor(standard.reduce((a, b) => a * b, 1) / width ** (d - 1));   // as many nodes as usual
  return [Math.min(before[0], max, Math.max(room, 2 * width)), ...Array(d - 1).fill(width)];
}
