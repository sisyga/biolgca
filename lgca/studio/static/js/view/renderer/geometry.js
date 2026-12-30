// Where things are: node positions, the node under a point, slots of the channels within a node.
// Pure functions of `info` (docs/development/studio.md). World units are node spacings, y points up;
// node indices are flat, in C order of `dims` (x varies slowest).

import { channelsIn } from './packed.js';

export const DY = Math.sqrt(3) / 2;
export const DIMENSIONS = { lin: 1, square: 2, hex: 2, cubic: 3, moore: 3 };
const mod = (a, n) => ((a % n) + n) % n;
/** Rows with an even number are shifted by half a node on the hexagonal lattice (lgca_hex.py, init_coords). */
export const rowShift = (y) => (mod(y, 2) === 0 ? 0.5 : 0);

/** What the renderer needs to know about the lattice, from `info`. */
export function layoutOf(info) {
  const { geometry, n_species: S, K, velocitychannels: V } = info;
  const d = DIMENSIONS[geometry] ?? info.dims.length, [lx, ly = 1, lz = 1] = info.dims;
  const c = info.c.map(([x = 0, y = 0, z = 0]) => [x, y, z]);
  return { geometry, d, lx, ly, lz, dims: info.dims, N: lx * ly * lz, S, K, V, R: K - V, c, periodic: periodicAxes(info.boundary),
    run: info.run, slots: slotsOf({ d, S, K, V, c }), bounds: boundsOf(geometry, lx, ly, lz) };
}
function periodicAxes(boundary) {
  const one = (b) => /^(periodic|pbc)$/i.test(String(b ?? 'periodic'));
  return Array.isArray(boundary) ? [0, 1, 2].map((i) => one(boundary[i] ?? boundary[0])) : [0, 1, 2].map(() => one(boundary));
}
export const sameLayout = (a, b) => !!a && !!b && a.geometry === b.geometry && a.S === b.S && a.K === b.K && a.V === b.V && a.dims.join() === b.dims.join();
/** Whether a frame belongs to this lattice: a frame and its `info` arrive one after the other when a model is replaced. */
export const frameFits = (layout, frame) => !!layout && !!frame && channelsIn(frame) === layout.N * layout.S * layout.K;

/** The region that the nodes cover: `{x0, x1, y0, y1, z0, z1}`. */
export function boundsOf(geometry, lx, ly = 1, lz = 1) {
  if (geometry === 'hex') return { x0: ly > 1 ? -0.5 : 0, x1: lx, y0: -1 / Math.sqrt(3), y1: (ly - 1) * DY + 1 / Math.sqrt(3), z0: 0, z1: 0 };
  return { x0: -0.5, x1: lx - 0.5, y0: -0.5, y1: ly - 0.5, z0: -0.5, z1: lz - 0.5 };
}

/** Column, row and layer of a node. */
export function nodeIndices({ ly, lz }, index) { const plane = ly * lz; return [Math.floor(index / plane), Math.floor((index % plane) / lz), index % lz]; }
export const nodeIndex = ({ ly, lz }, x, y = 0, z = 0) => (x * ly + y) * lz + z;
/** Centre of a node in world units. */
export function nodePosition(layout, index) {
  const [x, y, z] = nodeIndices(layout, index);
  return layout.geometry === 'hex' ? [x + rowShift(y), y * DY, 0] : [x, y, z];
}
/** The node (flat index) that covers a point of the plane, or null outside the lattice. */
export function nodeAtWorld(layout, wx, wy) {
  const { lx, ly } = layout;
  let x, y;
  if (layout.geometry === 'hex') {
    let best = Infinity;
    const row = Math.round(wy / DY);
    for (let j = row - 1; j <= row + 1; j += 1) {
      const i = Math.round(wx - rowShift(j)), dx = wx - rowShift(j) - i, dy = wy - j * DY, distance = dx * dx + dy * dy;
      if (distance < best - 1e-12) { best = distance; x = i; y = j; }
    }
  } else { x = Math.round(wx); y = Math.round(wy); }
  return x >= 0 && x < lx && y >= 0 && y < ly ? nodeIndex(layout, x, y) : null;
}
/** Corners of the outline of a node around its centre (hexagons stand on a corner). */
export const outline = (geometry) => (geometry === 'hex'
  ? Array.from({ length: 6 }, (_, k) => { const a = Math.PI / 6 + (k * Math.PI) / 3; return [Math.cos(a) / Math.sqrt(3), Math.sin(a) / Math.sqrt(3)]; })
  : [[0.5, 0.5], [-0.5, 0.5], [-0.5, -0.5], [0.5, -0.5]]);

/** Where the channels lie within a node, and the cells of every species within a channel. Velocity channels
 *  lie in their direction, resting ones in the middle, the species side by side. `rings`: x, y, z and radius
 *  per channel; `offsets`: x, y, z and radius of a cell per slot (species * K + channel); node spacings. On 1D
 *  lattices the channels are lanes: right-movers at y = 1, left-movers at -1, the others between them. */
export function slotsOf({ d, S, K, V, c }) {
  const rings = new Float32Array(4 * K), offsets = new Float32Array(4 * S * K), R = K - V;
  const reach = d === 3 ? 0.3 : 0.305, ring = d === 3 && V > 6 ? 0.095 : 0.136, inner = [0.13, 0.073, 0.07, 0.065][R - 1] ?? 0.14 / Math.sqrt(Math.max(1, R));
  for (let k = 0; k < K; k += 1) {
    let x = 0, y = 0, z = 0, r = ring;
    if (k < V) { const size = Math.hypot(...c[k]) || 1; [x, y, z] = c[k].map((v) => (reach * v) / size); if (d === 1) { y = c[k][0]; x = 0; } } else {
      const j = k - V; r = inner;                             // few: a small circle; many: evenly spread like sunflower seeds
      const away = R === 1 ? 0 : R <= 4 ? [0.076, 0.086, 0.1][R - 2] : 0.13 * Math.sqrt((j + 0.5) / R), angle = R <= 4 ? (2 * Math.PI * j) / R + (R === 3 ? Math.PI / 2 : R === 4 ? Math.PI / 4 : 0) : j * 2.399963;
      if (d === 1) y = R > 1 ? 0.7 * ((j + 0.5) / R - 0.5) : 0; else { x = away * Math.cos(angle); y = away * Math.sin(angle); if (d === 3 && R > 1) z = away * Math.cos(j * 1.7) * 0.7; }
    }
    rings.set([x, y, z, r], 4 * k);
    for (let s = 0; s < S; s += 1) {
      const side = S > 1 ? ((s - (S - 1) / 2) * 1.9 * r) / S : 0; let p = [1, 0, 0];     // some direction across the channel
      if (k < V && d > 1) { const [u, v] = c[k], n = Math.hypot(u, v); if (n > 0.1) p = [-v / n, u / n, 0]; }
      if (d === 1) offsets.set([0, y + (S > 1 ? (s - (S - 1) / 2) * 0.3 : 0), 0, 0.3], 4 * (s * K + k));
      else offsets.set([x + side * p[0], y + side * p[1], z, S > 1 ? (0.92 * r) / S : 0.74 * r], 4 * (s * K + k));
    }
  }
  return { rings, offsets };
}

/** The range of columns and rows within a rectangle of the plane, one node wider, within the lattice. */
export function visibleNodes(layout, { x0, x1, y0, y1 }) {
  const { lx, ly, geometry } = layout, h = geometry === 'hex' ? DY : 1;
  const clamp = (v, n) => Math.max(0, Math.min(n, v));
  const i0 = clamp(Math.floor(x0) - 1, lx), i1 = clamp(Math.ceil(x1) + 2, lx), j0 = clamp(Math.floor(y0 / h) - 1, ly), j1 = clamp(Math.ceil(y1 / h) + 2, ly);
  return { i0, i1: Math.max(i0, i1), j0, j1: Math.max(j0, j1) };
}
