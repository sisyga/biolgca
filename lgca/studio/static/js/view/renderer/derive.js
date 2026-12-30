// Numbers per node from the cells per channel. Pure loops over typed arrays that the caller keeps, so that
// nothing is allocated per frame.

/** Cells per node, of one species or (`species` null) of all; returns the largest value. */
export function density(counts, { N, S, K }, species, out) {
  let max = 0;
  const from = species === null ? 0 : species * K, to = species === null ? S * K : from + K, stride = S * K;
  for (let node = 0, base = 0; node < N; node += 1, base += stride) {
    let sum = 0;
    for (let slot = from; slot < to; slot += 1) sum += counts[base + slot];
    out[node] = sum; if (sum > max) max = sum;
  }
  return max;
}

/** How much light from above reaches every node of a 3D lattice, 0 to 255: cells shade what lies below them, and the
 *  light spreads a little on its way, so that dense groups look solid. `cells`: numbers per node. */
export function lightFromAbove(cells, { lx, ly, lz }, out, opacity) {
  const keep = new Float32Array(1024); for (let n = 0; n < 1024; n += 1) keep[n] = Math.exp(-opacity * n);
  const at = (x, y, z) => (x < 0 || y < 0 || x >= lx || y >= ly ? 1 : light[(x * ly + y) * lz + z] * keep[Math.min(1023, cells[(x * ly + y) * lz + z])]), light = new Float32Array(lx * ly * lz);
  for (let z = lz - 1; z >= 0; z -= 1) for (let x = 0; x < lx; x += 1) for (let y = 0; y < ly; y += 1) {
    const i = (x * ly + y) * lz + z;
    light[i] = z === lz - 1 ? 1 : 0.36 * at(x, y, z + 1) + 0.16 * (at(x - 1, y, z + 1) + at(x + 1, y, z + 1) + at(x, y - 1, z + 1) + at(x, y + 1, z + 1));
    out[i] = Math.round(255 * light[i]);
  }
  return out;
}

/** What stands for "cells, but no net movement" in place of 0, so that such a node does not look empty. */
export const STILL = 1e-9;
/** Sum of the velocities of the cells of every node, `width` numbers per node (2 or 4); the largest length. */
export function flux(counts, { N, S, K, V, c, d }, species, out, width = 2) {
  let max = 0;
  const stride = S * K, first = species ?? 0, last = species === null ? S : species + 1;
  const cx = c.map((v) => v[0]), cy = c.map((v) => v[1]), cz = c.map((v) => v[2]);
  for (let node = 0, base = 0, at = 0; node < N; node += 1, base += stride, at += width) {
    let x = 0, y = 0, z = 0, any = 0;
    for (let s = first; s < last; s += 1) for (let i = 0, slot = base + s * K; i < K; i += 1, slot += 1) {
      const n = counts[slot]; any += n;
      if (n && i < V) { x += n * cx[i]; y += n * cy[i]; if (d === 3) z += n * cz[i]; }
    }
    if (any && Math.abs(x) + Math.abs(y) + Math.abs(z) < 1e-6) { x = STILL; y = 0; z = 0; }
    out[at] = x; out[at + 1] = y; if (width === 4) { out[at + 2] = z; }
    const size = x * x + y * y + z * z; if (size > max) max = size;
  }
  return Math.sqrt(max);
}

/** The part of a mean over several nodes that counts as a direction: less is left over from random movement. */
const FAINTEST = 0.03;
/**
 * Net movement in a 3D lattice: 8 numbers for every node with cells, or for every block of `block` nodes along each axis:
 * x, y, z, light (0 to 1), the mean flux and the mean number of cells per node. First come those that move, for arrows, then
 * those that rest or are balanced, for balls. `vector`: 4 numbers per node (`flux`), `cells`: numbers per node, `light`:
 * `lightFromAbove`. `cut`: `{axis, at, side}`: what lies on its `side` is left out; the layer that is cut has its own blocks.
 * `data` is used again if it is large enough. Returns `{data, moving, still, most}`; `most`: the largest flux, also of what is left out.
 */
export function movesInSpace(vector, cells, light, { lx, ly, lz }, block, cut, data = new Float32Array(16384)) {
  const axis = cut?.axis ?? 0; let end = 0, most = 0;
  const [bx, by, bz] = [lx, ly, lz].map((n, k) => {        // where the blocks begin, and the end of the last
    const from = new Set([n]); for (let i = 0; i < n; i += block) from.add(i);
    if (cut && k === axis) from.add(cut.at).add(Math.min(n, cut.at + 1));
    return [...from].sort((p, q) => p - q);
  });
  for (let i = 0; i + 1 < bx.length; i += 1) for (let j = 0; j + 1 < by.length; j += 1) for (let k = 0; k + 1 < bz.length; k += 1) {
    const x0 = bx[i], x1 = bx[i + 1], y0 = by[j], y1 = by[j + 1], z0 = bz[k], z1 = bz[k + 1]; let u = 0, v = 0, w = 0, n = 0, lit = 0, filled = 0;
    for (let x = x0; x < x1; x += 1) for (let y = y0; y < y1; y += 1) for (let z = z0; z < z1; z += 1) {
      const node = (x * ly + y) * lz + z, here = cells[node]; if (!here) continue;
      n += here; filled += 1; lit += light[node]; u += vector[4 * node]; v += vector[4 * node + 1]; w += vector[4 * node + 2];
    }
    if (!n) continue;
    const nodes = (x1 - x0) * (y1 - y0) * (z1 - z0); most = Math.max(most, Math.hypot(u, v, w) / nodes);
    if (cut && ((axis === 0 ? x0 : axis === 1 ? y0 : z0) - cut.at) * cut.side > 0) continue;
    if (end + 8 > data.length) { const larger = new Float32Array(2 * data.length); larger.set(data); data = larger; }
    data[end] = (x0 + x1 - 1) / 2; data[end + 1] = (y0 + y1 - 1) / 2; data[end + 2] = (z0 + z1 - 1) / 2; data[end + 3] = lit / filled / 255;
    data[end + 4] = u / nodes; data[end + 5] = v / nodes; data[end + 6] = w / nodes; data[end + 7] = n / nodes; end += 8;
  }
  const least = block > 1 ? Math.max(1e-6, FAINTEST * most) : 1e-6, one = new Float32Array(8); let moving = 0;
  for (let at = 0; at < end; at += 8) {
    if (Math.hypot(data[at + 4], data[at + 5], data[at + 6]) < least) continue;
    if (at !== moving) { one.set(data.subarray(at, at + 8)); data.copyWithin(at, moving, moving + 8); data.set(one, moving); }
    moving += 8;
  }
  return { data, moving: moving / 8, still: (end - moving) / 8, most };
}

/** The colours of the species, mixed by their number and scaled by the total number: RGBA bytes per node.
 *  `palette`: [r, g, b] (0..255) per species; `floor`: strength of a single cell, 0 to 1. On paper few cells are white, on the dark field black. */
export function speciesColours(counts, { N, S, K }, palette, top, out, paper = false, floor = 0.42) {
  const stride = S * K;
  for (let node = 0, base = 0, at = 0; node < N; node += 1, base += stride, at += 4) {
    let r = 0, g = 0, b = 0, total = 0;
    for (let s = 0; s < S; s += 1) {
      let n = 0;
      for (let slot = base + s * K, end = slot + K; slot < end; slot += 1) n += counts[slot];
      if (n) { const p = palette[s]; r += n * p[0]; g += n * p[1]; b += n * p[2]; total += n; }
    }
    if (total) {
      const strength = Math.min(1, floor + (1 - floor) * (total / top));
      if (paper) { r = 255 - (255 - r / total) * strength; g = 255 - (255 - g / total) * strength; b = 255 - (255 - b / total) * strength; }
      else {  // additive: two species in one node shine brighter than their mean
        const largest = Math.max(r, g, b), scale = (strength / total) * Math.min(1.5, (255 * total) / largest);
        r *= scale; g *= scale; b *= scale;
      }
      out[at] = r > 255 ? 255 : r; out[at + 1] = g > 255 ? 255 : g; out[at + 2] = b > 255 ? 255 : b; out[at + 3] = 255;
    } else { out[at] = out[at + 1] = out[at + 2] = out[at + 3] = 0; }
  }
}

/** The occupied channels as pairs (flat index of the channel, number of cells); `out` is a Uint32Array with
 *  room for all. Returns the number of pairs. Species without `shown` are left out. */
export function occupied(counts, { S, K }, out, species = null) {
  let n = 0;
  if (species === null || S === 1) { for (let i = 0, end = counts.length; i < end; i += 1) if (counts[i]) { out[n] = i; out[n + 1] = counts[i]; n += 2; } }
  else for (let base = species * K, stride = S * K; base < counts.length; base += stride) for (let i = base; i < base + K; i += 1) if (counts[i]) { out[n] = i; out[n + 1] = counts[i]; n += 2; }
  return n / 2;
}

/** Smallest and largest finite value. */
export function extent(values, count = values.length) {
  let low = Infinity, high = -Infinity;
  for (let i = 0; i < count; i += 1) { const v = values[i]; if (v < low) low = v; if (v > high && v < Infinity) high = v; }
  return low <= high ? [low, high] : [0, 1];
}

/** The next number of 1, 1.5, 2, 3, 4, 5, 6, 8 x 10^n that is not smaller. */
export function niceCeil(value) {
  if (!(value > 0)) return 0;
  const power = 10 ** Math.floor(Math.log10(value));
  for (const step of [1, 1.5, 2, 3, 4, 5, 6, 8, 10]) if (value <= step * power * (1 + 1e-6)) return Number((step * power).toPrecision(3));
  return 10 * power;
}

/** The range of a colour scale that follows the values without flicker: it grows at once and shrinks
 *  only when the values have stayed clearly smaller for `patience` frames in a row. */
export class AutoRange {
  constructor({ whole = false, symmetric = false, patience = 24 } = {}) { Object.assign(this, { whole, symmetric, patience }); this.clear(); }
  clear() { this.low = 0; this.high = 0; this.calm = 0; }
  target(low, high) {
    if (this.symmetric) { const top = niceCeil(Math.max(Math.abs(low), Math.abs(high))) || 1; return [-top, top]; }
    if (this.whole) return [0, Math.max(1, high <= 12 ? Math.ceil(high) : niceCeil(high))];
    if (low >= 0 && low <= 0.5 * high) return [0, niceCeil(high) || 1];
    const span = high - low, size = Math.max(Math.abs(low), Math.abs(high));
    if (span < 1e-6 * size || span === 0) return low >= 0 ? [0, niceCeil(high) || 1] : [low - size, high + size];
    const unit = niceCeil(span) / 10;    // values far from zero: round outwards
    return [Number((Math.floor(low / unit) * unit).toPrecision(6)), Number((Math.ceil(high / unit) * unit).toPrecision(6))];
  }
  /** Returns true if the range changed. */
  update(low, high) {
    const [a, b] = this.target(low, high);
    if (this.low === this.high) { this.low = a; this.high = b; return true; }
    if (a < this.low || b > this.high) { this.low = Math.min(a, this.low); this.high = Math.max(b, this.high); this.calm = 0; return true; }
    if ((b - a) < 0.72 * (this.high - this.low)) {
      this.calm += 1;
      if (this.calm >= this.patience) { this.low = a; this.high = b; this.calm = 0; return true; }
    } else this.calm = 0;
    return false;
  }
}
