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
