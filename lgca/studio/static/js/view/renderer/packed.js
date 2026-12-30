// Numbers per node of a frame. The graphics card sends the cells as one number per node, `bits`, with a bit for every
// channel (docs/development/studio.md): what a node shows is then looked up in a table with an entry for every such number,
// which derive.js fills. All other frames go to derive.js as they are.
import * as derive from './derive.js';

const LARGEST = 65536;       // numbers of 32 bits have no table

/** The channels of every node one by one, as in other frames. */
function unpacked(bits, size) {
  const counts = new Uint8Array(bits.length * size);
  for (let node = 0, at = 0; node < bits.length; node += 1, at += size) for (let v = bits[node], slot = at; v; v >>>= 1, slot += 1) counts[slot] = v & 1;
  return counts;
}
/** Adds `counts` to a frame that has `bits` and `channels`: [species, channels]; made when somebody asks. */
export function withCounts(frame) {
  let counts = null;
  return Object.defineProperty(frame, 'counts', { enumerable: false, configurable: true, get() { return (counts ??= unpacked(this.bits, this.channels[0] * this.channels[1])); } });
}
/** How many channels a frame has, over all nodes. */
export const channelsIn = (frame) => (frame.bits ? frame.bits.length * frame.channels[0] * frame.channels[1] : frame.counts?.length ?? 0);
/** The channels of one node. */
export const channelsAt = (frame, node, size) => (frame.bits ? unpacked(frame.bits.subarray(node, node + 1), size) : frame.counts.subarray(node * size, (node + 1) * size));

const tables = new WeakMap();
/** A table for this lattice, filled once by `fill(counts of all numbers, layout)`; the last few of a kind are kept. */
function table(layout, frame, key, fill) {
  if (!tables.has(layout)) tables.set(layout, new Map());
  const own = tables.get(layout), size = frame.bits instanceof Uint8Array ? 256 : LARGEST;
  if (!own.has(key)) {
    if (!own.has('')) { const all = new Uint16Array(size); for (let i = 0; i < size; i += 1) all[i] = i; own.set('', unpacked(all, layout.S * layout.K)); }
    if (own.size > 24) own.delete([...own.keys()][1]);
    own.set(key, fill(own.get('').subarray(0, size * layout.S * layout.K), { ...layout, N: size }, size));
  }
  return own.get(key);
}
const tabled = (frame) => !!frame.bits && frame.bits.BYTES_PER_ELEMENT < 4;

export function density(frame, layout, species, out) {
  if (!tabled(frame)) return derive.density(frame.counts, layout, species, out);
  const { bits } = frame, cells = table(layout, frame, `density:${species}`, (all, one, size) => { const values = new Uint8Array(size); derive.density(all, one, species, values); return values; });
  let max = 0; for (let i = 0; i < bits.length; i += 1) { const n = cells[bits[i]]; out[i] = n; if (n > max) max = n; } return max;
}

export function flux(frame, layout, species, out, width = 2) {
  if (!tabled(frame)) return derive.flux(frame.counts, layout, species, out, width);
  const { bits } = frame, { ways, sizes } = table(layout, frame, `flux:${species}:${width}`, (all, one, size) => {
    const values = new Float32Array(width * size); derive.flux(all, one, species, values, width);
    return { ways: values, sizes: Float32Array.from({ length: size }, (_, i) => Math.hypot(...values.subarray(width * i, width * i + Math.min(width, 3)))) };
  });
  let max = 0;
  for (let i = 0, at = 0; i < bits.length; i += 1, at += width) {
    const v = bits[i], from = v * width; out[at] = ways[from]; out[at + 1] = ways[from + 1]; if (width === 4) out[at + 2] = ways[from + 2];
    if (sizes[v] > max) max = sizes[v];
  }
  return max;
}

export function speciesColours(frame, layout, palette, top, out, paper, floor) {
  if (!tabled(frame)) return derive.speciesColours(frame.counts, layout, palette, top, out, paper, floor);
  const { bits } = frame, whole = new Uint32Array(out.buffer, out.byteOffset, bits.length);
  const colours = table(layout, frame, `colours:${palette}:${top}:${paper}:${floor}`, (all, one, size) => { const values = new Uint8Array(4 * size); derive.speciesColours(all, one, palette, top, values, paper, floor); return new Uint32Array(values.buffer); });
  for (let i = 0; i < bits.length; i += 1) whole[i] = colours[bits[i]];
  return undefined;
}

export function occupied(frame, layout, out, species = null) {
  if (!frame.bits) return derive.occupied(frame.counts, layout, out, species);
  const { bits } = frame, { S, K } = layout, size = S * K, shown = species === null ? 0xffffffff : ((K < 32 ? 2 ** K - 1 : 0xffffffff) << (species * K)) >>> 0; let n = 0;
  for (let node = 0, at = 0; node < bits.length; node += 1, at += size) for (let v = (bits[node] & shown) >>> 0; v; v = (v & (v - 1)) >>> 0) { out[n] = at + 31 - Math.clz32(v & -v); out[n + 1] = 1; n += 2; }
  return n / 2;
}

/** The occupied channels of the columns i0 to i1 and rows j0 to j1, for large lattices: writes every one, or one in `every`, as
 *  pairs (flat index of the channel, number of cells) to `out` and returns how many; without `out` it only counts them. */
export function within(frame, { ly, lz, S, K }, species, { i0, i1, j0, j1 }, out = null, every = 1) {
  const { bits } = frame, counts = bits ? null : frame.counts, size = S * K, from = species === null ? 0 : species * K, to = species === null ? size : from + K;
  const shown = species === null ? 0xffffffff : ((K < 32 ? 2 ** K - 1 : 0xffffffff) << from) >>> 0; let n = 0, seen = 0;
  for (let i = i0; i < i1; i += 1) for (let node = (i * ly + j0) * lz, end = (i * ly + j1) * lz; node < end; node += 1) {
    if (bits) for (let v = (bits[node] & shown) >>> 0; v; v = (v & (v - 1)) >>> 0, seen += 1) { if (out && seen % every === 0) { out[2 * n] = node * size + 31 - Math.clz32(v & -v); out[2 * n + 1] = 1; n += 1; } }
    else for (let slot = node * size + from, last = node * size + to; slot < last; slot += 1) if (counts[slot]) { if (out && seen % every === 0) { out[2 * n] = slot; out[2 * n + 1] = counts[slot]; n += 1; } seen += 1; }
  }
  return out ? n : seen;
}
