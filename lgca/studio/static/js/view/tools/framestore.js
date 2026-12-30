// The run in memory: frames of the last run, packed small, so that one can look back at them.
//
// Channel counts take as few bits as the largest needs (one with volume exclusion, as from the graphics card), fields and traits
// 16 bits per value. When the budget is used up, every second frame goes, and new frames are kept at
// the wider spacing: the whole run stays covered. Pure data; tested without a browser.

import { withCounts } from '../renderer/packed.js';

const BUDGET = 150e6, MOST = 6000, EMPTY = 65535;

export function packCounts(counts) {
  let top = 0;
  for (let i = 0; i < counts.length; i += 1) if (counts[i] > top) top = counts[i];
  const bits = top <= 1 ? 1 : top <= 3 ? 2 : top <= 15 ? 4 : top <= 255 ? 8 : top <= 65535 ? 16 : 32;
  if (bits >= 8) return { bits, length: counts.length, data: bits === 8 ? Uint8Array.from(counts) : bits === 16 ? Uint16Array.from(counts) : Uint32Array.from(counts) };
  const each = 8 / bits, data = new Uint8Array(Math.ceil(counts.length / each));
  for (let i = 0, byte = 0; i < counts.length; byte += 1) {
    let value = 0;
    for (let shift = 0; shift < 8 && i < counts.length; shift += bits, i += 1) value |= counts[i] << shift;
    data[byte] = value;
  }
  return { bits, length: counts.length, data };
}

export function unpackCounts({ bits, length, data }) {
  if (bits >= 8) return data;
  const each = 8 / bits, mask = (1 << bits) - 1, counts = new Uint8Array(length);
  for (let byte = 0, i = 0; byte < data.length; byte += 1) {
    const value = data[byte];
    if (value === 0) { i += each; continue; }
    for (let part = 0; part < each && i < length; part += 1, i += 1) counts[i] = (value >> (bits * part)) & mask;
  }
  return counts;
}

function packValues({ data, shape, min, max }) {
  const packed = new Uint16Array(data.length), scale = max > min ? (EMPTY - 1) / (max - min) : 0;
  for (let i = 0; i < data.length; i += 1) packed[i] = Number.isNaN(data[i]) ? EMPTY : Math.round((data[i] - min) * scale);
  return { data: packed, shape, min, max };
}

function unpackValues({ data, shape, min, max }) {
  const values = new Float32Array(data.length), scale = (max - min) / (EMPTY - 1);
  for (let i = 0; i < data.length; i += 1) values[i] = data[i] === EMPTY ? NaN : min + data[i] * scale;
  return { data: values, shape, min, max };
}

const mapValues = (object, change) => Object.fromEntries(Object.entries(object || {}).map(([key, value]) => [key, change(value)]));

export class FrameStore {
  constructor(budget = BUDGET, most = MOST) { Object.assign(this, { budget, most, entries: [], bytes: 0, run: null, gap: 0 }); }

  get length() { return this.entries.length; }

  get first() { return this.entries[0]?.step ?? 0; }

  get last() { return this.entries.at(-1)?.step ?? 0; }

  clear(run = null) { Object.assign(this, { entries: [], bytes: 0, run, gap: 0 }); }

  /** Forget everything from `step` on: the run goes on from an earlier state. */
  cut(step) { while (this.entries.length && this.last >= step) this.drop(this.entries.length - 1); }

  drop(index) { this.bytes -= this.entries[index].size; this.entries.splice(index, 1); }

  add(frame) {
    if (frame.run !== this.run) this.clear(frame.run);
    this.cut(frame.step);
    const n = this.entries.length;
    // the newest frame is always kept; the one before it only if it is far enough from its predecessor
    if (this.gap && n >= 2 && this.entries[n - 1].step - this.entries[n - 2].step < this.gap) this.drop(n - 1);
    const counts = frame.bits ? { channels: frame.channels, data: frame.bits.slice() } : packCounts(frame.counts), fields = mapValues(frame.fields, packValues), traits = mapValues(frame.traits, packValues);
    const size = 200 + counts.data.byteLength + [...Object.values(fields), ...Object.values(traits)].reduce((sum, item) => sum + item.data.byteLength, 0);
    this.entries.push({ step: frame.step, shape: frame.shape, counts, fields, traits, size });
    this.bytes += size;
    if (this.bytes > this.budget || this.entries.length > this.most) this.thin();
  }

  thin() {
    if (this.entries.length < 4) return;
    const last = this.entries.length - 1;
    this.entries = this.entries.filter((_, index) => index % 2 === 0 || index === last);
    this.bytes = this.entries.reduce((sum, entry) => sum + entry.size, 0);
    this.gap = Math.max(2 * this.gap, (2 * (this.last - this.first)) / last);
  }

  /** Index of the frame nearest to a step, or -1. */
  nearest(step) {
    let low = 0, high = this.entries.length - 1;
    if (high < 0) return -1;
    while (low < high) { const middle = (low + high) >> 1; if (this.entries[middle].step < step) low = middle + 1; else high = middle; }
    return low > 0 && step - this.entries[low - 1].step <= this.entries[low].step - step ? low - 1 : low;
  }

  /** The frame as the server sent it (js/connection.js), marked `past`. */
  at(index) { return this.entries[index] ? this.open(this.entries[index]) : null; }

  /** The same for an entry of `entries`, which stays readable when the store drops it. */
  open(entry) {
    const { channels, data } = entry.counts, frame = { frame: -1 - entry.step, step: entry.step, run: this.run, past: true, shape: entry.shape,
      fields: mapValues(entry.fields, unpackValues), traits: mapValues(entry.traits, unpackValues), traitValues: {}, bytes: entry.size };
    return channels ? withCounts(Object.assign(frame, { bits: data, channels })) : Object.assign(frame, { counts: unpackCounts(entry.counts) });
  }
}
