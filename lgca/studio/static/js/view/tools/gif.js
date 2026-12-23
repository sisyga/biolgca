// An encoder for animated GIF: one palette for all pictures (median cut over samples), LZW, and only what
// changed from picture to picture. Plain data in and out, without the window, so that it runs in a worker.

const CLEAR = 255;           // palette index of "as in the picture before"
const BINS = 1 << 18;        // colours are told apart to 6 bits per channel
const bin = (r, g, b) => ((r >> 2) << 12) | ((g >> 2) << 6) | (b >> 2);

/** Up to 255 colours for some RGBA pictures. Returns `Uint8Array` of 256 * 3. */
export function choosePalette(pictures) {
  const count = new Float64Array(BINS), sums = [new Float64Array(BINS), new Float64Array(BINS), new Float64Array(BINS)];
  for (const data of pictures) for (let i = 0; i < data.length; i += 4) {
    const at = bin(data[i], data[i + 1], data[i + 2]);
    count[at] += 1; sums[0][at] += data[i]; sums[1][at] += data[i + 1]; sums[2][at] += data[i + 2];
  }
  const used = [];
  for (let at = 0; at < BINS; at += 1) if (count[at]) used.push({ n: count[at], c: sums.map((sum) => sum[at] / count[at]) });
  const measure = (bins) => {   // spread of a box along its longest side; the root keeps small bright groups alive
    let n = 0; const low = [255, 255, 255], high = [0, 0, 0];
    for (const item of bins) { n += Math.sqrt(item.n); for (let k = 0; k < 3; k += 1) { low[k] = Math.min(low[k], item.c[k]); high[k] = Math.max(high[k], item.c[k]); } }
    const range = high.map((value, k) => value - low[k]), axis = range.indexOf(Math.max(...range));
    return { bins, axis, weight: range[axis] * n ** 0.5 };
  };
  const boxes = [measure(used)];
  while (boxes.length < CLEAR) {
    let widest = -1;
    boxes.forEach((box, i) => { if (box.bins.length > 1 && (widest < 0 || box.weight > boxes[widest].weight)) widest = i; });
    if (widest < 0) break;
    const { bins, axis } = boxes[widest], sorted = bins.sort((a, b) => a.c[axis] - b.c[axis]), half = sorted.reduce((sum, item) => sum + Math.sqrt(item.n), 0) / 2;
    let seen = 0, cut = 0;
    while (cut < sorted.length - 1 && (cut === 0 || seen < half)) { seen += Math.sqrt(sorted[cut].n); cut += 1; }
    boxes.splice(widest, 1, measure(sorted.slice(0, cut)), measure(sorted.slice(cut)));
  }
  const palette = new Uint8Array(768);
  boxes.forEach(({ bins }, i) => {
    const n = bins.reduce((sum, item) => sum + item.n, 0) || 1;
    for (let k = 0; k < 3; k += 1) palette[3 * i + k] = Math.round(bins.reduce((sum, item) => sum + item.n * item.c[k], 0) / n);
  });
  palette.size = Math.max(1, used.length ? boxes.length : 1);
  return palette;
}

class Bytes {
  constructor() { this.data = new Uint8Array(1 << 16); this.length = 0; }

  room(n) { if (this.length + n > this.data.length) { const next = new Uint8Array(Math.max(2 * this.data.length, this.length + n)); next.set(this.data.subarray(0, this.length)); this.data = next; } }

  byte(value) { this.room(1); this.data[this.length] = value; this.length += 1; }

  short(value) { this.byte(value & 255); this.byte((value >> 8) & 255); }

  all(values) { this.room(values.length); this.data.set(values, this.length); this.length += values.length; }

  text(text) { for (const letter of text) this.byte(letter.charCodeAt(0)); }
}

/** GIF's LZW with codes of up to 12 bits, in blocks of up to 255 bytes. */
export function lzw(indices, out, minimum = 8) {
  const clear = 1 << minimum, end = clear + 1, keys = new Int32Array(16384).fill(-1), codes = new Uint16Array(16384), block = new Uint8Array(255);
  let size = minimum + 1, next = end + 1, held = 0, bits = 0, filled = 0;
  const emit = (code) => {
    held |= code << bits; bits += size;
    while (bits >= 8) { block[filled] = held & 255; filled += 1; held >>>= 8; bits -= 8; if (filled === 255) { out.byte(255); out.all(block); filled = 0; } }
  };
  out.byte(minimum); emit(clear);
  let prefix = indices[0];
  for (let i = 1; i < indices.length; i += 1) {
    const value = indices[i], key = (prefix << 8) | value;
    let slot = (key ^ (key >> 7)) & 16383;
    while (keys[slot] !== -1 && keys[slot] !== key) slot = (slot + 1) & 16383;
    if (keys[slot] === key) { prefix = codes[slot]; continue; }
    emit(prefix);
    if (next === 4096) { emit(clear); keys.fill(-1); next = end + 1; size = minimum + 1; } else {
      if (next >= 1 << size) size += 1;
      keys[slot] = key; codes[slot] = next; next += 1;
    }
    prefix = value;
  }
  emit(prefix); emit(end);
  if (bits > 0) { block[filled] = held & 255; filled += 1; }
  if (filled) { out.byte(filled); out.all(block.subarray(0, filled)); }
  out.byte(0);
}

export class GifEncoder {
  /** `samples`: some RGBA pictures from which the colours are chosen; `delay` in hundredths of a second. */
  constructor(width, height, samples, { delay = 8, loop = true } = {}) {
    Object.assign(this, { width, height, delay: Math.max(2, Math.round(delay)), palette: choosePalette(samples), before: null, near: new Int16Array(BINS).fill(-1) });
    const out = this.out = new Bytes();
    out.text('GIF89a'); out.short(width); out.short(height); out.byte(0xf7); out.byte(0); out.byte(0); out.all(this.palette);
    if (loop) { out.byte(0x21); out.byte(0xff); out.byte(11); out.text('NETSCAPE2.0'); out.byte(3); out.byte(1); out.short(0); out.byte(0); }
  }

  get bytes() { return this.out.length; }

  index(r, g, b) {
    const at = bin(r, g, b);
    if (this.near[at] >= 0) return this.near[at];
    let best = 0, least = Infinity;
    for (let i = 0; i < this.palette.size; i += 1) {
      const distance = (this.palette[3 * i] - r) ** 2 + (this.palette[3 * i + 1] - g) ** 2 + (this.palette[3 * i + 2] - b) ** 2;
      if (distance < least) { least = distance; best = i; }
    }
    this.near[at] = best;
    return best;
  }

  add(data, delay = this.delay) {
    const { width, height, before } = this, now = new Uint8Array(width * height);
    for (let i = 0, at = 0; i < now.length; i += 1, at += 4) now[i] = this.index(data[at], data[at + 1], data[at + 2]);
    let left = 0, top = 0, right = width - 1, bottom = height - 1;
    if (before) {
      left = width; top = height; right = -1; bottom = -1;
      for (let y = 0, i = 0; y < height; y += 1) for (let x = 0; x < width; x += 1, i += 1) if (now[i] !== before[i]) { if (x < left) left = x; if (x > right) right = x; if (y < top) top = y; bottom = y; }
      if (right < 0) { left = 0; top = 0; right = 0; bottom = 0; }
    }
    const w = right - left + 1, h = bottom - top + 1, part = new Uint8Array(w * h);
    for (let y = 0; y < h; y += 1) for (let x = 0; x < w; x += 1) { const i = (y + top) * width + x + left; part[y * w + x] = before && before[i] === now[i] ? CLEAR : now[i]; }
    const { out } = this;
    out.byte(0x21); out.byte(0xf9); out.byte(4); out.byte(before ? 0x05 : 0x04); out.short(delay); out.byte(CLEAR); out.byte(0);
    out.byte(0x2c); out.short(left); out.short(top); out.short(w); out.short(h); out.byte(0);
    lzw(part, out);
    this.before = now;
  }

  finish() { this.out.byte(0x3b); return this.out.data.slice(0, this.out.length); }
}
