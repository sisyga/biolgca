// What a 1D lattice looked like: one row per frame of cells per species, flux, fields and traits, kept in
// ring buffers for the kymograph. Rows are counted from the start of the run.
import { NOTHING } from './shaders.js';

const ROWS = 4096, BUDGET = 8e6;    // rows kept, and at most this many numbers per quantity

export class History1D {
  constructor(layout) {
    this.layout = layout; this.capacity = Math.max(64, Math.min(ROWS, Math.floor(BUDGET / (layout.lx * layout.S))));
    this.steps = new Float64Array(this.capacity); this.count = 0;
    this.species = new Float32Array(this.capacity * layout.lx * layout.S); this.flux = new Float32Array(this.capacity * layout.lx);
    this.scalars = new Map();        // 'field:oxygen' -> rows
    this.version = 0;                // grows when rows other than the last one changed
  }
  get first() { return Math.max(0, this.count - this.capacity); }
  stepOf(row) { return this.steps[row % this.capacity]; }
  /** The row that shows a step, or the one before it; -1 if none. */
  rowOf(step) { let low = this.first, high = this.count - 1; if (high < low || step < this.stepOf(low)) return -1; while (low < high) { const mid = Math.ceil((low + high) / 2); if (this.stepOf(mid) <= step) low = mid; else high = mid - 1; } return low; }

  push(frame) {
    const { lx, S, K, V, c } = this.layout, { counts } = frame;
    while (this.count > 0 && this.stepOf(this.count - 1) >= frame.step) { if (this.stepOf(this.count - 1) > frame.step) this.version += 1; this.count -= 1; }   // painted, or gone back to a snapshot
    const row = this.count % this.capacity; this.count += 1; this.steps[row] = frame.step;
    for (let x = 0, slot = 0; x < lx; x += 1) {
      let j = 0;
      for (let s = 0; s < S; s += 1) { let n = 0; for (let k = 0; k < K; k += 1, slot += 1) { const v = counts[slot]; n += v; if (k < V) j += v * c[k][0]; } this.species[(row * lx + x) * S + s] = n; }
      this.flux[row * lx + x] = j;
    }
    for (const rows of this.scalars.values()) rows.fill(NOTHING, row * lx, (row + 1) * lx);
    for (const [kind, set] of [['field', frame.fields], ['trait', frame.traits]]) for (const name in set) {
      const { data } = set[name]; if (data.length !== lx) continue;
      const key = `${kind}:${name}`;
      if (!this.scalars.has(key)) this.scalars.set(key, new Float32Array(this.capacity * lx).fill(NOTHING));
      const rows = this.scalars.get(key);
      for (let x = 0; x < lx; x += 1) { const v = data[x]; rows[row * lx + x] = Number.isFinite(v) ? v : NOTHING; }
    }
    return row;
  }
}
