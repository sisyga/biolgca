// Alignment model of biolgca (hexagonal lattice, volume exclusion, six velocity channels) in WebGPU.
// A prototype to measure speed. A node is one u32 with a bit per channel; node (x, y) has index x + y * width.
// A step is the interaction (P(s') ~ exp(beta * J(neighbours) . J(s')), number of cells kept) and the propagation.

const COMMON = /* wgsl */`
struct Model { width: u32, height: u32, reflect: u32, seed: u32, beta: f32, a: u32, b: u32, c: u32 }
@group(0) @binding(0) var<uniform> model: Model;
@group(0) @binding(1) var<storage, read> old: array<u32>;
@group(0) @binding(2) var<storage, read_write> new_: array<u32>;
@group(0) @binding(3) var<uniform> step: vec4u;

const NONE = 0xffffffffu;
// the neighbour in direction k: rows 0, 2, 4, ... are shifted to the right by half a node
fn neighbour(p: vec2i, k: u32) -> u32 {
  let odd = p.y & 1;
  var q = p;
  switch k {
    case 0u: { q.x += 1; }
    case 1u: { q += vec2i(1 - odd, 1); }
    case 2u: { q += vec2i(-odd, 1); }
    case 3u: { q.x -= 1; }
    case 4u: { q += vec2i(-odd, -1); }
    default: { q += vec2i(1 - odd, -1); }
  }
  let size = vec2i(i32(model.width), i32(model.height));
  if (any(q < vec2i(0)) || any(q >= size)) {
    if (model.reflect == 1u) { return NONE; }
    q = (q + size) % size;
  }
  return u32(q.x) + u32(q.y) * model.width;
}

fn pcg4d(seed: vec4u) -> vec4u {   // Jarzynski and Olano 2020
  var v = seed * 1664525u + 1013904223u;
  v.x += v.y * v.w; v.y += v.z * v.x; v.z += v.x * v.y; v.w += v.y * v.z;
  v ^= v >> vec4u(16u);
  v.x += v.y * v.w; v.y += v.z * v.x; v.z += v.x * v.y; v.w += v.y * v.z;
  return v;
}
fn unit(v: vec4u) -> vec4f { return vec4f(v >> vec4u(8u)) * 5.9604644775390625e-8; }   // [0, 1), 24 bits

// twice the projection of the flux of the neighbours on directions 0, 1, 2: whole numbers
fn cue(p: vec2i) -> vec3i {
  var n = vec3i(0);
  for (var k = 0u; k < 6u; k++) {
    let i = neighbour(p, k);
    if (i != NONE) {
      let s = old[i];
      n += vec3i(vec3u(s, s >> 1u, s >> 2u) & vec3u(1u)) - vec3i(vec3u(s >> 3u, s >> 4u, s >> 5u) & vec3u(1u));
    }
  }
  return vec3i(2 * n.x + n.y - n.z, n.x + 2 * n.y + n.z, -n.x + n.y + 2 * n.z);
}
`;

const PROPAGATE = COMMON + /* wgsl */`
@compute @workgroup_size(WX, WY) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= model.width || id.y >= model.height) { return; }
  let p = vec2i(id.xy);
  let here = id.x + id.y * model.width;
  var s = 0u;
  for (var k = 0u; k < 6u; k++) {
    let from_ = neighbour(p, (k + 3u) % 6u);
    if (from_ != NONE) { s |= old[from_] & (1u << k); }
    else { s |= ((old[here] >> ((k + 3u) % 6u)) & 1u) << k; }   // reflected at the wall
  }
  new_[here] = s;
}`;

// All configurations with n cells, sorted by n
const ALL = Array.from({ length: 64 }, (_, s) => s);
const bits = (s) => s.toString(2).replaceAll('0', '').length;
const SORTED = [...ALL].sort((a, b) => bits(a) - bits(b) || a - b);
const FIRST = Array.from({ length: 8 }, (_, n) => SORTED.filter((s) => bits(s) < n).length);

const ENUMERATE = COMMON + /* wgsl */`
const SORTED = array<u32, 64>(${SORTED.map((s) => s + 'u')});
const FIRST = array<u32, 8>(${FIRST.map((s) => s + 'u')});
fn score(s: u32, a: vec3i) -> i32 {
  return dot(vec3i(vec3u(s, s >> 1u, s >> 2u) & vec3u(1u)) - vec3i(vec3u(s >> 3u, s >> 4u, s >> 5u) & vec3u(1u)), a);
}
var<private> sums: array<f32, 20>;
@compute @workgroup_size(WX, WY) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= model.width || id.y >= model.height) { return; }
  let here = id.x + id.y * model.width;
  let s = old[here];
  let n = countOneBits(s);
  if (n == 0u || n == 6u) { new_[here] = s; return; }
  let a = cue(vec2i(id.xy));
  let first = FIRST[n]; let many = FIRST[n + 1u] - first;
  var top = -1000000;
  for (var i = 0u; i < many; i++) { top = max(top, score(SORTED[first + i], a)); }
  var total = 0.0;
  for (var i = 0u; i < many; i++) {
    total += exp(0.5 * model.beta * f32(score(SORTED[first + i], a) - top));
    sums[i] = total;
  }
  let u = unit(pcg4d(vec4u(id.xy, step.x, model.seed))).x * total;
  var i = 0u;
  while (i < many - 1u && u >= sums[i]) { i++; }
  new_[here] = SORTED[first + i];
}`;

// As the compiled core does it for any number of channels: sums of weights, then channel after channel. Of more than
// three cells the empty channels are drawn, so that the products of weights stay inside single precision.
const CHANNELS = COMMON + /* wgsl */`
var<private> sums: array<array<f32, 4>, 7>;
@compute @workgroup_size(WX, WY) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= model.width || id.y >= model.height) { return; }
  let here = id.x + id.y * model.width;
  let s = old[here];
  let cells = countOneBits(s);
  if (cells == 0u || cells == 6u) { new_[here] = s; return; }
  let holes = cells > 3u;
  let n = select(cells, 6u - cells, holes);
  let a = vec3f(cue(vec2i(id.xy))) * 0.5 * model.beta * select(1.0, -1.0, holes);
  let top = max(max(abs(a.x), abs(a.y)), abs(a.z));
  let w = array<f32, 6>(exp(a.x - top), exp(a.y - top), exp(a.z - top), exp(-a.x - top), exp(-a.y - top), exp(-a.z - top));
  for (var m = 0u; m <= n; m++) { sums[6][m] = select(0.0, 1.0, m == 0u); }
  for (var i = 5; i >= 0; i--) {
    sums[i][0] = 1.0;
    for (var m = 1u; m <= n; m++) { sums[i][m] = sums[i + 1][m] + w[i] * sums[i + 1][m - 1u]; }
  }
  // the second four numbers from the first: with the same seed but for one high bit they were visibly related
  let v = pcg4d(vec4u(id.xy, step.x, model.seed));
  let r = array<vec4f, 2>(unit(v), unit(pcg4d(v)));
  var left = n; var taken = 0u;
  for (var i = 0u; i < 6u && left > 0u; i++) {
    if (left == 6u - i || r[i / 4u][i % 4u] * sums[i][left] < w[i] * sums[i + 1u][left - 1u]) { taken |= 1u << i; left--; }
  }
  new_[here] = select(taken, ~taken & 63u, holes);
}`;

const PACK = COMMON + /* wgsl */`
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) groups: vec3u) {
  let i = id.x + id.y * groups.x * 256u;
  if (i * 4u >= arrayLength(&old)) { return; }
  new_[i] = old[4u * i] | (old[4u * i + 1u] << 8u) | (old[4u * i + 2u] << 16u) | (old[4u * i + 3u] << 24u);
}`;

const DRAW = /* wgsl */`
struct Model { width: u32, height: u32, reflect: u32, seed: u32, beta: f32, a: u32, b: u32, c: u32 }
@group(0) @binding(0) var<uniform> model: Model;
@group(0) @binding(1) var<storage, read> state: array<u32>;
struct Out { @builtin(position) at: vec4f, @location(0) uv: vec2f }
@vertex fn corner(@builtin(vertex_index) i: u32) -> Out {
  let p = vec2f(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0);
  return Out(vec4f(p, 0.0, 1.0), p * 0.5 + 0.5);
}
@fragment fn colour(in: Out) -> @location(0) vec4f {
  let y = min(u32(in.uv.y * f32(model.height)), model.height - 1u);
  let x = min(u32(max(in.uv.x * f32(model.width) - 0.5 * f32(1u - (y & 1u)), 0.0)), model.width - 1u);
  let s = state[x + y * model.width];
  let n = vec3f(vec3u(s, s >> 1u, s >> 2u) & vec3u(1u)) - vec3f(vec3u(s >> 3u, s >> 4u, s >> 5u) & vec3u(1u));
  let j = vec2f(n.x + 0.5 * (n.y - n.z), 0.8660254 * (n.y + n.z));
  if (length(j) < 0.01) { return vec4f(vec3f(0.08 + 0.1 * f32(countOneBits(s))), 1.0); }
  let hue = atan2(j.y, j.x);
  let rgb = 0.5 + 0.5 * cos(hue - vec3f(0.0, 2.0944, 4.18879));
  return vec4f(rgb * min(1.0, 0.45 + 0.3 * length(j)), 1.0);
}`;

const STRIDE = 256, MOST = 1024;   // steps of one batch

export async function getDevice() {
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  const device = await adapter.requestDevice({
    requiredFeatures: ['timestamp-query'].filter((f) => adapter.features.has(f)),
    requiredLimits: { maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize, maxBufferSize: adapter.limits.maxBufferSize } });
  return { adapter, device };
}

export class Alignment {
  static async create(device, width, height, { beta = 3, boundary = 'reflect', kernel = 'enumerate', seed = 1, group = [16, 16], format = null } = {}) {
    if (boundary !== 'reflect' && height % 2) throw new Error('periodic boundaries need an even number of rows');
    if (width * height % 4) throw new Error('the number of nodes must be a multiple of 4');
    const m = Object.assign(new Alignment(), { device, width, height, seed, kernel, group, t: 0, nodes: width * height });
    const U = GPUBufferUsage, buffer = (size, usage) => device.createBuffer({ size, usage });
    m.model = buffer(32, U.UNIFORM | U.COPY_DST);
    device.queue.writeBuffer(m.model, 0, new Uint32Array([width, height, +(boundary === 'reflect'), seed]));
    device.queue.writeBuffer(m.model, 16, new Float32Array([beta]));
    m.states = [0, 1].map(() => buffer(4 * m.nodes, U.STORAGE | U.COPY_DST | U.COPY_SRC));
    m.packed = buffer(m.nodes, U.STORAGE | U.COPY_SRC);
    m.mapped = buffer(m.nodes, U.MAP_READ | U.COPY_DST);
    m.steps = buffer(STRIDE * MOST, U.UNIFORM | U.COPY_DST);
    const visibility = GPUShaderStage.COMPUTE;
    m.layout = device.createBindGroupLayout({ entries: [
      { binding: 0, visibility, buffer: { type: 'uniform' } }, { binding: 1, visibility, buffer: { type: 'read-only-storage' } },
      { binding: 2, visibility, buffer: { type: 'storage' } }, { binding: 3, visibility, buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: 16 } }] });
    const layout = device.createPipelineLayout({ bindGroupLayouts: [m.layout] });
    const pipeline = async (code) => {
      const module = device.createShaderModule({ code: code.replace('WX', group[0]).replace('WY', group[1]) });
      const errors = (await module.getCompilationInfo()).messages.filter((x) => x.type === 'error');
      if (errors.length) throw new Error(errors.map((e) => `${e.lineNum}: ${e.message}`).join('\n'));
      return device.createComputePipelineAsync({ layout, compute: { module, entryPoint: 'main' } });
    };
    [m.interact, m.propagate, m.pack] = await Promise.all([kernel === 'enumerate' ? ENUMERATE : CHANNELS, PROPAGATE, PACK].map(pipeline));
    const bind = (from, to) => device.createBindGroup({ layout: m.layout, entries: [m.model, from, to, { buffer: m.steps, size: 16 }].map((b, binding) => ({ binding, resource: b.buffer ? b : { buffer: b } })) });
    m.binds = [bind(m.states[0], m.states[1]), bind(m.states[1], m.states[0])];
    m.toPacked = bind(m.states[0], m.packed);
    if (format) {
      const module = device.createShaderModule({ code: DRAW });
      m.drawing = await device.createRenderPipelineAsync({ layout: 'auto', vertex: { module, entryPoint: 'corner' }, fragment: { module, entryPoint: 'colour', targets: [{ format }] }, primitive: { topology: 'triangle-list' } });
      m.drawBind = device.createBindGroup({ layout: m.drawing.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: m.model } }, { binding: 1, resource: { buffer: m.states[0] } }] });
    }
    return m;
  }

  set(state, t = 0) { this.device.queue.writeBuffer(this.states[0], 0, Uint32Array.from(state)); this.t = t; }

  /** Adds `count` steps to an encoder; the result is in states[0]. */
  encode(encoder, count, timestampWrites) {
    if (count > MOST) throw new Error('too many steps for one batch');
    const numbers = new Uint32Array(count * STRIDE / 4);
    for (let i = 0; i < count; i++) numbers[i * STRIDE / 4] = this.t + i;
    this.device.queue.writeBuffer(this.steps, 0, numbers);
    const pass = encoder.beginComputePass(timestampWrites ? { timestampWrites } : {});
    const [x, y] = [Math.ceil(this.width / this.group[0]), Math.ceil(this.height / this.group[1])];
    for (let i = 0; i < count; i++) {
      pass.setPipeline(this.interact); pass.setBindGroup(0, this.binds[0], [i * STRIDE]); pass.dispatchWorkgroups(x, y);
      pass.setPipeline(this.propagate); pass.setBindGroup(0, this.binds[1], [i * STRIDE]); pass.dispatchWorkgroups(x, y);
    }
    pass.end();
    this.t += count;
  }

  run(count) {
    const encoder = this.device.createCommandEncoder();
    this.encode(encoder, count);
    this.device.queue.submit([encoder.finish()]);
  }

  encodeRead(encoder) {
    const pass = encoder.beginComputePass(), groups = Math.ceil(this.nodes / 4 / 256), x = Math.min(groups, 32768);
    pass.setPipeline(this.pack); pass.setBindGroup(0, this.toPacked, [0]); pass.dispatchWorkgroups(x, Math.ceil(groups / x)); pass.end();
    encoder.copyBufferToBuffer(this.packed, 0, this.mapped, 0, this.nodes);
  }

  async take() {
    await this.mapped.mapAsync(GPUMapMode.READ);
    const state = new Uint8Array(this.mapped.getMappedRange()).slice();
    this.mapped.unmap();
    return state;
  }

  /** The state, one byte per node, copied to the memory of the page. */
  async read() {
    const encoder = this.device.createCommandEncoder();
    this.encodeRead(encoder);
    this.device.queue.submit([encoder.finish()]);
    return this.take();
  }

  encodeDraw(encoder, view) {
    const pass = encoder.beginRenderPass({ colorAttachments: [{ view, loadOp: 'clear', storeOp: 'store' }] });
    pass.setPipeline(this.drawing); pass.setBindGroup(0, this.drawBind); pass.draw(3); pass.end();
  }

  destroy() { for (const b of [...this.states, this.model, this.packed, this.mapped, this.steps]) b.destroy(); }
}

/** `density` cells per node on average, at random. */
export function randomState(nodes, density) {
  const p = density / 6;
  return Uint8Array.from({ length: nodes }, () => { let s = 0; for (let k = 0; k < 6; k++) s |= (Math.random() < p) << k; return s; });
}
