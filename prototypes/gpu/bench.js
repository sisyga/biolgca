// Measurements in a page: milliseconds per step. `gpu` on the graphics card, `wasm` alignment.c on one processor core,
// `core` the compiled core of the published studio page (biolgca in Pyodide). See README.md.
import { Alignment, getDevice, randomState } from './lgca_gpu.js';

const median = (x) => [...x].sort((a, b) => a - b)[x.length >> 1];
const now = () => performance.now();

/** Runs `work(count)` often enough to last about `ms`, five times; ms per unit of count: median, fastest, slowest. */
async function timed(work, { ms = 100, most = 1000, repeats = 5 } = {}) {
  let count = 1, took = 0;
  for (;;) {   // more until it takes long enough, which also warms up
    const t = now(); await work(count); took = now() - t;
    if (took > ms / 2 || count >= most) break;
    count = Math.min(most, Math.ceil(count * Math.min(8, ms / Math.max(took, 0.5))));
  }
  count = Math.max(1, Math.min(most, Math.round(count * ms / took)));
  const times = [];
  for (let i = 0; i < repeats; i++) { const t = now(); await work(count); times.push((now() - t) / count); }
  return { ms: +median(times).toFixed(4), range: [Math.min(...times), Math.max(...times)].map((x) => +x.toFixed(4)), count };
}

export async function gpu({ sizes, densities = [0.5, 3], kernels = ['enumerate', 'channels'], group, warm = 60, parts = ['steps', 'stamps', 'draw', 'read'], picture = 1024 }, say) {
  const { adapter, device } = await getDevice();
  const errors = [];
  device.addEventListener('uncapturederror', (e) => errors.push(e.error.message));
  const done = () => device.queue.onSubmittedWorkDone();
  const texture = device.createTexture({ size: [picture, picture], format: 'rgba8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
  const stamps = device.features.has('timestamp-query') && device.createQuerySet({ type: 'timestamp', count: 2 });
  const resolved = device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
  const read = device.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  for (const size of sizes) for (const density of densities) for (const kernel of kernels) {
    const m = await Alignment.create(device, size, size, { kernel, group, format: 'rgba8unorm' });
    const start = randomState(size * size, density), cells = start.reduce((sum, s) => sum + s.toString(2).replaceAll('0', '').length, 0);
    m.set(start); m.run(warm); await done();
    const row = { what: 'gpu', size, density, kernel };
    if (parts.includes('steps')) row.steps = await timed((n) => { m.run(n); return done(); });
    if (parts.includes('stamps') && stamps) {   // what the card itself says, without the way there and back
      const n = Math.min(1000, Math.max(20, row.steps?.count ?? 20)), encoder = device.createCommandEncoder();
      m.encode(encoder, n, { querySet: stamps, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 });
      encoder.resolveQuerySet(stamps, 0, 2, resolved, 0); encoder.copyBufferToBuffer(resolved, 0, read, 0, 16);
      device.queue.submit([encoder.finish()]);
      await read.mapAsync(GPUMapMode.READ);
      const [a, b] = new BigUint64Array(read.getMappedRange()); read.unmap();
      row.stamps = +(Number(b - a) / 1e6 / n).toFixed(4);
    }
    if (parts.includes('draw')) row.draw = await timed((n) => {   // a picture after every step, made on the card
      for (let i = 0; i < n; i++) { const e = device.createCommandEncoder(); m.encode(e, 1); m.encodeDraw(e, texture.createView()); device.queue.submit([e.finish()]); }
      return done();
    });
    if (parts.includes('read')) row.read = await timed(async (n) => {   // the state back in the page after every step
      for (let i = 0; i < n; i++) { const e = device.createCommandEncoder(); m.encode(e, 1); m.encodeRead(e); device.queue.submit([e.finish()]); await m.take(); }
    });
    const end = await m.read(); let left = 0;
    for (const s of end) for (let k = 0; k < 6; k++) left += s >> k & 1;
    row.kept = left === cells;
    m.destroy(); if (errors.length) row.errors = errors.splice(0);
    say(row);
  }
  device.destroy();
}

export async function wasm({ sizes, densities = [0.5, 3], warm = 30 }, say, binary) {
  const { instance: { exports: c } } = await WebAssembly.instantiate(binary);
  for (const size of sizes) for (const density of densities) {
    const nodes = size * size, at = c.state(), missing = at + 2 * nodes + 1024 - c.memory.buffer.byteLength;
    if (missing > 0) c.memory.grow(Math.ceil(missing / 65536));
    new Float32Array(c.memory.buffer, c.weights(), 128).set(Array.from({ length: 128 }, (_, d) => Math.exp(-1.5 * d)));
    new Uint8Array(c.memory.buffer, at, nodes).set(randomState(nodes, density));
    let t = 0; const steps = (n) => { c.run(size, size, 1, 1, t, n); t += n; };
    steps(warm);
    say({ what: 'wasm', size, density, steps: await timed(steps) });
  }
}

/** The published page's Python and core, in a worker of its own. `base` ends with a slash. */
export function core({ sizes, densities = [0.5, 3], base, packages, wheels }, say) {
  const source = `
    const said = (x) => postMessage(x);
    onmessage = async ({ data: { base, packages, wheels, code } }) => { try {
      const { loadPyodide } = await import(base + 'py/pyodide.mjs');
      const py = await loadPyodide({ indexURL: base + 'py/' });
      await py.loadPackage(packages, { messageCallback() {} });
      for (const w of wheels) py.unpackArchive(await (await fetch(base + w)).arrayBuffer(), 'wheel');
      py.globals.set('say', (text) => said(JSON.parse(text)));
      py.runPython(code); said({ end: true });
    } catch (e) { said({ end: true, error: String(e) }); } };`;
  const code = `
import json, time
from lgca.model import ModelSpec, SpaceSpec, StateSpec, TimeSpec, build_model
from lgca.pipeline import InteractionPipelineSpec
from lgca.studio.frames import frame_arrays, measure, pack
def median(work, seconds=0.5):
    times, end = [], time.perf_counter() + seconds
    while len(times) < 3 or time.perf_counter() < end:
        t = time.perf_counter(); work(); times.append((time.perf_counter() - t) * 1000)
    return round(sorted(times)[len(times) // 2], 3)
for size in ${JSON.stringify(sizes)}:
    for density in ${JSON.stringify(densities)}:
        spec = ModelSpec(space=SpaceSpec(geometry="hex", dims=(size, size), boundary="reflecting"),
            state=StateSpec(density=density, restchannels=0), time=TimeSpec(steps=1, seed=1),
            dynamics=InteractionPipelineSpec(operators=[{"name": "polar_alignment", "parameters": {"beta": 3.0}}]))
        m = build_model(spec, backend="fast"); m.rollback = False
        for _ in range(min(60, max(5, 6_000_000 // size ** 2))): m.step(export=False)
        assert all(row["compiled"] for row in m.backend.report())
        steps = median(lambda: m.step(export=False))
        def shown():
            m.step(); lgca = m.lgca
            pack(measure(lgca), frame_arrays(lgca))
        say(json.dumps({"what": "core", "size": size, "density": density, "steps": steps, "shown": median(shown)}))
`;
  return new Promise((resolve) => {
    const worker = new Worker(URL.createObjectURL(new Blob([source], { type: 'text/javascript' })), { type: 'module' });
    worker.onmessage = ({ data }) => { if (data.end) { worker.terminate(); if (data.error) say(data); resolve(); } else say(data); };
    worker.onerror = (e) => { say({ error: e.message }); resolve(); };
    worker.postMessage({ base, packages, wheels, code });
  });
}
