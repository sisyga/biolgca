// Runs the starts of starts.py on the graphics card (here: emulated by Chromium) and keeps the results:
//   node tests/check_gpu.mjs FOLDER
import { createServer } from 'node:http';
import { readFileSync, writeFileSync, readdirSync } from 'node:fs';
import { createRequire } from 'node:module';
const { chromium } = createRequire(import.meta.url)('playwright');
const folder = process.argv[2], seed = +(process.argv[3] || 5), only = process.argv[4] || '', here = new URL('..', import.meta.url).pathname;
const server = createServer((q, s) => {
  if (q.method === 'POST') { const parts = []; q.on('data', (d) => parts.push(d)); q.on('end', () => { writeFileSync(folder + q.url, Buffer.concat(parts)); s.end(); }); return; }
  try { s.setHeader('content-type', q.url.endsWith('.js') ? 'text/javascript' : 'text/html'); s.end(q.url === '/' ? '<p>' : readFileSync((q.url.endsWith('.js') ? here : folder) + q.url)); } catch { s.statusCode = 404; s.end(); }
}).listen(0);
const { cases, runs, steps } = JSON.parse(readFileSync(folder + '/cases.json'));
const singles = readdirSync(folder).filter((f) => /^single.*[05]\.bin$/.test(f));
async function page(work, arg) {
  const browser = await chromium.launch({ args: ['--enable-unsafe-webgpu', '--use-webgpu-adapter=swiftshader', '--enable-features=Vulkan'] });
  const p = await browser.newPage();
  p.on('console', (m) => console.log(m.text())); p.on('pageerror', (e) => console.log(String(e)));
  await p.goto(`http://localhost:${server.address().port}/`);
  await p.evaluate(work, arg); await browser.close();
}
const ensemble = async ({ name, spec: [w, h, boundary, , beta], kernel, runs, steps, seed }) => {
  const { getDevice, Alignment } = await import('/lgca_gpu.js'); const { device } = await getDevice();
  const start = new Uint8Array(await (await fetch(`/${name}.start.bin`)).arrayBuffer()), out = new Uint8Array(start.length);
  const m = await Alignment.create(device, w, h, { beta, boundary: boundary === 'reflecting' ? 'reflect' : 'periodic', kernel, seed });
  for (let r = 0; r < runs; r++) { m.set(start.subarray(r * w * h, (r + 1) * w * h), r * steps); m.run(steps); out.set(await m.read(), r * w * h); }
  await fetch(`/${name}.${kernel}.bin`, { method: 'POST', body: out }); console.log(name, kernel);
};
const single = async ({ singles, cases, kernel, draws }) => {
  const { getDevice, Alignment } = await import('/lgca_gpu.js'); const { device } = await getDevice();
  for (const file of singles) {
    const name = file.split('.')[1], [, , boundary, , beta] = cases[name];
    const start = new Uint8Array(await (await fetch('/' + file)).arrayBuffer()), out = new Uint8Array(64 * draws);
    const m = await Alignment.create(device, 8, 8, { beta, boundary: boundary === 'reflecting' ? 'reflect' : 'periodic', kernel, seed: 9, group: [8, 8] });
    for (let r = 0; r < draws; r++) { m.set(start, r); m.run(1); out.set(await m.read(), 64 * r); }
    await fetch(`/${file.replace('.bin', '')}.${kernel}.out`, { method: 'POST', body: out }); console.log(file, kernel);
  }
};
const jobs = ['enumerate', 'channels'].flatMap((kernel) => [...Object.entries(cases).map(([name, spec]) => [ensemble, { name, spec, kernel, runs, steps, seed }]), [single, { singles, cases, kernel, draws: 4000 }]]);
if (only) jobs.splice(0, jobs.length, ...jobs.filter(([, j]) => `${j.name || 'single'}.${j.kernel}`.match(only)));
await Promise.all([0, 1, 2].map(async () => { while (jobs.length) await page(...jobs.shift()); }));
process.exit();
