// Checks the browser version of Studio in a real browser: node browser/tests/check.mjs FOLDER [BROWSER] [REFERENCE]
//
// FOLDER is what browser/build.py made (OUT/site or OUT/artifact), or the address of a published page; BROWSER is one of
//   chromium  through Playwright (npm package `playwright`)
//   firefox   through `geckodriver`
//   webkit    WebKitGTK, the engine of Safari, through `WebKitWebDriver` and its MiniBrowser (Debian and Ubuntu:
//             package webkit2gtk-driver); needs a display, such as the one of `xvfb-run -a`
// REFERENCE, made by reference.py, holds what the same models do in Studio on the desktop: the cells must be the same.
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import { createRequire } from 'node:module';
import path from 'node:path';

const [folder, name = 'chromium', reference] = process.argv.slice(2);
const pause = (ms) => new Promise((resolve) => { setTimeout(resolve, ms); });

const TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript', '.css': 'text/css', '.json': 'application/json', '.wasm': 'application/wasm', '.svg': 'image/svg+xml', '.woff2': 'font/woff2' };
function serve() {
  const lost = [];
  const server = http.createServer((request, response) => {
    const at = decodeURIComponent(request.url.split('?')[0]), file = path.join(folder, at.endsWith('/') ? `${at}index.html` : at);
    fs.readFile(file, (error, data) => {
      if (error) lost.push(at);
      response.writeHead(error ? 404 : 200, { 'Content-Type': TYPES[path.extname(file)] || 'application/octet-stream' }); response.end(data);
    });
  });
  return new Promise((resolve) => { server.listen(0, '127.0.0.1', () => resolve({ lost, url: `http://127.0.0.1:${server.address().port}/`, close: () => server.close() })); });
}

// ---------------------------------------------------------------- browsers: `{open(url), run(code), close()}`

/** `run` gives what the body of an async function returns in the page. */
async function chromium() {
  const browser = await createRequire(import.meta.url)('playwright').chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader'] });
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
  return { open: (url) => page.goto(url), run: (code) => page.evaluate(`(async () => {${code}})()`), close: () => browser.close() };
}

async function webdriver(command, port, capabilities) {
  const driver = spawn(command, [`--port=${port}`], { stdio: 'ignore' });
  const failed = new Promise((_, reject) => { driver.on('error', () => reject(new Error(`${command} is not installed`))); });
  const ask = async (method, at, body) => {
    const answer = await fetch(`http://127.0.0.1:${port}/session${at}`, { method, body: body && JSON.stringify(body), headers: { 'Content-Type': 'application/json' } });
    const { value } = await answer.json();
    if (!answer.ok) throw new Error(`${value.error}: ${value.message}`);
    return value;
  };
  const ready = (async () => { for (let i = 0; ; i++) { try { await fetch(`http://127.0.0.1:${port}/status`); return; } catch (error) { if (i > 50) throw error; await pause(200); } } })();
  await Promise.race([failed, ready]);
  const { sessionId } = await ask('POST', '', { capabilities: { alwaysMatch: capabilities } }), at = `/${sessionId}`;
  await ask('POST', `${at}/timeouts`, { script: 300000, pageLoad: 60000 });
  await ask('POST', `${at}/window/rect`, { width: 1440, height: 900 }).catch(() => {});
  // the code runs in a script of the page itself: the sandbox of a driver may not know the page's import map
  const run = async (code) => {
    const text = `(async () => {${code}})().then((value) => ({ value }), (error) => ({ error: String(error?.message || error) }))
      .then((answer) => { document.dispatchEvent(new CustomEvent('checked', { detail: JSON.stringify(answer) })); });`;
    const { value, error } = JSON.parse(await ask('POST', `${at}/execute/async`, { args: [text], script: `const [text, done] = arguments, script = document.createElement('script');
      document.addEventListener('checked', (event) => done(event.detail), { once: true }); script.textContent = text; document.head.append(script); script.remove();` }));
    if (error) throw new Error(error);
    return value;
  };
  return { open: (url) => ask('POST', `${at}/url`, { url }), run, close: async () => { await ask('DELETE', at).catch(() => {}); driver.kill(); } };
}

const BROWSERS = {
  chromium,
  firefox: () => webdriver('geckodriver', 4545, { 'moz:firefoxOptions': { args: ['-headless'] } }),
  webkit: () => webdriver('WebKitWebDriver', 4546, { browserName: 'MiniBrowser', 'webkitgtk:browserOptions': { binary: process.env.MINIBROWSER || '/usr/lib/x86_64-linux-gnu/webkit2gtk-4.1/MiniBrowser', args: ['--automation'] } }),
};

// ---------------------------------------------------------------- what every check may use, inside the page

const TOOLS = `
  const load = (file) => import(new URL('static/js/' + file, document.baseURI).href);
  const [s, c, actions, rules, own] = await Promise.all(['store.js', 'connection.js', 'app/actions.js', 'rules/actions.js', 'rules/python.js'].map(load));
  const pause = (ms) => new Promise((resolve) => { setTimeout(resolve, ms); });
  const until = async (what, ms = 60000) => { const end = Date.now() + ms; for (;;) { const found = await what(); if (found) return found; if (Date.now() > end) throw new Error('never came true: ' + what); await pause(20); } };
  const check = (fine, message) => { if (!fine) throw new Error(message); };
  const settled = async () => { await c.settle(); await until(() => !s.status.value.busy); const wrong = s.problems.value.filter(({ level }) => level === 'error'); check(!wrong.length, JSON.stringify(wrong)); };
  const open = async (id) => { await actions.openExample(id, { ask: false, start: false }); await settled(); await until(() => s.frame.value?.run === s.info.value.run); };
  const steps = async (n) => { const { step } = await c.send('step', { n }); await until(() => s.frame.value.step === step); return step; };
  const press = async (selector, text) => (await until(() => [...document.querySelectorAll(selector)].find((item) => item.textContent.includes(text) && !item.disabled))).click();
  const type = (field, text) => { Object.getOwnPropertyDescriptor(Object.getPrototypeOf(field), 'value').set.call(field, text); field.dispatchEvent(new Event('input', { bubbles: true })); };
  /** What a click saves: the name and the text of the file. */
  const saved = async (act) => {
    const { click } = HTMLAnchorElement.prototype;
    let file = null;
    HTMLAnchorElement.prototype.click = function save() { if (this.download && this.href.startsWith('blob:')) file = fetch(this.href).then(async (answer) => ({ name: this.download, text: await answer.text() })); else click.call(this); };
    try { await act(); return await until(() => file); } finally { HTMLAnchorElement.prototype.click = click; }
  };
`;

const CHECKS = {
  'the page starts': `
    await until(() => s.doc.value && s.info.value && s.frame.value, 200000);
    window.failures = []; addEventListener('error', (event) => failures.push(event.message)); addEventListener('unhandledrejection', (event) => failures.push(String(event.reason)));
    check(s.info.value.backend.available, 'the compiled core is missing');
    s.setUi({ dialog: null });
    return 'Python after ' + (studioTiming.ready / 1000).toFixed(1) + ' s';`,

  'all examples run': `
    const found = {}, list = await c.api('gallery');
    for (const { id } of list) {
      await open(id); const step = await steps(20), { counts } = s.frame.value, { backend, operators, identity_based } = s.info.value;
      check(step === 20 && counts.length, id + ' did not run');
      check(backend.fast && (backend.reason === null || identity_based || /too small/.test(backend.reason)), id + ': ' + backend.reason);
      const hash = await crypto.subtle.digest('SHA-256', Uint32Array.from(counts));
      found[id] = { hash: [...new Uint8Array(hash)].slice(0, 8).map((v) => v.toString(16).padStart(2, '0')).join(''), compiled: operators.filter((item) => item.compiled).length / operators.length };
    }
    const compiled = Object.values(found).map((item) => item.compiled);
    return { found, text: list.length + ' examples, ' + compiled.filter((part) => part === 1).length + ' in the compiled core and ' + compiled.filter((part) => part > 0 && part < 1).length + ' partly' };`,

  'a model plays': `
    await open('start:flocking'); c.setSpeed({ steps_per_frame: 1, fps: 0 }); await c.play();
    await pause(1000); const [from, begin] = [s.status.value.step, performance.now()]; await pause(3000);
    const rate = (s.status.value.step - from) / (performance.now() - begin) * 1000; await c.pause(); c.setSpeed({ steps_per_frame: 1, fps: 12 });
    check(rate > 20, 'only ' + rate + ' steps per second');
    return Math.round(rate) + ' steps per second (80 x 80 nodes)';`,

  'a large model stays in step with the page': `
    await open('start:flocking'); const large = structuredClone(s.doc.value); large.model.space.dims = [1000, 1000];
    s.doc.value = large; c.pushDocument({ restart: true }); await settled(); await until(() => s.frame.value?.run === s.info.value.run);
    let pictures = 0; const end = c.onEveryFrame(() => { pictures += 1; });   // each step takes longer than a picture may: the model never rests
    c.setSpeed({ steps_per_frame: 1, fps: 60 }); await c.play(); await pause(12000);
    const [from, had] = [s.status.value.step, pictures]; await pause(5000); const made = s.status.value.step - from, shown = pictures - had;
    const last = s.status.value.step, asked = performance.now(); await c.pause(); const late = performance.now() - asked, more = s.status.value.step - last;
    end(); c.setSpeed({ steps_per_frame: 1, fps: 12 }); await open('start:flocking');
    check(made > 2, 'only ' + made + ' steps in 5 s'); check(shown >= made / 2, 'only ' + shown + ' pictures of ' + made + ' steps'); check(more <= 4, 'a pause took ' + more + ' steps');
    return shown + ' pictures of ' + made + ' steps, a pause takes ' + Math.round(late) + ' ms (1000 x 1000 nodes)';`,

  'a rule in Python is written and runs': `
    await open('start:diffusion'); s.showRules?.();
    rules.addPythonRule(own.pythonRules().templates[0]); await settled();
    const area = await until(() => document.querySelector('.py-code textarea')), before = s.frame.value.counts.reduce((sum, n) => sum + n, 0);
    await pause(500);   // the editor takes over the code of the document once it is drawn
    const code = (line) => ['@interaction(kind="birth_death", families=["classical", "nove"])', 'def shrink(state, rate=0.5):', '    """Cells die."""', '    ' + line, ''].join('\\n');
    type(area, code('state.remove_cels(rate)')); await pause(100); await press('.blk-head button', 'Run');
    await until(() => document.querySelector('.py-state.error'));
    type(area, code('state.remove_cells(rate)')); await pause(100); await press('.blk-head button', 'Run');
    await until(() => document.querySelector('.py-state.ok')); await settled();
    const rule = s.info.value.operators.at(-1); check(rule.compiled, 'not compiled: ' + rule.reason);
    await steps(3); const after = s.frame.value.counts.reduce((sum, n) => sum + n, 0);
    check(after < before / 4 && after > before / 16, before + ' cells became ' + after);
    s.setUi({ screen: 'model', builder: null });
    return before + ' cells, ' + after + ' after 3 steps with half of them dying';`,

  'a comparison runs, and the model goes on': `
    await open('start:flocking'); await c.play();
    s.setUi({ right: true }); await press('button', 'Compare parameter values'); await press('.sweep-form button', 'Run 30');
    const begin = performance.now(), { job } = await load('plots/sweepjob.js');
    await until(() => job.value?.rows.length > 2, 100000); const step = s.status.value.step; await pause(300);
    check(s.status.value.step > step, 'the model stood still');
    await until(() => job.value.state !== 'running', 200000); check(job.value.state === 'done' && !job.value.failed, JSON.stringify(job.value));
    const seconds = (performance.now() - begin) / 1000; await until(() => document.querySelector('.sweep-figure polygon'));
    const { name, text } = await saved(() => press('.sweep-foot a', 'Table')), rows = text.trim().split('\\n');
    check(rows.length === 31 && rows[0].includes('backend') && rows[1].includes('lgca_core'), text.slice(0, 300));
    await c.pause(); s.setUi({ dialog: null });
    return '30 runs of 100 steps in ' + seconds.toFixed(1) + ' s, ' + name;`,

  'saving works': `
    await open('start:epidemic'); await steps(5);
    s.editRule(s.rules.value[0]._id, 'Change', (rule) => { const { values } = rule.parameters; values[Object.keys(values)[0]] = 0.125; }); await settled(); await steps(5);
    const project = await saved(() => actions.saveProject()), content = JSON.parse(project.text);
    check(project.name.endsWith('.biolgca.json') && content.studio.ran.lgca_core && content.studio.ran.steps === 10, project.name);
    const model = await saved(() => actions.saveModel()); check(JSON.parse(model.text).model.description.details.includes('lgca_core'), 'the model file does not say what ran it');
    const script = await actions.pythonScript(true); check(script.text.includes('changes=changes()') && script.text.includes('0.125'), script.text);
    const table = await (await fetch(c.sessionUrl('timeseries.csv'))).text(); check(table.trim().split('\\n').at(-1).startsWith('10,'), table.slice(0, 500));
    const cells = new Uint8Array(await (await fetch(c.sessionUrl('state.npz'))).arrayBuffer()); check(cells[0] === 80 && cells[1] === 75, 'state.npz is no zip file');
    await open('start:flocking'); await actions.openFile(new File([project.text], project.name)); await settled();
    check(s.rules.value[0].parameters.values && JSON.stringify(s.doc.value.model) === JSON.stringify(content.model), 'the project came back as another one');
    return [project.name, model.name, script.name].join(', ');`,

  'nothing went wrong meanwhile': `check(!failures.length, failures.join('; ')); return '';`,
};

// ---------------------------------------------------------------- run them

const site = /^https?:/.test(folder) ? { url: folder, lost: [], close() {} } : await serve(), expected = reference ? JSON.parse(fs.readFileSync(reference, 'utf8')) : null;
let browser, bad = 0;
try {
  browser = await BROWSERS[name]();
  await browser.open(site.url);
  for (const [title, code] of Object.entries(CHECKS)) {
    const begin = Date.now();
    try {
      let answer = await browser.run(TOOLS + code);
      if (answer?.found) {
        const other = expected ? Object.keys(answer.found).filter((id) => answer.found[id].hash !== expected[id]) : [];
        if (other.length) { bad += 1; console.log(`✗ other cells than on the desktop after 20 steps: ${other.join(', ')}`); }
        answer = answer.text + (expected && !other.length ? ', with the same cells as on the desktop' : '');
      }
      console.log(`✓ ${title}${answer ? `: ${answer}` : ''} (${((Date.now() - begin) / 1000).toFixed(1)} s)`);
    } catch (error) { bad += 1; console.log(`✗ ${title}: ${error.message}`); if (title === 'the page starts') break; }
  }
  if (site.lost.length) { bad += 1; console.log(`✗ files that are missing: ${[...new Set(site.lost)].join(', ')}`); }
} finally { await browser?.close(); site.close(); }
console.log(bad ? `${name}: ${bad} failed` : `${name}: all fine`);
process.exit(bad ? 1 : 0);
