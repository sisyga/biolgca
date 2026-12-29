// For the page of biolgca Studio: a worker with its Python, and the files of another commit on top, to try the graphics card.
// const lab = await gpuLab(commit, files); await lab.run('python code')
globalThis.gpuLab = async (commit, files, stub = true) => {
  const base = new URL('.', location.href).href;
  const source = `
    const base = ${JSON.stringify(base)}, raw = 'https://raw.githubusercontent.com/sisyga/biolgca/${commit}/';
    let py; const lines = [], config = ${JSON.stringify(window.studioBrowser)};
    const text = async (url) => { const r = await fetch(url); if (!r.ok) throw new Error(url + ' ' + r.status); return r.text(); };
    async function start(files) {
      const { loadPyodide } = await import(base + 'py/pyodide.mjs');
      py = await loadPyodide({ indexURL: base + 'py/', stdout: (line) => { lines.push(line); }, stderr: (line) => { lines.push(line); } });
      await py.loadPackage(config.packages, { messageCallback() {} });
      for (const wheel of config.wheels) py.unpackArchive(await (await fetch(new URL(wheel, base))).arrayBuffer(), 'wheel');
      const place = py.runPython('import site; site.getsitepackages()[0]') + '/';
      for (const file of files) { const to = place + file; py.FS.mkdirTree(to.slice(0, to.lastIndexOf('/'))); py.FS.writeFile(to, await text(raw + file)); }
      ${stub ? "py.runPython('import sys, types; sys.modules[\"lgca_core\"] = types.SimpleNamespace(INTERFACE=3, __version__=\"none\")');" : ''}
    }
    onmessage = async ({ data }) => {
      try {
        if (data.files) { await start(data.files); postMessage({ id: data.id, lines: ['ready'] }); return; }
        if (data.peek) { postMessage({ id: data.id, lines: lines.slice() }); return; }
        lines.length = 0;
        const result = await py.runPythonAsync(data.code);
        postMessage({ id: data.id, lines: lines.slice(), result: String(result) });
      } catch (error) { postMessage({ id: data.id, lines: lines.slice(), error: String(error) }); }
    };`;
  const worker = new Worker(URL.createObjectURL(new Blob([source], { type: 'text/javascript' })), { type: 'module' });
  const waiting = new Map(); let count = 0;
  worker.onmessage = ({ data }) => { waiting.get(data.id)?.(data); waiting.delete(data.id); };
  worker.onerror = (event) => { for (const own of waiting.values()) own({ error: event.message }); };
  const send = (message) => new Promise((resolve) => { waiting.set(++count, resolve); worker.postMessage({ ...message, id: count }); });
  const first = await send({ files });
  return { worker, first, run: (code) => send({ code }), peek: () => send({ peek: true }) };
};
