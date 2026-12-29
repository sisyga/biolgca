// Stands in for the server: requests to /api/, the WebSocket and downloads of the page, answered by worker.js.
(() => {
  const config = window.studioBrowser, base = new URL('.', document.baseURI).href, realFetch = window.fetch.bind(window);
  // a page in a sandbox may have no storage; the interface expects one
  for (const name of ['localStorage', 'sessionStorage']) {
    try { window[name].setItem('studio.probe', '1'); window[name].removeItem('studio.probe'); } catch {
      const store = new Map();
      Object.defineProperty(window, name, { value: { getItem: (key) => store.get(key) ?? null, setItem: (key, value) => { store.set(key, String(value)); }, removeItem: (key) => { store.delete(key); } } });
    }
  }
  /** A worker with Python and biolgca: `ask` stands for a request to the server, `tell` for a message of a WebSocket. */
  class Python {
    constructor(news = () => {}) {
      this.requests = new Map(); this.worker = new Worker(new URL('worker.js', base), { type: 'module' });
      this.ready = new Promise((resolve, reject) => {
        const failed = (message) => { news({ kind: 'failed', message }); reject(new Error(message)); };
        this.worker.onerror = (event) => failed(`Python could not start: ${event.message || 'the worker was refused'}`);
        this.worker.onmessage = ({ data }) => {
          if (data.kind === 'answer') { this.requests.get(data.id)(data); this.requests.delete(data.id); return; }
          if (data.kind === 'ready') resolve(); else if (data.kind === 'failed') { failed(data.message); return; }
          news(data);
        };
      });
      this.ready.catch(() => {});   // told by `news`, or by who waits for it
      this.tell({ kind: 'start', ...config, base, pyodide: new URL(config.pyodide, base).href, wheels: config.wheels?.map((wheel) => new URL(wheel, base).href) });
    }
    tell(message) { this.worker.postMessage(message); }
    ask(method, path, query = {}, body = null) {
      const id = (counter += 1);
      return new Promise((resolve) => { this.requests.set(id, resolve); this.tell({ kind: 'request', id, method, path, query, body }); });
    }
  }

  const sockets = new Map(), timing = window.studioTiming = {};
  let counter = 0, stage = 'Loading Python; the first visit downloads it and takes longer…';
  const show = (text) => { stage = text; const place = document.querySelector('.starting span'); if (place && place.textContent !== text) place.textContent = text; };
  const waiting = setInterval(() => show(stage), 200);   // the page writes its own words there when it starts
  const python = new Python((data) => {
    if (data.kind === 'progress') { timing[data.stage] = data.ms; show(`${data.stage} loaded…`); }
    else if (data.kind === 'ready') { timing.ready = data.ms; clearInterval(waiting); }
    else if (data.kind === 'failed') { console.error(data.message); show(data.message); }
    else if (data.kind === 'open') { const socket = sockets.get(data.socket); socket.readyState = 1; socket.onopen?.({}); }
    else if (data.kind === 'message') sockets.get(data.socket).onmessage?.({ data: data.data });
  });

  // Comparisons get a worker of their own, so that the model on the stage goes on at its speed. It takes about 400 MB,
  // which a phone or tablet does not have for one page: there, comparisons and the model take turns in one worker.
  const REST = 60000;   // ms after which a worker without work is given up
  let roomy = !matchMedia('(pointer: coarse)').matches && (navigator.deviceMemory ?? 8) >= 4 && (navigator.hardwareConcurrency ?? 4) > 2;
  let second = null, resting = 0;
  const kept = new Map();   // finished comparisons of a worker that is gone: path -> answer
  const owners = new Map();   // id of a comparison -> its worker
  /** Called when the window for comparisons opens: Python takes some seconds to start. */
  window.studioPrepare = () => { if (roomy) { clearTimeout(resting); second ??= new Python(); rest(); } };
  function rest() { clearTimeout(resting); resting = setTimeout(giveUp, REST); }
  async function giveUp() {
    const mine = second, ids = [...owners].filter(([, owner]) => owner === mine).map(([id]) => id);
    for (const id of ids) {
      const answer = await mine.ask('GET', `sweep/${id}`);
      if (JSON.parse(new TextDecoder().decode(answer.body)).state === 'running') { rest(); return; }
      kept.set(`sweep/${id}`, answer); kept.set(`sweep/${id}.csv`, await mine.ask('GET', `sweep/${id}.csv`));
    }
    if (second !== mine) return;
    second = null; mine.worker.terminate(); ids.forEach((id) => owners.delete(id));
  }
  async function startSweep(body) {
    let worker = python;
    if (roomy) {
      window.studioPrepare(); clearTimeout(resting);
      try {
        await second.ready; worker = second;
        const text = new TextDecoder().decode(body);
        if (text.includes('"$array"')) {   // the first worker has the arrays that the document names; a project file holds them
          const project = await python.ask('POST', 'export/project', {}, new TextEncoder().encode(JSON.stringify({ document: JSON.parse(text).document })));
          if (project.status === 200) await worker.ask('POST', 'open', { name: 'arrays.biolgca.json' }, project.body);
        }
      } catch (error) { console.warn('no second worker', String(error)); roomy = false; second = null; worker = python; }
    }
    const answer = await worker.ask('POST', 'sweep', {}, body);
    if (answer.status === 200) owners.set(JSON.parse(new TextDecoder().decode(answer.body)).id, worker);
    if (worker === second) rest();
    return answer;
  }
  const answered = (method, path, query, body) => {
    if (path === 'sweep') return startSweep(body);
    return (method === 'GET' && kept.get(path)) || (owners.get(/^sweep\/(\w+)/.exec(path)?.[1]) ?? python).ask(method, path, query, body);
  };

  window.fetch = async (target, options = {}) => {
    const address = new URL(typeof target === 'string' ? target : target.url, 'https://studio.invalid/');
    if (!address.pathname.startsWith('/api/')) return realFetch(target, options);
    const body = options.body === undefined ? null : new Uint8Array(await new Response(options.body).arrayBuffer());
    return new Promise((resolve, reject) => {
      options.signal?.addEventListener('abort', () => reject(new DOMException('aborted', 'AbortError')));
      answered(options.method || 'GET', decodeURIComponent(address.pathname.slice(5)), Object.fromEntries(address.searchParams), body)
        .then((answer) => resolve(new Response(answer.body, { status: answer.status, headers: answer.headers })), reject);
    });
  };
  window.WebSocket = class {
    static OPEN = 1;
    constructor(address) {
      this.readyState = 0; this.id = (counter += 1); sockets.set(this.id, this);
      python.tell({ kind: 'connect', socket: this.id, key: new URL(address).searchParams.get('session') });
    }
    send(data) { python.tell({ kind: 'send', socket: this.id, data }); }
    close() { this.readyState = 3; }
  };

  // Downloads: a claude.ai artifact has a function for them, other pages use a link.
  async function save(blob, name) {
    const service = await window.claude?.use?.('downloads');   // asked for at the click: `claude` can come after this script
    // it takes a list of file types without .py and .npz: a script goes as text, and an .npz file is a zip file, which numpy.load also reads by this name
    const filename = name.replace(/\.py$/, '.py.txt').replace(/\.npz$/, '.npz.zip');
    if (service) { await service.save({ filename, data: blob }).catch((error) => console.warn('not saved', String(error?.message || error))); return; }
    const link = Object.assign(document.createElement('a'), { href: URL.createObjectURL(blob), download: name });
    link.click(); setTimeout(() => URL.revokeObjectURL(link.href), 10000);
  }
  window.studioSave = save;   // called by saveBlob of connection.js
  addEventListener('click', async (event) => {
    const link = event.target.closest?.('a[download]');
    if (!link || !link.getAttribute('href')?.startsWith('/api/')) return;
    event.preventDefault();
    const answer = await window.fetch(link.getAttribute('href'));
    if (answer.ok) save(await answer.blob(), /filename="([^"]+)"/.exec(answer.headers.get('Content-Disposition'))[1]);
  }, true);
})();
