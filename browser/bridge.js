// Stands in for the server: `fetch('/api/...')`, the WebSocket and downloads of the page, answered by worker.js.
(() => {
  const config = window.studioBrowser, base = new URL('.', document.baseURI).href, realFetch = window.fetch.bind(window);
  // a page in a sandbox may have no storage; the interface expects one
  for (const name of ['localStorage', 'sessionStorage']) {
    try { window[name].setItem('studio.probe', '1'); window[name].removeItem('studio.probe'); } catch {
      const kept = new Map();
      Object.defineProperty(window, name, { value: { getItem: (key) => kept.get(key) ?? null, setItem: (key, value) => { kept.set(key, String(value)); }, removeItem: (key) => { kept.delete(key); } } });
    }
  }
  const worker = new Worker(new URL('worker.js', base), { type: 'module' });
  const requests = new Map(), sockets = new Map();
  let counter = 0;
  const timing = window.studioTiming = {};
  let stage = 'Loading Python; the first visit downloads it and takes longer…';
  const show = (text) => { stage = text; const place = document.querySelector('.starting span'); if (place && place.textContent !== text) place.textContent = text; };
  const waiting = setInterval(() => show(stage), 200);   // the page writes its own words there when it starts
  worker.onerror = (event) => show(`Python could not start: ${event.message || 'the worker was refused'}`);
  worker.onmessage = ({ data }) => {
    if (data.kind === 'progress') { timing[data.stage] = data.ms; show(`${data.stage} loaded…`); }
    else if (data.kind === 'ready') { timing.ready = data.ms; clearInterval(waiting); }
    else if (data.kind === 'failed') { console.error(data.message); show(data.message); }
    else if (data.kind === 'answer') { requests.get(data.id)(new Response(data.body, { status: data.status, headers: data.headers })); requests.delete(data.id); }
    else if (data.kind === 'open') { const socket = sockets.get(data.socket); socket.readyState = 1; socket.onopen?.({}); }
    else if (data.kind === 'message') sockets.get(data.socket).onmessage?.({ data: data.data });
  };
  worker.postMessage({ kind: 'start', ...config, base, pyodide: new URL(config.pyodide, base).href, wheels: config.wheels?.map((wheel) => new URL(wheel, base).href) });

  window.fetch = async (target, options = {}) => {
    const address = new URL(typeof target === 'string' ? target : target.url, 'https://studio.invalid/');
    const at = address.pathname.indexOf('/api/');
    if (at !== 0) return realFetch(target, options);
    const id = (counter += 1);
    const body = options.body === undefined ? null : new Uint8Array(await new Response(options.body).arrayBuffer());
    return new Promise((resolve, reject) => {
      options.signal?.addEventListener('abort', () => reject(new DOMException('aborted', 'AbortError')));
      requests.set(id, resolve);
      worker.postMessage({ kind: 'request', id, method: options.method || 'GET', path: decodeURIComponent(address.pathname.slice(5)), query: Object.fromEntries(address.searchParams), body });
    });
  };
  window.WebSocket = class {
    static OPEN = 1;
    constructor(address) {
      this.readyState = 0; this.id = (counter += 1); sockets.set(this.id, this);
      worker.postMessage({ kind: 'connect', socket: this.id, key: new URL(address).searchParams.get('session') });
    }
    send(data) { worker.postMessage({ kind: 'send', socket: this.id, data }); }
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
  window.studioSave = save;   // called by saveBlob of connection.js, see build.py
  addEventListener('click', async (event) => {
    const link = event.target.closest?.('a[download]');
    if (!link || !link.getAttribute('href')?.startsWith('/api/')) return;
    event.preventDefault();
    const answer = await window.fetch(link.getAttribute('href'));
    if (answer.ok) save(await answer.blob(), /filename="([^"]+)"/.exec(answer.headers.get('Content-Disposition'))[1]);
  }, true);
})();
