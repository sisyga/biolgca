// Python and the running model, in a worker so that the page stays responsive.
const said = (stage, more = {}) => postMessage({ kind: 'progress', stage, ...more });
const connections = new Map();
let python, held = [];

/** A zip file without compression, made here from texts: Python reads its standard library from one. */
function zip(files) {
  const table = Uint32Array.from({ length: 256 }, (_, n) => { for (let k = 0; k < 8; k++) n = n & 1 ? 0xedb88320 ^ (n >>> 1) : n >>> 1; return n; });
  const crc = (bytes) => { let c = -1; for (const b of bytes) c = table[(c ^ b) & 255] ^ (c >>> 8); return (c ^ -1) >>> 0; };
  const encoder = new TextEncoder(), parts = [], index = [];
  let offset = 0;
  const head = (signature, name, data, sum, extra) => {
    const view = new DataView(new ArrayBuffer(extra === null ? 30 : 46)), shift = extra === null ? 0 : 2;
    view.setUint32(0, signature, true); if (shift) view.setUint16(4, 20, true);
    view.setUint16(4 + shift, 20, true); view.setUint16(6 + shift, 0x800, true); view.setUint16(12 + shift, 0x21, true);
    view.setUint32(14 + shift, sum, true); view.setUint32(18 + shift, data.length, true); view.setUint32(22 + shift, data.length, true); view.setUint16(26 + shift, name.length, true);
    if (shift) view.setUint32(42, extra, true);
    return new Uint8Array(view.buffer);
  };
  for (const { path, text } of files) {
    const name = encoder.encode(path), data = encoder.encode(text), sum = crc(data);
    parts.push(head(0x04034b50, name, data, sum, null), name, data);
    index.push(head(0x02014b50, name, data, sum, offset), name);
    offset += 30 + name.length + data.length;
  }
  const size = index.reduce((total, part) => total + part.length, 0), end = new DataView(new ArrayBuffer(22));
  end.setUint32(0, 0x06054b50, true); end.setUint16(8, files.length, true); end.setUint16(10, files.length, true); end.setUint32(12, size, true); end.setUint32(16, offset, true);
  return new Blob([...parts, ...index, end]);
}

/** Python and its packages from plain texts and .wasm files, where no archives are served (build_artifact.py). */
async function unpacked({ pyodide, base, sources, stdlib, compiled }, at) {
  const json = async (name) => (await fetch(new URL(name, base))).json();
  const [library, modules, ...texts] = await Promise.all([json(stdlib), json(compiled), ...sources.map(json)]);
  const binaries = Promise.all(modules.map(async ({ path, file }) => ({ path, data: new Uint8Array(await (await fetch(new URL(file, base))).arrayBuffer()) })));
  said('Files', { ms: at() });
  const { loadPyodide } = await import(new URL('pyodide.mjs', pyodide));
  const py = await loadPyodide({ indexURL: pyodide, stdLibURL: URL.createObjectURL(zip(library)) });
  said('Python', { ms: at() });
  const place = `${py.runPython('import site; site.getsitepackages()[0]')}/`;
  const write = (path, data) => { py.FS.mkdirTree(place + path.slice(0, path.lastIndexOf('/') + 1)); py.FS.writeFile(place + path, data); };
  for (const { path, text } of texts.flat()) write(path, text);
  for (const { path, data } of await binaries) write(path, data);
  py.runPython('import importlib; importlib.invalidate_caches()');
  return py;
}

async function start(config) {
  const t0 = performance.now(), at = () => Math.round(performance.now() - t0);
  const py = await (config.compiled ? unpacked(config, at) : packed(config, at));
  python = py.pyimport('browser');
  said('biolgca', { ms: at() });
  postMessage({ kind: 'ready', ms: at() });
}

async function packed({ pyodide, packages, wheels }, at) {
  const { loadPyodide } = await import(new URL('pyodide.mjs', pyodide));
  const py = await loadPyodide({ indexURL: pyodide });
  said('Python', { ms: at() });
  await py.loadPackage(packages, { messageCallback() {} });
  said('NumPy and SciPy', { ms: at() });
  for (const wheel of wheels) py.unpackArchive(await (await fetch(wheel)).arrayBuffer(), 'wheel');
  py.FS.writeFile('/home/pyodide/browser.py', await (await fetch(new URL('browser.py', self.location))).text());
  return py;
}

// Everything longer than a word passes between Python and here as a view of memory: of what lies above 2 GB, Pyodide's own
// conversions (toJs, to_bytes, a long str) make zeros or an error.
function taken(value) {
  const view = value.getBuffer(), bytes = view.data.slice();
  view.release();
  return bytes;
}

function given(bytes) {
  const room = python._room(bytes.length), view = room.getBuffer();
  view.data.set(bytes);
  view.release();
  return room;
}

const text = (value) => new TextDecoder().decode(taken(value));

async function answer({ id, method, path, query, body }) {
  const buffer = given(new Uint8Array(body || 0));
  const reply = await python.request(method, path, python._dict(JSON.stringify(query)), buffer);
  const [status, headers, content] = [reply.get(0), reply.get(1), reply.get(2)];
  const bytes = taken(content);
  postMessage({ kind: 'answer', id, status, headers: JSON.parse(text(headers)), body: bytes }, [bytes.buffer]);
  for (const one of [headers, content, reply, buffer]) one.destroy?.();
}

function handle(data) {
  if (data.kind === 'request') answer(data);
  else if (data.kind === 'connect') {
    const send = (message, words) => {
      if (words) postMessage({ kind: 'message', socket: data.socket, data: text(message) });
      else { const { buffer } = taken(message); postMessage({ kind: 'message', socket: data.socket, data: buffer }, [buffer]); }
    };
    postMessage({ kind: 'open', socket: data.socket });
    connections.set(data.socket, python.Connection(data.key, send));
  } else if (data.kind === 'send') connections.get(data.socket).receive(data.data);
}

onmessage = ({ data }) => {
  if (data.kind === 'start') start(data).then(() => { held.forEach(handle); held = null; }, (error) => postMessage({ kind: 'failed', message: String(error?.stack || error) }));
  else if (held) held.push(data);
  else handle(data);
};
