// Runs every example in Pyodide under Node and writes down which modules Python imported, so that build.py can leave
// out the rest: node modules.mjs PYODIDE WHEEL CORE OUT
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const [pyodide, wheel, core, out] = process.argv.slice(2);
const { loadPyodide } = await import(pathToFileURL(path.join(pyodide, 'pyodide.mjs')));
const py = await loadPyodide({ indexURL: `${pyodide}/` });
await py.loadPackage(['numpy', 'scipy', 'tqdm', 'threadpoolctl'], { messageCallback() {} });
for (const file of [wheel, core]) py.unpackArchive(new Uint8Array(fs.readFileSync(file)), 'wheel');
py.FS.writeFile('/home/pyodide/browser.py', fs.readFileSync(path.join(path.dirname(fileURLToPath(import.meta.url)), 'browser.py'), 'utf8'));
let modules;
try { modules = await py.runPythonAsync(`
import asyncio, json, sys
import browser

async def ask(path, body=None):
    status, _, data = await browser.request("GET" if body is None else "POST", path, {}, b"" if body is None else json.dumps(body).encode())
    assert status == 200, (path, data[:500])
    return data

def tell(kind, **fields):
    answer = session.answer({"type": kind, "id": 1, **fields})
    assert answer["ok"], answer

for path in ("catalogue", "gallery", "lessons", "start"):
    await ask(path)
session = browser.Connection("one", lambda message, text: None).session
for entry in json.loads(await ask("gallery")):
    document = json.loads(await ask("gallery/" + entry["id"]))
    for backend in ("fast", "numpy", "gpu"):
        document["studio"]["backend"] = backend
        tell("sync", document=document, restart=True)
        for _ in range(2):
            session._advance()
    tell("anatomy")
    tell("inspect", node=0)
    for path in ("network", "operators/describe", "export/python", "export/model", "export/project"):
        await ask(path, {"document": document, "session": "one"})
    await ask("session/one/state.npz")
    await ask("session/one/timeseries.csv")
document = json.loads(await ask("gallery/start:flocking"))
beta = document["model"]["dynamics"]["operators"][0]["_id"] + ".parameters.beta"
sweep = json.loads(await ask("sweep", {"document": document, "changes": {beta: [0.2, 1.5]}, "seeds": 2, "steps": 20}))["id"]
while browser.sweeps[sweep].status == "running":
    await asyncio.sleep(0.02)
assert browser.sweeps[sweep].status == "done", browser.sweeps[sweep].error
await ask(f"sweep/{sweep}.csv")
json.dumps(sorted({module.__file__ for module in list(sys.modules.values()) if getattr(module, "__file__", None)}))
`); } catch (error) { console.error(error.message); process.exit(1); }  // else Node shows all of Pyodide
fs.writeFileSync(out, modules);
process.exit(0);
