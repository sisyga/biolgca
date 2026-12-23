// Run the test suite under Pyodide, the Python of JupyterLite and of the browser (WebAssembly, 32-bit).
//
//   node tests/pyodide/run_tests.mjs PYODIDE_DIR WHEEL_DIR [pytest arguments]
//
// PYODIDE_DIR: an unpacked Pyodide distribution (pyodide-<version>.tar.bz2 of its GitHub release), with the
// packages that biolgca needs; WHEEL_DIR: the biolgca wheel and the pure-Python wheels that Pyodide does not
// ship (ipywidgets and its own dependencies). The npm package `pyodide` of the same version must be installed
// (npm install --no-save --prefix tests/pyodide pyodide@<version>); the CI job "pyodide" shows all steps. The repository is mounted at /repo, and the tests run there as `python -m pytest` does.
// Afterwards the explorer plays on Pyodide's event loop for a moment, as in a JupyterLite notebook.
import fs from "node:fs";
import path from "node:path";
import { loadPyodide } from "pyodide";

const [pyodideDir, wheelDir, ...pytestArgs] = process.argv.slice(2);
const repo = path.resolve(path.dirname(new URL(import.meta.url).pathname), "..", "..");
const py = await loadPyodide({ indexURL: path.resolve(pyodideDir) + "/" });
await py.loadPackage(["numpy", "scipy", "matplotlib", "pandas", "threadpoolctl", "tqdm", "micropip",
                      "ipython", "pytest", "jsonschema", "pyyaml"]);
py.FS.mkdirTree("/wheels");
for (const name of fs.readdirSync(wheelDir).filter((name) => name.endsWith(".whl"))) {
  py.FS.writeFile(`/wheels/${name}`, fs.readFileSync(path.join(wheelDir, name)));
}
py.FS.mkdirTree("/repo");
py.FS.mount(py.FS.filesystems.NODEFS, { root: repo }, "/repo");
py.globals.set("pytest_args", py.toPy(pytestArgs));
const code = await py.runPythonAsync(`
import os, sys
import micropip

for name in sorted(os.listdir("/wheels")):
    await micropip.install("emfs:/wheels/" + name, deps=False)
os.chdir("/repo")
sys.path.insert(0, "/repo")
import matplotlib
matplotlib.use("Agg")
import pytest

code = int(pytest.main(["-p", "no:cacheprovider", *pytest_args]))

# the explorer's play button: frames run as a task of the event loop (no threads here)
import asyncio
from lgca.explorer import explore
from lgca.model import ModelSpec, SpaceSpec, StateSpec, TimeSpec
from lgca.pipeline import InteractionPipelineSpec

explorer = explore(ModelSpec(space=SpaceSpec(geometry="hex", dims=(20, 20)), state=StateSpec(density=0.3),
                             time=TimeSpec(steps=5, seed=1),
                             dynamics=InteractionPipelineSpec(operators=[{"name": "random_walk"}])), interval=0.0)
explorer.play()
for _ in range(500):
    await asyncio.sleep(0.01)
    if explorer.step >= 5:
        break
explorer.pause()
print(f"explorer on the event loop: {explorer.step} frames played")
if explorer.step < 5 or explorer.last_error is not None:
    print("the explorer did not play", explorer.last_error)
    code = code or 1
code
`);
process.exit(code);
