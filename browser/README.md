# biolgca Studio without a server (prototype)

Python (Pyodide 314.0.8) and the compiled core run in a web worker of the page; the interface's own files are unchanged except
for addresses, one hook for saving files, and fixes for phones (`phone.css` and a line in `store.js`, see `build.py`).

- `browser.py`: what `lgca/studio/server.py` does, without tornado and threads. It allows rules written in Python.
- `worker.js` loads Python; `bridge.js` replaces `fetch('/api/')`, `WebSocket` and downloads in the page.
- `build.py` makes a static site; `build_artifact.py` turns it into files that a claude.ai artifact serves (no `.zip`,
  `.whl` or `.py`; `mods.json`, made by `rec.mjs`, lists the modules that all examples use).

```bash
# the core for the browser: Rust with the target wasm32-unknown-emscripten, emsdk 5.0.3, maturin; from rust/
export MATURIN_PYEMSCRIPTEN_PLATFORM_VERSION=2026_0
CARGO_PROFILE_RELEASE_PANIC=abort RUSTFLAGS="-C link-arg=-sSIDE_MODULE=2 -C target-feature=+simd128" \
    maturin build --release --target wasm32-unknown-emscripten -i python3.14 -o CORE
# the site; PYODIDE is the unpacked pyodide-314.0.8.tar.bz2 of the GitHub release
uv build --wheel -o WHEEL
python browser/build.py . PYODIDE WHEEL/biolgca-*.whl CORE/lgca_core-*.whl SITE
python browser/build_artifact.py SITE PYODIDE browser/mods.json ARTIFACT
```
