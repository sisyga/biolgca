# biolgca Studio without a server

The interface of `biolgca studio` as a folder of static files. Python (Pyodide 314.0.8) and the compiled core run in a
web worker of the page. The files of the interface are those of `lgca/studio/static/`; only their addresses change.

```bash
python browser/build.py OUT              # makes OUT/site; says what is missing, and how to get it
python browser/build.py OUT --install    # gets it: Pyodide, emsdk (together 2.1 GB), the Rust target
python -m http.server -d OUT/site        # to look at it
```

The build needs `uv`, `git` and Rust (`rustup`). What it downloads goes to `--tools FOLDER`, or to the folder in the
variable `BIOLGCA_BROWSER_TOOLS`, by default `~/.cache/biolgca-browser`. The versions of emsdk and Python are those that
Pyodide names; for another Pyodide change `PYODIDE` in `build.py`. `--artifact` also makes `OUT/artifact` (needs `node`),
for a place that serves no `.zip`, `.whl` and `.py` files, such as an artifact of claude.ai: the archives are unpacked
into files that it does serve, without the modules that no example uses.

| File | Content |
| --- | --- |
| `build.py` | the build |
| `browser.py` | in the worker: what `lgca/studio/server.py` does, without tornado and threads. It allows rules written in Python |
| `worker.js` | loads Python and calls `browser.py` |
| `bridge.js` | in the page: replaces `fetch('/api/…')`, `WebSocket` and downloads |
| `modules.mjs` | runs all examples in Node and lists the modules that they use, for `--artifact` |
| `tests/` | checks in real browsers; `studio_page.js` puts the files of a branch on top of the published page, to try them on another computer |

A comparison of parameter values runs in a second worker, so that the model on the stage goes on at its speed. It takes
about 300 MB, and is closed after a minute without work. Phones and tablets do without it: there the model and the
comparison take turns.

The graphics card runs a model if the browser has WebGPU and can make Python wait for it (WebAssembly's stack switching).
While Python waits, other messages come in: everything that uses a model holds the lock `models` in `browser.py`.

Everything longer than a word goes between Python and JavaScript as a view of memory (`taken` and `given` in `worker.js`,
`lgca/gpu/card.py`). Pyodide's own conversions of `bytes` and `str` fail for what lies above 2 GB, which large lattices reach.

## The published page

`.github/workflows/pages.yml` builds the page from every push to the branch `develop`, runs the checks below in Chromium,
publishes it at <https://sisyga.github.io/biolgca/> and runs them again there. `--label 'TEXT: TIP'` is the mark beside the
name in the top bar, which says that the page is a preview.

## Checks

```bash
python browser/tests/reference.py REFERENCE.json              # what the examples do on this machine; needs lgca_core
node browser/tests/check.mjs OUT/site chromium REFERENCE.json
node browser/tests/check.mjs OUT/site firefox REFERENCE.json
xvfb-run -a node browser/tests/check.mjs OUT/site webkit REFERENCE.json
```

Instead of the folder, `check.mjs` also takes the address of a published page. The checks start the page, run all
examples and compare the cells with those of the reference, write a rule in Python, run a comparison, and save and
open files. Chromium runs through the npm package `playwright`, Firefox needs `geckodriver`, and WebKit is WebKitGTK
(package `webkit2gtk-driver` of Debian and Ubuntu). Safari itself has to be tried on a Mac or iPhone.

The core of the browser is built from the same Rust code as the one of the desktop, and gives the same run for the same
seed; the comparison with the reference checks this for 20 steps of every example.
