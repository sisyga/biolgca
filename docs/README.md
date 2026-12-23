# Building the biolgca documentation

The documentation source is in [`source/`](source/). It uses Sphinx and
MyST-NB. The tutorial notebooks in [`source/tutorials/`](source/tutorials/)
are committed without outputs and executed from clean kernels in every build.
The zoo and example notebooks ([`source/zoo/`](source/zoo/),
[`source/examples/`](source/examples/)) run for minutes; they are committed
with their outputs, which the build renders without running them.

From the repository root (`uv sync` installs the documentation tools as part of
the default `dev` group):

```bash
uv sync
uv run python docs/build.py                 # runs the tutorials (a few minutes)
uv run python docs/build.py --no-notebooks  # renders all notebooks without running them (under a minute)
uv run python docs/build.py --execute-all   # also runs the zoo and example notebooks
```

The build writes HTML to `docs/_build/html`. It removes stale autosummary and
HTML output first, treats Sphinx warnings as errors, and fails on notebook cell
exceptions.

The build also puts a [JupyterLite](https://jupyterlite.readthedocs.io/) site into
`docs/_build/html/lite`, with a copy of every notebook and a wheel of the working
tree, and a button "Try it in your browser" on the page of each notebook
([`lite.py`](lite.py); it needs `uv` on the `PATH`). A notebook gets the button
from its Colab badge, so keep the badge in its first cell. The button does not
work from `file://`; serve the pages instead:

```bash
uv run python -m http.server --directory docs/_build/html
```

The Python in the browser is the Pyodide version of `jupyterlite-pyodide-kernel` in
`uv.lock`. After updating that package, set `PYODIDE_VERSION` in
`.github/workflows/ci.yml` to the same version.

After changing the code of a zoo or example notebook, or the code it runs,
regenerate its saved outputs and commit them:

```bash
uv run python docs/execute_notebooks.py [<notebook>]
```

Run only the tests of the documentation with:

```bash
uv run pytest -q tests/docs_build_test.py tests/docs_snippets_test.py tests/readme_test.py tests/examples_gallery_test.py
```

Historical notebooks live in [`../notebooks/`](../notebooks/); the
documentation build does not run them.
