# biolgca-core

The compiled core of [biolgca](https://github.com/sisyga/biolgca), a Python library for lattice-gas cellular
automata in biology. biolgca records the rules of a model as a program of simple operations and hands it to this
package (`import lgca_core`), which runs it on all nodes of the lattice. It has no interface of its own for users.

```bash
pip install "biolgca[fast]"
```

```python
result = run_model(spec, backend="fast")
```

[Run models faster](https://biolgca.readthedocs.io/en/latest/how_to/running_faster.html) in the documentation of
biolgca explains which rules the core runs.

There are wheels for Python 3.11 and newer on Linux and macOS (x86-64 and ARM) and on Windows (x86-64). Elsewhere pip
builds the core from source, which needs [Rust](https://rustup.rs) 1.85 or newer.

## Development

In a clone of biolgca, `uv sync --extra fast` builds the core and installs it next to biolgca, and builds it again when
its source has changed. In this directory:

```bash
cargo test                                  # the tests of the core itself
cargo clippy --all-targets -- -D warnings
uvx maturin build --release --out dist      # a wheel
```

The tests of biolgca that use the core are `tests/fast*_test.py`; they are skipped where it is not installed.
`benchmarks/backend_agreement.py` compares many runs of the core with runs in NumPy, and `benchmarks/backends.py` measures
the time of a step. How rules become programs is described in `docs/development/architecture.md` ("Compiled core").

`browser/README.md` shows how to build the core for Pyodide, the Python of the browser.

### Release

1. Set the version in `Cargo.toml` and `pyproject.toml`, and run `cargo check`, which writes it into `Cargo.lock`.
   A change of what Python and the core exchange also raises the number of the interface on both sides (`INTERFACE`
   in `src/lib.rs` and `lgca/fast/engine.py`) and the range of versions in the extra `fast` of biolgca's
   `pyproject.toml`.
2. Push the tag `core-v<version>`. The workflow `core-wheels.yml` builds the wheels and the source distribution and,
   after approval, uploads them to PyPI. (A release on GitHub is not needed: those are for biolgca, whose workflow
   `publish.yml` they start.)
3. Release the version of biolgca that needs the new core after that.
