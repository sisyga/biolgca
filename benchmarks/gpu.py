"""Time per step of the examples of biolgca Studio on large lattices, on the graphics card and in the compiled core.

    uv run python benchmarks/gpu.py                      # all examples at about 1,000,000 nodes
    uv run python benchmarks/gpu.py flocking --nodes 40000 --backends gpu fast

The start of an example is repeated until the lattice has about the size asked for. The first steps, which record the
rules and compile the shaders, are not counted. "read back": bringing all arrays of the model up to date once.
"""

from __future__ import annotations

import argparse
import time
import warnings
from dataclasses import replace

import numpy as np


def enlarged(spec, nodes):
    """The model on a lattice of about ``nodes`` nodes, with its start and its fields repeated."""
    dims = tuple(np.atleast_1d(spec.space.dims))
    times = max(1, round((nodes / np.prod(dims)) ** (1 / len(dims))))

    def tiled(values):
        return np.tile(values, (times,) * len(dims) + (1,) * (np.ndim(values) - len(dims))) if np.shape(values)[:len(dims)] == dims else values

    start = tiled(spec.state.nodes) if spec.state.nodes is not None else None
    # traits with a value for every cell of the start go on from the beginning
    traits = {name: np.resize(values, int(start.sum())) if start is not None and np.shape(values) == (int(spec.state.nodes.sum()),) else values
              for name, values in (spec.state.traits or {}).items()}
    state = replace(spec.state, nodes=start, traits=traits,
                    fields={name: values if isinstance(values, dict) else tiled(values) for name, values in spec.state.fields.items()})
    return replace(spec, space=replace(spec.space, dims=tuple(int(n) * times for n in dims)), state=state)


def measured(spec, backend, seconds=0.5, after=0):
    """After ``after`` steps on the card: milliseconds per step, of the first steps, and to read everything back; cells at the end; why it did not run on the card."""
    from lgca.model import build_model

    model = build_model(spec, backend="gpu" if after else backend)
    if after:
        model.advance(after)
        model.use_backend(backend)
    own, start = model.backend, time.perf_counter()

    def run(steps):
        begin = time.perf_counter()
        own.advance(model, steps, sync=False)
        return time.perf_counter() - begin

    model.advance(1)
    run(1)
    first, steps = time.perf_counter() - start, 1
    while (spent := run(steps)) < seconds / 2 and steps < 5000:
        steps = min(4 * steps, max(steps + 1, int(steps * seconds / max(spent, 1e-4))))
    spent = min(spent, run(steps))
    begin = time.perf_counter()
    own.export()
    back = time.perf_counter() - begin
    refusal = getattr(own, "refusal", None) or own.unsupported or "; ".join(row["reason"] for row in own.report() if not row["compiled"])
    return 1000 * spent / steps, 1000 * first, 1000 * back, refusal, int(model.lgca.cell_density[model.lgca.nonborder].sum())


def main(arguments=None):
    from lgca.studio import gallery

    warnings.simplefilter("ignore")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("examples", nargs="*")
    parser.add_argument("--nodes", type=int, default=10 ** 6)
    parser.add_argument("--backends", nargs="+", default=["gpu", "fast"])
    parser.add_argument("--seconds", type=float, default=0.5)
    parser.add_argument("--after", type=int, default=0, help="steps on the card before, so that a population has grown")
    options = parser.parse_args(arguments)
    rows = []
    for entry in gallery.gallery():
        if options.examples and not any(own in entry["id"] for own in options.examples):
            continue
        spec = enlarged(gallery.load(entry["id"]), options.nodes)
        for backend in options.backends:
            try:
                step, first, back, refusal, cells = measured(spec, backend, options.seconds, options.after)
            except Exception as error:  # noqa: BLE001 - the other examples go on
                rows.append((entry["id"], backend, f"{type(error).__name__}: {error}"[:300]))
            else:
                rows.append((entry["id"], backend, spec.space.dims, cells, round(step, 3), round(first), round(back, 1), refusal or ""))
            print(*rows[-1], sep=" | ", flush=True)
    return rows


if __name__ == "__main__":
    main()
