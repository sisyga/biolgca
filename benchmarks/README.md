# biolgca performance baselines

Run the end-to-end benchmark matrix from the repository root:

```bash
uv run python benchmarks/profiling.py --repeats 3 --output benchmarks/results.json
```

Use repeated `--scenario NAME` options to select a subset. Results include the
seed, lattice dimensions, step count, state family, interaction, Python/NumPy/
biolgca versions, median wall time, and peak Python-tracked memory. Observers
are disabled so the default baseline measures simulation dynamics rather than
trajectory retention.

These are diagnostic baselines, not pass/fail timing tests. Hardware, BLAS,
Python, and NumPy changes can move absolute timings. Compare changes on the
same machine and environment, and preserve scientific invariant/parity tests
before accepting an optimization. The default pytest suite only smoke-tests
the harness and its output schema.

The matrix covers classical volume exclusion, NoVE, identity-based VE,
identity-based NoVE, and multispecies states. It also includes propagation
scenarios for 1-D, square/hex, cubic, and Moore geometries where meaningful.

The ``classical_square_composed_cues`` scenario includes composed nematic and
aggregation terms plus sparse density recording every two steps. Its
``observer_policy`` distinguishes this retained-history benchmark from the
unrecorded dynamics baselines.

`fields.py` times the field solvers of `lgca.fields` (steady with multigrid,
Jacobi CG and SuperLU, saturating uptake, implicit, with and without
advection) against one go-or-grow
step on 100², 200² and 400² lattices, each measurement in a fresh process:

```bash
uv run python benchmarks/fields.py --output fields.json
```

`studio.py` runs the examples of biolgca Studio as its server does and splits the time of a step into the
operators, propagation, measuring, packing and compressing the frame. To judge a change, write the results
before it and compare:

```bash
uv run python benchmarks/studio.py --output before.json
uv run python benchmarks/studio.py start:epidemic --operators --compare before.json
```
