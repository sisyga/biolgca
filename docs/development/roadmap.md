# Roadmap

Status: 2026-12-23. The open work and the decisions that hold. What was done,
and why, is in the archived plans and reviews ([archive/](archive/README.md));
the history of every note is in git.

Keep this file short: when an item is done, delete it here and record the
user-facing change in `CHANGELOG.md`; put a long design or review in its own
file and archive it when its work is done.

## Where the project stands

The usability plan of 23 September (phases 0 to 4) and the architecture plan of
the 30 September review are done, apart from the items below:

- Rules are decorated functions of a `LatticeState`, the same for all model
  families; `get_lgca` names are stacks of these rules.
- Models are `ModelSpec`s: saved as JSON/YAML, swept (`lgca.study.sweep`, the
  `biolgca` CLI), explored live (`lgca.explore`), changed while running
  (`CompiledModel.reconfigure`), with provenance in their metadata.
- Rules keep the contract of their kind (`ContractWarning`), steps are applied
  as a whole or not at all, failed runs keep what they recorded.
- Fields (`pde`): explicit, implicit and steady solvers; saturating uptake and
  reactions by Newton's method.
- The model zoo has eight entries; tutorials 1 to 8; CI on Linux, Windows and
  macOS.

## Open

### Release and distribution (when the user decides to publish)

- Versions from git tags (the version is still set in `pyproject.toml`).
- After a PyPI release, install `biolgca` from PyPI in the install cell of
  the notebooks (since the 2026-10-23 merge into `master`, their Colab badges
  and install cells point at `master`).
- Check `lgca.explore` by hand in Colab and VS Code (so far only in a Jupyter
  kernel through nbclient).

### Features for later

- Fields, each when an application needs it (compared with Morpheus 2.4.1,
  which has the first three): diffusion that varies in space or with the
  cells; a prescribed flux and boundary values that vary in space and time;
  one condition per side on hexagonal lattices; fields on a finer grid than
  the lattice; fixed values at interior nodes (vessels); a helper for
  physical units. Not planned: irregular domains (they would need walls for
  the cells too) and VTK export.

- biolgca Studio ([studio.md](studio.md)): try it in Firefox and Safari, on
  a touch screen and with a real graphics card (so far only headless Chromium
  with software rendering); measurements of one's own, built from blocks like
  the rules.

- Compiled core (`architecture.md`, "Compiled core"). To release it: a trusted publisher for the project `biolgca-core` on
  PyPI (repository `sisyga/biolgca`, workflow `core-wheels.yml`, environment `pypi`), then the tag `core-v0.2.0`, and the
  version of biolgca with the extra `fast` after that. With the release of 3.0, publish the page of Studio from `master`
  (`.github/workflows/pages.yml` says how), and take "Version 3.0, before its release" out of README.md and
  getting_started.rst, and the notes on the preview out of studio.rst and running_faster.rst. Rules that a student may write and that still run in NumPy, in
  the order of their use: one random number for the whole lattice, `np.roll` along the lattice, `np.interp` and long
  tables read with the state, `values[cells.node] += ...`, `np.array([a, b])` of arrays of the state; the inflow
  boundary. Not tried: ARM, Safari on a Mac or iPhone.
- From a test as a student with new projects (2026-12-28): a measure of the position of the front in Studio (the number of
  cells misleads in questions about invasion); a warning for a rule that returns an array and changes nothing; the name of
  the term, not of the reorientation, where the report says why NumPy runs it; the shape of fields checked when a model is
  built; numbers inside responses (Hill and others) in Studio's comparisons.

### Optional engineering (when profiling or users ask)

- Field solver, direct backend: a chord finishing step and SuperLU's
  `MMD_AT_PLUS_A` ordering (measured: halves the cost of boundary-dominated
  steady fields; 1.45 to 3.4x faster factorizations).
- Field solver: `reaction(derivative=..., monotone=...)` so that reactions
  known to be monotone get full Newton steps (self-enhancing reactions now
  converge at Picard's rate: a logistic step from 0.1 takes 19 of the 20
  allowed iterations); skip the error estimate where the floor is active
  everywhere; the BDF/Radau Jacobian of the explicit solver still uses a
  reaction's loss rate, not its derivative.
- Contracts of class-based operators: fingerprints before and after each
  operator under `strict_contracts()` (20 to 26 % of a step), once third-party
  operators exist.
- Read-only arrays and frozen containers in `model.spec`.
- Checkpoints: `CompiledModel.checkpoint()`/`restore()` on the step
  transaction, an NPZ checkpoint of identity-based states, the Explorer's
  trial step as a rolled-back step instead of a deep copy.

### From the AI-coding audit (2026-10-22)

- `ModelSpec` with explicit `nodes`: check the channel count against the
  geometry and `restchannels` before building (now the nodes win silently).
- A warning category of its own for setup adjustments that keep results
  correct (the NoVE-IB rest channel), so tests can make it strict.
- One table of geometry aliases: `get_lgca` keeps its own copy of
  `model._GEOMETRY_ALIASES`.
- A `TraitRecorder` for trait values or summaries per recorded step.
- JOSS: a Zenodo DOI (the maintainer enables Zenodo and creates the
  release).

### From the bug hunt (2026-12-23)

Decisions for the maintainer; details and numbers are in
[the report](archive/reviews/2026-12-23-bug-hunt.md), "Left for the maintainer".

- Random starts with a capacity above `K` differ between models with and without
  identities.
- Tests for Mayavi (3D plots) are missing; they were not run.

## Decisions that hold

- Relative density is the cells at a node over `state.capacity` for the
  density cue, `resting` and `go_or_rest`; only `go_or_grow.switch` uses K
  with volume exclusion and no `StateSpec.capacity`, because its two species
  share the node's channels (2026-10-23).

- The sole author of the software (CITATION.cff, pyproject, the JOSS paper)
  is Simon Syga; earlier contributors are named in the README's
  Acknowledgements, @Franzi2729 among them, whose thesis code (2019–2020) is
  legacy and stays off `master`, in the `archive/franzi` tag.

- `get_lgca` is the quick start and runs the standard models (tutorials 1 and
  2); `ModelSpec` follows from tutorial 3. `get_lgca` gets no new names.
- No deprecation release for the legacy interactions: published papers cite
  Zenodo snapshots of the old `master`.
- pandas is a dependency (`sweep`); JupyterLab is the `notebooks` extra.
- Preferred citation: Syga et al. 2026 (EPJ ST); the 2021 paper describes
  BIO-LGCA.
- The species axis is internal; public shapes stay backward compatible. The
  kind that changes species or traits is `phenotype_switch`; operators run in
  the order they are listed; Boltzmann sampling is the default for
  reorientation, not a requirement; species are not tied to channels.
- 3D models are explored with Matplotlib, not Mayavi.
- Not on the active track (2026-10-01): a theory module (`lgca.theory`,
  mean-field equations and linear stability next to simulations) and a course
  pack of exercises.
- Consecutive `pde` operators update their fields simultaneously, as a
  Morpheus `System` does (`field_updates="simultaneous"`, the default);
  `"sequential"` keeps operator splitting in the listed order.
- Registered operators have one form in a spec, their mapping; operator
  objects remain for class-based operators that are not registered, and for
  objects that hold more than their name and parameters or that another
  object refers to.
- The compiled core is optional, NumPy stays the default and the reference. A seed may give another run in the core than in
  NumPy, with the same statistics (2026-12-27).
- Rules built in Studio are data, not code: a block program in the parameters
  of a registered operator (`lgca.blocks`), so that model files never run
  code. The Python shown for a rule is the source that runs (2026-12-23).
- Input files: a model made in Python finds them as `np.load` does; with
  `resource_base` (model files, the `biolgca` command) relative paths must
  stay inside it unless `trusted_paths=True`.
- The 30 September decisions (contracts and enforcement, rollback, templates,
  Newton, provenance) are summarized in `AGENTS.md` under "Design rules"; the
  measurements behind them are in
  [the archived proposals](archive/reviews/2026-09-30-architecture-proposals.md).
