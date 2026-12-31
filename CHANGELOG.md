# Changelog

This file records notable user-facing changes. Changes remain under
`Unreleased` until a release version and date are selected.

## Unreleased

New: a compiled core runs the rules of a model, also those you write yourself in Python, several times faster.
NumPy stays the default; models that do not ask for the core give the same numbers as before,
except for one example (see Changed) and one model of the zoo (see Fixed).

### Added

- The compiled core, an optional package written in Rust: `pip install "biolgca[fast]"` and `backend="fast"` in
  `build_model`, `run_model`, `sweep` and `lgca.explore`, or `--backend fast` for `biolgca run`, `sweep` and `validate`.
  - It runs the built-in rules, rules made of blocks and rules written with `@interaction` and `@reorientation_term`
    without a change, on every lattice, with and without volume exclusion: 3 to 11 times faster with 100,000 to
    250,000 cells, 8 to 23 times with 1,000 to 3,500.
  - Identity-based models run in it too: traits, mutations, inheritance, families, and movement that depends on a trait.
  - Several processor cores share a step on lattices with 8192 nodes or more (`threads` in `build_model` and `run_model`,
    `--threads` for `biolgca run`; by default all, up to 8). The result does not depend on their number.
  - Regions of the lattice that are empty, or full with volume exclusion, take little time.
  - It solves the field equations (`pde`): implicit, steady, and the explicit solvers RK45 and RK23, with reactions,
    uptake and flow.
  - What it cannot take over, NumPy runs in the same model; `model.backend.report()` and `biolgca validate` say which
    rules, and why.
  - A seed repeats a run on each backend, but the two draw different random numbers: the same seed gives two runs with the
    same statistics. `benchmarks/backend_agreement.py` checks this for all examples and built-in rules.
  - See [Run models faster](docs/source/how_to/running_faster.rst).
- The graphics card, for large lattices: `pip install "biolgca[gpu]"` and `backend="gpu"`. It runs most built-in rules, rules
  made of blocks and field equations, also with nonlinear reactions, on cards of any maker, also in models with individual cells: traits, mutations and
  families. What it cannot run goes on in the compiled core, and `model.backend.refusal` says why.
  biolgca Studio, also as a web page in browsers with WebGPU, uses the card by itself where it can, else the compiled core,
  else NumPy; *Rules run on* below the speed changes that. If the card fails, the compiled core goes on.
- Lattices of up to 16.7 million nodes in biolgca Studio, for example 4000 × 4000 or 250 × 250 × 250. Large models need
  about a third of the memory, and a message says when one does not fit.
- `CompiledModel.advance(steps)` makes many steps and brings the arrays of the model up to date once.
- The provenance of a run names the backend, the version of the core and what ran each rule. `biolgca run` on the model
  file in a run directory repeats that run with the same backend.
- biolgca Studio:
  - uses the compiled core where it is installed, shows what runs the rules, and lets you choose;
  - comparisons show the mean with its 95 % interval, or every run, for several measures at once;
  - an exported script repeats the run cell by cell, with everything that was changed on the way;
  - fits on phones;
  - comparisons take the probability and the size of mutations.
  - fields can start with one value in an area and another outside it.
- Errors in your own rules, in initializers, fields and the paths of a sweep say what to write instead.
- biolgca Studio as a web page without a server (`browser/`), with the compiled core and a place to write rules in Python.
  One command builds it; it is checked in Chromium, Firefox and WebKit. The branch `develop` is published at
  <https://sisyga.github.io/biolgca/> as a preview.

### Changed

- biolgca Studio: a model keeps its start when you change the lattice, for example from 1D to 3D. One cell in the middle
  became a rod or a wall of cells in 3D, a small colony shrank to a few nodes, drawn cells were scattered over the whole
  lattice, and dense starts filled a 1D lattice completely. Now a seed stays a seed and a front a front, the channels are
  as full as before, drawn cells and fields become simple shapes in the same places, and the first lattice brings back the
  first start. Strips and fronts get a long lattice.
- biolgca Studio: in 3D, arrows show directions, in *Flux* and as "Arrows" in *Configuration*; colour is the strength of the
  net flux, and nodes whose cells rest or balance are grey balls. Before, colours stood for directions next to a flat
  colour wheel, which had no place for up and down, and a weak flux looked like one that points down. 2D is as before.
- `sweep(workers="processes")` or `"threads"` says what the runs share the work with; `backend`, which said this before, now
  names what computes the model. The old values still work and warn.
- The example `custom_rest_or_align` shows how rules are written now: a cue of its own (`@reorientation_term`) next to the
  built-in `polar_alignment`, under one name (`@stack`). The rule has the same probabilities, but the same seed gives
  another random run. `custom.rest_or_align` keeps its name in model files and also works without volume exclusion, with
  several species and with identity-based cells. `RestOrAlignOperator` is gone, and `rest_or_align` now gives an operator
  entry for a model instead of changing an LGCA object.

### Fixed

- The zoo model `phenotypic_plasticity` drew the starting κ of its cells and their first deaths from the same random
  numbers, so that the cells with the lowest κ died in the first step: in 200 runs the mean κ after it was +0.81 instead
  of about 0, and still +1.37 instead of +0.96 after 30 steps. The three regimes stay as they were; the same seed gives
  another run. The same happens in any model whose own starting cells or traits come from `np.random.default_rng(seed)`
  with the `seed` of its `TimeSpec`: use `np.random.default_rng([seed, 1])` for them.

## 2.2.0 (2026-12-23)

New: biolgca Studio, a graphical interface in the browser (`biolgca studio`), and
the notebooks of the documentation run in the browser without an installation.
A bug hunt corrected many problems; some simulations give other results and some
wrong input is refused now, see "Changed".

### Changed

A bug hunt over the whole package in December 2026 corrected more than 150 problems.
This is the summary: first the corrections after which the same script gives
other numbers, then the ones most users can meet. Every change is listed, item
by item, in
[docs/development/archive/reviews/2026-12-23-bug-hunt.md](docs/development/archive/reviews/2026-12-23-bug-hunt.md).

**Simulations that give other results.** All others keep their numbers for the
same seed.

- Random starts with reflecting walls, in models without identities, hold the
  density asked for. The nodes at the walls held up to about 50 % too many
  cells (17 to 45 % in 2D), all moving inwards. The inflow boundary had the
  same error at its right edge.
- Fields with the implicit solver (the default) no longer lose slow uptake,
  secretion or reactions. A step that changed the field by less than about 1e-6
  of its norm did nothing, without a warning: one cell that degrades a matrix
  at a rate of 1e-4 had no effect on 101 x 101 nodes. An implicit step with
  uptake takes longer: 1.2 to 1.8 times for slow diffusion (`D` about 1 in
  lattice units), 2 to 3 times at `D = 50` and about 14 times at `D = 1000`, on
  200 x 200 nodes; there `solver_options={"backend": "amg"}` is faster.
- Fields spread along no-flux walls with the given `D` on Moore and hexagonal
  lattices, and a flow carries them there with its full velocity. In the layer of
  nodes at a wall of the Moore lattice both were 2/3 of that: in a channel of 5 x 5
  nodes the effective `D` was 0.75 of the given one, at 20 x 20 0.93, and 0.95 to
  0.97 on a hexagonal lattice 10 nodes wide.
- `solver="explicit"` is right for fields with small values: its default `atol`
  follows the largest value of the field (it was 1e-6 whatever the unit).
- Reorientation terms scaled by a cell trait (`trait=`, `CellWeights`) in
  identity-based models with volume exclusion reach the Boltzmann distribution
  also in crowded nodes with strong cues. From 4 cells per node on, the scores
  were 2 to 6 % too low at `beta=6`; with a second strong cue, many nodes ended
  in a wrong state. Up to 8 channels (e.g. hexagonal with up to two rest
  channels) are now drawn exactly; for more, `sweeps` says how often every pair
  of a node's channels may swap. All seeded runs with such terms change.
- `resting` with `channels` set to some of the velocity and rest channels counts
  only those, so that a cell alone rests with the given probability.
- `birth_death(crowding=False)` with volume exclusion and several species fills
  all channels if the model sets no capacity (since 2.1.0 it stopped at `K`
  cells of all species together), and constant rates below 1e-4 are drawn with
  double precision.
- Hexagonal lattices no longer depend on whether `r_int` is even or odd; with an
  even one, cells moved to wrong nodes. The default 1 was right.
- `get_lgca(geometry="1d", interaction="chemotaxis")` without `gradient=` is as
  strong as in version 1.0 again. In 2.0 and 2.1 the cells walked almost at
  random on long lattices. In all geometries, the default gradient no longer
  pushes cells off reflecting and absorbing walls, where it was 5 to 50 times too
  steep.
- Models without volume exclusion built from `nodes` without rest channels no
  longer count one rest channel too many in their default capacity.
- Polar and mean alignment are 1 for complete alignment on the Moore lattice too
  (they reached 1.73 and 3), and the mean alignment wraps around along y with the
  inflow boundary. `lgca.cij` has no trace in 1D and 3D.
- `set_interaction(r_b=...)`, also with `kappa` or `theta`, sets the trait of all
  cells of an identity-based model. The cells kept their old values, so a loop
  over parameter values on one model ran the same model every time. A trait that
  is not given returns to its default, as in version 1.0; in 2.0 and 2.1 the cells
  kept theirs. To change another parameter of a population that has evolved, set
  `lgca.interaction_params["r_d"] = 0.1`; such changes are used again.
- The examples `tumour_spheroid` (cells double in the given doubling time; a
  hollow core is no longer filled with oxygen-rich medium) and
  `multispecies_birth_death` (the species compete, as described), and
  `mutational_meltdown` with mutation parameters of your own (its critical size
  follows them).

**Input that is refused now.** It ran before, but not as written.

- Operator entries with keys beside `name` and `parameters`:
  `{"name": "polar_alignment", "beta": 3.0}` ran with the default `beta`. Also
  `operators=[rule]` instead of `[rule()]`.
- Birth and death rates outside 0 to 1, NaN and None; numbers given as text.
  Values that miss 0 or 1 by a rounding error are accepted.
- The inflow boundary in identity-based models: all cells that entered had the
  same label.
- A list of integer zeros and ones, one for each channel, as a set of channels.
  An integer array of zeros and ones as a selection of cells warns
  (`cells.kill(cells["infected"])` kills the cells 0 and 1; write
  `cells["infected"] == 1`).
- Negative values that a rule writes into a field of a `pde`. The implicit solver
  set them to 0 and so created the missing amount.
- Cues that change the state (`state.remove_cells` in a `@switch_cue` removed the
  cells of the simulation).
- `random_reset` of an identity-based model that has traits and a function as its
  interaction; the new cells had the traits of the old ones.
- In-place edits of `state.c`, `lgca.c` and of array parameters of a rule. They
  changed every later step, or every later model of the process.
- A rule that returns new cell numbers instead of assigning `state.counts`.
- Arrays without ghost nodes in `lgca.nb_sum`, `lgca.gradient` and
  `lgca.channel_weight`, which were read at shifted positions.
- A switch cue, reaction or mutation effect under a name that another module
  registered, unless `replace=True` is given. A cue called `density` replaced the
  built-in one for every rule of the session.

**Other changes**

- `biolgca validate` also tries the first step of the model and checks the
  recorders.
- `biolgca run --overwrite` and `sweep --overwrite` remove the files that an
  earlier run or sweep of the directory wrote and that have not changed since, and
  keep all others. `metadata.json` and `sweep.json` list them under
  `written_files`; a run that fails leaves a `metadata.json` with the error.
- An error or Ctrl-C ends a `sweep` with worker processes once the runs under way
  have finished; the waiting runs all went on in the background.
- `sweep` warns if its worker processes run another version of a rule than the
  session, e.g. after its module was edited.
- The recorded population and channel populations are signed integers, so
  differences of a shrinking population no longer wrap around to 1.8e19.
- `CompiledModel.reconfigure` warns if a changed parameter is the initial value of
  a cell trait, which the living cells keep.
- `plot_prop_timecourse` opens a new figure and takes `ax=`; plots keep the size
  of a figure they are drawn into.
- Switching between species with volume exclusion (`phenotype_switch`,
  `LatticeState.switch_phenotype`) takes about half the time; runs with the same seed
  are the same as before.
- `plot_flow` takes `extend=`, `animate_config` takes `vmax=`, and 2D
  `animate_scalarfield` takes `mask=`.

### Fixed

- Steady fields (`PDESpec` with `solver="steady"`) are right where a reaction with a strong rate holds the field at a value
  at a few nodes, such as blood vessels, and everything else in the equation is linear: production, or uptake without
  `saturation`. The iterative solvers (3D, more than 20,000 nodes, or with pyamg) stopped too early there, without a
  warning: an error of up to a few percent of the field with a rate of 1e3, and with 1e6 the cells could have no effect at all. Also in
  2.0 to 2.2. Uptake with `saturation`, as in the example `tumour_spheroid`, and the backend `"direct"` were not affected.
- Reorientation with volume exclusion works at any density on the Moore lattice
  and with many rest channels. All cues stopped with "Candidate states require
  ... bytes" once a node held 6 to 21 cells in 27 channels, and
  `check_interaction` reported correct rules as broken.
- `cells.set_trait(positions, name, values)` gives value `i` to position `i`;
  with unsorted positions the values went to other cells.
- An array read from `state.counts` keeps its values when cells are removed,
  divided or added later in the rule.
- `lgca.set_bc` on a model with cells no longer turns the periodic copies beyond
  the edge into new cells.
- `replace=True` works for terms named `alignment`, `nematic`, `uniform` or
  `persistent_motion`; the built-in term ran in their place.
- The gradient of a field is right at the edges after a rule or script wrote its
  interior nodes.
- Failed steps are rolled back completely for every way to write a trait, and
  `get_lgca` models with a function as interaction are freed from memory.
- `random_walk` and `shuffle_cells` work with 63 and more channels and volume
  exclusion; they filled the memory of the machine.
- A cue with `sensed_species` inside a reorientation term that has
  `sensed_species` too reads the species it names, not another one.
- `solver="explicit"` works with reactions where the field is near 0, steady
  fields removed only by saturating uptake or by a loss reaction such as `k c²`
  are solved, and `reconfigure` solves steady fields for the step the model has
  reached instead of step 0.
- The iterative solver for fields with advection (`backend="cg"` or `"amg"`)
  starts again from its best values when rounding makes it diverge; with very
  fast diffusion it could stop with "did not converge".
- `biolgca sweep --vary flag=True,False` ran both rows with the flag on.
- Numbers such as `1e-05` in YAML model files are read as numbers, not text.
- Saving a model no longer deletes the array file of another model file with the
  same stem.
- `num_families_total_t()` counts families that died before a recorded step, and
  `FamilyPopulationRecorder` works with rules of your own that found families.
- Muller plots: no more errors for extinct populations, for times without a drawn
  family and for families founded after the last recording; sister families have
  different colours; negative property values are shown.
- Colours match the colour bar above 256 cells per node; `animate_flux` of models
  with several species without volume exclusion colours the right nodes; one NaN
  no longer turns `plot_scalarfield` on a hexagonal lattice black; masks and the
  time in the title of live animations are right.
- `lgca.explore` warns if a control cannot show the model's value instead of
  running another model.
- `check_interaction` accepts correct rules it reported (by name, phenotype
  switches with volume exclusion, balanced growth, rules that need a vector
  field) and finds unseeded traits and fields.
- Models and results of every family can be pickled.
- Identity-based models need much less memory. The cell tables of earlier steps
  stayed in memory until Python's garbage collector ran; the zoo's `evolving_front`
  took up to 3 GB and now takes 0.2 GB. In the browser such models stopped with
  "Unable to allocate".
- In the browser (Pyodide), and where packages are installed outside the main
  environment (`pip install --user`, `uv run --with`, Debian packages), errors of a
  model file are reported in one line, as elsewhere, instead of a traceback through
  the installed packages.
- `sweep(n_jobs=...)` works in a process that you started yourself, and its
  workers know the rules without `name=` of the script that runs it.
- Snapshot observers no longer delete a write-protected file that they could not
  open, and the `biolgca` command no longer writes through links to files outside
  the output directory.
- `metadata["provenance"]` records the source of every cue, mutation effect and
  function that ran.
- A model file that names a rule of a shipped example or zoo entry runs in a
  new Python process without `--plugins`: `tumour_spheroid`, `jamming` and
  `evolution_modes` define rules of their own, and
  `biolgca run tumour_spheroid.json` stopped with "unknown operator
  'tumour_spheroid.stir'". The module is now imported when a model names one
  of its rules, reorientation terms or reactions
  (`lgca.plugins.register_shipped`). Rules of your own modules still need
  `--plugins` or an import.
- The model zoo cites the doctoral thesis behind `mutational_meltdown` with
  its year of publication, 2024 (was 2023, the year of submission).
- biolgca runs in the browser, under Pyodide (the Python of JupyterLite).
  Identity-based models without volume exclusion and models such as
  `tumour_spheroid` stopped there with "Cannot cast array data from
  dtype('int64') to dtype('int32')", because Pyodide is a 32-bit platform.
  Where Python cannot start threads or processes, the play button of
  `lgca.explore` runs on the event loop, and `lgca.study.sweep` and
  `mutational_meltdown.scan` with `n_jobs > 1` warn and make their runs one
  after another. The command line reports a broken model file in one line
  there too.
- `lgca.zoo.evolving_front.discreteness`, the factor by which a front of
  discrete cells is slower, has the constant π²/2 of Brunet and Derrida (1997).
  It had the 4 of the paper's code: 0.77 instead of 0.81 for a capacity of 100,
  also in `predicted_front(..., capacity=...)`. Simulations are unchanged.
- The references of the documentation were checked against their records and
  sources: corrected author lists of Ilina et al. (2020) and Mao et al. (2018),
  and corrected claims in the tumour spheroid example and in the zoo entry
  `mutational_meltdown`. The text was revised for clarity.

### Added

- biolgca Studio, a graphical interface in the browser: `biolgca studio`, or
  `lgca.studio.launch` from Python (extra `gui`; JupyterLab installs what it
  needs). Run a model, stop it, change its rules and go on from the same
  cells; build an interaction from blocks and see it in words and as Python;
  41 examples and guided lessons; see the cells as density, flux, flow, full
  configuration, types, fields or traits, and draw in each of these views, also
  the start of the model; see the model as a network of cell types and fields;
  look into a node, take a time step apart, go back in time; compare parameter values (curves
  and phase diagrams); save projects, model files, Python scripts, pictures,
  videos and data. Choose among 11 designs. It works through an SSH tunnel.
- Rules built from blocks (`lgca.blocks`): an interaction as data in the
  model file, with the operators `blocks.field`, `blocks.reorientation`,
  `blocks.phenotype_switch` and `blocks.birth_death` and the cue `blocks.cue`.
  `lgca.blocks.to_python` shows the rule as code. Their own parameters have
  short names in `lgca.study.vary` and `sweep`.
- A rule that sets an attribute the state does not have, such as `state.count = new`
  for `state.counts` or `state.cells.r_b = 0.1`, gets a warning that says what may be
  meant. The model ran without the change, and nothing said so.
- Every tutorial, zoo and example notebook in the documentation has a button "Try it
  in your browser". It opens the notebook in JupyterLite, where Python runs in the
  browser: nothing to install and no account. The notebooks there use the version of
  biolgca that the documentation describes.
- The first cell of the tutorial, zoo and example notebooks installs biolgca
  in JupyterLite, as it does in Google Colab.

## 2.1.0 (2026-11-16)

Fixes for the findings of a code review of 2.0.0. Some change the behaviour of
models without volume exclusion and of models with several species; see
"Changed".

### Changed

- Models without volume exclusion have the rest channels they are given on
  every lattice. In 1D and on the square and hexagonal lattices,
  `restchannels=3` gave one rest channel and a capacity raised by two, and
  `nodes` with several rest channels were refused; now every rest channel is
  a channel of the state, as on the 3D lattices. Runs with `restchannels > 1`
  on these lattices have more channels than before (the same default
  capacity). Identity-based models without volume exclusion keep their one
  rest channel.
- `nodes` of models without volume exclusion are `int64` however the model
  was filled (`lgca.base.COUNT_DTYPE`). Nodes given by the caller were
  `uint64`, random ones `int64`; differences of unsigned counts wrap around.
  A channel holds at most 2**63 - 1 cells.
- The recordings on a model (`lgca.nodes_t`, `lgca.dens_t`, ...) are those of
  its last run. A run that did not record the nodes left the `nodes_t` of the
  run before next to its own `dens_t`. Keep the arrays of an earlier run in
  variables of your own.
- `dims` is read in one way by every lattice class and by `ModelSpec`: one
  integer of any numeric type (also a NumPy integer or `6.0`) for every axis,
  or one length per axis in any sequence. Without volume exclusion, a NumPy
  integer gave a 50 x 50 lattice with a warning. 1D lattices no longer ignore
  further entries of `dims`, and 3D lattices without volume exclusion default
  to 10 x 10 x 10 like the others (was 50 x 50 x 50).
- With `nodes`, the capacity of a model without volume exclusion defaults to
  the number of channels of the nodes; on 3D lattices it was that of the
  `restchannels` argument, below the channels of nodes with more rest
  channels. `restchannels` beyond those of the nodes still add to it.
- `ChannelDensityRecorder` records every model without volume exclusion
  (models with one species and no identities had no `channel_pop`).
- `get_lgca` reads `nodes` given as nested lists.
- The capacity of a model defaults to its number of channels, whatever the
  number of species. With volume exclusion and several species it was the
  number of species times the channels, so a density cue or a crowding
  threshold now divides by `K` instead of `n_species * K` unless
  `capacity` is given; such a node holds up to `n_species * K` cells, so the
  relative density can exceed 1. Set `StateSpec(capacity=...)` to keep the
  old denominator.
- `nb_sum` returns floats on every lattice. Square and 3D lattices kept the
  type of the values: sums of booleans stayed booleans and small unsigned
  integers wrapped around.
- A parameter that belongs to another legacy interaction warns
  ("parameter `r_b` defined but unused") instead of being stored in silence;
  unknown parameters are refused as before.
- The class of the 3D Moore lattice with volume exclusion is `LGCA_Moore`,
  like `IBLGCA_Moore` and `NoVE_LGCA_Moore`; `LGCA_3dMoore` stays as an
  alias.
- `plot_prop_spatial` of 1D identity-based models takes the same arguments
  with and without volume exclusion (`cbar`, `cbarlabel`, `figkwargs=None`).
- `lgca.__version__` gives the installed version, and `from lgca import *`
  imports the public names only (`lgca.__all__`).
- The documentation calls a model classical only if it has volume exclusion
  and no identities (a boolean state); models that count cells without volume
  exclusion are "without identities".
- CI checks the package for unused imports and undefined names
  (`ruff check lgca --select F`); the unused imports are removed.
- Documentation: the installation page names PyPI and the front page the
  Zenodo DOI; the table of `get_lgca` interaction names per model family is
  read from the package when the docs are built
  (`lgca.legacy_names.legacy_names_table`); ghost nodes come in `r_int`
  layers; the `inflow` boundary is documented as existing on square and
  hexagonal lattices only; `plot_prop_timecourse` documents its band as the
  standard error of the mean, which it is; the boundary aliases `fixed`,
  `no_flux` and `noflux` are listed; leftover placeholder notes are removed.
- The package is written "biolgca" throughout the README, the documentation
  and the messages (BIO-LGCA remains the name of the modelling class).

### Fixed

- Identity-based models with volume exclusion gave daughters the labels of
  living cells after the `region` initializer, and `random_reset` kept the
  traits of the cells it replaced: the labels are counted again, and
  `random_reset` sets the traits and families of a new model (a model built
  from a `ModelSpec` with traits asks for a new model instead, before
  anything changes).
- `set_r_int` on an identity-based model without volume exclusion kept the
  lookup tables of the old lattice and failed at the next step.
- `lgca.capacity` and `print(lgca)` of an identity-based model without volume
  exclusion reported the number of channels while growth used the default
  capacity of the interaction (8); `set_interaction(capacity=...)` was
  ignored, and a capacity given at construction was replaced by the default
  of the next interaction.
- `calc_family_generations` raised `RecursionError` for lineages of about a
  thousand generations; it and `propagate_ancestor_to_descendants` rebuilt
  their tables on every call. Families without ancestry
  (`track_inheritance=True`) had no `maxfamily`, so `calc_family_pop_alive`
  and `recordfampop` failed.
- `calc_mean_alignment` and `OrderParameterRecorder` raised a `ValueError`
  for models without volume exclusion and several species; the flux of a node
  is that of the cells of all its species.
- 3D models with several species refused `nodes` with several rest channels,
  and identity-based 3D models without volume exclusion ended in an
  `AttributeError` for `nodes` given as cell counts.
- Errors that named neither the value nor what to do: integers and the
  density of a `ModelSpec` (`restchannels=None`, `steps=inf`), sections of
  another type (a list of operators as `dynamics`), operators and observers
  that are not objects or entries, `OrderParameterRecorder` and
  `ChannelDensityRecorder` on models with volume exclusion, the family
  analyses (`calc_family_generations`, `muller_plot`, ...) of models without
  families, and `n_species` and `capacity` of `get_lgca`.
- `lgca.interactions` and the error for an unknown interaction listed names
  the model cannot use: those of the other number of dimensions and, for
  several species, those written for the other volume exclusion.
- `calc_normalized_entropy` of a model without volume exclusion on one node
  divided by zero (`nan` and a warning); it returns 1.
- Identity-based models without volume exclusion had empty ghost nodes until
  the first step, so interactions of the first step saw no neighbours across
  a periodic boundary.

## 2.0.0 (2026-11-04)

Version 2.0 rebuilds biolgca around model specifications (`ModelSpec`) and
rules written as functions of the lattice state. Scripts written for 1.0 with
`get_lgca` and `timeevo` still run, but their interactions now run the new
rules: the dynamics agree in distribution, but seeded runs give different
numbers.
Results published with 1.0 are reproduced with the archived version they
cite; 1.0 is kept on the `v1` branch. Every change of 2.0.0, item by item, is
listed in
[docs/development/archive/releases/2.0.0.md](docs/development/archive/releases/2.0.0.md).

### Upgrading from 1.0

- Python 3.11 or newer. Minimum versions of the dependencies are declared
  (numpy 1.24, SciPy 1.12, matplotlib 3.9); pandas, pyamg (not on Python
  3.14), threadpoolctl and ipywidgets are new dependencies, and Matplotlib is
  part of the normal installation. JupyterLab is the `notebooks` extra, Mayavi
  with PySide6 the `plot3d` extra. The `plot2d`, `plot` and `plotting` extras
  and the `requirements*.txt` files are gone; the test, docs and dev tools are
  uv dependency groups.
- The legacy interaction modules are removed: `lgca.interactions`,
  `lgca.nove_interactions`, `lgca.ib_interactions`,
  `lgca.nove_ib_interactions`, `lgca.ms_interactions` and
  `lgca.identity_kernels`. `tanh_switch` is in `lgca.builtin_rules`,
  `mutation_matrix_from_trait_bins` in `lgca.legacy_names`; the old functions
  are kept unchanged in `tests/legacy` of the repository. The `wetting`
  interaction is gone; the model of Ilina et al. (2020) it served is the zoo
  entry `jamming`.
- The interaction names of `get_lgca` (`"alignment"`, `"go_or_grow"`, ...)
  run stacks of the new rules (`lgca.legacy_names`) with the old parameters
  and defaults. Where the rules differ, the details differ: growth is
  logistic, with birth and death decided at once, and identity-based
  go-or-grow switches before cells die. Multi-species models accept every
  interaction whose rules work with several species. In model files, the
  prefixed names (`"classical.alignment"`) are deprecated aliases that name
  the rules to use instead.
- Results change at the same parameters where rules were rescaled or
  corrected. `lgca.gradient` is the physical gradient (before, twice it, and
  three times on hexagonal lattices), so chemotaxis and aggregation need
  twice (hexagonal: three times) the earlier `beta`. Chemotaxis takes its
  gradient with the ghost nodes and defaults to `beta=2` (was 5). The Moore
  lattice's `channel_weight` read the neighbour behind each channel instead
  of the one ahead (`nove_ib.evo_steric` changes). In a phenotype switch only
  the switching cell moves, to a random channel of its new species, and with
  volume exclusion it fails if that channel is occupied.
- The library no longer prints: messages are logged under the `lgca` logger
  at INFO level, and problems are warnings that point at your line. 1D and 2D
  plots open a new figure; pass `ax=` to draw into an existing one.

### New

- Model specifications: `ModelSpec` with `SpaceSpec`, `StateSpec`,
  `TimeSpec` and `InteractionPipelineSpec`, saved as JSON or YAML model files
  (large arrays in an array file whose hashes the model file records), with
  validation, migration of older files and provenance (versions, parameters,
  source hashes). The `biolgca` command validates, runs and sweeps model
  files and exports the curated examples. A run without a seed records the
  seed it drew; a step that fails is rolled back.
- Rules of your own: `@lgca.interaction` turns a function of the
  `LatticeState` into a rule whose cell operations keep the conservation law
  of its kind (`lgca.ContractWarning`); `@lgca.stack`,
  `@lgca.reorientation_term`, `@lgca.switch_cue`, `@lgca.mutation_effect`
  and `@lgca.reaction` add stacks, movement cues, cues of switching
  probabilities, mutation effects and field reactions.
  `lgca.testing.check_interaction` runs a rule on small models of every
  geometry and family and reports what it breaks.
- Rules without family prefix that work in every model family:
  `random_walk`, the movement cues (`polar_alignment`, `nematic_alignment`,
  `chemotaxis`, `aggregation`, `contact_guidance`, `persistent_walk`,
  `directed_motion`, `steric_repulsion`, `resting`), `birth_death`,
  `go_or_rest` with `go_or_grow.growth`, `phenotype_switch` and
  `trait_switch`. Each can act on some species or channels only.
- Switching probabilities that respond to cues (the density, fields, their
  gradients, the flux, traits, cues of your own) in tanh, Boltzmann or Hill
  form, wherever a rule takes a rate or probability.
- Identity-based models: `state.cells` with traits per cell and the
  operations `kill`, `divide`, `set_trait` and `move`; mutations as events
  with effects drawn from any NumPy distribution; families and lineages.
  Without volume exclusion the cells live in a table between rules, which
  makes go-or-grow about ten times faster.
- Fields that change during a run: the `pde` operator (diffusion, decay,
  production, secretion and uptake by cells, advection, reactions; implicit,
  explicit and steady solvers), `FieldRecorder` and field animations.
- Studies: `lgca.study.vary` and `sweep` (a pandas table over parameters and
  seeds, run in parallel), `CompiledModel.reconfigure` for changes during a
  run, and `lgca.explore`, a live view with controls in Jupyter, also of 3D
  lattices.
- The model zoo, `lgca.zoo`: eight models with notebooks that reproduce
  their results (the Allee effect of go-or-grow, the evolution of phenotypic
  plasticity, jamming in invasion, evolution at an invasion front, excitable
  media, clonal evolution of the go-or-grow switch, contact inhibition and
  the mode of tumour evolution, mutational meltdown). The research models of
  1.0 are stacks of the new rules in `lgca.research_models`, 4 to 18 times
  faster.
- Output and plots: `result.data` (and `lgca.data`) by name; observers for
  snapshots, movies and CSV files; `ax=` on 1D and 2D plots; animations that
  play in notebooks and save as GIF without ffmpeg; 3D movies and plots in
  one publication style.
- Eight tutorials (with Colab badges), how-to guides, concept pages and an
  example gallery with the `tumour_spheroid` example. CI runs on Linux,
  Windows and macOS against a uv lock file.

### Fixed (since 1.0)

- `get_lgca(ve=False)` without further arguments failed on every geometry;
  `get_lgca(ib=True, interaction="go_or_grow")` raised `IndexError` on an
  empty lattice; `get_lgca` with `n_species > 1` accepted interactions that
  crashed at the first step. Models without volume exclusion raised
  `TypeError` at the first step when given an initial state, and those with
  a capacity above the channel count and no rest channel started strongly
  polarized.
- Identity-based models without volume exclusion, whose labels start at 0,
  counted cell 0 as a family of its own; family counts and Muller plots
  change. `lgca.maxlabel` is a Python integer; with NumPy 1.x,
  `maxlabel + 1` was a float that cannot index trait arrays.
- Plots: property maps of identity-based models (2D: occupied nodes hidden;
  3D: uninitialised memory at empty nodes), plots of multi-species and
  identity-based models, ticks of hexagonal plots and discrete colour bars,
  3D isosurface levels and configuration animations.
