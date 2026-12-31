# Architecture notes

Internal notes for maintainers, moved out of the user guide
(`docs/source/how_to/model_specs_and_plugins.rst`). They describe which module
owns which numerical update (see phase 2 of the [usability
roadmap](archive/plans/2026-09-23-usability-roadmap.md)).

## Rules on the lattice state

`lgca.lattice_state.LatticeState` is the layer between rules and model
classes. It copies the interior channel states of a classical model into an
integer array with a species axis (`dims + (n_species, K)`), offers the
per-cell operations (`remove_cells`, `divide_cells`, `add_cells`,
`switch_phenotype`, `shuffle_cells`), neighbour sums and gradients that pad
by the boundary conditions, and writes the result back with `commit()`, which
checks the conservation law of the kind. Each operation is implemented once
with volume exclusion (one cell per channel and species) and once without.

`lgca.rules` turns functions of a `LatticeState` into registered operators
(`@interaction`, via `FunctionInteractionOperator`) and into reorientation
terms (`@reorientation_term`, a field plus a coupling, evaluated by
`pipeline._FieldTerm`). `lgca.builtin_rules` defines the built-in rules and all
built-in reorientation terms this way. `lgca.testing.check_interaction` runs
a rule on every declared geometry and family.

## Cells of identity-based models

`lgca.cells.Cells` is the table of living cells (label, flat node index,
channel) that `LatticeState.cells` builds for identity-based models; its
operations (`kill`, `divide`, `move`, `pick`, `set_trait`) are array
operations, and competition for free channels with volume exclusion is
resolved by ranking the cells of each node in random order (one `lexsort` of
all cells). `LatticeState` recounts the cells per channel after every change
and writes the labels back on `commit()`. Traits are `lgca.cells.TraitArray`
buffers in `lgca.props`, one row per label, converted from lists on first use;
they keep list-like `append` and `extend` for code that treats them as lists.
`Cells.divide` appends a complete row for every trait (and a family,
optionally a new one), so growth rules combine freely.

Without volume exclusion the model itself can hold the table
(`NoVE_IBLGCA_base._cell_table()`, labels and padded slots `node * K +
channel`, ghost nodes included for cells in flight beyond reflecting walls).
The `nodes` property builds the object array of label lists only when it is
read and then makes the lists the state again; writing `nodes` does the
same. `update_dynamic_fields`, `apply_boundaries` and `propagation` act on the
table when it is the state. The lookup tables (`lgca.cells.slot_maps`) come
from passing slot IDs through the classical NoVE model's own boundary and
propagation code, so a new geometry needs no table code of its own.

## Compiled core

`model.use_backend("fast")` gives the steps to `lgca.fast.engine.FastBackend`, which runs them in `lgca_core` (`rust/`),
without a second version of any rule:

1. **Record.** `lgca.fast.record` has arrays without values (`Traced`): one operand per species, channel or component,
   the nodes (or cells) being implied. NumPy's functions, called with them, note down an operation. `lgca.fast.state` and
   `lgca.fast.cells` are the `LatticeState` and the cell table over such arrays; while a rule is recorded, they stand in
   for the real ones. An answer that Python needs at once (`if np.any(...)`) is taken from the present choice and becomes a
   guard: where it turns out otherwise, the step stops, is taken back, and the other branch is recorded. If the answer
   depends on random numbers of the step, the program of the other branch has to draw the same ones: with new ones, a rare
   event would be drawn twice and be lost most of the time. So every draw of such a rule has a stream of its own,
   numbered in the order in which the rule asks. NumPy cannot repeat these numbers, so the other branches are recorded
   before the first step (`_other_branches`), and if one of them needs NumPy, NumPy runs the rule from the start. What
   cannot be recorded raises `TraceError`, and NumPy runs the rule; its text is the reason in `report()`. `lgca.fast.outside` looks
   for what a function uses besides the state, so that rules with a memory are not recorded.
2. **Plan.** `lgca.fast.program` sorts the operations of all rules in a row into stages: within a stage every node can
   be computed on its own, from what earlier stages have stored for it and its neighbours; sums over the lattice or over
   the cells of a node come between stages. It drops what nobody reads and numbers the registers. `lgca.fast.fields`
   does the same for reactions and calls the solvers of the core.
3. **Run.** `rust/src/machine.rs` runs a stage in blocks of 128 nodes or cells, operation by operation. For blocks where
   all channels are empty, or all full, `shortcut.rs` makes a shorter program when a program is added: it follows what
   is then known (no cells, no births, a single arrangement) and leaves out the operations on which nothing unknown
   depends. The cells of identity-based models are a table (`population.rs`); a division appends rows and makes a new
   version of the table, for which the sums over the cells are computed again. The random numbers of a block depend on
   the seed, the step, the stage or the draw, and the block. Several threads share the blocks, 16 at a time (`team.rs`); they start
   with each call from Python and end with it. Nothing that is computed may depend on the thread: random numbers belong
   to blocks, or to chunks of 2048 nodes for the draws among the cells of a node, and sums over the lattice are added up
   by chunks. The field solvers use one thread, and so does WebAssembly. `lgca.fast.table` moves the cells and traits
   between the table and the model.

The arrays of the model are brought up to date after `step()` and `advance()`, or when somebody asks
(`backend.export()`); changes that Python makes in between are noticed by comparison. A step that fails is taken back with a
snapshot of the core and the transaction of `lgca.transaction`.

What to keep in mind when changing rules or the state: a new method of `LatticeState` or `Cells` needs its counterpart in
`lgca/fast/state.py` or `cells.py` (without one, rules that call it run in NumPy); a built-in rule should give
`report()` no reason (`tests/fast_test.py` checks the examples); the interface between Python and Rust has a number
(`INTERFACE`), which rises with every change that an older core would misunderstand. After a change of how anything is
drawn, run `benchmarks/backend_agreement.py`.

## Graphics card

`model.use_backend("gpu")` gives the steps to `lgca.gpu.engine.GpuBackend`. It records the rules as above, and
`lgca.gpu.translate` writes the programs as shaders in WGSL, one per stage, which run through WebGPU: the package `wgpu`,
or the browser in Pyodide (`lgca.gpu.card`). `lgca.gpu.core.GpuCore` has the methods of `lgca_core.Core` that the engine
uses. Everything lies in one buffer in single precision, with volume exclusion one bit per channel. Many steps go to the
card at once, about 50 ms of them; it stops by itself where a guard fails. `lgca.gpu.fields` solves implicit and steady
field equations by an iteration without sums over the lattice, whose number of rounds follows from the matrix. Where it does
not, a shader checks the result. With reactions that depend on their field, written into the iteration as a function of the
field, and with uptake that saturates, the number is a guess. A steady field that only cells, reactions or edges remove needs
the more rounds the farther away they are: the card also solves `A v = D` for the matrix `A` and its diagonal `D`, and
`max v` bounds the error, because the inverse of `A` has no negative entries. After a failed check the step is repeated with twice as
many rounds, up to 3000. Beyond that, or if the equation of a step may have several solutions (growth faster than one step
can follow, a switch in a steady field), `PDEOperator` solves this step.

A model runs on the card as a whole or not at all: where something has no shader (individual cells on more than 24
channels with volume exclusion, `solver="explicit"`, fields that the card fails to solve again and again, rules that NumPy runs), the
compiled core takes over and `model.backend.refusal` says why. A small lattice is slower on the card than in the core, because reading the
state back takes some milliseconds. If the card fails during a run (`CardLostError`), the engine gives it up and the compiled core
repeats the steps since the last state that was read back. That may also happen while the last state of a run comes back: the
card's answers are complete before the model changes (`GpuCore.hold`), and `GpuBackend.look` lets the core catch up.

The driver translates a shader before its first run, and nothing moves in the meantime. Direct3D's compiler copies a function to
wherever it is called and writes out loops of known length that contain others, which took minutes for a rule that draws for
every species and channel in 3D. So draws of a kind go in one loop (`_in_loops` in `translate.py`), whose length is
multiplied by a 1 that the compiler does not know (`_ONCE`). If a rule asks a question about the whole lattice, the compiled core
first tries a step in a copy of the model, which shows whether a rule needs NumPy after all and which branches it takes. Studio
gives the driver 15 seconds, then the compiled core takes over. After a change to the shaders, try the examples on a
Windows computer too, also on `moore` lattices: software cards and Vulkan translate much faster.

Individual cells lie in a second buffer, a list with one row per cell, sorted by node (`lgca.gpu.cells.CellList`). Rules
that work on cells run over the rows, not the nodes, so that the time depends on the number of cells; rules that work on
nodes find their cells through the start of each node in the list, a prefix sum. Daughters go to the end in the order of
their mothers. The propagation sorts all rows by their new node, into the other half of each pair of columns. A list that
is full doubles, and the step is repeated. Labels and ancestors are numbered on the card; `lgca.gpu.table` brings them back as the table that the
other backends use, with traits that never changed in double precision. Every such export gives labels to the cells born
since the last one, and the model keeps the traits of the dead, so for states that Studio keeps during a run,
`backend.for_a_copy()` gives the labels back afterwards.

`lgca.gpu.views` is for a program that watches the run, such as Studio: `backend.watch()` lets the card sum the cells and
fields after every step, `backend.sums()` gives these numbers, also of traits and families, and
`backend.picture(fields, traits)` the state in a compact form. Both come without `model.lgca` being filled.

`tests/gpu_test.py` compares every draw with its exact distribution, on any adapter, also Mesa's in software
(`apt install mesa-vulkan-drivers`). Cards round differently: `browser/tests/gpu_page.js` and `gpu_tests.py` run the same
tests in the page of Studio on a real one, and `benchmarks/backend_agreement.py --backend gpu` compares whole models
with NumPy.

## The get_lgca front door

`lgca.legacy_names` holds one stack per interaction name of earlier versions
and family (classical, NoVE, identity-based with and without volume
exclusion, several species), with the legacy parameters and defaults. The
stacks are registered under the prefixed model-file names
(`classical.alignment`, ...), marked deprecated (`PluginInfo.deprecated`):
`create_plugin` warns, `list_plugins` hides them. `LGCA_base.set_interaction`
looks the name up for the model's family, derives a `ModelSpec` from the model
object (geometry, dims, boundary, channels, family, the capacity) and compiles
the stack into the pipeline that `timestep()` runs, as for a model built from a
spec. `lgca.interaction` applies the stack once without propagation, and
`lgca.interaction_params` holds the parameters with their defaults. A function
passed as the interaction runs on the model object instead, without a pipeline.

Capacity comes from `StateSpec.capacity`; a `capacity` parameter of a legacy
name must equal it (`validate_plugin_parameters` rejects a conflict). For
`get_lgca`, the capacity keyword or the legacy default of the interaction
(8, or 512 for `steric_evolution`) becomes the capacity of the derived spec.

The initialization of ordinary and multispecies NoVE models draws the excess
rest contribution as one Poisson variable with the summed mean. Initialization
uses one represented channel array plus one spatial (and, if present, species)
array; memory does not grow with carrying capacity. Poisson additivity
preserves the distribution, but for capacities above the channel count the
random draw order and therefore exact trajectories for historical seeds change.
Repeated runs of the new implementation with the same seed remain reproducible.

The legacy interaction functions live in `tests/legacy`, with the
`set_interaction` code that set them up, only as a reference for comparison
tests (`tests/legacy_names_test.py` compares every name with its translation).

`operator_base` owns lifecycle contracts and metadata types;
`operator_registry` owns name/alias resolution; `plugins` re-exports these
public types and owns registration/parameter contracts.

## Reorientation batching and memory

Composed Boltzmann reorientation turns every term into one weight per channel
(`_FieldTerm.weights`; all couplings are linear in the channel occupation) and
adds them up once per step. With volume exclusion it batches sites by
occupancy, converts the candidate states of each occupancy once, and scores a
batch with one matrix product; the candidate matrix and the score batches each
have a 32 MiB budget, which are temporary array limits, not a total
process-memory limit. An occupancy whose candidate matrix exceeds the budget (on
the Moore lattice 6 to 21 of 27 channels) is not enumerated: `_draw_occupations`
decides channel by channel with the conditional probabilities, from elementary
symmetric polynomials of the Boltzmann weights in log space. Up to 32 channels
it turns a uniform draw into the same state as the enumeration, up to
rounding. The sampler still makes one categorical uniform draw per
nonempty site and species, in spatial order, including fully occupied sites.
Without volume exclusion it draws one multinomial per node and species from the
softmax of the weights, which reproduced the legacy `nove.random_walk` and
`nove.dd_alignment` bit for bit (on hex only in distribution, since the
neighbour sums round differently). Identity-based models reuse both samplers
for their cell numbers and then place the node's labels on the occupied
channels in random order (one extra uniform draw per channel or cell).
Regression tests against a scalar reference check that seeded trajectories stay
the same for the tested mixed terms and species. The final bits of a matrix
product can differ between numerical libraries, so we do not promise bitwise
equal trajectories across platforms. Boltzmann transition weights are
unchanged. See `benchmarks/composed_reorientation.py` and the reopened
milestone validation report for repeated multi-step timings.
