Run models faster
=================

biolgca runs the rules of a model with NumPy. The package ``biolgca-core`` adds
a compiled core that runs the same rules, including those you write yourself
in Python. The model, its observers and the analysis of the run stay as they
are.

.. list-table:: Time of a step on one processor core (Intel Xeon, 2.1 GHz), measured with ``benchmarks/backends.py``
   :header-rows: 1
   :widths: 44 18 14 12 12

   * - Model, on a hexagonal lattice of 200 x 200 nodes
     - Cells
     - NumPy
     - Core
     - Faster
   * - Growth and random walk
     - 198,000
     - 8.6 ms
     - 1.6 ms
     - 5 times
   * - Alignment
     - 112,000
     - 35 ms
     - 3.9 ms
     - 9 times
   * - Go or grow, no volume exclusion
     - 141,000
     - 40 ms
     - 4.3 ms
     - 9 times
   * - Chemotaxis to a signal that the cells secrete
     - 112,000
     - 48 ms
     - 4.6 ms
     - 11 times
   * - Individual cells: evolution of the birth rate
     - 220,000
     - 44 ms
     - 13 ms
     - 3 times
   * - Individual cells: alignment by a trait
     - 112,000
     - 107 ms
     - 12 ms
     - 9 times

The gain is similar on 60 x 60 nodes (3 to 10 times) and larger on 20 x 20 nodes
(8 to 23 times), where NumPy spends most of its time between the calculations.

Install the core
----------------

.. code-block:: bash

   python -m pip install "biolgca[fast]"

.. note::

   This works once version 3.0 is released. Until then, build the core from its
   source: :ref:`install-3-0`.

There are wheels for Linux, macOS and Windows. In a clone of the repository,
``uv sync --extra fast`` builds the core from its source, which needs `Rust
<https://rustup.rs>`_.

Switch it on
------------

Pass ``backend="fast"``. The code on this page runs as written:

.. code-block:: python

   from dataclasses import replace

   from lgca import interaction
   from lgca.model import ModelSpec, SpaceSpec, StateSpec, TimeSpec, build_model, run_model
   from lgca.pipeline import InteractionPipelineSpec
   from lgca.study import sweep

   spec = ModelSpec(
       space=SpaceSpec(geometry="hex", dims=(60, 60)),
       state=StateSpec(density=0.5, restchannels=1),
       time=TimeSpec(steps=100, seed=1),
       dynamics=InteractionPipelineSpec(operators=[
           {"name": "birth_death", "parameters": {"birth_rate": 0.1, "death_rate": 0.02}},
           {"name": "random_walk"},
       ]),
   )
   result = run_model(spec, backend="fast", showprogress=False)

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Value
     - Meaning
   * - ``"numpy"``
     - NumPy; the default.
   * - ``"fast"``
     - The compiled core; an error if it is not installed.
   * - ``"auto"``
     - The compiled core if it is installed, otherwise NumPy.

:func:`~lgca.model.build_model`, :func:`~lgca.study.sweep` and
:func:`lgca.explore <lgca.explorer.explore>` take the same argument, and
``model.use_backend("fast")`` switches a model that is already built. On the
command line it is an option:

.. code-block:: bash

   biolgca run model.json --backend fast --output runs/first
   biolgca sweep model.json --vary birth_rate=0.05,0.1 --seeds 0:20 --backend fast --n-jobs 4 --output sweeps/birth

The backend is not part of the model file, which describes the model and not
the way it is computed.

Processor cores
---------------

On a lattice with 8192 nodes or more, several processor cores share a step: one
for every 4096 nodes, up to all that the computer has, but no more than 8. The
number does not change the result: a seed gives the same run on one core as on
eight. ``threads`` sets another limit:

.. code-block:: python

   result = run_model(spec, backend="fast", threads=2, showprogress=False)

:func:`~lgca.model.build_model` and ``model.use_backend("fast", threads=2)``
take it, too, and so does ``biolgca run`` as ``--threads 2``. The environment
variable ``OMP_NUM_THREADS``, which also limits the libraries behind NumPy, sets
it for a whole script, e.g. on a cluster. In a sweep, the runs that go at the
same time share the cores. In processes that you start yourself, e.g. with
:mod:`multiprocessing`, a run uses one core unless you say otherwise.

.. list-table:: Milliseconds per step on one, two and four cores (Intel Xeon, 2.8 GHz), the best of several measurements
   :header-rows: 1
   :widths: 55 15 15 15

   * - Model, on a hexagonal lattice
     - 1 core
     - 2 cores
     - 4 cores
   * - Growth and random walk, 200 x 200 nodes
     - 2.8
     - 1.5
     - 0.9
   * - Alignment, 200 x 200
     - 6.2
     - 3.2
     - 1.7
   * - Alignment, 1000 x 1000
     - 164
     - 92
     - 42
   * - Go or grow, no volume exclusion, 200 x 200
     - 6.1
     - 3.2
     - 1.8
   * - Chemotaxis to a signal that the cells secrete, 200 x 200
     - 8.4
     - 5.2
     - 4.1
   * - Individual cells: evolution of the birth rate, 200 x 200
     - 22
     - 16
     - 11
   * - Individual cells: alignment by a trait, 200 x 200
     - 26
     - 14
     - 8.3

The equations of fields are solved on one core, so models with fields gain less.
In the browser, everything runs on one core.

Regions of the lattice in which all nodes are empty, or all are full with volume
exclusion, take much less time than the others.

Graphics card
-------------

On lattices with 100,000 nodes and more, a graphics card is much faster than the
processor. It takes the extra ``gpu`` in addition to the core, and no toolkit of
the card's maker:

.. code-block:: bash

   pip install "biolgca[fast,gpu]"

Then ``backend="gpu"`` in ``build_model`` or ``run_model`` gives the steps to the
card. ``model.backend.refusal`` is ``None`` if it runs the model, and else says
what it cannot run.

The card also runs models with individual cells, with their traits, mutations and
families. It takes a model as a whole or not at all: models with fields with
``solver="explicit"``, with rules that NumPy runs, or with individual cells and
volume exclusion on a 3D Moore lattice go on in the compiled core. Reading the cells back takes time, so use ``advance`` with many steps, and
the core for small lattices. The card calculates in single precision: fields
agree with the other backends to about 1 part in 100,000.

If the card stops working during a run, for instance because its memory is full
or its driver starts again, the compiled core repeats the steps since the last
state that was read back and goes on from there, with a warning.

biolgca Studio uses the graphics card by itself if there is one that can run the
model, else the compiled core, else NumPy. You can choose another one under
*Rules run on* below the speed. Python scripts use NumPy unless you ask for a
backend.

See what the core runs
----------------------

If the core cannot run a rule, NumPy runs it, in the same model and the same
run. The report lists every rule, and the reason if NumPy runs it:

.. code-block:: python

   model = build_model(spec, backend="fast")
   model.step()
   for rule in model.backend.report():
       print(rule["name"], "core" if rule["compiled"] else f"NumPy: {rule['reason']}")

``biolgca validate model.json --backend fast`` prints the same list, and the
metadata of a run contain it (see `Random numbers and repeatability`_). In every
step the cells are handed over to a rule that runs with NumPy and back, so a
single such rule can take most of the time of a step.

The core runs

- the built-in rules and cues, on every lattice, with and without volume
  exclusion, for any number of species;
- identity-based models: cells with traits, mutations, families and
  inheritance, and switches of traits;
- rules made of blocks in biolgca Studio;
- rules and cues written in Python with :func:`lgca.interaction
  <lgca.rules.interaction>` and :func:`lgca.reorientation_term
  <lgca.rules.reorientation_term>` that follow the advice below;
- fields with an equation (``pde``), with their reactions, sources and
  uptake;
- the movement of the cells, with the boundaries ``"periodic"``, ``"reflect"``
  and ``"absorb"``.

NumPy runs

- rules written as a class (:class:`~lgca.operator_base.InteractionOperator`);
- steady fields (``solver="steady"``) with a flow, or that only a reaction
  keeps in balance, and the explicit solver with the methods for stiff
  equations;
- every rule of models with the boundary ``"inflow"``, and of very small
  lattices (fewer than 32 nodes);
- the rest of a run in which numbers grow beyond what the core counts exactly:
  integers above 2\ :sup:`53` in a trait, or more than four thousand million
  cells ever born.

Write rules that the core can run
---------------------------------

The core does not translate the source code of a rule. It calls the function
with a state that notes down every operation on its arrays, and then carries
out these operations at every node. A rule can therefore be compiled if it

- works on whole arrays: the same operations at every node, with NumPy and the
  methods of the state;
- asks yes-or-no questions only about the whole lattice, such as
  ``if np.any(state.density > 5)`` or ``if state.step > 100``;
- remembers nothing between steps.

This rule reads a number from the state with ``float`` and so runs with NumPy:

.. code-block:: python

   @interaction(kind="birth_death", families=("classical", "nove"))
   def global_limit(state, death=0.1, limit=3.0):
       """Cells die faster the more cells there are on the whole lattice."""
       state.remove_cells(death * min(float(state.density.mean()) / limit, 1))


   model = build_model(replace(spec, dynamics=InteractionPipelineSpec(operators=[global_limit()])), backend="fast")
   model.step()
   print(model.backend.report()[0]["reason"])

Without ``float``, the core runs it:

.. code-block:: python

   @interaction(kind="birth_death", families=("classical", "nove"))
   def global_limit_compiled(state, death=0.1, limit=3.0):
       """Cells die faster the more cells there are on the whole lattice."""
       state.remove_cells(death * min(state.density.mean() / limit, 1))


   model = build_model(replace(spec, dynamics=InteractionPipelineSpec(operators=[global_limit_compiled()])), backend="fast")
   model.step()
   assert model.backend.report()[0]["compiled"]

The usual reasons, as the report words them, and what to write instead:

.. list-table::
   :header-rows: 1
   :widths: 42 58

   * - Reason
     - Instead
   * - a loop over the nodes; single nodes or rows of the lattice
     - Operations on whole arrays: ``np.where(state.density > 3, 0.1, 0)``.
       Loops over species or channels are fine.
   * - a question about single nodes (``if`` ... of an array)
     - ``np.where`` or ``np.select``.
   * - a number that the rule reads from the state
     - Leave out ``float(...)``, ``int(...)`` and ``.item()``. The functions of
       ``math`` and ``np.vectorize`` read numbers, too: write ``np.exp(x)`` for
       ``math.exp(x)``.
   * - an index that depends on the state
     - ``rates[state.density]`` is fine for a NumPy array ``rates`` of up to 64
       fixed numbers. A longer one becomes a formula or ``np.select``.
   * - a loop over the cells; the positions or the number of cells as a number
     - Masks and traits of all cells: ``cells.divide(mask)``,
       ``rng.random(len(cells)) < p``. The value of its node for every cell is
       ``values[cells.node]``; sums over the cells of a node are
       ``np.bincount(cells.index, weights, minlength=state.density.size)``.
   * - an operation along a lattice axis; ``np.gradient``
     - ``state.neighbor_sum(a)``, ``state.neighbor_values(a)`` and
       ``state.gradient(a)``, which also know the boundaries.
   * - ``np.random``; the module ``random``
     - ``state.rng``, on every backend.
   * - a random number for the whole lattice
     - One per node, ``state.rng.random(state.density.shape)``, if the model
       allows it. The core draws no number that all nodes share.
   * - ``state.rng.permutation``, ``state.rng.shuffle`` and others
     - The core draws the usual distributions, such as ``random``, ``normal``,
       ``lognormal``, ``gamma``, ``exponential``, ``binomial`` and ``poisson``,
       and ``choice`` of fixed values with replacement.
   * - the name of a function, such as ``np.interp`` or ``np.polyval``
     - The same in arithmetic, ``np.exp``, ``np.tanh``, ``np.clip`` and the
       like: ``a + b * x`` for ``np.polyval([b, a], x)``. Of the functions of
       SciPy the core knows ``expit``.
   * - a list of arrays as an array
     - ``np.stack([a, b], axis=-1)``.
   * - the rule changes something outside it; a function that prints or reads
       files, or the clock
     - A field (``StateSpec.fields``) keeps what a rule has to remember; a rule
       of the kind ``"field"`` changes it with ``state.set_field``. Cells
       remember in their traits.

The core calls the function of a rule once and not in every step. It therefore
looks at what the function uses besides the state: global variables, variables
of enclosing functions, parameters and the attributes of objects. If the rule
changes one of them, e.g. appends to a list, NumPy runs it. If you give a global
variable another value between two steps, the rule is recorded again.

How we know that the results are right
--------------------------------------

Rules without chance give the same numbers on both backends, up to rounding.
For all others, ``benchmarks/backend_agreement.py`` runs every example of
biolgca Studio and the built-in rules on every lattice, with and without
identities and volume exclusion, 100 times with each backend. It compares
numbers of cells, their crowding, polarization and correlations, fields,
traits and families: 14,928 comparisons in 411 models. No model differed, and
the differences of all means together are as large as chance makes them. The
standard error of such a difference is typically 2 % of the mean. An error of
less than 5 to 10 % that only one number of one model has could therefore
escape this check.

Compare a new rule of your own on both backends, as in the next section, before
you base a study on it. A difference is an error of biolgca; please `report it <https://github.com/sisyga/biolgca/issues>`_.

Random numbers and repeatability
--------------------------------

A seed repeats a run on the backend it was made with. The two backends draw
different random numbers, so the same seed gives two different runs of the
same model. Their statistics are the same: compare averages over seeds, not
single runs. Use one backend for all runs of a study.

.. code-block:: python

   def population(run):
       return int(run.lgca.cell_density[run.lgca.nonborder].sum())


   tables = {backend: sweep(spec, seeds=range(10), measure={"population": population}, backend=backend,
                             showprogress=False)
             for backend in ("numpy", "fast")}
   for backend, table in tables.items():
       print(backend, table["population"].mean(), table["population"].sem())

On the core, a run depends on the model, the seed and the versions of biolgca
and ``biolgca-core``. It does not depend on the number of worker processes or
threads, on the observers, or on whether the steps are made one by one.

The metadata of a run contain the backend, the version of the core and the
report:

.. code-block:: python

   print(result.metadata["provenance"]["backend"])

A run directory written by ``biolgca run`` therefore repeats itself.
``biolgca run runs/first/model.resolved.json --output runs/again`` uses the
backend that ``metadata.json`` next to the model names, and warns if the version
of the core is another one.

Runs and sweeps
---------------

- The core makes all steps up to the next one that an observer reads. A
  schedule such as ``every=10`` saves time if the observer needs only every
  tenth step. The recorders of the population, the density, the nodes and the
  species read the cells from the core; other observers read
  ``model.lgca`` as before, which costs a copy of the cells per recorded step.
- ``model.step()`` brings ``model.lgca`` up to date after each step.
  ``model.advance(100)`` makes 100 steps and does so once.
- In a sweep with many runs, ``n_jobs`` uses the processor cores better than
  several threads per run. ``n_jobs=4`` runs the core in four worker processes,
  or in four threads with ``workers="threads"``. Both take about the same time,
  if the core runs all rules; threads also take rules that are defined in a notebook.
- Every run records its rules anew, which takes some milliseconds. On small
  lattices with few steps this can outweigh the gain; ``backend="numpy"`` may
  then be as fast.
