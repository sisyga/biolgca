Run models faster
=================

biolgca runs the rules of a model with NumPy. The package ``biolgca-core`` adds
a compiled core that runs the same rules, including those you write yourself
in Python. The model, its observers and the analysis of the run stay as they
are.

.. TODO(lead): the measured speed of whole runs, with the lattice, the rules and the computer.

Install the core
----------------

.. code-block:: bash

   python -m pip install "biolgca[fast]"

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
- rules made of blocks in biolgca Studio;
- rules and cues written in Python with :func:`lgca.interaction
  <lgca.rules.interaction>` and :func:`lgca.reorientation_term
  <lgca.rules.reorientation_term>` that follow the advice below;
- the movement of the cells, with the boundaries ``"periodic"``, ``"reflect"``
  and ``"absorb"``.

NumPy runs

- rules written as a class (:class:`~lgca.operator_base.InteractionOperator`);
- fields with an equation (``pde``), while the core runs the other rules of the
  step;
- every rule of models with the boundary ``"inflow"``, and of very small
  lattices (fewer than 32 nodes).

.. TODO(lead): identity-based models (volume exclusion or not, traits, mutations): what the core runs of them.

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
     - Leave out ``float(...)``, ``int(...)`` and ``.item()``. A table that is
       read with the state as the index, ``table[state.density]``, becomes a
       formula or ``np.select``.
   * - a selection of nodes or cells by the state (``values[mask]``)
     - ``np.where(mask, values, 0)``; the mean of a selection is
       ``(values * mask).sum() / np.maximum(mask.sum(), 1)``. Setting one number
       with ``values[mask] = 0.1`` is fine.
   * - an operation along a lattice axis; ``np.gradient``
     - ``state.neighbor_sum(a)``, ``state.neighbor_values(a)`` and
       ``state.gradient(a)``, which also know the boundaries.
   * - ``np.random``; the module ``random``
     - ``state.rng``, on every backend.
   * - a random number for the whole lattice
     - One per node, ``state.rng.random(state.density.shape)``, if the model
       allows it. The core draws no number that all nodes share.
   * - ``state.rng.gamma``, ``state.rng.permutation`` and others
     - The core draws ``random``, ``uniform``, ``normal``, ``exponential``,
       ``binomial``, ``poisson``, ``hypergeometric``, ``integers``,
       ``multinomial`` and ``choice`` (of fixed values, with replacement).
   * - the name of a function, such as ``np.interp`` or ``np.expit``
     - The same in arithmetic, ``np.exp``, ``np.tanh``, ``np.clip`` and the
       like: ``1 / (1 + np.exp(-x))`` for SciPy's ``expit(x)``.
   * - a list of arrays as an array
     - ``np.stack([a, b], axis=-1)``.
   * - the rule changes the global variable ...
     - A field (``StateSpec.fields``) keeps what a rule has to remember; a rule
       of the kind ``"field"`` changes it with ``state.set_field``.

.. warning::

   The core calls the function of a rule once and not in every step. A rule
   that appends to a list, changes a dictionary or an attribute, or prints does
   so only in this call. If the rule depends on such a memory, or catches errors
   with ``try``, its results can be wrong, and the report does not show it.
   Compare a new rule on both backends, as below, before you rely on it.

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
and ``biolgca-core``. It does not depend on the number of worker processes, on
the observers, or on whether the steps are made one by one.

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
- In a sweep, ``n_jobs=4`` runs the core in four worker processes. Prefer
  ``workers="processes"``: threads take turns in the core and are not faster
  than one run after the other.
- Every run records its rules anew, which takes some milliseconds. On small
  lattices with few steps this can outweigh the gain; ``backend="numpy"`` may
  then be as fast.
