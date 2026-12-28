Studying a model
================

To study a model, you run it for many parameter values and seeds and compare
a measurement across the runs. :mod:`lgca.study` does this with two
functions: :func:`~lgca.study.vary` changes values of a
:class:`~lgca.model.ModelSpec`, and :func:`~lgca.study.sweep` runs every
combination of values and seeds and returns a :class:`pandas.DataFrame` with one
row per run.

Changing a model by name
------------------------

:func:`~lgca.study.vary` returns a copy of a model with some values replaced.
Each value is named by its path in the model:

.. code-block:: python

   from lgca.model import ModelSpec, SpaceSpec, StateSpec, TimeSpec
   from lgca.pipeline import InteractionPipelineSpec
   from lgca.study import sweep, vary

   spec = ModelSpec(
       space=SpaceSpec(geometry="hex", dims=(40, 40)),
       state=StateSpec(density=0.2, restchannels=6),
       time=TimeSpec(steps=100, seed=1),
       dynamics=InteractionPipelineSpec(operators=[
           {"name": "go_or_rest", "parameters": {"kappa": 5.0}},
           {"name": "go_or_grow.growth", "parameters": {"r_b": 0.2}},
           {"name": "random_walk", "parameters": {"channels": "velocity"}},
       ]),
   )

   variant = vary(spec, {
       "time.steps": 200,
       "dynamics.operators[0].parameters.kappa": -2.0,
   })

A path is a sequence of names separated by dots, with ``[i]`` for the
``i``-th entry of a list. Three shortcuts keep paths short:

- ``[name]`` selects the entry with that name: ``dynamics.operators[go_or_rest]``,
  or ``dynamics.operators[0].terms[chemotaxis]`` in a ``ReorientationSpec``;
- the parameters of an operator or term can be named directly:
  ``dynamics.operators[go_or_rest].kappa``;
- a single name such as ``"kappa"`` or ``"steps"`` stands for the one place
  of the model with that name, among the space, state and time and the
  parameters of all operators and terms, including parameters left at their
  defaults. If the name occurs in several places, e.g. ``"density"`` for the
  initial density and the density cue of ``go_or_rest``, the error lists
  their paths.

Sweeps
------

:func:`~lgca.study.sweep` runs the model for every combination of the values
in ``grid``, once per seed, and measures every run:

.. code-block:: python

   from lgca.study import final_population

   table = sweep(
       spec,
       grid={"kappa": [-4, 0, 4], "r_b": [0.1, 0.2]},
       seeds=range(10),
       measure={"population": final_population},
   )
   table.groupby(["kappa", "r_b"]).population.agg(["mean", "sem"])

The table has a column per varied value, named by its last name (``kappa``)
or, if two share one, by the shortest end of the path that tells them apart
(``chemotaxis.beta``); then ``seed`` and a column per measure. The rows are in
the order of the grid, with the seeds innermost, and every run uses exactly the
seed in its row, so a sweep can be repeated and extended. ``table.attrs`` holds
the full paths and the biolgca version. ``grid`` may also be a list of
combinations, e.g. ``[{"kappa": 2, "r_b": 0.1}, {"kappa": 4, "r_b": 0.3}]``.

A measure is a function of the run's :class:`~lgca.model.ModelRunResult` that
returns a number, an array or a :class:`pandas.Series` indexed by step, or the
name of a recording in ``result.data`` (see :doc:`observers_and_plotting`),
e.g. ``"population"``, which measures its whole time series. A named
recording is added to the model if it has no such recorder.

In identity-based models, ``lgca.props`` holds the traits of all cells that ever
lived, so its mean is not that of the cells at the end. The state holds the
living cells:

.. code-block:: python

   from lgca.lattice_state import LatticeState

   def mean_kappa(result):
       cells = LatticeState(result.lgca).cells
       return cells["kappa"].mean() if len(cells) else float("nan")

The value of a trait that the first cells start with is varied by its path,
``"state.traits.kappa"``.

Time series in long tables
--------------------------

With ``long=True`` the table has one row per run and recorded step, the form
that plotting libraries expect for curves with error bands:

.. code-block:: python

   long = sweep(spec, grid={"kappa": [-4, 4]}, seeds=range(10),
                measure={"population": "population"}, long=True)
   curves = long.groupby(["kappa", "step"]).population.agg(["mean", "sem"])

Time series from several measures are aligned on the column ``step`` (steps
missing in one of them are empty), and numbers are repeated on every row of
their run. A run that recorded nothing, e.g. one that ended before the first
recorded step, keeps one row with an empty ``step``. Without ``long`` a time
series is stored as one array per row.

Running in parallel
-------------------

``n_jobs`` sets how many runs happen at the same time. The results do not
depend on it: every run has its own seed and its own copy of the model's
observers and operator objects.

- ``workers="processes"`` (the default) runs in worker processes, one run per
  processor core at a time; on 8 cores, a sweep runs about six times faster.
  The workers start fresh and import what they need, on every operating
  system. Measures must therefore be functions defined with ``def`` at the
  top level of a module (not lambdas or functions defined in a notebook), and
  your own rules must be registered in a module that the workers import,
  named with ``plugins=["my_project.rules"]``. Operator objects in the model go
  to the workers too: their rules are sent by name, like functions.
- ``workers="threads"`` accepts any function and the rules defined in a
  notebook, but threads run only partly in parallel (about 1.5 to 2 times
  faster).

The compiled core makes the runs themselves faster: ``backend="fast"`` works
with any ``n_jobs``, best with worker processes (see :doc:`running_faster`).

Because the workers import the script that started the sweep, a script must
run the sweep under a main guard, or every worker would start the sweep again:

.. code-block:: python

   if __name__ == "__main__":
       table = sweep(spec, grid={"kappa": [-4, 0, 4]}, seeds=range(10), n_jobs=4)
       table.to_csv("runs.csv")

If you edit the module of a rule while Python runs, the workers can run another
version of the rule than your session: in a notebook the workers read the new
file, while the session keeps the old rule until you reload the module; in a
script the workers can keep the version from the first sweep, even after a
reload. The sweep compares the source of the rules, terms, reactions, switch
cues and mutation effects (not of the measures) and warns if it differs. Then
restart Python and repeat the sweep.

A sweep in a process that you started yourself starts its own workers. A
daemonic process, such as a worker of :class:`multiprocessing.pool.Pool`, may
not start any: use ``n_jobs=1`` or ``workers="threads"`` there.

A sweep keeps no files by default: observers that only draw or write files
(plot snapshots, movies, CSV snapshots) do not run, and the files of time
series are discarded; measure what you need instead. With
``keep_files=True`` every run writes its files into a folder of its own,
named after its values and seed, inside the observer's destination, e.g.
``snapshots/kappa=2_seed=1/density_00010.png``.

The files a sweep reads, e.g. the arrays of a ``from_npz`` initializer, are
read once before the first run, so editing them during a sweep changes no
run. ``table.attrs["provenance"]`` records their hashes with the versions, the
platform and the hashes of the rules' source code, and ``biolgca sweep``
writes the same into ``sweep.json``.

A run that fails stops the sweep with its error, which names the run's values
and seed; runs that have not started are cancelled, and the sweep ends when
those under way have finished. Interrupting a sweep (Ctrl-C) does the same. With
``errors="record"`` the sweep goes on instead: a failed run gets a row with its
values, its seed and the error in a column ``error``, and a warning says how
many runs failed, e.g. to find the parameter values for which a model breaks down;
``table[table.error.isna()]`` selects the runs that worked. If the operating
system kills a worker process, mostly because memory ran out, the runs that had
not finished count as failed: repeat them with a smaller ``n_jobs``.

From the command line
---------------------

The ``biolgca`` command sweeps a model file into a directory with
``table.csv`` and ``sweep.json`` (the model, the grid, the seeds, the
version and the copied files):

.. code-block:: console

   $ biolgca sweep model.json --vary kappa=-4,0,4 --vary r_b=0.1,0.2 --seeds 0:10 \
         --measure population --long --n-jobs 4 --output runs/

``--vary`` takes a path or a short name and comma-separated values (numbers,
``true``/``false`` or, as in Python, ``True``/``False``, or words); ``--seeds`` a range ``0:10`` or a list
``1,2,3``; ``--measure`` names recordings, and without it the table has the
population at the end of every run. ``--keep-files`` keeps the files of the
model's observers in a folder per run inside the output directory, and
``--errors record`` gives failed runs a row with their error.
``--plugins my_project.rules`` imports trusted modules with your own rules
first; ``biolgca run`` and ``biolgca validate`` take it as well. A model file
that names rules of your own does not import their module.

Files that the model reads, such as the state of a ``from_npz`` initializer,
are found next to the model file (from Python: ``sweep(...,
resource_base="path/to/model_dir")``), and ``--trusted-paths`` allows paths
outside its directory. A model made in Python, without ``resource_base``,
finds its files as ``np.load`` does: relative to the working directory, or
absolute.

The sweep copies the files its runs read to ``resources/`` in the output
directory, including files given with ``--vary``, e.g. ``--vary
state.initializer.parameters.path=a.npz,b.npz`` (copied as
``initial_state_1.npz``, ``initial_state_2.npz``, ...). The model's own file
is then copied only if it exists, since no run reads it. The model and the
grid in ``sweep.json`` refer to the copies, ``"resources"`` in ``sweep.json``
names the file each copy was made from, and ``table.csv`` keeps the values as
given.
