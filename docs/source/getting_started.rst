Getting started
===============

To look around first, install nothing:
`biolgca Studio <https://sisyga.github.io/biolgca/>`_, the graphical interface, runs in your browser
(a preview of version 3.0), and every notebook of the
:doc:`tutorials/index` and the :doc:`zoo/index` has a button "Try it in your
browser" that runs it in the browser. For work of your own, install biolgca.

Installation
------------

biolgca uses `uv <https://docs.astral.sh/uv/>`_ to manage Python and all
dependencies. The repository contains a lock file, ``uv.lock``, that pins every
package version, so everyone who runs ``uv sync`` works in the same environment
as the test suite.

`Install uv <https://docs.astral.sh/uv/getting-started/installation/>`_ once,
then clone the repository and create the environment:

.. code-block:: bash

   git clone https://github.com/sisyga/biolgca.git
   cd biolgca
   uv sync

``uv sync`` creates ``.venv/`` with the Python version named in
``.python-version`` and installs biolgca in editable mode. If your uv does not
download Python automatically (some Linux distribution packages do not), run
``uv python install`` first.

The environment holds the runtime dependencies listed in ``pyproject.toml``:
NumPy, SciPy, pyamg (field solver; not yet on Python 3.14, where SciPy alone
is used), threadpoolctl, tqdm, Matplotlib, pandas (tables of parameter
sweeps) and ipywidgets (notebook widgets). It also holds JupyterLab and the
test and documentation tools, so it is enough for the tutorials and for
simulations on every lattice; only 3D rendering needs an extra (see
`Optional dependencies`_). Launch JupyterLab from the repository root:

.. code-block:: bash

   uv run jupyter lab

Then open ``docs/source/tutorials/01_fundamentals.ipynb``. The eight
:doc:`tutorials/index` notebooks progress from a first random walk to a
reproducible student project and coupled cell–field models. Run your own scripts
the same way, for example ``uv run python my_simulation.py``, or activate
``.venv`` as usual.

To start without programming, open the graphical interface,
:doc:`how_to/studio`, with ``uv run biolgca studio``, or `on the web
<https://sisyga.github.io/biolgca/>`_.

Without uv, biolgca installs into any Python 3.11+ environment: from PyPI
with ``python -m pip install "biolgca[notebooks]"``, from a clone with
``python -m pip install -e ".[notebooks]"``, or the newest development
version from GitHub with
``python -m pip install "biolgca @ git+https://github.com/sisyga/biolgca@develop"``.
pip then resolves the newest compatible package
versions instead of the locked ones. Leave out ``[notebooks]`` where
JupyterLab is not needed, for example in Colab, on a cluster or in an editor
that runs notebooks itself. To check that the installation works, run
``biolgca examples list``.

.. _install-3-0:

Version 3.0, before its release
-------------------------------

Version 3.0 adds a compiled core, which runs models several times faster
(:doc:`how_to/running_faster`). Until it is released it is on the branch
``develop``, and ``pip install "biolgca[fast]"`` does not work yet.
`Install Rust <https://rustup.rs>`_, which compiles the core, and uv as above,
then:

.. code-block:: bash

   git clone --branch develop https://github.com/sisyga/biolgca.git
   cd biolgca
   uv sync --extra gui --extra fast
   uv run biolgca studio

This opens biolgca Studio, which uses the core by itself. Your own scripts ask
for it with ``backend="fast"``. In a clone that you already have, run ``git fetch``
and ``git switch develop`` instead of the first two lines.

Your first model
----------------

:func:`lgca.get_lgca` builds one of the standard models that come with
biolgca from a few choices: the lattice, the initial density of cells, the
interaction and the seed. ``timeevo`` runs it, and ``lgca.data`` holds what
it recorded:

.. code-block:: python

   from lgca import get_lgca

   lgca = get_lgca(geometry="square", dims=(20, 20), density=0.15,
                   interaction="random_walk", seed=1)
   lgca.timeevo(timesteps=30, recordN=True, showprogress=False)
   print(lgca.data["population"])
   lgca.plot_density()

``lgca.interactions`` lists the standard models of a lattice: movement
(random walk, alignment, aggregation, chemotaxis, ...), growth (birth and
death, go-or-grow) and, for identity-based models (``ib=True``), published
research models. Lessons 1 and 2 of the :doc:`tutorials/index` work this way;
:doc:`reference/factory_reference` lists all options.

Reading the state after a run
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``lgca.nodes`` (the channels of every node) and ``lgca.cell_density`` include
*ghost nodes* around the lattice, which implement the boundary conditions:
``r_int`` layers, one by default. With one layer, ``lgca.nodes.shape`` is
``(22, 22, 4)`` for ``dims=(20, 20)``. The built-in rules use the nearest
neighbours whatever ``r_int`` is; more layers are for functions ``f(lgca)`` of
your own that look further.
With periodic boundaries the ghosts hold copies of the cells at the opposite
edge, so a sum over the whole array counts those cells twice. Index the
interior with ``lgca.nonborder``:

.. code-block:: python

   cells = lgca.nodes[lgca.nonborder].sum()     # the number of cells
   density = lgca.cell_density[lgca.nonborder]  # one value per node, shape dims

Recorded data hold the interior only: ``lgca.data``, ``lgca.dens_t`` and
``lgca.nodes_t`` after ``timeevo(record=True)``, and the recorders of a model
specification.

Your first model specification
------------------------------

Each standard model is a list of rules. A :class:`lgca.model.ModelSpec` writes
the whole model out: the lattice, initial state, time horizon, rules and
recorded data. Its parts can be combined freely, saved as a file and varied
systematically (lesson 3 onwards):

.. code-block:: python

   from lgca.model import AnalysisSpec, ModelSpec, SpaceSpec, StateSpec, TimeSpec, run_model
   from lgca.pipeline import InteractionPipelineSpec
   from lgca.simulation import DensityRecorder, PopulationRecorder

   spec = ModelSpec(
       space=SpaceSpec(geometry="square", dims=(20, 20), boundary="periodic"),
       state=StateSpec(density=0.15, restchannels=0),
       time=TimeSpec(steps=30, seed=1),
       dynamics=InteractionPipelineSpec(
           operators=[{"name": "random_walk"}],
       ),
       analysis=AnalysisSpec(
           observers=[DensityRecorder(), PopulationRecorder()],
       ),
   )

   result = run_model(spec, showprogress=False)
   print(result.data["population"])
   result.lgca.plot_density()

The explicit seed makes stochastic comparisons repeatable. The rules are
visible and can be replaced or composed; lessons 3 and 4 show the supported
patterns, and :doc:`how_to/studying_a_model` shows how to sweep parameters
and seeds.

Saving and sharing a model
--------------------------

JSON is the canonical, versioned ModelSpec format; YAML is an optional way
to write the same data. Model files contain data and registered names, never
arbitrary import paths or Python code.

The ``biolgca`` command exports the curated examples as model files, and
validates and runs model files. Prefix each command with ``uv run`` unless
``.venv`` is activated:

.. code-block:: bash

   biolgca examples list
   biolgca examples export random_walk model.json
   biolgca validate model.json
   biolgca run model.json --output runs/random-walk-001

``validate`` builds the model, checks its observers and tries one step, without
writing a file; an error that needs a later step still shows only in the run.
The run directory contains ``model.resolved.json``, ``metadata.json`` and the
requested observer outputs. See :doc:`how_to/model_specs_and_plugins` for
pipeline composition, input-path rules and model-file details.

Optional dependencies
---------------------

Optional features are extras:

.. list-table::
   :header-rows: 1

   * - Extra
     - Purpose
     - Install command
   * - ``notebooks``
     - JupyterLab, to open the tutorials
     - included in ``uv sync``
   * - ``yaml``
     - YAML model-file syntax
     - ``uv sync --extra yaml``
   * - ``plot3d``
     - Mayavi-based three-dimensional plotting
     - ``uv sync --extra plot3d``
   * - ``fast``
     - Compiled core for faster runs (:doc:`how_to/running_faster`)
     - ``uv sync --extra fast`` (needs `Rust <https://rustup.rs>`_)

With pip, use ``python -m pip install -e ".[yaml]"`` and so on. Contributor
tools are dependency groups rather than extras: ``test``, ``docs`` and
``dev``, which holds both. ``uv sync`` installs ``dev`` by default; ``uv sync
--no-default-groups --group docs`` installs only the documentation tools.

Developer checks
----------------

Run the test suite and strict documentation build from the repository root:

.. code-block:: bash

   uv run pytest -q
   uv run python docs/build.py

The documentation build executes the tutorial notebooks from a clean kernel
and renders the zoo and example notebooks with their saved outputs. It treats
cell exceptions and Sphinx warnings as failures. ``docs/build.py
--no-notebooks`` checks the pages and docstrings in under a minute. After
changing dependencies in ``pyproject.toml``, run ``uv lock`` and commit the
updated ``uv.lock``. ``CONTRIBUTING.md`` in the repository describes the
workflow and the conventions of the tests.
