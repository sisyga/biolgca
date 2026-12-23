Observers and plotting
======================

Running, recording and plotting a simulation are separate steps. The recording
flags of ``timeevo`` still work; they use observers internally. New
code can pass observers explicitly to
:class:`lgca.simulation.SimulationRunner` or to a
:class:`lgca.model.ModelSpec`.

Recording with observers
------------------------

.. code-block:: python

   from lgca import get_lgca
   from lgca.simulation import DensityRecorder, NodeRecorder, SimulationRunner

   lgca = get_lgca(
       geometry="square",
       dims=(30, 30),
       interaction="alignment",
       seed=2,
   )

   runner = SimulationRunner(
       lgca,
       timesteps=50,
       observers=[NodeRecorder(), DensityRecorder()],
       showprogress=False,
   )
   runner.run()

   print(lgca.nodes_t.shape)
   print(lgca.dens_t.shape)

Observer schedules
------------------

Observers can run every step, every ``n`` steps or at an explicit set of steps.

.. code-block:: python

   from lgca.simulation import DensityRecorder, Schedule

   density_every_ten = DensityRecorder(schedule=Schedule(every=10))
   density_at_steps = DensityRecorder(schedule=Schedule(steps={0, 25, 50}))

For lightweight Python callbacks, wrap a function in
:class:`lgca.simulation.CallbackObserver`. The callback receives the LGCA and
the step within this run, starting at zero. Use :func:`functools.partial` or a
closure for further arguments:

.. code-block:: python

   from functools import partial

   from lgca.simulation import CallbackObserver, Schedule, SimulationRunner

   def report_population(lgca, step, sink):
       sink.append((step, int(lgca.cell_density[lgca.nonborder].sum())))

   samples = []
   callback = CallbackObserver(
       partial(report_population, sink=samples),
       schedule=Schedule(every=10),
   )
   SimulationRunner(
       lgca, timesteps=50, observers=[callback], showprogress=False
   ).run()

Callbacks are trusted Python code and therefore cannot be embedded in a
portable JSON or YAML ModelSpec.

Built-in recorder observers include:

.. list-table::
   :header-rows: 1

   * - Observer
     - Name in ``result.data``
     - Attribute of the model
   * - ``NodeRecorder``
     - ``"nodes"``
     - ``lgca.nodes_t``
   * - ``DensityRecorder``
     - ``"density"``
     - ``lgca.dens_t``
   * - ``ChannelDensityRecorder``
     - ``"channel_population"``
     - ``lgca.channel_pop_t``
   * - ``PopulationRecorder``
     - ``"population"`` (or ``"n"``)
     - ``lgca.n_t``
   * - ``PerTypeRecorder``
     - ``"moving"`` and ``"resting"``
     - ``lgca.velcells_t`` and ``lgca.restcells_t``
   * - ``OrderParameterRecorder``
     - ``"entropy"``, ``"normalized_entropy"``, ``"polar_alignment"``,
       ``"mean_alignment"``
     - ``lgca.ent_t``, ``lgca.normEnt_t``, ``lgca.polAlParam_t``,
       ``lgca.meanAlign_t`` (models without volume exclusion); the normalized
       entropy is 1 - entropy / log(number of nodes): 1 if every node has the
       same number of cells, 0 if no two nodes do
   * - ``FamilyPopulationRecorder``
     - ``"family_population"``
     - ``lgca.fam_pop_t`` (identity-based models whose rules found families)
   * - ``ScalarTimeSeriesRecorder``
     - the names of its metrics
     - a CSV file if ``output_path`` is given
   * - ``FieldRecorder(["oxygen"])``
     - the field names, e.g. ``"oxygen"``
     - the history of a field, e.g. one updated by a ``pde`` operator

Recorded data of a model run
----------------------------

A model run with :func:`lgca.model.run_model` returns its recordings by name
in ``result.data``, each with the steps at which it was recorded:

.. code-block:: python

   result = run_model(spec, showprogress=False)
   print(list(result.data))               # what the run recorded
   population = result.data["population"]  # one value per recorded step
   steps = result.data.steps("population")

A name that was not recorded raises a ``KeyError`` that lists the recorded
names. The arrays are those on the model (``lgca.n_t``, ...) at the end of the
run; a later run of the same model does not change them.

Identity-based models without volume exclusion record their cells in a
compact form: ``NodeRecorder`` stores the label, node and channel of every
cell at every recorded time in ``lgca.cells_t``, and ``lgca.nodes_t`` builds
the familiar lists of labels per channel from it when it is first read.
Analyses of individual cells are faster on ``cells_t`` directly, e.g. the mean
trait of the cells at every recorded time:

.. code-block:: python

   kappa = np.asarray(lgca.props["kappa"])
   mean_kappa = [kappa[cells.label].mean() for cells in lgca.cells_t]
   density = np.bincount(lgca.cells_t[-1].index, minlength=lgca.cell_density[lgca.nonborder].size)

The two identity-based families number their cells differently. With volume
exclusion, ``lgca.nodes_t`` is an integer array of labels in which 0 marks an
empty channel, so ``labels = nodes[nodes > 0]`` for ``nodes =
lgca.nodes_t[t]`` gives the living cells and ``lgca.props["kappa"][labels]``
their traits. Without volume exclusion, label 0 is a real cell: take the
labels from ``lgca.cells_t[t].label`` as above, not by filtering ``> 0``.

Dense and sparse recorder results
---------------------------------

The default schedule records every step, including step zero, so the arrays
keep their first dimension of ``timesteps + 1``. A sparse schedule stores only
the selected samples. Each array recorder sets an array of the steps it
recorded, counted from the start of the run:

.. list-table::
   :header-rows: 1

   * - Values
     - Steps
   * - ``nodes_t`` / ``cells_t``
     - ``nodes_steps``
   * - ``dens_t``
     - ``dens_steps``
   * - ``n_t``
     - ``n_steps``
   * - ``channel_pop_t``
     - ``channel_pop_steps``
   * - ``velcells_t`` / ``restcells_t``
     - ``velcells_steps`` / ``restcells_steps``
   * - ``fam_pop_t``
     - ``fam_pop_steps``

Read a sparse result together with its steps: its row index is not the time
step. The methods ``animate_config``, ``animate_flux``, ``animate_flow`` and
``animate_density``, and ``lgca.plotting.animate``, use the recorded steps,
also of irregular schedules. Arrays passed explicitly use ``steps=...`` if it
is given, and consecutive steps otherwise. Renderers receive these steps and
draw their own titles.

In 1D history plots of sparse recordings, each row is labelled with its time
step, and the distance between rows counts samples, not time. Property and
family histories use the recorded steps too.

A density of some channels (``channels=...``) is computed from the node
history and its ``nodes_steps``, even if a density history with other steps
exists; without a node history, the plot raises an error that says what to
record. A density array passed explicitly is already summed over the
channels: select its channels before passing it. ``AnimationObserver`` takes
the density of the selected channels from each state it observes.

The Matplotlib renderers of square and hexagonal lattices are tested with
configuration, flux, flow and density data of classical and identity-based
models and of models without volume exclusion. Cubic and Moore Mayavi
animations find their steps the same way and label each frame with its recorded
step. They open an interactive window and return the Mayavi ``Animator``; pass
``show=False`` inside an application that already runs a GUI event loop. With
the ``plot3d`` extra installed, the test suite renders every 3D plot offscreen.
1D models keep their space-time plots.

On a compiled model, the step count of the operators continues across runs,
while observer schedules and callbacks restart at zero.
:ref:`continuing_a_model` explains how to join the histories of consecutive
runs.

Plotting module
---------------

:mod:`lgca.plotting` provides two small helpers, ``plot`` and ``animate``,
that call the right method of the model, and the plotting observers. The
plotting methods of each geometry remain available on the model object.

.. code-block:: python

   from lgca import get_lgca
   from lgca.plotting import plot

   lgca = get_lgca(geometry="hex", interaction="alignment", seed=4)
   lgca.timeevo(timesteps=25, showprogress=False)

   plot(lgca, kind="density")

For multi-species models, density plots aggregate all species by default.
Select one species explicitly with ``species=<zero-based index>``. Static and
animated density paths use the same selection rule:

.. code-block:: python

   plot(lgca, kind="density")             # aggregate density
   plot(lgca, kind="density", species=1)  # species 1 only
   lgca.animate_density(species=1)

Figures, panels and animations
------------------------------

Each 1D and 2D plot opens a new figure, so consecutive plot calls in a script
do not draw over each other. An empty current figure is used instead, so
``plt.figure(figsize=...)`` followed by a plot call still works; the figure
keeps its size unless the plot is given ``figsize=``. To combine plots in one
figure, pass the target axes with ``ax=``:

.. code-block:: python

   import matplotlib.pyplot as plt

   lgca.timeevo(timesteps=25, record=True, showprogress=False)

   fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
   lgca.plot_density(ax=left)
   lgca.plot_flux(ax=right)

With constrained layout, colour bars stay inside their panel.

Animations of recorded runs (``animate_density``, ``animate_flux``,
``animate_config`` and ``animate_flow``) play in a Jupyter notebook when the
call is the last line of a cell. ``save_path`` writes a movie file; GIF files
need no extra software, video formats such as ``.mp4`` need ffmpeg.
``save_kwargs`` passes options such as ``dpi`` to
:meth:`matplotlib.animation.Animation.save`:

.. code-block:: python

   lgca.animate_flux(save_path="flux.gif", save_kwargs={"dpi": 80})

Live animations (``live_animate_*``) simulate while they draw. They need an
interactive Matplotlib backend, such as a desktop window or ``%matplotlib widget``
with the ``ipympl`` package in JupyterLab.

Snapshot and movie observers
----------------------------

Use plotting observers when the plots should be made during the run, as part
of the model, rather than afterwards.

.. code-block:: python

   from pathlib import Path

   from lgca import get_lgca
   from lgca.plotting import AnimationObserver, PlotSnapshotObserver
   from lgca.simulation import Schedule, SimulationRunner

   lgca = get_lgca(geometry="square", dims=(30, 30), interaction="random_walk", seed=6)

   snapshots = PlotSnapshotObserver(
       kind="density",
       schedule=Schedule(steps={0, 25, 50}),
       output_dir=Path("outputs/snapshots"),
   )
   movie = AnimationObserver(
       kind="density",
       schedule=Schedule(every=2),
       save_path=Path("outputs/density.mp4"),
       save_kwargs={"fps": 10},
   )

   SimulationRunner(
       lgca,
       timesteps=50,
       observers=[snapshots, movie],
       showprogress=False,
   ).run()

   print(snapshots.paths)
   print(movie.animation)

The plotting observers use the same methods as ``lgca.plot_density()``,
``lgca.animate_density()`` and the other plotting methods of each geometry;
3D plots need the ``plot3d`` extra. They draw these kinds, on every model
family:

.. list-table::
   :header-rows: 1
   :widths: 30 35 35

   * - ``kind``
     - ``PlotSnapshotObserver``
     - ``AnimationObserver``
   * - ``"density"``, ``"config"``, ``"flux"``
     - 2D and 3D
     - 2D and 3D
   * - ``"flow"``
     - 2D
     - 2D
   * - ``"density_cubes"``
     - 3D
     - 3D
   * - ``"scalarfield"`` with ``field="oxygen"``
     - 2D and 3D
     - 2D and 3D

``field=`` names a field of ``StateSpec.fields``, drawn with its values at
each observed step. 1D models have neither snapshots nor animations: their
plots are kymographs of the whole run, e.g. ``result.lgca.plot_density()``
after a ``DensityRecorder``, or ``plot_scalarfield(result.data["oxygen"])``
after a ``FieldRecorder``. An observer that cannot draw its kind on a model
fails when the run starts, before the first step.

Three-dimensional plots and movies
----------------------------------

Cubic and Moore lattices are drawn with Mayavi (``uv sync --extra plot3d``).
The same observers work for them. Snapshots that are saved and closed, and all
movies, are rendered offscreen, so a run does not open windows:

.. code-block:: python

   lgca = get_lgca(geometry="cubic", dims=20, interaction="go_or_grow", ve=False,
                   capacity=8, restchannels=1, density=0.5, seed=6)

   snapshots = PlotSnapshotObserver(
       kind="density_cubes",
       schedule=Schedule(steps={0, 50}),
       output_dir=Path("outputs/snapshots"),
   )
   movie = AnimationObserver(
       kind="density",
       schedule=Schedule(every=2),
       save_path=Path("outputs/density_3d.mp4"),
       save_kwargs={"fps": 10},
       smooth=1.0,
   )

   SimulationRunner(lgca, timesteps=50, observers=[snapshots, movie], showprogress=False).run()

After a run with recorded history, the animation methods can also write a
movie directly:

.. code-block:: python

   lgca.timeevo(timesteps=50, record=True, showprogress=False)
   lgca.animate_density(save_path="outputs/density_3d_direct.mp4")
   lgca.animate_flux(save_path="outputs/flux_3d.gif", size=(1000, 800))

The 3D plots are ``plot_density`` (nested translucent isosurfaces at
``contours=`` levels), ``plot_density_cubes`` (one coloured cube per occupied
node), ``plot_flux``, ``plot_config``, ``plot_scalarfield`` and, for
identity-based models, ``plot_prop_spatial``. Each except
``plot_prop_spatial`` has an ``animate_*`` counterpart for a recorded run
(``animate_scalarfield(result.data["oxygen"],
steps=result.data.steps("oxygen"))`` for a field), and density, flux and
configuration also a ``live_animate_*`` one that simulates while it draws.
Isosurface levels and colour scales stay fixed for a whole animation. A field
with masked or NaN nodes, such as a mean trait, is drawn as cubes at the other
nodes.

Video files such as ``.mp4`` need ffmpeg; ``.gif`` files use Pillow.
``save_kwargs`` takes the options of Matplotlib's ``Animation.save`` (``fps``,
``writer``, ``bitrate``, ``codec``, ...). The resolution is the figure size in
pixels, set with ``size=(width, height)``. Without ``save_path``, an
AnimationObserver on a 3D model returns a Mayavi ``Animator`` that plays after
``mlab.show()``.

Static plots and animations select densities and species the same way.
Scalar fields on square lattices are drawn as images, so large plots do not
create one Python polygon per node; hexagonal lattices keep their collections
of hexagons.
