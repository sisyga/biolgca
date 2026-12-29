Custom interactions
===================

A new interaction is a Python function of the lattice state. There are two
forms:

- :func:`lgca.interaction <lgca.rules.interaction>` for a step of its own:
  cells are born or die (``birth_death``), change species
  (``phenotype_switch``) or are rearranged over the channels of their node
  (``reorientation``);
- :func:`lgca.reorientation_term <lgca.rules.reorientation_term>` for a
  directional cue that joins the other cues of a
  :class:`~lgca.pipeline.ReorientationSpec` in one random decision.

Both register the rule under a name, so a model refers to it like to a
built-in interaction. :func:`lgca.testing.check_interaction` checks a rule on
every lattice and model family it claims to support. The code on this page
runs as written; it needs these imports:

.. code-block:: python

   import numpy as np

   from lgca import interaction, reorientation_term
   from lgca.model import ModelSpec, SpaceSpec, StateSpec, TimeSpec, run_model
   from lgca.pipeline import InteractionPipelineSpec, ReorientationSpec, ReorientationTermSpec
   from lgca.testing import check_interaction

A growth rule
-------------

.. code-block:: python

   @interaction(kind="birth_death", families=("classical", "nove"))
   def logistic_growth(state, r_b=0.2, r_d=0.05):
       """Cells divide with probability r_b * (1 - density / capacity) and die with probability r_d.

       Parameters
       ----------
       r_b : float
           Division probability of a cell on an empty node.
       r_d : float
           Death probability of a cell.
       """
       crowding = np.clip(state.density / state.capacity, 0, 1)
       state.remove_cells(r_d)
       state.divide_cells(r_b * (1 - crowding))


   spec = ModelSpec(
       space=SpaceSpec(geometry="hex", dims=(30, 30)),
       state=StateSpec(density=0.5, restchannels=1),
       time=TimeSpec(steps=50, seed=1),
       dynamics=InteractionPipelineSpec(operators=[
           logistic_growth(r_b=0.3),
           {"name": "random_walk"},
       ]),
   )
   result = run_model(spec, showprogress=False)
   print(logistic_growth)

The decorator reads the rule's parameters and defaults from its signature and
its description from the docstring, which ``print(logistic_growth)`` and
:func:`~lgca.plugins.describe_plugin` show. Calling the rule with parameters,
``logistic_growth(r_b=0.3)``, gives the entry for ``operators=[...]``; in a
model file the same entry reads ``{"name": "logistic_growth", "parameters":
{"r_b": 0.3}}``. This short name belongs to a rule defined in a notebook or
in a script you run; a rule defined in an imported module is registered as
``<module>.<function>``, e.g. ``"interactions.logistic_growth"`` (see
`Sharing a rule`_). Parameters without a default are required. A parameter
keeps its value for the whole run, so arrays among them are read-only: write
``rates = rates * x`` rather than ``rates *= x``.

``families`` names the model families the rule is written for:
``"classical"`` with volume exclusion (at most one cell per channel and
species) and ``"nove"`` without. Models of other families are rejected when
they are built. ``geometries=`` restricts the lattices in the same way.
Identity-based models, whose cells carry labels and traits, are the families
``"ib"`` (with volume exclusion) and ``"nove_ib"`` (without); see
`Rules for individual cells`_.

What a rule sees and does
-------------------------

The rule receives a :class:`~lgca.lattice_state.LatticeState`: the interior
of the lattice, without ghost nodes, and always with a species axis. The same
rule therefore works for one and for several species.

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Attribute or method
     - Meaning
   * - ``state.counts``
     - Cells per channel, shape ``dims + (n_species, K)``; read-only.
   * - ``state.density``, ``state.species_density``
     - Cells per node, and per node and species.
   * - ``state.flux``
     - Sum of the cell velocities per node, shape ``dims + (d,)``.
   * - ``state.neighbor_sum(a)``, ``state.gradient(a)``
     - Sum over the neighbours and centred gradient of ``a``. Beyond the edge
       an array wraps around with periodic boundaries and is 0 beyond walls,
       where there are no cells.
   * - ``state.neighbor_values(a)``
     - ``a`` at the neighbour each velocity channel points to, shape
       ``dims + (velocitychannels,)``; beyond the edge as above.
   * - ``state.field(name)``
     - A field from ``StateSpec.fields``; read-only.
   * - ``state.set_field(name, values)``
     - Gives the field new values, e.g. ``state.set_field("oxygen",
       np.maximum(state.field("oxygen") - 0.1 * state.density, 0))``.
   * - ``state.gradient(name)``
     - Gradient of a field, with the field's own boundary condition. Pass the
       name: ``state.gradient(state.field(name))`` takes the field as 0 beyond
       walls, a steep false gradient there.
   * - ``state.capacity``, ``state.has_capacity``
     - Cells per node at which a node counts as crowded, and whether the
       model sets it (``StateSpec.capacity``; always without volume
       exclusion). It is not enforced; the only hard limit is volume
       exclusion.
   * - ``state.rng``, ``state.step``
     - The model's random generator and the time step. Use only
       ``state.rng`` for random numbers, so runs are reproducible.
   * - ``state.remove_cells(p)``
     - Every cell dies with probability ``p``.
   * - ``state.divide_cells(p, channels=...)``
     - Every cell divides with probability ``p``; the daughter goes to a free
       channel of the given set.
   * - ``state.add_cells(n, channels=...)``
     - ``n`` new cells per node and species, in free channels.
   * - ``state.switch_phenotype(rates, channels=...)``
     - A cell of species ``a`` becomes species ``b`` with probability
       ``rates[a][b]``.
   * - ``state.shuffle_cells(channels, species=...)``
     - Cells move to random channels of their node.
   * - ``state.counts = new``
     - Replace the whole state; the new state is checked.

Probabilities and numbers of cells can be one value, one value per node
(``dims``), per species (``(n_species,)`` or ``dims + (n_species,)``) or, for
probabilities, per channel. Operations act on every cell separately: without
volume exclusion, a channel with five cells loses each of them independently,
not all five at once. ``channels`` is ``"all"``, ``"rest"``, ``"velocity"``,
channel indices, a boolean mask of the channels, or one of these per species,
e.g. ``{0: "velocity", 1: "rest"}``. It is one set for all cells; to send every
cell to a channel of its own, move the cells of one channel at a time, e.g.
``cells.move(target == i, [i])``.

A rule is called once per step and acts at all nodes at once: ``state.density``
is an array with one value per node. ``if state.density > 3`` asks one question
for the whole lattice, which NumPy refuses. ``np.where(state.density > 3, 0.1,
0)`` chooses at every node. The arrays of the state cannot be changed in place:
calculate new values and pass them to an operation.

The kind says what a rule may do. A ``reorientation`` moves cells between the
channels of their node (``shuffle_cells``, or ``state.counts = new`` with the
same cells of each species at every node); a ``phenotype_switch`` may also
change their species (``switch_phenotype``), keeping the cells at every node;
a ``birth_death`` rule may do everything. A rule of kind ``field`` changes
fields only (``state.set_field``).

A name that the state does not have, such as ``state.count = new`` for
``state.counts``, changes nothing in the model; the rule gets a warning that
names the attribute it may mean. Keep values of your own in local variables.

A rule that does what its kind does not allow, e.g. a reorientation that
removes cells, gets a :class:`~lgca.lattice_state.ContractWarning` once per
model, and the step goes on as with the wider kind. The model still reports
the declared kind, though: its metadata, for example, says that a
reorientation keeps the cells. Declare the kind the rule needs. In tests the
warning is an error:
:func:`~lgca.testing.check_interaction` and
:func:`~lgca.testing.strict_contracts` stop the rule before the operation
changes anything.

A phenotype switch
------------------

In models without identities a phenotype is a species. A phenotype switch moves
cells from one species to another and needs a model with several species:

.. code-block:: python

   @interaction(kind="phenotype_switch", families=("classical", "nove"), n_species=2)
   def crowding_switch(state, rate=0.3):
       """Cells of species 0 turn into species 1 on crowded nodes."""
       rates = np.zeros(state.dims + (2, 2))
       rates[..., 0, 1] = rate * np.clip(state.density / state.capacity, 0, 1)
       state.switch_phenotype(rates)

Each cell keeps its channel (``channels="same"``); a switch into a channel
that the new species already occupies fails. The two-species form of the
built-in go-or-grow model uses this to switch between migrating cells
(species 0, in velocity channels) and resting cells (species 1, in rest
channels); see :mod:`lgca.builtin_rules`. With one species, moving and
resting are channel types, and the switch is a reorientation between them
(``go_or_rest``).

A movement bias
---------------

A reorientation term returns a field computed from the state, and its
coupling says how the field scores a candidate arrangement ``s'`` of a
node's cells. Each coupling gives one cell in channel ``i`` a score ``w_i``;
an arrangement scores the sum over its cells, and the sampler picks ``s'``
with probability proportional to ``exp(Σ beta · score)`` over all terms of
the ``ReorientationSpec``. The term must return an array of the shape its
coupling needs (or one that broadcasts to it):

.. list-table::
   :header-rows: 1
   :widths: 14 30 56

   * - Coupling
     - Return shape
     - Score of a cell in channel ``i``, and an example
   * - ``"flux"``
     - ``dims + (d,)``, a vector per node
     - ``g · c_i``: cells move along ``g``, e.g. ``state.gradient(state.density)``.
   * - ``"nematic"``
     - ``dims + (d, d)``, a tensor per node
     - ``c_i · Q c_i``: cells move along the axis of ``Q``, in either direction.
   * - ``"rest"``
     - ``dims``, a number per node
     - The value for a cell in a rest channel, 0 in a velocity channel:
       e.g. ``state.density / state.capacity`` makes crowded cells rest.
   * - ``"channels"``
     - ``dims + (velocitychannels,)`` (rest channels score 0) or
       ``dims + (K,)``
     - The value of channel ``i``: e.g. ``state.neighbor_values(state.density)``
       makes cells move towards crowded neighbours (adhesion), its negative
       away from them.

``d`` is the spatial dimension and ``state.c`` (shape ``(d,
velocitychannels)``, read-only) holds the velocity of every channel. The velocity
channels come first and the rest channels after them. On the square lattice
channel 0 points along the first array axis (``+x``), then ``+y``, ``-x``
and ``-y``; on the hexagonal lattice the six channels go round
counter-clockwise from ``+x`` in steps of 60°; in 1D they are ``+x`` and
``-x``.

.. code-block:: python

   @reorientation_term(coupling="flux")
   def away_from_centre(state):
       """Cells move away from the centre of the lattice."""
       positions = np.stack(np.meshgrid(*map(np.arange, state.dims), indexing="ij"), axis=-1)
       return positions - (np.array(state.dims) - 1) / 2


   spec = ModelSpec(
       space=SpaceSpec(geometry="square", dims=(40, 40)),
       state=StateSpec(density=1, restchannels=1),
       time=TimeSpec(steps=30, seed=2),
       dynamics=InteractionPipelineSpec(operators=[
           ReorientationSpec(terms=[away_from_centre(beta=0.1),
                                    ReorientationTermSpec("polar_alignment", beta=1.0)]),
       ]),
   )

Calling the term with ``beta=`` (and its parameters) gives a
:class:`~lgca.pipeline.ReorientationTermSpec`; ``species=`` restricts it to
one species. A term only reads the state: the reorientation moves the cells,
so the operations of the state raise ``TypeError`` in a term. The built-in
terms, from chemotaxis to nematic alignment, are written the same way in
:mod:`lgca.builtin_rules`.

Like the sampler, terms work in all four model families, with one or several
species. With volume exclusion the cells of a node choose their arrangement
together; without it every cell chooses its channel on its own; identity-based
models then place their cells on the chosen channels (see
:doc:`/concepts/interactions`, "How the cues are sampled").

In identity-based models, a ``"rest"`` or ``"channels"`` term may return a
value per cell instead of per node, e.g. a resting preference computed from
every cell's traits. It returns ``CellWeights(state.cells.label, values)``
from :mod:`lgca.rules`, with ``values`` of shape ``(cells,)`` for ``"rest"``
and ``(cells, velocitychannels)`` or ``(cells, K)`` for ``"channels"``. The
built-in ``resting`` term does this when its probability names a trait, for
example as its maximum: ``ReorientationTermSpec("resting",
parameters={"probability": {"max": "p_rest"}})`` lets every cell rest with
its own ``p_rest``.

A deterministic rearrangement
-----------------------------

A reorientation need not be random. In the HPP lattice gas, two cells that
meet head-on leave at right angles, which keeps their momentum:

.. code-block:: python

   @interaction(kind="reorientation", families="classical", geometries="square", conserves="momentum")
   def hpp_collision(state):
       """Two cells meeting head-on leave at right angles."""
       counts = state.counts.copy()
       velocity = counts[..., :4]  # east, north, west, south
       horizontal = np.all(velocity == [1, 0, 1, 0], axis=-1)
       vertical = np.all(velocity == [0, 1, 0, 1], axis=-1)
       velocity[horizontal] = [0, 1, 0, 1]
       velocity[vertical] = [1, 0, 1, 0]
       state.counts = counts

``conserves="momentum"`` declares that the sum of the cell velocities at
every node is kept; it is checked after every step, like the conservation
law of the kind.

Rules for individual cells
--------------------------

In identity-based models every cell has a label and traits, such as its own
birth rate or drug resistance. ``StateSpec(traits=...)`` gives the initial
cells their traits, one value for all or one per cell, and daughters inherit
the traits of their mother. ``state.cells`` holds one entry per cell, and its
operations act on all cells at once:

.. code-block:: python

   @interaction(kind="birth_death", families=("ib", "nove_ib"))
   def selection(state, r_d=0.2, r_b=0.2, std=0.05):
       """Cells die with probability r_d * (1 - resistance) and divide; daughters mutate."""
       cells = state.cells
       dying = state.rng.random(len(cells)) < r_d * (1 - cells["resistance"])
       cells.kill(dying)
       crowding = state.density[cells.node] / state.capacity
       dividing = state.rng.random(len(cells)) < r_b * (1 - crowding)
       daughters = cells.divide(dividing, channels="all")
       resistance = cells["resistance"][daughters] + state.rng.normal(0, std, len(daughters))
       cells.set_trait(daughters, "resistance", np.clip(resistance, 0, 1))

   spec = ModelSpec(
       space=SpaceSpec(geometry="hex", dims=(20, 20)),
       state=StateSpec(density=2, restchannels=1, volume_exclusion=False, capacity=8,
                       identity_based=True, traits={"resistance": 0.1}),
       time=TimeSpec(steps=50, seed=1),
       dynamics=InteractionPipelineSpec(operators=[selection(), {"name": "random_walk"}]),
   )
   lgca = run_model(spec, showprogress=False).lgca

``cells.node`` indexes lattice arrays, so ``state.density[cells.node]`` is the
density at each cell's node, and ``cells["resistance"]`` gives a trait per
cell. The operations are ``kill``, ``divide`` (daughters inherit all traits;
``new_family=True`` starts a family per daughter for lineage plots such as
``lgca.muller_plot()``), ``found_families`` (selected cells, e.g. mutated
daughters, found new families), ``set_trait``, ``move`` (to other channels of
the node) and ``pick`` (at most a given number of cells per node, e.g. as many
as there are free channels).

They select cells by a boolean mask with one entry per cell, or by an array of
cell positions; ``set_trait`` gives value ``i`` to position ``i``. A trait that
marks cells with 0 and 1 is not a mask, but would select the cells at positions
0 and 1: write ``cells["infected"] == 1``.

``kill`` and ``divide`` change the cell table: ``kill`` removes the dead
cells' entries, so the positions of the cells after them shift, and
``divide`` appends the daughters. Compute masks and positions after the last
``kill`` or ``divide`` they refer to, as ``selection`` does above: a mask of
the old length is rejected, but positions such as ``np.flatnonzero(mask)``
computed before a ``kill`` silently select other cells.

With volume exclusion a cell only enters a free channel; when more cells
compete for the free channels of a node, the successful ones are chosen at
random. The operations on cell numbers work as well: ``remove_cells``,
``divide_cells`` and ``shuffle_cells`` pick random cells and keep their labels.
``add_cells`` and ``switch_phenotype`` do not exist for identity-based models,
and ``state.counts`` can be read but not assigned, because a number of cells
does not say which cell went where. For the same reason ``cells.label``,
``cells.index`` and ``cells.channel`` are read-only: a cell changes its channel
through the operations, which keep every label unique and every cell in a
channel.

Each operation needs a kind: ``move`` and ``shuffle_cells`` are
reorientations, which keep each cell at its node and its traits;
``set_trait`` and ``found_families`` need a ``phenotype_switch``, which keeps
the cells at every node; ``kill`` and ``divide`` need ``birth_death``. A rule
that moves cells and also sets traits, e.g. a memory of the last heading, is
a phenotype switch.

Built-in rules take the name of a trait wherever a parameter may differ
between cells: ``go_or_rest(kappa="kappa", theta=0.6)`` gives every cell its
own switch steepness and all cells the same threshold, and
``go_or_grow.growth(r_b=0.2, mutation={"kappa": 0.2})`` lets the daughters'
``kappa`` mutate. Reorientation terms take ``trait=`` to scale a cue per
cell, e.g. ``ReorientationTermSpec("polar_alignment", beta=1.0,
trait="alignment")``; see :doc:`/concepts/interactions`.

Testing a rule
--------------

.. code-block:: python

   report = check_interaction(logistic_growth, {"r_b": 0.0, "r_d": 0.2}, expected_growth=-0.2)
   print(report)
   check_interaction(crowding_switch)
   check_interaction(hpp_collision)
   check_interaction(selection, traits={"resistance": 0.1})

:func:`~lgca.testing.check_interaction` runs the rule for a few steps on
small seeded models of every declared geometry and family, with one and two
species and with periodic and reflecting boundaries. It checks that states
stay valid, that the rule uses only what its kind allows and keeps the
conservation laws, that changes to ghost nodes do not leak into the lattice
and that the same seed gives the same result.
``expected_growth`` compares the measured change of the number of cells per
step with the expected one, ``traits`` gives the cells of identity-based
models their initial traits, and ``fields`` gives a rule the scalar or vector
fields it reads. It raises with a readable report, so one line makes a test::

   def test_logistic_growth():
       check_interaction(logistic_growth)

Sharing a rule
--------------

Keep rules in a module of your project, e.g. ``interactions.py``, and import
it before running or loading a model that uses them: model files refer to
rules by name and never execute code. A rule defined in a module is
registered under the module's name and its own,
``interactions.logistic_growth``, so rules of the same name in two modules do
not collide. ``print(rule)`` shows the name, and a model file written by hand
must use it. On the command line, ``biolgca run model.json --plugins
interactions`` imports the module first. Pass ``name=`` to the decorator to
choose another name. Defining a rule again in the same module, for example by
re-running a notebook cell, replaces the earlier definition.

Operator classes
----------------

Rules that need more control, such as caches prepared once before the first
step or their own validation, can subclass
:class:`~lgca.operator_base.InteractionOperator` and register a
:class:`~lgca.operator_base.PluginInfo` with
:func:`~lgca.plugins.register_plugin`. ``apply(context, step)`` then works on
the model directly (``context.lgca``); a
:class:`~lgca.lattice_state.LatticeState` built from ``context.lgca`` gives the
same operations, and :meth:`~lgca.lattice_state.LatticeState.commit` writes
the result back. The built-in interactions in :mod:`lgca.pipeline` are
written this way.

An operator object of a registered interaction, for example one made with
:func:`~lgca.plugins.create_plugin`, is stored in
``InteractionPipelineSpec(operators=[...])`` as its mapping: the spec holds
``{"name": ..., "parameters": {...}}``, which :func:`~lgca.study.vary` can
change and a model file saves. It stays an object if it holds more than its
name and parameters give (attributes set on it, or what it stored while it ran
in a model), or if another operator object of the list refers to it. Saving a
model with such an object warns, because a model file keeps only the name and
parameters.

An operator object in the spec is a template: every model built from the spec
runs its own copy of it. ``validate`` and ``setup`` can therefore store what
they learn about a model (its capacity, caches) without changing the other
models built from the same spec, such as the runs of a sweep. Read what an
operator records during a run from the model's copy,
``model.pipeline.operators[i]`` (``result.pipeline`` after
:func:`~lgca.model.run_model`), not from the object in the spec, which never
runs.

The copy is made with ``copy.deepcopy``, and everything the operator holds is
copied with it: a list or dict handed to its constructor, or the object of a
bound method, belongs to the model's copy, so an operator that appends to a
list of yours leaves that list empty.

To collect values during a run, store them on the operator and read them from
``model.pipeline.operators[i]``, or hand the operator an observer that is also
in the model's :class:`~lgca.model.AnalysisSpec`: the observers of the model
are shared, not copied, like the rule, its
:class:`~lgca.operator_base.PluginInfo` and functions. The operator objects of
one list are copied together, so an operator that refers to another one of the
list refers to that operator's copy. An operator that holds something that
cannot be copied, such as a lock or an open file, is rejected when the model is
built; give it a ``__deepcopy__`` method that leaves that out.
