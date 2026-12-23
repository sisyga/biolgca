.. _interaction_chapter:

Built-in interactions
=====================

Interactions are the local update of a time step, applied before
propagation. Each is a rule of the lattice state with a name, parameters and
a kind: ``reorientation`` rearranges the cells of a node over its channels,
``birth_death`` changes the number of cells, and ``phenotype_switch`` moves
cells between species (see :doc:`/concepts/interactions`). A
:class:`~lgca.model.ModelSpec` lists them by name, in the order they apply:

.. code-block:: python

   from lgca.model import ModelSpec, SpaceSpec, StateSpec, TimeSpec, run_model
   from lgca.pipeline import InteractionPipelineSpec

   spec = ModelSpec(
       space=SpaceSpec(geometry="hex", dims=(20, 20), boundary="reflecting"),
       state=StateSpec(density=0.2, restchannels=1),
       time=TimeSpec(steps=50, seed=1),
       dynamics=InteractionPipelineSpec(operators=[
           {"name": "birth_death", "parameters": {"birth_rate": 0.1, "death_rate": 0.02}},
           {"name": "polar_alignment", "parameters": {"beta": 2.0}},
       ]),
   )
   result = run_model(spec, showprogress=False)

The rules work in every model family (with or without identities, with or
without volume exclusion, one or several species) unless stated otherwise.
A rule that does not support a model says so when the model is built. With
several species, ``species`` chooses the species a rule acts on and
``sensed_species`` the species a cue senses (see
:doc:`/concepts/interactions`, "Species").

The rules
---------

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Name
     - What cells do
   * - ``random_walk``
     - Move to random channels of their node, within a set of channels.
   * - ``polar_alignment``
     - Move in the direction of the cells at the neighbouring nodes.
   * - ``nematic_alignment``
     - Move along the axis of the cells at the neighbouring nodes.
   * - ``persistent_walk``
     - Keep the direction they had at the node.
   * - ``aggregation``
     - Move up the gradient of the cell density.
   * - ``chemotaxis``
     - Move up the gradient of a field (``StateSpec.fields``).
   * - ``directed_motion``
     - Move along a given vector field, e.g. a flow.
   * - ``contact_guidance``
     - Move along the axis of a director field, e.g. fibres.
   * - ``steric_repulsion``
     - Avoid crowded neighbouring nodes.
   * - ``resting_bias``
     - Prefer rest channels.
   * - ``resting``
     - Rest with a probability that responds to cues, e.g. in crowded nodes:
       go-or-rest as a reorientation cue.
   * - ``go_or_rest``
     - Rest with a probability that responds to cues (by default the
       density: rest on crowded nodes, move on sparse ones), move otherwise.
   * - ``birth_death``
     - Die and divide; crowded nodes have less room for daughters.
   * - ``go_or_grow.growth``
     - Die, and divide only while resting.
   * - ``go_or_grow.switch``
     - The two-species form of ``go_or_rest``: migrating and resting cells
       are species.
   * - ``phenotype_switch``
     - Switch species at given rates, which may respond to cues such as the
       density or a field (several species).
   * - ``trait_switch``
     - Change their traits by events, as daughters do by mutations, at rates
       that may respond to cues (identity-based models).
   * - ``excitable_medium``
     - Barkley kinetics of resting inhibitors and moving activators
       (classical models, i.e. with volume exclusion and without identities).

The cues from ``polar_alignment`` to ``resting`` are terms of the
Boltzmann reorientation; several combine into one decision in a
:class:`~lgca.pipeline.ReorientationSpec`. :mod:`lgca.builtin_rules` holds
their definitions, and :doc:`/how_to/research_models` the published models
built from them (``go_or_grow_kappa``, ``evo_steric``, ...).

Interaction names of get_lgca
-----------------------------

``get_lgca(interaction=name, **parameters)`` accepts the interaction names of
earlier versions of biolgca, with their parameters and defaults. Each runs a
stack of the rules above (:mod:`lgca.legacy_names`). Seeded runs therefore give
different numbers from earlier versions, but the dynamics agree in
distribution (``tests/legacy_names_test.py``):

.. code-block:: python

   from lgca import get_lgca

   lgca = get_lgca(geometry="hex", interaction="alignment", beta=2.0, seed=1)
   lgca.timeevo(timesteps=50, showprogress=False)

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Name
     - Runs
   * - ``random_walk``, ``diffusion``
     - ``random_walk``
   * - ``alignment``, ``dd_alignment``
     - ``polar_alignment``
   * - ``di_alignment``
     - ``polar_alignment`` with ``normalize=True``
   * - ``persistent_motion``, ``persistent_walk``
     - ``persistent_walk``
   * - ``aggregation``, ``excitable_medium``
     - the rule of the same name
   * - ``nematic``, ``contact_guidance``
     - ``nematic_alignment``, ``contact_guidance`` (a ``director`` field;
       default: the first axis; not on 1D lattices, which have one axis)
   * - ``chemotaxis``
     - ``chemotaxis`` up a concentration peaked in the middle of the
       lattice (on 1D lattices ``beta`` multiplies its gradient divided by the
       largest value), or ``directed_motion`` along a given ``gradient``
   * - ``go_or_rest``
     - ``go_or_rest``, then ``random_walk`` over the velocity channels
   * - ``go_or_grow``
     - ``go_or_rest``, ``go_or_grow.growth``, ``random_walk`` over the
       velocity channels; identity-based models give every cell its own
       ``kappa`` and ``theta``, which daughters inherit with a normal change
       (``kappa_std``, ``theta_std``); with several species (only without
       volume exclusion), every species has its own ``kappa`` and daughters
       change species (``kappa_std`` or ``mutation_matrix``)
   * - ``birth``, ``birthdeath``, ``go_and_grow``
     - ``birth_death``, then ``random_walk`` (without volume exclusion,
       ``resting_bias`` with ``gamma``); identity-based models give every cell
       its own birth rate, which daughters inherit with a normal change
       (``std``, truncated to ``[0, a_max]``); with several species and
       without volume exclusion, daughters change species (``std`` or
       ``mutation_matrix``)
   * - ``birthdeath_discrete``, ``go_and_grow_mutations``,
       ``birthdeath_cancerdfe``, ``go_or_grow_kappa``,
       ``go_or_grow_kappa_chemo``, ``go_or_grow_glioblastoma``,
       ``evo_steric``, ``steric_evolution``
     - the research model of the same name (``evo_steric`` for
       ``steric_evolution``)
   * - ``excitable_medium_ms``
     - ``excitable_medium`` with two species
   * - ``only_propagation``
     - nothing: cells only move along their channels

Not every model accepts every name. This table is read from the package when
the documentation is built; the columns are the model families (``nove``:
without volume exclusion, ``ib``: identity-based) and the models with several
species:

.. legacy-names-table::

The defaults depend on the family, as before: without an ``interaction``,
models of one species without volume exclusion and without identities align
(``dd_alignment``), all others walk at random. ``lgca.print_interactions()``
lists the names of a model. Multi-species models accept every name whose rules
work with their number of species (the table is for two).
``contact_guidance`` needs a lattice of two or three dimensions.

``lgca.interaction_params`` holds the parameters with their defaults. A default
that is computed from other parameters is listed only when it is given: ``r_d``
of ``evo_steric``, ``s_d`` and ``s_p`` of ``birthdeath_cancerdfe``. An entry
changed between two steps, e.g. ``lgca.interaction_params["r_d"] = 0.1``, is
used from the next step on. In identity-based models, the parameters that are
the initial value of a cell trait (``r_b``, ``kappa`` or ``theta``, depending
on the interaction) reach the living cells only through
``lgca.set_interaction(interaction=name, r_b=0.3)``, which sets the trait of
all of them, to the default if no value is given. To change another parameter
of a population that has evolved, change its entry in
``lgca.interaction_params``.

Model files of earlier versions name these stacks with the family as a
prefix, e.g. ``"classical.alignment"`` or ``"nove_ib.go_or_grow"``. The
prefixed names still work but are deprecated: they warn and name the rules to
use instead.

Plugin introspection
--------------------

Every name a model file can use is a registered plugin with its kind,
families, parameters and description:

.. code-block:: python

   from lgca.plugins import describe_plugin, interaction_coverage_table, list_plugins

   for plugin in list_plugins(kind="interaction"):
       print(plugin.name, plugin.operator_kind, plugin.backend_families)

   print(describe_plugin("go_or_rest"))
   coverage = interaction_coverage_table()

``list_plugins(deprecated=True)`` includes the deprecated prefixed names.

Custom interactions
-------------------

A function can serve as the interaction of a ``get_lgca`` model:
``get_lgca(interaction=my_function, my_rate=0.1)``. It receives the LGCA
instance, reads its parameters from ``lgca.interaction_params`` and changes
``lgca.nodes`` before propagation. See :doc:`factory_reference` for an
example. Such a function runs as it is, without the checks of the rules, and
a model with it cannot be saved as a model file.

The function can call built-in interactions that were set before, e.g. to
combine two of them or to add a treatment. Each runs with the parameters it was
set with; ``lgca.interaction_params`` then belongs to the function, and changes
to it do not reach them:

.. code-block:: python

   lgca = get_lgca(interaction="birthdeath", r_b=0.2, r_d=0.01, restchannels=2)
   grow = lgca.interaction

   def treated_growth(lgca):
       grow(lgca)
       lgca.nodes &= lgca.rng.random(lgca.nodes.shape) >= lgca.interaction_params["dose"]

   lgca.set_interaction(interaction=treated_growth, dose=0.05)

``lgca.set_interaction(interaction=grow)`` ends the treatment. It sets the
interaction by its name again, with the parameters ``grow`` was set with, or
with new ones that are given; without a new value the cells keep their traits.

Fields belong to the model, not to the interaction: if two interactions were
given a ``gradient`` or a ``director``, both use the one that was set last when
a function calls them.

For reusable rules, write a function of the lattice state and decorate it
with :func:`lgca.interaction <lgca.rules.interaction>`, or with
:func:`lgca.reorientation_term <lgca.rules.reorientation_term>` for a cue of
the Boltzmann reorientation. The rule gets a name for model files, works with
and without volume exclusion and for any number of species, and is checked
against the conservation law of its kind.
:func:`lgca.testing.check_interaction` tests it on every lattice and family it
supports. :doc:`/how_to/custom_interactions` shows examples, and
:mod:`lgca.builtin_rules` contains the built-in rules written this way.
