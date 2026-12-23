Interactions
============

One time step of an LGCA applies the interactions of the model, in the order
they are listed, and then moves the cells along their velocity channels
(propagation). This page explains the three kinds of interaction, how a model
handles one or several species, and how directional cues combine.

Three kinds of interaction
--------------------------

Every interaction is one of three kinds, defined by what it keeps:

``birth_death``
   changes the number of cells: birth, death, division.
``phenotype_switch``
   changes what a cell is. In models without identities a phenotype is a
   species, and a switch moves cells from one species to another; the number of
   cells at every node stays the same. Such a model with one species has
   nothing to switch to, so it rejects a phenotype switch. In identity-based
   models a switch changes the parameters of individual cells.
``reorientation``
   rearranges the cells of a node over its channels and keeps the number of
   cells of each species at the node. Boltzmann sampling of combined cues
   (below) is the usual way to write one, but any rule that keeps these
   numbers is a reorientation, including deterministic ones such as the HPP
   collision rule, and moving cells between velocity and rest channels.

Rules written with :func:`lgca.interaction <lgca.rules.interaction>` declare
their kind and are checked against it after every step; see
:doc:`/how_to/custom_interactions`.

Species
-------

Models without identities can have several species, e.g. two cell types. With volume
exclusion, each channel holds at most one cell of each species. Rules see the
channel states as an array of shape ``dims + (n_species, K)``, also when there
is only one species, so the same rule works for one and for several species.
Arrays of single-species models keep their shape ``dims + (K,)`` outside the
rules, in ``lgca.nodes``, recordings and model files.

The library does not restrict where a species may sit. A model in which
some cells must stay in rest channels, like the two-species form of
go-or-grow, uses interactions that keep them there.

Every part of the dynamics can be restricted to some of the species. The
parameter ``species`` (an index or a list) of ``birth_death``, ``go_or_rest``,
``random_walk``, the directional cues and ``ReorientationSpec(parameters=
{"species": ...})`` chooses the species whose cells take part; the other
cells are left as they are, but still count, e.g. for crowding.
``phenotype_switch`` has a rate for every pair of species. Cues computed from
the cells (alignment, aggregation, steric repulsion, persistence) sense all
cells by default; ``sensed_species`` chooses whose cells they read. Here
species 0 follows a signal and species 1 aligns with its own kind:

.. code-block:: python

   operators = [
       {"name": "chemotaxis", "parameters": {"beta": 1.0, "field": "signal", "species": 0}},
       {"name": "polar_alignment", "parameters": {"beta": 2.0, "species": 1, "sensed_species": 1}},
   ]

A single cue is a ``ReorientationSpec`` with that one term, so the same
model can be written as one reorientation:

.. code-block:: python

   ReorientationSpec(terms=[
       ReorientationTermSpec("chemotaxis", beta=1.0, species=0, parameters={"field": "signal"}),
       ReorientationTermSpec("polar_alignment", beta=2.0, species=1, sensed_species=1),
   ])

The two forms agree when each cue senses only the species it moves; a cue that
senses other species sees the state that the operators listed before it left
(see `Order`_).

Order
-----

The pipeline applies the interactions in the order of
``InteractionPipelineSpec.operators``, followed by propagation. The order is
part of the model: division before reorientation is a different model from
reorientation before division. The classical go-or-grow model, for example, is
the sequence ``go_or_rest`` (cells move between velocity and rest channels),
``go_or_grow.growth`` (death, division of resting cells) and ``random_walk``
over the velocity channels. The run metadata records the schedule as
``result.metadata["schedule"]``.

Each operator sees the state that the previous one left. A cue computed
from the cells, such as ``aggregation`` or ``steric_repulsion``, therefore
sees the density after the births and deaths of the step when it is listed
after growth, and the density at the start of the step when it is listed
before. Both are valid models; the order says which one is meant. Some
legacy interactions computed such a cue at the start of the step but applied
it after growth, also to the daughters; with separate operators the cue
follows the order instead.

Resting as a reorientation
--------------------------

``go_or_rest`` puts every cell in a rest channel with a probability ``p``
and in a velocity channel otherwise; a random walk over the velocity channels
then turns the moving cells. ``p`` is a switching probability
(:mod:`lgca.switching`). By default it is the go-or-grow switch of the
density, for which ``kappa`` and ``theta`` are a short form; any other
response to cues works too, for example cells that stop where a field is
scarce:

.. code-block:: python

   {"name": "go_or_rest", "parameters": {"probability": {
       "max": 0.9, "hill": [{"name": "field", "field": "oxygen", "K": 0.1, "n": -2}]}}}

The ``resting`` term expresses the same choice as part of the Boltzmann
reorientation: a lone cell rests with a switching probability ``p``
(:mod:`lgca.switching`; by default the go-or-grow switch of the density,
``kappa`` 5 and ``theta`` 0.75) and otherwise moves to a random velocity
channel. The rest channels get the score ``log(p / (1 - p)) + log(v / r)``,
where ``v`` and ``r`` are the numbers of velocity and rest channels that take
part; the second part cancels the larger number of velocity channels.

.. code-block:: python

   {"name": "resting", "parameters": {"probability": {
       "cues": [{"name": "density", "kappa": 5.0, "theta": 0.75}]}}}

As a term, resting combines with other cues in one decision, e.g. cells that
rest in crowded nodes and otherwise follow a signal, and it takes any
response to cues: fields, flux or a weight in the Boltzmann form. In
identity-based models ``kappa`` and ``theta`` may name traits, so that every
cell rests by its own sensitivity.

- Without volume exclusion the two agree: every cell rests with probability
  ``p``, as after ``go_or_rest`` and ``random_walk`` over the velocity
  channels.
- With volume exclusion they differ. ``go_or_rest`` lets as many cells try
  to switch as there are free channels (``when_full="legacy"``), so a node's
  single rest channel is occupied with probability ``p`` whatever the number
  of cells. With ``resting`` the node's cells choose a channel state together,
  weighted by the preferences of all of them, and the rest channel fills more
  often in crowded nodes. For a square lattice with one rest channel,
  ``kappa`` 5 and ``theta`` 0.75, it is occupied with probability 0.03, 0.18
  and 0.62 at 2, 3 and 4 cells with ``go_or_rest``, and with 0.07, 0.57 and
  0.96 with ``resting``.

``go_or_rest`` remains the rule of the classical go-or-grow model and of the
legacy interaction names.

Growth
------

``birth_death`` is the growth rule of every model family. In a time step,
every cell dies with probability ``death_rate`` and, independently, tries to
divide with probability ``birth_rate``. Both are decided on the state at the
start of the step: a dying cell may still divide, and a daughter does not die
in the step it is born. The daughter needs room:

- with volume exclusion, it goes to a random channel of its species at the
  node and survives only if that channel was empty, which happens with
  probability ``1 - n_s / K`` for ``n_s`` cells of its species;
- a capacity, ``StateSpec.capacity``, scales the division probability by
  ``1 - n / capacity``, with ``n`` all cells at the node. Models without
  volume exclusion always have one. With volume exclusion it is optional, a
  soft limit in addition to the channels, e.g. to make species compete for
  space.

For one species the expected change of a node is
``birth_rate * n * (1 - n / capacity) - death_rate * n`` (``capacity = K``
with volume exclusion): logistic growth. For death before division, list two
operators, one with only ``death_rate`` and then one with only
``birth_rate``. ``crowding=False`` removes the crowding factors: cells divide
with ``birth_rate`` into free channels, and the capacity becomes a hard limit
on the cells per node. With volume exclusion and no ``StateSpec.capacity``,
only the channels limit growth.

Both rates may respond to the cell's surroundings, in any form of a switching
probability (below): e.g. cells that divide where oxygen is plentiful and die
where it runs out,

.. code-block:: python

   {"name": "birth_death", "parameters": {
       "birth_rate": {"max": 0.1, "hill": [{"name": "field", "field": "oxygen", "K": 0.2}]},
       "death_rate": {"max": 0.05, "hill": [{"name": "field", "field": "oxygen", "K": 0.05, "n": -2}]},
   }}

or death that rises with crowding, ``{"max": 0.2, "cues": [{"name":
"density", "kappa": 8.0, "theta": 0.8}]}``. A list gives one rate per species.

In identity-based models the rates can differ between cells: the name of a
trait, e.g. ``"birth_rate": "r_b"``, gives every cell its own value.
Daughters inherit all traits of their mother. A mutation is an event: a
daughter mutates with some probability, and then its traits change by random
effects drawn from any distribution; with ``new_family=True`` every mutated
daughter founds a new family, for lineage plots. See
:doc:`/how_to/research_models` for the options and for published models
built this way. In models without identities and with several species, a
``mutation_matrix`` gives the species of the daughters.

Switching that responds to the surroundings
-------------------------------------------

The probabilities of switches (the rates of ``phenotype_switch``, the events
of ``trait_switch`` and of mutations) are numbers or responses to cues of the
cell's surroundings, in the form of the go-or-grow switch:

.. code-block:: python

   {"max": 0.2, "cues": [
       {"name": "density", "kappa": 5.0, "theta": 0.5},
       {"name": "field", "field": "signal", "kappa": -2.0, "theta": 1.0},
   ]}

is ``p = max * (1 + tanh(Σ_k kappa_k (c_k - theta_k))) / 2``, with ``c_k``
the value of cue ``k`` at the cell's node: half the maximal probability where
the weighted cues balance their thresholds, more where cues with positive
``kappa`` are large.

The cues are the relative ``density`` (of the node, or the mean over it and
its neighbours, where places beyond a wall count as empty nodes), the value
and the ``gradient`` of a ``field``, and the ``flux`` of the cells, each for
all species or the ``sensed_species``. In identity-based models ``kappa``
and ``theta`` may name traits (every cell with its own sensitivity), and
``{"name": "trait", "trait": "age"}`` is a cue per cell.
:func:`lgca.switch_cue` registers cues of your own, functions of the lattice
state with a value per node, which they read but cannot change, under a name of
their own (``replace=True`` replaces a built-in cue for all rules).

With volume exclusion, a switch into another species succeeds only if the
channel it lands in is free, which lowers the realised rate (see below). In
this example, migrating cells (species 0) start resting (species 1) in crowded
nodes and return at a constant rate:

.. code-block:: python

   {"name": "phenotype_switch", "parameters": {"rates": [
       [0, {"max": 0.3, "cues": [{"name": "density", "kappa": 6.0, "theta": 0.5}]}],
       [0.05, 0],
   ]}}

The Boltzmann form gives a switch a weight against staying instead of a
probability, as the reorientation gives weights to channel states:

.. code-block:: python

   {"rate": 0.05, "cues": [{"name": "density", "beta": 3.0}]}

is the weight ``w = rate * exp(Σ_k beta_k c_k)``, where staying has weight 1.
A single switch, an event of ``trait_switch`` or of a mutation, happens with
probability ``w / (1 + w)``. A cell of species ``a`` that may become one of
several species chooses among them and staying: it becomes ``b`` with
probability ``w_ab / (1 + Σ_b' w_ab')``.

``rate`` is the weight where all cues are 0; while the weights are small it is
about the probability of the switch, and ``beta_k`` says how strongly cue ``k``
favours the switch. The weights of a row need no bound, since switching to one
species takes probability from the others. Every switch of a row is written in
the same form (or is 0). Here species 0 turns into species 1 in crowded nodes
and into species 2 in sparse ones:

.. code-block:: python

   {"name": "phenotype_switch", "parameters": {"rates": [
       [0, {"rate": 0.02, "cues": [{"name": "density", "beta": 5.0}]},
           {"rate": 0.2, "cues": [{"name": "density", "beta": -5.0}]}],
       [0.05, 0, 0],
       [0.05, 0, 0],
   ]}}

For two states the forms agree: with ``beta = 2 kappa`` and
``rate = exp(-2 kappa theta)``, ``w / (1 + w) = (1 + tanh(kappa (c - theta))) / 2``,
the tanh switch with ``max`` 1. The tanh form describes one switch by its
threshold and steepness. The Boltzmann form extends it to a choice among
several states, as the Boltzmann weights of the reorientation extend a
single cue to several.

The Hill form multiplies saturating responses, the kinetics of receptors and
enzymes:

.. code-block:: python

   {"max": 0.1, "hill": [{"name": "field", "field": "oxygen", "K": 0.2, "n": 1}]}

is ``p = max * Π_k c_k^n_k / (K_k^n_k + c_k^n_k)``. Cue ``k`` gives half the
maximum at ``c_k = K_k``, ``n_k`` sets the steepness (``n = 1``, the default,
is Michaelis–Menten), and a negative ``n`` gives the decreasing response
``K^|n| / (K^|n| + c^|n|)``, e.g. death under hypoxia. Several cues multiply
as independent limiting factors, e.g. division that needs both oxygen and a
growth factor. Unlike the tanh form, the response is 0 (or ``max`` for
negative ``n``) where the cue is 0, so the cues must not be negative. ``K``
and ``n`` may name traits. In a row of ``phenotype_switch`` rates it is a
probability, like the tanh form. A probability uses one form: ``"cues"`` with
``"max"``, ``"cues"`` with ``"rate"``, or ``"hill"``.

Switching traits
----------------

Cells of identity-based models can change their traits at any time, not only
when they divide: ``trait_switch`` applies events written as mutations to all
living cells. In every step, each event happens to a cell with its
probability and changes the cell's traits by its effects; the operation
``"set"`` switches a trait to a value. Here a cell starts to align with
probability 0.02 per step; the trait scales the alignment cue
(``ReorientationTermSpec(..., trait="alignment")``):

.. code-block:: python

   {"name": "trait_switch", "parameters": {"switch": {
       "probability": 0.02, "traits": {"alignment": {"value": 2.0, "operation": "set"}}}}}

A change of random size, e.g. ``{"alignment": {"distribution": "normal",
"scale": 0.1, "bounds": [0, None]}}``, makes the strength drift. Two states
that switch at their own rates, ``k_on`` from 0 to 2 and ``k_off`` back, are
two events, each for the cells in one state (``"when"``). A rate may respond
to cues; here cells start to align in crowded nodes:

.. code-block:: python

   {"name": "trait_switch", "parameters": {"switch": [
       {"when": {"alignment": 0}, "traits": {"alignment": {"value": 2.0, "operation": "set"}},
        "probability": {"max": 0.1, "cues": [{"name": "density", "kappa": 6.0, "theta": 0.5}]}},
       {"when": {"alignment": 2}, "probability": 0.02,
        "traits": {"alignment": {"value": 0.0, "operation": "set"}}},
   ]}}

``"when"`` takes a value or a range ``[low, high]`` of a trait (either may be
``None``).

Combining directional cues
--------------------------

Combine directional cues such as alignment and chemotaxis as several
:class:`lgca.pipeline.ReorientationTermSpec` objects in one
:class:`lgca.pipeline.ReorientationSpec`. Their weighted scores add up, and
the sampler makes **one** stochastic transition of the complete channel
state.

A single cue does not need the spec: every term in the table below is also
an operator of its own, e.g. ``{"name": "chemotaxis", "parameters": {"beta":
2.0, "field": "signal"}}``, which stands for a ``ReorientationSpec`` with this
one term and works in every model family. ``random_walk`` moves cells to
uniformly random channels (``channels`` and ``species`` restrict it).

A **sequential pipeline** of two reorientation operators is a different
model: it makes two stochastic transitions, and the second does not simply
add a bias to the first. Use sequential operators for different biological
phases, not for terms that should compete in one decision.

How the cues are sampled
------------------------

Each term gives every channel ``i`` of a node a score ``w_i``, the score of
one cell in that channel: ``g · c_i`` for a vector field ``g`` such as a
gradient, the field value for a rest channel with ``resting_bias``. A channel
state scores the sum over its cells, and the terms add up weighted by their
``beta``. How the cells use these scores depends on the model:

- **With volume exclusion** the cells of each species at a node choose a new
  channel state ``s'`` together, among the states with as many cells:
  ``P(s') ∝ exp(Σ_k beta_k G_k(s'))``. Cells exclude each other, so they
  cannot all take the best channel.
- **Without volume exclusion** every cell chooses its channel on its own,
  ``P(i) ∝ exp(Σ_k beta_k w_ki)``, and any number of cells can share a
  channel. For the random walk and ``polar_alignment`` this is the rule of
  ``nove.random_walk`` and ``nove.dd_alignment``.
- **Identity-based models** first update their cell numbers in the same way
  and then place the node's cells on the occupied channels at random. The
  cues do not depend on the properties of individual cells, so it does not
  matter which cell takes which channel.

For a single cell at a node, the first two rules agree.

A term with a ``trait`` gives every cell of an identity-based model its own
weight, e.g. ``ReorientationTermSpec("polar_alignment", beta=1.0,
trait="alignment")`` for an alignment strength per cell: cell ``a`` scores
``beta * alignment_a * w_i`` in channel ``i``. Without volume exclusion
every cell still chooses its channel on its own. With it, the cells of a
node are no longer interchangeable, and the labelled state follows
``P(σ) ∝ exp(Σ_a s_a w_σ(a))``. If up to 8 channels take part (1D, square,
hexagonal and cubic lattices with up to two rest channels), this state is
drawn exactly. Placing the cells one after another would be faster but
samples a different distribution.

With more channels, the state is sampled with a Markov chain per node (all
nodes at once) that starts from a random arrangement and swaps the contents
of two channels with the heat-bath probability;
``ReorientationSpec(parameters={"sweeps": 10})`` sets its length, how often
every pair of channels is tried. With a single cue, ten sweeps agreed with
the exact distribution within sampling noise at all cell numbers tested. Two
strong cues, one of them with a ``trait``, can rank the channels differently
for every cell of a node, and the chain can then be caught in a state that no
single swap improves. The table shows how far from the exact distribution it
ended for three cells per node with the traits 1.5, 2 and 0 in two
``directed_motion`` cues at an angle of 75°, the second with the trait, on
a hexagonal lattice with three rest channels (total variation distance: 0 is
exact, 1 is all wrong; sampling noise up to 0.02).

==================  =========  ==========
``beta`` of both    10 sweeps  100 sweeps
==================  =========  ==========
3                   0.01       0.01
5                   0.04       0.01
8                   0.20       0.01
15                  0.35       0.36
==================  =========  ==========

This setting is an unfavourable one: among random angles and traits at
``beta = 8``, about one in fifty was off by more than 0.05. With cues this
strong, or with a :class:`~lgca.rules.CellWeights` term, compare the results of
10 and 100 sweeps. That they agree is no proof, as the last row shows: if you
can, use at most 8 channels, where the draw is exact.

Supported reorientation terms
-----------------------------

Use :func:`lgca.pipeline.list_reorientation_terms` to retrieve the names in
code. ``J(s')`` is the flux of a candidate state, the sum of the velocities of
its cells. Every term is a field of the lattice state together with a
coupling that turns it into a score; new terms are written the same way with
:func:`lgca.reorientation_term <lgca.rules.reorientation_term>`, and the
built-in ones are defined in :mod:`lgca.builtin_rules`.

.. list-table::
   :header-rows: 1
   :widths: 24 36 20 20

   * - Term (aliases)
     - Score
     - Coupling
     - Input
   * - ``random_walk`` (``uniform``)
     - 0: all states are equally likely.
     - rest
     - none
   * - ``resting_bias``
     - Number of cells in rest channels.
     - rest
     - at least one rest channel
   * - ``resting``
     - ``(log(p / (1 - p)) + log(v / r))`` times the cells in rest channels:
       a lone cell rests with the switching probability ``p``, e.g. the
       go-or-grow switch of the density (see below).
     - rest (or per cell)
     - at least one rest channel
   * - ``persistent_walk`` (``persistent_motion``)
     - ``J(s) · J(s')``: cells keep their direction.
     - flux
     - the node's cells
   * - ``polar_alignment``
     - ``J_nb · J(s')`` with the flux ``J_nb`` of the neighbours
       (``include_center`` adds the node's own flux, ``normalize`` divides by
       the number of cells: density-independent alignment).
     - flux
     - neighbouring cells
   * - ``nematic_alignment`` (``nematic``, ``alignment``)
     - Rewards sharing an axis with neighbouring cells:
       ``Σ_k n_k [(c_k · c_i)² - |c_k|² |c_i|² / d]`` for a cell in channel
       ``i`` (see below).
     - channels
     - neighbouring cells
   * - ``aggregation``
     - ``∇ρ · J(s')``: up the gradient of the cell density.
     - flux
     - cell density
   * - ``chemotaxis``
     - ``∇f · J(s')``: up the gradient of a field.
     - flux
     - ``parameters={"field": name}``
   * - ``directed_motion``
     - ``g · J(s')``: along a given vector field ``g``, e.g. a flow; its
       length sets the strength together with ``beta``.
     - flux
     - ``parameters={"field": name}``, a field of shape ``dims + (d,)``
   * - ``steric_repulsion``
     - Minus the number of cells at the node channel ``i`` points to: cells
       avoid crowded neighbours.
     - channels
     - cell density
   * - ``contact_guidance``
     - ``(n · c_i)² - |c_i|² / d`` for a cell in channel ``i``, with the unit
       director ``n``: along a director field.
     - channels
     - a vector field, default ``director``

All gradients are derivatives in lattice units, with a lattice spacing of one,
on every geometry. This includes the density gradient used by aggregation, so a
sensitivity ``beta`` has the same meaning on 1D, square, hexagonal, cubic and
Moore lattices.

Gradients are centred differences over the neighbouring nodes, taken with the
model's own ``gradient`` method; on the hexagonal lattice this accounts for
the row offsets, so a linear ramp in physical coordinates has its exact
gradient. At the edge of the lattice, the ghost nodes supply the values
beyond it. For the cell density these follow the boundary condition: wrapped
with periodic boundaries, zero beyond reflecting or absorbing walls. A named
field such as the chemotaxis signal follows the boundary condition of the
``pde`` operator that owns it, otherwise the lattice's: it wraps around a
periodic lattice, where a linear ramp falls back at the seam, and takes the
values at the edge beyond walls, where a ramp has half its slope.

Each reorientation operator reads named chemotaxis and contact-guidance
fields once, at its start, from their current arrays ``lgca.<field_name>``
(with ghost nodes). Change their values on the lattice with ``state.set_field``
in a rule of kind ``field`` listed before, or between steps through
``field[lgca.nonborder]``. Gradients take the values beyond the edge from the
boundary condition, not from the stored ghost nodes. Gradients and normalized
directors are computed once per operator, not per node. Contact guidance is
nematic: negating a director keeps its axis; rotating the axis changes the
cue.

A hexagonal lattice with periodic boundaries, or with the ``inflow`` boundary,
which is periodic along y, needs an even number of rows to step: only then
does a cell that crosses the seam along one channel return to its starting
node when it moves back along the opposite channel. A model with an odd number
of rows can be built and plotted, but stepping it (propagation alone included)
raises an error before the state or the random numbers change.

Phenotype switching with volume exclusion
-----------------------------------------

With volume exclusion, a cell that switches species needs a channel that is
free for its new species. ``phenotype_switch`` (and
``LatticeState.switch_phenotype``, on which it is built) lets every cell try
to switch on its own: a switching cell picks a random channel of its new
species at the node, in the set ``channels`` (by default all channels for the
rule, while the method keeps the cell's channel, ``channels="same"``), and
the switch fails if that channel is occupied. A cell switching with
probability ``p`` into a species with ``n`` cells in ``C`` channels thus
switches with probability ``p (1 - n / C)``, as does a cell that divides into
a random neighbouring site in lattice models.

- Cells that switch into the same species at a node pick distinct channels,
  as daughters do, so they never collide. If they outnumber the channels,
  those that pick one are chosen at random and the others fail.
- Occupancy is judged at the start of the step: a channel vacated by a cell
  that switches away is free only in the next step. Two cells of different
  species that would swap their species at a full node both stay.
- With ``channels="same"`` a cell keeps its channel and switches only if it
  is free for the new species; when cells of several species want the same
  channel, one of them, chosen at random, succeeds.

Cells whose switch fails keep their species. Without volume exclusion every
switch succeeds, and a switched cell goes to a random channel of the set.

Polar versus nematic composition
--------------------------------

``polar_alignment`` scores the dot product of a candidate state's flux with
the sum of the neighbours' fluxes, so opposite headings cancel.
``nematic_alignment`` instead sums squared dot products of velocities, weighted
by the numbers of cells in the neighbours' channels, so opposite headings
reinforce the same axis. Both can be combined with the other cues. The
``alignment`` interaction of ``get_lgca`` is polar.

The axis cues compare traceless tensors ``c cᵀ - |c|² I / d`` (``d`` the
spatial dimension): a cell moving along the axis scores above a resting cell,
which scores 0, and a cell moving across it below. Averaged over all
directions, moving scores like resting, so the cue orients cells without
making them rest or move more. In 2D these are the tensors of the
``nematic`` and ``contact_guidance`` interactions of earlier versions; in 1D
there is only one axis and the cues have no effect.

As a term of a ``ReorientationSpec``, ``alignment`` remains an alias of
``nematic_alignment`` for compatibility and warns that it is deprecated. To
keep an old model, replace it with ``nematic_alignment``; for directed
collective motion, choose ``polar_alignment``. Tutorial 3 uses the nematic
term by its full name, tutorial 2 the polar one.
