"""The lattice as an interaction sees it, and the operations it may apply.

A :class:`LatticeState` hides ghost nodes, dtypes and the differences between
the model families. Its channel states always have a species axis,
``dims + (n_species, K)``, so a rule written for one species works unchanged
for several, with or without volume exclusion.

Rules change the state through operations with a defined meaning per cell
("every cell dies with probability p"), which are implemented once for models
with volume exclusion (at most one cell per channel and species) and without
it (any number of cells per channel). The changes reach the model when
:meth:`LatticeState.commit` writes them back.
"""

from __future__ import annotations

import copy
import difflib
import functools
import itertools
from collections.abc import Sequence
from math import comb
from typing import Any

import numpy as np

__all__ = ["ContractWarning", "LatticeState"]

_KINDS = (None, "birth_death", "phenotype_switch", "reorientation", "field")
_WIDTH = {"field": 0, "reorientation": 1, "phenotype_switch": 2, "birth_death": 3, None: 4}
# the axes of the counts (species, channel) whose cells a kind keeps at every node
_KEPT = {"field": 2, "reorientation": 1, "phenotype_switch": 0}


class UnknownFieldError(KeyError):
    """A rule reads a field that the model does not declare in ``StateSpec.fields``."""


class ContractWarning(UserWarning):
    """A rule did what its declared kind does not allow, e.g. a reorientation that sets traits.

    The step is applied as the wider kind would apply it, but the model still
    reports the declared kind, e.g. that the rule conserves the cells. Shown
    once per rule and model. Tests should turn it into an error, with
    :func:`lgca.testing.strict_contracts` or
    ``warnings.simplefilter("error", ContractWarning)``;
    :func:`lgca.testing.check_interaction` does.
    """


def _unknown_attribute(state, owner, name):
    """The warning for a rule that sets the attribute ``name``, which ``owner`` (state or state.cells) does not have."""
    lgca = state._lgca
    model = lgca.__dict__.get("_compiled_model")
    fields = model.context.fields if model is not None else {}
    names = [known for known in dir(type(state if owner == "state" else state._cells)) if not known.startswith("_")]
    if name in fields:
        advice = f"set the field with state.set_field({name!r}, values)"
    elif name in (getattr(lgca, "props", None) or {}):
        advice = f"set the trait with state.cells.set_trait(which, {name!r}, values)"
    else:
        similar = difflib.get_close_matches(name, names, n=1)
        advice = f"did you mean {owner}.{similar[0]}?" if similar else "keep values of your own in a local variable"
    return f"{owner}.{name} = ... changes nothing in the model, as {owner} has no attribute {name!r}: {advice}"


# what NumPy says about code that does not work on the arrays of a state -> what to write instead
_ADVICE = {
    "truth value of an array": (
        "a rule acts at all nodes at once, and `if`, `and` and `min` ask one question for the whole lattice: "
        "np.where(condition, value, other) chooses at every node"),
    "read-only": (
        "the arrays that a rule reads cannot be changed in place: calculate new values and hand them to an operation of "
        "the state, e.g. state.set_field(name, values), state.remove_cells(p) or state.cells.set_trait(which, name, values)"),
}


def add_advice(exc):
    """Say in a note on ``exc``, an error in the code of a rule, what to write instead where that is known."""
    for words, advice in _ADVICE.items():
        if words in str(exc):
            exc.add_note(advice)


class LatticeState:
    """Interior channel states of an LGCA, with a species axis.

    Parameters
    ----------
    lgca : LGCA object
        A model with or without volume exclusion, and with one or several species or
        identity-based. The state of an identity-based model changes with
        :meth:`remove_cells`, :meth:`divide_cells`, :meth:`shuffle_cells` and the
        operations of :attr:`cells`; ``counts`` (its cells per channel) can be read but
        not assigned, and :meth:`add_cells` and :meth:`switch_phenotype` are not
        available.
    step : int, default=0
        Current time step, available as :attr:`step`.
    capacity : int, optional
        Cells per node at which a node counts as crowded, the scale that rules
        use in e.g. ``density / capacity``. It is not enforced: the only hard
        limit is volume exclusion, one cell per channel and species. Defaults
        to ``StateSpec.capacity`` of a model built from a spec, else to the
        model's ``capacity``, which is its ``K`` channels unless it was given
        one, for any number of species; :attr:`has_capacity` tells whether
        the model sets one.
    kind : {None, "birth_death", "phenotype_switch", "reorientation", "field"}
        Kind of the interaction that uses the state, whose contract the
        operations and :meth:`commit` check (see Notes). ``None``, for a
        state used outside a step, has no contract.

    Notes
    -----
    The kinds, from narrow to wide, and what a rule of each kind may do:

    - ``"field"`` changes fields (:meth:`set_field`), but no cells;
    - ``"reorientation"`` also moves cells between the channels of their
      node (:meth:`shuffle_cells`, ``cells.move``), keeping the cells of
      each species at every node and, in identity-based models, their traits;
    - ``"phenotype_switch"`` also changes species (:meth:`switch_phenotype`)
      or traits (``cells.set_trait``, ``cells.found_families``), keeping the
      cells at every node;
    - ``"birth_death"`` may do everything, e.g. remove, divide and add cells.

    An operation that the kind does not allow, or a commit that breaks the
    kind's conservation law (after ``counts`` was assigned), warns with
    :class:`ContractWarning`, once per rule and model, and the step
    goes on as with the wider kind. The model still reports the declared
    kind, e.g. that the rule conserves cells, so declare the kind the rule
    needs. Tests turn the warning into an error
    (:func:`lgca.testing.strict_contracts`).

    Randomness comes from :attr:`rng`, the model's generator, so seeded runs
    are reproducible. Probabilities and cell numbers passed to operations
    broadcast against the lattice: a scalar, an array of shape ``dims``, one
    value per species (shape ``(n_species,)`` or ``dims + (n_species,)``) or,
    for probabilities, one value per channel (``dims + (n_species, K)``).

    Examples
    --------
    >>> from lgca import get_lgca
    >>> lgca = get_lgca(geometry="square", dims=(10, 10), restchannels=1, density=0.5, seed=1)
    >>> state = LatticeState(lgca, kind="birth_death")
    >>> removed = state.remove_cells(0.1 * state.density / state.K)
    >>> added = state.divide_cells(0.2, channels="rest")
    >>> state.commit()
    """

    def __init__(self, lgca, *, step: int = 0, capacity: int | None = None, kind: str | None = None):
        from .ib_base import IBLGCA_base
        from .nove_ib_base import NoVE_IBLGCA_base

        if kind not in _KINDS:
            raise ValueError(f"kind must be one of {_KINDS}, got {kind!r}")
        self._lgca = lgca
        self._kind = kind
        self.fields_read: set[str] = set()  # names passed to field() or gradient(), for dependencies
        self._fields_written: dict[str, np.ndarray] = {}  # set_field(), written by commit()
        self._step = int(step)
        self._dims = tuple(int(size) for size in lgca.dims)
        # lgca.nonborder as slices: the interior as a view, without copying through index arrays
        self._interior = tuple(slice(lgca.r_int, lgca.r_int + size) for size in self._dims)
        self._identity = isinstance(lgca, IBLGCA_base)
        self._positions = None  # label, index and channel of the cells of an identity-based model, see Cells
        self._ghost_cells = None
        table = lgca._cell_table() if isinstance(lgca, NoVE_IBLGCA_base) else None
        if table is not None:  # the model holds a cell table: no lists to read
            interior = self._cells_from_table(lgca, *table)
        else:
            interior = np.asarray(lgca.nodes[self._interior])
            if self._identity:  # labelled cells: a table with one entry per cell
                self._positions = _cells_from_nodes(interior)
                interior = lgca._channel_counts(interior)
        self._has_species_axis = interior.ndim == len(self._dims) + 2
        if not self._has_species_axis:
            interior = interior[..., None, :]
        self._ve = not isinstance(lgca, NoVE_IBLGCA_base) if self._identity else lgca.nodes.dtype == bool
        # with volume exclusion counts are 0 or 1: small integers keep the temporaries of rules small
        self._dtype = np.int8 if self._ve else np.int64
        if not self._ve:
            _check_representable(interior)
        self._counts = interior.astype(self._dtype)
        n_species, channels = self._counts.shape[-2:]
        if capacity is None:  # StateSpec.capacity of a model built from a spec, if it sets one
            capacity = getattr(lgca, "_state_capacity", None)
        self._capacity_set = capacity is not None or not self._ve
        if capacity is None:
            capacity = getattr(lgca, "capacity", channels)  # K channels, whatever the number of species
        if isinstance(capacity, bool) or int(capacity) != capacity or capacity < 1:
            raise ValueError(f"capacity must be a positive integer, got {capacity!r}")
        self._capacity = int(capacity)
        self._law = kind  # the contract the state keeps: the kind, or a wider one after a ContractWarning
        self._owner = None  # the operator whose rule changes the state: warnings name it, once per operator
        self._read_only = False  # states given to cues, reorientation terms, reactions and stack builders
        self._taking_part = None  # for reorientation terms: mask of the channels the cells move among, None for all
        self._sensing_only = False  # states from sensing(), to read as well
        self._model_species = n_species
        self._shown = np.arange(n_species)  # the model's species that the rows of the counts stand for
        # what commit() compares with: counts may be assigned in classical models (identity-based cells
        # change only through operations, which check the kind before they change anything)
        self._initial = (None if self._identity or kind not in _KEPT
                         else _conserved(self._counts, kind, len(self._dims)).copy())

    def __setattr__(self, name, value):
        # a misspelt attribute, e.g. state.count, would change nothing in silence; fields_read is set in __init__
        if not (name.startswith("_") or name in self.__dict__ or hasattr(type(self), name) or name == "fields_read"):
            self._warn_once(f"attribute {name}", _unknown_attribute(self, "state", name))
        object.__setattr__(self, name, value)

    def __repr__(self) -> str:
        exclusion = "with" if self._ve else "without"
        return (f"LatticeState({self.geometry}, dims={self._dims}, n_species={self.n_species}, "
                f"K={self.K}, {exclusion} volume exclusion, step={self._step})")

    # ------------------------------------------------------------------ views

    @property
    def counts(self) -> np.ndarray:
        """Cells per channel, shape ``dims + (n_species, K)`` (read-only).

        Integers: ``int8`` with volume exclusion (0 or 1), else ``int64``;
        sums and products with other arrays give the wider type. The array
        does not change with later operations, so ``before - state.counts``
        gives the cells lost since ``before = state.counts``. Assign a new
        array to replace the whole state; the assignment is checked
        (non-negative integers, one cell per channel and species with volume
        exclusion).
        """
        view = self._counts.view()
        view.flags.writeable = False
        return view

    @counts.setter
    def counts(self, value) -> None:
        self._allow("assign counts", "field")  # the kind's law is checked by commit()
        if self._identity:
            raise TypeError("state.counts of an identity-based model can be read but not assigned: an "
                            "array of cell numbers does not say which cell went where. Change the "
                            "state with its operations, e.g. shuffle_cells, which move the cells' labels.")
        value = np.asarray(value)
        if value.shape == self._dims + (self.K,) and self.n_species == 1:
            value = value[..., None, :]
        if value.shape != self._counts.shape:
            raise ValueError(f"counts must have shape {self._counts.shape}, got {value.shape}")
        if value.dtype == bool:
            self._counts = value.astype(self._dtype)
            return
        if not np.issubdtype(value.dtype, np.integer):
            if not np.issubdtype(value.dtype, np.number) or not np.all(np.isfinite(value)):
                raise ValueError("counts must be finite numbers")
            if np.any(value != np.round(value)):
                raise ValueError("counts must be non-negative integers")
        if np.any(value < 0):
            raise ValueError("counts must be non-negative integers")
        if self._ve and np.any(value > 1):
            raise ValueError("with volume exclusion a channel holds at most one cell of each species")
        _check_representable(value)
        self._counts = value.astype(self._dtype, copy=True)

    @property
    def density(self) -> np.ndarray:
        """Cells per node, shape ``dims``."""
        species = self.species_density
        return species[..., 0].copy() if species.shape[-1] == 1 else species.sum(axis=-1)

    @property
    def species_density(self) -> np.ndarray:
        """Cells per node and species, shape ``dims + (n_species,)``."""
        return self._counts @ np.ones(self._counts.shape[-1], dtype=np.int64)  # faster than sum(-1)

    @property
    def flux(self) -> np.ndarray:
        """Sum of the velocities of the cells at each node, shape ``dims + (d,)``."""
        velocities = self._counts[..., :self.velocitychannels].sum(axis=-2)
        return velocities @ np.asarray(self.c, dtype=float).T

    def sensing(self, species) -> LatticeState:
        """The state with only the cells of ``species`` (an index or a list of indices), to read.

        For cues that sense some species only, e.g. cells that align with
        their own species: ``counts``, ``density``, ``flux`` and the other
        views of the returned state count only these cells. Its operations
        raise ``TypeError``, and it cannot be committed: change the state itself.

        ``species`` counts the species that this state shows, as the species axis of
        ``counts`` does. A state of ``sensing`` shows only those it was asked for: a
        reorientation term with ``sensed_species=[1, 2]`` finds the cells of species 1 in
        ``counts[..., 0, :]`` and with ``state.sensing(0)``.
        """
        return self._showing(_species_indices(species, self.n_species))

    def _sensing_of_model(self, species) -> LatticeState:
        """``sensing`` with the numbers of the model's species, for the ``sensed_species`` of a cue, whose term may
        show some species only; of the named species, the state shows those that it shows itself."""
        rows = np.flatnonzero(np.isin(self._shown, _species_indices(species, self._model_species)))
        if not len(rows):
            raise ValueError(f"species {species!r} cannot be sensed here: this state shows only the cells of species "
                             f"{self._shown.tolist()}, e.g. the sensed_species of the term that a cue belongs to; name one "
                             "of these, or let the term sense the others too")
        return self._showing(rows)

    def _showing(self, rows) -> LatticeState:
        """The state with only the given rows of the species axis, to read."""
        view = self._copy()
        view._counts = self._counts[..., rows, :]
        view._shown = self._shown[rows]
        view._sensing_only = True
        return view

    def _for_reading(self) -> LatticeState:
        """The state for a function that only reads it, e.g. a cue; it shares the arrays and changes nothing."""
        if self._read_only:
            return self
        view = self._copy()
        view._read_only = True
        return view

    def _copy(self) -> LatticeState:
        """A shallow copy for reading, with cells of its own, so that its flags hold for ``cells`` too."""
        view = copy.copy(self)
        if self._positions is not None:
            view._positions = dict(self._positions)
        return view

    @property
    def cells(self):
        """The cells of an identity-based model, one entry per cell (:class:`~lgca.cells.Cells`).

        Gives each cell's label, node, channel and traits, and operations on
        individual cells (``kill``, ``divide``, ``move``, ``set_trait``).
        """
        if self._positions is None:
            raise TypeError("state.cells exists in identity-based models; in models without identities, cells "
                            "have no labels, so rules use state.counts and the operations")
        return self._cells

    @property
    def _cells(self):
        from .cells import Cells

        return Cells(self)

    def neighbor_sum(self, values) -> np.ndarray:
        """Sum of ``values`` over each node's neighbours, excluding the node.

        ``values`` has shape ``dims`` or ``dims + (...)``. Outside the lattice,
        values wrap around with periodic boundaries and are zero otherwise,
        as there are no cells beyond reflecting or absorbing walls. That holds
        for the values of a field too, whatever its boundary condition.
        """
        values = np.asarray(values)
        if values.shape[:len(self._dims)] != self._dims:
            raise ValueError(f"values must start with the lattice shape {self._dims}, got {values.shape}")
        return self._lgca.nb_sum(self._pad(values))[self._interior]

    def neighbor_values(self, values) -> np.ndarray:
        """``values`` at the neighbour each velocity channel points to, shape ``dims + (velocitychannels,)``.

        ``values`` has shape ``dims``. Beyond the lattice edge they wrap
        around with periodic boundaries and are zero otherwise, as in
        :meth:`neighbor_sum`, which is their sum over the channels.
        """
        values = np.asarray(values, dtype=float)
        if values.shape != self._dims:
            raise ValueError(self._not_lattice_shaped(values.shape))
        return self._lgca.channel_weight(self._pad(values))[self._interior]

    def _not_lattice_shaped(self, shape) -> str:
        """The message for values that should have one entry per node, with the usual cause."""
        message = f"values must have the lattice shape {self._dims}, got {shape}"
        if shape[:len(self._dims)] == self._dims and shape[len(self._dims):] in {
                (self.n_species,), (self.n_species, self.K)}:
            message += ("; state.counts has a species axis, dims + (n_species, K) also for one species: "
                        "sum over it as well, state.counts.sum(axis=(-2, -1)), or use state.density")
        return message

    def gradient(self, values) -> np.ndarray:
        """Gradient of a scalar field in lattice units, shape ``dims + (d,)``.

        ``values`` is an array of shape ``dims`` or the name of a field (see
        :meth:`field`). Differences are centred everywhere, using ghost nodes
        beyond the lattice edge: an array gets the ghost values of
        :meth:`neighbor_sum` (wrapped with periodic boundaries, zero
        otherwise), a named field those of its boundary condition (see
        :meth:`set_field`), so pass a field by name:
        ``state.gradient(state.field(name))`` takes it as 0 beyond walls. This
        is the convention of the model's own ``gradient`` method.
        """
        if isinstance(values, str):
            name, padded = values, np.asarray(self._padded_field(values), dtype=float)
            stored = np.shape(getattr(self._lgca, name))[:len(self._dims)]
            if stored != self._dims and name not in self._fields_written:
                # stored with ghost nodes, which a write to the interior alone, lgca.<name>[lgca.nonborder],
                # leaves as they were
                padded = _pad_field(self._lgca, name, padded[self._interior])
        else:
            values = np.asarray(values, dtype=float)
            if values.shape != self._dims:
                raise ValueError(self._not_lattice_shaped(values.shape))
            padded = self._pad(values)
        if padded.shape != np.shape(self._lgca.cell_density)[:len(self._dims)]:
            raise ValueError("gradient needs a scalar field with one value per node")
        return self._lgca.gradient(padded)[self._interior]

    def field(self, name: str) -> np.ndarray:
        """A named field from ``StateSpec.fields``, shape ``dims + (...)`` (read-only)."""
        values = np.asarray(self._padded_field(name))
        if values.shape[:len(self._dims)] != self._dims:
            values = values[self._interior]
        values = values.view()
        values.flags.writeable = False
        return values

    def set_field(self, name: str, values) -> None:
        """Replace the values of the field ``name`` at every node; written into the model by :meth:`commit`.

        ``values`` has the shape of :meth:`field`, ``dims + (...)``. Beyond the lattice edge the
        field takes the values of its boundary condition, which later rules see in
        :meth:`gradient`: that of the ``pde`` operator that owns the field (of several, the one that
        updated it last), otherwise the lattice's (the field wraps around where the lattice does, and
        takes the values at the edge elsewhere). Rules that change fields but no cells have the kind
        ``"field"``, e.g. a matrix degraded by the cells::

            @interaction(kind="field", families="classical")
            def degradation(state, rate=0.1):
                state.set_field("ecm", state.field("ecm") * (1 - rate * state.density / state.capacity))

        A ``pde`` operator (but for ``solver="steady"``, which does not go on from the values before) needs a
        field that is nowhere negative and raises ``ValueError`` otherwise. A
        rule that takes a fixed amount per cell must not take more than is there, e.g.
        ``np.maximum(state.field("food") - rate * state.density, 0)``.
        """
        self._allow("set fields", "field")
        current = self.field(name)
        values = np.asarray(values, dtype=float)
        if values.shape != current.shape:
            raise ValueError(f"field {name!r} has shape {current.shape}; set_field got {values.shape}")
        if not np.all(np.isfinite(values)):
            raise ValueError(f"the new values of field {name!r} must be finite")
        self._fields_written[name] = values.copy()

    @property
    def fields_written(self) -> tuple[str, ...]:
        """Names of the fields changed with :meth:`set_field`."""
        return tuple(self._fields_written)

    def _padded_field(self, name):
        """The field with ghost nodes: as the model stores it, or filled by the field's boundary condition."""
        if not hasattr(self._lgca, name):
            raise UnknownFieldError(f"state.fields.{name} does not exist; declare the field in StateSpec.fields")
        self.fields_read.add(name)
        values = np.asarray(getattr(self._lgca, name))
        if name in self._fields_written:
            new = self._fields_written[name]
            if values.shape[:len(self._dims)] != self._dims:
                new = _pad_field(self._lgca, name, new)
            values = new
        padded = np.shape(self._lgca.cell_density)[:len(self._dims)]
        if values.shape[:len(self._dims)] == padded:
            return values
        if values.shape[:len(self._dims)] != self._dims:
            raise ValueError(f"field {name!r} has shape {values.shape}, which does not match the lattice; its first "
                             f"axes must be those of the lattice, {self._dims}")
        return _pad_field(self._lgca, name, values)

    @property
    def dims(self) -> tuple[int, ...]:
        """Lattice shape without ghost nodes."""
        return self._dims

    @property
    def n_species(self) -> int:
        return self._counts.shape[-2]

    @property
    def K(self) -> int:
        """Channels per node and species."""
        return self._counts.shape[-1]

    @property
    def velocitychannels(self) -> int:
        return int(self._lgca.velocitychannels)

    @property
    def restchannels(self) -> int:
        return self.K - self.velocitychannels

    @property
    def capacity(self) -> int:
        """Cells per node at which a node counts as crowded (not enforced)."""
        return self._capacity

    @property
    def has_capacity(self) -> bool:
        """Whether the model sets a capacity (``StateSpec.capacity``).

        Models without volume exclusion always have one. With volume
        exclusion it is optional: a soft limit on all cells of a node, in
        addition to the channels, e.g. for competition between species.
        """
        return self._capacity_set

    @property
    def volume_exclusion(self) -> bool:
        return self._ve

    @property
    def identity_based(self) -> bool:
        """Whether cells carry labels and traits (see :attr:`cells`)."""
        return self._identity

    @property
    def c(self) -> np.ndarray:
        """Velocity vectors of the velocity channels, shape ``(d, velocitychannels)`` (read-only).

        All models of a geometry share the array; scale a copy, e.g.
        ``state.c / np.linalg.norm(state.c, axis=0)``.
        """
        return np.asarray(self._lgca.c)

    @property
    def rng(self) -> np.random.Generator:
        return self._lgca.rng

    @property
    def step(self) -> int:
        return self._step

    @property
    def geometry(self) -> str:
        return self._lgca.geometry

    @property
    def boundary(self) -> str:
        return self._lgca.bc

    @property
    def kind(self) -> str | None:
        return self._kind

    # ------------------------------------------------------------- operations

    def remove_cells(self, p) -> np.ndarray:
        """Every cell dies independently with probability ``p``.

        Returns the number of removed cells per node and species.
        """
        self._allow("remove cells", "birth_death")
        if self._identity:
            cells = self._cells
            dying = self.rng.random(len(cells)) < self._per_cell(self._probability(p, "p"))
            removed = self._per_node(cells.index[dying])
            cells.kill(dying)
            return removed
        p = self._probability(p, "p")
        if self._ve:  # a channel holds at most one cell: one random number each
            removed = self._counts * (self.rng.random(self._counts.shape) < p)
        else:
            removed = occupied_binomial(self.rng, self._counts, p)
        self._counts = self._counts - removed  # a new array: one that a rule read before keeps its values
        return removed.sum(axis=-1)

    def divide_cells(self, p, channels: Any = "all") -> np.ndarray:
        """Every cell divides with probability ``p``; the daughter has its species.

        Daughters go to free channels of the set ``channels`` (see
        :meth:`add_cells`). With volume exclusion, a division fails when its
        species has no free channel left in the set; which divisions fail is
        random. Without volume exclusion,
        ``channels="same"`` puts each daughter in its mother's channel.

        In identity-based models the daughters inherit their mother's traits
        (see :meth:`lgca.cells.Cells.divide`).

        Returns the number of added cells per node and species.
        """
        self._allow("divide cells", "birth_death")
        if self._identity:
            cells = self._cells
            dividing = self.rng.random(len(cells)) < self._per_cell(self._probability(p, "p"))
            daughters = cells.divide(dividing, channels=channels)
            return self._per_node(cells.index[daughters])
        daughters = occupied_binomial(self.rng, self._counts, self._probability(p, "p"))
        if isinstance(channels, str) and channels == "same":
            if self._ve:
                raise ValueError("channels='same' needs a model without volume exclusion: "
                                 "with it, the mother's channel is occupied")
            _check_room(self.density, daughters.sum(axis=(-2, -1)))
            self._counts = self._counts + daughters
            return daughters.sum(axis=-1)
        return self.add_cells(daughters.sum(axis=-1), channels=channels)

    def add_cells(self, n, channels: Any = "all") -> np.ndarray:
        """Add ``n`` cells per node and species to free channels.

        ``channels`` is ``"all"``, ``"rest"``, ``"velocity"``, a sequence of
        channel indices (a repeated index counts once) or a boolean mask of
        length ``K`` (one of integers is refused), or a mapping from
        species to one of these, e.g. ``{0: "velocity", 1: "rest"}`` (species
        left out use all channels); the new cells are spread uniformly over
        the free channels of this set. With volume
        exclusion, a species gets at most as many cells as it has free
        channels in the set. :attr:`capacity` is not enforced; rules that
        should slow down near it scale their rates, e.g. with
        ``1 - density / capacity``.

        Returns the number of added cells per node and species.
        """
        self._require_classical("add_cells", "new cells need traits; let cells divide instead "
                                "(divide_cells or state.cells.divide)")
        self._allow("add cells", "birth_death")
        wanted = self._number(n, "n")
        allowed = self._channel_sets(channels)
        if not self._ve:
            _check_room(self.density, wanted.sum(axis=-1))
            added = self._spread(wanted, allowed)
            self._counts = self._counts + added
            return wanted
        free = (self._counts == 0) & allowed
        granted = np.minimum(wanted, free.sum(axis=-1))
        self._counts = self._counts + self._choose(free, granted).astype(self._dtype)
        return granted

    def switch_phenotype(self, rates, channels: Any = "same") -> np.ndarray:
        """Every cell of species ``a`` becomes species ``b`` with probability ``rates[a][b]``.

        ``rates`` has shape ``(n_species, n_species)`` or
        ``dims + (n_species, n_species)``; the diagonal is ignored and each
        row's other entries must sum to at most one. The number of cells at
        every node is kept.

        With ``channels="same"`` a cell keeps its channel. Otherwise a switched
        cell moves to a random channel of its new species in the given set (see
        :meth:`add_cells`). With volume exclusion, the switch fails if that
        channel is occupied; a single switching cell into a species with ``n``
        cells in ``C`` channels thus succeeds with probability ``1 - n / C``.
        Cells that switch into the same species at a node aim at distinct
        channels; if they are more than the channels, those that aim at one
        are chosen at random and the others fail. With ``channels="same"`` a
        cell succeeds if its channel is free for the new species; cells of
        different species that want the same channel get one random winner.
        Occupancy is judged before the switch: a channel vacated by a cell
        that switches away is not available in the same step. Cells whose
        switch fails keep their species.

        Returns the number of switches per node, shape
        ``dims + (n_species, n_species)``, from species ``a`` (row) to ``b``.
        """
        self._require_classical("switch_phenotype", "they have one species; change the traits of "
                                "cells with state.cells.set_trait")
        self._allow("switch species", "phenotype_switch")
        transition = self._transition_matrix(rates)
        same = isinstance(channels, str) and channels == "same"
        allowed = None if same else self._channel_sets(channels)
        if self._ve:
            return self._switch_ve(transition, allowed)
        return self._switch_nove(transition, allowed)

    def shuffle_cells(self, channels: Any = "all", species: int | Sequence[int] | None = None) -> None:
        """Rearrange each node's cells uniformly at random within a channel set.

        Cells of each species in the set ``channels`` are placed on its
        channels anew, uniformly at random; cells outside the set stay put.
        ``species`` restricts the shuffle to some species. A random walk is
        ``shuffle_cells()``, and moving cells that keep resting cells in place
        use ``shuffle_cells("velocity")``.

        In identity-based models the cells keep their labels: the labelled
        cells in the set are placed on the new positions in random order.
        """
        self._allow("move cells", "reorientation")
        allowed = self._channel_sets(channels)
        selected = np.zeros(self.n_species, dtype=bool)
        selected[slice(None) if species is None else _species_indices(species, self.n_species)] = True
        mask = selected[:, None] & allowed
        number = (self._counts * mask) @ np.ones(self.K, dtype=np.int64)
        cleared = self._counts * ~mask
        if self._ve:  # every node draws a state of the set's channels
            for moving in np.flatnonzero(mask.any(axis=-1)):
                where = np.flatnonzero(mask[moving])
                if where[-1] - where[0] + 1 == len(where):  # contiguous: a slice is faster
                    where = slice(where[0], where[-1] + 1)
                cleared[..., moving, where] = random_occupancy(self.rng, number[..., moving], mask[moving].sum())
        else:
            cleared += self._spread(number, allowed)
        if self._identity:  # one species: place the cells of the set on the new cell numbers
            self._place_cells(cleared[..., 0, :], mask[0])
        self._counts = cleared

    def commit(self) -> None:
        """Write the state into the model's interior nodes.

        If assigned ``counts`` break the conservation law of the kind, this
        warns with :class:`ContractWarning` (see the class notes). Ghost
        nodes are left to the model's boundary conditions.
        """
        if self._sensing_only:
            raise TypeError("a state from sensing() shows some species only and cannot be committed")
        self._allow("be committed", "field")
        if self._initial is not None:
            self._check_law()
        lgca = self._lgca
        if self._ghost_cells is not None:
            cells, (ghost_labels, ghost_slots) = self._cells, self._ghost_cells
            slots = lgca._slot_table()["padded"][cells.index * self.K + cells.channel]
            lgca._set_cell_table(np.concatenate([cells.label, ghost_labels]),
                                 np.concatenate([slots, ghost_slots]))
        elif self._identity:
            lgca.nodes[self._interior] = _nodes_from_cells(self._cells, self._counts[..., 0, :],
                                                           lgca.nodes.dtype)
        else:
            interior = self._counts if self._has_species_axis else self._counts[..., 0, :]
            lgca.nodes[self._interior] = interior
        lgca.update_dynamic_fields()
        for name, values in self._fields_written.items():
            stored = np.asarray(getattr(lgca, name))
            if stored.shape[:len(self._dims)] == self._dims:
                setattr(lgca, name, values)
            else:  # stored with ghost nodes, filled by the field's boundary condition
                setattr(lgca, name, _pad_field(lgca, name, values))

    # --------------------------------------------------------------- helpers

    def _allow(self, operation, kind):
        """Check, before anything changes, that the rule's kind allows ``operation``.

        ``kind`` is the narrowest kind that allows it. A rule of a narrower kind gets a
        ContractWarning, and the state then keeps the law of ``kind``, as if the rule were declared so.
        """
        if self._read_only:
            raise TypeError(f"this state is for reading only and cannot {operation}: cues, reorientation terms, "
                            "reactions and stack builders read the model; interactions change it")
        if self._sensing_only:
            raise TypeError(f"a state from sensing() is for reading only and cannot {operation}: change the state "
                            "itself, some species with a value per species, e.g. state.remove_cells([0, 0.1]), or "
                            "with species= of shuffle_cells")
        if _WIDTH[kind] > _WIDTH[self._law]:
            self._breach(operation, kind)

    def _warn_once(self, topic, message):
        """Warn about ``topic`` once per operator and model (every time for a state used outside a step)."""
        from ._warnings import is_silent, warn_user

        if is_silent():  # nor count as shown
            return
        shown = None if self._owner is None else self._owner.__dict__.setdefault("_contract_breaches", set())
        if shown is None or topic not in shown:
            warn_user(message)
            if shown is not None:
                shown.add(topic)

    def _breach(self, operation, kind):
        """Warn that the rule did what its kind does not allow (once per operator, but every time where the warning
        is an error); keep the law of ``kind``."""
        from ._warnings import is_error, is_silent, warn_user

        if is_silent():  # nor count as shown
            self._law = kind
            return
        owner = self._owner
        shown = None if owner is None else owner.__dict__.setdefault("_contract_breaches", set())
        if shown is None or operation not in shown or is_error(ContractWarning):
            # constant text: Python shows a warning once per text and line, so it is not repeated every step
            rule = f"{owner.name}: a {self._kind} rule" if owner is not None else f"a {self._kind} rule"
            warn_user(f"{rule} may not {operation}. The step goes on as with kind={kind!r}, but the model "
                      f"still reports kind {self._kind!r}, e.g. in its metadata; declare the rule with "
                      f"kind={kind!r}", ContractWarning)
            if shown is not None:
                shown.add(operation)
        self._law = kind

    def _check_law(self):
        """Compare the classical cells with the start; a breach of the law warns and widens it."""
        if self._law not in _KEPT:
            return
        dims = len(self._dims)
        for law in _KEPT:
            if _WIDTH[law] < _WIDTH[self._law]:
                continue
            if np.array_equal(_conserved(self._initial, law, dims), _conserved(self._counts, law, dims)):
                break
        else:
            law = "birth_death"
        if law != self._law:
            self._breach({"reorientation": "move cells", "phenotype_switch": "switch species",
                          "birth_death": "change the number of cells at a node"}[law], law)

    def _cells_from_table(self, lgca, labels, slots):
        """Cells from the model's table (labels, padded slots); returns the counts per channel."""
        from .cells import cell_positions

        K = int(lgca.K)
        inner = lgca._slot_table()["interior"][slots]
        inside = inner >= 0
        self._ghost_cells = (labels[~inside], slots[~inside])  # in flight beyond a wall
        self._positions = cell_positions(label=labels[inside], index=inner[inside] // K, channel=inner[inside] % K)
        counts = np.bincount(inner[inside], minlength=int(np.prod(self._dims)) * K)
        return counts.reshape(self._dims + (K,))

    def _require_classical(self, operation, reason):
        if self._identity:
            raise TypeError(f"{operation} is not available in identity-based models: {reason}")

    def _cells_changed(self):
        """Recount the cells per channel after an operation on the cell table."""
        cells = self._cells
        n_slots = int(np.prod(self._dims)) * self.K
        counts = np.bincount(cells.index * self.K + cells.channel, minlength=n_slots)
        self._counts = counts.reshape(self._dims + (1, self.K))

    def _per_cell(self, values):
        """Values that broadcast against ``dims + (1, K)``, looked up for every cell."""
        values = np.broadcast_to(values, self._dims + (1, self.K)).reshape(-1, self.K)
        return values[self._cells.index, self._cells.channel]

    def _per_node(self, index):
        """Number of cells per node and species (one species) from node indices."""
        counts = np.bincount(index, minlength=int(np.prod(self._dims)))
        return counts.reshape(self._dims + (1,))

    def _place_cells(self, counts, channels):
        """Put the cells in the channel set on the new cell numbers ``counts``, in random order."""
        cells = self._cells
        inside = channels[cells.channel]
        K = self.K
        # slots of the set in node order, one per new cell, and the set's cells in node order
        slots = np.repeat(np.arange(counts.size), (counts * channels).ravel().astype(np.intp, copy=False))
        moving = np.flatnonzero(inside)
        order = np.argsort(cells.index[moving] + self.rng.random(len(moving)))  # by node, random within
        channel = cells.channel.copy()
        channel[moving[order]] = slots % K
        cells._set(channel=channel)

    def _pad(self, values):
        """Embed interior values in the padded lattice according to the boundary."""
        width = int(self._lgca.r_int)
        ndim = len(self._dims)
        # inflow boundaries are reflecting in x and periodic in y
        wrapped = {"periodic": range(ndim), "inflow": range(1, ndim)}.get(self.boundary, ())
        for axis in range(ndim):
            pad_width = [(0, 0)] * values.ndim
            pad_width[axis] = (width, width)
            values = np.pad(values, pad_width, mode="wrap" if axis in wrapped else "constant")
        return values

    def _probability(self, p, name):
        values = self._broadcastable(p, name, per_channel=True).astype(float, copy=False)
        if not np.all(np.isfinite(values)):
            raise ValueError(f"{name} must contain probabilities between 0 and 1, not NaN or infinity")
        if np.any((values < 0) | (values > 1)):
            hint = ("; without volume exclusion a node can hold more than its capacity, so a rate "
                    "proportional to density / capacity may need np.minimum(..., 1)"
                    if not self._ve and values.max() > 1 else "")
            raise ValueError(f"{name} must contain probabilities between 0 and 1, got values from "
                             f"{values.min():.3g} to {values.max():.3g}{hint}")
        return values

    def _number(self, n, name):
        values = np.asarray(n)
        if values.dtype == bool or not np.issubdtype(values.dtype, np.number):
            raise ValueError(f"{name} must contain non-negative integers")
        values = self._broadcastable(values, name, per_channel=False)
        if not np.all(np.isfinite(values)) or np.any(values < 0) or np.any(values != np.round(values)):
            raise ValueError(f"{name} must contain non-negative integers")
        shape = self._dims + (self.n_species, 1)
        values = np.broadcast_to(values, shape)
        _check_representable(values)
        return values[..., 0].astype(np.int64)

    def _broadcastable(self, value, name, per_channel):
        """Reshape a scalar or per-node, per-species or per-channel array to broadcast
        against ``dims + (n_species, K)``."""
        value = np.asarray(value)
        dims, species = self._dims, (self.n_species,)
        shapes = {(): value, dims: value[..., None, None], dims + species: value[..., None]}
        if species != dims:
            shapes[species] = value[..., None]
        if per_channel:
            shapes[dims + species + (self.K,)] = value
        if value.shape in shapes:
            return shapes[value.shape]
        expected = ["()", str(dims), str(dims + species)]
        if species != dims:
            expected.append(str(species))
        if per_channel:
            expected.append(str(dims + species + (self.K,)))
        raise ValueError(f"{name} has shape {value.shape}; expected one of {', '.join(expected)}")

    def _channel_mask(self, channels):
        return channel_mask(channels, self.K, self.velocitychannels)

    def _channel_sets(self, channels):
        """Allowed channels per species, shape ``(n_species, K)``."""
        if isinstance(channels, dict):
            normalized = {}
            for species, selection in channels.items():
                if isinstance(species, str) and species.isdecimal():
                    species = int(species)  # object keys of a model file are strings
                index = int(_species_indices(species, self.n_species)[0])
                if np.ndim(species) != 0 or index in normalized:
                    raise ValueError("channels must name each species by one distinct integer index")
                normalized[index] = selection
            return np.stack([self._channel_mask(normalized.get(species, "all"))
                             for species in range(self.n_species)])
        return np.broadcast_to(self._channel_mask(channels), (self.n_species, self.K))

    def _spread(self, number, allowed):
        """Distribute ``number`` cells per node and species uniformly over allowed channels."""
        number = np.asarray(number, dtype=np.int64)
        # many cells: one multinomial draw per node and species (a float sum cannot overflow)
        if number.sum(dtype=np.float64) > 20 * number.size:
            weights = allowed / allowed.sum(axis=-1, keepdims=True)
            return occupied_multinomial(self.rng, number, weights)
        # every cell picks a channel of its species' set, and the picks are counted (np.repeat takes counts of
        # the platform's index integer, int32 in the browser, so the int64 counts are cast)
        spread = np.zeros(number.shape + (self.K,), dtype=np.int64)
        for species in range(number.shape[-1]):
            options = np.flatnonzero(allowed[species])
            cells = number[..., species].ravel()
            rows = np.repeat(np.arange(cells.size), cells.astype(np.intp, copy=False))
            picks = options[self.rng.integers(0, len(options), len(rows))]
            spread[..., species, :] = np.bincount(rows * self.K + picks,
                                                  minlength=cells.size * self.K).reshape(spread.shape[:-2] + (self.K,))
        return spread

    def _choose(self, free, number):
        """Occupy ``number`` uniformly chosen channels among the ``free`` ones (volume exclusion)."""
        chosen = np.zeros(self._counts.shape, dtype=np.int64)
        number = np.broadcast_to(number, self._counts.shape[:-1])
        rows = np.nonzero(number)  # only the nodes and species that gain cells
        if not len(rows[0]):
            return chosen
        free = np.broadcast_to(free, self._counts.shape)[rows]
        scores = np.where(free, self.rng.random(free.shape), np.inf)
        # the number-th smallest score of each row is the threshold
        threshold = np.take_along_axis(np.sort(scores, axis=-1), (number[rows] - 1)[:, None], axis=-1)
        chosen[rows] = free & (scores <= threshold)
        return chosen

    def _transition_matrix(self, rates):
        n_species = self.n_species
        rates = np.asarray(rates, dtype=float)
        pair = (n_species, n_species)
        if rates.shape not in (pair, self._dims + pair):
            raise ValueError(f"rates must have shape {pair} or {self._dims + pair}, got {rates.shape}")
        if not np.all(np.isfinite(rates)):
            raise ValueError("rates must contain probabilities between 0 and 1, not NaN or infinity (e.g. from "
                             "a parameter that is NaN)")
        if np.any((rates < 0) | (rates > 1)):
            raise ValueError(f"rates must contain probabilities between 0 and 1, got values from "
                             f"{rates.min():.3g} to {rates.max():.3g}; clip them, np.clip(rates, 0, 1)")
        transition = rates.copy()
        diagonal = np.arange(n_species)
        transition[..., diagonal, diagonal] = 0
        leaving = transition.sum(axis=-1)
        if np.any(leaving > 1 + 1e-12):
            raise ValueError("the switching probabilities of each species must sum to at most 1")
        transition[..., diagonal, diagonal] = np.clip(1 - leaving, 0, 1)
        return transition

    def _switch_nove(self, transition, allowed):
        counts = self._counts
        moves = occupied_multinomial(self.rng, counts, transition[..., :, None, :])  # dims + (from, K, to)
        switched = moves.sum(axis=-2) * (1 - np.eye(self.n_species, dtype=np.int64))
        if allowed is None:
            self._counts = np.swapaxes(moves.sum(axis=-3), -1, -2)
        else:
            stay = np.einsum("...aka->...ak", moves)
            self._counts = stay + self._spread(switched.sum(axis=-2), allowed)
        return switched

    def _switch_ve(self, transition, allowed):
        n_species, K = self.n_species, self.K
        shape = (-1, n_species, K)  # the nodes in one row
        before = self._counts.reshape(shape)
        after = before.copy()
        switched = np.zeros((len(before), n_species, n_species), dtype=np.int64)
        # random numbers are drawn for all channels, but only those of the cells are looked at
        cells = np.flatnonzero(before)
        row, channel = np.divmod(cells, K)
        node, own = np.divmod(row, n_species)
        draws = self.rng.random(self._counts.shape).ravel()[cells]
        rates = transition.reshape(-1, n_species)  # one row per species, or per node and species
        row = own if transition.ndim == 2 else row
        target, cumulative = np.zeros(len(cells), dtype=np.int64), np.zeros(len(rates))
        for species in range(n_species - 1):
            cumulative = cumulative + rates[:, species]
            target += draws >= cumulative[row]
        for species in range(n_species):
            chosen = np.flatnonzero((target == species) & (own != species))  # the cells that aim at this species
            if not len(chosen):
                continue
            scores = self.rng.random(self._counts.shape).ravel()[cells[chosen]]
            where = node[chosen]
            free = before[:, species] == 0
            if allowed is None:
                # one winner per channel among the species that want its free slot
                slot = where * K + channel[chosen]
                order = np.lexsort((scores, slot))
                accepted = order[(_rank(slot[order]) == 0) & free.ravel()[slot[order]]]
                after[where[accepted], species, channel[chosen[accepted]]] = 1
            else:
                # the switchers aim at distinct random channels of the set (at most one per
                # channel, the others fail) and succeed where the channel was free before
                options = np.flatnonzero(allowed[species])
                aiming = np.minimum(np.bincount(where, minlength=len(before)), len(options))
                nodes = np.flatnonzero(aiming)
                landed = np.zeros((len(nodes), K), dtype=bool)
                landed[:, options] = random_occupancy(self.rng, aiming, len(options))[nodes]
                landed &= free[nodes]
                number = np.zeros(len(before), dtype=np.int64)
                number[nodes] = landed.sum(axis=-1)
                order = np.lexsort((scores, where))
                accepted = order[_rank(where[order]) < number[where[order]]]
                after[nodes, species] += landed
            accepted = chosen[accepted]
            after[node[accepted], own[accepted], channel[accepted]] -= 1
            pairs = np.bincount(node[accepted] * n_species + own[accepted], minlength=len(before) * n_species)
            switched[..., species] = pairs.reshape(-1, n_species)
        self._counts = after.reshape(self._counts.shape)
        return switched.reshape(self._dims + (n_species, n_species))


def _rank(groups):
    """The position of every entry within its group; ``groups`` is sorted."""
    first = np.flatnonzero(np.r_[True, groups[1:] != groups[:-1]])
    return np.arange(len(groups)) - np.repeat(first, np.diff(np.r_[first, len(groups)]))


@functools.lru_cache(maxsize=64)
def occupations(channels, cells):
    """All states of ``channels`` channels with ``cells`` of them occupied, one per row (read-only).

    Cached, and shared by the uniform placement of cells (:func:`random_occupancy`) and the
    Boltzmann sampler of the reorientation.
    """
    rows = list(itertools.combinations(range(channels), cells))
    states = np.zeros((len(rows), channels), dtype=bool)
    states[np.repeat(np.arange(len(rows)), cells), np.asarray(rows, dtype=np.int64).ravel()] = True
    states.flags.writeable = False
    return states


def _enumerable(channels, cells):
    """Whether the states of ``cells`` cells in ``channels`` channels fit the enumeration limits.

    The limits of the models' own enumeration (``LGCA_base.get_permutations``): at most a
    million states and 64 MiB.
    """
    return _enumerable_rows(comb(channels, cells), channels)


def _enumerable_rows(states, channels):
    from .base import _MAX_LAZY_CACHE_BYTES, _MAX_PERMUTATION_CANDIDATES

    return states <= _MAX_PERMUTATION_CANDIDATES and states * channels <= _MAX_LAZY_CACHE_BYTES


@functools.lru_cache(maxsize=8)
def _state_table(channels):
    """All states of ``channels`` channels, by number of cells: table, first rows, sizes; or None.

    None when the ``2 ** channels`` states exceed the enumeration limits (more than 20
    channels).
    """
    if not _enumerable_rows(2 ** channels, channels):
        return None
    sizes = np.array([comb(channels, cells) for cells in range(channels + 1)])
    table = np.concatenate([occupations(channels, cells) for cells in range(channels + 1)])
    return table, np.r_[0, np.cumsum(sizes)[:-1]], sizes


def occupied_binomial(rng, number, p):
    """``rng.binomial(number, p)``, drawn only where ``number > 0``.

    NumPy draws nothing for 0 trials, so the values and the random stream are
    those of the full draw, at a cost that grows with the occupied entries
    rather than with the lattice: most entries of a sparse lattice are empty.
    """
    number = np.asarray(number)
    drawn = np.zeros(number.shape, dtype=np.int64)
    trials = number > 0
    if trials.any():
        drawn[trials] = rng.binomial(number[trials], np.broadcast_to(p, number.shape)[trials])
    return drawn


def occupied_multinomial(rng, number, pvals):
    """``rng.multinomial(number, pvals)``, drawn only where ``number > 0`` (see :func:`occupied_binomial`)."""
    number = np.asarray(number)
    pvals = np.asarray(pvals, dtype=float)
    shape = number.shape + pvals.shape[-1:]
    drawn = np.zeros(shape, dtype=np.int64)
    trials = number > 0
    if trials.any():
        drawn[trials] = rng.multinomial(number[trials], np.broadcast_to(pvals, shape)[trials])
    return drawn


def random_occupancy(rng, number, channels):
    """``number`` cells per entry in uniformly chosen channels of ``channels``, as a boolean array.

    The states with ``n`` cells are enumerated once (and cached), and each entry draws one
    of them with one random number: from one table of all states when they fit the
    enumeration limits (up to 20 channels), else from the states of each number of cells.
    Where even these are too many, e.g. about half-full nodes of the Moore lattice, entries
    rank random keys per channel instead. All ways give every state the same probability.
    """
    number = np.asarray(number, dtype=np.int64)
    channels = int(channels)  # 2 ** channels overflows as a NumPy integer, and would seem to fit the limits
    table = _state_table(channels)
    if table is not None:
        states, first, sizes = table
        return states[first[number] + (rng.random(number.shape) * sizes[number]).astype(np.int64)]
    placed = np.zeros(number.shape + (channels,), dtype=bool)
    for cells in np.unique(number):
        if cells == 0:
            continue
        where = np.nonzero(number == cells)
        count = len(where[0])
        if _enumerable(channels, int(cells)):
            states = occupations(channels, int(cells))
            placed[where] = states[(rng.random(count) * len(states)).astype(np.int64)]
        else:
            keys = rng.random((count, channels))
            placed[where] = np.argsort(np.argsort(keys, axis=-1), axis=-1) < cells
    return placed


def _species_indices(species, n_species):
    """Species as a sorted array of distinct indices, checked against ``n_species``."""
    chosen = np.atleast_1d(np.asarray(species))
    if chosen.ndim != 1 or len(chosen) == 0 or chosen.dtype == bool or not np.issubdtype(chosen.dtype, np.integer):
        raise ValueError(f"species must be a species index or a list of them, got {species!r}")
    if np.any((chosen < 0) | (chosen >= n_species)):
        raise ValueError(f"species {species!r} does not exist; the model has {n_species} "
                         f"(indices 0 to {n_species - 1})")
    return np.unique(chosen)


def _check_representable(counts):
    """Refuse cell numbers whose sum over a node does not fit the signed int64 of the rules."""
    counts = np.asarray(counts)
    slots = counts.shape[-2] * counts.shape[-1]
    if counts.size == 0 or counts.max() < _INT64_LIMIT // slots:
        return
    totals = counts.reshape(-1, slots).astype(object)
    if counts.dtype.kind == "f":  # exact integers: Python floats would round the sum
        if not np.all(np.isfinite(counts)):
            raise ValueError("cell numbers must be finite")
        totals = np.frompyfunc(int, 1, 1)(totals)
    totals = totals.sum(axis=-1)
    if max(totals) >= _INT64_LIMIT:
        raise ValueError(f"a node holds {max(totals)} cells, but the samplers count the cells of a node "
                         f"as signed int64 (below {_INT64_LIMIT})")


def _check_room(density, added):
    """Refuse to add cells to a node beyond the signed int64 that counts its cells."""
    over = added > np.iinfo(np.int64).max - density
    if np.any(over):
        first = np.argwhere(over)[0]
        total = int(density[tuple(first)]) + int(added[tuple(first)])
        raise ValueError(f"a node would hold {total} cells, but the samplers count the cells of a node "
                         f"as signed int64 (below {_INT64_LIMIT})")


_INT64_LIMIT = 2 ** 63


def channel_mask(channels, K, velocitychannels):
    """Boolean mask of length ``K`` for ``"all"``, ``"rest"``, ``"velocity"``, channel indices or a mask.

    A repeated index counts once.
    """
    if isinstance(channels, str):
        masks = {"all": np.ones(K, dtype=bool),
                 "rest": np.arange(K) >= velocitychannels,
                 "velocity": np.arange(K) < velocitychannels}
        if channels not in masks:
            raise ValueError(f"channels must be 'all', 'rest', 'velocity', a sequence of channel "
                             f"indices or a boolean mask, got {channels!r}")
        mask = masks[channels]
    else:
        indices, channels = channels, np.asarray(channels)
        if channels.size == 0:
            raise ValueError(f"the channel set {indices!r} is empty in this model")
        if channels.dtype == bool:
            if channels.shape != (K,):
                raise ValueError(f"a channel mask must have length K={K}")
            mask = channels
        else:
            if channels.ndim != 1 and np.issubdtype(channels.dtype, np.integer):
                raise ValueError(f"channels must be 'all', 'rest', 'velocity', a sequence of channel indices or a "
                                 f"boolean mask, got {indices!r}; write one channel as a list, e.g. [{K - 1}]")
            if not np.issubdtype(channels.dtype, np.integer) or np.any((channels < 0) | (channels >= K)):
                raise ValueError(f"channel indices must be integers between 0 and {K - 1}, got {indices!r}")
            # an index may repeat and counts once: in 1D both neighbours of a direction are the same channel
            # (and with one rest channel, a direction and its two neighbours are as many entries as channels)
            if channels.size == K > 2 and channels.max() <= 1 and (K, velocitychannels) != (3, 2):
                raise ValueError(f"channels has one 0 or 1 for each of the {K} channels, a 0/1 mask of integers, but "
                                 "integers are channel indices: make a mask boolean, e.g. channels.astype(bool), or "
                                 "write a set of indices without repeats, e.g. np.unique(channels)")
            mask = np.zeros(K, dtype=bool)
            mask[channels.astype(np.int64)] = True
    if not mask.any():
        raise ValueError(f"the channel set {channels!r} is empty in this model")
    return mask


def _cells_from_nodes(interior):
    """The positions of the cells from interior labels: an array (0 empty) or lists of labels per channel."""
    from .cells import cell_positions

    K = interior.shape[-1]
    flat = interior.reshape(-1)
    if interior.dtype != object:
        slot = np.flatnonzero(flat)
        return cell_positions(label=flat[slot], index=slot // K, channel=slot % K)
    lengths = np.fromiter(map(len, flat), dtype=np.intp, count=flat.size)
    labels = np.fromiter((label for channel in flat for label in channel), dtype=np.int64,
                         count=int(lengths.sum()))
    slot = np.repeat(np.arange(flat.size), lengths)
    return cell_positions(label=labels, index=slot // K, channel=slot % K)


def _nodes_from_cells(cells, counts, dtype):
    """Interior labels from the table: an array (0 empty) or lists of labels per channel."""
    K = counts.shape[-1]
    slot = cells.index * K + cells.channel
    if dtype != object:
        flat = np.zeros(counts.size, dtype=dtype)
        flat[slot] = cells.label
        return flat.reshape(counts.shape)
    labels = cells.label[np.argsort(slot, kind="stable")].tolist()
    ends = np.cumsum(counts.ravel()).tolist()
    flat = np.empty(counts.size, dtype=object)
    start = 0
    for index, end in enumerate(ends):
        flat[index] = labels[start:end]
        start = end
    return flat.reshape(counts.shape)


def _pad_field(lgca, name, values):
    """The interior ``values`` of the field ``name`` with its ghost nodes, filled by its boundary condition.

    That is the condition of the ``pde`` operator that owns the field (of several, the one that updated it
    last), otherwise the lattice's: the field wraps around where the lattice does and takes the values at the
    edge elsewhere (no flux). Rules that take a gradient read the ghost nodes, so a field gets them wherever
    it is written.
    """
    sides = getattr(lgca, "_field_sides", {}).get(name)
    if sides is None:
        ndim = len(lgca.dims)
        wrapped = {"periodic": range(ndim), "inflow": range(1, ndim)}.get(lgca.bc, ())
        sides = [("periodic", "periodic") if axis in wrapped else (None, None) for axis in range(ndim)]
    return _pad_by_sides(values, sides, int(lgca.r_int))


def _pad_by_sides(values, sides, width):
    """``values`` with ``width`` ghost nodes on each side of the lattice axes, filled by ``sides``: per axis
    a pair (lower, upper) of "periodic", None (the values at the edge, no flux) or a fixed value."""
    for axis, pair in enumerate(sides):
        if pair[0] == "periodic":
            pad = [(0, 0)] * values.ndim
            pad[axis] = (width, width)
            values = np.pad(values, pad, mode="wrap")
            continue
        for side, condition in enumerate(pair):
            pad = [(0, 0)] * values.ndim
            pad[axis] = (width, 0) if side == 0 else (0, width)
            if condition is None:
                values = np.pad(values, pad, mode="edge")
            else:
                values = np.pad(values, pad, mode="constant", constant_values=condition)
    return values


def _conserved(values, law, ndim):
    """What ``law`` keeps at every node, from counts or the coarser values kept by a narrower law.

    ``values`` has ``ndim`` lattice axes, followed by species and channel axes as far as kept.
    """
    extra = values.ndim - ndim - _KEPT[law]
    return values.sum(axis=tuple(range(-extra, 0))) if extra else values


def place_labels(labels, counts, channels, rng):
    """Place each node's labelled cells in the ``channels`` on new cell numbers, in random order.

    ``labels`` has shape ``dims + (K,)``: a label per channel, 0 for empty
    (volume exclusion), or a list of labels per channel (no volume exclusion).
    ``counts`` are the new cell numbers per channel, with as many cells in the
    ``channels`` (a boolean mask of length ``K``) of every node as before;
    cells in other channels stay where they are. Returns the new labels.
    """
    channels = np.asarray(channels, dtype=bool)
    if labels.dtype != object:
        # labelled cells of the set first, in random order; the k-th new cell gets the k-th label
        keys = np.where(channels & (labels > 0), rng.random(labels.shape), np.inf)
        shuffled = np.take_along_axis(labels, np.argsort(keys, axis=-1), axis=-1)
        occupied = (counts > 0) & channels
        rank = np.maximum(np.cumsum(occupied, axis=-1) - 1, 0)
        placed = np.where(occupied, np.take_along_axis(shuffled, rank, axis=-1), 0)
        return np.where(channels, placed, labels).astype(labels.dtype)
    flat = labels.reshape(-1, labels.shape[-1])
    moving = flat[:, channels]
    per_node = np.fromiter((sum(len(channel) for channel in node) for node in moving), dtype=np.intp,
                           count=len(moving))
    cells = np.fromiter((label for node in moving for channel in node for label in channel),
                        dtype=np.intp, count=int(per_node.sum()))
    node = np.repeat(np.arange(len(moving)), per_node)
    cells = cells[np.lexsort((rng.random(len(cells)), node))]
    new_counts = np.asarray(counts).reshape(flat.shape)[:, channels]
    parts = np.split(cells, np.cumsum(new_counts.ravel())[:-1])
    placed = np.empty(moving.size, dtype=object)
    for index, part in enumerate(parts):
        placed[index] = part.tolist()
    result = flat.copy()
    result[:, channels] = placed.reshape(moving.shape)
    return result.reshape(labels.shape)
