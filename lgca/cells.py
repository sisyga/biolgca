"""The cells of identity-based models, one entry per cell.

Identity-based models give every cell a label and traits (heritable
properties such as a birth rate). :class:`Cells` holds the living cells as
flat arrays (label, node, channel), so that rules act on all cells at once
instead of looping over nodes. Traits live in ``lgca.props``, one value per
label, as :class:`TraitArray` buffers.

A rule reaches the cells through :attr:`lgca.lattice_state.LatticeState.cells`:

>>> cells = state.cells                                        # doctest: +SKIP
>>> rho = state.density[cells.node] / state.capacity           # doctest: +SKIP
>>> rest = cells.in_channels("rest")                           # doctest: +SKIP
>>> daughters = cells.divide(rest & (state.rng.random(len(cells)) < cells["r_b"]),
...                          channels="rest")                  # doctest: +SKIP
"""

from __future__ import annotations

import threading
from typing import Any

import numpy as np

__all__ = ["Cells", "TraitArray"]

_WARNING_FILTERS_LOCK = threading.Lock()


class TraitArray:
    """One value per cell label, in a NumPy buffer with spare capacity.

    Appending copies the buffer only when it is full, and then doubles it, so
    adding daughters costs almost nothing, and reading the traits of many
    cells is one indexing operation. It behaves like a list for code that
    appends values (``append``, ``extend``, ``len``, iteration) and like an
    array for vectorized code (``np.asarray(values)``, ``values[labels]``).

    Examples
    --------
    >>> r_b = TraitArray([0.2, 0.3])
    >>> r_b.append(0.25)
    >>> r_b[np.array([2, 0])]
    array([0.25, 0.2 ])
    >>> len(r_b)
    3
    """

    __slots__ = ("_data", "_journal", "_size")

    def __init__(self, values=(), dtype=None):
        data = np.array(list(values) if not isinstance(values, np.ndarray) else values, dtype=dtype)
        if data.ndim != 1:
            flat = np.empty(len(values), dtype=object)
            for index, value in enumerate(values):
                flat[index] = value
            data = flat
        self._data = data
        self._size = len(data)
        self._journal = None  # during a step: the values that writes overwrite, to roll the step back

    @property
    def values(self) -> np.ndarray:
        """The values as an array (a view: writing to it changes the traits)."""
        return self._data[:self._size]

    @property
    def dtype(self):
        return self._data.dtype

    def __len__(self) -> int:
        return self._size

    def __array__(self, dtype=None, copy=None):
        values = self.values
        if dtype is not None:
            return values.astype(dtype)
        return values.copy() if copy else values

    def __getitem__(self, index):
        return self.values[index]

    def __setitem__(self, index, value) -> None:
        journal = getattr(self, "_journal", None)  # TraitArrays pickled before it existed have none
        if journal is not None:
            old = self.values[index]
            # with the view that the index refers to: the buffer has spare room at its end
            journal.append((self.values, index.copy() if isinstance(index, np.ndarray) else index,
                            old.copy() if isinstance(old, np.ndarray) else old))
        self._fit(value)
        self.values[index] = value

    def __iter__(self):
        return iter(self.values.tolist())

    def __repr__(self) -> str:
        return f"TraitArray({self.values!r})"

    def append(self, value) -> None:
        self._fit(value)
        self._reserve(1)
        self._data[self._size] = value
        self._size += 1

    def extend(self, values) -> None:
        values = np.asarray(values) if self.dtype != object else _object_array(values)
        self._fit(values)
        self._reserve(len(values))
        self._data[self._size:self._size + len(values)] = values
        self._size += len(values)

    def tolist(self) -> list:
        return self.values.tolist()

    def copy(self) -> TraitArray:
        return TraitArray(self.values.copy())

    def _reserve(self, extra: int) -> None:
        needed = self._size + extra
        if needed > len(self._data):
            data = np.empty(max(needed, 2 * len(self._data), 16), dtype=self._data.dtype)
            data[:self._size] = self._data[:self._size]
            self._data = data

    def _fit(self, values) -> None:
        """Widen the dtype if needed, e.g. from integers to floats."""
        if self.dtype == object:
            return
        dtype = np.result_type(self.dtype, np.asarray(values).dtype)
        if dtype != self.dtype:
            self._data = self._data.astype(dtype)


def only_traits_of(props, chosen) -> dict:
    """The traits if the cells with these labels, in ascending order, are the only ones and have the labels 1, 2, ..."""
    kept, traits = np.concatenate([[0], chosen]).astype(np.int64), {}
    for name, values in props.items():
        values = values.values if isinstance(values, TraitArray) else np.asarray(values)
        traits[name] = TraitArray(values[np.minimum(kept, len(values) - 1)])
    return traits


def forget_the_dead(lgca) -> None:
    """Number the living cells anew, in their order, and drop the traits of all others, which a model keeps."""
    lists = lgca._cell_table() if hasattr(lgca, "_cell_table") else None
    if lists is not None:
        labels, slots = lists
        chosen = np.sort(labels)
        lgca._set_cell_table(np.searchsorted(chosen, labels) + 1, slots)
    elif hasattr(lgca, "_cell_table"):
        return
    else:
        occupied = lgca.nodes > 0
        labels = lgca.nodes[occupied]
        chosen = np.unique(labels)  # periodic ghost nodes repeat some
        nodes = np.zeros_like(lgca.nodes)
        nodes[occupied] = np.searchsorted(chosen, labels) + 1
        lgca.nodes = nodes
    lgca.props = only_traits_of(lgca.props, chosen)
    lgca.maxlabel = len(chosen)


def _object_array(values):
    array = np.empty(len(values), dtype=object)
    for index, value in enumerate(values):
        array[index] = value
    return array


class UnknownTraitError(KeyError):
    """A rule reads a trait that the cells of the model do not have."""


def trait_array(lgca, name: str) -> TraitArray:
    """``lgca.props[name]`` as a :class:`TraitArray`, converting it in place if needed."""
    if name not in lgca.props:
        known = ", ".join(sorted(lgca.props)) or "none"
        raise UnknownTraitError(f"the cells have no trait {name!r} (traits: {known}); declare it with "
                                f"StateSpec(traits={{{name!r}: ...}})")
    values = lgca.props[name]
    if not isinstance(values, TraitArray):
        values = TraitArray(values)
        lgca.props[name] = values
    return values


def _position(name, doc):
    """A read-only array of :class:`Cells`: only operations change where cells are."""

    def refuse(cells, values):
        raise AttributeError(f"cells.{name} is read-only; change the cells with their operations (kill, "
                             "divide, move), which keep labels unique and every cell in a channel")

    return property(lambda cells: cells._positions[name], refuse, doc=doc)


def cell_positions(**arrays) -> dict[str, np.ndarray]:
    """Position arrays (label, index, channel) as read-only views, by name."""
    positions = {}
    for name, values in arrays.items():
        values = np.asarray(values, dtype=np.int64).view()
        values.flags.writeable = False
        positions[name] = values
    return positions


class Cells:
    """The living cells of an identity-based model, one entry per cell.

    Created by :attr:`lgca.lattice_state.LatticeState.cells`. The arrays
    :attr:`label`, :attr:`channel` and :attr:`node` have one entry per cell
    and are read-only; ``cells["name"]`` gives the values of a trait.
    Operations change the cells at once and keep the lattice state up to
    date; the model changes when the state is committed. Which operations a
    rule may use depends on its kind: e.g. a reorientation moves cells
    within their node and changes no traits (see
    :class:`~lgca.lattice_state.LatticeState`).

    Masks select cells: a boolean array with one entry per cell, or an array
    of cell positions, which may repeat (an integer 0/1 array is no mask: it
    selects the cells at positions 0 and 1; use ``which == 1``).
    With volume exclusion, a cell can only enter a free
    channel; when more cells compete for a node's free channels than there
    are, the successful ones are chosen at random.
    """

    label = _position("label", "The label of every cell (read-only).")
    index = _position("index", "Flat index of every cell's node in the lattice of shape ``dims`` (read-only).")
    channel = _position("channel", "The channel of every cell (read-only).")

    def __init__(self, state):
        # The state owns the position arrays and does not refer to this object. In a reference cycle, the arrays of
        # every step would stay in memory until Python's garbage collector runs, gigabytes in a growing population.
        self._state = state
        self._lgca = state._lgca
        self._positions = state._positions

    def __setattr__(self, name, value):
        from .lattice_state import _unknown_attribute

        if not (name.startswith("_") or name in self.__dict__ or hasattr(type(self), name)):  # e.g. cells.r_b = 0.1
            self._state._warn_once(f"cells attribute {name}", _unknown_attribute(self._state, "state.cells", name))
        object.__setattr__(self, name, value)

    # ------------------------------------------------------------------ views

    def __len__(self) -> int:
        return len(self.label)

    def __repr__(self) -> str:
        return f"<{len(self)} cells; traits: {', '.join(self.traits) or 'none'}>"

    def __getitem__(self, name: str) -> np.ndarray:
        """Values of the trait ``name`` for every cell, a read-only copy.

        ``cells["r_b"][daughters] = new`` would change only the copy, so the copy refuses writes;
        change traits with :meth:`set_trait`. Arithmetic, e.g. ``cells["r_b"] + noise``, gives
        ordinary arrays; for an array to edit in place, take ``cells["r_b"].copy()``.
        """
        values = trait_array(self._lgca, name).values[self.label]
        values.flags.writeable = False
        return values

    @property
    def traits(self) -> tuple[str, ...]:
        """Names of the cells' traits."""
        return tuple(self._lgca.props)

    @property
    def node(self) -> tuple[np.ndarray, ...]:
        """Coordinates of each cell's node; indexes arrays of shape ``dims``, e.g. ``state.density[cells.node]``."""
        return np.unravel_index(self.index, self._state.dims)

    def in_channels(self, channels: Any) -> np.ndarray:
        """Mask of the cells in a channel set: ``"rest"``, ``"velocity"``, ``"all"`` or channel indices."""
        return self._state._channel_mask(channels)[self.channel]

    def pick(self, which, number) -> np.ndarray:
        """Choose at most ``number`` cells per node among ``which``, uniformly at random.

        ``number`` is a number or an array of shape ``dims``. Useful to let
        only as many cells try something as there are free channels.
        """
        selected = self._mask(which)
        number = np.broadcast_to(np.asarray(number), self._state.dims).ravel()
        rank = self._rank(selected)
        return selected & (rank < number[self.index])

    # ------------------------------------------------------------- operations

    def kill(self, which) -> int:
        """Remove the selected cells (``birth_death`` rules). Returns their number."""
        self._state._allow("remove cells", "birth_death")
        dead = self._mask(which)
        keep = ~dead
        self._set(label=self.label[keep], index=self.index[keep], channel=self.channel[keep])
        self._state._cells_changed()
        return int(dead.sum())

    def set_trait(self, which, name: str, values) -> None:
        """Set the trait ``name`` of the selected cells to ``values`` (one value or one per selected cell).

        Several values belong to the cells in the order of ``which``, as in ``cells[name][which]``:
        value ``i`` to position ``which[i]``, or to the ``i``-th cell that a boolean mask selects.
        For ``phenotype_switch`` and ``birth_death`` rules.
        """
        self._state._allow("set traits", "phenotype_switch")
        trait = trait_array(self._lgca, name)
        chosen, which = self._mask(which), np.asarray(which)
        if which.dtype != bool and which.size:  # positions, in their order, which the mask does not keep
            if np.size(values) > 1 and np.count_nonzero(chosen) != which.size:
                raise ValueError("cell positions repeat, so a cell would get several values; give every position "
                                 "once, or one value for all")
            chosen = np.atleast_1d(which.astype(np.int64))
        trait[self.label[chosen]] = values

    def found_families(self, which) -> None:
        """The selected cells found new families, each descending from the cell's current family.

        For lineage analyses such as ``lgca.muller_plot``: e.g. daughters
        that acquired a mutation. Starts family tracking if the model has none.
        For ``phenotype_switch`` and ``birth_death`` rules.
        """
        self._state._allow("found families", "phenotype_switch")
        selected = self._mask(which)
        if not selected.any():
            return
        lgca = self._lgca
        if "family" not in lgca.props:
            lgca.init_families(type="homogeneous", mutation=True)
        families = _found_families(lgca, np.asarray(self["family"][selected], dtype=np.int64))
        self.set_trait(selected, "family", families)

    def move(self, which, channels: Any) -> np.ndarray:
        """Move the selected cells to channels of the set ``channels`` at their node.

        Without volume exclusion every cell moves to a uniformly chosen channel
        of the set. With it, cells move to channels that were free before the
        call; the rest stay where they are. Returns the mask of moved cells.
        ``channels`` is one set for all cells, not a channel per cell; to give
        cells channels of their own, move the cells of one channel at a time,
        ``for i in range(state.K): cells.move(target == i, [i])``.
        Not for ``field`` rules.
        """
        self._state._allow("move cells", "reorientation")
        moving = self._mask(which)
        winners, new = self._place(moving, self._channel_set(channels, moving))
        channel = self.channel.copy()
        channel[winners] = new
        self._set(channel=channel)
        self._state._cells_changed()
        return winners

    def divide(self, which, channels: Any = "all", new_family=False) -> np.ndarray:
        """The selected cells divide; each daughter inherits all traits of its mother.

        Daughters go to channels of the set ``channels`` at the mother's node:
        uniformly chosen without volume exclusion, free channels with it (a
        division fails when no free channel is left; which ones fail is
        random). Without volume exclusion, ``channels="same"`` puts the daughter
        in its mother's channel. With ``new_family=True`` every daughter founds
        a new family (see ``lgca.muller_plot``); otherwise it belongs to its
        mother's family. A mask of cells as ``new_family`` selects the mothers
        whose daughters found one.

        Returns the positions of the daughters in the cell arrays, e.g. to
        mutate their traits with :meth:`set_trait`. They come in the order of
        their mothers in the cell table, also if ``which`` gives positions in
        another order. For ``birth_death`` rules.
        """
        self._state._allow("divide cells", "birth_death")
        dividing = self._mask(which)
        if isinstance(channels, str) and channels == "same":
            if self._state.volume_exclusion:
                raise ValueError("channels='same' needs a model without volume exclusion: "
                                 "with it, the mother's channel is occupied")
            succeeded, channel = dividing, self.channel[dividing]
        else:
            succeeded, channel = self._place(dividing, self._channel_set(channels, dividing))
        mothers = np.flatnonzero(succeeded)
        lgca = self._lgca
        first = int(lgca.maxlabel) + 1
        labels = np.arange(first, first + len(mothers), dtype=np.int64)
        if isinstance(new_family, (bool, np.bool_)):
            founders = np.full(len(mothers), bool(new_family))
        else:
            founders = self._mask(new_family)[mothers]
        _inherit(lgca, self.label[mothers], labels, founders)
        lgca.maxlabel = first + len(mothers) - 1
        start = len(self)
        self._set(label=np.concatenate([self.label, labels]),
                  index=np.concatenate([self.index, self.index[mothers]]),
                  channel=np.concatenate([self.channel, channel]))
        self._state._cells_changed()
        return np.arange(start, len(self))

    # --------------------------------------------------------------- helpers

    def _set(self, **arrays):
        """Store new position arrays (label, index, channel) as read-only views, also for the state."""
        self._positions.update(cell_positions(**arrays))

    def _mask(self, which) -> np.ndarray:
        which = np.asarray(which)
        if which.dtype == bool:
            if which.shape != (len(self),):
                raise ValueError(f"a mask of cells must have one entry per cell ({len(self)}), "
                                 f"got shape {which.shape}; if cells were killed or divided since the "
                                 "mask was computed, compute it after these operations")
            return which
        if which.ndim > 1:  # also when it selects no cell, so that the error does not depend on the data
            raise ValueError(f"cell positions must be a 1-D array, got shape {which.shape}; use "
                             "np.flatnonzero(mask) rather than np.argwhere")
        mask = np.zeros(len(self), dtype=bool)
        if which.size == 0:
            return mask
        if not np.issubdtype(which.dtype, np.integer):
            raise ValueError("cell positions must be integers or a boolean mask with one entry per cell")
        low, high = int(which.min()), int(which.max())
        if high >= len(self) or low < -len(self):
            raise ValueError(f"cell positions must lie between {-len(self)} and {len(self) - 1}")
        # one 0 or 1 per cell looks like a mask (and one -1 or -2 like its ~), but positions with repeats may look
        # the same, in a small population by chance: such a rule is right and must not stop
        if which.size == len(self) >= 20 and (low >= 0 and high <= 1 or low >= -2 and high <= -1):
            self._state._warn_once("mask of integers", (
                "an integer array with one 0 or 1 per cell selects cells by position, here only the first two cells "
                "(or, with -1 and -2, the last two); if it is meant as a mask of cells, make it boolean, e.g. "
                "which == 1 or which.astype(bool)"))
        mask[which.astype(np.int64)] = True
        return mask

    def _channel_set(self, channels, selected) -> np.ndarray:
        """Mask of the channel set for the ``selected`` cells; warns where it looks like a channel per cell."""
        allowed = self._state._channel_mask(channels)
        # more entries than channels, so no set written by hand, but e.g. the channels of as many other cells
        if np.size(channels) > self._state.K and np.size(channels) == np.count_nonzero(selected):
            self._state._warn_once("channel per cell", (
                "channels has as many entries as cells are selected, but it is one set for all cells, and each cell "
                "gets a random channel of it. To send every cell to a channel of its own, move the cells of one "
                "channel at a time, e.g. cells.move(target == i, [i]); if the set is meant, give every channel "
                "once, e.g. np.unique(channels)"))
        return allowed

    def _rank(self, selected) -> np.ndarray:
        """Rank of each selected cell among the selected cells of its node, in random order.

        Cells that are not selected get a rank larger than any.
        """
        rank = np.full(len(self), np.iinfo(np.int64).max, dtype=np.int64)
        chosen = np.flatnonzero(selected)
        if len(chosen):
            # by node, random within a node
            order = chosen[np.argsort(self.index[chosen] + self._state.rng.random(len(chosen)))]
            index = self.index[order]
            starts = np.flatnonzero(np.r_[True, index[1:] != index[:-1]])
            rank[order] = np.arange(len(order)) - np.repeat(starts, np.diff(np.r_[starts, len(order)]))
        return rank

    def _place(self, selected, allowed):
        """Channels of the set ``allowed`` for the selected cells.

        Returns the mask of cells that get a channel and their channels.
        Without volume exclusion every selected cell gets a uniformly chosen
        channel; with it, free channels are handed out in random order.
        """
        rng = self._state.rng
        options = np.flatnonzero(allowed)
        if not self._state.volume_exclusion:
            return selected, options[rng.integers(0, len(options), int(selected.sum()))]
        K = self._state.K
        # only the nodes with selected cells: their free channels in random order
        if not selected.any():
            return selected, np.zeros(0, dtype=np.int64)
        nodes = np.unique(self.index[selected])
        row = np.minimum(np.searchsorted(nodes, self.index), len(nodes) - 1)
        here = nodes[row] == self.index
        occupied = np.zeros((len(nodes), K), dtype=bool)
        occupied[row[here], self.channel[here]] = True
        free = ~occupied & allowed
        keys = np.where(free, rng.random(free.shape), np.inf)
        channels = np.argsort(keys, axis=1)
        rank = self._rank(selected)
        winners = selected & (rank < free.sum(axis=1)[row])
        # the k-th winner of a node takes the node's k-th free channel
        return winners, channels[row[winners], rank[winners]]


def _inherit(lgca, mothers, daughters, founders):
    """Append the daughters' trait rows (copies of their mothers') and their families.

    ``founders`` marks the daughters that found a new family.
    """
    if len(daughters) == 0:
        return
    if founders.any():
        if "family" not in lgca.props:
            lgca.init_families(type="homogeneous", mutation=True)
        _require_family_tree(lgca)
    # every trait is checked before any is extended, so a failed division leaves them all as they were
    traits = {name: trait_array(lgca, name) for name in list(lgca.props)}
    for name, trait in traits.items():
        if len(trait) != daughters[0]:
            raise ValueError(f"trait {name!r} has {len(trait)} values, but the next label is "
                             f"{daughters[0]}; every trait needs one value per label")
    for name, trait in traits.items():
        values = trait.values[mothers]
        if name == "family" and founders.any():
            values = values.copy()
            values[founders] = _found_families(lgca, values[founders])
        trait.extend(values)


def _found_families(lgca, parent_families):
    """Register one new family per daughter, descending from its mother's family."""
    _require_family_tree(lgca)
    first = int(lgca.maxfamily) + 1
    families = np.arange(first, first + len(parent_families))
    lgca.maxfamily = int(families[-1])
    lgca.family_props["ancestor"].extend(int(parent) for parent in parent_families)
    descendants = lgca.family_props["descendants"]
    for parent, family in zip(parent_families.tolist(), families.tolist()):
        descendants[parent].append(family)
    descendants.extend([] for _ in families)
    return families


def _require_family_tree(lgca):
    """Refuse new families in a model that tracks families without their ancestry."""
    if not hasattr(lgca, "family_props"):
        raise ValueError("new_family=True needs family tracking with mutations; the model tracks "
                         "families without them (init_families(mutation=False)). To start a new family tree "
                         "with the cells on the lattice, call lgca.init_families(mutation=True)")


class SlotMaps(dict):
    """Where cells go under the boundary conditions and propagation, as lookup tables that are made when they are needed.

    Slots number the channels of the padded lattice (ghost nodes included),
    ``node * K + channel``. The maps are derived from the classical model
    without volume exclusion of the same geometry: slot IDs pass through its
    ``apply_boundaries()`` and ``propagation()``, interior and ghost slots in
    separate passes; IDs that meet in one slot pass again in random halves,
    until every ID is found or known to leave the lattice. So the
    tables follow the geometry's own transport code, hexagonal offsets and
    reflection included.

    The keys are ``boundary`` and ``propagation`` (the new slot of a
    cell in every slot, -1 if it leaves the lattice; ``propagation`` includes
    the boundary conditions applied before it), ``source`` (for periodic
    boundaries the interior slot a ghost slot copies, else -1), and
    ``interior`` (the interior slot ``node * K + channel`` of every padded
    slot, -1 for ghosts) with its inverse ``padded``.
    """

    def __init__(self, lgca):
        super().__init__(shape=tuple(int(size) + 2 * int(lgca.r_int) for size in lgca.dims) + (int(lgca.K),))
        self.given = {name: getattr(lgca, name) for name in ("geometry", "dims", "restchannels", "bc", "r_int")}
        self.size = int(np.prod(self["shape"]))
        self.kind = np.int32 if self.size < 2 ** 31 - 1 else np.int64  # they are the largest arrays of some models

    def __missing__(self, key):
        inside = tuple(slice(self.given["r_int"], self.given["r_int"] + int(size)) for size in self.given["dims"])
        if key == "padded":
            made = np.arange(self.size, dtype=self.kind).reshape(self["shape"])[inside].ravel()
        elif key == "interior":
            made = np.full(self["shape"], -1, dtype=self.kind)
            made[inside] = np.arange(made[inside].size, dtype=self.kind).reshape(made[inside].shape)
            made = made.ravel()
        elif key == "source":
            made = self._sources() if self.given["bc"] == "periodic" else np.full(self.size, -1, dtype=self.kind)
        elif key in ("boundary", "propagation"):
            made = self._destinations(key == "propagation")
        else:
            raise KeyError(key)
        self[key] = made
        return made

    def __deepcopy__(self, memo):
        return self  # nobody changes the tables

    def _run(self):
        """Function that moves the numbers in all slots, on the classical model."""
        import warnings

        from . import get_lgca

        given = {**self.given, "dims": tuple(int(size) for size in self.given["dims"])}
        # (the filters are the process's: runs in other threads would restore the ones set here)
        with _WARNING_FILTERS_LOCK, warnings.catch_warnings():
            warnings.simplefilter("ignore")
            clone = get_lgca(**given, ve=False, density=0, interaction="only_propagation")
        clone._validate_evolution = lambda: None  # a lattice that cannot evolve is plotted, with the other tables

        def run(ids, *, propagate):
            clone.nodes = ids.reshape(self["shape"]).copy()
            clone.apply_boundaries()
            if propagate:
                clone.propagation()
            return clone.nodes.ravel()

        return run, clone

    def _sources(self):  # ghost slots copy interior slots
        (run, clone), interior = self._run(), self["interior"] >= 0
        source = run(np.where(interior, np.arange(1, self.size + 1, dtype=self.kind), 0), propagate=False) - 1
        source[interior] = -1
        vars(clone).clear()  # it refers to itself: its arrays would stay until Python looks for such circles
        return source

    def _destinations(self, propagate):
        (run, clone), n, interior = self._run(), self.size, self["interior"] >= 0
        destination = np.full(n, -1, dtype=self.kind)
        split = np.random.default_rng(0)  # splits colliding IDs; not the model's random numbers
        for sources in (interior, ~interior):
            unresolved, halves = sources.copy(), np.zeros(n, dtype=np.int8)
            while unresolved.any():
                for half in (0, 1):
                    chosen = unresolved & (halves == half)
                    if not chosen.any():
                        continue
                    count = run(chosen.astype(np.int32), propagate=propagate)
                    alone, most = count == 1, count.max()  # slots that received one ID: it can be read
                    del count
                    out = run(np.where(chosen, np.arange(1, n + 1, dtype=self.kind), 0), propagate=propagate)
                    # prefer interior occurrences: periodic ghost nodes hold copies of interior cells
                    for some in (alone & ~interior, alone & interior):
                        slots = np.flatnonzero(some)[::-1]  # of several, the first
                        found = out[slots] - 1
                        destination[found] = slots
                        unresolved[found] = False
                    if most <= 1:  # no two IDs met: the IDs not found left the lattice
                        unresolved[chosen] = False
                halves = split.integers(0, 2, n).astype(np.int8)  # IDs that met go on in random halves
        vars(clone).clear()
        return destination


class CellSnapshot:
    """The cells at one recorded time: arrays with one entry per cell.

    Attributes
    ----------
    label, channel : numpy.ndarray
        Label and channel of every cell.
    index : numpy.ndarray
        Flat index of every cell's node in the lattice of shape ``dims``.
    """

    def __init__(self, label, index, channel, dims):
        self.label = np.asarray(label, dtype=np.int64)
        self.index = np.asarray(index, dtype=np.int64)
        self.channel = np.asarray(channel, dtype=np.int64)
        self._dims = tuple(dims)

    def __len__(self) -> int:
        return len(self.label)

    def __repr__(self) -> str:
        return f"<{len(self)} cells>"

    @property
    def node(self) -> tuple[np.ndarray, ...]:
        """Coordinates of every cell's node; indexes arrays of shape ``dims``."""
        return np.unravel_index(self.index, self._dims)


class CellHistory:
    """Recorded cells of an identity-based model, one :class:`CellSnapshot` per recorded time.

    ``history[t]`` is the snapshot of the ``t``-th recorded time; the times
    are the model's ``nodes_steps``. Snapshots are compact (two integers per
    cell and channel); :meth:`to_nodes` builds the lists of labels per channel
    that ``lgca.nodes_t`` shows.
    """

    def __init__(self, length, dims, K):
        self._snapshots = [CellSnapshot((), (), (), dims) for _ in range(length)]
        self.dims = tuple(dims)
        self.K = int(K)

    def __len__(self) -> int:
        return len(self._snapshots)

    def __getitem__(self, index) -> CellSnapshot:
        return self._snapshots[index]

    def __iter__(self):
        return iter(self._snapshots)

    def __repr__(self) -> str:
        return f"<CellHistory: {len(self)} recorded times>"

    def _truncate(self, length) -> None:
        """Keep the first ``length`` snapshots (a run that failed recorded no more)."""
        del self._snapshots[length:]

    def record(self, index, label, slot) -> None:
        """Store the cells with labels ``label`` in interior slots ``node * K + channel``."""
        slot = np.asarray(slot, dtype=np.int64)
        self._snapshots[index] = CellSnapshot(np.array(label, dtype=np.int64), slot // self.K, slot % self.K,
                                              self.dims)

    def to_nodes(self) -> np.ndarray:
        """Lists of labels per channel for every recorded time, shape ``(times,) + dims + (K,)``."""
        size = int(np.prod(self.dims)) * self.K
        history = np.empty((len(self), size), dtype=object)
        for time, snapshot in enumerate(self._snapshots):
            slot = snapshot.index * self.K + snapshot.channel
            labels = snapshot.label[np.argsort(slot, kind="stable")].tolist()
            ends = np.cumsum(np.bincount(slot, minlength=size)).tolist()
            start = 0
            row = history[time]
            for position, end in enumerate(ends):
                row[position] = labels[start:end]
                start = end
        return history.reshape((len(self),) + self.dims + (self.K,))
