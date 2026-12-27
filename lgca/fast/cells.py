"""The cells of an identity-based model while a rule is recorded.

The machine keeps a table with one row per cell: node, channel, label. A division makes another *version* of the
table, in which the daughters stand behind the cells that were there. Cells that die stay in the table until the end
of the step; a mask, ``alive``, tells which rows count. :class:`Population` follows the table through a step, and
:class:`RecordedCells` is what a rule gets as ``state.cells``.
"""

from __future__ import annotations

import numpy as np

from ..cells import Cells, UnknownTraitError
from ..lattice_state import channel_mask
from .record import Axis, Positions, Traced, TraceError, _cast, _each, _values

__all__ = ["NeedsFamiliesError", "Population", "RecordedCells"]


class NeedsFamiliesError(TraceError):
    """A rule founds families in a model that does not track them yet."""


class Population:
    """The cells after the operations that were recorded so far.

    ``traits`` gives the kind of every trait, ``"b"``, ``"i"`` or ``"f"``. For every version of the table after the
    first, ``new`` holds the value that marks the daughters, ``mothers`` the one that marks their mothers in the version
    before, and ``divided`` the pass that makes the version.
    """

    def __init__(self, recorder, traits, channels, velocitychannels, exclusion, tracks_families=False):
        self.recorder, self.channels, self.velocitychannels = recorder, channels, velocitychannels
        self.exclusion, self.tracks_families = exclusion, tracks_families
        self.most = float(channels) if exclusion else 2.0 ** 31  # cells per node
        self.version, self.new, self.mothers, self.divided, self._subsets = 1, {}, {}, {}, {}
        self.alive = recorder.constant(1)
        self.channel = recorder.source("table", 0, (0.0, channels - 1.0), whole=True, domain=1)
        self.kinds, self.first_kinds = dict(traits), dict(traits)
        self._traits = {}  # name -> (version, value)
        self.changed = set()

    @property
    def axis(self):
        """What stands in front of an array with one entry per cell."""
        return Axis(self.recorder, self.version, self.alive)

    @property
    def names(self):
        return tuple(self.kinds)

    # ---------------------------------------------------------------- values

    def trait(self, name) -> int:
        """The value of a trait for every cell; daughters have that of their mother until it is set."""
        if name not in self.kinds:
            known = ", ".join(sorted(self.kinds)) or "none"
            raise UnknownTraitError(f"the cells have no trait {name!r} (traits: {known}); declare it with "
                                    f"StateSpec(traits={{{name!r}: ...}})")
        kind = self.first_kinds[name]
        version, value = self._traits.get(name) or (1, self.recorder.source(
            "trait", name, (0.0, 1.0) if kind == "b" else None, kind != "f", kind == "b", domain=1))
        while version < self.version:
            version += 1
            value = self.recorder.carry(value, version)
        self._traits[name] = version, value
        return value

    def set_trait(self, mask, name, value, kind):
        rec = self.recorder
        if max("bif".index(kind), "bif".index(self.kinds[name])) > "bif".index(self.kinds[name]):
            self.kinds[name] = kind  # as TraitArray does
        self._traits[name] = self.version, rec.do("where", mask, value, self.trait(name))
        self.changed.add(name)

    def in_set(self, allowed) -> int:
        """Whether a cell is in a set of channels."""
        return self.recorder.lookup(self.channel, [self.recorder.constant(bool(own)) for own in allowed])

    def counts(self):
        """The numbers of cells in the channels of every node."""
        return self.recorder.cells_per_channel(self.alive, self.channel, self.channels, self.exclusion)

    # ------------------------------------------------------------ operations

    def kill(self, mask):
        self.alive = self.recorder.do("and", self.alive, self.recorder.do("not", mask))

    def choose(self, mask, number) -> int:
        """At most ``number`` (one per node) of the selected cells of every node."""
        rec = self.recorder
        chosen = self._flag(rec.of_cells("choose", (rec.everywhere(mask, self.version), rec.everywhere(number)),
                                         domain=self.version))
        self._subsets[chosen] = mask
        return chosen

    def _flag(self, value):
        self.recorder.flags.add(value)
        self.recorder.whole.add(value)
        self.recorder.bounds[value] = (0.0, 1.0)
        return value

    def place(self, mask, allowed):
        """Channels of a set for the selected cells: which of them get one, and which one."""
        rec, options = self.recorder, np.flatnonzero(allowed)
        if not len(options):
            if not self.exclusion:
                raise TraceError("an empty set of channels")
            return rec.constant(0), rec.constant(0)
        if not self.exclusion:
            return mask, self._any_of(options)
        bits = rec.lookup(self.channel, [rec.constant(2.0 ** k if own else 0) for k, own in enumerate(allowed)])
        occupied = rec.tally(rec.do("where", self.alive, bits, rec.constant(0)), self.version)
        free = rec.do("sub", rec.constant(sum(2.0 ** k for k in options)), occupied)
        return self._put(mask, free)

    def _any_of(self, options):
        rec = self.recorder
        if len(options) == 1:
            return rec.constant(options[0])
        index = rec.do("floor", rec.do("mul", rec.constant(len(options)), rec.draw("uniform", domain=self.version)))
        rec.bounds[index] = (0.0, len(options) - 1.0)  # the draws are below 1
        return self._option(index, options)

    def _option(self, index, options):
        rec = self.recorder
        if options[-1] - options[0] + 1 == len(options):
            value = rec.do("add", index, rec.constant(options[0]))
            rec.bounds[value] = (float(options[0]), float(options[-1]))
            return value
        return rec.lookup(index, [rec.constant(option) for option in options])

    def _put(self, mask, free):
        """The selected cells on random channels of the set ``free``, a number with a bit per channel."""
        rec = self.recorder
        won, channel = rec.of_cells("place", (rec.everywhere(mask, self.version), rec.everywhere(free)), results=2,
                                    domain=self.version)
        self._flag(won)
        rec.whole.add(channel)
        rec.bounds[channel] = (0.0, self.channels - 1.0)
        self._subsets[won] = mask
        return won, channel

    def move(self, mask, allowed) -> int:
        won, channel = self.place(mask, allowed)
        self.channel = self.recorder.do("where", won, channel, self.channel)
        return won

    def divide(self, mask, allowed=None):
        """The selected cells divide; ``allowed`` None: into the channel of the mother. The axis of the daughters."""
        rec = self.recorder
        won, channel = (mask, self.channel) if allowed is None else self.place(mask, allowed)
        before = self.axis
        mothers = Axis(rec, self.version, won)
        done = rec.of_cells("divide", (rec.everywhere(won, self.version), *self.divided.values()), domain=self.version + 1)
        self.version += 1
        self.divided[self.version], self.mothers[self.version] = done, won
        flag = self.new[self.version] = rec.source("table", 3, (0.0, 1.0), True, True, self.version, (done,))
        daughters = Axis(rec, self.version, flag, mothers.key)
        self.alive = self.extended(before, daughters).mask
        self.channel = rec.do("where", flag, rec.carry(channel, self.version), rec.carry(self.channel, self.version))
        return daughters

    def found_families(self, mask):
        if "family" not in self.kinds:
            raise NeedsFamiliesError("families")
        if not self.tracks_families:
            raise ValueError("new families need family tracking with mutations")
        rec = self.recorder
        family = rec.of_cells("found", (rec.everywhere(mask, self.version), rec.everywhere(self.trait("family"), self.version)),
                              domain=self.version)
        rec.whole.add(family)
        self.set_trait(rec.constant(1), "family", family, "i")

    def reorient(self, allowed, scores=None, per_cell=False, where=None, sweeps=10):
        """The cells in a set of channels choose among these channels anew; ``scores``: one value per channel."""
        rec, options = self.recorder, np.flatnonzero(allowed)
        moving = rec.do("and", self.alive, self.in_set(allowed))
        if where is not None:
            moving = rec.do("and", moving, rec.gather(where, self.version))
        if len(options) < 2:
            return
        scores = None if scores is None or len({scores[k] for k in options}) == 1 else [scores[k] for k in options]
        if not self.exclusion:
            if scores is None:
                channel = self._any_of(options)
            else:
                scores = [score if per_cell else rec.gather(score, self.version) for score in scores]
                channel = self._option(rec.draw("categorical", scores, domain=self.version, mask=moving), options)
        elif scores is None:
            channel = self._put(moving, rec.constant(sum(2.0 ** k for k in options)))[1]
        elif per_cell:
            place = rec.of_cells("arrange", (rec.everywhere(moving, self.version),
                                             *(rec.everywhere(score, self.version) for score in scores)), int(sweeps),
                                 domain=self.version)
            rec.whole.add(place)
            rec.bounds[place] = (0.0, len(options) - 1.0)
            channel = self._option(place, options)
        else:
            number = rec.tally(moving, self.version)
            occupied = rec.draw("boltzmann", (number, *scores), len(options), domain=0)
            channel = self._put(moving, rec.add_up([rec.do("mul", rec.constant(2.0 ** k), own)
                                                    for k, own in zip(options, occupied)]))[1]
        self.channel = rec.do("where", moving, channel, self.channel)

    # ----------------------------------------------- arrays of different cells

    def extended(self, old, new) -> Axis:
        """The axis of an array that lists the cells of ``old`` and then those of ``new``, their daughters."""
        rec = self.recorder
        if new.domain != old.domain + 1 or not self.contained(new.mask, self.new[new.domain]):
            raise TraceError("lists of cells joined to one")
        return Axis(rec, new.domain, rec.do("where", self.new[new.domain], new.mask, rec.carry(old.mask, new.domain)))

    def contained(self, mask, whole) -> bool:
        """Whether a selection is known to be a part of another one."""
        rec = self.recorder
        if mask == whole or rec.constants.get(whole) == 1 or rec.constants.get(mask) == 0:
            return True
        if mask in rec.constants:
            return False
        name, _, operands, _ = rec.made_by[mask]
        return name == "and" and any(self.contained(own, whole) for own in operands) or (
            mask in self._subsets and self.contained(self._subsets[mask], whole))

    def _later(self, mask, version, wanted) -> int:
        """The same cells in a later version of the table."""
        rec = self.recorder
        while version < wanted:
            version += 1
            mask = rec.do("and", rec.carry(mask, version), rec.do("not", self.new[version]))
        return mask

    def now(self, positions, axis) -> Axis:
        """The cells at ``positions``, taken before a division, in the present table of cells."""
        alive, version = positions.parent, positions.parent.domain
        if version and version <= axis.domain:
            for later in range(version + 1, axis.domain + 1):
                alive = self.extended(alive, Axis(self.recorder, later, self.new[later]))
            if alive == axis:
                return Axis(self.recorder, axis.domain, self._later(positions.axis.mask, version, axis.domain),
                            positions.axis.key)
        raise TraceError("positions of cells from before others were removed")

    def aligned(self, ids, own, wanted):
        """Values of the cells of one axis for as many cells of another, e.g. of mothers for their daughters."""
        rec = self.recorder
        if own.domain == wanted.domain:
            if self.contained(own.mask, wanted.mask) or self.contained(wanted.mask, own.mask):
                if own.size == wanted.size:  # a guard: then they are the same cells
                    return ids
                raise ValueError("operands could not be broadcast together: arrays of different cells")
            mothers = self.mothers.get(own.domain)
            if mothers is not None and wanted.mask == self.new[own.domain]:
                there = Axis(rec, own.domain, self._later(mothers, own.domain - 1, own.domain))
                return self._carried(self.aligned(ids, own, there) if own != there else ids, wanted.domain)
        elif own.domain + 1 == wanted.domain and wanted.mask == self.new[wanted.domain]:
            there = Axis(rec, own.domain, self.mothers[wanted.domain])
            return self._carried(self.aligned(ids, own, there) if own != there else ids, wanted.domain)
        raise TraceError("arrays of different cells")

    def _carried(self, ids, version):
        return np.array([self.recorder.carry(value, version) for value in np.ravel(ids).tolist()],
                        dtype=np.int64).reshape(np.shape(ids))


class RecordedCells(Cells):
    """:class:`~lgca.cells.Cells` of a rule that is being recorded."""

    def __init__(self, state):
        object.__setattr__(self, "_state", state)
        object.__setattr__(self, "_lgca", state._lgca)
        object.__setattr__(self, "_population", state.population)

    def __len__(self):
        raise TraceError("the number of cells in a function that is not recorded")

    def __repr__(self):
        return f"<cells; traits: {', '.join(self.traits) or 'none'}>"

    def _array(self, value, kind, role=None):
        return Traced(self._population.recorder, value, kind, self._population.axis, writeable=False, role=role)

    # ------------------------------------------------------------------ views

    @property
    def label(self):
        rec, version = self._population.recorder, self._population.version
        return self._array(rec.source("table", 1, (0.0, 2.0 ** 32), whole=True, domain=version, after=rec.after(version)),
                           "i", ("label",))

    @property
    def channel(self):
        return self._array(self._population.channel, "i")

    @property
    def index(self):
        rec, dims = self._population.recorder, self._state.dims
        return self._array(rec.gather(rec.per_node(np.arange(np.prod(dims)).reshape(dims)), self._population.version),
                           "i", ("node",))

    @property
    def node(self):
        return np.unravel_index(self.index, self._state.dims)

    @property
    def traits(self):
        return self._population.names

    def __getitem__(self, name):
        return self._array(self._population.trait(name), self._population.kinds[name])

    def in_channels(self, channels):
        return self._array(self._population.in_set(self._allowed(channels)), "b")

    # ------------------------------------------------------------- operations

    def pick(self, which, number):
        rec = self._population.recorder
        number = np.broadcast_to(number, self._state.dims) if isinstance(number, Traced) else np.asarray(number)
        value = int(_values(rec, number)[0])
        return self._array(self._population.choose(self._mask(which), value), "b")

    def kill(self, which):
        self._state._allow("remove cells", "birth_death")
        dead = self._mask(which)
        number = self._array(dead, "b").sum()
        self._population.kill(dead)
        self._state._cells_changed()
        return number

    def set_trait(self, which, name, values):
        self._state._allow("set traits", "phenotype_switch")
        self._population.trait(name)  # known?
        rec, axis = self._population.recorder, Axis(self._population.recorder, self._population.version, self._mask(which))
        ids, kind = _values(rec, values, axis)
        if ids.ndim and ids.size != 1:
            raise TraceError("an array of numbers as the traits of cells")
        self._population.set_trait(axis.mask, name, int(ids.reshape(-1)[0]), kind)

    def found_families(self, which):
        self._state._allow("found families", "phenotype_switch")
        self._population.found_families(self._mask(which))

    def move(self, which, channels):
        self._state._allow("move cells", "reorientation")
        moved = self._array(self._population.move(self._mask(which), self._allowed(channels)), "b")
        self._state._cells_changed()
        return moved

    def divide(self, which, channels="all", new_family=False):
        self._state._allow("divide cells", "birth_death")
        dividing, population = self._mask(which), self._population
        if not isinstance(new_family, (bool, np.bool_)):
            raise TraceError("new families for the daughters of some cells; use found_families")
        if isinstance(channels, str) and channels == "same":
            if self._state.volume_exclusion:
                raise ValueError("channels='same' needs a model without volume exclusion")
            daughters = population.divide(dividing)
        else:
            daughters = population.divide(dividing, self._allowed(channels))
        if new_family:
            population.found_families(daughters.mask)
        self._state._cells_changed()
        return Positions(population.recorder, population.axis, daughters)

    # ---------------------------------------------------------------- helpers

    def _allowed(self, channels):
        if isinstance(channels, Traced) and channels.numbers() is None:
            raise TraceError("channels that depend on the state")
        return np.asarray(channel_mask(np.asarray(channels) if isinstance(channels, Traced) else channels, self._state.K,
                                       self._state.velocitychannels))

    def _mask(self, which) -> int:
        """The value that tells which cells are selected."""
        axis, rec = self._population.axis, self._population.recorder
        if type(which) is Positions:
            return (which.axis if which.parent == axis else self._population.now(which, axis)).mask
        if type(which) is not Traced or which.kind != "b" or which.ids.ndim:
            raise TraceError("a selection of cells by anything but a mask or their positions")
        if which.leads != axis:
            raise ValueError("a mask of cells must have one entry per cell; if cells were killed or divided since the mask "
                             "was computed, compute it after these operations")
        return rec.do("and", axis.mask, int(which.ids))

    def _rank(self, selected):
        raise TraceError("the rank of cells")

    _place = _set = _channel_set = _rank


def cell_scores(rec, scores, axis):
    """Scores of cells for the channels, as numbers of values."""
    ids, kind = _values(rec, scores, axis)
    return _cast(rec, ids, kind, "f")


def isin(cells, others):
    """``np.isin(cells.label, labels)`` for labels of cells of this step."""
    population, rec = cells.recorder.population, cells.recorder
    if type(others) is not Traced or cells.role != ("label",) or others.role != ("label",):
        raise TraceError("np.isin of anything but the labels of cells")
    own, wanted = others.leads, cells.leads
    if own.domain > wanted.domain:
        raise TraceError("np.isin with cells that came later")
    mask = population._later(own.mask, own.domain, wanted.domain)
    return Traced(rec, _each(rec, "bool", mask), "b", cells.leads)
