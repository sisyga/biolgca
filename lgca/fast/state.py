"""The lattice state that a rule sees while it is recorded, and the NumPy it calls."""

from __future__ import annotations

import contextlib
import functools
import sys
import threading
import types

import numpy as np

from .. import builtin_rules, lattice_state, mutations, switching
from ..blocks import operations
from ..lattice_state import LatticeState, _species_indices
from ..rules import CellWeights
from .cells import RecordedCells, cell_scores
from .record import (
    Axis,
    Positions,
    Size,
    Traced,
    TraceError,
    _by_node,
    _cast,
    _common_front,
    _dtype,
    _front_of,
    _in_a_row,
    _kind,
    _Recorded,
    _values,
    broadcast_to,
)

__all__ = ["RecordedState", "RecordingRNG", "recording"]


class RecordingRNG:
    """``state.rng`` of a recorded rule: notes the draws instead of making them."""

    def __init__(self, recorder):
        self.recorder = recorder
        self._domain, self._mask = 0, None  # of the array that is being drawn

    def __getattr__(self, name):
        raise TraceError(f"state.rng.{name}")

    def _made(self, size, parameters, draw, kind):
        """``draw(values of the parameters)`` for every entry of an array of shape ``size``."""
        rec = self.recorder
        if size is None:
            leads = _common_front(parameters)
            leads = leads or any(np.ndim(value) >= len(rec.dims) and _front_of(rec, np.shape(value))[0] is True
                                 for value in parameters)
            trailing = None
        elif isinstance(size, Traced):  # e.g. mask.sum()
            leads, trailing = self._selection(size), ()
        else:
            shape = tuple(size) if isinstance(size, (tuple, list)) else (size,)
            leads, trailing = _front_of(rec, shape)
            if not leads and shape[:1] == (int(np.prod(rec.dims)),):
                leads, trailing = _in_a_row(rec), shape[1:]
        if not leads:
            raise TraceError("a random number for the whole lattice")
        arrays = [_values(rec, value, leads) for value in parameters]
        if trailing is None:
            trailing = np.broadcast_shapes(*(ids.shape for ids, _ in arrays)) if arrays else ()
        rows = [np.broadcast_to(ids, trailing).ravel().tolist() for ids, _ in arrays]
        count = int(np.prod(trailing, dtype=int))
        self._domain, self._mask = (0, None) if leads is True else (leads.domain, leads.mask)
        ids = [draw(*(row[index] for row in rows)) for index in range(count)]
        return Traced(rec, np.array(ids, dtype=np.int64).reshape(trailing), kind, leads)

    def _selection(self, size):
        """The cells that were counted for a number of draws, ``rng.random(mask.sum())``."""
        rec, value = self.recorder, int(size.ids.reshape(-1)[0]) if size.ids.size == 1 else None
        name, _, operands, _ = rec.made_by.get(value, ("", (), (), None))
        if name != "lattice_sum" or operands[0] not in rec.flags:
            raise TraceError("as many random numbers as a number that depends on the state")
        return Axis(rec, rec.domain[operands[0]], operands[0])

    def _draw(self, name, *operands):
        return self.recorder.draw(name, operands, domain=self._domain, mask=self._mask)

    def _formula(self, size, parameters, formula):
        """A distribution as a function of one uniform random number in (0, 1]."""
        rec = self.recorder

        def draw(*values):
            u = Traced(rec, rec.do("sub", rec.constant(1), self._draw("uniform")), "f", self._leads())
            return int(formula(u, *(Traced(rec, value, "f", self._leads()) for value in values)).ids)

        return self._made(size, parameters, draw, "f")

    def _leads(self):
        return Axis(self.recorder, self._domain, self._mask) if self._domain or self._mask is not None else True

    def random(self, size=None, dtype=None, out=None):
        return self._made(size, (), lambda: self._draw("uniform"), "f")

    def uniform(self, low=0.0, high=1.0, size=None):
        rec = self.recorder
        return self._made(size, (low, high), lambda a, b: rec.do(
            "add", a, rec.do("mul", rec.do("sub", b, a), self._draw("uniform"))), "f")

    def standard_normal(self, size=None, dtype=None, out=None):
        return self._made(size, (), lambda: self._draw("normal"), "f")

    def normal(self, loc=0.0, scale=1.0, size=None):
        if np.any(~(_asarray(scale) >= 0)):
            raise ValueError("scale < 0")
        rec = self.recorder
        return self._made(size, (loc, scale), lambda a, b: rec.do("add", a, rec.do("mul", b, self._draw("normal"))), "f")

    def lognormal(self, mean=0.0, sigma=1.0, size=None):
        return np.exp(self.normal(mean, sigma, size))

    def exponential(self, scale=1.0, size=None):
        if np.any(~(_asarray(scale) >= 0)):
            raise ValueError("scale < 0")
        rec = self.recorder
        return self._made(size, (scale,), lambda a: rec.do("mul", a, self._draw("exponential")), "f")

    def standard_exponential(self, size=None, dtype=None, method=None, out=None):
        return self.exponential(1.0, size)

    def gamma(self, shape, scale=1.0, size=None):
        if np.any(~(_asarray(shape) >= 0)) or np.any(~(_asarray(scale) >= 0)):
            raise ValueError("shape < 0 or scale < 0")
        rec = self.recorder
        return self._made(size, (shape, scale), lambda a, b: rec.do("mul", b, self._draw("gamma", a)), "f")

    def standard_gamma(self, shape, size=None, dtype=None, out=None):
        return self.gamma(shape, 1.0, size)

    def chisquare(self, df, size=None):
        return self.gamma(_asarray(df) / 2, 2.0, size)

    def beta(self, a, b, size=None):
        if np.any(~(_asarray(a) > 0)) or np.any(~(_asarray(b) > 0)):
            raise ValueError("a <= 0 or b <= 0")
        rec = self.recorder

        def draw(a, b):
            x, y = self._draw("gamma", a), self._draw("gamma", b)
            return rec.do("div", x, rec.do("add", x, y))

        return self._made(size, (a, b), draw, "f")

    def laplace(self, loc=0.0, scale=1.0, size=None):
        return self._formula(size, (loc, scale), lambda u, loc, scale: loc + scale * np.where(
            u <= 0.5, np.log(2 * u), -np.log(2 * (1 - u) + 2.0 ** -52)))

    def logistic(self, loc=0.0, scale=1.0, size=None):
        return self._formula(size, (loc, scale), lambda u, loc, scale: loc + scale * (np.log(u) - np.log(1 - u + 2.0 ** -53)))

    def gumbel(self, loc=0.0, scale=1.0, size=None):
        return self._formula(size, (loc, scale), lambda u, loc, scale: loc - scale * np.log(-np.log(u) + 2.0 ** -53))

    def rayleigh(self, scale=1.0, size=None):
        return self._formula(size, (scale,), lambda u, scale: scale * np.sqrt(-2 * np.log(u)))

    def weibull(self, a, size=None):
        return self._formula(size, (a,), lambda u, a: np.exp(np.log(-np.log(u) + 2.0 ** -53) / a))

    def pareto(self, a, size=None):
        return self._formula(size, (a,), lambda u, a: np.expm1(-np.log(u) / a))

    def power(self, a, size=None):
        return self._formula(size, (a,), lambda u, a: np.exp(np.log(u) / a))

    def standard_cauchy(self, size=None):
        return self._formula(size, (), lambda u: np.tan(np.pi * (u - 0.5)))

    def triangular(self, left, mode, right, size=None):
        return self._formula(size, (left, mode, right), lambda u, left, mode, right: np.where(
            u * (right - left) <= mode - left, left + np.sqrt(np.maximum(u * (right - left) * (mode - left), 0)),
            right - np.sqrt(np.maximum((1 - u) * (right - left) * (right - mode), 0))))

    def geometric(self, p, size=None):
        if np.any(~((_asarray(p) > 0) & (_asarray(p) <= 1))):
            raise ValueError("p <= 0, p > 1 or p contains NaNs")
        return self._formula(size, (p,), lambda u, p: np.where(
            p < 1, np.maximum(np.ceil(np.log(u) / np.log1p(-np.minimum(p, 1 - 2.0 ** -53))), 1), 1)).astype(np.int64)

    def binomial(self, n, p, size=None):
        if np.any(~((_asarray(p) >= 0) & (_asarray(p) <= 1))):
            raise ValueError("p < 0, p > 1 or p contains NaNs")
        if np.any(_asarray(n) < 0):
            raise ValueError("n < 0")
        return self._made(size, (n, p), lambda n, p: self._draw("binomial", n, p), "i")

    def poisson(self, lam=1.0, size=None):
        if np.any(~(_asarray(lam) >= 0)):
            raise ValueError("lam < 0 or lam contains NaNs")
        return self._made(size, (lam,), lambda mean: self._draw("poisson", mean), "i")

    def hypergeometric(self, ngood, nbad, nsample, size=None):
        if np.any(_asarray(ngood) + nbad < nsample):
            raise ValueError("ngood + nbad < nsample")
        return self._made(size, (ngood, nbad, nsample), lambda *values: self._draw("hypergeometric", *values), "i")

    def integers(self, low, high=None, size=None, dtype=int, endpoint=False):
        low, high = (0, low) if high is None else (low, high)
        rec = self.recorder

        def draw(a, b):
            width = rec.do("sub", b, a) if not endpoint else rec.do("add", rec.do("sub", b, a), rec.constant(1))
            value = rec.do("floor", rec.do("mul", width, self._draw("uniform")))
            if width in rec.constants and value not in rec.constants:
                rec.bounds[value] = (0.0, rec.constants[width] - 1.0)  # the draws are below 1
            return rec.do("add", a, value)

        return self._made(size, (low, high), draw, "i")

    def multinomial(self, n, pvals, size=None):
        if size is not None:
            raise TraceError("state.rng.multinomial with size")
        return multinomial(self, n, pvals)

    def choice(self, a, size=None, replace=True, p=None, axis=0, shuffle=True):
        if isinstance(a, _Recorded) or isinstance(p, _Recorded) or not replace or np.ndim(a) > 1:
            raise TraceError("state.rng.choice of values that depend on the state, or without replacement")
        options = np.arange(a) if np.ndim(a) == 0 else np.asarray(a)
        p = np.full(len(options), 1 / len(options)) if p is None else np.asarray(p, dtype=float)
        draws = self.random(size)
        result = np.where(draws < 1, options[-1], options[-1])
        for option, below in reversed(list(zip(options[:-1], np.cumsum(p)[:-1]))):
            result = np.where(draws < below, option, result)
        return result


# --------------------------------------------- draws that the library makes in functions of its own

def _placed(rng, name, number, scores, channels, kind):
    """Draws that put ``number`` cells per entry on channels: a new last axis, or that of ``scores``."""
    rec = rng.recorder
    number = _values(rec, number)[0]
    if scores is not None:
        scores = _values(rec, scores)[0]
        shape = np.broadcast_shapes(number.shape, scores.shape[:-1])
        channels = scores.shape[-1]
        scores = np.broadcast_to(scores, shape + (channels,)).reshape(-1, channels).tolist()
        number = np.broadcast_to(number, shape)
    shape = number.shape
    made = np.empty((number.size, channels), dtype=np.int64)
    for index, own in enumerate(number.ravel().tolist()):
        operands = [own] if scores is None else [own, *scores[index]]
        made[index] = rec.draw(name, operands, channels)
    return Traced(rec, made.reshape(shape + (channels,)), kind)


def multinomial(rng, number, pvals):
    pvals = np.asarray(pvals, dtype=float) if not isinstance(pvals, Traced) else pvals
    if not isinstance(pvals, Traced) and pvals.ndim == 1 and np.all(pvals == pvals[0]):
        return _placed(rng, "spread", number, None, len(pvals), "i")
    return _placed(rng, "multinomial", number, pvals, None, "i")


def _binomial(rng, number, p):
    rec = rng.recorder
    ids = np.broadcast_arrays(_values(rec, number)[0], _values(rec, p)[0])
    drawn = [rec.draw("binomial", pair) for pair in zip(*(a.ravel().tolist() for a in ids))]
    return Traced(rec, np.array(drawn, dtype=np.int64).reshape(ids[0].shape), "i")


def _occupancy(rng, number, channels):
    return _placed(rng, "occupy", number, None, int(channels), "b")


def _pick(rng, candidates, number):
    rec = rng.recorder
    candidates, kind = _values(rec, candidates)
    return _placed(rng, "pick", number, Traced(rec, _cast(rec, candidates, kind, "b"), "b"), None, "i")


def _at_most(rng, births, room):
    total = births.sum(axis=-1)
    kept = births.copy()
    left, wanted = np.minimum(total, room), total
    for species in range(births.shape[-1]):
        kept[..., species] = rng.hypergeometric(births[..., species], wanted - births[..., species], left)
        left, wanted = left - kept[..., species], wanted - births[..., species]
    return kept


def _choice_probabilities(log_weights):
    """:func:`lgca.switching.choice_probabilities`, with the choices on the last axis."""
    stacked = np.stack([_asarray(value).astype(float) for value in log_weights], axis=-1)
    largest = np.maximum(stacked.max(axis=-1), 0.0)
    scaled = np.exp(stacked - largest[..., None])
    total = np.exp(-largest) + scaled.sum(axis=-1)
    return [scaled[..., k] / total for k in range(len(log_weights))]


def _by_species(rng, number, p, axis):
    p = np.ravel(p)
    shape = [1] * (number.ndim - len(rng.recorder.dims))
    shape[axis] = len(p)
    return _binomial(rng, number, p.reshape(shape))


def _channel_binomial(state, p):
    return _binomial(state.rng, state.counts, p)


def _reorient(state, weights, channels="all", species=None, where=None):
    """:func:`lgca.blocks.operations.reorient`."""
    state._allow("move cells", "reorientation")
    allowed = state._channel_mask(channels)
    if isinstance(weights, CellWeights):
        if not np.all(np.isfinite(weights.values)):
            raise ValueError("the strength of a cue must be a finite number for every cell")
        where = None if where is None else int(_values(state.recorder, broadcast_to(_asarray(where), state.dims))[0])
        scores = broadcast_to(_of_cells(weights, state.cells), (Size(state.population.axis), state.K))
        state.population.reorient(allowed, scores.ids.tolist(), True, where)
        state._cells_changed()
        return
    if where is not None and np.ndim(weights):
        weights = np.where(broadcast_to(where, state.dims)[..., None], weights, 0)
    moving = np.ones(state.n_species, dtype=bool)
    if species is not None:
        moving[np.setdiff1d(np.arange(state.n_species), _species_indices(species, state.n_species))] = False
    if not isinstance(weights, Traced):
        weights = np.asarray(weights, dtype=float)
    if not np.all(np.isfinite(weights)):
        raise ValueError("the strength of a cue must be a finite number at every node")
    if np.ndim(weights) > len(state.dims):
        weights = weights[..., None, :]
    state._draw_channels(weights, allowed, moving, where)


def _of_cells(weights, cells):
    """The values of :class:`~lgca.rules.CellWeights`, if they are in the order of the cells."""
    labels, values = weights.labels, weights.values
    if type(labels) is not Traced or not labels.tells("label") or labels.leads != cells.label.leads:
        raise TraceError("weights of cells in another order than that of state.cells")
    return values


def _into_empty(rng, attempts, occupied, channels):
    attempts = np.minimum(attempts, channels)
    return rng.hypergeometric(channels - occupied, occupied, attempts)


def _redrawn(rng, values, changed, low, high):
    """:func:`lgca.mutations._redrawn`: a new trait that is drawn until it lies between the bounds."""
    rec, axis = rng.recorder, values.leads
    if not isinstance(axis, Axis):
        raise TraceError("effects between bounds for anything but cells")
    drawn = rec.drawn_until(lambda: int(changed(values, len_(values)).ids), low, high, axis.mask)
    new = Traced(rec, drawn, "f", axis)
    if np.any(np.isnan(new)):
        raise ValueError("mutation effects keep falling outside the bounds")
    return new


# ------------------------------------------------------------------------------------ the state

class Table(np.ndarray):
    """An array of numbers with a few entries that can be read at an index that depends on the state."""

    def __getitem__(self, index):
        if isinstance(index, _Recorded) or isinstance(index, tuple) and any(isinstance(item, _Recorded) for item in index):
            return _entries(self.view(np.ndarray), index)
        return super().__getitem__(index)


def _entries(array, index):
    """``array[index]`` for an array of numbers and an index that depends on the state."""
    rec, first = _ACTIVE.recorder, index[0] if isinstance(index, tuple) else index
    tells, dims = first.tells if type(first) is Traced else lambda *role: False, rec.dims
    if tells("node") and array.shape[0] == np.prod(dims):  # one value per node, in one row
        array = array.reshape(dims + array.shape[1:])
        return Traced(rec, *_values(rec, array)).reshape(-1, *array.shape[len(dims):])[index]
    for axis, size in enumerate(dims):  # one value per row or column
        if first is index and tells("coordinate", axis) and array.shape == (size,) and isinstance(first.leads, Axis):
            values = np.broadcast_to(array.reshape([-1 if own == axis else 1 for own in range(len(dims))]), dims)
            return Traced(rec, _by_node(rec, values.reshape(-1)), _kind(array.dtype))._at(first.leads)
    at_nodes = tells("coordinate", 0) and array.shape[:len(dims)] == dims
    return Traced(rec, *_values(rec, array, at_nodes), at_nodes)[index]


def _table(values):
    return values.view(Table) if type(values) is np.ndarray and values.dtype.kind in "biuf" else values


class _Props(dict):
    """The names of the traits; the values are those of ``state.cells``."""

    def __getitem__(self, *name):
        raise TraceError("the model's own lgca.props; use state.cells[name]")

    get = values = items = __getitem__

class _Lattice:
    """What a recorded rule may ask the model for: what stays the same during a run."""

    _ALLOWED = ("c", "velocitychannels", "restchannels", "geometry", "bc", "K", "dims", "n_species", "r_int", "capacity",
                "interaction")

    def __init__(self, lgca):
        self.__dict__.update({name: _table(getattr(lgca, name)) for name in self._ALLOWED if hasattr(lgca, name)})
        if hasattr(lgca, "props"):
            self.props = _Props(dict.fromkeys(lgca.props))

    def __getattr__(self, name):
        raise TraceError(f"the model's own lgca.{name}")


class RecordedState(LatticeState):
    """A :class:`~lgca.lattice_state.LatticeState` whose arrays are recorded.

    ``engine`` is the :class:`~lgca.fast.engine.FastBackend` that knows the lattice; ``cells`` and ``written`` (fields
    changed so far) come from the rules recorded before this one.
    """

    def __init__(self, engine, recorder, cells, written, *, kind, capacity=None, step=None):
        lgca = engine.lgca
        object.__setattr__(self, "_engine", engine)
        object.__setattr__(self, "recorder", recorder)
        self._lgca = _Lattice(lgca)
        self._kind = self._law = kind
        self.fields_read = set()
        self._fields_written = dict(written)
        self._own_fields = set()
        self._step = step
        self._dims = recorder.dims
        self._interior = None
        self._identity = False
        self._positions = self._ghost_cells = None
        self._has_species_axis = engine.species_axis
        self._ve = engine.exclusion
        self._dtype = np.int64
        self._counts = cells
        capacity = getattr(lgca, "_state_capacity", None) if capacity is None else capacity
        self._capacity_set = capacity is not None or not self._ve
        self._capacity = int(getattr(lgca, "capacity", lgca.K) if capacity is None else capacity)
        self._owner = None
        self._read_only = self._sensing_only = False
        self._taking_part = None
        self._model_species = engine.n_species
        self._shown = np.arange(engine.n_species)
        self._initial = None
        self._rng = RecordingRNG(recorder)

    @property
    def rng(self):
        return self._rng

    @property
    def c(self):
        return LatticeState.c.fget(self).view(Table)

    @property
    def step(self):
        if self._step is not None:  # the number, for rules that need it as one: recorded again in every step
            self._engine.needs_step = True
            return self._step
        value = self.recorder.source("step", bounds=(0.0, 2.0 ** 53), whole=True)
        return Traced(self.recorder, self.recorder.telling(value, "number"), "i", leads=False)

    @property
    def counts(self):
        return Traced(self.recorder, self._counts.ids, np.dtype(np.int8 if self._ve else np.int64), writeable=False)

    @counts.setter
    def counts(self, value):
        before = self._counts
        LatticeState.counts.fset(self, value)
        if self._ve:  # a guard checks it
            for own in set(self._counts.ids.ravel().tolist()) - self.recorder.constants.keys():
                self.recorder.describe(own, (0.0, 1.0), whole=True, flag=True)
        if self._initial is None and self._kind in lattice_state._KEPT:  # only assignments can break the law
            self._initial = lattice_state._conserved(before, self._kind, len(self._dims))

    def neighbor_sum(self, values):
        values = self._lattice_values(values)
        table, directions = self._engine.neighbour_sum()
        return self._gathered(values, table, [np.ones(directions)] * 1)[0]

    def neighbor_values(self, values):
        values = self._lattice_values(values, scalar=True).astype(float)
        table, directions = self._engine.neighbour_table()
        parts = self._gathered(values, table, np.eye(directions))
        return np.stack(parts, axis=-1)

    def gradient(self, values):
        engine, rec = self._engine, self.recorder
        if isinstance(values, str):
            name, values = values, self.field(values)
            if values.ndim != len(self._dims):
                raise ValueError("gradient needs a scalar field with one value per node")
            table, weights, offsets, divisor = engine.gradient(name)
        else:
            values = self._lattice_values(values, scalar=True)
            table, weights, offsets, divisor = engine.gradient(None)
        parts = self._gathered(values.astype(float), table, weights)
        for part, offset in zip(parts, offsets):
            if offset is not None:  # a wall with a fixed value
                part[...] = part + Traced(rec, rec.per_node(offset), "f")
        return np.stack(parts, axis=-1) / divisor

    def _lattice_values(self, values, scalar=False):
        if not isinstance(values, Traced):
            values = np.asarray(values)
        if np.shape(values)[:len(self._dims)] != self._dims:
            raise ValueError(f"values must start with the lattice shape {self._dims}, got {np.shape(values)}")
        if scalar and np.shape(values) != self._dims:
            raise ValueError(self._not_lattice_shaped(np.shape(values)))
        if isinstance(values, Traced):
            return values
        ids, kind = _values(self.recorder, values)
        return Traced(self.recorder, ids, kind)

    def _gathered(self, values, table, weights):
        """For every row of ``weights``, the weighted sum over the neighbours of each entry of ``values``."""
        rec = self.recorder
        made = []
        for row in np.asarray(weights)[:, self._engine.order]:
            ids = [rec.neighbours(value, table, [float(w) for w in row]) for value in values.ids.ravel().tolist()]
            made.append(Traced(rec, np.array(ids, dtype=np.int64).reshape(values.ids.shape), "f"))
        return made

    def field(self, name):
        if name not in self._fields_written:
            self._fields_written[name] = self._engine.recorded_field(self.recorder, name)
        self.fields_read.add(name)
        view = self._fields_written[name].view()
        view.writeable = False
        return view

    def set_field(self, name, values):
        self._allow("set fields", "field")
        current = self.field(name)
        values = values if isinstance(values, Traced) else np.asarray(values, dtype=float)
        if np.shape(values) != current.shape:
            raise ValueError(f"field {name!r} has shape {current.shape}; set_field got {np.shape(values)}")
        if not np.all(np.isfinite(values)):
            raise ValueError(f"the new values of field {name!r} must be finite")
        ids, kind = _values(self.recorder, values)
        self._fields_written[name] = Traced(self.recorder, _cast(self.recorder, ids, kind, "f").copy(), "f")
        self._own_fields.add(name)

    @property
    def fields_written(self):
        return tuple(self._own_fields)

    def remove_cells(self, p):
        self._allow("remove cells", "birth_death")
        removed = _binomial(self.rng, self._counts, self._probability(p, "p"))
        self._counts = self._counts - removed
        return removed.sum(axis=-1)

    def mark(self):
        """Another one after the rule has changed the cells."""
        return id(self._counts)

    def commit(self):
        """Nothing is written: the engine takes the cells and fields from the state."""
        if self._sensing_only:
            raise TypeError("a state from sensing() shows some species only and cannot be committed")
        self._allow("be committed", "field")
        if self._initial is not None:
            self._check_law()

    def _pad(self, values):
        raise TraceError("nodes beyond the edge of the lattice")

    _padded_field = _pad

    def _spread(self, number, allowed):
        rec = self.recorder
        number = _values(rec, number)[0]
        ids = np.full(number.shape + (self.K,), rec.constant(0))
        for species in range(number.shape[-1]):
            options = np.flatnonzero(allowed[species])
            for index in np.ndindex(number.shape[:-1]):
                ids[index + (species, options)] = rec.draw("spread", (int(number[index + (species,)]),), len(options))
        return Traced(rec, ids, "i")

    def _choose(self, free, number):
        return _pick(self.rng, np.broadcast_to(free, self._counts.shape), number)

    def _switch_ve(self, transition, allowed):
        rec, rng, species = self.recorder, self.rng, range(self.n_species)
        before, zero = self._counts, rec.constant(0)
        after = before.copy()
        switched = Traced(rec, np.full((self.n_species,) * 2, zero), "i")
        rates = transition if isinstance(transition, Traced) else Traced(
            rec, _values(rec, np.asarray(transition))[0], "f", np.ndim(transition) > 2)
        free = before == 0
        # the species that every cell aims at
        aims = np.full((self.n_species, self.n_species, self.K), rec.constant(0))  # to, from, channel
        if self.n_species == 2:
            for a in species:
                aims[1 - a, a] = _binomial(rng, before[..., a, :], rates[..., a, 1 - a]).ids
        else:
            draws = rng.random(before.shape)
            for a in species:
                low = 0.0
                for b in species:
                    high = low + rates[..., a, b] if b < self.n_species - 1 else np.full(self.dims, 2.0)
                    if a != b:
                        inside = (draws[..., a, :] >= np.expand_dims(low, -1) if b else True) & (
                            draws[..., a, :] < np.expand_dims(high, -1) if isinstance(high, Traced) else True)
                        aims[b, a] = (before[..., a, :].astype(bool) & inside).ids
                    low = high
        aims = Traced(rec, aims, "b")
        for b in species:
            others = [a for a in species if a != b]
            aiming = aims[..., b, others, :]
            if allowed is None:  # one winner per channel among the species that want its free slot
                wanted = np.swapaxes(aiming, -1, -2)
                winners = np.swapaxes(_pick(rng, wanted, wanted.any(axis=-1) & free[..., b, :]), -1, -2)
                landed = winners.sum(axis=-2)
            else:  # they aim at distinct channels of the set and succeed where the channel was free
                options = np.flatnonzero(allowed[b])
                number = np.minimum(aiming.sum(axis=(-2, -1)), len(options))
                landed = Traced(rec, np.full(self.K, zero), "i")
                landed[..., options] = _occupancy(rng, number, len(options))
                landed = landed * free[..., b, :]
                flat = aiming.reshape(self.dims + (-1,))
                winners = _pick(rng, flat, landed.sum(axis=-1)).reshape(self.dims + (len(others), self.K))
            after[..., b, :] += landed
            after[..., others, :] = after[..., others, :] - winners
            switched[..., others, b] = winners.sum(axis=-1)
        self._counts = after
        return switched

    def _draw_channels(self, weights, allowed, moving, where=None):
        """One decision of the reorientation: ``weights`` broadcast to ``dims + (n_species, K)``."""
        rec, counts = self.recorder, self._counts
        scores, kind = _values(rec, weights)
        scores = np.broadcast_to(_cast(rec, scores, kind, "f"), (self.n_species, self.K))
        after, chosen = counts.copy(), np.flatnonzero(allowed)
        for species in np.flatnonzero(moving):
            own, score = counts.ids[species, chosen], scores[species, chosen]
            number = rec.add_up(own.tolist())
            alike = np.all(score == score[0])
            name = ("occupy" if alike else "boltzmann") if self._ve else ("spread" if alike else "softmax")
            after.ids[species, chosen] = rec.draw(name, [number] if alike else [number, *score.tolist()], len(chosen))
        self._counts = after if where is None else np.where(broadcast_to(where, self.dims)[..., None, None], after, counts)


class RecordedCellState(RecordedState):
    """The recorded state of an identity-based model. The rules of a segment share its ``population``."""

    def __init__(self, engine, recorder, cells, written, **options):
        self.__dict__["population"] = recorder.population
        super().__init__(engine, recorder, None, written, **options)
        self._identity, self._positions, self._first_type = True, {}, np.dtype(np.int8 if self._ve else np.int64)

    @property
    def _counts(self):
        shown = self.__dict__.get("_shown_counts")
        if shown is None:
            shown = Traced(self.recorder, np.reshape(self.population.counts(), (1, self.population.channels)), self._first_type)
        return shown

    @_counts.setter
    def _counts(self, value):
        self.__dict__["_shown_counts"] = value  # of a state from sensing()

    @property
    def _cells(self):
        return RecordedCells(self)

    def _cells_changed(self):
        self.__dict__.update(_shown_counts=None, _first_type=np.dtype(np.int64))

    counts = LatticeState.counts
    remove_cells = LatticeState.remove_cells

    def mark(self):
        own = self.population
        return own.version, own.alive, own.channel, tuple(own._traits.items())

    def _per_cell(self, values):
        rec, axis = self.recorder, self.population.axis
        ids, kind = _values(rec, values)
        ids = np.broadcast_to(ids, (1, self.K))[0].tolist()
        value = rec.lookup(self.population.channel, [rec.gather(own, axis.domain) for own in ids])
        return Traced(rec, value, kind, axis)

    def _per_node(self, index):
        return np.bincount(index, minlength=int(np.prod(self._dims))).reshape(self._dims + (1,))

    def shuffle_cells(self, channels="all", species=None):
        self._allow("move cells", "reorientation")
        if species is None or 0 in _species_indices(species, 1):
            self.population.reorient(np.asarray(self._channel_mask(channels)))
            self._cells_changed()

    def _draw_channels(self, weights, allowed, moving, where=None, sweeps=10):
        if not np.all(moving):
            return
        rec = self.recorder
        if isinstance(weights, Traced) and isinstance(weights.leads, Axis):
            scores, per_cell = cell_scores(rec, weights, self.population.axis), True
        else:
            scores, per_cell = _values(rec, weights)[0], False
        scores = np.broadcast_to(scores, (1, self.K) if not per_cell else (self.K,)).reshape(-1).tolist()
        where = None if where is None else int(_values(rec, broadcast_to(_asarray(where), self.dims))[0])
        self.population.reorient(np.asarray(allowed), scores, per_cell, where, sweeps)
        self._cells_changed()


# ----------------------------------------------------------------------------- NumPy for the rule

_ACTIVE = threading.local()
_LOCK = threading.RLock()


def _dims():
    recorder = getattr(_ACTIVE, "recorder", None)
    return None if recorder is None else recorder.dims


def _plain_or_table(value):
    """A new array of numbers of a rule: one that can be read at an index that depends on the state."""
    return value if getattr(_ACTIVE, "recorder", None) is None else _table(value)


def _creator(name, number):
    """``np.zeros`` and its kin: arrays of the lattice and of cells are recorded, others are plain."""
    original = getattr(np, name)

    def function(shape, *args, **kwargs):
        rec = getattr(_ACTIVE, "recorder", None)
        if rec is None:
            return original(shape, *args, **kwargs)
        leads, trailing = _front_of(rec, tuple(shape) if isinstance(shape, (tuple, list)) else (shape,))
        if not leads:
            return _table(original(shape, *args, **kwargs))
        dtype = kwargs.get("dtype", args[0] if args else None)
        return Traced(rec, np.full(trailing, rec.constant(number)), _dtype(float if dtype is None else dtype), leads)

    return function


def _full(shape, fill_value, dtype=None, **kwargs):
    rec = getattr(_ACTIVE, "recorder", None)
    if rec is None or not isinstance(fill_value, Traced) and not _front_of(
            rec, tuple(shape) if isinstance(shape, (tuple, list)) else (shape,))[0]:
        return _plain_or_table(np.full(shape, fill_value, dtype, **kwargs))
    if dtype is None:
        dtype = fill_value.dtype if isinstance(fill_value, Traced) else np.asarray(fill_value).dtype
    made = _creator("zeros", 0)(shape, dtype=dtype)
    made[...] = fill_value
    return made


def _arange(*args, **kwargs):
    if len(args) == 1 and isinstance(args[0], Size) and not kwargs:  # np.arange(len(cells))
        return Positions(args[0].axis.recorder, args[0].axis, args[0].axis)
    return _plain_or_table(np.arange(*args, **kwargs))


def _numbers(name):
    """A function of NumPy that makes an array of numbers."""
    original = getattr(np, name)
    return lambda *args, **kwargs: _plain_or_table(original(*args, **kwargs))


def _broadcast_to(array, shape, subok=False):
    first = shape[0] if isinstance(shape, (tuple, list)) and shape else shape
    return broadcast_to(array, shape, subok) if isinstance(first, Size) else np.broadcast_to(array, shape, subok)


def _unique(value, *args, **kwargs):
    return _plain_or_table(np.unique(value, *args, **kwargs)) if not args and not kwargs else np.unique(value, *args, **kwargs)


def _take(array, indices, *args, **kwargs):
    if isinstance(indices, _Recorded) and not isinstance(array, _Recorded):
        array = np.asarray(array)
        return _entries(array.ravel() if not args and not kwargs else array, indices)
    return np.take(array, indices, *args, **kwargs)


def _isscalar(value):
    return np.ndim(value) == 0 if type(value) is Traced else np.isscalar(value)


def len_(value):
    """``len`` for rules: the number of cells is not known while they are recorded."""
    if type(value) is RecordedCells:
        return Size(value._population.axis)
    if isinstance(value, Traced) and isinstance(value.leads, Axis) or type(value) is Positions:
        return value.shape[0]
    return len(value)


def _as_array(name):
    original = getattr(np, name)

    def function(value, dtype=None, *args, **kwargs):
        if type(value) is Positions:
            return value if dtype is None else value.astype(dtype)
        if isinstance(value, Size):
            return value.value()
        if isinstance(value, Traced):
            if args or kwargs.keys() - {"copy", "order"}:
                raise TraceError(f"an option of np.{name}")
            made = value if dtype is None else value.astype(dtype, copy=False)
            return made.copy() if made is value and kwargs.get("copy", name == "array") else made
        if _dims() is not None and isinstance(value, (list, tuple)) and any(isinstance(v, _Recorded) for v in value):
            if all(np.ndim(own) == 0 for own in value) and dtype is None and not args and not kwargs:
                return np.stack(value)
            raise TraceError("a list of arrays as an array; use np.stack(..., axis=-1)")
        return _plain_or_table(original(value, *args, **kwargs) if dtype is None else original(value, dtype, *args, **kwargs))

    return function


class _RecordingNumPy(types.ModuleType):
    """NumPy, but arrays with the shape of the lattice are recorded while a rule is."""

    def __init__(self):
        super().__init__("numpy")
        self.__dict__.update({name: function for name, function in _REPLACED.items()})

    def __getattr__(self, name):
        if name == "random" and _dims() is not None:
            raise TraceError("np.random; use state.rng")
        return getattr(np, name)


_REPLACED = {"zeros": _creator("zeros", 0), "empty": _creator("empty", 0), "ones": _creator("ones", 1), "full": _full,
             "arange": _arange, "broadcast_to": _broadcast_to, "unique": _unique, "take": _take,
             "isscalar": _isscalar,
             **{name: _numbers(name) for name in ("flatnonzero", "linspace", "logspace", "geomspace", "eye", "identity")},
             **{name: _as_array(name) for name in ("asarray", "array", "ascontiguousarray", "asanyarray", "asfortranarray")}}
_NUMPY = _RecordingNumPy()


def _asarray(value):
    return value if isinstance(value, Traced) else value.value() if isinstance(value, Size) else np.asarray(value)


def _for_recording(original, replacement):
    """A function of the library that draws numbers: ``replacement`` when its generator (or state) is recorded."""

    @functools.wraps(original)
    def function(first, *args, **kwargs):
        if isinstance(first, (RecordingRNG, RecordedState)):
            return replacement(first, *args, **kwargs)
        return original(first, *args, **kwargs)

    return function


def _no_check(original):
    @functools.wraps(original)
    def function(*values):
        return None if any(isinstance(value, Traced) for value in values) else original(*values)

    return function


_STAND_INS = {}
_STAND_INS[id(switching.choice_probabilities)] = lambda weights, own=switching.choice_probabilities: (
    _choice_probabilities(weights) if any(isinstance(value, Traced) for value in weights) else own(weights))
for _original, _replacement in (
        (lattice_state.random_occupancy, _occupancy), (lattice_state.occupied_binomial, _binomial),
        (lattice_state.occupied_multinomial, multinomial), (builtin_rules._pick, _pick),
        (builtin_rules._at_most, _at_most), (builtin_rules._by_species, _by_species),
        (builtin_rules._spread, lambda rng, number, channels: _placed(rng, "spread", number, None, channels, "i")),
        (builtin_rules._into_empty, _into_empty), (mutations._redrawn, _redrawn),
        (builtin_rules._draw_type, lambda rng, *probabilities: np.float64),
        (operations._binomial, _channel_binomial), (operations.reorient, _reorient)):
    _STAND_INS[id(_original)] = _for_recording(_original, _replacement)
_STAND_INS[id(lattice_state.channel_mask)] = lambda *args, own=lattice_state.channel_mask: _plain_or_table(own(*(
    np.asarray(value) if isinstance(value, np.ndarray) else value for value in args)))
for _original in (lattice_state._check_room, lattice_state._check_representable):
    _STAND_INS[id(_original)] = _no_check(_original)
for _name, _replacement in _REPLACED.items():
    _STAND_INS[id(getattr(np, _name))] = _replacement
_STAND_INS[id(np)] = _NUMPY


def _namespaces(functions):
    """The namespaces of functions and, transitively, of the functions that these call by name."""
    found, waiting = {}, [f for f in functions]
    library = [module.__dict__ for name, module in list(sys.modules.items())
               if name.startswith("lgca.") and not name.startswith(("lgca.fast", "lgca.gpu", "lgca.regular")) and "np" in getattr(module, "__dict__", {})]
    for space in library:
        found[id(space)] = space
    while waiting:
        function = waiting.pop()
        function = getattr(function, "__wrapped__", function)
        space = getattr(function, "__globals__", None)
        module = (space or {}).get("__name__", "")
        if space is None or id(space) in found or module.split(".")[0] in ("numpy", "scipy") or module.startswith(("lgca.fast", "lgca.gpu")):
            continue
        found[id(space)] = space
        waiting += [value for value in space.values() if isinstance(value, (types.FunctionType, functools._lru_cache_wrapper))]
    return list(found.values())


@contextlib.contextmanager
def recording(recorder, functions=()):
    """While this lasts, ``functions`` and the library compute with recorded arrays in this thread."""
    with _LOCK:
        changed, counting = [], []
        for space in _namespaces(functions):
            for key, value in list(space.items()):
                stand_in = _STAND_INS.get(id(value))
                if stand_in is None and isinstance(value, functools._lru_cache_wrapper):
                    stand_in = value.__wrapped__  # nothing recorded may stay in a cache
                elif type(value) is np.ndarray:
                    stand_in = _table(value)
                if stand_in is not None:
                    changed.append((space, key, value, stand_in))
            if "len" not in space:
                counting.append(space)
        try:
            _ACTIVE.recorder = recorder
            for space, key, _, stand_in in changed:
                space[key] = stand_in
            for space in counting:
                space["len"] = len_
            yield
        finally:
            _ACTIVE.recorder = None
            for space in counting:
                space.pop("len", None)
            for space, key, value, _ in changed:
                space[key] = value

