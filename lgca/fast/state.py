"""The lattice state that a rule sees while it is recorded, and the NumPy it calls."""

from __future__ import annotations

import contextlib
import functools
import sys
import threading
import types

import numpy as np

from .. import builtin_rules, lattice_state, switching
from ..blocks import operations
from ..lattice_state import LatticeState, _species_indices
from ..rules import CellWeights
from .record import Traced, TraceError, _cast, _values, broadcast_to

__all__ = ["RecordedState", "RecordingRNG", "recording"]


class RecordingRNG:
    """``state.rng`` of a recorded rule: notes the draws instead of making them."""

    def __init__(self, recorder):
        self.recorder = recorder

    def __getattr__(self, name):
        raise TraceError(f"state.rng.{name}")

    def _made(self, size, parameters, draw, kind):
        """``draw(values of the parameters)`` for every entry of an array of shape ``size``."""
        rec = self.recorder
        arrays = [_values(rec, value) for value in parameters]
        if size is None:
            leads = any(isinstance(value, Traced) and value.leads or np.ndim(value) >= len(rec.dims)
                        and np.shape(value)[:len(rec.dims)] == rec.dims for value in parameters)
            trailing = np.broadcast_shapes(*(ids.shape for ids, _ in arrays)) if arrays else ()
        else:
            size = (size,) if isinstance(size, (int, np.integer)) else tuple(size)
            leads, trailing = size[:len(rec.dims)] == rec.dims, size[len(rec.dims):]
        if not leads:
            raise TraceError("a random number for the whole lattice")
        rows = [np.broadcast_to(ids, trailing).ravel().tolist() for ids, _ in arrays]
        count = int(np.prod(trailing, dtype=int))
        ids = [draw(*(row[index] for row in rows)) for index in range(count)]
        return Traced(rec, np.array(ids, dtype=np.int64).reshape(trailing), kind)

    def random(self, size=None, dtype=None, out=None):
        return self._made(size, (), lambda: self.recorder.draw("uniform"), "f")

    def uniform(self, low=0.0, high=1.0, size=None):
        rec = self.recorder
        return self._made(size, (low, high), lambda a, b: rec.do(
            "add", a, rec.do("mul", rec.do("sub", b, a), rec.draw("uniform"))), "f")

    def standard_normal(self, size=None, dtype=None, out=None):
        return self._made(size, (), lambda: self.recorder.draw("normal"), "f")

    def normal(self, loc=0.0, scale=1.0, size=None):
        rec = self.recorder
        return self._made(size, (loc, scale), lambda a, b: rec.do("add", a, rec.do("mul", b, rec.draw("normal"))), "f")

    def exponential(self, scale=1.0, size=None):
        rec = self.recorder
        return self._made(size, (scale,), lambda a: rec.do(
            "mul", a, rec.do("neg", rec.do("log1p", rec.do("neg", rec.draw("uniform"))))), "f")

    def binomial(self, n, p, size=None):
        if np.any(~((_asarray(p) >= 0) & (_asarray(p) <= 1))):
            raise ValueError("p < 0, p > 1 or p contains NaNs")
        if np.any(_asarray(n) < 0):
            raise ValueError("n < 0")
        return self._made(size, (n, p), lambda n, p: self.recorder.draw("binomial", (n, p)), "i")

    def poisson(self, lam=1.0, size=None):
        if np.any(~(_asarray(lam) >= 0)):
            raise ValueError("lam < 0 or lam contains NaNs")
        return self._made(size, (lam,), lambda mean: self.recorder.draw("poisson", (mean,)), "i")

    def hypergeometric(self, ngood, nbad, nsample, size=None):
        if np.any(_asarray(ngood) + nbad < nsample):
            raise ValueError("ngood + nbad < nsample")
        return self._made(size, (ngood, nbad, nsample),
                          lambda *values: self.recorder.draw("hypergeometric", values), "i")

    def integers(self, low, high=None, size=None, dtype=int, endpoint=False):
        low, high = (0, low) if high is None else (low, high)
        rec = self.recorder

        def draw(a, b):
            width = rec.do("sub", b, a) if not endpoint else rec.do("add", rec.do("sub", b, a), rec.constant(1))
            value = rec.do("floor", rec.do("mul", width, rec.draw("uniform")))
            return rec.do("add", a, value)

        return self._made(size, (low, high), draw, "i")

    def multinomial(self, n, pvals, size=None):
        if size is not None:
            raise TraceError("state.rng.multinomial with size")
        return multinomial(self, n, pvals)

    def choice(self, a, size=None, replace=True, p=None, axis=0, shuffle=True):
        if isinstance(a, Traced) or isinstance(p, Traced) or not replace or np.ndim(a) > 1:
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
    if isinstance(weights, CellWeights):
        raise TraceError("a weight per cell")
    allowed = state._channel_mask(channels)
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


# ------------------------------------------------------------------------------------ the state

class _Lattice:
    """What a recorded rule may ask the model for: what stays the same during a run."""

    _ALLOWED = ("c", "velocitychannels", "restchannels", "geometry", "bc", "K", "dims", "n_species", "r_int", "capacity",
                "interaction")

    def __init__(self, lgca):
        self.__dict__.update({name: getattr(lgca, name) for name in self._ALLOWED if hasattr(lgca, name)})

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
        self._dtype = np.int8 if self._ve else np.int64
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
    def step(self):
        if self._step is not None:  # the number, for rules that need it as one: recorded again in every step
            self._engine.needs_step = True
            return self._step
        value = self.recorder.source("step", bounds=(0.0, 2.0 ** 53), whole=True)
        return Traced(self.recorder, value, "i", leads=False)

    @property
    def counts(self):
        view = self._counts.view()
        view.writeable = False
        return view

    @counts.setter
    def counts(self, value):
        before = self._counts
        LatticeState.counts.fset(self, value)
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
            table, coefficients, offsets = engine.gradient(name)
        else:
            values = self._lattice_values(values, scalar=True)
            table, coefficients, offsets = engine.gradient(None)
        parts = self._gathered(values.astype(float), table, coefficients)
        for part, offset in zip(parts, offsets):
            if offset is not None:  # a wall with a fixed value
                part[...] = part + Traced(rec, rec.per_node(offset), "f")
        return np.stack(parts, axis=-1)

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
        for row in weights:
            ids = [rec.neighbours(value, table, [float(w) for w in row]) for value in values.ids.ravel().tolist()]
            whole = all(w == int(w) for w in row)
            made.append(Traced(rec, np.array(ids, dtype=np.int64).reshape(values.ids.shape),
                               "i" if whole and values.kind != "f" else "f"))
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


# ----------------------------------------------------------------------------- NumPy for the rule

_ACTIVE = threading.local()
_LOCK = threading.RLock()


def _dims():
    recorder = getattr(_ACTIVE, "recorder", None)
    return None if recorder is None else recorder.dims


def _creator(name, number):
    """``np.zeros`` and its kin: arrays of the lattice are recorded, others are plain."""
    original = getattr(np, name)

    def function(shape, *args, **kwargs):
        dims = _dims()
        sizes = tuple(shape) if isinstance(shape, (tuple, list)) else (shape,)
        if dims is None or sizes[:len(dims)] != dims:
            return original(shape, *args, **kwargs)
        dtype = kwargs.get("dtype", args[0] if args else None)
        dtype = float if dtype is None else dtype
        rec = _ACTIVE.recorder
        return Traced(rec, np.full(sizes[len(dims):], rec.constant(number)), Traced(rec, 0, "f").astype(dtype).kind)

    return function


def _full(shape, fill_value, dtype=None, **kwargs):
    dims = _dims()
    sizes = tuple(shape) if isinstance(shape, (tuple, list)) else (shape,)
    if dims is None or not isinstance(fill_value, Traced) and sizes[:len(dims)] != dims:
        return np.full(shape, fill_value, dtype, **kwargs)
    if dtype is None:
        dtype = fill_value.dtype if isinstance(fill_value, Traced) else np.asarray(fill_value).dtype
    made = _creator("zeros", 0)(shape, dtype=dtype)
    made[...] = fill_value
    return made


def _as_array(name):
    original = getattr(np, name)

    def function(value, dtype=None, *args, **kwargs):
        if isinstance(value, Traced):
            made = value if dtype is None or np.dtype(dtype).kind == value.kind else value.astype(dtype)
            return made.copy() if name == "array" and kwargs.get("copy", True) and made is value else made
        if _dims() is not None and isinstance(value, (list, tuple)) and any(isinstance(v, Traced) for v in value):
            raise TraceError("a list of arrays as an array; use np.stack(..., axis=-1)")
        return original(value, *args, **kwargs) if dtype is None else original(value, dtype, *args, **kwargs)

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
             **{name: _as_array(name) for name in ("asarray", "array", "ascontiguousarray", "asanyarray", "asfortranarray")}}
_NUMPY = _RecordingNumPy()


def _asarray(value):
    return value if isinstance(value, Traced) else np.asarray(value)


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
        (operations._binomial, _channel_binomial), (operations.reorient, _reorient)):
    _STAND_INS[id(_original)] = _for_recording(_original, _replacement)
for _original in (lattice_state._check_room, lattice_state._check_representable):
    _STAND_INS[id(_original)] = _no_check(_original)
for _name, _replacement in _REPLACED.items():
    _STAND_INS[id(getattr(np, _name))] = _replacement
_STAND_INS[id(np)] = _NUMPY


def _namespaces(functions):
    """The namespaces of functions and, transitively, of the functions that these call by name."""
    found, waiting = {}, [f for f in functions]
    library = [module.__dict__ for name, module in list(sys.modules.items())
               if name.startswith("lgca.") and not name.startswith("lgca.fast") and "np" in module.__dict__]
    for space in library:
        found[id(space)] = space
    while waiting:
        function = waiting.pop()
        function = getattr(function, "__wrapped__", function)
        space = getattr(function, "__globals__", None)
        if space is None or id(space) in found or space.get("__name__", "").split(".")[0] in ("numpy", "scipy"):
            continue
        found[id(space)] = space
        waiting += [value for value in space.values() if isinstance(value, (types.FunctionType, functools._lru_cache_wrapper))]
    return list(found.values())


@contextlib.contextmanager
def recording(recorder, functions=()):
    """While this lasts, ``functions`` and the library compute with recorded arrays in this thread."""
    with _LOCK:
        changed = []
        for space in _namespaces(functions):
            for key, value in list(space.items()):
                stand_in = _STAND_INS.get(id(value))
                if stand_in is None and isinstance(value, functools._lru_cache_wrapper):
                    stand_in = value.__wrapped__  # nothing recorded may stay in a cache
                if stand_in is not None:
                    changed.append((space, key, value))
        try:
            _ACTIVE.recorder = recorder
            for space, key, value in changed:
                stand_in = _STAND_INS.get(id(value))
                space[key] = value.__wrapped__ if stand_in is None else stand_in
            yield
        finally:
            _ACTIVE.recorder = None
            for space, key, value in changed:
                space[key] = value

