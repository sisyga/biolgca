"""What rules made of blocks use besides the operations of :class:`~lgca.lattice_state.LatticeState`.

Plain functions of the lattice state, for rules written by hand as well::

    from lgca.blocks import hill, reorient

Probabilities broadcast as in the operations of the state: a number, or one value per node (``dims``), per
species (``dims + (n_species,)``) or per channel (``dims + (n_species, K)``).
"""

from __future__ import annotations

import functools

import numpy as np

from ..builtin_rules import _go_or_rest_cells, _pick, nematic_alignment
from ..lattice_state import _species_indices, occupied_binomial, random_occupancy
from ..pipeline import (
    BoltzmannReorientationOperator,
    ReorientationSpec,
    _softmax_last_axis,
)
from ..rules import CellWeights

__all__ = [
    "away_from_centre",
    "axis_scores",
    "centre_distance",
    "chance",
    "direction_match",
    "divide_and_die",
    "divide_in_pairs",
    "hill",
    "mean_trait",
    "move_cells",
    "neighbor_mean",
    "nematic_scores",
    "node_positions",
    "polar_order",
    "ramp",
    "ratio",
    "relative_positions",
    "reorient",
    "rest_or_move",
    "rotate",
    "switch_cells",
    "unit_vectors",
]


# ------------------------------------------------------------------ operations on cells

def divide_and_die(state, p_divide, p_die, channels="all") -> None:
    """Every cell divides with probability ``p_divide`` and dies with ``p_die``, both decided at once.

    As in the ``birth_death`` rule: daughters go to channels that were free before, so not to those of the
    cells that die, and do not die themselves in this step. A cell may divide and die in the same step: its
    daughter stays. For ``birth_death`` rules.
    """
    state._allow("divide and remove cells", "birth_death")
    p_die = state._probability(p_die, "p_die")
    if state.identity_based:
        cells = state.cells
        dying = np.flatnonzero(state.rng.random(len(cells)) < state._per_cell(p_die))
        state.divide_cells(p_divide, channels)
        cells.kill(dying)  # daughters stand behind the cells that were there, whose positions have not changed
        return
    dying = _binomial(state, p_die)
    state.divide_cells(p_divide, channels)
    state._counts = (state.counts - dying).astype(state._dtype)


def divide_in_pairs(state, which, channels="all"):
    """The selected cells of an identity-based model divide; the positions of the daughters and of their mothers.

    ``state.cells.divide`` for rules that also change the mothers, e.g. to share a trait between both::

        daughters, mothers = divide_in_pairs(state, dividing)
        half = cells["protein"][mothers] / 2
        cells.set_trait(daughters, "protein", half)
        cells.set_trait(mothers, "protein", half)

    With volume exclusion only cells that find a free channel divide; the others are not among the mothers.
    """
    cells = state.cells
    if state.volume_exclusion:
        allowed = state._channel_mask(channels)
        which = cells.pick(which, allowed.sum() - state.counts[..., 0, :][..., allowed].sum(axis=-1))
    mothers = np.flatnonzero(cells._mask(which))
    return cells.divide(which, channels), mothers


def reorient(state, weights, channels="all", species=None, where=None) -> None:
    """The cells of every node choose their channels anew, preferring those with a high weight.

    One decision of a :class:`~lgca.pipeline.ReorientationSpec`, with the same sampler: with volume
    exclusion the cells of a node move to the channel state ``s'`` with ``P(s') ∝ exp(Σ_i s'_i w_i)``;
    without it every cell moves to channel ``i`` with ``P(i) ∝ exp(w_i)``. A reorientation.

    Parameters
    ----------
    weights : array_like or CellWeights
        The score of a cell in every channel, an array that broadcasts to ``dims + (K,)``; or in
        identity-based models :class:`~lgca.rules.CellWeights` with values of shape ``(cells, K)``.
    channels : str or list of int
        The channels that take part: only cells in them move, and only among them.
    species : int or list of int, optional
        The species whose cells move. Default: all.
    where : array_like of bool, optional
        The nodes whose cells move, shape ``dims``. Default: all.
    """
    state._allow("move cells", "reorientation")
    allowed = state._channel_mask(channels)
    if where is not None and not isinstance(weights, CellWeights) and np.ndim(weights):
        weights = np.where(np.broadcast_to(where, state.dims)[..., None], weights, 0)  # others may be undefined
    moving = np.ones(state.dims + (state.n_species,), dtype=bool)
    if species is not None:
        moving[..., np.setdiff1d(np.arange(state.n_species), _species_indices(species, state.n_species))] = False
    if where is not None:
        moving &= np.broadcast_to(where, state.dims)[..., None]
    if isinstance(weights, CellWeights):
        _reorient_cells(state, weights, allowed, moving[..., 0])
        return
    weights = np.asarray(weights, dtype=float)
    if not np.all(np.isfinite(weights)):
        raise ValueError("the strength of a cue must be a finite number at every node")
    without_cues = weights.ndim == 0  # a random walk, which needs no table of states
    weights = np.broadcast_to(np.broadcast_to(weights, state.dims + (state.K,))[..., None, :], state.counts.shape)
    before = state.counts * moving[..., None]
    mask = None if allowed.all() else allowed
    sampler = _sampler()
    if state.volume_exclusion and without_cues:
        after = before.copy()
        after[..., allowed] = random_occupancy(state.rng, before[..., allowed].sum(axis=-1), int(allowed.sum()))
    elif state.volume_exclusion:
        after = sampler._sample_batches(state._lgca, weights, nodes=before.astype(bool), mask=mask, write=False)
    elif mask is None:
        after = sampler._sample_independent(state._lgca, before.sum(axis=-1), weights)
    else:
        after = before.copy()
        after[..., mask] = sampler._sample_independent(state._lgca, before[..., mask].sum(axis=-1),
                                                       weights[..., mask])
    after = after.astype(state._dtype)
    if state.identity_based:
        _place(state, after[..., 0, :], allowed, moving[..., 0])
    state._counts = np.where(moving[..., None], after, state.counts)


def move_cells(state, p, channels) -> None:
    """Every cell moves to a channel of the set ``channels`` at its node with probability ``p``.

    With volume exclusion a cell needs a channel that was free before; if more cells want to move than
    channels are free, chance decides, and the others stay. A reorientation.
    """
    state._allow("move cells", "reorientation")
    p = state._probability(p, "p")
    if state.identity_based:
        cells = state.cells
        cells.move(state.rng.random(len(cells)) < state._per_cell(p), channels)
        return
    counts, allowed = state.counts, state._channel_sets(channels)
    leaving = _binomial(state, p)
    if not state.volume_exclusion:
        state._counts = counts - leaving + state._spread(leaving.sum(axis=-1), allowed)
        return
    free = (counts == 0) & allowed
    number = np.minimum(leaving.sum(axis=-1), free.sum(axis=-1))
    state._counts = (counts - _pick(state.rng, leaving == 1, number) + _pick(state.rng, free, number)).astype(
        state._dtype)


def rest_or_move(state, p, where=None, per_cell=False) -> None:
    """Every cell rests with probability ``p`` and moves otherwise, as in the go-or-grow model.

    A moving cell goes to a random rest channel with probability ``p``, a resting cell to a random
    velocity channel with ``1 - p``; the others keep their channel. With volume exclusion a cell needs
    a channel that was free before. This is ``go_or_rest`` with ``when_full="reject"``. A reorientation.

    ``where`` selects the cells that decide (it broadcasts like ``p``); the others stay as they are.
    ``per_cell=True``: ``p`` and ``where`` have one value per cell of an identity-based model.
    """
    state._allow("move cells", "reorientation")
    if state.restchannels < 1:
        raise ValueError("cells need at least one rest channel to rest (StateSpec.restchannels)")
    if state.identity_based:
        cells = state.cells
        if not per_cell:
            p = state._per_cell(state._broadcastable(p, "p", True))
            where = None if where is None else state._per_cell(state._broadcastable(where, "where", True))
        if where is not None:
            p = np.where(where, p, 0)  # it need not be defined for cells that take no part
        p = np.clip(_checked_probability(np.broadcast_to(np.asarray(p, dtype=float), len(cells))), 0, 1)
        if where is not None:  # a cell that takes no part keeps its state: it rests if it rests now
            p = np.where(where, p, cells.in_channels("rest"))
        _go_or_rest_cells(state, p, "reject")
        return
    velocity = state.velocitychannels
    if where is not None:
        where = np.broadcast_to(state._broadcastable(where, "where", True), state.counts.shape)
        p = np.where(where, state._broadcastable(p, "p", True), 0)  # it need not be defined for the others
    p = np.broadcast_to(state._probability(p, "p"), state.counts.shape)
    resting = np.arange(state.K) >= velocity
    leaving = np.where(resting, 1 - p, p)
    if where is not None:
        leaving = leaving * where
    leaving = _binomial(state, leaving)
    new = state.counts.astype(np.int64)
    for source, target in ((~resting, resting), (resting, ~resting)):
        going = leaving * source
        number = going.sum(axis=-1)
        if state.volume_exclusion:
            free = (state.counts == 0) & target
            number = np.minimum(number, free.sum(axis=-1))
            new += _pick(state.rng, free, number) - _pick(state.rng, going == 1, number)
        else:
            new += state._spread(number, np.broadcast_to(target, (state.n_species, state.K))) - going
    state._counts = new.astype(state._dtype)


def switch_cells(state, p, to, channels="same") -> None:
    """Every cell of another species becomes a cell of species ``to`` with probability ``p``.

    :meth:`~lgca.lattice_state.LatticeState.switch_phenotype` for a probability that also depends on the
    channel of a cell, e.g. only resting cells; ``channels`` and what happens with volume exclusion are
    as there. A phenotype switch.
    """
    state._require_classical("switch_cells", "they have one species")
    state._allow("switch species", "phenotype_switch")
    counts, rng = state.counts, state.rng
    others = (np.arange(state.n_species) != to)[:, None]
    switching = _binomial(state, state._probability(p, "p") * others)
    same = isinstance(channels, str) and channels == "same"
    added = np.zeros(state.dims + (state.K,), dtype=np.int64)
    if not state.volume_exclusion:
        if same:
            added += switching.sum(axis=-2)
        else:
            number = switching.sum(axis=(-2, -1))[..., None] * (np.arange(state.n_species) == to)
            added += state._spread(number, state._channel_sets(channels))[..., to, :]
    elif same:  # one winner per channel, if the channel is free for the new species
        free = counts[..., to, :] == 0
        wanted = np.swapaxes(switching == 1, -1, -2)
        winners = _pick(rng, wanted, np.minimum(wanted.sum(axis=-1), free))
        switching, added = np.swapaxes(winners, -1, -2), winners.sum(axis=-1)
    else:  # the cells aim at distinct channels of the set and succeed where the channel was free
        options = np.flatnonzero(state._channel_mask(channels))
        aiming = np.minimum(switching.sum(axis=(-2, -1)), len(options))
        added[..., options] = random_occupancy(rng, aiming, len(options))
        added *= counts[..., to, :] == 0
        flat = (switching == 1).reshape(state.dims + (-1,))
        switching = _pick(rng, flat, added.sum(axis=-1)).reshape(counts.shape)
    new = counts - switching
    new[..., to, :] += added.astype(new.dtype)
    state._counts = new.astype(state._dtype)


def chance(state, p, size=None) -> np.ndarray:
    """A random choice of cells of an identity-based model: each is chosen with its probability ``p``.

    ``state.rng.random(size) < p``, for all cells (``size`` defaults to their number); probabilities
    outside 0 to 1 count as 0 or 1, and values that are not numbers raise.
    """
    size = len(state.cells) if size is None else size
    return state.rng.random(size) < _checked_probability(p)


# ------------------------------------------------------------------ numbers

def ratio(a, b):
    """``a / b``, and 0 where ``b`` is 0, e.g. for a mean over the cells of a node that may be empty."""
    a, b = np.broadcast_arrays(np.asarray(a, dtype=float), np.asarray(b, dtype=float))
    result = np.divide(a, b, out=np.zeros(a.shape), where=b != 0)
    return float(result) if result.ndim == 0 else result


def hill(x, half, n=1.0):
    """Saturating response ``x^n / (half^n + x^n)``: 0 at ``x = 0``, one half at ``x = half``, up to 1.

    With negative ``n`` it falls from 1 to 0. Negative ``x`` count as 0; ``half`` must be positive.
    """
    if np.any(np.asarray(half) <= 0):
        raise ValueError("'half at' of a saturation must be above 0")
    with np.errstate(divide="ignore"):
        exponent = np.log(np.maximum(x, 0)) - np.log(half)
    exponent = np.where(np.equal(n, 0), 0.0, np.multiply(n, np.where(np.equal(n, 0), 0.0, exponent)))
    result = np.exp(-np.logaddexp(0.0, -exponent))
    return float(result) if np.ndim(result) == 0 else result


def ramp(x, low, high):
    """0 for ``x`` up to ``low``, 1 from ``high`` on, a straight line in between (a step if they are equal)."""
    x, low, high = (np.asarray(value, dtype=float) for value in (x, low, high))
    step = np.asarray(x >= low, dtype=float)
    result = np.where(low == high, step, np.clip(ratio(x - low, high - low), 0, 1))
    return float(result) if result.ndim == 0 else result


def neighbor_mean(state, values, include_center=False) -> np.ndarray:
    """Mean of ``values`` over the neighbours of every node, and the node itself with ``include_center=True``.

    ``values`` has shape ``dims`` or ``dims + (...)``. At a wall the mean is over the neighbours that exist,
    so that a node at the edge of a full lattice does not look as if it had empty neighbours.
    """
    values = np.asarray(values, dtype=float)
    total, nodes = state.neighbor_sum(values), state.neighbor_sum(np.ones(state.dims))
    if include_center:
        total, nodes = total + values, nodes + 1
    return ratio(total, nodes.reshape(nodes.shape + (1,) * (values.ndim - nodes.ndim)))


def polar_order(state, where="here") -> np.ndarray:
    """How much the cells move the same way, shape ``dims``: 1 if all do, 0 if they rest or cancel out.

    The length of the mean direction of the cells; every step counts with length 1, also the diagonal ones
    of the Moore lattice. ``where`` is ``"here"``, ``"neighbours"`` or ``"both"``. Of one species only:
    ``polar_order(state.sensing(species))``.
    """
    moving = state.counts[..., :state.velocitychannels].sum(axis=-2)
    direction, number = moving @ unit_vectors(state.c.T), state.density
    if where != "here":
        around, others = state.neighbor_sum(direction), state.neighbor_sum(number)
        direction, number = (around, others) if where == "neighbours" else (direction + around, number + others)
    return ratio(np.linalg.norm(direction, axis=-1), number)


def mean_trait(state, name, where="here") -> np.ndarray:
    """Mean of a cell trait over the cells of every node (0 where there are none), shape ``dims``.

    ``where`` is ``"here"``, ``"neighbours"`` or ``"both"`` (the node and its neighbours).
    """
    cells = state.cells
    total = np.bincount(cells.index, weights=np.asarray(cells[name], dtype=float),
                        minlength=int(np.prod(state.dims))).reshape(state.dims)
    number = state.density
    if where != "here":
        around, others = state.neighbor_sum(total), state.neighbor_sum(number)
        total, number = (around, others) if where == "neighbours" else (total + around, number + others)
    return ratio(total, number)


# ------------------------------------------------------------------ places and directions

def node_positions(state) -> np.ndarray:
    """Position of every node, shape ``dims + (d,)``: neighbouring nodes are 1 apart (x, y and z axes)."""
    return _positions(state.geometry, state.dims)


def relative_positions(state) -> np.ndarray:
    """Position of every node as a fraction of the lattice, from 0 to 1 along every axis."""
    positions = node_positions(state)
    axes = tuple(range(len(state.dims)))
    low, high = positions.min(axis=axes), positions.max(axis=axes)
    return ratio(positions - low, high - low)


def centre_distance(state) -> np.ndarray:
    """Distance of every node from the centre of the lattice, shape ``dims``."""
    return np.linalg.norm(_from_centre(state), axis=-1)


def away_from_centre(state) -> np.ndarray:
    """Unit vectors that point away from the centre of the lattice, shape ``dims + (d,)``."""
    return unit_vectors(_from_centre(state))


def unit_vectors(vectors) -> np.ndarray:
    """``vectors`` (components on the last axis) with length 1; zero vectors stay zero."""
    vectors = np.asarray(vectors, dtype=float)
    length = np.linalg.norm(vectors, axis=-1, keepdims=True)
    # rounding of sums that cancel must not become a direction
    return np.divide(vectors, length, out=np.zeros_like(vectors), where=length > 1e-12)


def rotate(vectors, degrees) -> np.ndarray:
    """``vectors`` of a two-dimensional lattice turned counter-clockwise by ``degrees``."""
    vectors = np.asarray(vectors, dtype=float)
    if vectors.shape[-1] != 2:
        raise ValueError("directions can be turned by an angle only on two-dimensional lattices")
    angle = np.deg2rad(degrees)
    x, y = vectors[..., 0], vectors[..., 1]
    return np.stack([np.cos(angle) * x - np.sin(angle) * y, np.sin(angle) * x + np.cos(angle) * y], axis=-1)


def direction_match(state, vectors) -> np.ndarray:
    """Cosine of the angle between every channel's direction and a vector per node: 1 along it, -1 against it.

    0 for rest channels and zero vectors. Shape ``dims + (n_species, K)``, as ``state.counts``.
    """
    match = np.zeros(state.dims + (1, state.K))
    match[..., 0, :state.velocitychannels] = unit_vectors(vectors) @ unit_vectors(state.c.T).T
    return np.broadcast_to(match, state.counts.shape)


def axis_scores(state, vectors) -> np.ndarray:
    """Score of every velocity channel for moving along the axis of a vector, in either direction.

    ``(n · c_i)² - |c_i|² / d`` with the unit vector ``n``, as in ``contact_guidance``: above 0 along the
    axis, below it across, 0 for zero vectors.
    """
    axis, c = unit_vectors(vectors), state.c
    return (axis @ c) ** 2 - (axis ** 2).sum(-1)[..., None] * (c ** 2).sum(0) / c.shape[0]


def nematic_scores(state, species=None) -> np.ndarray:
    """Score of every velocity channel for lining up with the neighbouring cells, as in ``nematic_alignment``."""
    return nematic_alignment.function(state if species is None else state.sensing(species))


# ------------------------------------------------------------------ helpers

@functools.lru_cache(maxsize=1)
def _sampler():
    """The Boltzmann sampler of the library; its state (terms, parameters) is not used."""
    return BoltzmannReorientationOperator(ReorientationSpec())


def _reorient_cells(state, weights, allowed, moving_nodes):
    """:func:`reorient` with a weight per cell: exact without volume exclusion, a Metropolis chain with it."""
    cells = state.cells
    if not np.array_equal(weights.labels, cells.label):
        raise ValueError("CellWeights must have one row per cell, in the order of state.cells")
    if not np.all(np.isfinite(weights.values)):
        raise ValueError("the strength of a cue must be a finite number for every cell")
    channels = np.flatnonzero(allowed)
    moving = allowed[cells.channel] & moving_nodes.reshape(-1)[cells.index]
    scores = np.broadcast_to(weights.values, (len(cells), state.K))[moving][:, channels]
    if state.volume_exclusion:
        new = _sampler()._metropolis(cells.index[moving], scores, len(channels), state.rng)
    else:
        cumulative = np.cumsum(_softmax_last_axis(scores), axis=-1)
        draws = state.rng.random(len(scores)) * cumulative[:, -1]
        new = np.minimum((cumulative <= draws[:, None]).sum(axis=-1), len(channels) - 1)
    channel = cells.channel.copy()
    channel[moving] = channels[new]
    cells._set(channel=channel)
    cells._state._cells_changed()


def _place(state, counts, allowed, moving_nodes):
    """Put the cells that chose together on the new cell numbers ``counts``, in random order; others stay."""
    cells = state.cells
    slots = np.repeat(np.arange(counts.size), (counts * allowed).ravel().astype(np.intp, copy=False))
    moving = np.flatnonzero(allowed[cells.channel] & moving_nodes.reshape(-1)[cells.index])
    if state.volume_exclusion:  # the draws of a ReorientationSpec, so that a rule of cues repeats its runs
        keys = state.rng.random((counts.size // state.K, state.K))[cells.index[moving], cells.channel[moving]]
    else:
        keys = state.rng.random(len(moving))
    order = np.argsort(cells.index[moving] + keys)  # by node, random within
    channel = cells.channel.copy()
    channel[moving[order]] = slots % state.K
    cells._set(channel=channel)


def _binomial(state, p):
    """Cells per channel for which an event of probability ``p`` happens."""
    if state.volume_exclusion:
        return state.counts * (state.rng.random(state.counts.shape) < p)
    return occupied_binomial(state.rng, state.counts, p)


def _checked_probability(p):
    p = np.asarray(p, dtype=float)
    if np.any(np.isnan(p)):
        raise ValueError("a probability is not a number, e.g. after the logarithm or the root of a negative number")
    return p


@functools.lru_cache(maxsize=16)
def _positions(geometry, dims):
    grid = [axis.astype(float) for axis in np.meshgrid(*map(np.arange, dims), indexing="ij")]
    if geometry == "hex":  # every other row is shifted by half a node
        x, y = grid
        grid = [x + 0.5 * (y % 2 == 0), y * np.sqrt(3) / 2]
    positions = np.stack(grid, axis=-1)
    positions.flags.writeable = False
    return positions


def _from_centre(state):
    positions = node_positions(state)
    axes = tuple(range(len(state.dims)))
    return positions - (positions.min(axis=axes) + positions.max(axis=axes)) / 2
