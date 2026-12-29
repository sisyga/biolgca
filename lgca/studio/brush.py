"""Changes that the user makes to a running model by hand: cells and field values painted on the lattice."""

from __future__ import annotations

import math

import numpy as np

from ..cells import TraitArray, trait_array
from ..lattice_state import LatticeState


def paint(model, tool: str, nodes, *, species=0, channels="all", amount=None, field=None, value=None,
          values=None, fresh=False, over=None, direction=None, trait=None) -> int:
    """Change the cells or a field of a compiled model at ``nodes`` (flat indices in C order).

    ``"add"`` puts ``amount`` cells (default 1) on every node, as far as volume exclusion leaves room;
    ``"erase"`` removes the cells of a species (None: all) in ``channels``, at most ``amount`` per node if it
    is given; ``"set"`` leaves ``amount`` cells of ``species`` on every node (0.2: one cell on a fifth of them) and
    takes the cells of ``over`` (None: of all species) away; with a ``direction`` these cells are new ones whose
    net flux points there; ``"fill"`` and ``"clear"`` change single channels: entry i of ``channels`` (indices)
    belongs to entry i of ``nodes``; ``"trait"`` gives the cells of the nodes the ``value`` of ``trait``;
    ``"field"`` sets a field to ``value`` (a vector for a vector field), or to ``values``, one for every
    entry of ``nodes`` (a soft brush). ``fresh``, True or a seed, draws the channels with random numbers from outside
    the model, whose own ones stay as they are. Returns the number of cells added or removed, or of nodes set.
    """
    lgca = model.lgca
    size = math.prod(int(n) for n in lgca.dims)
    given = np.asarray(nodes, dtype=np.int64).ravel()
    if tool in ("fill", "clear"):
        channels = _pairs(model, given, channels)
    nodes, first = np.unique(given, return_index=True)
    if values is not None:
        if len(values) != len(given):
            raise ValueError(f"{len(values)} values are given for {len(given)} nodes")
        value = np.asarray(values, dtype=float)[first]
    if len(nodes) and not (nodes[0] >= 0 and nodes[-1] < size):
        raise ValueError(f"the lattice has the nodes 0 to {size - 1}")
    if not len(nodes):
        return 0
    own = lgca.rng
    if fresh is not False:
        lgca.rng = np.random.default_rng(None if fresh is True else fresh)
    try:
        changed = _paint(model, tool, nodes, species, channels, amount, field, value, each=values is not None,
                         over=over, direction=direction, trait=trait)
    finally:
        lgca.rng = own
    lgca.apply_boundaries()  # as at the end of a step
    lgca.update_dynamic_fields()
    return changed


def _paint(model, tool, nodes, species, channels, amount, field, value, each, over, direction, trait) -> int:
    state = LatticeState(model.lgca)
    for which in (species, over):
        if which is not None and not 0 <= int(which) < state.n_species:
            raise ValueError(f"the model has {state.n_species} type{'s' if state.n_species > 1 else ''} of cells; "
                             f"there is no type {int(which) + 1}")
    if tool == "field":
        changed = _set_field(state, model.spec.state.fields, nodes, field, value, each)
    elif tool == "add":
        amount = 1 if amount is None else int(amount)
        if not 1 <= amount <= 10_000:
            raise ValueError("add between 1 and 10000 cells per node")
        changed = _add(model, state, nodes, int(species or 0), channels, amount)
    elif tool == "erase":
        changed = _erase(state, nodes, species, channels, amount)
    elif tool == "set":
        changed = _set_number(model, state, nodes, int(species or 0), over, 1.0 if amount is None else float(amount),
                              direction)
    elif tool in ("fill", "clear"):
        changed = _set_channels(model, state, *channels, species, tool == "fill")
    elif tool == "trait":
        changed = _set_trait(state, nodes, trait, value)
    else:
        raise ValueError(f"unknown brush {tool!r}: use 'add', 'erase', 'set', 'fill', 'clear', 'trait' or 'field'")
    state.commit()
    return changed


def _set_field(state, fields, nodes, name, value, each=False) -> int:
    if name not in fields:
        raise ValueError(f"the model has no field {name!r} to paint" if name else "choose the field to paint")
    values = np.array(state.field(name), dtype=float)
    given = np.asarray(value, dtype=float)
    flat = values.reshape((-1,) + values.shape[len(state.dims):])
    one = given.shape[1:] if each else given.shape
    if one not in ((), flat.shape[1:]) or (flat.ndim > 1 and one == ()):
        raise ValueError(f"the field {name!r} needs {'a vector with ' + str(flat.shape[1]) + ' numbers' if flat.ndim > 1 else 'one number'} "
                         "per node")
    if not np.all(np.isfinite(given)):
        raise ValueError("a field needs finite values")
    flat[nodes] = given
    state.set_field(name, values)
    return len(nodes)


def _add(model, state, nodes, species, channels, amount) -> int:
    """New cells in free channels; ``amount``: per node, one number or one for each."""
    if state.identity_based:
        return _add_individuals(model, state, nodes, channels, amount)
    number = np.zeros((math.prod(state.dims), state.n_species), dtype=np.int64)
    number[nodes, species] = amount
    return int(state.add_cells(number.reshape(state.dims + (state.n_species,)), channels=channels).sum())


def _add_individuals(model, state, nodes, channels, amount) -> int:
    rng, amount = state.rng, np.broadcast_to(np.asarray(amount, dtype=np.intp), len(nodes))
    allowed = np.flatnonzero(state._channel_mask(channels))
    if state.volume_exclusion:
        free = state.counts[..., 0, :].reshape(-1, state.K)[nodes][:, allowed] == 0
        keys = np.where(free, rng.random(free.shape), np.inf)  # the free channels of a node in random order
        order = np.argsort(keys, axis=1)
        chosen = np.isfinite(np.take_along_axis(keys, order, axis=1)) & (np.arange(len(allowed)) < amount[:, None])
        row, column = np.nonzero(chosen)
        return _new_individuals(model, state, nodes[row], allowed[order[row, column]])
    index = np.repeat(nodes, amount)
    return _new_individuals(model, state, index, allowed[rng.integers(0, len(allowed), len(index))])


def _new_individuals(model, state, index, channel) -> int:
    """New cells with labels of their own; :meth:`LatticeState.add_cells` refuses, as it knows no traits."""
    if not len(index):
        return 0
    lgca, cells, rng = model.lgca, state.cells, state.rng
    first = int(lgca.maxlabel) + 1
    labels = np.arange(first, first + len(index), dtype=np.int64)
    traits = {name: trait_array(lgca, name) for name in list(lgca.props)}  # every trait before any grows
    values = {name: _typical(model, trait, name, cells.label, len(labels), rng) for name, trait in traits.items()}
    for name, trait in traits.items():
        if len(trait) < first:  # labels without a cell, which nobody reads
            trait.extend(np.full(first - len(trait), values[name][0], dtype=values[name].dtype))
        trait.extend(values[name])
    lgca.maxlabel = int(labels[-1])
    cells._set(label=np.concatenate([cells.label, labels]), index=np.concatenate([cells.index, index]),
               channel=np.concatenate([cells.channel, channel]))
    state._cells_changed()
    return len(labels)


def _set_number(model, state, nodes, species, over, amount, direction) -> int:
    """``amount`` cells of ``species`` on every node, in place of those that the picture shows there (``over``)."""
    if not 0 <= amount <= 10_000:
        raise ValueError("a node takes between 0 and 10000 cells")
    wanted = np.floor(amount + state.rng.random(len(nodes))).astype(np.int64)  # 0.2: one cell on a fifth of the nodes
    if direction is not None:
        channels = _heading(model.lgca, state, wanted, direction)  # first: a wrong direction changes nothing
        gone = _erase(state, nodes, over, "all", None)
        return gone + _put(model, state, nodes, species, channels)
    gone = 0
    if over is None:
        for other in range(state.n_species):
            gone += _erase(state, nodes, other, "all", None) if other != species else 0
    there = np.array(state.counts, dtype=np.int64).reshape(-1, state.n_species, state.K)[nodes, species].sum(axis=1)
    gone += _erase(state, nodes, species, "all", np.maximum(there - wanted, 0))
    return gone + _add(model, state, nodes, species, "all", np.maximum(wanted - there, 0))


def _heading(lgca, state, wanted, direction) -> np.ndarray:
    """Cells per channel, shape ``(len(wanted), K)``: ``wanted`` cells whose net flux points in ``direction``.

    With volume exclusion the channels are those whose velocities add up to the largest flux along ``direction``
    with little across it; cells that find no such channel rest. Without it a cell takes one of the two channels
    on either side, so that the mean flux has the direction.
    """
    way = np.asarray(direction, dtype=float).ravel()
    velocities = np.asarray(lgca.c, dtype=float).reshape(-1, state.velocitychannels).T
    if way.shape != (velocities.shape[1],) or not np.all(np.isfinite(way)) or not np.any(way):
        raise ValueError(f"the direction needs {velocities.shape[1]} numbers, not all zero")
    way = way / np.linalg.norm(way)
    result = np.zeros((len(wanted), state.K), dtype=np.int64)
    near = np.argsort(-velocities @ way, kind="stable")[:8]  # all channels in the plane, the nearest ones in 3D
    if not state.volume_exclusion:
        share = _shares(velocities[near] @ way, velocities[near], way)
        result[:, near] = state.rng.multinomial(wanted, share)
        return result
    subsets = (np.arange(2 ** len(near))[:, None] >> np.arange(len(near))) & 1
    flux = subsets @ velocities[near]
    along = flux @ way
    score = along - 2 * np.linalg.norm(flux - along[:, None] * way, axis=1)
    size, rest = subsets.sum(axis=1), state.K - state.velocitychannels
    for number in np.unique(wanted):
        rows = np.flatnonzero(wanted == number)
        moving = np.where((size <= number) & (size >= min(number, state.K) - rest), score, -np.inf)
        if not np.isfinite(moving.max()):  # more cells than channels on this side: the node fills up from the front
            result[np.ix_(rows, np.argsort(-velocities @ way, kind="stable")[:max(number - rest, 0)])] = 1
        else:
            best = np.flatnonzero(moving > moving.max() - 1e-9)  # as good as each other: either of them
            result[np.ix_(rows, near)] = subsets[best[state.rng.integers(0, len(best), len(rows))]]
        resting = np.minimum(number - result[rows].sum(axis=1), rest)
        result[rows, state.velocitychannels:] = np.arange(rest) < resting[:, None]
    return result


def _shares(along, velocities, way) -> np.ndarray:
    """Probabilities of the channels ``velocities`` (nearest first): the two next to ``way`` whose mean has its direction."""
    share = np.zeros(len(along))
    across = velocities - along[:, None] * way
    share[0] = 1.0
    for other in range(1, len(along)):
        opposite = across[0] @ across[other]
        if opposite < -1e-12 and along[other] > 1e-9:  # on the other side of the direction
            a, b = np.linalg.norm(across[other]), np.linalg.norm(across[0])
            share[0], share[other] = a / (a + b), b / (a + b)
            break
    return share


def _put(model, state, nodes, species, number) -> int:
    """Add ``number`` cells, shape ``(len(nodes), K)``, to these channels."""
    if state.identity_based:
        row, channel = np.nonzero(number)
        times = number[row, channel].astype(np.intp)
        return _new_individuals(model, state, np.repeat(nodes[row], times), np.repeat(channel, times))
    counts = np.array(state.counts, dtype=np.int64)
    counts.reshape(-1, state.n_species, state.K)[nodes, species] += number
    state.counts = counts
    return int(number.sum())


def _pairs(model, nodes, channels) -> tuple[np.ndarray, np.ndarray]:
    """Nodes and channels without repeated pairs, checked."""
    K, size = int(model.lgca.K), math.prod(int(n) for n in model.lgca.dims)
    channels = np.asarray(channels if not isinstance(channels, str) else [], dtype=np.int64).ravel()
    if len(channels) != len(nodes):
        raise ValueError(f"{len(channels)} channels are given for {len(nodes)} nodes")
    if len(nodes) and not (nodes.min() >= 0 and nodes.max() < size and channels.min() >= 0 and channels.max() < K):
        raise ValueError(f"the lattice has the nodes 0 to {size - 1} with the channels 0 to {K - 1}")
    pairs = np.unique(nodes * K + channels)
    return pairs // K, pairs % K


def _set_channels(model, state, nodes, channels, species, fill) -> int:
    """Put a cell of ``species`` into every channel, or take the cells there away (``species`` None: all types)."""
    if fill:
        where, row = np.unique(nodes, return_inverse=True)
        number = np.zeros((len(where), state.K), dtype=np.int64)
        number[row, channels] = 1
        if state.volume_exclusion:  # a channel holds one cell of a type
            number[state.counts.reshape(-1, state.n_species, state.K)[where, int(species or 0)] > 0] = 0
        return _put(model, state, where, int(species or 0), number)
    if state.identity_based:
        cells, chosen = state.cells, np.zeros(math.prod(state.dims) * state.K, dtype=bool)
        chosen[nodes * state.K + channels] = True
        return cells.kill(chosen[cells.index * state.K + cells.channel])
    counts = np.array(state.counts, dtype=np.int64)
    flat, which = counts.reshape(-1, state.n_species, state.K), slice(None) if species is None else int(species)
    gone = int(flat[nodes, which, channels].sum())
    flat[nodes, which, channels] = 0
    state.counts = counts
    return gone


def _set_trait(state, nodes, name, value) -> int:
    if not state.identity_based or name not in state.cells.traits:
        raise ValueError(f"the cells have no trait {name!r}")
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("a trait needs a finite number")
    chosen = np.zeros(math.prod(state.dims), dtype=bool)
    chosen[nodes] = True
    cells = state.cells
    chosen = chosen[cells.index]
    cells.set_trait(chosen, name, value)
    return int(chosen.sum())


def _typical(model, trait: TraitArray, name, alive, number, rng) -> np.ndarray:
    """The trait ``name`` of ``number`` cells painted by the user.

    The value that all cells started with, if the model gives one; else the mean of the living cells, or,
    where a mean means nothing (whole numbers such as a phenotype or a family), the value of one of them.
    """
    given = model.spec.state.traits.get(name)
    if given is not None and np.ndim(given) == 0:
        return np.full(number, given)
    if name == "family":  # the oldest family: a painted cell descends from no living one
        return np.ones(number, dtype=np.int64)
    pool = trait.values[alive] if len(alive) else np.asarray(given if given is not None else trait.values)
    if not len(pool):
        raise ValueError(f"the trait {name!r} of new cells is unknown, as the model started without cells; give it "
                         "a value under Traits in Setup")
    if pool.dtype.kind == "f":
        return np.full(number, pool.mean())
    return pool[rng.integers(0, len(pool), number)]


def _erase(state, nodes, species, channels, amount) -> int:
    chosen = np.zeros(math.prod(state.dims), dtype=bool)
    chosen[nodes] = True
    allowed = state._channel_mask(channels)
    if state.identity_based:
        cells = state.cells
        doomed = chosen[cells.index] & allowed[cells.channel]
        if amount is not None:
            most = np.zeros(math.prod(state.dims), dtype=np.int64)
            most[nodes] = amount
            doomed = cells.pick(doomed, most.reshape(state.dims))
        return cells.kill(doomed)
    counts = np.array(state.counts, dtype=np.int64)
    flat = counts.reshape(len(chosen), state.n_species, state.K)
    selected = np.zeros((state.n_species, state.K), dtype=bool)
    selected[slice(None) if species is None else int(species)] = allowed
    there = np.where(selected, flat[nodes], 0)
    if amount is not None:
        shape, most = there.shape, np.broadcast_to(amount, len(nodes))
        there = there.reshape(len(nodes), -1)
        # without replacement: every cell of the node is as likely to go
        for row in np.flatnonzero(there.any(axis=1)):
            there[row] = state.rng.multivariate_hypergeometric(there[row], min(int(most[row]), int(there[row].sum())))
        there = there.reshape(shape)
    flat[nodes] -= there
    state.counts = counts
    return int(there.sum())
