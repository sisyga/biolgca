"""Changes that the user makes to a running model by hand: cells and field values painted on the lattice."""

from __future__ import annotations

import math

import numpy as np

from ..cells import TraitArray, trait_array
from ..lattice_state import LatticeState


def paint(model, tool: str, nodes, *, species=0, channels="all", amount=None, field=None, value=None,
          values=None, fresh=False) -> int:
    """Change the cells or a field of a compiled model at ``nodes`` (flat indices in C order).

    ``"add"`` puts ``amount`` cells (default 1) on every node, as far as volume exclusion leaves room;
    ``"erase"`` removes the cells of a species (None: all) in ``channels``, at most ``amount`` per node if it
    is given; ``"field"`` sets a field to ``value`` (a vector for a vector field), or to ``values``, one for every
    entry of ``nodes`` (a soft brush). ``fresh`` draws the channels with random numbers from outside the model,
    whose own ones stay as they are. Returns the number of cells added or removed, or of nodes set.
    """
    lgca = model.lgca
    size = math.prod(int(n) for n in lgca.dims)
    given = np.asarray(nodes, dtype=np.int64).ravel()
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
    if fresh:
        lgca.rng = np.random.default_rng()
    try:
        changed = _paint(model, tool, nodes, species, channels, amount, field, value, each=values is not None)
    finally:
        lgca.rng = own
    lgca.apply_boundaries()  # as at the end of a step
    lgca.update_dynamic_fields()
    return changed


def _paint(model, tool, nodes, species, channels, amount, field, value, each) -> int:
    state = LatticeState(model.lgca)
    if species is not None and not 0 <= int(species) < state.n_species:
        raise ValueError(f"the model has {state.n_species} type{'s' if state.n_species > 1 else ''} of cells; "
                         f"there is no type {int(species) + 1}")
    if tool == "field":
        changed = _set_field(state, model.spec.state.fields, nodes, field, value, each)
    elif tool == "add":
        amount = 1 if amount is None else int(amount)
        if not 1 <= amount <= 10_000:
            raise ValueError("add between 1 and 10000 cells per node")
        changed = _add(model, state, nodes, int(species or 0), channels, amount)
    elif tool == "erase":
        changed = _erase(state, nodes, species, channels, amount)
    else:
        raise ValueError(f"unknown brush {tool!r}: use 'add', 'erase' or 'field'")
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
    if state.identity_based:
        return _add_individuals(model, state, nodes, channels, amount)
    number = np.zeros((math.prod(state.dims), state.n_species), dtype=np.int64)
    number[nodes, species] = amount
    return int(state.add_cells(number.reshape(state.dims + (state.n_species,)), channels=channels).sum())


def _add_individuals(model, state, nodes, channels, amount) -> int:
    """New cells with labels of their own; :meth:`LatticeState.add_cells` refuses, as it knows no traits."""
    lgca, cells, rng = model.lgca, state.cells, state.rng
    allowed = np.flatnonzero(state._channel_mask(channels))
    if state.volume_exclusion:
        free = state.counts[..., 0, :].reshape(-1, state.K)[nodes][:, allowed] == 0
        keys = np.where(free, rng.random(free.shape), np.inf)  # the free channels of a node in random order
        order = np.argsort(keys, axis=1)[:, :amount]
        row, column = np.nonzero(np.isfinite(np.take_along_axis(keys, order, axis=1)))
        index, channel = nodes[row], allowed[order[row, column]]
    else:
        index = np.repeat(nodes, amount)
        channel = allowed[rng.integers(0, len(allowed), len(index))]
    if not len(index):
        return 0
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
            doomed = cells.pick(doomed, int(amount))
        return cells.kill(doomed)
    counts = np.array(state.counts, dtype=np.int64)
    flat = counts.reshape(len(chosen), state.n_species, state.K)
    selected = np.zeros((state.n_species, state.K), dtype=bool)
    selected[slice(None) if species is None else int(species)] = allowed
    there = np.where(selected, flat[nodes], 0)
    if amount is not None and int(amount) >= 0:
        shape = there.shape
        there = there.reshape(len(nodes), -1)
        # without replacement: every cell of the node is as likely to go
        there = np.array([state.rng.multivariate_hypergeometric(row, min(int(amount), int(row.sum()))) for row in there]
                         ).reshape(shape)
    flat[nodes] -= there
    state.counts = counts
    return int(there.sum())
