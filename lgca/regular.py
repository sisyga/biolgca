"""Small lattices that stand for a large one.

:class:`Regular` tells what a lattice looks like around every node, and :func:`piece` cuts a part out of one to try rules on.

The transport and the neighbours of a lattice are those of its own code (``propagation``, ``apply_boundaries``,
``channel_weight``), which is asked by letting it move numbers. On a large lattice that takes much more memory than its
cells. But all nodes away from the edges are alike, at most every other row is shifted. So a lattice of a few nodes per
axis with the same edges tells everything.
"""

from __future__ import annotations

import copy
import types

import numpy as np

from .cells import only_traits_of

__all__ = ["LARGE", "Regular", "outline", "piece"]

LARGE = 250_000  # nodes; rules are tried on a piece of larger lattices
_OWN = {"props", "family_props", "rng", "_store", "_store_read", "_slot_maps", "_compiled_model", "coord_pairs", "nonborder", "xcoords", "ycoords",
        "zcoords"}
_PIECE = {1: 1000, 2: 64, 3: 20}  # nodes along every axis


class Regular:
    """A small ``lattice`` that stands for ``lgca``. Nodes are numbered as in the core, those along the first axis next to
    each other. A lattice that is small itself stands for itself."""

    def __init__(self, lgca, whole=False):
        edge = int(lgca.r_int) + 2  # nodes that may have their neighbours beyond the edge, and some more
        self.dims = tuple(int(size) for size in lgca.dims)
        self.small = tuple(size if whole or size <= 2 * edge + 3 else 2 * edge + 2 + size % 2 for size in self.dims)
        self.nodes, self.few = int(np.prod(self.dims)), int(np.prod(self.small))
        self.interior = tuple(slice(lgca.r_int, lgca.r_int + size) for size in self.small)
        self.at = []  # along every axis, the small coordinate of every node
        for size, few in zip(self.dims, self.small):
            x = np.arange(size)
            self.at.append(x if size == few else np.where(x < edge, x, np.where(x >= size - edge, x - size + few, edge + (x - edge) % 2)))
        self.lattice = lgca if self.small == self.dims else _resized(lgca, self.small)

    def number(self) -> np.ndarray:
        """The small node that stands for every node."""
        total, stride = np.zeros((1,) * len(self.dims), dtype=np.int32), 1
        for axis, (at, few) in enumerate(zip(self.at, self.small)):
            total = total + (at * stride).astype(np.int32).reshape([-1 if own == axis else 1 for own in range(len(self.dims))])
            stride *= few
        return total.ravel(order="F")

    def distance(self, to, source) -> np.ndarray:
        """How much larger the number of the node ``source`` is than that of ``to``, both small, on the lattice itself."""
        total, stride = np.zeros(np.shape(to), dtype=np.int64), 1
        for own, there, few, size in zip(np.unravel_index(to, self.small, order="F"), np.unravel_index(source, self.small, order="F"),
                                         self.small, self.dims):
            step = there.astype(np.int64) - own
            total += (step + np.where(2 * np.abs(step) > few, np.sign(step) * (size - few), 0)) * stride  # around the lattice
            stride *= size
        return total

    def spread(self, values) -> np.ndarray:
        """Values of the small nodes, shape ``small + ...``, for all nodes."""
        return values if self.small == self.dims else values[np.ix_(*self.at)]


def bound_copy(lgca):
    """A shallow copy of a lattice whose own methods, e.g. ``apply_boundaries``, work on the copy."""
    probe = copy.copy(lgca)
    for name, value in list(vars(probe).items()):
        if isinstance(value, types.MethodType) and value.__self__ is lgca:
            setattr(probe, name, value.__func__.__get__(probe))
    return probe


def outline(lgca):
    """A copy of a lattice without cells, traits and fields: its size, its edges and its methods."""
    lattice = bound_copy(lgca)
    around = tuple(int(size) + 2 * int(lgca.r_int) for size in lgca.dims), tuple(lgca.dims)
    for name, value in list(vars(lattice).items()):
        if name in _OWN or isinstance(value, np.ndarray) and value.shape[:len(lgca.dims)] in around:
            del vars(lattice)[name]
    return lattice


def _resized(lgca, dims):
    """A copy of a lattice with other dimensions, without cells and without fields."""
    lattice = bound_copy(lgca)
    lattice.set_dims(dims=dims if len(dims) > 1 else dims[0], restchannels=lgca.restchannels)
    if hasattr(lgca, "capacity"):
        lattice.capacity = lgca.capacity
    lattice.init_coords()
    padded = tuple(int(size) + 2 * int(lgca.r_int) for size in lgca.dims)
    for name, value in list(vars(lattice).items()):
        if isinstance(value, np.ndarray) and value.shape[:len(padded)] in (padded, tuple(lgca.dims)):
            del vars(lattice)[name]
    if getattr(lgca, "_cell_table", lambda: None)() is not None:
        lattice._set_cell_table([], [])
    else:
        lattice.nodes = np.zeros(tuple(size + 2 * int(lgca.r_int) for size in dims) + lgca.nodes.shape[len(dims):], dtype=lgca.nodes.dtype)
    lattice.update_dynamic_fields()
    return lattice


def piece(lgca):
    """A copy of a part of the lattice with its cells, their traits and the fields; the edges are those of the lattice.

    It has the random numbers of the lattice itself, which draws from them if the copy does.
    """
    dims, r, most = tuple(int(size) for size in lgca.dims), int(lgca.r_int), _PIECE[len(lgca.dims)]
    small = tuple(size if size <= most else most + size % 2 for size in dims)
    identity, lists = hasattr(lgca, "props"), getattr(lgca, "_cell_table", lambda: None)()
    if hasattr(lgca, "_cell_table") and lists is None:
        raise ValueError("a boundary without a table")
    occupied = _first_cell(lgca, lists, r)
    # where the rows are not alike, every other one is
    first = tuple(min(max(at - few // 2, 0), size - few) // 2 * 2 for at, size, few in zip(occupied, dims, small))
    padded = tuple(size + 2 * r for size in dims)
    inside = tuple(slice(start, start + few) for start, few in zip(first, small))
    with_ghosts = tuple(slice(start, start + few + 2 * r) for start, few in zip(first, small))
    lattice = _resized(lgca, small)
    for name, value in list(vars(lgca).items()):
        if not isinstance(value, np.ndarray) or name in ("_nodes_array", "nodes"):
            continue
        if value.shape[:len(dims)] == dims:
            setattr(lattice, name, value[inside].copy())
        elif value.shape[:len(dims)] == padded:
            setattr(lattice, name, value[with_ghosts].copy())
    interior = tuple(slice(r, r + few) for few in small)
    if lists is None:
        cells = lgca.nodes[tuple(slice(r + one.start, r + one.stop) for one in inside)]
        if identity:
            chosen = np.unique(cells[cells > 0])
            cells = np.where(cells > 0, np.searchsorted(chosen, cells) + 1, 0)
        lattice.nodes[interior] = cells
    else:
        labels, slots = lists
        node, channel = np.divmod(slots, int(lgca.K))
        at = np.unravel_index(node, padded)
        here = np.logical_and.reduce([(own >= one.start + r) & (own < one.stop + r) for own, one in zip(at, inside)])
        where = np.ravel_multi_index([own[here] - one.start for own, one in zip(at, inside)], tuple(few + 2 * r for few in small))
        chosen = np.sort(labels[here])
        lattice._set_cell_table(np.searchsorted(chosen, labels[here]) + 1, where * int(lgca.K) + channel[here])
    if identity:
        lattice.props = only_traits_of(lgca.props, chosen)
        lattice.maxlabel = len(chosen)
        _take_families(lattice, lgca)
    lattice.apply_boundaries()
    lattice.update_dynamic_fields()
    return lattice


def _first_cell(lgca, table, r):
    if table is not None:
        slot = int(table[1][0]) // int(lgca.K) if len(table[1]) else 0
        return [max(int(at) - r, 0) for at in np.unravel_index(slot, tuple(int(size) + 2 * r for size in lgca.dims))]
    inner = lgca.nodes[tuple(slice(r, r + int(size)) for size in lgca.dims)]
    row = next((index for index, own in enumerate(inner) if own.any()), 0)
    return [row, *(int(at) for at in np.unravel_index(int(np.argmax(inner[row] != 0)), inner.shape[1:])[:len(lgca.dims) - 1])]


def _take_families(lattice, lgca):
    """The families of its cells are the only ones."""
    from .cells import TraitArray

    if "family" not in lgca.props or not hasattr(lgca, "family_props"):
        return
    own = lattice.props["family"].values
    families = np.unique(np.append(own, 0)).astype(np.int64)
    lattice.props["family"] = TraitArray(np.searchsorted(families, own).astype(own.dtype))
    lattice.maxfamily = len(families) - 1
    lattice.family_props = {name: [[] for _ in families] if name == "descendants" else [0] * len(families) if name == "ancestor"
                            else [values[family] for family in families.tolist() if family < len(values)]
                            for name, values in lgca.family_props.items()}
