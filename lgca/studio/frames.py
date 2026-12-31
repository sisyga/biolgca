"""What a browser gets to see of a running model: binary frames, measurements per step, one node in detail."""

from __future__ import annotations

import functools
import json
import math
import struct

import numpy as np

MAX_CELLS_LISTED = 200  # cells that `inspect` lists for one node


class Look:
    """One look at a model between two steps; what frames and measurements share is computed once.

    Reading a model must not change its course. Identity-based models are therefore read through their
    cell table (``LatticeState``), never through ``lgca.nodes``, which would build lists of labels.
    """

    def __init__(self, lgca, traits=None):
        """``traits``: the present ones of all living cells, by name, if the model does not know them yet."""
        self.lgca = lgca
        self.dims = tuple(int(size) for size in lgca.dims)
        self.interior = tuple(slice(lgca.r_int, lgca.r_int + size) for size in self.dims)
        self._traits: dict[str, np.ndarray] = dict(traits or {})

    @functools.cached_property
    def state(self):
        from ..lattice_state import LatticeState

        return LatticeState(self.lgca)

    @property
    def cells(self):
        """The table of cells of an identity-based model, or None."""
        return self.state.cells if hasattr(self.lgca, "props") else None

    @functools.cached_property
    def counts(self) -> np.ndarray:
        """Cells per channel of the interior, always with a species axis: ``dims + (n_species, K)``."""
        if hasattr(self.lgca, "props"):
            return self.state.counts
        nodes = self.lgca.nodes[self.interior]
        return nodes if nodes.ndim == len(self.dims) + 2 else nodes[..., None, :]

    def field(self, name) -> np.ndarray:
        """A field without its ghost nodes: ``dims``, or ``dims + (d,)`` for a vector field."""
        values = np.asarray(getattr(self.lgca, name))
        return values if values.shape[:len(self.dims)] == self.dims else values[self.interior]

    def is_vector(self, name) -> bool:
        return np.ndim(getattr(self.lgca, name)) > len(self.dims)

    def traits(self) -> list[str]:
        """The numeric traits of the cells; ``family`` counts lineages and is measured by itself."""
        from ..cells import trait_array

        return [name for name in getattr(self.lgca, "props", ()) if name != "family" and trait_array(self.lgca, name).dtype != object]

    def trait(self, name) -> np.ndarray:
        """The trait of every cell, in the order of the cell table."""
        from ..cells import UnknownTraitError

        if name not in self._traits:
            if self.cells is None:
                raise UnknownTraitError(f"the cells of this model have no trait {name!r}: only cells with an "
                                        "identity carry traits")
            self._traits[name] = self.cells[name]
        return self._traits[name]

    def mean_trait(self, name) -> np.ndarray:
        """Mean of a trait at every node, NaN where no cell is."""
        size, index = math.prod(self.dims), self.cells.index
        number = np.bincount(index, minlength=size)
        total = np.bincount(index, weights=self.trait(name).astype(float), minlength=size)
        with np.errstate(invalid="ignore", divide="ignore"):
            return (total / number).reshape(self.dims)


def channel_counts(lgca) -> np.ndarray:
    """Cells per channel of the interior, always with a species axis: ``dims + (n_species, K)``."""
    return Look(lgca).counts


# --------------------------------------------------------------------- frames

def smallest(counts) -> np.ndarray:
    if counts.dtype == bool:
        return counts.view(np.uint8)
    top = int(counts.max(initial=0))
    return counts.astype(np.uint8 if top < 2 ** 8 else np.uint16 if top < 2 ** 16 else np.uint32, copy=False)


def finite(value):
    """``value`` for JSON, which has no NaN or infinity: None in their place, also inside lists and dicts."""
    if isinstance(value, dict):
        return {str(key): finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite(item) for item in value]
    if isinstance(value, np.ndarray):
        return finite(value.tolist())
    if isinstance(value, np.generic):
        value = value.item()
    return None if isinstance(value, float) and not math.isfinite(value) else value


def pack(header: dict, arrays: dict[str, np.ndarray]) -> bytes:
    """A frame: header length, JSON header, arrays aligned to 8 bytes (docs/development/studio.md)."""
    described, chunks, offset = {}, [], 0
    for name, values in arrays.items():
        values = np.ascontiguousarray(values)
        entry = {"dtype": values.dtype.kind + str(values.dtype.itemsize), "shape": list(values.shape), "offset": offset}
        if values.dtype.kind == "f":
            shown = values[np.isfinite(values)]
            entry["min"], entry["max"] = (float(shown.min()), float(shown.max())) if shown.size else (0.0, 1.0)
        described[name] = entry
        data = values.astype(values.dtype.newbyteorder("<"), copy=False).tobytes()
        data += b"\0" * (-len(data) % 8)
        chunks.append(data)
        offset += len(data)
    text = json.dumps({**header, "arrays": described}, allow_nan=False).encode()
    text += b" " * (-(4 + len(text)) % 8)
    return b"".join([struct.pack("<I", len(text)), text, *chunks])


def frame_arrays(lgca, fields=(), traits=(), trait_values=None, look=None) -> dict[str, np.ndarray]:
    """The arrays of a frame. Names that the model does not have (any more) are left out: the browser asks
    for the fields and traits of the model it knows, which may just have been replaced."""
    look = look or Look(lgca)
    arrays = {"counts": smallest(look.counts)}
    for name in fields:
        if isinstance(getattr(lgca, name, None), np.ndarray):
            arrays[f"field:{name}"] = look.field(name).astype(np.float32)
    known = look.traits() if traits or trait_values else []
    for name in traits:
        if name in known:
            arrays[f"trait:{name}"] = look.mean_trait(name).astype(np.float32)
    if trait_values in known:
        arrays[f"trait_values:{trait_values}"] = look.trait(trait_values).astype(np.float32)
    return arrays


def card_arrays(lgca, backend, fields=(), traits=(), trait_values=None) -> dict[str, np.ndarray]:
    """The same from the graphics card (:meth:`lgca.gpu.GpuBackend.picture`), which packs the cells: ``bits`` has one number
    per node, with a bit for every channel of every species."""
    look, fields = Look(lgca), [name for name in fields if isinstance(getattr(lgca, name, None), np.ndarray)]
    known = look.traits() if traits or trait_values else []
    cells, whole, values, means = backend.picture(fields, [name for name in traits if name in known])
    arrays = {"bits" if whole else "counts": cells} | {f"trait:{name}": own for name, own in means.items()}
    if trait_values in known:
        arrays[f"trait_values:{trait_values}"] = backend.trait(trait_values)
    return arrays | {f"field:{name}": values[name] if name in values else look.field(name).astype(np.float32) for name in fields}


# --------------------------------------------------------------- measurements

def _directions(lgca) -> np.ndarray:
    """Unit vector of every velocity channel, shape ``(velocitychannels, d)`` (diagonals have length one too)."""
    c = np.asarray(lgca.c, dtype=float).reshape(-1, int(lgca.velocitychannels))
    return (c / np.linalg.norm(c, axis=0)).T


def measure(lgca, fields=(), look=None, totals=None) -> dict[str, float]:
    """The measurements of one step, plotted over time; described by :func:`describe_measures`.

    ``fields`` are the names of the fields to average (vector fields are left out). A value that does not
    exist, e.g. the mean trait of no cells, is NaN. ``totals`` are the cells per species and channel and the number of
    occupied nodes, if they are known already.
    """
    look = look or Look(lgca)
    if totals is None:
        # one sum over the nodes gives every measurement of the whole lattice
        counts = look.counts
        flat = counts.reshape(-1, counts.shape[-2] * counts.shape[-1])
        per_channel = (np.count_nonzero(flat, axis=0) if counts.dtype == bool else flat.sum(axis=0)).reshape(counts.shape[-2:])
        occupied = np.count_nonzero(flat.any(axis=1))
    else:
        per_channel, occupied = totals
    values = {name: column[0].item() for name, column in measure_cells(lgca, per_channel[None], np.array([occupied])).items()}
    number = values["cells"]
    for name in fields:
        if not look.is_vector(name):
            values[f"field:{name}"] = float(look.field(name).mean())
    if hasattr(lgca, "props"):
        for name in look.traits():
            trait = look.trait(name)
            values[f"trait:{name}"] = float(trait.mean()) if number else math.nan
            values[f"trait_sd:{name}"] = float(trait.std()) if number else math.nan
        if "family" in lgca.props:
            values["families"] = len(np.unique(look.trait("family")))
    return values


def measure_cells(lgca, per_channel, occupied) -> dict[str, np.ndarray]:
    """What the cells alone give, for several steps: one value per step from the cells per step, species and channel and
    from the numbers of occupied nodes."""
    velocitychannels, (_, n_species, K) = int(lgca.velocitychannels), per_channel.shape
    per_channel = per_channel.astype(np.int64) if per_channel.dtype.kind in "biu" else np.rint(per_channel).astype(np.int64)
    number = per_channel.sum(axis=(1, 2))
    values = {"cells": number}
    if n_species > 1:
        values.update({f"cells:{index}": cells for index, cells in enumerate(per_channel.sum(axis=2).T)})
    moving = per_channel[:, :, :velocitychannels].sum(axis=1)
    values["occupied"] = occupied / math.prod(int(size) for size in lgca.dims)
    with np.errstate(invalid="ignore", divide="ignore"):  # NaN without cells
        if K > velocitychannels:
            values["moving"] = moving.sum(axis=1) / number
        order = np.linalg.norm(moving @ _directions(lgca), axis=1) / moving.sum(axis=1)
    values["alignment"] = np.where(order <= 1e-12, 0.0, order)  # rounding errors of directions that cancel
    return values


_MEASURES = {
    "cells": ("Cells", "The number of cells on the lattice.", None),
    "occupied": ("Occupied nodes", "The share of the nodes that hold at least one cell: 0 none, 1 all.", [0, 1]),
    "moving": ("Moving cells", "The share of the cells that are in a velocity channel. The others rest.", [0, 1]),
    "alignment": ("Alignment", ("How far the moving cells agree on one direction: 0 when they go every way alike, 1 when "
                                "all go the same way. It is the length of their mean direction over the whole lattice "
                                "(global polar order); groups that each go their own way give a low value."), [0, 1]),
    "families": ("Families", "The number of families (clones) that still have living cells.", None),
}


def describe_measures(names, species=()) -> list[dict]:
    """Label and explanation of the measurements ``names``; ``species`` are the user's names of the species."""
    described = []
    for name in names:
        kind, _, item = name.partition(":")
        limits = None
        if name in _MEASURES:
            label, text, limits = _MEASURES[name]
        elif kind == "cells":
            index = int(item)
            label = (species[index] if index < len(species) else None) or f"type {index + 1}"
            text = f"The number of cells of {label}."
        elif kind == "field":
            label, text = f"Mean {item}", f"The field {item}, averaged over all nodes."
        elif kind == "trait":
            label, text = f"Mean {item}", f"The trait {item}, averaged over all cells."
        else:
            label, text = f"Spread of {item}", f"How much the trait {item} differs between cells (standard deviation)."
        described.append({"name": name, "label": label, "help": text, "range": limits})
    return described


# ------------------------------------------------------------------- one node

def inspect(lgca, node: int, fields=(), look=None) -> dict:
    """Everything at one node (flat index): cells per channel and species, their traits, the fields."""
    look = look or Look(lgca)
    size = math.prod(look.dims)
    if not 0 <= node < size:
        raise ValueError(f"the lattice has the nodes 0 to {size - 1}, not {node}")
    where = np.unravel_index(node, look.dims)
    counts = look.counts[where]
    density = look.counts.sum(axis=(-2, -1), dtype=np.int64)
    answer = {"node": node, "position": [int(i) for i in where], "channels": counts.astype(int).tolist(),
              "total": int(counts.sum()), "neighbours": int(look.state.neighbor_sum(density)[where]),
              "fields": {name: finite(look.field(name)[where]) for name in fields}}
    cells = look.cells
    if cells is not None:
        here = np.flatnonzero(cells.index == node)
        here = here[np.lexsort((cells.label[here], cells.channel[here]))]
        names = [*look.traits(), *(["family"] if "family" in lgca.props else [])]
        traits = {name: finite(cells[name][here[:MAX_CELLS_LISTED]]) for name in names}
        answer["cells"] = [{"label": int(cells.label[cell]), "species": 0, "channel": int(cells.channel[cell]),
                            "traits": {name: values[row] for name, values in traits.items()}}
                           for row, cell in enumerate(here[:MAX_CELLS_LISTED])]
    return answer
