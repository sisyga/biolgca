"""What the value blocks of a rule give at one node of the running model, right now.

A block such as "crowding here" is easier to understand with its number next to it. Every value of a program
is compiled on its own, exactly as in the rule, and read off the present state; the model does not change.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from ..blocks.catalogue import BLOCKS
from ..blocks.check import MAX_DEPTH, ProgramError
from ..blocks.compiler import compile_program
from ..lattice_state import LatticeState

__all__ = ["busiest_node", "values_at"]

MOST = 200  # values of one program; a rule made by hand has a few dozen
_RANDOM = ("random_uniform", "random_normal")


class _Reader(LatticeState):
    """The state of the lattice for a rule that sets a field: keeps the value instead of writing it."""

    found = None

    def set_field(self, name, value):
        self.found = value


def busiest_node(lgca) -> int:
    """A node to show: among those near the middle, one with as many cells as possible."""
    density = LatticeState(lgca).density
    places = np.stack(np.meshgrid(*((np.arange(n) + 0.5) / n - 0.5 for n in density.shape), indexing="ij"))
    distance = np.sqrt((places ** 2).sum(axis=0))
    return int(np.argmax(np.where(distance <= 0.25, density, -1) - 0.1 * distance))


def values_at(lgca, program, parameters=None, node=None, *, step=0, capacity=None) -> dict:
    """The values of all value blocks of ``program`` at ``node`` (flat index; None for one with cells).

    Returns
    -------
    dict
        ``{"node", "position", "values": [{"path", "value", "why"}]}`` with one entry per value block. ``value``
        is a number, true or false, or for a direction the list of its parts; where there is no such number it is
        None and ``why`` is ``"cells"`` (it differs between the cells of the node), ``"random"`` or ``"error"``
        (the block is not complete). All values are those before the rule acts.
    """
    dims = tuple(int(size) for size in lgca.dims)
    node = busiest_node(lgca) if node is None else min(max(int(node), 0), int(np.prod(dims)) - 1)
    state = _Reader(lgca, step=step, capacity=capacity)
    found = []
    for path, block, remembered in list(_value_blocks(program))[:MOST]:
        value, why = None, None
        if any(_type(part) in _RANDOM for part in _parts(block)):
            why = "random"
        else:
            try:
                value = _evaluate(state, block, remembered, dict(parameters or {}), node, dims)
            except ProgramError as error:
                why = "cells" if "between the cells" in str(error) or "one value per node" in str(error) else "error"
            except Exception:  # noqa: BLE001 - a field or trait that the model lacks: the check of the rule says so
                why = "error"
        found.append({"path": path, "value": value, "why": why})
    return {"node": node, "position": [int(i) for i in np.unravel_index(node, dims)], "values": found}


def _evaluate(state, block, remembered, parameters, node, dims):
    output = BLOCKS[_type(block)]["output"]
    if output == "vector":
        return [_evaluate(state, {"block": "vector_length", "vector": block}, remembered, parameters, node, dims)]
    value = {"block": "choose", "condition": block, "a": 1, "b": 0} if output == "boolean" else block
    compiled = compile_program([*remembered, {"block": "set_field", "field": "value", "value": value}], parameters)
    state.found = None
    with np.errstate(all="ignore"):
        compiled.function(state, **parameters)
    number = float(np.broadcast_to(np.asarray(state.found, dtype=float), dims).flat[node])
    if not np.isfinite(number):
        return None
    return bool(number) if output == "boolean" else number


def _type(value):
    return value.get("block") if isinstance(value, Mapping) else None


def _parts(value, depth=0):
    """All blocks inside a value, itself included."""
    if depth > MAX_DEPTH:
        return
    if isinstance(value, Mapping):
        yield value
        value = list(value.values())
    if isinstance(value, (list, tuple)):
        for item in value:
            yield from _parts(item, depth + 1)


def _value_blocks(program, path=("program",), remembered=(), depth=0):
    """``(path, block, statements before it that remember values)`` of every value block, from the outside in."""
    if depth > MAX_DEPTH:
        return
    items = enumerate(program) if isinstance(program, (list, tuple)) else program.items()
    for key, item in items:
        if not isinstance(item, (Mapping, list, tuple)):
            continue
        definition = BLOCKS.get(_type(item)) if isinstance(_type(item), str) else None
        if definition and definition["shape"] == "value":
            yield [*path, key], item, remembered
        yield from _value_blocks(item, (*path, key), remembered, depth + 1)
        if definition and definition["type"] == "remember":
            remembered = (*remembered, item)
