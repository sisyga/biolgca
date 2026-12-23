"""One time step taken apart: the cells before it, after every rule and after they moved."""

from __future__ import annotations

import base64
from copy import deepcopy

import numpy as np

from ..fields import PDEOperator
from ..model import ModelContext, _compile_running
from ..pipeline import _apply_operators
from .frames import Look, _smallest


def anatomy(model, ids=(), titles=()) -> list[dict]:
    """The stages of the next step of ``model``, which stays as it is.

    A copy of the model takes the step, with the random numbers that the model itself will draw next.
    ``ids`` and ``titles`` belong to the running rules, in order.
    """
    lattice = deepcopy(model.lgca, {id(model): None})
    context = ModelContext(lgca=lattice, spec=model.spec, fields=dict(model.context.fields), metadata=deepcopy(model.metadata))
    pipeline = _compile_running(context)
    fields = list(model.spec.state.fields)
    before = _state(lattice, fields)
    stages = [{"operator": None, "name": "before", "title": "Before the step", "changed": [], "fields": [], **_encode(before)}]

    solved = set()  # fields of the pde rules just before, which may store their solutions later, together

    def note(operator, title, identifier=None, name=None):
        nonlocal before
        after = _state(lattice, fields)
        if isinstance(operator, PDEOperator):
            solved.add(operator.field)
            written = [operator.field]
        else:
            written = [field for field in fields if field not in solved and not np.array_equal(before[field], after[field])]
            solved.clear()
        stages.append({"operator": identifier, "name": name or operator.name, "title": title, "fields": written,
                       "changed": np.flatnonzero(_differ(before, after)).tolist(), **_encode(after)})
        before = after

    def record(operator, _elapsed):
        index = next(i for i, other in enumerate(pipeline.operators) if other is operator)
        title = titles[index] if index < len(titles) and titles[index] else operator.name.replace("_", " ")
        note(operator, title, ids[index] if index < len(ids) else None)

    # the same as CompiledPipeline.execute_step, which has no place to look in between
    lattice._validate_evolution()
    _apply_operators(pipeline.operators, context, model._step + 1, pipeline.field_updates, record)
    lattice.apply_boundaries()
    if pipeline.propagation not in (False, None, "none", "disabled"):
        lattice.propagation()
        lattice.apply_boundaries()
        lattice.update_dynamic_fields()
        note(None, "Cells move to the neighbours", name="propagation")
    return stages


def _state(lgca, fields) -> dict:
    look = Look(lgca)
    state = {"counts": np.array(look.counts), **{name: np.array(look.field(name)) for name in fields}}
    if look.cells is not None:  # a rule may exchange cells or change their traits without moving any
        cells = look.cells
        order = np.lexsort((cells.label, cells.index))
        state["cells"] = np.stack([cells.label[order], cells.index[order], cells.channel[order]])
        state["traits"] = {name: look.trait(name)[order] for name in look.traits()}
    return state


def _differ(before, after) -> np.ndarray:
    """Per node: whether the cells there changed (their number, channels, labels or traits)."""
    changed = (before["counts"] != after["counts"]).any(axis=(-2, -1)).ravel()
    if "cells" in after:
        size = len(changed)
        for name in (None, *after["traits"]):
            sums = []
            for state in (before, after):
                label, index, channel = state["cells"]
                mixed = (label + 1) * 1_000_003 % 2_147_483_647 * (channel + 1)  # which cell is in which channel
                weights = mixed if name is None else state["traits"].get(name, np.zeros(len(label))) * mixed
                sums.append(np.bincount(index, weights=weights, minlength=size))
            changed |= ~np.isclose(*sums, rtol=1e-12, atol=0)
    return changed


def _encode(state) -> dict:
    counts = np.ascontiguousarray(_smallest(state["counts"]))
    return {"counts": base64.b64encode(counts.astype(counts.dtype.newbyteorder("<"), copy=False).tobytes()).decode(),
            "dtype": counts.dtype.kind + str(counts.dtype.itemsize), "shape": list(counts.shape)}
