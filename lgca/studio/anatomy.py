"""One time step taken apart: the cells before it, after every rule and after they moved."""

from __future__ import annotations

import base64
from copy import deepcopy

import numpy as np

from ..fields import PDEOperator
from ..model import ModelContext, _compile_running
from ..pipeline import _apply_operators
from .frames import Look, smallest


def anatomy(model, ids=(), titles=()) -> list[dict]:
    """The stages of the next step of ``model``, which stays as it is.

    A copy of the model takes the step, with the random numbers that the model itself will draw next.
    ``ids`` and ``titles`` belong to the running rules, in order.
    """
    own = vars(model.lgca)
    lasting = [own[name] for name in ("coord_pairs", "nonborder") if name in own]  # never change, slow to copy
    lattice = deepcopy(model.lgca, {id(model): None, **{id(value): value for value in lasting}})
    context = ModelContext(lgca=lattice, spec=model.spec, fields=dict(model.context.fields), metadata=deepcopy(model.metadata),
                           first_step=model._step + 1)
    pipeline = _compile_running(context, model._step)
    fields = list(model.spec.state.fields)
    before = _state(lattice, fields)
    stages = [{"operator": None, "name": "before", "title": "Before the step", "changed": [], "fields": [],
               **_cells(before), **_encode(before)}]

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
                       "changed": np.flatnonzero(_differ(before, after)).tolist(), **_events(before, after),
                       **_cells(after), **_encode(after)})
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


MOST_CELLS = 30_000  # more are not sent one by one


def _cells(state) -> dict:
    """The cells of an identity-based model, by label, so that the interface can follow one of them."""
    if "cells" not in state or state["cells"].shape[1] > MOST_CELLS:
        return {}
    table = state["cells"][:, np.argsort(state["cells"][0])].astype("<i4")  # label, node, channel
    return {"cells": base64.b64encode(table.tobytes()).decode()}


def _events(before, after) -> dict:
    """How many cells of an identity-based model were born, died, went to another channel, or changed a trait."""
    if "cells" not in after:
        return {}
    (old, _, was), (new, _, now) = before["cells"], after["cells"]
    stay, i, j = np.intersect1d(old, new, return_indices=True)
    traits = {}
    for name, values in after["traits"].items():
        if name in before["traits"]:
            a, b = before["traits"][name][i], values[j]
            number = int(np.count_nonzero(~np.isclose(a, b, rtol=0, atol=0, equal_nan=True)))
            if number:
                traits[name] = number
    return {"events": {"born": len(new) - len(stay), "died": len(old) - len(stay), "turned": int((was[i] != now[j]).sum()),
                       "traits": traits}}


def _encode(state) -> dict:
    counts = np.ascontiguousarray(smallest(state["counts"]))
    return {"counts": base64.b64encode(counts.astype(counts.dtype.newbyteorder("<"), copy=False).tobytes()).decode(),
            "dtype": counts.dtype.kind + str(counts.dtype.itemsize), "shape": list(counts.shape)}
