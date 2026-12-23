"""Regression tests for the bugs of the pde operator found in December 2026."""

import importlib.util

import numpy as np
import pytest

from lgca.fields import FieldSolverError, PDESpec, reaction
from lgca.model import ModelSpec, SpaceSpec, StateSpec, TimeSpec, build_model
from lgca.pipeline import InteractionPipelineSpec

HAVE_PYAMG = importlib.util.find_spec("pyamg") is not None
AMG = pytest.param("amg", marks=pytest.mark.skipif(not HAVE_PYAMG, reason="pyamg has no wheels for Python 3.14 yet"))


def _model(*pdes, dims, cells=None, u0=0.0, geometry=None, boundary="reflecting", fields=None, operators=(), **time):
    """A model with ``cells`` resting cells per node (an array, or None for no cells) and ``pdes``."""
    dims = (dims,) if isinstance(dims, int) else tuple(dims)
    geometry = geometry or ("lin", "square", "cubic")[len(dims) - 1]
    channels = {"lin": 2, "square": 4, "hex": 6, "cubic": 6, "moore": 26}[geometry]
    nodes = np.zeros(dims + (channels + 1,), dtype=int)
    if cells is not None:
        nodes[..., -1] = cells
    return build_model(ModelSpec(
        space=SpaceSpec(geometry=geometry, dims=dims, boundary=boundary),
        state=StateSpec(nodes=nodes, restchannels=1, volume_exclusion=False, capacity=100,
                        fields={"u": u0} if fields is None else fields),
        time=TimeSpec(**{"steps": 1, "seed": 1, **time}),
        dynamics=InteractionPipelineSpec(operators=[*operators, *pdes], propagation="disabled")))


def _u(model, name="u"):
    values = getattr(model.lgca, name)
    return values[model.lgca.nonborder] if values.shape != tuple(model.lgca.dims) else values


def _some_cells(dims, number, seed=0):
    cells = np.zeros(dims, dtype=int)
    cells.flat[np.random.default_rng(seed).choice(cells.size, number, replace=False)] = 1
    return cells


# ------------------------------------------------------------- slow changes of a large field, implicit solver

@pytest.mark.parametrize("geometry, dims", [("lin", (20_000,)), ("square", (50, 50)), ("square", (150, 150)),
                                            ("hex", (150, 150)), ("cubic", (22, 22, 22)), ("moore", (22, 22, 22))])
@pytest.mark.parametrize("options", [{}, {"substeps": 5}, {"backend": AMG.values[0]}], ids=str)
def test_the_implicit_solver_removes_what_few_slow_cells_take_up(geometry, dims, options):
    """The tolerance was relative to the whole field: on 150 x 150 nodes nothing of this uptake happened."""
    if options.get("backend") == "amg" and not HAVE_PYAMG:
        pytest.skip("pyamg has no wheels for Python 3.14 yet")
    cells, rate = _some_cells(dims, 5), 1e-4
    model = _model(PDESpec(field="u", diffusion=0.5, cells=[{"uptake": rate}], solver_options=options),
                   dims=dims, geometry=geometry, cells=cells, u0=1.0)
    taken = 0.0
    for _ in range(5):
        before = _u(model).copy()
        model.step()
        if "substeps" not in options:
            taken += rate * np.sum(cells * _u(model))  # backward Euler: with the values at the end of the step
        else:
            taken += rate * np.sum(cells * (before + _u(model)) / 2)
    assert cells.size - np.sum(_u(model)) == pytest.approx(taken, rel=1e-3)


@pytest.mark.parametrize("pde", [
    {"cells": [{"uptake": 1e-4, "saturation": 0.5}]},
    {"cells": [{"uptake": 1e-4, "saturation": 0.5}], "solver_options": {"nonlinear": "picard"}},
    {"cells": [{"uptake": 1e-4}], "advection": [0.2, -0.1]},
    {"cells": [{"uptake": 1e-4}], "advection": [0.2, -0.1], "solver_options": {"backend": "amg"}},
    {"cells": [{"uptake": 1e-4}, {"production": 5e-5}]}], ids=str)
def test_slow_changes_agree_with_the_direct_solver(pde):
    options = pde.get("solver_options", {})
    if options.get("backend") == "amg" and not HAVE_PYAMG:
        pytest.skip("pyamg has no wheels for Python 3.14 yet")
    change = {}
    for backend in (options.get("backend", "auto"), "direct"):
        model = _model(PDESpec(**{"field": "u", "diffusion": 0.5, **pde,
                                  "solver_options": {**options, "backend": backend}}),
                       dims=(150, 150), cells=_some_cells((150, 150), 5), u0=1.0, boundary="periodic")
        for _ in range(3):
            model.step()
        change[backend] = np.sum(_u(model)) - 150**2
    iterated, direct = change.values()
    assert abs(direct) > 1e-4 and iterated == pytest.approx(direct, rel=1e-3)


@pytest.mark.parametrize("dims", [(18, 18, 18), (22, 22, 22)])  # factored, iterated
def test_slow_secretion_into_a_field_adds_up(dims):
    model = _model(PDESpec(field="u", diffusion=0.5, cells=[{"production": 5e-5}]), dims=dims,
                   cells=_some_cells(dims, 1), u0=1.0)
    for _ in range(20):
        model.step()
    assert np.sum(_u(model)) - np.prod(dims) == pytest.approx(20 * 5e-5, rel=1e-3)


@pytest.mark.parametrize("solver", ["implicit", "steady"])
@pytest.mark.parametrize("backend", ["cg", AMG])
def test_advection_does_not_depend_on_the_unit_of_the_field(solver, backend):
    """BiCGSTAB took small values for a breakdown: 'bicgstab returned -10' for a field of order 1e-12."""
    dims, values = (20, 20), []
    for unit in (1.0, 1e-12, 1e-30):
        model = _model(PDESpec(field="u", diffusion=1.0, decay=0.01, advection=[0.3, 0.1], cells=[{"uptake": 0.1}],
                               production=unit, solver=solver, solver_options={"backend": backend}),
                       dims=dims, cells=_some_cells(dims, 40), u0=unit)
        model.step()
        values.append(_u(model) / unit)
    np.testing.assert_allclose(values[1], values[0], rtol=1e-5)
    np.testing.assert_allclose(values[2], values[0], rtol=1e-5)


# ---------------------------------------------------------------------- no diffusion: one equation per node

@pytest.mark.parametrize("options", [{}, {"backend": "cg"}, {"backend": "direct"}, {"nonlinear": "picard"}], ids=str)
def test_nodes_without_diffusion_reach_their_own_equilibrium(options):
    """Small nodes were solved to a tolerance relative to the largest ones and ended at 0, for ever."""
    @reaction
    def growth_to_capacity(state, c):
        return c, c

    start = np.random.default_rng(3).uniform(0.01, 50, (20, 20))
    model = _model(PDESpec(field="u", decay=0.05, reactions=[{"name": "growth_to_capacity"}], solver="steady",
                           solver_options={"max_iterations": 200, **options}), dims=(20, 20), u0=start)
    np.testing.assert_allclose(_u(model), 0.95, atol=1e-4)  # (rtol 1e-6 of the largest start value)


@pytest.mark.parametrize("options", [{}, {"backend": "cg"}, {"nonlinear": "picard"}], ids=str)
def test_a_steady_node_that_nothing_changes_keeps_its_value(options):
    @reaction
    def turnover_at_cells(state, c):
        return 0.3 * state.density, 0.1 * state.density

    cells, start = np.array([0, 0, 1, 2, 1, 0, 0, 0]), np.linspace(1, 2, 8)
    pde = {"field": "u", "reactions": [{"name": "turnover_at_cells"}], "solver": "steady", "solver_options": options}
    np.testing.assert_allclose(_u(_model(PDESpec(**pde), dims=8, cells=cells, u0=start)),
                               np.where(cells, 3.0, start))
    with pytest.raises(FieldSolverError, match="no unique solution") as error:  # produced, never removed
        _model(PDESpec(**pde, production=0.1), dims=8, cells=cells, u0=start)
    assert error.value.kind == "singular"
