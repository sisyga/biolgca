"""Regression tests for the bugs of the pde operator found in December 2026."""

import importlib.util
import threading
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from scipy.optimize import brentq
from threadpoolctl import threadpool_info, threadpool_limits

import lgca.fields
from lgca.fields import FieldSolverError, PDESpec, laplacian, reaction
from lgca.model import ModelSpec, SpaceSpec, StateSpec, TimeSpec, build_model
from lgca.pipeline import InteractionPipelineSpec
from lgca.rules import stack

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


@pytest.mark.parametrize("options", [{}, {"backend": "cg"}, {"backend": "direct"}, {"nonlinear": "picard"}], ids=str)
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


# ----------------------------------------------------------------- saturating uptake with n > 1, Newton's method

@pytest.mark.parametrize("n, K, D", [(2, 0.1, 0.1), (2, 0.01, 1.0), (4, 0.1, 0.1)])
@pytest.mark.parametrize("boundary, options", [("periodic", {}), ("reflecting", {}), ("reflecting", {"backend": "direct"})],
                         ids=str)
def test_a_steady_field_that_only_steep_uptake_removes(n, K, D, boundary, options):
    """The cells can take up three times what is produced, but Newton's method stepped to c = 0, where the
    uptake has no derivative, and reported that nothing removes the field."""
    dims, uptake, u = (20, 20), 1.0, 1.0
    for seed in range(8):  # every time from the solution for other cells, as when cells move
        cells = _some_cells(dims, 40, seed)
        production = 0.3 * uptake * cells.sum() / cells.size
        model = _model(PDESpec(field="u", diffusion=D, production=production, solver="steady",
                               cells=[{"uptake": uptake, "saturation": K, "n": n}], solver_options=options),
                       dims=dims, cells=cells, u0=u, boundary=boundary)
        u = _u(model).copy()
        A, _ = laplacian(model.lgca)
        taken = uptake * cells * u**n / (K**n + u**n)
        assert np.max(np.abs(D * (A @ u.ravel()) + production - taken.ravel())) < 1e-3 * production
        assert np.sum(taken) == pytest.approx(production * cells.size, rel=1e-4)


@pytest.mark.parametrize("n, K, w", [(2, 1e-4, 10.0), (4, 1e-4, 2.0), (4, 1e-5, 1.5), (2, 1e-8, 3.0)])
@pytest.mark.parametrize("D", [0.0, 1.0])
def test_newtons_method_reaches_a_solution_far_below_the_start(n, K, w, D):
    """The line search gave up at 1/1024 of a step, which still jumped over K, for ever."""
    exact = brentq(lambda c: c + w * c**n / (K**n + c**n) - 1, 0, 1, xtol=1e-300, rtol=1e-14)
    model = _model(PDESpec(field="u", diffusion=D, cells=[{"uptake": w, "saturation": K, "n": n}]), dims=4,
                   cells=np.ones(4, dtype=int), u0=1.0)
    model.step()
    np.testing.assert_allclose(_u(model), exact, rtol=0, atol=2e-6)


def test_steep_uptake_runs_with_the_default_iterations_and_fewer_give_the_right_advice():
    """Newton's method shortens its steps at first: its error falls only later, but it does not stall."""
    def step(seed, **options):
        model = build_model(ModelSpec(
            space=SpaceSpec(geometry="square", dims=(40, 40), boundary="reflecting"),
            state=StateSpec(density=1.5, restchannels=1, fields={"u": 1.0}), time=TimeSpec(steps=1, seed=seed),
            dynamics=InteractionPipelineSpec(operators=[
                PDESpec(field="u", diffusion=0.3, cells=[{"uptake": 0.5, "saturation": 0.02, "n": 4}],
                        boundary={"value": 1.0}, solver_options=options)])))
        model.step()

    for seed in (2, 14, 16, 18):  # 23 or 24 iterations
        step(seed)
        for limit in (8, 12, 16):
            with pytest.raises(FieldSolverError, match="set solver_options 'max_iterations' to about") as error:
                step(seed, max_iterations=limit)
            assert error.value.kind == "nonlinear"


# ------------------------------------------------------------------------------------------- explicit solver

def _point(dims, value=1.0):
    u = np.zeros(dims)
    u[tuple(size // 2 for size in dims)] = value
    return u


@pytest.mark.parametrize("method", ["RK45", "RK23", "DOP853", "BDF", "Radau"])
@pytest.mark.parametrize("case", ["point", "secreted"])
def test_the_explicit_solver_evaluates_reactions_at_non_negative_values(method, case):
    """The stages of the integrators are slightly negative near 0: production r c and loss rates c or sqrt(c)
    were then negative or not a number, and the run stopped with an error that blamed the reaction."""
    lowest = []

    @reaction
    def growth_and_crowding(state, c, r=0.5):
        lowest.append(np.min(c))
        return r * c, r * c + 0.1 * np.sqrt(c)

    dims = (15, 15)
    cells, start = (_some_cells(dims, 5), 0.0) if case == "secreted" else (None, _point(dims))
    fields = []
    for solver, options in (("explicit", {"method": method, "rtol": 1e-6}), ("implicit", {"substeps": 400})):
        model = _model(PDESpec(field="u", diffusion=0.5, cells=[{"production": 0.2}], solver=solver,
                               reactions=[{"name": "growth_and_crowding"}], solver_options=options),
                       dims=dims, cells=cells, u0=start)
        for _ in range(2):
            model.step()
        fields.append(_u(model))
    assert min(lowest) >= 0
    np.testing.assert_allclose(fields[0], fields[1], rtol=0, atol=2e-3 * fields[1].max())


@pytest.mark.parametrize("method", ["RK45", "RK23", "DOP853", "BDF"])
@pytest.mark.parametrize("unit", [1e-3, 1e-6, 1e-9])
def test_the_explicit_solver_does_not_depend_on_the_unit_of_the_field(method, unit):
    """atol was 1e-6 whatever the values: a field of order 1e-6 became noise, and its total grew."""
    dims = (31, 31)
    pde = {"field": "u", "solver": "explicit", "solver_options": {"method": method}}
    released = _model(PDESpec(**pde, diffusion=2.0), dims=dims, u0=_point(dims, unit), boundary="periodic")
    for _ in range(40):
        released.step()
    assert np.sum(_u(released)) / unit == pytest.approx(1.0, rel=1e-5)
    values = []
    for size in (1.0, unit):  # a field that starts at 0 and gets its size from the cells
        model = _model(PDESpec(**pde, diffusion=1.0, decay=0.05, cells=[
            {"production": 0.3 * size}, {"uptake": 0.4 * size, "saturation": 0.3 * size}]),
            dims=dims, cells=_some_cells(dims, 100))
        for _ in range(10):
            model.step()
        values.append(_u(model) / size)
    np.testing.assert_allclose(values[1], values[0], rtol=0, atol=2e-3 * values[0].max())


def test_the_absolute_tolerance_of_a_field_of_order_1_or_given_by_the_user_is_kept(monkeypatch):
    used = []
    solve_ivp = lgca.fields.solve_ivp
    monkeypatch.setattr(lgca.fields, "solve_ivp",
                        lambda *args, **options: used.append(options["atol"]) or solve_ivp(*args, **options))
    for u0, options in ((1.0, {}), (1e-3, {"atol": 1e-7}), (1e-3, {})):
        model = _model(PDESpec(field="u", decay=2.0, solver="explicit", solver_options=options), dims=5, u0=u0)
        for _ in range(4):  # (the field falls by e^-8; the tolerance follows its largest value)
            model.step()
    assert used == pytest.approx([1e-6] * 4 + [1e-7] * 4 + [1e-8] * 4, rel=1e-12)


# ------------------------------------------------------------------------- reconfiguring a model with a steady field

@pytest.mark.parametrize("arrangement", ["one", "together", "stack"])
def test_reconfigure_solves_a_steady_field_for_the_step_that_the_model_has_reached(arrangement):
    """It was solved for step 0: a drug given from step 3 on was gone after a change of anything at step 5."""
    @reaction
    def dose_from_step_3(state, c):
        return (1.0 if state.step >= 3 else 0.0), 0.5

    pdes = [PDESpec(field=name, decay=0.5, reactions=[{"name": "dose_from_step_3"}], solver="steady")
            for name in (("u", "v") if arrangement == "together" else ("u",))]
    if arrangement == "stack":
        @stack(kind="reorientation", families="nove", name="regressions_fields.treatment")
        def treatment(state):
            """A stack with the pde."""
            return [{"name": "pde", "parameters": parameters}]

        parameters, operators, pdes = pdes[0].parameters, [treatment()], []
    else:
        operators = []
    model = _model(*pdes, dims=6, fields={"u": 0.0, "v": 0.0}, cells=np.ones(6, dtype=int),
                   operators=[{"name": "birth_death", "parameters": {"birth_rate": 0.0}}, *operators])
    assert np.all(_u(model) == 0)  # solved for step 0 when it is built
    for _ in range(5):
        model.step()
    np.testing.assert_allclose(_u(model), 1.0)
    model.reconfigure({"birth_rate": 0.01})
    np.testing.assert_allclose(_u(model), 1.0)
    if arrangement == "together":
        np.testing.assert_allclose(_u(model, "v"), 1.0)


def test_a_field_operator_class_of_the_user_may_take_the_lattice_only():
    from lgca.pipeline import _attach_fields

    class Operator:
        def attach_field(self, lattice):
            self.lattice = lattice

    operator = Operator()
    _attach_fields([operator], "lattice", "simultaneous", step=5)
    assert operator.lattice == "lattice"


# -------------------------------------------------------------------- settings of the process, runs in threads

def _overlapping(monkeypatch, owner, name, run):
    """Two threads call ``run`` so that the first leaves ``owner.name`` while the second is still in it (if the
    code lets it in)."""
    first_inside, second_inside, first_done = threading.Event(), threading.Event(), threading.Event()
    original = getattr(owner, name)

    def waiting(*args, **kwargs):
        if not first_inside.is_set():
            first_inside.set()
            second_inside.wait(0.5)
        else:
            second_inside.set()
            first_done.wait(0.5)
        return original(*args, **kwargs)

    monkeypatch.setattr(owner, name, waiting)
    with ThreadPoolExecutor(2) as threads:
        first = threads.submit(run)
        assert first_inside.wait(10)
        second = threads.submit(run)
        first.result(10)
        first_done.set()
        second.result(10)


@pytest.mark.needs_threads
def test_steady_solves_in_threads_leave_the_settings_of_the_process(monkeypatch):
    """The first run to finish restored the warning filters and BLAS threads that the other had set, for good."""
    def run():
        _model(PDESpec(field="u", diffusion=1.0, decay=0.1, production=0.1, cells=[{"uptake": 0.2}], solver="steady"),
               dims=(8, 8), cells=np.ones((8, 8), dtype=int))

    with threadpool_limits(2, user_api="blas"):
        def settings():
            return list(warnings.filters), [library["num_threads"] for library in threadpool_info()
                                            if library["user_api"] == "blas"]

        run()  # (loads every library)
        before = settings()
        _overlapping(monkeypatch, lgca.fields.PDEOperator, "_solve_system", run)
        assert settings() == before


@pytest.mark.needs_threads
def test_identity_based_models_built_in_threads_leave_the_warning_filters(monkeypatch):
    from lgca.cells import slot_maps

    lattice = lgca.get_lgca(geometry="lin", dims=5, density=1, restchannels=1, ib=True, ve=False,
                            interaction="only_propagation")
    before = list(warnings.filters)
    _overlapping(monkeypatch, lgca, "get_lgca", lambda: slot_maps(lattice))
    assert list(warnings.filters) == before


# ------------------------------------------------------------------------------------------- advection, steady

BACKENDS = ["auto", "direct", "cg", AMG]


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_steady_field_carried_by_the_flow_alone(backend):
    """Refused without diffusion and decay, although the fixed value at the inflow makes the solution unique."""
    pde = {"field": "u", "production": 0.1, "solver": "steady", "solver_options": {"backend": backend}}
    values = {"x-": {"value": 1.0}, "x+": {"value": 0.0}}
    model = _model(PDESpec(**pde, advection=[0.5], boundary=values), dims=6)
    np.testing.assert_allclose(_u(model), 1 + 0.1 * np.arange(1, 7) / 0.5, rtol=1e-5)
    model = _model(PDESpec(**pde, advection=[-0.5], boundary={"x-": {"value": 1.0}}), dims=6)  # out of a wall
    np.testing.assert_allclose(_u(model), 0.1 * np.arange(6, 0, -1) / 0.5, rtol=1e-5)
    with pytest.raises(FieldSolverError) as error:  # into a wall, where it piles up
        _model(PDESpec(**pde, advection=[0.5], boundary={"x-": {"value": 1.0}}), dims=6)
    assert error.value.kind == "singular"
    for boundary in ("no_flux", None):
        with pytest.raises(ValueError, match="needs decay"):
            _model(PDESpec(**pde, advection=[0.5], boundary=boundary), dims=6)


@pytest.mark.parametrize("D", [0.003, 0.01])
def test_a_flow_that_dominates_diffusion_is_solved_by_the_iterative_backend(D):
    """BiCGSTAB reported convergence for fields that were wrong by 1 % and up to a factor of 800."""
    for v in np.linspace(-1, 1, 20):
        u = [_u(_model(PDESpec(field="u", diffusion=D, advection=[v], production=0.1, boundary={"value": 1.0},
                               solver="steady", solver_options={"backend": backend}), dims=40))
             for backend in ("direct", "cg")]
        np.testing.assert_allclose(u[1], u[0], rtol=1e-4)


# ------------------------------------------------------------------------------------------------ messages

@pytest.mark.parametrize("value", [np.full((4, 4), 0.1), [[0.1, 0.2], [0.3, 0.4]]], ids=["array", "list"])
@pytest.mark.parametrize("form", ["PDESpec", "mapping"])
def test_a_map_given_as_the_production_says_how_to_declare_it(value, form):
    pde = (PDESpec(field="u", production=value) if form == "PDESpec"
           else {"name": "pde", "parameters": {"field": "u", "production": value}})
    with pytest.raises(ValueError, match=r"pde.production must be .*StateSpec.fields.*production='vessels'"):
        _model(pde, dims=(4, 4))


@pytest.mark.parametrize("name", ["diffusion", "decay"])
def test_an_array_as_a_rate_is_refused_with_the_name_of_the_parameter(name):
    with pytest.raises(ValueError, match=f"pde.{name} must be a non-negative number"):
        _model(PDESpec(field="u", **{name: np.full((4, 4), 0.1)}), dims=(4, 4))


# ------------------------------------------------------------- steady fields that a strong rate holds at a few nodes

@reaction
def held_at_places(state, c, rate=1.0):
    """The field is held at 1 where ``places`` is 1."""
    held = rate * state.field("places")
    return held, held


@pytest.mark.parametrize("terms", [{"production": 1e-4}, {"cells": [{"uptake": 0.02}]},
                                   {"cells": [{"uptake": 0.02, "saturation": 0.04}]}],
                         ids=["production", "uptake", "saturation"])
@pytest.mark.parametrize("geometry, dims", [("lin", (300,)), ("hex", (40, 40)), ("cubic", (12, 12, 12))])
@pytest.mark.parametrize("options", [{}, {"backend": "cg"}, {"backend": AMG.values[0]}], ids=str)
def test_steady_fields_that_a_strong_rate_holds_at_a_few_nodes(geometry, dims, terms, options):
    """The strong rate dominated the norm at which the iterative solvers stop: a few percent of error at the other
    nodes with a rate of 1e3, and no effect of the cells at all with 1e6, without a warning."""
    if options.get("backend") == "amg" and not HAVE_PYAMG:
        pytest.skip("pyamg has no wheels for Python 3.14 yet")
    first, second = (_some_cells(dims, 4, seed).astype(float) for seed in (1, 2))
    cells = _some_cells(dims, int(np.prod(dims)) // 10, 3)
    for rate in (1.0, 1e3, 1e6):
        fields = []
        for given in ({"backend": "direct", "rtol": 1e-10}, options):
            model = _model(PDESpec("u", diffusion=0.8, solver="steady", solver_options=given,
                                   reactions=[{"name": "held_at_places", "rate": rate}], **terms),
                           dims=dims, geometry=geometry, cells=cells, fields={"u": 1.0, "places": first})
            model.step()
            model.lgca.places[model.lgca.nonborder] = second  # far from the start of the next solve
            model.step()
            fields.append(_u(model).copy())
        np.testing.assert_allclose(fields[1], fields[0], rtol=0, atol=5e-6 * fields[0].max(), err_msg=f"rate {rate}")
