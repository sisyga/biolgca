"""Fields with an equation (the pde operator) in the compiled core: against the NumPy solver and analytic solutions."""

import copy
import importlib.util
import warnings

import numpy as np
import pytest

from lgca import interaction
from lgca.fields import FieldSolverError, PDEOperator, PDESpec, reaction
from lgca.model import ModelSpec, SpaceSpec, StateSpec, TimeSpec, build_model
from lgca.pipeline import InteractionPipelineSpec

pytest.importorskip("lgca_core")

GEOMETRIES = {"lin": (60,), "square": (14, 11), "hex": (13, 12), "cubic": (6, 7, 5), "moore": (6, 5, 7)}
EXACT = {"backend": "direct", "rtol": 1e-10}
SOLVERS = ("auto", "cg", "amg" if importlib.util.find_spec("pyamg") else "auto")  # PDESpec checks that pyamg is there
FIXED = {"x-": {"value": 1.0}, "default": "no_flux"}


@interaction(kind="field", families=("classical", "nove"))
def follow_the_cells(state):
    state.set_field("w", 0.5 * state.field("w") + 0.1 * state.density + 0.1 * state.field("u"))


@interaction(kind="birth_death", families=("classical", "nove"))
def leave(state):
    """Cells leave where there is little of ``u``."""
    state.counts = np.where((state.field("u") < 0.72)[..., None, None], 0, state.counts)


@reaction
def _logistic(state, c, r=0.5):
    return r * c, r * c


@reaction
def _switch(state, c, k=0.4):
    return k * c ** 2 / (1 + c ** 2), 0.1 * state.field("w")


def _model(operators, backend="numpy", geometry="square", dims=None, boundary="reflecting", fields=None,
           propagation=True, field_updates="simultaneous", **state):
    dims = GEOMETRIES[geometry] if dims is None else dims
    rng = np.random.default_rng(3)
    fields = {"u": 2 * rng.random(dims), "v": rng.random(dims), "w": rng.random(dims)} if fields is None else fields
    if state.get("volume_exclusion") is False:
        state.setdefault("capacity", 10)
    return build_model(ModelSpec(
        space=SpaceSpec(geometry=geometry, dims=dims, boundary=boundary),
        state=StateSpec(fields=fields, **{"density": 2.0, "restchannels": 2, "n_species": 2, **state}),
        dynamics=InteractionPipelineSpec(operators=operators, propagation=propagation, field_updates=field_updates),
        time=TimeSpec(steps=5, seed=1)), backend=backend)


def _field(model, name="u"):
    values = np.asarray(getattr(model.lgca, name))
    return values if values.shape == tuple(model.lgca.dims) else values[model.lgca.nonborder]


def _statistics(model):
    return [operator.statistics for operator in model.pipeline.operators if isinstance(operator, PDEOperator)]


def _assert_in_the_core(model, solver=None):
    """No step was left to NumPy; ``solver`` is the method of the first equation."""
    model.backend.prepare(model)
    assert [row["reason"] for row in model.backend.report() if not row["compiled"]] == []
    assert not any(segment.fields.given_up for segment in model.backend.plan if segment.fields is not None)
    if solver is not None:
        assert _statistics(model)[0]["backend"] == solver


TERMS = {
    "map": {"decay": 0.1, "production": "w"},
    "cells": {"decay": 0.05, "cells": [{"production": 0.2, "species": 0}, {"uptake": 0.3, "species": 1, "channels": "rest"}]},
    "saturating": {"production": 0.02, "cells": [{"uptake": 0.6, "saturation": 0.2, "n": 2}, {"uptake": 0.1}]},
    "power": {"production": 0.02, "cells": [{"uptake": 0.6, "saturation": 0.2, "n": 2.5}, {"uptake": 0.1}]},
    "logistic": {"reactions": [{"name": "_logistic"}], "decay": 0.1},
    "switch": {"decay": 0.02, "production": 0.01, "reactions": [{"name": "_switch"}]},
}
BOUNDARIES = {"periodic": ("periodic", None), "no flux": ("reflecting", "no_flux"), "fixed": ("absorbing", {"value": 1.5}),
              "mixed": ("reflecting", FIXED)}


@pytest.mark.parametrize("boundary", BOUNDARIES)
@pytest.mark.parametrize("geometry", GEOMETRIES)
def test_the_core_solves_the_same_equations(geometry, boundary):
    """Every term and solver against the NumPy backend with a factorized matrix and a tight tolerance."""
    cells, sides = BOUNDARIES[boundary]
    if boundary == "mixed" and geometry in ("hex", "moore"):
        sides = {"value": 0.2}
    for number, (name, terms) in enumerate(TERMS.items()):
        for solver, options in (("implicit", {"substeps": 1 + number % 2}), ("steady", {})):
            if name == "logistic" and solver == "steady":
                continue  # u = 0 is a solution as well
            equation = {"field": "u", "diffusion": (0.4, 20.0)[number % 2], "solver": solver, "boundary": sides, **terms}
            slow, fast = (
                _model([PDESpec(**equation, solver_options={**options, **own})], backend, geometry, boundary=cells,
                       propagation=False, volume_exclusion=number % 3 > 0)
                for backend, own in (("numpy", EXACT), ("fast", {"backend": SOLVERS[number % 3]})))
            for _ in range(2):
                slow.step()
                fast.step()
            _assert_in_the_core(fast)
            largest = np.abs(_field(slow)).max()
            np.testing.assert_allclose(_field(fast), _field(slow), rtol=0, atol=5e-6 * largest, err_msg=f"{name}, {solver}")


@pytest.mark.parametrize("method", ["RK45", "RK23"])
@pytest.mark.parametrize("geometry, boundary", [("lin", "periodic"), ("square", "mixed"), ("hex", "fixed"), ("moore", "no flux")])
def test_the_explicit_methods_are_those_of_scipy(geometry, boundary, method):
    """The same steps, so the same number of evaluations and the same field to rounding."""
    cells, sides = BOUNDARIES[boundary]
    for number, terms in enumerate(TERMS.values()):
        operator = PDESpec("u", diffusion=(0.0, 0.4, 3.0)[number % 3], solver="explicit", boundary=sides,
                           solver_options={"method": method}, **terms)
        slow, fast = (_model([operator], backend, geometry, boundary=cells, volume_exclusion=number % 2 > 0)
                      for backend in ("numpy", "fast"))
        for _ in range(3):
            slow.step()
            fast.step()
        _assert_in_the_core(fast)
        assert _statistics(fast) == _statistics(slow)
        np.testing.assert_allclose(_field(fast), _field(slow), rtol=1e-7)


@pytest.mark.parametrize("solver", ["implicit", "explicit"])
@pytest.mark.parametrize("geometry, boundary", [("lin", "periodic"), ("square", "mixed"), ("hex", "fixed"), ("moore", "no flux")])
def test_fields_that_a_flow_carries(geometry, boundary, solver):
    """A uniform flow, and one given by a field, which Python changes in between."""
    (cells, sides), dims = BOUNDARIES[boundary], GEOMETRIES[geometry]
    rng = np.random.default_rng(5)
    fields = {"u": rng.random(dims), "w": rng.random(dims), "flow": rng.normal(size=(*dims, len(dims)))}
    for flow, D in ((0.7,) * len(dims), 0.5), ("flow", 4.0):
        operator = {"field": "u", "diffusion": D, "solver": solver, "boundary": sides, "advection": flow, **TERMS["saturating"]}
        slow, fast = (_model([PDESpec(**operator, solver_options=options)], backend, geometry, boundary=cells, fields=fields)
                      for backend, options in (("numpy", EXACT if solver == "implicit" else {}), ("fast", {})))
        for step in range(4):
            for model in (slow, fast):
                if step == 2:
                    model.lgca.flow = -0.5 * model.lgca.flow
                model.step()
        _assert_in_the_core(fast)
        np.testing.assert_allclose(_field(fast), _field(slow), rtol=0, atol=5e-6 * _field(slow).max())


@pytest.mark.parametrize("field_updates", ["simultaneous", "sequential"])
def test_coupled_fields_and_rules_in_one_step(field_updates):
    """Fields that depend on each other and on cells, which rules change in between; steps one by one and at once."""
    operators = [follow_the_cells(), PDESpec("u", diffusion=1.0, decay=0.8, production="v"),
                 PDESpec("v", diffusion=5.0, decay=0.8, production="u", cells=[{"uptake": 0.2, "saturation": 0.5}]),
                 leave(), PDESpec("w", diffusion=0.2, decay=0.3, production="u", solver="steady")]
    slow, fast, at_once = (_model(operators, backend, field_updates=field_updates) for backend in ("numpy", "fast", "fast"))
    cells = slow.lgca.nodes.sum()
    for _ in range(6):
        slow.step()
        fast.step()
    for steps in (1, 2, 3):  # the arrays of the model stay as they are
        at_once.backend.advance(at_once, steps, sync=False)
    at_once.backend.export()
    assert 0 < slow.lgca.nodes.sum() < cells
    for model in (fast, at_once):
        _assert_in_the_core(model)
        np.testing.assert_array_equal(slow.lgca.nodes, model.lgca.nodes)
        for name in "uvw":
            np.testing.assert_allclose(_field(model, name), _field(slow, name), rtol=1e-5)
        assert [row["calls"] for row in _statistics(model)] == [6, 6, 6]


def test_a_steady_profile_decays_over_the_length_of_the_equation():
    """D c'' = k c between c = 1 and c = 0: on a chain, c is a power of the root of D (q + 1/q - 2) = k."""
    D, k, nodes = 25.0, 0.04, 400
    model = _model([PDESpec("u", diffusion=D, decay=k, solver="steady", boundary={"x-": {"value": 1.0}, "x+": {"value": 0.0}})],
                   "fast", "lin", (nodes,), fields={"u": 0.0})
    model.step()
    _assert_in_the_core(model, "direct")
    q = 1 + k / (2 * D) - np.sqrt((1 + k / (2 * D)) ** 2 - 1)
    ratios = _field(model)[1:200] / _field(model)[:199]
    np.testing.assert_allclose(ratios, q, rtol=1e-6)
    np.testing.assert_allclose(-1 / np.log(q), np.sqrt(D / k), rtol=1e-3)  # the decay length


@pytest.mark.parametrize("D, solver", [(1.0, "chebyshev"), (60.0, "multigrid")])
@pytest.mark.parametrize("geometry, dims", [("square", (48, 40)), ("hex", (48, 40)), ("cubic", (24, 22, 20))])
def test_a_point_spreads_as_a_gaussian(geometry, dims, D, solver):
    """The total stays; a wave decays by 1 + D times the eigenvalue of the Laplacian; for a narrow peak, the variance
    grows by 2 D per step."""
    steps, middle = 3, tuple(size // 2 for size in dims)
    start = np.zeros(dims)
    start[middle] = 1.0
    model = _model([PDESpec("u", diffusion=D, solver_options={"rtol": 1e-9})], "fast", geometry, dims, "periodic",
                   {"u": start}, density=0.0)
    model.backend.advance(model, steps)
    _assert_in_the_core(model, solver)
    x = model.lgca.xcoords if model.lgca.xcoords.shape == dims else model.lgca.xcoords[model.lgca.nonborder]
    u, x, k = _field(model), x - x[middle], 2 * np.pi / dims[0]
    eigenvalue = (12 - 4 * np.cos(k) - 8 * np.cos(k / 2)) / 3 if geometry == "hex" else 2 - 2 * np.cos(k)
    np.testing.assert_allclose(u.sum(), 1.0, rtol=1e-12)
    np.testing.assert_allclose((u * np.cos(k * x)).sum(), (1 + D * eigenvalue) ** -steps, rtol=1e-7)
    if D == 1:
        np.testing.assert_allclose((u * x ** 2).sum(), 2 * D * steps, rtol=5e-3)


def test_a_step_that_fails_is_rolled_back_with_the_error_of_the_solver():
    """The cells vanish: nothing takes up what is produced. Both backends report it and keep the step before."""
    @interaction(kind="birth_death", families=("classical", "nove"))
    def vanish(state):
        state.counts = np.where((state.field("w") > 2.5)[..., None, None], 0, state.counts)

    @interaction(kind="field", families=("classical", "nove"))
    def clock(state):
        state.set_field("w", state.field("w") + 1)

    models = {}
    for backend in ("numpy", "fast"):
        model = models[backend] = _model(
            [clock(), vanish(), PDESpec("u", diffusion=1.0, production=0.1, cells=[{"uptake": 0.5, "saturation": 1.0}],
                                        solver="steady")], backend, fields={"u": 1.0, "w": 0.0})
        model.step()
        model.step()
        nodes, u = model.lgca.nodes.copy(), _field(model).copy()
        for _ in range(2):
            with pytest.raises(FieldSolverError) as caught:
                model.step()
            assert caught.value.kind == "no_steady_state"
            assert model._step == 2
            np.testing.assert_array_equal(model.lgca.nodes, nodes)
            np.testing.assert_array_equal(_field(model), u)
            np.testing.assert_array_equal(_field(model, "w"), 2.0)
        model.lgca.w = np.zeros_like(model.lgca.w)  # and the model can go on
        model.step()
    slow, fast = models.values()
    np.testing.assert_array_equal(slow.lgca.nodes, fast.lgca.nodes)
    np.testing.assert_allclose(_field(fast), _field(slow), rtol=1e-5)
    assert _statistics(fast)[0]["failures"] == _statistics(slow)[0]["failures"] == 2
    assert _statistics(fast)[0]["calls"] == _statistics(slow)[0]["calls"]


def test_changes_from_outside_are_seen_and_the_backend_can_be_changed():
    """A value set by Python, another rate, a copy, and NumPy after the core: as with NumPy alone."""
    def build(backend):
        return _model([PDESpec("u", diffusion=2.0, decay=0.1, cells=[{"production": 0.1}])], backend, propagation=False)

    slow, fast = build("numpy"), build("fast")
    for model in (slow, fast):
        model.step()
        model.lgca.u = np.where(model.lgca.u > 1, 0.0, model.lgca.u)
        model.step()
        model.reconfigure({"dynamics.operators[0].parameters.decay": 0.5})
        model.step()
    twin = copy.deepcopy(fast)
    fast.use_backend("numpy")
    for model in (slow, fast, twin):
        model.step()
    _assert_in_the_core(twin)
    for model in (fast, twin):
        np.testing.assert_allclose(_field(model), _field(slow), rtol=1e-5)


@pytest.mark.parametrize("parameters, reason", [
    ({"solver_options": {"backend": "direct"}}, "factorization"),
    ({"advection": (0.1, 0.0), "solver": "steady"}, "advection"),
    ({"advection": "v"}, "advection"),
    ({"solver": "explicit", "solver_options": {"method": "BDF"}}, "BDF"),
])
def test_equations_that_numpy_solves(parameters, reason):
    """They give the same result, next to rules in the core, and the report says why."""
    @interaction(kind="field", families=("classical", "nove"))
    def stir(state):
        state.set_field("w", 0.5 * state.field("w") + 0.1 * state.density)
        state.set_field("v", 0.9 * state.field("v"))

    fields = {"u": 1.0, "w": 1.0, "v": np.random.default_rng(3).normal(size=(14, 11, 2))}
    operators = [stir(), PDESpec("u", diffusion=1.0, decay=0.1, production="w", **parameters)]
    slow, fast = (_model(operators, backend, fields=fields) for backend in ("numpy", "fast"))
    for _ in range(3):
        slow.step()
        fast.step()
    compiled, own = fast.backend.report()
    assert compiled["compiled"] and not own["compiled"] and reason in own["reason"]
    np.testing.assert_allclose(_field(fast), _field(slow), rtol=1e-5)


@pytest.mark.parametrize("allowed", [1, 3])
def test_an_iteration_that_does_not_converge_ends_as_with_numpy(allowed):
    """With its error, or with its warning and its result."""
    def run(backend):
        model = _model([PDESpec("u", diffusion=0.1, cells=[{"uptake": 5.0, "saturation": 0.01, "n": 3}],
                                solver_options={"max_iterations": allowed})], backend, propagation=False)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                model.step()
            except FieldSolverError as error:
                return error.kind, _field(model)
        return [str(warning.message)[:40] for warning in caught], _field(model)

    slow, fast = run("numpy"), run("fast")
    assert slow[0] == fast[0] and slow[0]
    np.testing.assert_allclose(fast[1], slow[1], rtol=1e-5)


def test_the_explicit_solver_warns_once_that_it_takes_long():
    model = _model([PDESpec("u", diffusion=30.0, solver="explicit")], "fast")
    with pytest.warns(UserWarning, match="evaluations"):
        model.step()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.step()
    assert [segment.fields.given_up for segment in model.backend.plan if segment.fields] == [1]  # the first step


def test_a_steady_field_at_which_nothing_changes_stays_in_the_core():
    """Its residual is at rounding, where neither Newton's method nor a line search can reduce it."""
    model = _model([PDESpec("u", diffusion=0.1, decay=0.1, boundary={"value": 1.0}, solver="steady",
                            cells=[{"uptake": 0.1, "saturation": 0.2}])], "fast", "hex", (60, 60), propagation=False)
    model.backend.advance(model, 12)
    _assert_in_the_core(model)


@reaction
def _held(state, c, rate=1.0):
    """The field is held at 1 where ``w`` is 1."""
    held = rate * state.field("w")
    return held, held


@pytest.mark.parametrize("terms", [{"production": 1e-4}, {"cells": [{"uptake": 0.02}]}, {"cells": [{"uptake": 0.02, "saturation": 0.04}]}],
                         ids=["production", "uptake", "saturation"])
@pytest.mark.parametrize("geometry, dims", [("lin", (300,)), ("hex", (40, 40)), ("cubic", (12, 12, 12))])
def test_steady_fields_that_a_strong_rate_holds_at_a_few_nodes(geometry, dims, terms):
    """The strong rate dominates every sum over the lattice, but the other nodes have to be right, too."""
    rng, places = np.random.default_rng(3), np.zeros((2, *dims))
    for own in places:
        own.flat[rng.choice(own.size, 4, replace=False)] = 1.0
    for rate in (1.0, 1e3, 1e6):
        fields, nodes = [], None
        for backend, options in (("numpy", EXACT), ("numpy", {}), ("numpy", {"backend": "cg"}), ("fast", {})):
            model = _model([PDESpec("u", diffusion=0.8, solver="steady", solver_options=options,
                                    reactions=[{"name": "_held", "rate": rate}], **terms)], backend, geometry, dims,
                           fields={"u": 1.0, "w": places[0]}, density=0.1)
            nodes = model.lgca.nodes.copy() if nodes is None else nodes
            model.lgca.nodes = nodes.copy()
            model.advance(1)
            model.lgca.nodes, model.lgca.w = nodes.copy(), places[1]  # far from the start of the next solve
            model.advance(1)
            fields.append(_field(model).copy())
        for own in fields[1:]:
            np.testing.assert_allclose(own, fields[0], rtol=0, atol=5e-6 * fields[0].max(), err_msg=f"rate {rate}")
