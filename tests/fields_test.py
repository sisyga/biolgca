"""Fields updated by the pde operator: the Laplacian, boundaries, solvers and the coupling to cells."""

import copy
import decimal
import gc
import importlib.util
import json
import re
import subprocess
import sys
import warnings

import jsonschema
import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.integrate import solve_ivp

from lgca import get_lgca
from lgca.fields import FieldSolverError, PDESpec, laplacian, reaction
from lgca.model import (
    AnalysisSpec,
    ModelSpec,
    SpaceSpec,
    StateSpec,
    TimeSpec,
    build_model,
    describe_model_graph,
    load_model_spec,
    load_model_spec_schema,
    run_model,
    save_model_spec,
)
from lgca.pipeline import (
    InteractionPipelineSpec,
    ReorientationSpec,
    ReorientationTermSpec,
)
from lgca.simulation import FieldRecorder, Schedule, estimate_recording_bytes
from tests.combinations import pairwise

HAVE_PYAMG = importlib.util.find_spec("pyamg") is not None
needs_pyamg = pytest.mark.skipif(not HAVE_PYAMG, reason="pyamg has no wheels for Python 3.14 yet")
AMG = pytest.param("amg", marks=needs_pyamg)

GEOMETRIES = {"lin": 20, "square": (10, 8), "hex": (10, 8), "cubic": (6, 5, 4), "moore": (6, 5, 4)}
FAMILIES = {"classical": {}, "nove": {"volume_exclusion": False, "capacity": 10},
            "ib": {"identity_based": True},
            "nove_ib": {"identity_based": True, "volume_exclusion": False, "capacity": 10}}


def _coordinates(lgca):
    names = ("xcoords", "ycoords", "zcoords")[:len(lgca.dims)]
    return [np.asarray(getattr(lgca, name), dtype=float) for name in names]


def _build(operators, *, geometry="square", dims=(10, 8), boundary="reflecting", fields=None, steps=1,
           seed=1, observers=(), propagation=False, **state):
    if "nodes" not in state:
        state.setdefault("density", 0.0)
    return build_model(ModelSpec(
        space=SpaceSpec(geometry=geometry, dims=dims, boundary=boundary),
        state=StateSpec(fields={"u": 0.0} if fields is None else fields, **state),
        time=TimeSpec(steps=steps, seed=seed),
        dynamics=InteractionPipelineSpec(operators=operators, propagation=propagation),
        analysis=AnalysisSpec(observers=list(observers))))


def _field(compiled, name="u"):
    return compiled.lgca.__dict__[name][compiled.lgca.nonborder]


# ------------------------------------------------------------------ Laplacian

@pytest.mark.parametrize("geometry", GEOMETRIES)
def test_laplacian_is_exact_for_quadratics(geometry):
    lgca = get_lgca(geometry=geometry, dims=GEOMETRIES[geometry], bc="reflecting", density=0,
                    interaction="only_propagation")
    A, _ = laplacian(lgca)
    coordinates = _coordinates(lgca)
    square = sum(x**2 for x in coordinates)
    inner = np.ones(lgca.dims, dtype=bool)  # nodes whose neighbours are all inside
    for axis in range(len(lgca.dims)):
        index = [slice(None)] * len(lgca.dims)
        for edge in (0, -1):
            index[axis] = edge
            inner[tuple(index)] = False
    result = (A @ square.ravel()).reshape(lgca.dims)
    np.testing.assert_allclose(result[inner], 2 * len(lgca.dims), rtol=1e-12)
    if len(lgca.dims) > 1:  # a mixed term has no Laplacian
        mixed = coordinates[0] * coordinates[1]
        np.testing.assert_allclose((A @ mixed.ravel()).reshape(lgca.dims)[inner], 0, atol=1e-10)


@pytest.mark.parametrize("geometry", GEOMETRIES)
@pytest.mark.parametrize("boundary", ["periodic", "reflecting"])
def test_laplacian_is_symmetric_and_conserves(geometry, boundary):
    lgca = get_lgca(geometry=geometry, dims=GEOMETRIES[geometry], bc=boundary, density=0,
                    interaction="only_propagation")
    A, source = laplacian(lgca)
    assert abs(A - A.T).max() == 0
    np.testing.assert_allclose(np.asarray(A.sum(axis=0)).ravel(), 0, atol=1e-12)
    assert not source.any()


def _channel(geometry, dims):
    return get_lgca(geometry=geometry, dims=dims, bc="reflecting", density=0, interaction="only_propagation")


@pytest.mark.parametrize("geometry, dims, axis", [
    ("moore", (3, 4, 30), 2), ("moore", (30, 1, 5), 0), ("hex", (4, 30), 1), ("hex", (5, 31), 1), ("hex", (30, 5), 0),
    ("hex", (30, 1), 0), ("square", (3, 30), 1), ("cubic", (30, 3, 4), 0)])
def test_a_field_spreads_along_no_flux_walls_as_fast_as_elsewhere(geometry, dims, axis):
    """The slowest mode cos(π x / L) along a narrow channel decays at D k², with the eigenvalue of the 1D lattice."""
    lgca = _channel(geometry, dims)
    A, _ = laplacian(lgca)
    n, spacing = dims[axis], np.sqrt(3) / 2 if geometry == "hex" and axis == 1 else 1.0
    slowest = np.sort(np.linalg.eigvalsh(-A.toarray()))[1]  # after the constant
    # (at the ends of a hexagonal channel along x, every second row is half a node further)
    np.testing.assert_allclose(slowest, (2 - 2 * np.cos(np.pi / n)) / spacing**2,
                               rtol=0.02 if geometry == "hex" else 1e-9)


@pytest.mark.parametrize("geometry, dims, axis", [("moore", (3, 3, 40), 2), ("hex", (4, 41), 1), ("hex", (40, 4), 0),
                                                  ("square", (3, 40), 1)])
def test_a_flow_carries_a_field_along_no_flux_walls_at_its_velocity(geometry, dims, axis):
    lgca = _channel(geometry, dims)
    x = np.asarray([lgca.xcoords, lgca.ycoords, getattr(lgca, "zcoords", None)][axis], dtype=float)
    u0 = np.exp(-((x - x.max() / 3) / 3)**2)
    velocity = [0.0] * len(dims)
    velocity[axis] = 0.1
    model = build_model(ModelSpec(
        space=SpaceSpec(geometry=geometry, dims=dims, boundary="reflecting"),
        state=StateSpec(density=0, fields={"u": u0}),
        dynamics=InteractionPipelineSpec(operators=[PDESpec(field="u", advection=velocity)]), time=TimeSpec(steps=40)))
    model.run(showprogress=False)
    u = np.asarray(model.lgca.u)[model.lgca.nonborder]
    np.testing.assert_allclose(u.sum(), u0.sum())
    np.testing.assert_allclose((u * x).sum() / u.sum() - (u0 * x).sum() / u0.sum(), 40 * 0.1, rtol=0.01)


def test_fixed_values_enter_as_a_source():
    lgca = get_lgca(geometry="square", dims=(3, 3), bc="reflecting", density=0, interaction="only_propagation")
    A, source = laplacian(lgca, {"x-": {"value": 2.0}, "y+": {"value": 1.0}})
    constant = np.full(9, 1.0)
    # with the field equal to the fixed values' mean nothing but the edges contribute
    result = (A @ constant + source).reshape(3, 3)
    np.testing.assert_allclose(result[0], [1, 1, 1])  # x- neighbours hold 2, the field 1
    np.testing.assert_allclose(result[1:, :], 0)


def test_steady_state_with_fixed_values_converges_at_second_order():
    """c'' = (k / D) c with c = 1 beyond both ends: the discrete solution against the cosh profile."""
    errors = []
    for length in (20, 40, 80):
        lam = 4.0 / length  # the same continuous problem on every lattice
        lgca = get_lgca(geometry="lin", dims=length, bc="reflecting", density=0, interaction="only_propagation")
        A, source = laplacian(lgca, {"value": 1.0})
        c = spla.spsolve((A - lam**2 * sp.identity(length)).tocsc(), -source)
        x = np.arange(length)
        middle = (length - 1) / 2
        exact = np.cosh(lam * (x - middle)) / np.cosh(lam * (middle + 1))
        errors.append(np.abs(c - exact).max())
    ratios = np.array(errors[:-1]) / np.array(errors[1:])
    assert np.all(ratios > 3.8), errors


# ------------------------------------------------------------------ solvers

SOLVERS = [("implicit", {}), ("implicit", {"backend": "cg"}), ("implicit", {"backend": "direct"}),
           ("explicit", {}), ("explicit", {"method": "BDF"})]


@pytest.mark.parametrize("solver, options, geometry, boundary", [
    (solver, options, geometry, boundary)
    for (solver, options), geometry, boundary in pairwise(SOLVERS, list(GEOMETRIES), ["periodic", "reflecting"])])
def test_diffusion_conserves_the_total(geometry, boundary, solver, options):
    rng = np.random.default_rng(3)
    initial = rng.random(GEOMETRIES[geometry] if geometry != "lin" else (GEOMETRIES[geometry],))
    compiled = _build([PDESpec(field="u", diffusion=0.7, solver=solver, solver_options=options)],
                      geometry=geometry, dims=GEOMETRIES[geometry], boundary=boundary, fields={"u": initial})
    for _ in range(3):
        compiled.step()
    c = _field(compiled)
    assert c.sum() == pytest.approx(initial.sum(), rel=1e-6 if options.get("backend") == "cg" else 1e-12)
    assert c.std() < initial.std()


@pytest.mark.parametrize("substeps", [1, 4])
def test_implicit_decay_is_the_discrete_exponential(substeps):
    compiled = _build([PDESpec(field="u", decay=0.3, solver_options={"substeps": substeps})],
                      fields={"u": 2.0})
    for _ in range(3):
        compiled.step()
    np.testing.assert_allclose(_field(compiled), 2.0 * (1 + 0.3 / substeps) ** (-3 * substeps), rtol=1e-14)


def test_explicit_decay_follows_the_exponential():
    compiled = _build([PDESpec(field="u", decay=0.3, solver="explicit", solver_options={"rtol": 1e-8,
                                                                                        "atol": 1e-12})],
                      fields={"u": 2.0})
    for _ in range(3):
        compiled.step()
    np.testing.assert_allclose(_field(compiled), 2.0 * np.exp(-0.9), rtol=1e-7)


def test_implicit_approaches_the_explicit_solution_with_substeps():
    initial = np.zeros((20, 20))
    initial[10, 10] = 100.0
    results = {}
    for name, solver, options in [("reference", "explicit", {"rtol": 1e-9, "atol": 1e-12,
                                                             "warn_evaluations": 10_000}),
                                  ("one", "implicit", {}), ("many", "implicit", {"substeps": 16})]:
        compiled = _build([PDESpec(field="u", diffusion=0.5, decay=0.05, solver=solver, solver_options=options)],
                          dims=(20, 20), fields={"u": initial})
        compiled.step()
        results[name] = _field(compiled)
    one = np.abs(results["one"] - results["reference"]).max()
    many = np.abs(results["many"] - results["reference"]).max()
    assert many < one / 8  # first order in time: 16 substeps, about 16 times smaller


def test_implicit_long_time_limit_is_the_steady_state():
    compiled = _build([PDESpec(field="u", diffusion=2.0, decay=0.1, boundary={"value": 1.0},
                               solver_options={"substeps": 1})], geometry="lin", dims=30)
    for _ in range(400):
        compiled.step()
    A, source = laplacian(compiled.lgca, {"value": 1.0})
    steady = spla.spsolve((2.0 * A - 0.1 * sp.identity(30)).tocsc(), -2.0 * source)
    np.testing.assert_allclose(_field(compiled), steady, rtol=1e-10)


def test_implicit_stays_non_negative_under_strong_uptake():
    nodes = np.zeros((20, 20, 5), dtype=bool)
    nodes[5:15, 5:15] = True
    compiled = _build([PDESpec(field="u", diffusion=5.0, cells=[{"uptake": 50.0}],
                               solver_options={"backend": "cg"})],
                      dims=(20, 20), fields={"u": 1.0}, nodes=nodes, restchannels=1)
    for _ in range(5):
        compiled.step()
    c = _field(compiled)
    assert c.min() >= 0 and c[10, 10] < 1e-6


def test_explicit_solver_warns_when_the_field_is_too_fast():
    compiled = _build([PDESpec(field="u", diffusion=200.0, solver="explicit")], dims=(10, 10),
                      fields={"u": np.random.default_rng(0).random((10, 10))})
    with pytest.warns(UserWarning, match="solver='implicit' is faster"):
        compiled.step()
    assert compiled.metadata["fields"]["u"]["max_rhs_evaluations"] > 200


def test_negative_explicit_values_are_an_error():
    compiled = _build([PDESpec(field="u", decay=40.0, solver="explicit",
                               solver_options={"method": "RK23", "rtol": 0.5, "atol": 1e-9})],
                      geometry="lin", dims=10, fields={"u": 1.0})
    with pytest.raises(RuntimeError, match="negative values"):
        compiled.step()


@pytest.mark.parametrize("parameters,message", [
    ({"solver": "explicit", "solver_options": {"method": "LSODA"}}, "LSODA"),
    ({"solver": "steady", "solver_options": {"substeps": 2}}, "do not apply"),
    ({"solver_options": {"method": "RK45"}}, "do not apply"),
    ({"diffusion": -1.0}, "non-negative"),
    ({"cells": [{"uptake": 1.0, "production": 1.0}]}, "exactly one"),
    ({"cells": [{"uptake": 1.0, "n": 2}]}, "saturation"),
    ({"cells": [{"uptake": "rate"}]}, "identity-based"),
    ({"boundary": "periodic"}, "needs a periodic lattice"),
    ({"boundary": {"x-": "open"}}, "no_flux"),
])
def test_invalid_parameters_are_explained(parameters, message):
    with pytest.raises(ValueError, match=message):
        _build([{"name": "pde", "parameters": {"field": "u", **parameters}}])


def test_periodic_lattice_needs_a_periodic_field_and_sides_need_a_simple_lattice():
    with pytest.raises(ValueError, match="must be periodic"):
        _build([PDESpec(field="u", boundary="no_flux")], boundary="periodic")
    with pytest.raises(ValueError, match="per side"):
        _build([PDESpec(field="u", boundary={"x-": {"value": 1.0}})], geometry="hex")
    with pytest.raises(ValueError, match="not a field"):
        _build([PDESpec(field="oxygen")])


@pytest.mark.parametrize("value", [np.inf, np.nan, None, "abc", 2.5, True, 0, -1])
@pytest.mark.parametrize("option", ["substeps", "max_iterations"])
def test_integer_solver_options_are_explained(option, value):
    with pytest.raises(ValueError, match=rf"solver_options {option} must be a positive integer, got {value!r}"):
        _build([PDESpec(field="u", decay=1.0, solver_options={option: value})])


@pytest.mark.parametrize("geometry, dims, factored", [
    ("lin", 20_001, True),  # the sparse LU of a 1D lattice stays small: factor once
    ("cubic", (20, 20, 20), False),  # 8000 nodes in 3D: about 10^7 LU entries, and CG is faster per step
])
def test_auto_backend_factors_a_constant_field_while_sparse_lu_is_cheap(monkeypatch, geometry, dims, factored):
    from lgca import fields

    factorizations = []
    splu = fields.spla.splu
    monkeypatch.setattr(fields.spla, "splu", lambda matrix: factorizations.append(matrix.shape) or splu(matrix))
    compiled = _build([PDESpec(field="u", diffusion=1, decay=1)], geometry=geometry, dims=dims,
                      fields={"u": 1.0})
    compiled.step()
    compiled.step()
    assert len(factorizations) == int(factored)
    # the statistics name the route the solves took
    assert compiled.metadata["fields"]["u"]["backend"] == ("direct" if factored else "cg")
    np.testing.assert_allclose(_field(compiled), 0.25, rtol=1e-5)


@pytest.mark.parametrize("amg", [False, pytest.param(True, marks=needs_pyamg)])
def test_the_steady_solver_factors_a_constant_3d_field_once(monkeypatch, amg):
    from lgca import fields

    if not amg:
        monkeypatch.setattr(fields, "_pyamg", lambda: None)
    factorizations = []
    splu = fields.spla.splu
    monkeypatch.setattr(fields.spla, "splu", lambda matrix: factorizations.append(matrix.shape) or splu(matrix))
    # 6400 nodes, above the 3D limit of implicit steps: a steady matrix is ill-conditioned, and reusing its
    # factors is faster than multigrid iterations in every step
    compiled = _build([PDESpec(field="u", diffusion=1, decay=1, production=1, solver="steady")],
                      geometry="cubic", dims=(20, 20, 16))
    compiled.step()
    compiled.step()
    assert len(factorizations) == 1
    assert compiled.metadata["fields"]["u"]["backend"] == "direct"
    np.testing.assert_allclose(_field(compiled), 1.0)


def test_a_pde_operator_object_that_has_run_can_be_copied_for_the_runs_of_a_sweep():
    from lgca.plugins import create_plugin
    from lgca.study import sweep

    def model(pde):
        return ModelSpec(space=SpaceSpec(geometry="square", dims=(10, 10)), time=TimeSpec(steps=3, seed=1),
                         state=StateSpec(density=0.3, fields={"u": 0.0}),
                         dynamics=InteractionPipelineSpec(operators=[
                             pde, {"name": "chemotaxis", "parameters": {"field": "u", "beta": 2.0}}]))

    spec = model(create_plugin("pde", {"field": "u", "diffusion": 0.5, "decay": 0.1, "cells": [{"production": 1.0}]}))
    fresh = sweep(spec, seeds=[1, 2], n_jobs=2, backend="threads", showprogress=False)
    ran = run_model(spec, showprogress=False).pipeline.operators[0]  # it holds the LU factors of its matrix
    again = sweep(model(ran), seeds=[1, 2], n_jobs=2, backend="threads", showprogress=False)
    assert again.population.tolist() == fresh.population.tolist()


@pytest.mark.parametrize("solver, options, cells", [
    ("implicit", {}, [{"production": 1.0}]),  # LU factors, which cannot be copied
    ("steady", {}, [{"production": 1.0}]),
    ("explicit", {}, [{"production": 1.0}]),  # statistics that add up over the calls
    pytest.param("steady", {"backend": "amg"}, [{"production": 1.0}, {"uptake": 0.2}], marks=needs_pyamg),
])
def test_a_pde_operator_that_has_run_serves_as_template_for_a_new_model(solver, options, cells):
    from lgca.plugins import create_plugin

    parameters = {"field": "u", "diffusion": 0.5, "decay": 0.1, "cells": cells, "solver": solver,
                  "solver_options": options}

    def build(pde, dims):
        return _build([pde, {"name": "random_walk"}], dims=dims, density=0.3, seed=4, propagation=True)

    template = create_plugin("pde", parameters)
    first = build(template, (10, 10))
    for _ in range(3):
        first.step()
    ran = first.pipeline.operators[0]  # with the matrices, solver caches and statistics of the first model
    second, fresh = build(ran, (12, 8)), build(create_plugin("pde", parameters), (12, 8))
    # the template in the second model's spec leaves out the matrices, which only take memory there
    assert hasattr(ran, "laplacian") and not hasattr(second.spec.dynamics.operators[0], "laplacian")
    assert hasattr(copy.deepcopy(ran), "_A")  # a plain copy, e.g. of a model that runs, keeps them
    for _ in range(2):
        second.step()
        fresh.step()
    np.testing.assert_array_equal(_field(second), _field(fresh))
    assert second.metadata["fields"]["u"] == fresh.metadata["fields"]["u"]  # counted from its first step
    # the first model steps on with its own operator, and the object in its spec never ran
    reference = build(create_plugin("pde", parameters), (10, 10))
    for _ in range(4):
        reference.step()
    first.step()
    np.testing.assert_array_equal(_field(first), _field(reference))
    assert first.metadata["fields"]["u"] == reference.metadata["fields"]["u"]
    assert template.statistics == {"solver": solver, "calls": 0} and not hasattr(template, "laplacian")


@needs_pyamg
def test_multigrid_solves_repeat_whatever_numpys_global_generator_did():
    fields = []
    for global_seed in (1, 2):
        np.random.seed(global_seed)
        compiled = _build([PDESpec(field="u", diffusion=1, production=1, cells=[{"uptake": 0.2}], solver="steady",
                                   solver_options={"backend": "amg"})], dims=(22, 22), density=0.3, seed=5)
        compiled.step()
        fields.append(_field(compiled).copy())
    np.testing.assert_array_equal(*fields)
    # the global generator continues as if the hierarchy had not been built
    np.random.seed(3)
    expected = np.random.rand()
    np.random.seed(3)
    _build([PDESpec(field="u", diffusion=1, production=1, cells=[{"uptake": 0.2}], solver="steady",
                    solver_options={"backend": "amg"})], dims=(22, 22), density=0.3, seed=5)
    assert np.random.rand() == expected


def test_every_failed_field_update_is_counted():
    compiled = _build([PDESpec(field="u", production=1e308, decay=1e-10)], fields={"u": 1e308})
    with np.errstate(over="ignore"), pytest.raises(RuntimeError, match="non-finite"):
        compiled.step()
    statistics = compiled.metadata["fields"]["u"]
    assert statistics["failures"] == 1 and statistics["failure_kinds"] == {"non_finite": 1}


@reaction(name="test_stiff_loss")
def _stiff_loss_reaction(state, c, rate=1e3):
    return 1.0, rate * state.density


@pytest.mark.parametrize("terms", [{"cells": [{"uptake": 100.0, "saturation": 0.01}]},
                                   {"reactions": [{"name": "test_stiff_loss"}]}])
def test_bdf_and_radau_get_the_jacobian_of_the_terms_that_depend_on_the_field(terms):
    nodes = np.zeros((50, 3), dtype=int)
    nodes[::2, 2] = 1  # a resting cell on every other node: the field stays uneven
    fields, evaluations = {}, {}
    for method in ("RK45", "BDF", "Radau"):
        options = {"method": method, "warn_evaluations": 10**9}
        compiled = _build([PDESpec(field="u", diffusion=1.0, **terms, solver="explicit", solver_options=options)],
                          geometry="lin", dims=50, fields={"u": 2.0}, nodes=nodes, restchannels=1,
                          volume_exclusion=False)
        compiled.step()
        fields[method] = _field(compiled)
        evaluations[method] = compiled.metadata["fields"]["u"]["rhs_evaluations"]
    # with only the linear part as their Jacobian, BDF needed about 3000 to 40 000 evaluations and Radau
    # 10 000 to 100 000
    assert evaluations["BDF"] < 1000 and evaluations["Radau"] < 1000
    assert fields["RK45"].min() > 1e-5 and fields["RK45"].max() > 0.1
    # within ten times the solvers' tolerances (rtol 1e-4, atol 1e-6)
    np.testing.assert_allclose(fields["BDF"], fields["RK45"], rtol=1e-3, atol=1e-5)
    np.testing.assert_allclose(fields["Radau"], fields["RK45"], rtol=1e-3, atol=1e-5)


# ------------------------------------------------------------------ steady solver

def _disc(size):
    nodes = np.zeros((size, size, 5), dtype=bool)
    x, y = np.meshgrid(np.arange(size), np.arange(size), indexing="ij")
    nodes[(x - size / 2) ** 2 + (y - size / 2) ** 2 < (size / 4) ** 2] = True
    return nodes


def _steady_residual(compiled, diffusion, decay, uptake=0.0, saturation=None, production=0.0):
    """D Δc + b - decay c - uptake(c) + P at every node, from the field the model stores."""
    lgca = compiled.lgca
    c = _field(compiled).ravel()
    pde = next(operator for operator in compiled.pipeline.operators if operator.name == "pde")
    A, source = laplacian(lgca, pde.boundary)
    n = _counts(compiled).sum(axis=(-2, -1)).ravel()
    taken = uptake * n * (c if saturation is None else c / (saturation + c))
    return diffusion * (A @ c + source) - decay * c - taken + production


@pytest.mark.parametrize("backend", ["auto", "direct", "cg", AMG])
@pytest.mark.parametrize("saturation", [None, 0.2])
def test_steady_solves_the_equation(backend, saturation):
    term = {"uptake": 0.3} if saturation is None else {"uptake": 0.3, "saturation": saturation}
    compiled = _build([PDESpec(field="u", diffusion=4.0, decay=0.01, cells=[term], boundary={"value": 1.0},
                               solver="steady", solver_options={"backend": backend, "rtol": 1e-10})],
                      dims=(30, 30), nodes=_disc(30), restchannels=1, fields={"u": 0.0})
    # solved when built, before any step
    residual = _steady_residual(compiled, 4.0, 0.01, 0.3, saturation)
    assert np.abs(residual).max() < 1e-7
    assert _field(compiled).min() >= 0 and _field(compiled)[15, 15] < 0.5


@pytest.mark.parametrize("geometry", GEOMETRIES)
def test_steady_backends_agree_on_every_lattice(geometry):
    dims = GEOMETRIES[geometry]
    results = []
    for backend in ("direct", "cg") + (("amg",) if HAVE_PYAMG else ()):
        compiled = _build([PDESpec(field="u", diffusion=2.0, cells=[{"uptake": 0.5}, {"production": 0.2}],
                                   solver="steady", solver_options={"backend": backend, "rtol": 1e-10})],
                          geometry=geometry, dims=dims, density=1.0, restchannels=1, seed=2)
        results.append(_field(compiled))
    for result in results[1:]:
        np.testing.assert_allclose(result, results[0], rtol=1e-7, atol=1e-10)


def test_steady_point_source_matches_the_fft_solution():
    """Periodic square lattice: D Δc - k c + P δ = 0, solved in Fourier space with the same stencil."""
    size, D, k = 32, 1.5, 0.02
    source = np.zeros((size, size))
    source[5, 9] = 2.0
    compiled = _build([PDESpec(field="u", diffusion=D, decay=k, production="source", solver="steady",
                               solver_options={"rtol": 1e-12})],
                      dims=(size, size), boundary="periodic", fields={"u": 0.0, "source": source})
    q = 2 * np.pi * np.fft.fftfreq(size)
    symbol = D * (2 * np.cos(q)[:, None] + 2 * np.cos(q)[None, :] - 4) - k
    exact = np.real(np.fft.ifft2(np.fft.fft2(-source) / symbol))
    np.testing.assert_allclose(_field(compiled), exact, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("solver", ["implicit", "explicit"])
def test_steady_is_the_long_time_limit(solver):
    def model(solver, **options):
        return _build([PDESpec(field="u", diffusion=1.0, decay=0.05, cells=[{"uptake": 0.2}],
                               boundary={"value": 1.0}, solver=solver, solver_options=options)],
                      dims=(16, 16), nodes=_disc(16), restchannels=1, fields={"u": 1.0})
    steady = model("steady", rtol=1e-12)
    transient = model(solver, **({"substeps": 1, "rtol": 1e-12} if solver == "implicit" else
                                 {"rtol": 1e-8, "atol": 1e-12}))
    for _ in range(300):
        transient.step()
    # the explicit solver controls the error of each step, so 300 steps may add up to a little more than rtol
    np.testing.assert_allclose(_field(transient), _field(steady), rtol=1e-8 if solver == "implicit" else 1e-7)


@needs_pyamg
def test_steady_reuses_the_multigrid_hierarchy():
    turnover = {"name": "birth_death", "parameters": {"birth_rate": 0.1, "death_rate": 0.1}}
    compiled = _build([turnover,  # the cells change every step, and the pde sees them as they are after it
                       PDESpec(field="u", diffusion=1.0, decay=0.001, cells=[{"uptake": 0.05}],
                               boundary={"value": 1.0}, solver="steady", solver_options={"backend": "amg"})],
                      dims=(60, 60), nodes=_disc(60), restchannels=1, fields={"u": 1.0})
    for _ in range(20):
        compiled.step()
        residual = _steady_residual(compiled, 1.0, 0.001, 0.05)
        assert np.abs(residual).max() < 1e-5
    assert 0.01 < _field(compiled).min() < 0.5
    statistics = compiled.metadata["fields"]["u"]
    assert statistics["amg_setups"] < 10  # the matrix changes every step; the hierarchy is kept most of the time
    assert statistics["calls"] == 20


def test_steady_without_pyamg(monkeypatch):
    import lgca.fields
    monkeypatch.setattr(lgca.fields, "_pyamg", lambda: None)
    with pytest.raises(ValueError, match="needs pyamg"):
        _build([PDESpec(field="u", decay=1.0, solver="steady", solver_options={"backend": "amg"})])
    small = _build([PDESpec(field="u", diffusion=1.0, decay=0.1, cells=[{"uptake": 0.2}], solver="steady")],
                   density=1.0, restchannels=1)
    assert small.metadata["fields"]["u"]["backend"] == "direct"
    monkeypatch.setattr(lgca.fields, "_DIRECT_LIMIT", 10)
    large = _build([PDESpec(field="u", diffusion=1.0, decay=0.1, cells=[{"uptake": 0.2}], solver="steady")],
                   density=1.0, restchannels=1)
    assert large.metadata["fields"]["u"]["backend"] == "cg"
    np.testing.assert_allclose(_field(large), _field(small), rtol=1e-5)


def test_steady_without_pyamg_does_not_factor_the_matrices_of_3d_cells_in_every_step(monkeypatch):
    # the cells change the matrix every step; one sparse LU per solve took 1.8 s at 27^3, CG 15 ms
    import lgca.fields
    monkeypatch.setattr(lgca.fields, "_pyamg", lambda: None)
    factorizations = []
    splu = lgca.fields.spla.splu
    monkeypatch.setattr(lgca.fields.spla, "splu",
                        lambda matrix: factorizations.append(matrix.shape) or splu(matrix))
    pde = dict(field="u", diffusion=1.0, cells=[{"uptake": 0.2}], boundary={"value": 1.0}, solver="steady")
    turnover = {"name": "birth_death", "parameters": {"birth_rate": 0.2, "death_rate": 0.2}}
    auto, direct = (_build([turnover, PDESpec(**pde, solver_options=options)], geometry="cubic", dims=(8, 8, 8),
                           density=1.0, restchannels=1, fields={"u": 1.0})
                    for options in ({}, {"backend": "direct"}))
    factorizations.clear()  # the forced model's solve at build
    for _ in range(3):
        auto.step()
    assert auto.metadata["fields"]["u"]["backend"] == "cg"
    assert factorizations == []
    for _ in range(3):
        direct.step()
    assert len(factorizations) == 3  # forced, it still factors every matrix
    np.testing.assert_allclose(_field(auto), _field(direct), rtol=1e-5)


def test_steady_needs_something_that_removes_the_field():
    with pytest.raises(ValueError, match="no unique steady state"):
        _build([PDESpec(field="u", diffusion=1.0, production=1.0, solver="steady")])
    with pytest.raises(ValueError, match="without diffusion needs decay"):
        _build([PDESpec(field="u", cells=[{"uptake": 1.0}], solver="steady")], density=1.0)
    with pytest.raises(RuntimeError, match="no cells take up the field"):
        _build([PDESpec(field="u", diffusion=1.0, cells=[{"uptake": 1.0}], solver="steady")])  # no cells
    _build([PDESpec(field="u", diffusion=1.0, solver="steady", boundary={"value": 1.0})])  # a fixed value


@pytest.mark.parametrize("production", [0.0, 1.0])
def test_zero_fixed_boundary_removes_the_field_in_a_steady_problem(production):
    size = 9
    compiled = _build([PDESpec(field="u", diffusion=1.0, production=production,
                               solver="steady", boundary={"value": 0.0})],
                      geometry="lin", dims=size, fields={"u": 2.0})
    # Discrete Poisson equation c'' + production = 0, with c[-1] = c[size] = 0.
    x = np.arange(size)
    expected = production * (x + 1) * (size - x) / 2
    np.testing.assert_allclose(_field(compiled), expected, atol=1e-12)
    compiled.step()
    np.testing.assert_allclose(_field(compiled), expected, atol=1e-12)


@reaction(name="test_cell_loss")
def _cell_loss_reaction(state, c, rate=1.0):
    return 1.0, rate * state.density


@pytest.mark.parametrize("nonlinear", ["newton", "picard"])
def test_a_steady_problem_is_called_singular_only_where_nothing_removes_the_field(nonlinear):
    # decay removes the field, but the solution, 1e308 / 1e-10, overflows
    with np.errstate(over="ignore"), pytest.raises(RuntimeError, match="non-finite field values"):
        _build([PDESpec(field="u", production=1e308, decay=1e-10, solver="steady")], geometry="lin", dims=3)
    # without diffusion, nothing removes the field at the nodes without cells
    nodes = np.zeros((4, 3), dtype=int)
    nodes[0, 2] = 1
    with pytest.raises(RuntimeError, match="no unique solution"):
        _build([PDESpec(field="u", reactions=[{"name": "test_cell_loss"}], solver="steady",
                        solver_options={"backend": "direct", "nonlinear": nonlinear})],
               geometry="lin", dims=4, nodes=nodes, restchannels=1, volume_exclusion=False)


# ------------------------------------------------------------------ boundaries and ghost nodes

@pytest.mark.parametrize("boundary,geometry,lattice", [
    ("no_flux", "square", "reflecting"), ({"value": 3.0}, "square", "reflecting"),
    ("periodic", "square", "periodic"), ({"value": 3.0}, "hex", "absorbing"), ("no_flux", "moore", "reflecting")])
def test_ghost_nodes_follow_the_boundary(boundary, geometry, lattice):
    dims = (6, 5, 4) if geometry == "moore" else (6, 4)
    initial = np.random.default_rng(1).random(dims)
    compiled = _build([PDESpec(field="u", diffusion=0.2, boundary=boundary)], geometry=geometry, dims=dims,
                      boundary=lattice, fields={"u": initial})
    for _ in range(2):  # at build time and after steps
        padded = compiled.lgca.u
        interior = padded[compiled.lgca.nonborder]
        if boundary == "periodic":
            expected = np.pad(interior, 1, mode="wrap")
        elif boundary == "no_flux":
            expected = np.pad(interior, 1, mode="edge")
        else:
            expected = np.pad(interior, 1, mode="constant", constant_values=3.0)
        np.testing.assert_array_equal(padded, expected)
        compiled.step()


def _padded(interior, boundary, lattice):
    if boundary == "periodic" or boundary is None and lattice == "periodic":
        return np.pad(interior, 1, mode="wrap")
    if boundary in ("no_flux", None):  # a field without pde: the values at the edge beyond a wall
        return np.pad(interior, 1, mode="edge")
    return np.pad(interior, 1, mode="constant", constant_values=boundary["value"])


@pytest.mark.parametrize("boundary,geometry,lattice", [
    ("no_flux", "square", "reflecting"), ({"value": 3.0}, "square", "reflecting"),
    ("periodic", "square", "periodic"), ({"value": 3.0}, "hex", "absorbing"), ("no_flux", "moore", "reflecting"),
    (None, "square", "periodic"), (None, "hex", "periodic"), (None, "lin", "reflecting")])  # None: no pde
def test_a_rule_that_writes_the_field_keeps_the_ghost_nodes_of_its_boundary(boundary, geometry, lattice):
    # before, the ghost nodes took the values at the edge until the pde ran again, and so did a field
    # without pde on a periodic lattice: the gradient at the edge that later rules saw was wrong
    from lgca import interaction

    dims = {"moore": (6, 5, 4), "lin": 8}.get(geometry, (6, 4))
    sensed = []

    @interaction(kind="field", families="classical", name="ghost_test.rewrite")
    def rewrite(state):  # the same values: only the ghost nodes could change
        state.set_field("u", state.field("u"))

    @interaction(kind="field", families="classical", name="ghost_test.sense")
    def sense(state):
        sensed.append(state.gradient("u"))

    pde = [] if boundary is None else [PDESpec(field="u", diffusion=0.2, boundary=boundary)]
    compiled = _build([*pde, rewrite(), sense()], geometry=geometry, dims=dims, boundary=lattice,
                      fields={"u": np.random.default_rng(1).random(dims)})
    lgca = compiled.lgca
    np.testing.assert_array_equal(lgca.u, _padded(lgca.u[lgca.nonborder], boundary, lattice))  # as built
    for _ in range(2):
        compiled.step()
        expected = _padded(lgca.u[lgca.nonborder], boundary, lattice)
        np.testing.assert_array_equal(lgca.u, expected)
        np.testing.assert_array_equal(sensed[-1], lgca.gradient(expected)[lgca.nonborder])


def test_a_field_whose_pde_is_removed_takes_the_ghost_nodes_of_the_lattice():
    compiled = _build([PDESpec(field="u", diffusion=0.2, boundary={"value": 3.0})], dims=(6, 4),
                      fields={"u": np.random.default_rng(1).random((6, 4)), "v": 1.0})
    compiled.step()
    compiled.reconfigure({"dynamics.operators": [PDESpec(field="v", decay=0.1)]})
    lgca = compiled.lgca
    np.testing.assert_array_equal(lgca.u, np.pad(lgca.u[lgca.nonborder], 1, mode="edge"))


def test_linear_profile_between_fixed_values_gives_an_even_gradient():
    compiled = _build([PDESpec(field="u", diffusion=50.0, boundary={"x-": {"value": 1.0}, "x+": {"value": 0.0}})],
                      dims=(10, 4))
    for _ in range(50):
        compiled.step()
    from lgca.lattice_state import LatticeState
    gradient = LatticeState(compiled.lgca).gradient("u")
    np.testing.assert_allclose(gradient[..., 0], -1 / 11, rtol=1e-6)  # also at the edges
    np.testing.assert_allclose(gradient[..., 1], 0, atol=1e-10)


# ------------------------------------------------------------------ coupling to cells

def _counts(compiled):
    from lgca.lattice_state import LatticeState
    return LatticeState(compiled.lgca).counts


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("geometry", ["lin", "hex", "cubic"])
def test_uptake_and_production_per_cell(family, geometry):
    dims = GEOMETRIES[geometry]
    uptake = _build([PDESpec(field="u", cells=[{"uptake": 0.2}])], geometry=geometry, dims=dims,
                    fields={"u": 1.0}, density=1.5, restchannels=1, **FAMILIES[family])
    n = _counts(uptake).sum(axis=(-2, -1))
    uptake.step()
    np.testing.assert_allclose(_field(uptake), 1 / (1 + 0.2 * n), rtol=1e-12)
    explicit = _build([PDESpec(field="u", cells=[{"production": 0.5}], solver="explicit")], geometry=geometry,
                      dims=dims, density=1.5, restchannels=1, **FAMILIES[family])
    n = _counts(explicit).sum(axis=(-2, -1))
    explicit.step()
    np.testing.assert_allclose(_field(explicit), 0.5 * n, rtol=1e-12)


@pytest.mark.parametrize("volume_exclusion", [True, False])
def test_species_and_channels_select_the_cells(volume_exclusion):
    rng = np.random.default_rng(2)
    nodes = rng.integers(0, 2 if volume_exclusion else 3, size=(12, 10, 2, 5))
    nodes = nodes.astype(bool) if volume_exclusion else nodes
    terms = [{"production": 1.0, "species": 1}, {"production": 10.0, "channels": "rest"},
             {"production": 100.0, "species": [0], "channels": "velocity"}]
    compiled = _build([PDESpec(field="u", cells=terms)], dims=(12, 10), nodes=nodes, restchannels=1,
                      n_species=2, volume_exclusion=volume_exclusion, capacity=None if volume_exclusion else 20)
    compiled.step()
    counts = nodes.astype(int)
    expected = counts[:, :, 1].sum(-1) + 10 * counts[..., 4:].sum((-2, -1)) + 100 * counts[:, :, 0, :4].sum(-1)
    np.testing.assert_allclose(_field(compiled), expected)


@pytest.mark.parametrize("volume_exclusion", [True, False])
def test_rates_can_be_cell_traits(volume_exclusion):
    compiled = _build([PDESpec(field="u", cells=[{"production": "secretion"}])], dims=(8, 8), density=2.0,
                      restchannels=1, identity_based=True, volume_exclusion=volume_exclusion,
                      capacity=None if volume_exclusion else 10, traits={"secretion": 0.0})
    lgca = compiled.lgca
    rates = np.random.default_rng(4).random(len(lgca.props["secretion"]))
    lgca.props["secretion"][:] = rates
    from lgca.lattice_state import LatticeState
    cells = LatticeState(lgca).cells
    expected = np.bincount(cells.index, weights=rates[cells.label], minlength=64).reshape(8, 8)
    assert expected.sum() > 0
    compiled.step()
    np.testing.assert_allclose(_field(compiled), expected, rtol=1e-12)


@pytest.mark.parametrize("solver", ["implicit", "explicit"])
def test_saturating_uptake(solver):
    """Michaelis-Menten uptake at one node: dc/dt = -r n c / (K + c)."""
    nodes = np.zeros((4, 3), dtype=bool)
    nodes[0, :] = True  # three cells at the first node
    options = {"rtol": 1e-10, "atol": 1e-12} if solver == "explicit" else {"rtol": 1e-12, "max_iterations": 50}
    compiled = _build([PDESpec(field="u", cells=[{"uptake": 0.4, "saturation": 0.5}], solver=solver,
                               solver_options=options)],
                      geometry="lin", dims=4, fields={"u": 2.0}, nodes=nodes, restchannels=1)
    compiled.step()
    c = _field(compiled)
    if solver == "explicit":
        reference = solve_ivp(lambda t, y: -1.2 * y / (0.5 + y), (0, 1), [2.0], rtol=1e-12, atol=1e-14).y[0, -1]
        assert c[0] == pytest.approx(reference, rel=1e-8)
    else:  # backward Euler: c = c_old - r n c / (K + c)
        assert c[0] == pytest.approx(2.0 - 1.2 * c[0] / (0.5 + c[0]), rel=1e-10)
    np.testing.assert_allclose(c[1:], 2.0)


def test_the_field_sees_the_cells_as_the_previous_operator_left_them():
    death = {"name": "birth_death", "parameters": {"birth_rate": 0.0, "death_rate": 1.0}}
    secretion = PDESpec(field="u", cells=[{"production": 1.0}])
    before = _build([secretion, death], density=2.0, restchannels=1)
    after = _build([death, secretion], density=2.0, restchannels=1)
    n = _counts(before).sum(axis=(-2, -1))
    before.step()
    after.step()
    np.testing.assert_allclose(_field(before), n)
    np.testing.assert_allclose(_field(after), 0)


def test_chemotaxis_toward_a_secreted_signal_aggregates_the_cells():
    def run(beta):
        compiled = _build([PDESpec(field="signal", diffusion=1.0, decay=0.05, cells=[{"production": 0.1}]),
                           ReorientationSpec(terms=[ReorientationTermSpec(name="chemotaxis", beta=beta,
                                                                          parameters={"field": "signal"})])],
                          dims=(30, 30), fields={"signal": 0.0}, density=0.5, restchannels=1, propagation=True,
                          seed=5)
        for _ in range(60):
            compiled.step()
        density = _counts(compiled).sum(axis=(-2, -1))
        return density.var() / density.mean()  # 1 for independent cells, larger for clusters
    assert run(beta=6.0) > 2 * run(beta=0.0)


def test_production_from_a_map_and_decay():
    source = np.zeros((6, 4))
    source[2, 1] = 3.0
    compiled = _build([PDESpec(field="u", production="source")], dims=(6, 4),
                      fields={"u": 0.0, "source": source})
    compiled.step()
    np.testing.assert_allclose(_field(compiled), source)


# ------------------------------------------------------------------ recording, model files, CLI

def test_field_recorder_records_the_history():
    compiled = _build([PDESpec(field="u", production=1.0)], fields={"u": 0.0, "other": 2.0}, steps=6,
                      observers=[FieldRecorder(["u", "other"], schedule=Schedule(every=3))])
    result = compiled.run(showprogress=False)
    assert result.data["u"].shape == (3, 10, 8)
    np.testing.assert_array_equal(result.data.steps("u"), [0, 3, 6])
    np.testing.assert_allclose(result.data["u"][:, 0, 0], [0, 3, 6])
    np.testing.assert_allclose(result.data["other"], 2.0)
    assert estimate_recording_bytes(compiled.lgca, 6, [FieldRecorder(["u", "other"], Schedule(every=3))]) \
        >= 3 * 2 * 80 * 8


def test_field_recorder_rejects_clashing_names():
    with pytest.raises(ValueError, match="name of a recording"):
        _build([], fields={"population": 1.0}, observers=[FieldRecorder("population")]).run(showprogress=False)
    with pytest.raises(ValueError, match="several FieldRecorders"):
        _build([], observers=[FieldRecorder("u"), FieldRecorder("u")]).run(showprogress=False)


def _secretion_model(tmp_path=None):
    return ModelSpec(
        space=SpaceSpec(geometry="square", dims=(12, 12), boundary="reflecting"),
        state=StateSpec(density=0.5, restchannels=1, fields={"signal": 0.0}),
        time=TimeSpec(steps=4, seed=9),
        dynamics=InteractionPipelineSpec(operators=[
            PDESpec(field="signal", diffusion=1.0, decay=0.1, cells=[{"production": 0.2}],
                    boundary={"x-": {"value": 1.0}, "default": "no_flux"}),
            ReorientationSpec(terms=[ReorientationTermSpec(name="chemotaxis", beta=3.0,
                                                           parameters={"field": "signal"})])]),
        analysis=AnalysisSpec(observers=[FieldRecorder(["signal"], schedule=Schedule(every=2))]))


def test_model_file_round_trip(tmp_path):
    spec = _secretion_model()
    path = save_model_spec(spec, tmp_path / "model.json")
    data = json.loads(path.read_text())
    jsonschema.Draft202012Validator(load_model_spec_schema()).validate(data)
    assert data["model"]["dynamics"]["operators"][0]["name"] == "pde"
    original = run_model(spec, showprogress=False)
    loaded = run_model(load_model_spec(path), showprogress=False)
    np.testing.assert_array_equal(loaded.data["signal"], original.data["signal"])
    np.testing.assert_array_equal(loaded.lgca.nodes, original.lgca.nodes)


def test_schema_rejects_an_invalid_pde():
    spec = _secretion_model()
    validator = jsonschema.Draft202012Validator(load_model_spec_schema())
    from lgca.model import model_spec_to_dict
    data = model_spec_to_dict(spec)
    data["model"]["dynamics"]["operators"][0]["parameters"]["solver"] = "steady-ish"
    assert not validator.is_valid(data)


def test_model_graph_shows_the_written_field():
    graph = describe_model_graph(_secretion_model())
    edges = {(edge["source"], edge["target"]) for edge in graph["edges"]}
    assert ("operator:0:pde", "field:signal") in edges
    assert ("operator:0:pde", "output:nodes") not in edges
    assert ("field:signal", "operator:1:reorientation.boltzmann") in edges


@pytest.mark.needs_processes
def test_cli_writes_the_field_history(tmp_path):
    path = save_model_spec(_secretion_model(), tmp_path / "model.json")
    output = tmp_path / "run"
    result = subprocess.run([sys.executable, "-m", "lgca.cli", "run", str(path), "--output", str(output)],
                            capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    with np.load(output / "measurements.npz", allow_pickle=False) as data:
        np.testing.assert_array_equal(data["field_signal_steps"], [0, 2, 4])
        assert data["field_signal"].shape == (3, 12, 12)
    metadata = json.loads((output / "metadata.json").read_text())
    assert metadata["fields"]["signal"]["calls"] == 4


# ------------------------------------------------------------------ plots

@pytest.mark.filterwarnings("ignore:Animation was deleted without rendering")
def test_field_plots():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from lgca.plots import LatticeAnimation
    from lgca.plotting import animate

    for geometry in ("square", "hex"):
        compiled = _build([PDESpec(field="u", diffusion=0.5, production=0.1)], geometry=geometry, steps=3,
                          observers=[FieldRecorder("u")])
        result = compiled.run(showprogress=False)
        animation = result.lgca.animate_scalarfield(result.data["u"], steps=result.data.steps("u"))
        assert isinstance(animation, LatticeAnimation)
        animation._func(2)
        assert animation._fig.axes[0].get_title() == "Time $k =$2"
        dispatched = animate(result.lgca, "scalarfield", data=result.data["u"])
        assert isinstance(dispatched, LatticeAnimation)
        dispatched._func(1)
        plt.close("all")
    compiled = _build([PDESpec(field="u", diffusion=0.5, production=0.1)], geometry="lin", dims=15, steps=4,
                      observers=[FieldRecorder("u", schedule=Schedule(every=2))])
    result = compiled.run(showprogress=False)
    image = result.lgca.plot_scalarfield(result.data["u"], steps=result.data.steps("u"))
    assert image.get_array().shape == (3, 15)
    line = result.lgca.plot_scalarfield(result.lgca.u)
    assert len(line.get_xdata()) == 15
    plt.close("all")
    del animation, dispatched
    gc.collect()


# ------------------------------------------------------------------ advection

def _inner(lgca):
    """Nodes whose neighbours are all inside the lattice."""
    inner = np.ones(lgca.dims, dtype=bool)
    for axis in range(len(lgca.dims)):
        index = [slice(None)] * len(lgca.dims)
        for edge in (0, -1):
            index[axis] = edge
            inner[tuple(index)] = False
    return inner


def _advection_matrix(lgca, velocity, boundary=None):
    from lgca.fields import _assemble_advection, _parse_boundary

    velocity = np.broadcast_to(velocity, tuple(lgca.dims) + (len(lgca.dims),)).reshape(-1, len(lgca.dims))
    return _assemble_advection(lgca, _parse_boundary(boundary, lgca), velocity)


@pytest.mark.parametrize("geometry", GEOMETRIES)
def test_upwind_advection_is_exact_for_linear_profiles(geometry):
    # -div(v c) = -v·a for c = a·x and a constant v; this also checks that the channels pair with lgca.c
    lgca = get_lgca(geometry=geometry, dims=GEOMETRIES[geometry], bc="reflecting", density=0,
                    interaction="only_propagation")
    rng = np.random.default_rng(5)
    d = len(lgca.dims)
    for _ in range(3):
        a, v = rng.normal(size=d), rng.normal(size=d)
        profile = sum(a_k * x_k for a_k, x_k in zip(a, _coordinates(lgca)))
        M, _ = _advection_matrix(lgca, v)
        result = (M @ profile.ravel()).reshape(lgca.dims)
        np.testing.assert_allclose(result[_inner(lgca)], -v @ a, rtol=1e-10)


@pytest.mark.parametrize("geometry", GEOMETRIES)
@pytest.mark.parametrize("boundary", ["periodic", "reflecting"])
def test_upwind_advection_conserves_and_is_an_m_matrix(geometry, boundary):
    lgca = get_lgca(geometry=geometry, dims=GEOMETRIES[geometry], bc=boundary, density=0,
                    interaction="only_propagation")
    velocity = np.random.default_rng(6).normal(size=tuple(lgca.dims) + (len(lgca.dims),))
    M, source = _advection_matrix(lgca, velocity)
    np.testing.assert_allclose(np.asarray(M.sum(axis=0)).ravel(), 0, atol=1e-12)
    off_diagonal = M - sp.diags(M.diagonal())
    assert off_diagonal.min() >= 0 and M.diagonal().max() <= 0 and not source.any()


def test_fixed_values_flow_in_and_the_field_flows_out():
    lgca = get_lgca(geometry="lin", dims=4, bc="reflecting", density=0, interaction="only_propagation")
    M, source = _advection_matrix(lgca, [0.5], {"x-": {"value": 2.0}, "x+": {"value": 0.0}})
    np.testing.assert_allclose(M.toarray(), [[-0.5, 0, 0, 0], [0.5, -0.5, 0, 0], [0, 0.5, -0.5, 0],
                                             [0, 0, 0.5, -0.5]])
    np.testing.assert_allclose(source, [1.0, 0, 0, 0])


@pytest.mark.parametrize("geometry, dims", [("lin", (240,)), ("square", (240, 3))])
def test_an_advected_pulse_moves_at_v_and_spreads_with_D_plus_half_v(geometry, dims):
    # first-order upwinding adds a diffusion of |v| / 2: the variance grows by (2 D + v) per step
    D, v, steps = 0.5, 0.8, 40
    x = np.arange(dims[0], dtype=float)
    pulse = np.exp(-(x - 60) ** 2 / 50)
    initial = pulse if geometry == "lin" else np.repeat(pulse[:, None], dims[1], axis=1)
    velocity = [v] if geometry == "lin" else [v, 0.0]
    compiled = _build([PDESpec(field="u", diffusion=D, advection=velocity, solver="explicit",
                               solver_options={"rtol": 1e-9, "atol": 1e-12})],
                      geometry=geometry, dims=dims if geometry != "lin" else dims[0], fields={"u": initial})

    def moments(c):
        profile = c if c.ndim == 1 else c[:, 0]
        mass = profile.sum()
        mean = (x * profile).sum() / mass
        return mass, mean, ((x - mean) ** 2 * profile).sum() / mass

    mass, mean, variance = moments(initial)
    for _ in range(steps):
        compiled.step()
    new_mass, new_mean, new_variance = moments(_field(compiled))
    assert new_mass == pytest.approx(mass, rel=1e-9)
    assert new_mean - mean == pytest.approx(v * steps, rel=1e-6)
    assert new_variance - variance == pytest.approx((2 * D + v) * steps, rel=1e-5)


def _advection_residual(compiled, diffusion, decay, velocity, uptake):
    lgca = compiled.lgca
    c = _field(compiled).ravel()
    pde = next(operator for operator in compiled.pipeline.operators if operator.name == "pde")
    A, source = laplacian(lgca, pde.boundary)
    M, inflow = _advection_matrix(lgca, velocity, pde.boundary)
    n = _counts(compiled).sum(axis=(-2, -1)).ravel()
    return diffusion * (A @ c + source) + M @ c + inflow - decay * c - uptake * n * c


@pytest.mark.parametrize("backend", ["auto", "direct", "cg", AMG])
@pytest.mark.parametrize("solver", ["steady", "implicit"])
def test_advection_with_every_backend(backend, solver):
    # supply from the left, carried to the right past a disc of cells that takes it up
    boundary = {"x-": {"value": 1.0}, "x+": {"value": 0.0}, "default": "no_flux"}
    compiled = _build([PDESpec(field="u", diffusion=1.0, decay=0.01, advection=[0.6, 0.2],
                               cells=[{"uptake": 0.3}], boundary=boundary, solver=solver,
                               solver_options={"backend": backend, "rtol": 1e-10})],
                      dims=(30, 30), nodes=_disc(30), restchannels=1)
    if solver == "implicit":  # 400 steps reach the steady state
        for _ in range(400):
            compiled.step()
    residual = _advection_residual(compiled, 1.0, 0.01, [0.6, 0.2], 0.3)
    assert np.abs(residual).max() < (1e-7 if solver == "steady" else 1e-6)
    c = _field(compiled)
    assert c.min() >= 0 and c[25, 15] < c[5, 15]
    statistics = compiled.metadata["fields"]["u"]
    auto = ("amg" if HAVE_PYAMG else "direct") if solver == "steady" else "cg"
    assert statistics["backend"] == {"auto": auto}.get(backend, backend)


@needs_pyamg
def test_saturating_uptake_with_advection():
    boundary = {"x-": {"value": 1.0}, "default": "no_flux"}
    fields = []
    for backend in ("direct", "amg"):
        compiled = _build([PDESpec(field="u", diffusion=1.0, advection=[0.5, 0.0], boundary=boundary,
                                   cells=[{"uptake": 0.3, "saturation": 0.2}], solver="steady",
                                   solver_options={"backend": backend, "rtol": 1e-10, "max_iterations": 60})],
                          dims=(30, 30), nodes=_disc(30), restchannels=1)
        fields.append(_field(compiled))
    np.testing.assert_allclose(fields[1], fields[0], rtol=1e-7, atol=1e-10)


def test_a_velocity_field_is_read_at_every_step():
    size = 16
    y = np.arange(size)
    shear = np.zeros((size, size, 2))
    shear[..., 0] = np.sin(2 * np.pi * y / size)[None, :]  # flow along x that changes sign across y
    initial = np.random.default_rng(8).random((size, size))
    compiled = _build([PDESpec(field="u", diffusion=0.2, advection="flow")], dims=(size, size),
                      boundary="periodic", fields={"u": initial, "flow": shear})
    for _ in range(5):
        compiled.step()
    c = _field(compiled).copy()
    assert c.sum() == pytest.approx(initial.sum(), rel=1e-6)
    assert "flow" in compiled.pipeline.operators[0].dependencies()
    # Change it twice: the cached velocity must not alias the mutable field.
    compiled.lgca.flow[...] *= -1.0
    compiled.step()
    c = _field(compiled).copy()
    compiled.lgca.flow[...] = 0.0  # the flow stops: pure diffusion from now on
    compiled.step()
    still = _build([PDESpec(field="u", diffusion=0.2)], dims=(size, size), boundary="periodic", fields={"u": c})
    still.step()
    np.testing.assert_allclose(_field(compiled), _field(still), rtol=1e-6, atol=1e-10)


@pytest.mark.parametrize("advection, fields, message", [
    ([1.0], {}, "one component per dimension"),
    ({"x": 1.0}, {}, "velocity vector"),
    ([1.0, np.inf], {}, "finite"),
    ([1.0, "fast"], {}, "vector of numbers"),
    ("flow", {}, "not in StateSpec.fields"),
    ("flow", {"flow": 1.0}, "a velocity per node"),
    ("flow", {"flow": np.full((10, 8, 2), np.nan)}, "must be finite"),
])
def test_invalid_advection_is_explained(advection, fields, message):
    with pytest.raises((ValueError, TypeError), match=message):
        _build([PDESpec(field="u", diffusion=1.0, advection=advection)], fields={"u": 0.0, **fields})


def test_advection_in_a_model_file(tmp_path):
    spec = _secretion_model()
    operators = list(spec.dynamics.operators)
    operators[0] = PDESpec(field="signal", diffusion=1.0, decay=0.1, advection=(0.3, 0), cells=[{"production": 0.2}])
    spec = ModelSpec(space=spec.space, state=spec.state, time=spec.time,
                     dynamics=InteractionPipelineSpec(operators=operators), analysis=spec.analysis)
    path = save_model_spec(spec, tmp_path / "model.json")
    data = json.loads(path.read_text())
    jsonschema.Draft202012Validator(load_model_spec_schema()).validate(data)
    assert data["model"]["dynamics"]["operators"][0]["parameters"]["advection"] == [0.3, 0]
    np.testing.assert_array_equal(run_model(load_model_spec(path), showprogress=False).data["signal"],
                                  run_model(spec, showprogress=False).data["signal"])


# ------------------------------------------------------------------ reactions

@reaction(name="test_constant")
def _constant_reaction(state, c, production=0.0, rate=0.0):
    return production, rate


@reaction(name="test_logistic")
def _logistic_reaction(state, c, r=1.0):
    return r * c, r * c  # d c / dt = r c (1 - c)


@reaction(name="test_secretion")
def _secretion_reaction(state, c, rate=1.0):
    return rate * state.density, 0.0


@reaction(name="test_copy")
def _copy_reaction(state, c, source="u"):
    return state.field(source), 0.0


@pytest.mark.parametrize("solver,options", [("implicit", {}), ("implicit", {"backend": "cg"}), ("explicit", {}),
                                            ("steady", {}),
                                            pytest.param("steady", {"backend": "amg"}, marks=needs_pyamg)])
def test_a_constant_reaction_is_production_and_decay(solver, options):
    initial = np.random.default_rng(10).random((10, 8))
    fields = []
    for terms in ({"production": 0.3, "decay": 0.2},
                  {"reactions": [{"name": "test_constant", "production": 0.3, "rate": 0.2}]}):
        compiled = _build([PDESpec(field="u", diffusion=0.5, solver=solver,
                                   solver_options={**options, **({"rtol": 1e-10} if solver != "explicit" else {})},
                                   **terms)], fields={"u": initial})
        for _ in range(3):
            compiled.step()
        fields.append(_field(compiled))
    np.testing.assert_allclose(fields[1], fields[0], rtol=1e-8)


@pytest.mark.parametrize("nonlinear", ["newton", "picard"])
def test_a_reaction_that_does_not_depend_on_the_field_needs_one_solve(nonlinear):
    compiled = _build([PDESpec(field="u", diffusion=0.5, reactions=[{"name": "test_secretion", "rate": 0.2}],
                               solver_options={"nonlinear": nonlinear})], density=0.4, restchannels=1)
    compiled.step()
    assert compiled.metadata["fields"]["u"]["max_iterations_used"] == 1


@pytest.mark.parametrize("nonlinear", ["newton", "picard"])
def test_a_reaction_can_read_the_cells(nonlinear):
    fields = []
    for terms in ({"cells": [{"production": 0.2}]}, {"reactions": [{"name": "test_secretion", "rate": 0.2}]}):
        compiled = _build([PDESpec(field="u", diffusion=0.5, decay=0.1, solver_options={"nonlinear": nonlinear},
                                   **terms)], density=0.4, restchannels=1, seed=4)
        for _ in range(2):
            compiled.step()
        fields.append(_field(compiled))
    np.testing.assert_allclose(fields[1], fields[0], rtol=1e-12)


@pytest.mark.parametrize("nonlinear", ["newton", "picard"])
def test_logistic_growth_of_a_field(nonlinear):
    r, c0 = 0.8, 0.1
    # explicit: the exact solution of dc/dt = r c (1 - c)
    compiled = _build([PDESpec(field="u", reactions=[{"name": "test_logistic", "r": r}], solver="explicit",
                               solver_options={"rtol": 1e-9, "atol": 1e-12})], fields={"u": c0})
    for _ in range(4):
        compiled.step()
    exact = c0 * np.exp(4 * r) / (1 - c0 + c0 * np.exp(4 * r))
    np.testing.assert_allclose(_field(compiled), exact, rtol=1e-7)
    # implicit: backward Euler, c - c_old = r c (1 - c), iterated to its fixed point (below the capacity both
    # iterations converge at Picard's rate, about 40 iterations here)
    compiled = _build([PDESpec(field="u", reactions=[{"name": "test_logistic", "r": r}],
                               solver_options={"rtol": 1e-12, "max_iterations": 200, "nonlinear": nonlinear})],
                      fields={"u": c0})
    compiled.step()
    backward = (-(1 - r) + np.sqrt((1 - r) ** 2 + 4 * r * c0)) / (2 * r)
    np.testing.assert_allclose(_field(compiled), backward, rtol=1e-9)
    # steady: the stable state c = 1
    compiled = _build([PDESpec(field="u", diffusion=1.0, reactions=[{"name": "test_logistic", "r": r}],
                               solver="steady", solver_options={"rtol": 1e-11, "nonlinear": nonlinear})],
                      fields={"u": c0})
    np.testing.assert_allclose(_field(compiled), 1.0, rtol=1e-9)


def _coupled(operators, field_updates=None, fields=None, stacked=False):
    """A model of the pde operators ``operators``, in the pipeline or in a stack."""
    from lgca import stack
    from lgca.rules import StackOperator

    entries = list(operators)
    if stacked:
        @stack(kind="field", families=("classical", "nove", "ib", "nove_ib"), register=False,
               name="fields_test.coupled")
        def coupled(state):
            """The pde operators in a stack."""
            return list(operators)

        entries = [StackOperator(coupled)]
    dynamics = {} if field_updates is None else {"field_updates": field_updates}
    return build_model(ModelSpec(
        space=SpaceSpec(geometry="square", dims=(10, 8), boundary="reflecting"),
        state=StateSpec(density=0.0, fields=fields or {"u": 2.0, "v": 0.0}), time=TimeSpec(steps=1, seed=1),
        dynamics=InteractionPipelineSpec(operators=entries, propagation=False, **dynamics)))


# u gains 1 per step, v gains u: as it was before the pde operators (simultaneous), or as the first left it
_COUPLED = {"simultaneous": [2.0, 5.0], "sequential": [3.0, 7.0]}


@pytest.mark.parametrize("stacked", [False, True])
@pytest.mark.parametrize("field_updates", [None, "simultaneous", "sequential"])
def test_fields_that_react_are_updated_simultaneously_or_in_the_order_of_their_operators(field_updates, stacked):
    gain = PDESpec(field="u", production=1.0)
    copy_u = PDESpec(field="v", reactions=[{"name": "test_copy", "source": "u"}])
    compiled = _coupled([gain, copy_u], field_updates, stacked=stacked)
    expected = _COUPLED[field_updates or "simultaneous"]
    for value in expected:
        compiled.step()
        np.testing.assert_allclose(_field(compiled, "v"), value)
    np.testing.assert_allclose(_field(compiled, "u"), 4.0)
    assert compiled.metadata["fields"]["u"]["calls"] == compiled.metadata["fields"]["v"]["calls"] == 2
    assert compiled.metadata["field_updates"] == (field_updates or "simultaneous")
    if field_updates != "sequential":  # the order of the operators does not matter
        swapped = _coupled([copy_u, gain], field_updates, stacked=stacked)
        for _ in expected:
            swapped.step()
        np.testing.assert_array_equal(_field(swapped, "v"), _field(compiled, "v"))


def test_a_pde_operator_of_a_field_already_updated_starts_a_new_group():
    gain = PDESpec(field="u", production=1.0)
    compiled = _coupled([gain, PDESpec(field="v", reactions=[{"name": "test_copy", "source": "u"}]), gain])
    compiled.step()
    # v reads u from before the first group, the second gain of u reads the first one's
    np.testing.assert_allclose(_field(compiled, "u"), 4.0)
    np.testing.assert_allclose(_field(compiled, "v"), 2.0)
    groups = compiled.metadata["schedule"].split(" -> ")
    assert [group.count("pde (") for group in groups] == [2, 1]


@pytest.mark.parametrize("field_updates, v", [("simultaneous", 3.0), ("sequential", 1.0)])
def test_steady_fields_are_solved_together_when_the_model_is_built(field_updates, v):
    # u is 1 at equilibrium; v equals u, as it was before the pde operators or as the first left it
    compiled = _coupled([PDESpec(field="u", decay=1.0, production=1.0, solver="steady"),
                         PDESpec(field="v", decay=1.0, reactions=[{"name": "test_copy", "source": "u"}],
                                 solver="steady")], field_updates, fields={"u": 3.0, "v": 0.0})
    np.testing.assert_allclose(_field(compiled, "u"), 1.0)
    np.testing.assert_allclose(_field(compiled, "v"), v)
    compiled.step()
    np.testing.assert_allclose(_field(compiled, "v"), 1.0)
    assert compiled.metadata["fields"]["v"]["calls"] == 1  # the solve when the model is built is not a call


def test_field_updates_are_checked_and_saved_in_model_files():
    from lgca.model import model_spec_from_dict, model_spec_to_dict
    from lgca.study import vary

    spec = ModelSpec(state=StateSpec(fields={"u": 0.0}), time=TimeSpec(seed=1),
                     dynamics=InteractionPipelineSpec(operators=[PDESpec(field="u", decay=0.1)]))
    data = model_spec_to_dict(spec)
    assert data["model"]["dynamics"]["field_updates"] == "simultaneous"
    sequential = vary(spec, {"dynamics.field_updates": "sequential"})
    assert model_spec_from_dict(model_spec_to_dict(sequential)).dynamics.field_updates == "sequential"
    del data["model"]["dynamics"]["field_updates"]  # a model file written before
    assert model_spec_from_dict(data).dynamics.field_updates == "simultaneous"
    data["model"]["dynamics"]["field_updates"] = "together"
    with pytest.raises(ValueError, match="field_updates must be 'simultaneous' or 'sequential'"):
        model_spec_from_dict(data)
    with pytest.raises(ValueError, match="field_updates must be 'simultaneous' or 'sequential'"):
        build_model(vary(spec, {"dynamics.field_updates": "together"}))


@reaction(name="test_negative")
def _negative_reaction(state, c):
    return -c - 1.0, 0.0


@reaction(name="test_single")
def _single_reaction(state, c):
    return c


@reaction(name="test_shape")
def _shape_reaction(state, c):
    return np.ones(3), 0.0


@pytest.mark.parametrize("reactions, message", [
    ([{"name": "test_unknown"}], "no reaction 'test_unknown' is registered"),
    ([{"name": "test_constant", "speed": 1.0}], r"takes the parameters \['production', 'rate'\]"),
    ([{"rate": 1.0}], "the name of a reaction"),
    ({"name": "test_constant"}, "a list of reactions"),
    ([{"name": "test_negative"}], "production of the reaction 'test_negative' must be finite and non-negative"),
    ([{"name": "test_single"}], r"must return \(production, loss_rate\)"),
    ([{"name": "test_shape"}], "one value per node"),
])
def test_invalid_reactions_are_explained(reactions, message):
    with pytest.raises((ValueError, TypeError), match=message):
        compiled = _build([PDESpec(field="u", reactions=reactions)])
        compiled.step()


def test_a_reaction_takes_the_state_and_the_field():
    with pytest.raises(TypeError, match="takes the lattice state and the field's values"):
        reaction(lambda state: 0.0)


@pytest.mark.parametrize("nonlinear", ["newton", "picard"])
def test_a_steady_field_that_nothing_removes_is_an_error(nonlinear):
    with pytest.raises(RuntimeError, match="no unique solution"):
        _build([PDESpec(field="u", diffusion=1.0, reactions=[{"name": "test_constant", "production": 1.0}],
                        solver="steady", solver_options={"nonlinear": nonlinear})], boundary="periodic")


def test_reactions_in_a_model_file(tmp_path):
    spec = ModelSpec(
        space=SpaceSpec(geometry="square", dims=(8, 8)),
        state=StateSpec(density=0.3, restchannels=1, fields={"u": 0.5}),
        time=TimeSpec(steps=3, seed=2),
        dynamics=InteractionPipelineSpec(operators=[
            PDESpec(field="u", diffusion=0.5, reactions=[{"name": "test_logistic", "r": 0.3},
                                                         {"name": "test_secretion", "rate": 0.1}])]),
        analysis=AnalysisSpec(observers=[FieldRecorder(["u"])]))
    path = save_model_spec(spec, tmp_path / "model.json")
    data = json.loads(path.read_text())
    jsonschema.Draft202012Validator(load_model_spec_schema()).validate(data)
    assert data["model"]["dynamics"]["operators"][0]["parameters"]["reactions"][0] == {"name": "test_logistic",
                                                                                       "r": 0.3}
    np.testing.assert_array_equal(run_model(load_model_spec(path), showprogress=False).data["u"],
                                  run_model(spec, showprogress=False).data["u"])


# ------------------------------------------------------------------ iteration of nonlinear terms

@reaction(name="test_idle")
def _idle_reaction(state, c):
    return 0.0, 0.0


@reaction(name="test_weak_loss")
def _weak_loss_reaction(state, c, rate=1e-7):
    return 0.0, rate * (1 + c / (1e6 + c))


@pytest.mark.parametrize("nonlinear", ["newton", "picard"])
@pytest.mark.parametrize("backend", ["auto", "direct", "cg", AMG])
@pytest.mark.parametrize("name", ["test_idle", "test_weak_loss"])
def test_converged_reactions_are_accepted_at_the_rounding_of_ill_conditioned_steady_solves(name, backend, nonlinear):
    # diffusion 2e4 against a loss rate near 1e-6: the condition number is near 1e11, so the linear solve
    # leaves a relative residual above rtol that solving again with the same terms cannot reduce
    production = np.random.default_rng(0).uniform(0.5, 1.5, (20, 20))
    compiled = _build([PDESpec(field="u", diffusion=2e4, decay=1e-6, production="production", solver="steady",
                               reactions=[{"name": name}], solver_options={"backend": backend, "nonlinear": nonlinear})],
                      dims=(20, 20), fields={"u": 0.0, "production": production})
    u = _field(compiled)
    loss = 1e-6 + (0.0 if name == "test_idle" else 1e-7 * (1 + u / (1e6 + u)))
    # without flux across the boundary, the loss balances the production
    np.testing.assert_allclose(np.sum(loss * u), production.sum(), rtol=1e-4)


def _uptake_spec(solver="implicit", size=40, extent=12, diffusion=2.0, uptake=1.0, **solver_options):
    """A spheroid that takes up a nutrient supplied at the boundary, as in the tutorial."""
    return ModelSpec(
        space=SpaceSpec(geometry="square", dims=(size, size), boundary="reflecting"), time=TimeSpec(seed=3),
        state=StateSpec(restchannels=1, volume_exclusion=False, capacity=8, fields={"u": 1.0}, initializer={
            "name": "region", "parameters": {"extent": [extent, extent], "density": 0.8}}),
        dynamics=InteractionPipelineSpec(operators=[
            PDESpec(field="u", diffusion=diffusion, cells=[{"uptake": uptake, "saturation": 0.05}],
                    boundary={"value": 1.0}, solver=solver, solver_options=solver_options),
        ]),
    )


def test_slowly_converging_picard_iteration_warns_and_publishes_an_accurate_field():
    # Picard iteration converges linearly for Michaelis-Menten uptake: 20 iterations end just above the
    # tolerance, with a field far more accurate than the time step. That is a warning, not an aborted run.
    reference = build_model(_uptake_spec(rtol=1e-12, max_iterations=1000))
    reference.step()
    compiled = build_model(_uptake_spec(nonlinear="picard"))
    with pytest.warns(UserWarning, match="did not converge in 20 iterations.*the last iterate is used"):
        compiled.step()
    assert compiled.metadata["fields"]["u"]["calls"] == 1
    np.testing.assert_allclose(_field(compiled), _field(reference), rtol=0, atol=1e-4)
    # Newton's method converges in a few iterations (6 from this start), to an error estimated at most rtol
    compiled = build_model(_uptake_spec())
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        compiled.step()
    assert compiled.metadata["fields"]["u"]["max_iterations_used"] <= 8
    np.testing.assert_allclose(_field(compiled), _field(reference), rtol=0, atol=2e-6)


@pytest.mark.parametrize("backend", ["direct", "cg", AMG])
@pytest.mark.parametrize("solver", ["steady", "implicit"])
def test_saturating_uptake_is_solved_to_rtol_where_a_fixed_boundary_value_dominates(solver, backend):
    # the inflow from the boundary dominates the source terms: a residual relative to them would stop the
    # iteration early, Newton's estimate of the error does not
    fields = []
    for options in ({"backend": "direct", "rtol": 1e-12, "max_iterations": 1000}, {"backend": backend}):
        compiled = build_model(_uptake_spec(solver, size=30, extent=10, diffusion=2e4, uptake=20.0, **options))
        if solver == "implicit":
            compiled.step()
        fields.append(_field(compiled))
    np.testing.assert_allclose(fields[1], fields[0], rtol=1e-6)


def test_slow_convergence_far_from_the_tolerance_fails_and_estimates_the_iterations_needed():
    needed = build_model(_uptake_spec(diffusion=1.0, max_iterations=100, nonlinear="picard"))
    needed.step()
    needed = needed.metadata["fields"]["u"]["max_iterations_used"]
    compiled = build_model(_uptake_spec(diffusion=1.0, max_iterations=10, nonlinear="picard"))
    with pytest.raises(FieldSolverError, match="did not converge in 10 iterations") as error:
        compiled.step()
    assert error.value.kind == "nonlinear"
    estimate = int(re.search(r"converges slowly: set solver_options 'max_iterations' to about (\d+)",
                             str(error.value)).group(1))
    assert abs(estimate - needed) <= needed / 4
    statistics = compiled.metadata["fields"]["u"]
    assert statistics["failures"] == 1 and statistics["last_tolerance_ratio"] > 1e3
    assert statistics["failure_kinds"] == {"nonlinear": 1}
    np.testing.assert_array_equal(_field(compiled), 1.0)


def test_a_cycling_picard_iteration_fails_and_suggests_the_explicit_solver():
    nodes = np.zeros((3, 3), dtype=int)
    nodes[:, 2] = 1
    steep = [{"uptake": 4.0, "saturation": 1.0, "n": 64}]
    picard = {"nonlinear": "picard"}  # Newton's method solves both (fields_newton_test.py)
    compiled = _build([PDESpec(field="u", cells=steep, solver_options=picard)], geometry="lin", dims=3,
                      fields={"u": 2.0}, nodes=nodes, restchannels=1, volume_exclusion=False)
    with pytest.raises(RuntimeError, match="cycles or stalls, which more iterations do not cure.*"
                                           "use solver='explicit'"):
        compiled.step()
    with pytest.raises(RuntimeError, match="cycles or stalls.*solver='explicit' can approach the steady state"):
        _build([PDESpec(field="u", production=1.0, decay=0.01, cells=steep, solver="steady",
                        solver_options=picard)],
               geometry="lin", dims=3, fields={"u": 2.0}, nodes=nodes, restchannels=1, volume_exclusion=False)


@pytest.mark.parametrize("nonlinear, solve", [("newton", "_newton_solver"), ("picard", "_solve_linear")])
@pytest.mark.parametrize("solver, decay, initial", [("implicit", 0.0, 1e308), ("steady", 1e-10, 1.0)])
def test_a_nonfinite_iterate_fails_at_once(monkeypatch, solver, decay, initial, nonlinear, solve):
    from lgca.fields import PDEOperator

    solves = []
    original = getattr(PDEOperator, solve)  # a linear solve per iteration
    monkeypatch.setattr(PDEOperator, solve, lambda self, *args: solves.append(1) or original(self, *args))
    nodes = np.zeros((3, 3), dtype=int)
    nodes[:, 2] = 1
    operators = [PDESpec(field="u", diffusion=1.0, decay=decay, production=1e308,
                         cells=[{"uptake": 1.0, "saturation": 1.0}], solver=solver,
                         # the iterative solvers fail on their own
                         solver_options={"backend": "direct", "nonlinear": nonlinear})]
    compiled = None
    with np.errstate(over="ignore", invalid="ignore"), pytest.raises(RuntimeError, match="non-finite field"):
        compiled = _build(operators, geometry="lin", dims=3, fields={"u": initial}, nodes=nodes,
                          restchannels=1, volume_exclusion=False)
        compiled.step()  # the steady solver fails when the model is built
    assert len(solves) == 1  # no further iterations
    if solver == "implicit":
        assert compiled.metadata["fields"]["u"]["failures"] == 1
        np.testing.assert_array_equal(_field(compiled), 1e308)


def test_hill_uptake_at_zero_concentration():
    from lgca.fields import _hill_derivative, _hill_rate

    c = np.zeros(3)
    np.testing.assert_array_equal(_hill_rate(c, 0.05, 1), 20.0)  # the loss rate 1 / K
    np.testing.assert_array_equal(_hill_rate(c, 0.05, 2.5), 0.0)
    np.testing.assert_array_equal(_hill_derivative(c, 0.05, 1), 20.0)
    np.testing.assert_array_equal(_hill_derivative(c, 0.05, 2.5), 0.0)


def _exact_hill(c, K, n):
    """The loss rate c^(n-1) / (K^n + c^n) and the derivative of the uptake, n c^(n-1) K^n / (K^n + c^n)^2,
    to 40 digits."""
    with decimal.localcontext() as context:
        context.prec = 40
        c, K, n = decimal.Decimal(c), decimal.Decimal(K), decimal.Decimal(n)
        c_n, K_n = (n * c.ln()).exp(), (n * K.ln()).exp()
        rate = c_n / c / (K_n + c_n)
        return float(rate), float(n * rate * K_n / (K_n + c_n))


@pytest.mark.parametrize("n", [1, 1.5, 2, 4, 64])
@pytest.mark.parametrize("K", [1e-300, 1e-100, 0.05, 1.0, 1e100, 1e300])
def test_hill_uptake_is_exact_from_underflow_to_overflow(K, n):
    from lgca.fields import _hill_derivative, _hill_rate, _hill_rate_log

    with np.errstate(over="ignore"):
        c = K * np.logspace(-40, 40, 81)
    c = c[(c > 0) & np.isfinite(c)]
    rate, derivative = _hill_rate(c, K, n), _hill_derivative(c, K, n)
    exact = np.array([_exact_hill(value, K, n) for value in c])
    # relative to the exact values, and absolute below the smallest normal number, where floats lose digits;
    # the log form loses digits in proportion to n |log c|
    tiny = np.finfo(float).tiny
    np.testing.assert_allclose(rate, exact[:, 0], rtol=1e-11, atol=tiny)
    np.testing.assert_allclose(derivative, exact[:, 1], rtol=1e-11, atol=tiny)
    # the direct formula where no power over- or underflows, the log form elsewhere: they agree
    np.testing.assert_allclose(rate, _hill_rate_log(c, K, n), rtol=1e-11, atol=tiny)


def test_hill_uptake_uses_the_log_form_only_where_a_power_overflows(monkeypatch):
    from lgca import fields

    evaluated = []
    log_form = fields._hill_rate_log
    monkeypatch.setattr(fields, "_hill_rate_log", lambda c, K, n: evaluated.append(c.size) or log_form(c, K, n))
    fields._hill_rate(np.linspace(0.0, 10.0, 1000), 0.05, 2)
    assert evaluated == []
    fields._hill_rate(np.array([0.0, 1.0, 1e200]), 0.05, 2)  # (1e200)^2 overflows
    assert evaluated == [1]
