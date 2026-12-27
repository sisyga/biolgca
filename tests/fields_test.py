"""Fields updated by the pde operator against analytic solutions: diffusion, decay, advection, boundaries, uptake
and secretion by cells, reactions; every solver."""

import importlib.util
import json

import jsonschema
import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from lgca import get_lgca
from lgca.fields import PDESpec, laplacian, reaction
from lgca.model import (
    AnalysisSpec,
    ModelSpec,
    SpaceSpec,
    StateSpec,
    TimeSpec,
    build_model,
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
from lgca.simulation import FieldRecorder, Schedule
from tests.combinations import pairwise

GEOMETRIES = {"lin": 20, "square": (10, 8), "hex": (10, 8), "cubic": (6, 5, 4), "moore": (6, 5, 4)}
FAMILIES = {"classical": {}, "nove": {"volume_exclusion": False, "capacity": 10},
            "ib": {"identity_based": True},
            "nove_ib": {"identity_based": True, "volume_exclusion": False, "capacity": 10}}
HAVE_PYAMG = importlib.util.find_spec("pyamg") is not None
AMG = pytest.param("amg", marks=pytest.mark.skipif(not HAVE_PYAMG, reason="pyamg is not installed"))
BACKENDS = ["direct", "cg", AMG]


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


def test_linear_profile_between_fixed_values_gives_an_even_gradient():
    compiled = _build([PDESpec(field="u", diffusion=50.0, boundary={"x-": {"value": 1.0}, "x+": {"value": 0.0}})],
                      dims=(10, 4))
    for _ in range(50):
        compiled.step()
    from lgca.lattice_state import LatticeState
    gradient = LatticeState(compiled.lgca).gradient("u")
    np.testing.assert_allclose(gradient[..., 0], -1 / 11, rtol=1e-6)  # also at the edges
    np.testing.assert_allclose(gradient[..., 1], 0, atol=1e-10)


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


@pytest.mark.parametrize("geometry, dims, axis", [("square", (3, 90), 1), ("hex", (3, 90), 1), ("hex", (90, 3), 0),
                                                  ("moore", (2, 90, 3), 1)])
def test_a_pulse_spreads_and_drifts_along_no_flux_walls_as_elsewhere(geometry, dims, axis):
    """In a narrow channel every node lies at a wall: the variance grows by 2 D per step, the mean by v."""
    D, v, steps = 0.5, 0.3, 40
    lgca = get_lgca(geometry=geometry, dims=dims, bc="reflecting", density=0, interaction="only_propagation")
    x = np.asarray([lgca.xcoords, lgca.ycoords][axis], dtype=float)
    pulse = np.exp(-(x - x.max() / 2) ** 2 / 50)

    def growth(velocity):
        """How much the mean and the variance along the channel grow."""
        compiled = _build([PDESpec(field="u", diffusion=D, advection=[velocity * (i == axis) for i in range(len(dims))],
                                   solver="explicit", solver_options={"rtol": 1e-9, "atol": 1e-12})],
                          geometry=geometry, dims=dims, fields={"u": pulse})
        for _ in range(steps):
            compiled.step()
        moments = []
        for u in (pulse, _field(compiled)):
            mean = np.average(x, weights=u)
            moments.append((mean, np.average((x - mean) ** 2, weights=u)))
        return np.subtract(*moments[::-1])

    assert growth(0.0) == pytest.approx([0, 2 * D * steps], rel=1e-3, abs=1e-6)
    assert growth(v)[0] == pytest.approx(v * steps, rel=1e-3)


@reaction(name="test_logistic")
def _logistic_reaction(state, c, r=1.0):
    return r * c, r * c  # d c / dt = r c (1 - c)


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


# ---------------------------------------- saturating uptake and bistable reactions against independent solutions

def _resting(pde, cells, *, geometry=None, u0=1.0, boundary="periodic"):
    """A model with ``cells`` resting cells per node (an array of the shape of the lattice) and ``pde``."""
    cells = np.asarray(cells)
    geometry = geometry or ("lin", "square", "cubic")[cells.ndim - 1]
    velocities = {"lin": 2, "square": 4, "hex": 6, "cubic": 6, "moore": 26}[geometry]
    nodes = np.zeros(cells.shape + (velocities + 1,), dtype=int)
    nodes[..., -1] = cells
    return _build([pde], geometry=geometry, dims=cells.shape, boundary=boundary, fields={"u": u0}, nodes=nodes,
                  restchannels=1, volume_exclusion=False, capacity=100)


def _hill(u, K, n):
    """u^n / (K^n + u^n), also where the powers overflow."""
    with np.errstate(divide="ignore", over="ignore"):
        return np.where(u > 0, 1 / (1 + (K / np.maximum(u, 1e-300)) ** n), 0.0)


def _uptake(rate, K, n, **term):
    return [{"uptake": rate, "saturation": K, "n": n, **term}]


SWEEP = [(1, 0.05, 0.5), (1, 1.0, 20.0), (2, 0.05, 20.0), (4, 1.0, 0.5), (8, 0.05, 20.0), (64, 1.0, 20.0)]


@pytest.mark.parametrize("n, K, rate", SWEEP)
def test_implicit_uptake_matches_brentq(n, K, rate):
    # u + w h(u) = 1 at every node: without diffusion with 0 to 3 cells per node, each node on its own, and with
    # diffusion where every node has the same cells
    for diffusion, cells in ((0.0, np.arange(4)), (1.0, np.full(4, 2))):
        model = _resting(PDESpec(field="u", diffusion=diffusion, cells=_uptake(rate, K, n)), cells)
        model.step()
        exact = np.array([brentq(lambda u, w=w: u + w * _hill(u, K, n) - 1.0, 0.0, 1.0, xtol=1e-15)
                          for w in rate * cells])
        # the error is estimated to be at most rtol relative to the largest value: allow twice that
        np.testing.assert_allclose(_field(model), exact, rtol=0, atol=2e-6 * exact.max())


@pytest.mark.parametrize("n, K, rate", SWEEP)
def test_steady_uptake_matches_brentq(n, K, rate):
    # without diffusion, with decay: 0.1 u + w h(u) = 1 at every node
    cells = np.arange(4)
    model = _resting(PDESpec(field="u", decay=0.1, production=1.0, cells=_uptake(rate, K, n), solver="steady"),
                     cells)
    exact = np.array([brentq(lambda u, w=w: 0.1 * u + w * _hill(u, K, n) - 1.0, 0.0, 10.0, xtol=1e-14)
                      for w in rate * cells])
    np.testing.assert_allclose(_field(model), exact, rtol=0, atol=2e-6 * exact.max())
    # with diffusion and nothing else that removes the field, the uptake balances the production: w h(u) = 0.4
    model = _resting(PDESpec(field="u", diffusion=1.0, production=0.4, cells=_uptake(rate, K, n), solver="steady"),
                   np.ones(4, dtype=int))
    np.testing.assert_allclose(_field(model), K * (0.4 / (rate - 0.4)) ** (1 / n), rtol=1e-6)


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_spheroid_that_takes_up_a_field_supplied_at_the_boundary(backend):
    # strong uptake where the cells are: the field falls from 1 at the boundary to about K inside
    cells = np.zeros((24, 24), dtype=int)
    cells[6:18, 6:18] = 4
    n, K, rate, diffusion = 2, 0.05, 20.0, 100.0
    pde = PDESpec(field="u", diffusion=diffusion, cells=_uptake(rate, K, n), boundary={"value": 1.0},
                  solver="steady", solver_options={"backend": backend})
    model = _resting(pde, cells, boundary="reflecting")
    u = _field(model).ravel()
    # the reference: Newton's method with exact solves, written out with the five-point stencil
    size = 24
    laplacian = sp.diags([-4.0, 1.0, 1.0, 1.0, 1.0], [0, 1, -1, size, -size], shape=(size**2, size**2)).tolil()
    for i in range(size):  # no neighbours across the rows of the lattice; a fixed value beyond its edge
        for j in (i * size, i * size + size - 1):
            neighbour = j - 1 if j % size == 0 else j + 1
            if 0 <= neighbour < size**2:
                laplacian[j, neighbour] = 0.0
    source = np.zeros((size, size))
    source[0, :] += 1
    source[-1, :] += 1
    source[:, 0] += 1
    source[:, -1] += 1
    w = rate * cells.ravel()
    reference = u.copy()
    for _ in range(20):
        hill = _hill(reference, K, n)
        derivative = n * hill * (1 - hill) / np.maximum(reference, 1e-300)
        residual = -diffusion * (laplacian @ reference + source.ravel()) + w * hill
        jacobian = (-diffusion * laplacian.tocsr() + sp.diags(w * derivative)).tocsc()
        reference = reference - spla.spsolve(jacobian, residual)
    # the error is estimated to be at most rtol relative to the largest value: allow twice that
    assert reference.min() < 2 * K
    np.testing.assert_allclose(u, reference, rtol=0, atol=2e-6 * reference.max())


@pytest.mark.parametrize("solver", ["steady", "implicit"])
def test_the_backends_agree(solver):
    cells = np.random.default_rng(5).integers(0, 4, (20, 20))
    fields = {}
    for backend in ("direct", "cg") + (("amg",) if HAVE_PYAMG else ()):
        pde = PDESpec(field="u", diffusion=5.0, cells=_uptake(1.0, 0.1, 2), boundary={"value": 1.0}, solver=solver,
                      solver_options={"backend": backend, "rtol": 1e-10})
        model = _resting(pde, cells, boundary="reflecting")
        model.step()
        fields[backend] = _field(model)
    for field in fields.values():
        np.testing.assert_allclose(field, fields["direct"], rtol=0, atol=2e-10 * fields["direct"].max())


@reaction(name="test_newton_autocatalysis")
def _autocatalysis_reaction(state, c, k=0.5):
    # with decay 0.1, 0.1 c = k c² / (1 + c²): equilibria 0 and (5 + √21) / 2 (stable), (5 - √21) / 2 (unstable)
    return k * c**2 / (1 + c**2), 0.0


BISTABLE = {"decay": 0.1, "reactions": [{"name": "test_newton_autocatalysis"}]}
LOW, HIGH = 0.0, (5 + np.sqrt(21)) / 2  # the stable equilibria of BISTABLE; the unstable one is (5 - √21) / 2


@pytest.mark.parametrize("u0, expected", [(0.15, LOW), (0.25, HIGH), (10.0, HIGH)])
def test_bistable_autocatalysis_settles_in_the_equilibrium_on_its_side_of_the_threshold(u0, expected):
    # without the floor of the reaction's derivative Newton's method converged to the unstable equilibrium from
    # 0.15 to 0.5; on the iterative backends a field that falls to 0 approaches it only geometrically
    pde = PDESpec(field="u", diffusion=1.0, **BISTABLE, solver="steady",
                  solver_options={"rtol": 1e-10})
    model = _resting(pde, np.zeros(10, dtype=int), u0=u0)
    np.testing.assert_allclose(_field(model), expected, rtol=0, atol=1e-8 * HIGH)


# ----------------------------------------------------------------------------------- slow uptake and small units

def _some_cells(dims, number, seed=0):
    cells = np.zeros(dims, dtype=int)
    cells.flat[np.random.default_rng(seed).choice(cells.size, number, replace=False)] = 1
    return cells


@pytest.mark.parametrize("geometry, dims, options", [
    ("lin", (20_000,), {}), ("square", (150, 150), {}), ("square", (150, 150), {"substeps": 5}),
    ("hex", (150, 150), {"backend": "amg"}), ("moore", (22, 22, 22), {})])
def test_the_implicit_solver_removes_what_few_slow_cells_take_up(geometry, dims, options):
    """The tolerance was relative to the whole field: on 150 x 150 nodes nothing of this uptake happened."""
    if options.get("backend") == "amg" and not HAVE_PYAMG:
        pytest.skip("pyamg has no wheels for Python 3.14 yet")
    cells, rate = _some_cells(dims, 5), 1e-4
    model = _resting(PDESpec(field="u", diffusion=0.5, cells=[{"uptake": rate}], solver_options=options), cells,
                     geometry=geometry, boundary="reflecting")
    taken = 0.0
    for _ in range(5):
        before = _field(model).copy()
        model.step()
        if "substeps" not in options:
            taken += rate * np.sum(cells * _field(model))  # backward Euler: with the values at the end of the step
        else:
            taken += rate * np.sum(cells * (before + _field(model)) / 2)
    assert cells.size - np.sum(_field(model)) == pytest.approx(taken, rel=1e-3)


def _point(dims, value=1.0):
    u = np.zeros(dims)
    u[tuple(size // 2 for size in dims)] = value
    return u


@pytest.mark.parametrize("method", ["RK45", "BDF"])
@pytest.mark.parametrize("unit", [1e-3, 1e-9])
def test_the_explicit_solver_does_not_depend_on_the_unit_of_the_field(method, unit):
    """atol was 1e-6 whatever the values: a field of order 1e-6 became noise, and its total grew."""
    dims = (31, 31)
    pde = {"field": "u", "solver": "explicit", "solver_options": {"method": method}}
    released = _resting(PDESpec(**pde, diffusion=2.0), np.zeros(dims, dtype=int), u0=_point(dims, unit))
    for _ in range(40):
        released.step()
    assert np.sum(_field(released)) / unit == pytest.approx(1.0, rel=1e-5)
    values = []
    for size in (1.0, unit):  # a field that starts at 0 and gets its size from the cells
        model = _resting(PDESpec(**pde, diffusion=1.0, decay=0.05, cells=[
            {"production": 0.3 * size}, {"uptake": 0.4 * size, "saturation": 0.3 * size}]),
            _some_cells(dims, 100), u0=0.0, boundary="reflecting")
        for _ in range(10):
            model.step()
        values.append(_field(model) / size)
    np.testing.assert_allclose(values[1], values[0], rtol=0, atol=2e-3 * values[0].max())
