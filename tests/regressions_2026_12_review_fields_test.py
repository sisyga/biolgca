"""Regression tests for the bugs of the pde operator that the review of the December 2026 fixes found."""

import importlib.util

import numpy as np
import pytest

from lgca.fields import FieldSolverError, PDESpec, reaction
from lgca.model import ModelSpec, SpaceSpec, StateSpec, TimeSpec, build_model
from lgca.pipeline import InteractionPipelineSpec
from lgca.rules import interaction

HAVE_PYAMG = importlib.util.find_spec("pyamg") is not None
AMG = pytest.param("amg", marks=pytest.mark.skipif(not HAVE_PYAMG, reason="pyamg has no wheels for Python 3.14 yet"))


def _model(*operators, dims, cells=None, u0=0.0, **time):
    """A closed box with ``cells`` resting cells per node (an array, or None for no cells) and ``operators``."""
    dims = (dims,) if isinstance(dims, int) else tuple(dims)
    nodes = np.zeros(dims + (2 * len(dims) + 1,), dtype=int)
    if cells is not None:
        nodes[..., -1] = cells
    return build_model(ModelSpec(
        space=SpaceSpec(geometry=("lin", "square", "cubic")[len(dims) - 1], dims=dims, boundary="reflecting"),
        state=StateSpec(nodes=nodes, restchannels=1, volume_exclusion=False, capacity=100, fields={"u": u0}),
        time=TimeSpec(**{"steps": 1, "seed": 1, **time}),
        dynamics=InteractionPipelineSpec(operators=list(operators), propagation="disabled")))


def _u(model):
    return model.lgca.u[model.lgca.nonborder]


# ------------------------------------------------------------------- a rough field with fast diffusion

@pytest.mark.parametrize("dims, D", [((100, 100), 10.0), ((100, 100), 1e3), ((100, 100), 1e4), ((15, 15, 15), 1e3),
                                     ((30, 30, 30), 100.0)])
@pytest.mark.parametrize("backend", ["cg", AMG])
@pytest.mark.parametrize("advection", [None, 0.5])
def test_fast_diffusion_of_a_point_release_keeps_the_total(dims, D, backend, advection):
    """The tolerance was relative to dt D Δc, much larger than the field: up to 7 % of the field was created."""
    if backend == "amg" and advection and len(dims) == 3:
        pytest.skip("slow to set up, and the same code")
    u0 = np.zeros(dims)
    u0[tuple(size // 2 for size in dims)] = 1.0
    cells = np.zeros(dims, dtype=int)
    cells.flat[5] = 1
    flow = None if advection is None else [advection] + [0.0] * (len(dims) - 1)
    model = _model(PDESpec(field="u", diffusion=D, cells=[{"uptake": 1e-12}], advection=flow,
                           solver_options={"backend": backend}), dims=dims, cells=cells, u0=u0)
    for _ in range(2):
        model.step()
        # rtol is 1e-6 in the norm over the lattice; an error of one sign at all nodes adds up to its root
        assert _u(model).sum() == pytest.approx(1.0, abs=1e-6 * np.sqrt(u0.size))


@pytest.mark.parametrize("options", [{}, {"substeps": 3}], ids=str)
def test_fast_diffusion_of_a_rough_field_agrees_with_the_direct_solver(options):
    u0 = (np.random.default_rng(0).random((40, 40)) < 0.01).astype(float)
    cells = np.random.default_rng(1).poisson(0.2, u0.shape)
    values = []
    for backend in ("cg", "direct"):
        model = _model(PDESpec(field="u", diffusion=1e3, cells=[{"uptake": 0.01}],
                               solver_options={**options, "backend": backend}), dims=u0.shape, cells=cells, u0=u0)
        model.step()
        values.append(_u(model).copy())
    assert np.max(np.abs(values[0] - values[1])) <= 1e-5 * values[1].max()


@pytest.mark.parametrize("backend", ["cg", AMG])
@pytest.mark.parametrize("D", [1e6, 1e8])
@pytest.mark.parametrize("advection", [None, [0.5, 0.0]])
def test_a_very_fast_field_converges(backend, D, advection):
    """The tolerance is not tighter than rounding allows."""
    u0 = np.zeros((20, 20))
    u0[3, 4] = 1.0
    model = _model(PDESpec(field="u", diffusion=D, cells=[{"uptake": 1e-12}], advection=advection,
                           solver_options={"backend": backend}), dims=(20, 20), cells=np.ones((20, 20), int), u0=u0)
    model.step()
    np.testing.assert_allclose(_u(model), 1 / 400, rtol=1e-3)


# --------------------------------------------------------- several pde operators of one field

def _slope(u, beyond):
    """The centred gradient of the values u of a 1D field, with the values ``beyond`` its two ends."""
    padded = np.concatenate([[beyond[0]], u, [beyond[1]]])
    return (padded[2:] - padded[:-2]) / 2


@pytest.mark.parametrize("write", [False, True], ids=["read", "write"])
def test_a_rule_between_two_operators_of_a_field_sees_the_boundary_of_the_one_before(write):
    """The gradient, and what set_field wrote beyond the walls, followed the last operator of the list."""
    seen = {}

    def probe(tag):
        def rule(state):
            if write:
                state.set_field("u", 2 * state.field("u"))
            seen[tag] = state.field("u").copy(), state.gradient("u")[..., 0].copy()

        return interaction(rule, kind="field", families="nove", name=f"review_fields.{tag}_{write}")()

    model = _model(probe("before"), PDESpec(field="u", diffusion=0.5, boundary={"value": 1.0}), probe("between"),
                   PDESpec(field="u", cells=[{"uptake": 0.1}]), probe("after"), dims=6, cells=np.ones(6, int), u0=0.2)
    for _ in range(2):
        model.step()
        for tag, fixed in (("before", False), ("between", True), ("after", False)):
            u, gradient = seen[tag]
            np.testing.assert_allclose(gradient, _slope(u, (1.0, 1.0) if fixed else (u[0], u[-1])), atol=1e-14)


def test_a_step_that_fails_between_two_operators_of_a_field_leaves_its_boundary():
    fail = [False]

    def rule(state):
        if fail[0]:
            raise RuntimeError("stop")

    failing = interaction(rule, kind="field", families="nove", name="review_fields.failing")()
    model = _model(PDESpec(field="u", diffusion=0.5, boundary={"value": 1.0}), failing, PDESpec(field="u", decay=0.1),
                   dims=6, u0=0.2)
    model.step()
    before, fail[0] = (model.lgca.u.copy(), model.lgca._field_sides), True
    with pytest.raises(RuntimeError, match="stop"):
        model.step()
    np.testing.assert_array_equal(model.lgca.u, before[0])
    assert model.lgca._field_sides == before[1]


# --------------------------------------------------------- negative values written by a rule

def _eat(amount):
    """A field rule that takes ``amount`` at every node, whether it is there or not."""
    def rule(state):
        state.set_field("u", state.field("u") - amount)

    return interaction(rule, kind="field", families="nove", name=f"review_fields.eat_{amount}")()


@pytest.mark.parametrize("pde", [
    {}, {"solver": "explicit"},
    {"cells": [{"uptake": 0.1, "saturation": 0.5}]},
    {"cells": [{"uptake": 0.1, "saturation": 0.5}], "solver_options": {"nonlinear": "picard"}}], ids=str)
def test_negative_values_that_a_rule_wrote_into_the_field_are_refused(pde):
    """The implicit solver set them to 0, which added the missing amount; the others blamed themselves."""
    model = _model(_eat(0.6), PDESpec(field="u", diffusion=0.2, **pde), dims=(5, 5), cells=np.ones((5, 5), int), u0=1.0)
    model.step()
    before = model.lgca.u.copy()
    with pytest.raises(ValueError, match=r"pde 'u'.*negative.*-0\.2.*set_field.*np\.maximum"):
        model.step()
    np.testing.assert_array_equal(model.lgca.u, before)


@pytest.mark.parametrize("pde", [{"decay": 0.1, "production": 0.1}, {
    "cells": [{"uptake": 0.1}], "boundary": {"value": 1.0}}, {
    "cells": [{"uptake": 0.1, "saturation": 0.5}], "boundary": {"value": 1.0}}], ids=str)
def test_a_steady_field_does_not_depend_on_negative_values_before(pde):
    fields = []
    for amount in (0.0, 1.2):
        rule = _eat(amount)
        model = _model(rule, PDESpec(field="u", diffusion=0.2, solver="steady", **pde), dims=(5, 5),
                       cells=np.ones((5, 5), int), u0=1.0)
        model.step()
        fields.append(_u(model))
        assert amount == 0 or (fields[-1] - amount).min() < 0  # what the next step starts from
        model.step()
        fields.append(_u(model))
    for field in fields[1:]:
        np.testing.assert_allclose(field, fields[0], rtol=1e-4)


@pytest.mark.parametrize("solver", ["implicit", "explicit"])
@pytest.mark.parametrize("scale", [1.0, 1e-9])
def test_a_rule_may_empty_a_field_up_to_rounding(solver, scale):
    """1 - 0.8 - 0.2 is -5.6e-17, and nothing else is left to compare it with."""
    @interaction(kind="field", families="nove", name="review_fields.empty")
    def empty(state):
        u = state.field("u")
        state.set_field("u", u - 0.8 * u - 0.2 * u)

    model = _model(empty(), PDESpec(field="u", diffusion=0.2, solver=solver), dims=6, u0=scale)
    model.step()
    np.testing.assert_allclose(_u(model), 0, atol=1e-15 * scale)
    model.step()


def test_rounding_below_zero_is_no_negative_value():
    model = _model(PDESpec(field="u", diffusion=0.2), dims=6, u0=1.0)
    model.lgca.u[model.lgca.nonborder] = [1.0, 1.0, 1.0, 1.0, 1.0, -1e-13]
    model.step()
    assert _u(model).min() >= 0
    model.lgca.u[model.lgca.nonborder] = [1.0, 1.0, 1.0, 1.0, 1.0, -1e-11]
    with pytest.raises(ValueError, match="negative"):
        model.step()


# --------------------------------------------------------- steady fields that a reaction alone removes

@reaction(name="review_fields.loss")
def _loss(state, c, k=0.04, m=2.0):
    """A loss k c^m: neither it nor its derivative acts at c = 0."""
    return 0.0, k * c ** (m - 1)


@reaction(name="review_fields.switch")
def _switch(state, c, high=2.0, K=1.0):
    return high * c**4 / (K**4 + c**4), 0.0


LOSS = {"name": "review_fields.loss"}


@pytest.mark.parametrize("options", [{}, {"backend": "direct"}, {"backend": "cg"}], ids=str)
@pytest.mark.parametrize("D", [0.0, 0.01, 1.0, 100.0])
@pytest.mark.parametrize("u0", [0.0, 1e-9, 1e-3, 100.0])
def test_a_steady_field_that_only_a_loss_reaction_removes_starts_anywhere(options, D, u0):
    """At c = 0 a loss k c² and its derivative are 0, and Newton's matrix was called singular."""
    model = _model(PDESpec(field="u", diffusion=D, production=0.01, reactions=[LOSS], solver="steady",
                           solver_options=options), dims=8, u0=u0)
    np.testing.assert_allclose(_u(model), 0.5, rtol=1e-5)  # 0.01 = 0.04 c²


def test_picard_iteration_says_that_the_start_matters():
    with pytest.raises(FieldSolverError, match=r"no unique solution.*starts from.*0 at c = 0") as error:
        _model(PDESpec(field="u", production=0.01, reactions=[LOSS], solver="steady",
                       solver_options={"nonlinear": "picard"}), dims=8, u0=0.0)
    assert error.value.kind == "singular"


@pytest.mark.parametrize("K", [0.05, 0.5])
@pytest.mark.parametrize("n", [2, 4])
@pytest.mark.parametrize("D", [0.0, 1.0])
def test_a_steady_field_with_uptake_and_a_loss_reaction_has_one_solution_from_every_start(K, n, D):
    cells = np.array([1, 0, 2, 0, 0, 1, 0, 3])
    fields = []
    for u0 in (0.0, 1e-3, 0.1, 1.0, 100.0):
        model = _model(PDESpec(field="u", diffusion=D, production=0.01, cells=[{"uptake": 0.1, "saturation": K, "n": n}],
                               reactions=[LOSS], solver="steady"), dims=8, cells=cells, u0=u0)
        fields.append(_u(model).copy())
        u = fields[-1]
        assert np.sum(0.04 * u**2 + 0.1 * cells * u**n / (K**n + u**n)) == pytest.approx(0.08, rel=1e-4)
    for u in fields[1:]:
        np.testing.assert_allclose(u, fields[0], rtol=1e-4)


@pytest.mark.parametrize("D", [0.0, 1.0])
def test_a_steady_field_that_starts_at_0_goes_to_the_first_equilibrium(D):
    """0.1 + 2 c⁴ / (1 + c⁴) = c² has a stable solution near 0.4 and one near 1.2: from 0 the field rises to the
    first of them."""
    reactions = [{**LOSS, "k": 1.0}, {"name": "review_fields.switch"}]
    model = _model(PDESpec(field="u", diffusion=D, production=0.1, reactions=reactions, solver="steady"), dims=8, u0=0.0)
    levels = np.linspace(0, 3, 300_001)
    excess = levels**2 - 0.1 - 2 * levels**4 / (1 + levels**4)
    roots = levels[1:][np.diff(np.sign(excess)) != 0]
    assert len(roots) == 3
    np.testing.assert_allclose(_u(model), roots[0], atol=2e-5)


@pytest.mark.parametrize("D", [0.0, 1.0])
def test_a_steady_field_that_nothing_removes_is_still_refused(D):
    for reactions in ([{**LOSS, "k": 0.0}], [{"name": "review_fields.switch"}]):
        with pytest.raises(FieldSolverError, match="no unique solution") as error:
            _model(PDESpec(field="u", diffusion=D, production=0.1, reactions=reactions, solver="steady"), dims=8, u0=0.0)
        assert error.value.kind == "singular"


def test_a_long_step_to_0_does_not_count_as_converged():
    """Case 96 of a fuzz: from 1e6 the iteration stepped to 0, where the error estimated with the matrix at 1e6 was
    tiny, and 0 was returned for a field that is produced."""
    cells = np.array([2, 0, 1, 0, 2, 1, 0, 0])
    pde = PDESpec(field="u", diffusion=1.0, production=0.029228140408787514, solver="steady",
                  cells=[{"uptake": 0.9650569249086093, "saturation": 0.0029543103485090666, "n": 8}],
                  reactions=[{**LOSS, "k": 0.12699044710191695, "m": 4.0},
                             {"name": "review_fields.switch", "high": 0.010846693179998177, "K": 0.012959123508770503}],
                  solver_options={"max_iterations": 200})
    try:
        u = _u(_model(pde, dims=8, cells=cells, u0=100.0))
    except FieldSolverError as error:  # (a hard problem: an error is honest)
        assert error.kind == "nonlinear"
    else:
        assert u.max() == pytest.approx(0.1224, rel=1e-2)


# ------------------------------------------------- steady reactions without diffusion, small nodes

@reaction(name="review_fields.growth")
def _growth(state, c, rate=2.0):
    """Growth 2 c with the loss c (1 + c): 1 is stable, 0 is not."""
    return rate * c, 1.0 + c


@pytest.mark.parametrize("nonlinear", ["newton", "picard"])
@pytest.mark.parametrize("small", [1e-2, 1e-5, 1e-7, 1e-9, 1e-30, 1e-200])
@pytest.mark.parametrize("decay", [0.0, 0.5])
def test_small_nodes_of_a_steady_field_without_diffusion_reach_their_equilibrium(nonlinear, small, decay):
    """A node below rtol of the largest value counted as converged, however far it was from its equilibrium."""
    u0 = np.array([1.0] * 6 + [small] * 5 + [0.0])
    model = _model(PDESpec(field="u", diffusion=0.0, decay=decay, reactions=[{"name": "review_fields.growth"}],
                           solver="steady", solver_options={"nonlinear": nonlinear, "max_iterations": 200}),
                   dims=12, u0=u0)
    np.testing.assert_allclose(_u(model)[:-1], 1.0 - decay, rtol=1e-5)
    assert _u(model)[-1] == 0.0  # an equilibrium too


@pytest.mark.parametrize("nonlinear", ["newton", "picard"])
def test_a_steady_field_without_diffusion_may_die_out_at_some_nodes(nonlinear):
    """Nodes that go to 0 do so geometrically, and are within the tolerance where they are small."""
    @reaction(name=f"review_fields.allee_{nonlinear}")
    def allee(state, c):
        return 3.0 * c**2, 1.0 + 2.0 * c**2  # equilibria 0 and 1, both stable, and 0.5 between them

    model = _model(PDESpec(field="u", diffusion=0.0, reactions=[{"name": f"review_fields.allee_{nonlinear}"}],
                           solver="steady", solver_options={"nonlinear": nonlinear, "max_iterations": 200}),
                   dims=6, u0=np.array([2.0, 0.6, 0.4, 0.1, 1e-8, 0.0]))
    np.testing.assert_allclose(_u(model), [1, 1, 0, 0, 0, 0], atol=1e-5)
