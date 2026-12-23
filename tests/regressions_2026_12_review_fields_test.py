"""Regression tests for the bugs of the pde operator that the review of the December 2026 fixes found."""

import importlib.util

import numpy as np
import pytest

from lgca.fields import PDESpec
from lgca.model import ModelSpec, SpaceSpec, StateSpec, TimeSpec, build_model
from lgca.pipeline import InteractionPipelineSpec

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
