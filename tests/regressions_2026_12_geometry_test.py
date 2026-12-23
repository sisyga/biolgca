"""Regressions found in the bug hunt of December 2026: lattices, boundaries and random starts."""

import numpy as np
import pytest

from lgca import get_lgca
from lgca.model import ModelSpec, SpaceSpec, StateSpec, TimeSpec, build_model
from lgca.pipeline import InteractionPipelineSpec

GEOMETRIES = [("lin", (10,)), ("square", (6, 8)), ("hex", (6, 8)), ("cubic", (4, 5, 6)), ("moore", (4, 5, 3))]
FAMILIES = {"ve": {}, "nove": {"ve": False}, "ms": {"n_species": 2}, "ms_nove": {"n_species": 2, "ve": False},
            "ib": {"ib": True}, "nove_ib": {"ib": True, "ve": False}}
WITHOUT_IDENTITIES = ["ve", "nove", "ms", "ms_nove"]
IDENTITIES = ["ib", "nove_ib"]

all_geometries = pytest.mark.parametrize("geometry, dims", GEOMETRIES, ids=[name for name, _ in GEOMETRIES])
all_families = pytest.mark.parametrize("family", FAMILIES)


def _lgca(geometry, dims, family, **kwargs):
    kwargs = {"restchannels": 1, "interaction": "only_propagation", "density": 1.5, "seed": 3, **kwargs}
    if kwargs.get("nodes") is not None:
        del kwargs["density"], kwargs["restchannels"]
        dims = None
    return get_lgca(geometry=geometry, **({"dims": dims} if dims else {}), **FAMILIES[family], **kwargs)


def _counts(lgca):
    """Cells per channel of the lattice, without ghost nodes."""
    nodes = lgca.nodes[lgca.nonborder]
    if nodes.dtype == object:
        return lgca._channel_counts(nodes).astype(int)
    return (nodes > 0).astype(int) if hasattr(lgca, "maxlabel") else nodes.astype(int)


def _labels(lgca):
    nodes = lgca.nodes[lgca.nonborder]
    if nodes.dtype == object:
        return sorted(label for channel in nodes.flat for label in channel)
    return sorted(nodes[nodes > 0].tolist())


# ------------------------------------------------------------------------- random start at walls


@all_geometries
@pytest.mark.parametrize("family", WITHOUT_IDENTITIES)
def test_random_start_at_walls_has_the_density_asked_for(geometry, dims, family):
    """Random cells of the ghost nodes were reflected into the wall nodes (up to 50 % more cells)."""
    periodic = _lgca(geometry, dims, family, bc="periodic")
    for bc in ("absorbing", "reflecting"):
        walls = _lgca(geometry, dims, family, bc=bc)
        np.testing.assert_array_equal(_counts(walls), _counts(periodic))
        outside = np.ones(walls.nodes.shape[:len(dims)], dtype=bool)
        outside[walls.nonborder] = False
        assert not walls.nodes[outside].any()  # no cells were left beyond the walls
        assert walls.rng.bit_generator.state == periodic.rng.bit_generator.state
    if geometry in ("square", "hex"):  # reflecting at the right edge, the first column is filled anew
        inflow = _lgca(geometry, dims, family, bc="inflow")
        np.testing.assert_array_equal(_counts(inflow)[1:], _counts(periodic)[1:])


@pytest.mark.parametrize("volume_exclusion", [True, False])
def test_region_initializer_at_a_wall_has_the_density_asked_for(volume_exclusion):
    def interior(boundary):
        lgca = build_model(ModelSpec(
            space=SpaceSpec(geometry="square", dims=(8, 8), boundary=boundary),
            state=StateSpec(volume_exclusion=volume_exclusion, initializer={
                "name": "region", "parameters": {"extent": (3, 8), "density": 2, "placement": "left"}}),
            time=TimeSpec(seed=1), dynamics=InteractionPipelineSpec())).lgca
        return lgca.nodes[lgca.nonborder]

    np.testing.assert_array_equal(interior("reflecting"), interior("periodic"))
