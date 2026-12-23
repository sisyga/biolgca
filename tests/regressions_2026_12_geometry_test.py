"""Regressions found in the bug hunt of December 2026: lattices, boundaries and random starts."""

import numpy as np
import pytest

from lgca import get_lgca
from lgca.model import ModelSpec, SpaceSpec, StateSpec, TimeSpec, build_model
from lgca.pipeline import InteractionPipelineSpec, ReorientationSpec, ReorientationTermSpec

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


# ----------------------------------------------------------------- inflow in identity-based models

INFLOW_ROUTES = {
    "get_lgca": lambda geometry, dims, family: _lgca(geometry, dims, family, bc="inflow"),
    "ModelSpec": lambda geometry, dims, family: build_model(ModelSpec(
        space=SpaceSpec(geometry=geometry, dims=dims, boundary="inflow"),
        state=StateSpec(identity_based=True, volume_exclusion=family == "ib", restchannels=1))),
}


@pytest.mark.parametrize("route", INFLOW_ROUTES)
@pytest.mark.parametrize("family", IDENTITIES)
@all_geometries
def test_inflow_is_refused_in_identity_based_models(geometry, dims, family, route):
    """Every cell that entered had the label 1; without volume exclusion the build failed with a TypeError."""
    with pytest.raises(NotImplementedError, match="identity-based"):
        INFLOW_ROUTES[route](geometry, dims, family)


@pytest.mark.parametrize("family", FAMILIES)
@all_geometries
def test_a_refused_boundary_leaves_the_model_as_it_was(geometry, dims, family):
    if geometry in ("square", "hex") and family in WITHOUT_IDENTITIES:
        refused = [(ValueError, "cylinder")]
    else:
        refused = [(ValueError, "cylinder"), (NotImplementedError, "inflow")]
    lgca, untouched = (_lgca(geometry, dims, family, interaction="random_walk") for _ in range(2))
    for error, bc in refused:
        with pytest.raises(error):
            lgca.set_bc(bc)
    assert lgca.bc == "periodic"
    for _ in range(2):
        lgca.timestep()
        untouched.timestep()
    np.testing.assert_array_equal(_counts(lgca), _counts(untouched))


# ------------------------------------------------------------------- another boundary for a live model


@pytest.mark.parametrize("read_nodes", [False, True])
@all_families
@all_geometries
def test_set_bc_gives_the_state_of_a_model_built_with_that_boundary(geometry, dims, family, read_nodes):
    """Reflecting walls added the periodic copies in the ghost nodes to the lattice, labels included."""
    boundaries = ["periodic", "reflecting", "absorbing"]
    if geometry in ("square", "hex") and family in WITHOUT_IDENTITIES:
        boundaries.append("inflow")
    for old in boundaries:
        for new in boundaries:
            lgca = _lgca(geometry, dims, family, bc=old)
            lgca.timeevo(2, showprogress=False)
            if read_nodes:  # the lists of labels are the state then, not the table of cells
                lgca.nodes
            labels = _labels(lgca) if family in IDENTITIES else None
            counts = _counts(lgca)

            lgca.set_bc(new)

            assert lgca.bc == new
            rebuilt = _lgca(geometry, dims, family, bc=new, nodes=counts.astype(bool) if family == "ib" else counts)
            first = 1 if new == "inflow" and old != "inflow" else 0  # the first column is drawn or filled
            np.testing.assert_array_equal(_counts(lgca)[first:], counts[first:])
            np.testing.assert_array_equal(lgca.cell_density, rebuilt.cell_density)
            if labels is not None:
                assert _labels(lgca) == labels
            for _ in range(2):
                lgca.timestep()
                rebuilt.timestep()
                np.testing.assert_array_equal(lgca.cell_density, rebuilt.cell_density)
            if labels is not None:
                kept = _labels(lgca)
                assert len(set(kept)) == len(kept) and set(kept) <= set(labels)


def _model_with_field(boundary="periodic", r_int=1, dims=(8, 6), operators=()):
    signal = np.random.default_rng(0).random(dims)
    return build_model(ModelSpec(
        space=SpaceSpec(geometry="square", dims=dims, boundary=boundary),
        state=StateSpec(density=0.5, fields={"signal": signal}, parameters={"r_int": r_int}),
        time=TimeSpec(seed=1),
        dynamics=InteractionPipelineSpec(operators=[*operators, ReorientationSpec(terms=[
            ReorientationTermSpec(name="chemotaxis", beta=5.0, parameters={"field": "signal"})])])))


def test_set_bc_gives_fields_the_ghost_nodes_of_the_new_boundary():
    """A gradient at the wall still read the value at the opposite edge."""
    model = _model_with_field()
    model.lgca.set_bc("reflecting")
    np.testing.assert_array_equal(model.lgca.signal, _model_with_field("reflecting").lgca.signal)
    model.step()


def test_set_bc_is_refused_where_a_pde_has_fixed_the_boundary_of_its_field():
    pde = {"name": "pde", "parameters": {"field": "signal", "diffusion": 0.2, "decay": 0.01}}
    model = _model_with_field(operators=[pde])
    before = model.lgca.nodes.copy()
    with pytest.raises(ValueError, match="signal.*build a new model"):
        model.lgca.set_bc("reflecting")
    assert model.lgca.bc == "periodic"
    np.testing.assert_array_equal(model.lgca.nodes, before)
    walls = _model_with_field("reflecting", operators=[pde])
    walls.lgca.set_bc("absorbing")  # the field has the same no-flux walls
    walls.step()
