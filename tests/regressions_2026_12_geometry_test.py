"""Regressions found in the bug hunt of December 2026: lattices, boundaries and random starts."""

import numpy as np
import pytest

from lgca import get_lgca
from lgca.base import calc_nematic_tensor
from lgca.lattice_state import LatticeState
from lgca.model import ModelSpec, SpaceSpec, StateSpec, TimeSpec, build_model
from lgca.pipeline import (
    InteractionPipelineSpec,
    ReorientationSpec,
    ReorientationTermSpec,
)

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
                _ = lgca.nodes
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


# --------------------------------------------------------------------------- hexagonal rows


@pytest.mark.parametrize("family", WITHOUT_IDENTITIES)
def test_inflow_hex_with_an_odd_number_of_rows_is_not_stepped(family):
    """Inflow lattices wrap around in y, where an odd number of rows does not close."""
    lgca = _lgca("hex", (6, 5), family, bc="inflow")
    before = lgca.nodes.copy()
    with pytest.raises(ValueError, match="even number of rows"):
        lgca.timestep()
    np.testing.assert_array_equal(lgca.nodes, before)
    _lgca("hex", (6, 6), family, bc="inflow").timestep()
    for bc in ("reflecting", "absorbing"):  # walls work with any number of rows
        _lgca("hex", (6, 5), family, bc=bc).timestep()


@pytest.mark.parametrize("r_int", [1, 2, 3, 4])
@pytest.mark.parametrize("rows", [5, 6])
def test_hex_channels_point_to_the_node_at_their_coordinates(rows, r_int):
    """Rows 0, 2, 4, ... are shifted by half a node, whatever the number of ghost layers."""
    dims = (5, rows)
    lgca = _lgca("hex", dims, "ve", r_int=r_int, bc="absorbing", density=0)
    np.testing.assert_array_equal(lgca.xcoords[0], 0.5 * (np.arange(rows) % 2 == 0))
    position = np.stack([lgca.xcoords, lgca.ycoords], axis=-1)
    distance = np.linalg.norm(position[:, :, None, None] - position, axis=-1)
    neighbours = np.isclose(distance, 1)
    values = np.random.default_rng(0).random(dims)
    padded = np.zeros(lgca.cell_density.shape)
    padded[lgca.nonborder] = values
    np.testing.assert_allclose(lgca.nb_sum(padded)[lgca.nonborder],
                               np.einsum("xyij,ij->xy", neighbours, values))
    for x, y, channel in np.ndindex(dims + (6,)):
        lgca.nodes[...] = False
        lgca.nodes[x + r_int, y + r_int, channel] = True
        weight = lgca.channel_weight(padded)[x + r_int, y + r_int, channel]
        target = position[x, y] + lgca.c[:, channel]
        there = np.isclose(np.linalg.norm(position - target, axis=-1), 0)
        assert weight == pytest.approx(values[there].sum())
        lgca.propagation()
        lgca.apply_boundaries()
        np.testing.assert_array_equal(lgca.nodes[lgca.nonborder][..., channel], there)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("bc", ["periodic", "reflecting", "absorbing", "inflow"])
def test_hex_runs_do_not_depend_on_the_number_of_ghost_layers(family, bc):
    """With even r_int the other rows were shifted: other neighbours, paths and coordinates."""
    if bc == "inflow" and family in IDENTITIES:
        return
    rows = 7 if bc in ("reflecting", "absorbing") else 6
    interaction = {"ve": "alignment", "nove": "dd_alignment", "ib": "birthdeath", "nove_ib": "birthdeath"}.get(
        family, "random_walk")
    nodes = _counts(_lgca("hex", (6, rows), family, bc="absorbing"))
    runs = []
    for r_int in (1, 2, 3, 4):
        lgca = _lgca("hex", None, family, nodes=nodes.astype(bool) if family == "ib" else nodes, bc=bc,
                     r_int=r_int, interaction=interaction)
        for _ in range(6):
            lgca.timestep()
        _ = lgca.nodes  # identity-based models without volume exclusion now move lists of labels
        lgca.propagation()
        lgca.apply_boundaries()
        lgca.update_dynamic_fields()
        runs.append((_counts(lgca), lgca.xcoords, lgca.gradient(lgca.cell_density)[lgca.nonborder],
                     lgca.nb_sum(lgca.cell_density)[lgca.nonborder]))
    for run in runs[1:]:
        for result, reference in zip(run, runs[0]):
            np.testing.assert_array_equal(result, reference)


@all_geometries
@all_families
def test_set_r_int_keeps_the_neighbours_of_every_node(geometry, dims, family):
    """On the hexagonal lattice they changed; identity-based models without volume exclusion lost those across
    a periodic edge until the next step."""
    lgca = _lgca(geometry, dims, family)
    counts, x, neighbours = _counts(lgca), lgca.xcoords, lgca.nb_sum(lgca.cell_density)[lgca.nonborder]
    lgca.set_r_int(2)
    np.testing.assert_array_equal(_counts(lgca), counts)
    np.testing.assert_array_equal(lgca.xcoords, x)
    np.testing.assert_array_equal(lgca.nb_sum(lgca.cell_density)[lgca.nonborder], neighbours)


# -------------------------------------------------------------------------- capacity from nodes

VELOCITY_CHANNELS = {"lin": 2, "square": 4, "hex": 6, "cubic": 6, "moore": 26}


@pytest.mark.parametrize("rest", [0, 1])
@pytest.mark.parametrize("family", ["nove", "ms_nove", "nove_ib"])
@all_geometries
def test_capacity_of_nodes_is_their_number_of_channels(geometry, dims, family, rest):
    """The default of one rest channel was added to nodes without rest channels: capacity K + 1."""
    K = VELOCITY_CHANNELS[geometry] + rest
    species = (2,) if family == "ms_nove" else ()
    nodes = np.ones(dims + species + (K,), dtype=int)
    for lgca in (_lgca(geometry, dims, family, nodes=nodes),
                 build_model(ModelSpec(
                     space=SpaceSpec(geometry=geometry, dims=dims),
                     state=StateSpec(nodes=nodes, restchannels=rest, volume_exclusion=False,
                                     identity_based=family == "nove_ib", n_species=len(species) + 1))).lgca):
        assert (lgca.restchannels, lgca.K, lgca.capacity) == (rest, K, K)


def test_rest_channels_without_nodes_default_to_one():
    from lgca.lgca_1d import NoVE_IBLGCA_1D, NoVE_LGCA_1D

    for model in (NoVE_LGCA_1D, NoVE_IBLGCA_1D):
        lgca = model(dims=5, density=1, interaction="only_propagation")
        assert (lgca.restchannels, lgca.capacity) == (1, 3)


def test_births_in_nodes_without_rest_channels_stop_at_their_channel_number():
    nodes = np.zeros((4000, 2, 2), dtype=int)
    nodes[:, 0, 0] = 1
    lgca = get_lgca(geometry="lin", ve=False, n_species=2, nodes=nodes, interaction="birth", r_b=1.0, seed=0)
    lgca.timestep()
    divided = lgca.total_population() / 4000 - 1  # probability 1 - 1 / K = 0.5, was 2/3
    assert abs(divided - 0.5) < 4 * 0.5 / np.sqrt(4000)


# ------------------------------------------------------------------------------- order parameters


@pytest.mark.parametrize("family", ["nove", "ms_nove", "nove_ib"])
@all_geometries
def test_complete_alignment_is_one_in_every_direction(geometry, dims, family):
    """On the Moore lattice the diagonal channels gave a polar alignment up to 1.73 and a mean alignment up to 3."""
    tail = (2,) if family == "ms_nove" else ()
    for channel in range(VELOCITY_CHANNELS[geometry]):
        nodes = np.zeros(dims + tail + (VELOCITY_CHANNELS[geometry] + 1,), dtype=int)
        nodes[..., channel] = 1
        lgca = _lgca(geometry, dims, family, nodes=nodes)
        assert lgca.calc_polar_alignment_parameter() == pytest.approx(1)
        assert lgca.calc_mean_alignment() == pytest.approx(1)


@pytest.mark.parametrize("bc", ["periodic", "reflecting", "absorbing", "inflow"])
@pytest.mark.parametrize("geometry, dims", [("square", (5, 4)), ("hex", (5, 4))])
def test_mean_alignment_wraps_along_the_periodic_axes(geometry, dims, bc):
    """The y axis of the inflow boundary, which is periodic, was treated as a wall."""
    lgca = _lgca(geometry, dims, "nove", bc=bc, density=3)
    counts = _counts(lgca)
    flux = lgca.calc_flux(counts)
    director = flux / np.maximum(counts.sum(-1), 1)[..., None]
    neighbours = LatticeState(lgca).neighbor_sum(director)
    expected = (neighbours * flux).sum() / (lgca.velocitychannels * counts.sum())
    assert lgca.calc_mean_alignment() == pytest.approx(expected, abs=1e-12)


# ----------------------------------------------------------------- arrays with and without ghost nodes


@pytest.mark.parametrize("name", ["nb_sum", "gradient", "channel_weight"])
@pytest.mark.parametrize("family", ["ve", "nove", "nove_ib"])
@all_geometries
def test_neighbourhood_sums_refuse_arrays_without_ghost_nodes(geometry, dims, family, name):
    """They were read as if they had ghost nodes; on the hexagonal lattice this shifted every other row."""
    lgca = _lgca(geometry, dims, family)
    method = getattr(lgca, name)
    with pytest.raises(ValueError, match="ghost nodes"):
        method(lgca.cell_density[lgca.nonborder])
    by_state = {"nb_sum": "neighbor_sum", "channel_weight": "neighbor_values"}.get(name, name)
    np.testing.assert_allclose(method(lgca.cell_density)[lgca.nonborder],
                               getattr(LatticeState(lgca), by_state)(lgca.cell_density[lgca.nonborder]))


@all_geometries
def test_gradient_of_a_boolean_field(geometry, dims):
    """It raised a TypeError on every lattice but the hexagonal one."""
    lgca = _lgca(geometry, dims, "ve")
    occupied = lgca.cell_density > 1
    np.testing.assert_array_equal(lgca.gradient(occupied), lgca.gradient(occupied.astype(float)))


@pytest.mark.parametrize("bc", ["periodic", "reflecting", "inflow"])
@all_families
@pytest.mark.parametrize("geometry", ["square", "hex"])
@pytest.mark.parametrize("name", ["calc_vorticity", "calc_velocity_correlation"])
def test_flow_measures_of_a_recorded_state(name, geometry, family, bc):
    """Recorded nodes have no ghost nodes: most values were wrong on the hexagonal lattice, the edge on both."""
    if bc == "inflow" and family in IDENTITIES:
        pytest.skip("no inflow with identities")
    lgca = _lgca(geometry, (6, 8), family, bc=bc, interaction="random_walk")
    lgca.timeevo(2, record=True, showprogress=False)
    measure = getattr(lgca, name)
    present = measure()
    assert present.shape == lgca.cell_density.shape
    np.testing.assert_allclose(measure(lgca.nodes_t[-1]), present[lgca.nonborder])
    with pytest.raises(ValueError, match="one state of the lattice"):
        measure(lgca.nodes_t)


# --------------------------------------------------------------------------- number of ghost layers


@pytest.mark.parametrize("read_nodes", [False, True])
@pytest.mark.parametrize("r_int", [1, 3, 5])
@all_families
@pytest.mark.parametrize("geometry, dims", [("lin", (2,)), ("square", (6, 1)), ("square", (2, 4)), ("hex", (3, 2)),
                                            ("cubic", (4, 2, 1)), ("moore", (2, 4, 1))])
def test_periodic_ghosts_wrap_around_short_axes(geometry, dims, family, r_int, read_nodes):
    """With more ghost layers than nodes along an axis, the outer layers were empty or out of date."""
    if family == "nove_ib" and geometry == "moore" and r_int == 5:
        pytest.skip("the lookup tables of the padded lattice need too much memory")
    lgca = _lgca(geometry, dims, family, r_int=r_int, interaction="random_walk")
    for _ in range(2):
        lgca.timestep()
        if read_nodes:
            _ = lgca.nodes
        lgca.apply_boundaries()
        nodes = lgca.nodes
        if nodes.dtype == object:
            nodes = lgca._channel_counts(nodes)
        width = [(r_int, r_int)] * len(dims) + [(0, 0)] * (nodes.ndim - len(dims))
        np.testing.assert_array_equal(nodes, np.pad(nodes[lgca.nonborder], width, mode="wrap"))


@pytest.mark.parametrize("old, new", [(1, 3), (3, 1)])
@pytest.mark.parametrize("boundary", ["periodic", "reflecting"])
def test_set_r_int_pads_the_fields_again(boundary, old, new):
    """The next step raised an error on the shape of the field, although the user's field was right."""
    model, untouched = (_model_with_field(boundary, r_int=old) for _ in range(2))
    model.lgca.set_r_int(new)
    np.testing.assert_array_equal(model.lgca.signal, _model_with_field(boundary, r_int=new).lgca.signal)
    for _ in range(3):
        model.step()
        untouched.step()
    np.testing.assert_array_equal(_counts(model.lgca), _counts(untouched.lgca))


def test_set_r_int_is_refused_where_a_field_cannot_follow():
    pde = {"name": "pde", "parameters": {"field": "signal", "diffusion": 0.2, "decay": 0.01}}
    models = [_model_with_field(operators=[pde]).lgca,
              _lgca("square", (6, 8), "ve", interaction="chemotaxis", gradient=np.ones((8, 10, 2))),
              _lgca("square", (6, 8), "ve", interaction="contact_guidance", director=np.ones((8, 10, 2)))]
    for lgca, name in zip(models, ("signal", "gradient", "director")):
        before = lgca.nodes.copy()
        with pytest.raises(ValueError, match=f"{name} is set up for 1; build a new model"):
            lgca.set_r_int(2)
        assert lgca.r_int == 1
        np.testing.assert_array_equal(lgca.nodes, before)
        lgca.set_r_int(1)  # no change
        lgca.timestep()


@pytest.mark.parametrize("interaction", ["chemotaxis", "contact_guidance"])
def test_set_r_int_keeps_the_default_fields_of_an_interaction(interaction):
    lgca, untouched = (_lgca("square", (6, 8), "ve", interaction=interaction) for _ in range(2))
    lgca.set_r_int(3)
    for _ in range(2):
        lgca.timestep()
        untouched.timestep()
    np.testing.assert_array_equal(_counts(lgca), _counts(untouched))


# ----------------------------------------------------------------------- nematic tensors, printing


@all_geometries
def test_nematic_tensors_have_no_trace(geometry, dims):
    """They subtracted I/2 in any number of dimensions, so in 3D they favoured moving or resting."""
    lgca = _lgca(geometry, dims, "ve")
    lgca.calc_permutations()
    c, d = lgca.c, lgca.c.shape[0]
    np.testing.assert_allclose(np.trace(lgca.cij, axis1=1, axis2=2), 0, atol=1e-12)
    for channel, tensor in enumerate(lgca.cij):
        off_diagonal = np.outer(c[:, channel], c[:, channel])
        np.testing.assert_allclose((tensor - off_diagonal)[~np.eye(d, dtype=bool)], 0, atol=1e-12)
    if geometry == "square":  # as before, to the last bit
        np.testing.assert_array_equal(lgca.cij, np.einsum("ij,kj->jik", c, c) - 0.5 * np.eye(2))
    states = lgca.get_permutations(2)[:, :lgca.velocitychannels]
    np.testing.assert_allclose(lgca.get_si_permutations(2), np.einsum("si,iab->sab", states, lgca.cij), atol=1e-12)


@pytest.mark.parametrize("d", [1, 2, 3])
def test_nematic_tensor_of_unit_vectors_in_any_dimension(d):
    vectors = np.random.default_rng(0).normal(size=(4, 5, d))
    vectors /= np.linalg.norm(vectors, axis=-1, keepdims=True)
    tensors = calc_nematic_tensor(vectors)
    assert tensors.shape == (4, 5, d, d)
    np.testing.assert_allclose(np.trace(tensors, axis1=-2, axis2=-1), 0, atol=1e-12)
    np.testing.assert_allclose(np.einsum("...i,...ij,...j", vectors, tensors, vectors), 1 - 1 / d)


@all_families
def test_print_nodes(family, capsys):
    """Without volume exclusion, a model with identities raised a TypeError on its lists of labels."""
    lgca = _lgca("lin", (4,), family)
    lgca.print_nodes()
    printed = capsys.readouterr().out
    assert printed == f"{lgca.nodes if family == 'nove_ib' else lgca.nodes.astype(int)}\n"


def test_print_says_what_r_int_is():
    text = str(_lgca("lin", (4,), "ve", r_int=2))
    assert "Ghost layers (r_int): 2" in text
