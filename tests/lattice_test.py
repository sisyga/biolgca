"""Cells move along their velocity vectors, boundaries keep, reflect or absorb them, and random starts have the
density asked for, on every lattice and in every model family."""

import numpy as np
import pytest

from lgca import get_lgca
from tests.combinations import pairwise

# ----------------------------------------------------------------------- transport, neighbour sums and gradients

SIZES = {"lin": (9,), "square": (9, 10), "hex": (9, 10), "cubic": (7, 8, 6), "moore": (7, 8, 6)}


def _empty(geometry):
    return get_lgca(geometry=geometry, dims=SIZES[geometry], density=0, interaction="only_propagation")


def _coordinates(lgca):
    return [getattr(lgca, name) for name in ("xcoords", "ycoords", "zcoords")[:len(lgca.dims)]]


@pytest.mark.parametrize("row_offset", [0, 1])
@pytest.mark.parametrize("geometry", SIZES)
def test_each_velocity_channel_moves_a_particle_by_its_velocity_vector(geometry, row_offset):
    template = _empty(geometry)
    origin = tuple(size // 2 + (row_offset if axis == 1 else 0) for axis, size in enumerate(template.dims))
    for channel in range(template.velocitychannels):
        nodes = np.zeros(template.dims + (template.K,), dtype=bool)
        nodes[origin + (channel,)] = True
        lgca = get_lgca(geometry=geometry, nodes=nodes, interaction="only_propagation")

        lgca.timestep()

        (target,) = np.argwhere(lgca.nodes[lgca.nonborder][..., channel])
        displacement = [coordinate[tuple(target)] - coordinate[origin] for coordinate in _coordinates(lgca)]
        np.testing.assert_allclose(displacement, lgca.c[:, channel], atol=1e-12)


@pytest.mark.parametrize("geometry", SIZES)
def test_neighbour_sum_and_gradient_of_a_linear_field(geometry):
    lgca = _empty(geometry)
    slope = np.array([0.5, -1.25, 2.0])[:len(lgca.dims)]
    field = np.zeros(lgca.nodes.shape[:-1])
    field[lgca.nonborder] = sum(a * coordinate for a, coordinate in zip(slope, _coordinates(lgca)))
    interior = (slice(1, -1),) * len(lgca.dims)  # nodes whose neighbours all lie inside the lattice

    neighbour_sum = lgca.nb_sum(field)[lgca.nonborder][interior]
    gradient = lgca.gradient(field)[lgca.nonborder][interior]

    np.testing.assert_allclose(neighbour_sum, lgca.velocitychannels * field[lgca.nonborder][interior])
    np.testing.assert_allclose(gradient, np.broadcast_to(slope, gradient.shape), atol=1e-12)


# ------------------------------------------------------------------------- one cell at a boundary, labels, seeds

FAMILIES = {
    "classical_ve": {"ve": True, "ib": False},
    "identity_ve": {"ve": True, "ib": True},
    "classical_nove": {"ve": False, "ib": False},
    "identity_nove": {"ve": False, "ib": True},
    "multispecies_ve": {"ve": True, "n_species": 2},
    "multispecies_nove": {"ve": False, "n_species": 2},
}
SMALL = {
    "lin": (3,),
    "square": (3, 3),
    "hex": (3, 4),
    "cubic": (3, 3, 3),
    "moore": (3, 3, 3),
}


@pytest.mark.parametrize("geometry", SMALL)
def test_identity_boolean_initialization_assigns_unique_physical_ids(geometry):
    template = _make_lgca("identity_ve", geometry)
    nodes = np.ones(template.dims + (template.K,), dtype=bool)
    lgca = get_lgca(geometry=geometry, nodes=nodes, ib=True,
                    interaction="only_propagation")
    labels = lgca.nodes[lgca.nonborder].ravel()
    np.testing.assert_array_equal(np.sort(labels), np.arange(1, nodes.size + 1))
    assert lgca.maxlabel == nodes.size
    lgca.timestep()
    np.testing.assert_array_equal(np.sort(lgca.nodes[lgca.nonborder].ravel()),
                                  np.arange(1, nodes.size + 1))
    with pytest.raises(ValueError, match="unique"):
        get_lgca(geometry=geometry, nodes=np.ones_like(nodes, dtype=int),
                 ib=True, interaction="only_propagation")


def _make_lgca(family, geometry, *, bc="pbc", density=0):
    kwargs = dict(FAMILIES[family])
    # Identity-based NoVE models have exactly one rest channel by definition.
    restchannels = 1 if family == "identity_nove" else 0
    return get_lgca(
        geometry=geometry,
        dims=SMALL[geometry],
        density=density,
        restchannels=restchannels,
        interaction="only_propagation",
        bc=bc,
        seed=1729,
        **kwargs,
    )


def _channel_in_direction(lgca, direction):
    velocities = np.asarray(lgca.c).T
    matches = np.flatnonzero(np.all(np.isclose(velocities, direction), axis=1))
    assert matches.size == 1
    return int(matches[0])


def _channel_index(family, coordinate, channel):
    if family.startswith("multispecies"):
        return coordinate + (1, channel)
    return coordinate + (channel,)


def _put_particle(lgca, family, coordinate, channel):
    index = _channel_index(family, coordinate, channel)
    lgca.nodes[index] = [1] if family == "identity_nove" else 1
    lgca.update_dynamic_fields()


def _occupancy(lgca, family, coordinate, channel):
    value = lgca.nodes[_channel_index(family, coordinate, channel)]
    return len(value) if family == "identity_nove" else int(value != 0)


def _particle_count(lgca):
    return int(np.asarray(lgca.cell_density[lgca.nonborder]).sum())


@pytest.mark.parametrize("family, geometry, bc", pairwise(list(FAMILIES), list(SMALL), ["pbc", "rbc", "abc"]))
def test_plus_x_boundary_crossing_obeys_core_invariants(family, geometry, bc):
    """A single particle must wrap, reflect, or be absorbed exactly once."""
    lgca = _make_lgca(family, geometry, bc=bc)
    ndim = len(lgca.dims)
    plus_x = _channel_in_direction(lgca, (1,) + (0,) * (ndim - 1))
    minus_x = _channel_in_direction(lgca, (-1,) + (0,) * (ndim - 1))
    right = (lgca.r_int + lgca.dims[0] - 1,) + (lgca.r_int,) * (ndim - 1)

    _put_particle(lgca, family, right, plus_x)
    lgca.timestep()

    if bc == "pbc":
        wrapped = (lgca.r_int,) + (lgca.r_int,) * (ndim - 1)
        assert _particle_count(lgca) == 1
        assert _occupancy(lgca, family, wrapped, plus_x) == 1
    elif bc == "rbc":
        assert _particle_count(lgca) == 1
        assert _occupancy(lgca, family, right, minus_x) == 1
    else:
        assert _particle_count(lgca) == 0


@pytest.mark.parametrize("ve", [True, False])
def test_seeded_identity_birthdeath_is_reproducible(ve):
    def run():
        lgca = get_lgca(geometry="square", dims=6, ib=True, ve=ve, restchannels=1, density=1,
                        interaction="birthdeath", seed=11)
        lgca.timeevo(timesteps=5, showprogress=False)
        return lgca

    first, second = run(), run()

    assert list(first.props["r_b"]) == list(second.props["r_b"])
    assert [list(np.atleast_1d(x)) for x in first.nodes.flat] == [list(np.atleast_1d(x)) for x in second.nodes.flat]
    assert len(first.props["r_b"]) == int(first.maxlabel) + 1


# ---------------------------------------------------- random starts at walls, ghost layers of hexagonal lattices

LATTICES = [("lin", (10,)), ("square", (6, 8)), ("hex", (6, 8)), ("cubic", (4, 5, 6)), ("moore", (4, 5, 3))]
KEYWORDS = {"ve": {}, "nove": {"ve": False}, "ms": {"n_species": 2}, "ms_nove": {"n_species": 2, "ve": False},
            "ib": {"ib": True}, "nove_ib": {"ib": True, "ve": False}}
WITHOUT_IDENTITIES = ["ve", "nove", "ms", "ms_nove"]
all_geometries = pytest.mark.parametrize("geometry, dims", LATTICES, ids=[name for name, _ in LATTICES])


def _lgca(geometry, dims, family, **kwargs):
    kwargs = {"restchannels": 1, "interaction": "only_propagation", "density": 1.5, "seed": 3, **kwargs}
    if kwargs.get("nodes") is not None:
        del kwargs["density"], kwargs["restchannels"]
        dims = None
    return get_lgca(geometry=geometry, **({"dims": dims} if dims else {}), **KEYWORDS[family], **kwargs)


def _counts(lgca):
    """Cells per channel of the lattice, without ghost nodes."""
    nodes = lgca.nodes[lgca.nonborder]
    if nodes.dtype == object:
        return lgca._channel_counts(nodes).astype(int)
    return (nodes > 0).astype(int) if hasattr(lgca, "maxlabel") else nodes.astype(int)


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


@pytest.mark.parametrize("family", ["nove", "ib", "nove_ib"])
def test_set_bc_keeps_the_cells(family):
    """The periodic copies of the cells beyond the edge became cells of the lattice."""
    lgca = _lgca("square", (6, 8), family, bc="periodic")
    lgca.timeevo(2, showprogress=False)
    cells = _counts(lgca)
    lgca.set_bc("reflecting")
    np.testing.assert_array_equal(_counts(lgca), cells)
    lgca.timeevo(5, showprogress=False)
    assert _counts(lgca).sum() == cells.sum()
