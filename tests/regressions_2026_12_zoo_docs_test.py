"""Regressions in the examples, the model zoo and their notebooks, found in the December 2026 bug hunt."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial.distance import cdist

from lgca.model import build_model, run_model

# ------------------------------------------------------------------ examples


def _cells_per_species(spec):
    lgca = run_model(spec, showprogress=False).lgca
    return lgca.species_density[lgca.nonborder].sum((0, 1))


def test_the_species_of_the_multispecies_example_compete():
    """Without a capacity every species was limited by its own channels only, and the slow one grew as if it
    were alone."""
    from lgca.examples.multispecies_birth_death import build_spec

    spec = build_spec()
    alone = np.array(spec.dynamics.operators[0].parameters["birth_rate"]) * [0, 1]
    slow, slow_alone = [], []
    for seed in range(4):
        time = replace(spec.time, steps=300, seed=seed)
        slow.append(_cells_per_species(replace(spec, time=time))[1])
        operators = [{"name": "birth_death", "parameters": {"birth_rate": list(alone), "death_rate": [1.0, 0.01]}}]
        slow_alone.append(_cells_per_species(replace(
            spec, time=time, dynamics=replace(spec.dynamics, operators=operators)))[1])
    error = np.sqrt((np.var(slow, ddof=1) + np.var(slow_alone, ddof=1)) / 4)
    assert np.mean(slow) < np.mean(slow_alone) - 5 * error
    assert np.mean(slow) < 0.6 * np.mean(slow_alone)


def _far_from(geometry, dims, occupied, layer):
    """The nodes farther than ``layer`` from every occupied one."""
    from lgca.examples import tumour_spheroid as ts

    positions = np.stack([axis.ravel() for axis in ts._positions(geometry, dims)], axis=-1)
    return (cdist(positions, positions[occupied.ravel()]).min(axis=1) > layer + 1e-9).reshape(dims)


@pytest.mark.parametrize("geometry, dims", [("hex", (30, 30)), ("square", (30, 30)), ("moore", (24, 24, 24))])
def test_a_hollow_in_the_tissue_is_not_stirred_medium(geometry, dims):
    """A hole wider than the unstirred layer counted as medium and got its oxygen, in the middle of the tissue."""
    from lgca.examples import tumour_spheroid as ts

    distance = ts._distance(geometry, dims)
    shell = (distance >= 5) & (distance <= 8)
    far = _far_from(geometry, dims, shell, 3.0)
    assert far[distance < 5].any()
    np.testing.assert_array_equal(ts._stirred(geometry, dims, shell, 3.0), far & (distance > 8))
    # half a shell is open: the medium reaches in as far as the unstirred layer lets it
    half = shell & (ts._positions(geometry, dims)[0] < dims[0] / 2)
    np.testing.assert_array_equal(ts._stirred(geometry, dims, half, 3.0), _far_from(geometry, dims, half, 3.0))


@pytest.mark.parametrize("layer", [0.0, 1.0])
def test_a_closed_ring_of_single_nodes_encloses_its_hollow(layer):
    """Medium reaches the neighbours of the lattice, not the next but one: a ring one node thick is closed."""
    from lgca.examples import tumour_spheroid as ts

    dims = (20, 20)
    for row in (9, 10):  # the hexagonal rows are shifted by turns
        x, y = ts._positions("hex", dims)
        distance = np.hypot(x - x[9, row], y - y[9, row])
        disc = distance < 4.5
        ring = np.zeros(dims, dtype=bool)
        for i, j in np.argwhere(disc):  # the nodes of the disc with a neighbour outside
            ring[i, j] = not disc[np.hypot(x - x[i, j], y - y[i, j]) < 1.01].all()
        stirred = ts._stirred("hex", dims, ring, layer)
        np.testing.assert_array_equal(stirred, _far_from("hex", dims, ring, layer) & ~disc)


def test_the_core_of_a_spheroid_stays_without_oxygen_when_it_dissolves():
    """The stirred medium inside the dissolved core supplied it with 140 mmHg of oxygen, and cells divided there."""
    from lgca.examples import tumour_spheroid as ts

    spec = ts.build_spec("hex", dims=(40, 40), steps=1, radius=360.0)
    distance = ts._distance("hex", (40, 40))
    nodes = spec.state.nodes.copy()
    nodes[distance <= 5] = 0  # the necrotic core has dissolved
    fields = {**spec.state.fields, "medium": ts._stirred("hex", (40, 40), nodes.any(axis=(-2, -1)), 3.0)}
    model = build_model(replace(spec, state=replace(spec.state, nodes=nodes, fields=fields)))
    model.step()
    oxygen = model.lgca.oxygen[model.lgca.nonborder] * ts.DEFAULT.medium_oxygen
    assert oxygen[distance <= 5].max() < 1
    assert oxygen[0, 0] == pytest.approx(140, rel=1e-3)


@pytest.mark.parametrize("doubling_time", [20.0, 5.0, 1.0])
def test_the_cells_of_a_spheroid_double_in_the_doubling_time(doubling_time):
    """Cells that divide with probability p per step grow by the factor 1 + p, but p was 1 - 2^(-1/T), the
    probability of an event that a cell undergoes once: they doubled in 20.7 instead of 20 hours."""
    from lgca.examples import tumour_spheroid as ts

    parameters = ts.Parameters(doubling_time=doubling_time)
    assert (1 + ts.lattice_parameters(parameters)["division"]) ** doubling_time == pytest.approx(2)


def test_a_spheroid_refuses_to_double_faster_than_once_per_step():
    from lgca.examples import tumour_spheroid as ts

    with pytest.raises(ValueError, match="doubling_time must be at least 1 hour, one step"):
        ts.lattice_parameters(ts.Parameters(doubling_time=0.5))
