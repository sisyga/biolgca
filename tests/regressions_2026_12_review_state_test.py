"""Regression tests for the lattice state and cells: findings of the reviews after the fixes of December 2026."""

import warnings
from math import comb

import numpy as np
import pytest

from lgca import get_lgca, lattice_state
from lgca.lattice_state import LatticeState, random_occupancy
from lgca.model import ModelSpec, SpaceSpec, StateSpec, TimeSpec, build_model
from lgca.pipeline import (
    InteractionPipelineSpec,
    ReorientationSpec,
    ReorientationTermSpec,
)
from lgca.rules import interaction
from lgca.switching import switch_cue

FAMILIES = {"classical": (True, False), "nove": (False, False), "ib": (True, True), "nove_ib": (False, True)}
IDENTITY = ("ib", "nove_ib")
DIMS = {"lin": (12,), "square": (6, 7), "hex": (6, 6), "cubic": (4, 4, 5), "moore": (4, 4, 4)}


def _spec(operators, family="classical", geometry="square", *, dims=None, steps=1, seed=3, boundary="periodic",
          propagation=True, **state):
    volume_exclusion, identity_based = FAMILIES[family]
    state = {"density": 1.5, "restchannels": 1, **state}
    return ModelSpec(
        space=SpaceSpec(geometry=geometry, dims=dims or DIMS[geometry], boundary=boundary),
        state=StateSpec(volume_exclusion=volume_exclusion, identity_based=identity_based, **state),
        time=TimeSpec(steps=steps, seed=seed),
        dynamics=InteractionPipelineSpec(operators=operators, propagation=propagation))


def _step(rule, family="classical", geometry="square", *, steps=1, **options):
    """Run ``steps`` steps of ``rule``; returns the compiled model."""
    model = build_model(_spec([rule()], family, geometry, **options))
    for _ in range(steps):
        model.step()
    return model


# ------------------------------------------------------------- many channels


@pytest.fixture
def small_tables(monkeypatch):
    """Fail, rather than fill the memory, where more states are listed than the limits allow."""
    list_states = lattice_state.occupations

    def occupations(channels, cells):
        assert comb(int(channels), int(cells)) <= 1_000_000, f"lists all states of {cells} cells in {channels} channels"
        return list_states(channels, cells)

    lattice_state._state_table.cache_clear()
    monkeypatch.setattr(lattice_state, "occupations", occupations)
    yield
    lattice_state._state_table.cache_clear()


@pytest.mark.parametrize("family", ["classical", "ib"])
@pytest.mark.parametrize("restchannels", [59, 60, 100])  # 2**63 and 2**64 overflow int64
@pytest.mark.parametrize("channels", ["all", "rest"])
def test_cells_are_shuffled_among_63_channels_and_more(small_tables, family, restchannels, channels):
    model = build_model(_spec([{"name": "random_walk", "parameters": {"channels": channels}}], family,
                              dims=(4, 4), density=20.0, restchannels=restchannels, propagation=False))
    before = LatticeState(model.lgca)
    model.step()
    after = LatticeState(model.lgca)
    np.testing.assert_array_equal(after.density, before.density)
    assert not np.array_equal(after.counts, before.counts)
    if family == "ib":
        assert sorted(after.cells.label) == sorted(before.cells.label)


def test_the_number_of_channels_may_be_a_numpy_integer(small_tables):
    number = np.array([0, 1, 30, 63])
    drawn = [random_occupancy(np.random.default_rng(1), number, channels) for channels in (63, np.int64(63))]
    np.testing.assert_array_equal(drawn[0].sum(axis=-1), number)
    np.testing.assert_array_equal(*drawn)


# ------------------------------------------------- fields stored without ghost nodes


@pytest.mark.parametrize("boundary", ["periodic", "reflecting", "absorbing"])
@pytest.mark.parametrize("geometry", DIMS)
def test_a_field_attached_without_ghost_nodes_gets_those_of_its_boundary_condition(geometry, boundary):
    dims = DIMS[geometry]
    values = 1 + np.random.default_rng(5).random(dims)
    given = build_model(_spec([], geometry=geometry, boundary=boundary, fields={"signal": values})).lgca
    attached = build_model(_spec([], geometry=geometry, boundary=boundary)).lgca
    attached.signal = values
    expected = LatticeState(given).gradient("signal")
    np.testing.assert_allclose(LatticeState(attached).gradient("signal"), expected, atol=1e-12)
    np.testing.assert_array_equal(LatticeState(attached).field("signal"), values)
    state = LatticeState(attached)
    state.set_field("signal", values)  # written, not committed
    np.testing.assert_allclose(state.gradient("signal"), expected, atol=1e-12)
    attached.signal = np.full(dims, 2.0)
    np.testing.assert_allclose(LatticeState(attached).gradient("signal"), 0, atol=1e-12)


@pytest.mark.parametrize("boundary", ["reflecting", "absorbing"])
@pytest.mark.parametrize("geometry,dims", [("lin", 40), ("square", (20, 20)), ("hex", (20, 20)), ("cubic", (8, 8, 8))])
def test_the_default_chemotaxis_does_not_push_cells_off_the_walls(geometry, dims, boundary):
    """Beyond the walls the default concentration was 0, so the gradient was steepest there."""
    lgca = get_lgca(geometry=geometry, dims=dims, bc=boundary, density=0.2, seed=1, interaction="chemotaxis")
    steepness = np.linalg.norm(LatticeState(lgca).gradient("concentration"), axis=-1)
    inner = steepness[tuple(slice(1, -1) for _ in steepness.shape)]
    assert steepness.max() <= inner.max() * (1 + 1e-12)
    spec = _spec([], geometry=geometry, dims=np.atleast_1d(dims).tolist(), boundary=boundary,
                 fields={"concentration": np.asarray(lgca.concentration)})
    np.testing.assert_allclose(LatticeState(lgca).gradient("concentration"),
                               LatticeState(build_model(spec).lgca).gradient("concentration"), atol=1e-12)


# ---------------------------------------------------- positions that look like a mask


@pytest.mark.parametrize("family", IDENTITY)
@pytest.mark.parametrize("n_cells", [3, 4, 5, 19, 20, 60])
@pytest.mark.parametrize("inverted", [False, True])
def test_positions_that_look_like_a_mask_are_positions(family, n_cells, inverted):
    """Positions drawn with replacement are all 0 or 1 now and then: a run stopped at a random step."""

    @interaction(kind="birth_death", families=IDENTITY)
    def select(state):
        cells = state.cells
        assert len(cells) == n_cells
        positions = np.arange(n_cells) % 2
        cells.set_trait(~positions if inverted else positions, "x", 1.0)
        expected = [n_cells - 2, n_cells - 1] if inverted else [0, 1]
        assert np.flatnonzero(cells["x"]).tolist() == expected
        cells.set_trait(expected, "x", 0.0)

    nodes = np.zeros((20, 20, 5), dtype=bool if family == "ib" else int)
    nodes.reshape(-1)[:n_cells] = 1
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _step(select, family, dims=(20, 20), nodes=nodes, density=None, steps=4, traits={"x": 0.0})
    messages = [str(warning.message) for warning in caught]
    assert len(messages) == (n_cells >= 20), messages  # once per model, not every step
    assert all("which == 1" in message for message in messages)
    assert all(warning.category is UserWarning for warning in caught)


@pytest.mark.parametrize("family", IDENTITY)
def test_infecting_random_cells_of_a_small_population_never_stops(family):
    @interaction(kind="phenotype_switch", families=IDENTITY)
    def infect(state):
        cells = state.cells
        cells.set_trait(state.rng.integers(0, len(cells), len(cells)), "x", 1.0)

    nodes = np.zeros((6, 6, 5), dtype=bool if family == "ib" else int)
    nodes[0, 0, :3] = 1
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _step(infect, family, dims=(6, 6), nodes=nodes, density=None, steps=100, traits={"x": 0.0})
