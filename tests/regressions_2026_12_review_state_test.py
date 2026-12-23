"""Regression tests for the lattice state and cells: findings of the reviews after the fixes of December 2026."""

import warnings
from math import comb

import numpy as np
import pytest

from lgca import get_lgca, lattice_state
from lgca.lattice_state import LatticeState, channel_mask, random_occupancy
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
    # an animation that an earlier test left behind may be freed here, with a warning of matplotlib
    messages = [message for message in (str(warning.message) for warning in caught)
                if not message.startswith("Animation was deleted")]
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


# ------------------------------------------------------------------ channel sets


@pytest.mark.parametrize("geometry", ["lin", "hex"])
@pytest.mark.parametrize("family", FAMILIES)
def test_a_repeated_channel_index_counts_once(family, geometry):
    """In 1D both neighbours of a direction are the channel opposite, so rules for any lattice repeat it."""

    @interaction(kind="birth_death", families=tuple(FAMILIES))
    def turn(state):
        v = state.velocitychannels
        around = [-1 % v, 1 % v, v]
        inside = np.zeros(state.K, dtype=bool)
        inside[around] = True
        operations = [lambda channels: state.shuffle_cells(channels),
                      lambda channels: state.divide_cells(0.5, channels=channels)]
        if state.identity_based:
            operations += [lambda channels: state.cells.move([0, 1], channels),
                           lambda channels: state.cells.divide([0, 1], channels=channels)]
        else:
            operations += [lambda channels: state.add_cells(1, channels=channels)]
        for operation in operations:
            results = []
            for channels in (around, inside):
                start, stream = LatticeState(state._lgca), state.rng.bit_generator.state
                operation(channels)
                results.append(state.counts)
                state._counts, state.rng.bit_generator.state = start._counts, stream
                if state.identity_based:
                    state.cells._set(label=start.cells.label, index=start.cells.index, channel=start.cells.channel)
            np.testing.assert_array_equal(*results)

    _step(turn, family, geometry, restchannels=2)


@pytest.mark.parametrize("family", FAMILIES)
def test_a_direction_and_its_neighbours_are_a_channel_set_with_one_rest_channel_in_1d(family):
    """They are three indices 0 and 1 for three channels, like a mask."""

    @interaction(kind="birth_death", families=tuple(FAMILIES))
    def turn(state):
        v = state.velocitychannels
        for i in range(v):
            state.shuffle_cells([i, (i + 1) % v, (i - 1) % v])

    for geometry in ("lin", "hex"):
        _step(turn, family, geometry, restchannels=1)
    np.testing.assert_array_equal(channel_mask([1, 0, 0], 3, 2), [True, True, False])
    with pytest.raises(ValueError, match="0/1 mask"):
        channel_mask([1, 0, 0, 1], 4, 2)


@pytest.mark.parametrize("family", FAMILIES)
def test_a_0_1_mask_of_integers_is_refused_as_a_channel_set(family):
    @interaction(kind="birth_death", families=tuple(FAMILIES))
    def aim(state):
        operations = [state.shuffle_cells, lambda channels: state.divide_cells(0.5, channels=channels)]
        if state.identity_based:
            operations += [lambda channels: state.cells.move([0, 1, 2], channels), state.cells.in_channels]
        for operation in operations:
            for mask in ([0, 0, 0, 0, 1], [1, 1, 1, 1, 0]):
                with pytest.raises(ValueError, match=r"0/1 mask.*astype\(bool\)"):
                    operation(mask)
                operation(np.array(mask).astype(bool))

    _step(aim, family)


@pytest.mark.parametrize("family", IDENTITY)
@pytest.mark.parametrize("operation", ["move", "divide"])
def test_a_channel_per_cell_warns_once(family, operation):
    @interaction(kind="birth_death", families=IDENTITY)
    def aim(state):
        cells = state.cells
        getattr(cells, operation)([0, 1, 2], channels=[3, 4, 3])                  # a set written by hand
        getattr(cells, operation)(np.arange(12), channels=np.arange(11) % state.K)  # not one per cell
        assert not caught or state.step > 1
        getattr(cells, operation)(np.arange(12), channels=np.arange(12) % state.K)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _step(aim, family, steps=3)
    messages = [str(warning.message) for warning in caught]
    assert len(messages) == 1 and "one set for all cells" in messages[0], messages


# ---------------------------------------------------------- species of nested views


def _crowds():
    """Species 0 everywhere, species 1 crowds the left half, species 2 the right half (rest channel)."""
    nodes = np.zeros((40, 3, 3), dtype=int)
    nodes[:, 0, 0] = 1
    nodes[:20, 1, 2] = 5
    nodes[20:, 2, 2] = 5
    return nodes


def _resting_model(outer, inner):
    cue = {"name": "density", "kappa": 200.0, "theta": 0.5, "sensed_species": inner}
    term = ReorientationTermSpec("resting", parameters={"probability": {"cues": [cue]}}, sensed_species=outer)
    return build_model(_spec([ReorientationSpec(terms=[term])], "nove", "lin", dims=(40,), nodes=_crowds(),
                             density=None, n_species=3, capacity=5, propagation=False))


@pytest.mark.parametrize("outer,inner,crowded", [
    (None, [1], 1), ([1, 2], [1], 1), ([1, 2], [2], 2), ([1], [1], 1), (2, 2, 2), ([1, 2], [0, 2], 2)])
def test_a_cue_inside_a_term_senses_the_species_it_names(outer, inner, crowded):
    model = _resting_model(outer, inner)
    model.step()
    rests = LatticeState(model.lgca).counts[:, 0, 2] == 1
    np.testing.assert_array_equal(rests, (np.arange(40) < 20) == (crowded == 1))


def test_a_view_of_a_view_counts_the_species_that_it_shows():
    """``sensing`` goes with ``n_species`` and the species axis, so that a term can visit every species it is shown."""
    lgca = build_model(_spec([], "nove", "lin", dims=(40,), nodes=_crowds(), density=None, n_species=3,
                             capacity=5)).lgca
    state = LatticeState(lgca)
    for shown in ([0], [1], [2], [0, 1], [0, 2], [1, 2], [0, 1, 2]):
        view = state.sensing(shown)
        assert view.n_species == len(shown)
        for row, species in enumerate(shown):
            np.testing.assert_array_equal(view.sensing(row).counts, state.sensing(species).counts)
            np.testing.assert_array_equal(view.sensing(row).sensing(0).counts, state.sensing(species).counts)
        with pytest.raises(ValueError, match="does not exist"):
            view.sensing(len(shown))


def test_a_cue_that_senses_none_of_the_terms_species_is_refused_at_build():
    with pytest.raises(ValueError, match=r"species \[0\] .*species \[1, 2\]"):
        _resting_model([1, 2], [0])


# ------------------------------------------------------------------ cues only read


_CHANGES = {
    "remove_cells": lambda state: state.remove_cells(0.5),
    "shuffle_cells": lambda state: state.shuffle_cells(),
    "counts": lambda state: setattr(state, "counts", 0 * state.counts),
    "set_field": lambda state: state.set_field("signal", np.zeros(state.dims)),
    "commit": lambda state: state.commit(),
    "kill": lambda state: state.cells.kill([0, 1]),
    "set_trait": lambda state: state.cells.set_trait([0, 1], "x", 5.0),
}


def _rules(probability, family):
    """The rules that take a probability with cues, for models of ``family``."""
    rules = {"birth_death": {"birth_rate": probability}, "go_or_rest": {"probability": probability}}
    if family in IDENTITY:
        rules["trait_switch"] = {"switch": {
            "probability": probability, "traits": {"x": {"value": 1.0, "operation": "set"}}}}
    else:
        rules["phenotype_switch"] = {"rates": [[0, probability], [0, 0]]}
    return rules


@pytest.mark.parametrize("rule,family,change", [
    (rule, family, change) for family in FAMILIES for rule in _rules(None, family) for change in _CHANGES
    if not (change in ("kill", "set_trait") and family not in IDENTITY or change == "counts" and family in IDENTITY)])
@pytest.mark.parametrize("sensed", [{}, {"sensed_species": 0}])
def test_a_cue_cannot_change_the_state(rule, family, change, sensed):

    @switch_cue
    def meddling(state):
        _CHANGES[change](state)
        return state.density / state.capacity

    parameters = _rules({"max": 0.0, "cues": [{"name": "meddling", **sensed}]}, family)[rule]
    model = build_model(_spec([{"name": rule, "parameters": parameters}], family,
                              n_species=2 if rule == "phenotype_switch" else 1, fields={"signal": 1.0},
                              **({"traits": {"x": 0.0}} if family in IDENTITY else {})))
    before = LatticeState(model.lgca)
    with pytest.raises(TypeError, match="for reading only and cannot .*: cues|cannot be committed"):
        model.step()
    np.testing.assert_array_equal(LatticeState(model.lgca).counts, before.counts)


@pytest.mark.parametrize("family", FAMILIES)
def test_a_cue_reads_the_state_of_its_rule(family):
    """Cells, traits, fields and the cells' own positions, as they are when the rule asks."""
    seen = {}

    @switch_cue
    def looking(state):
        seen["density"], seen["signal"] = state.density, state.field("signal").copy()
        if state.identity_based:
            seen["label"], seen["x"] = state.cells.label, state.cells["x"]
        return state.density / state.capacity

    model = build_model(_spec([{"name": "birth_death", "parameters": {
        "birth_rate": {"max": 0.0, "cues": [{"name": "looking"}]}}}], family, fields={"signal": 3.0},
        propagation=False, **({"traits": {"x": 2.0}} if family in IDENTITY else {})))
    state = LatticeState(model.lgca)
    model.step()
    np.testing.assert_array_equal(seen["density"], state.density)
    assert np.all(seen["signal"] == 3)
    if family in IDENTITY:
        np.testing.assert_array_equal(seen["label"], state.cells.label)
        assert np.all(seen["x"] == 2)
