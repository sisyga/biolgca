"""Regression tests for the lattice state, the cell table, mutations and rules (December 2026)."""

import numpy as np
import pytest

from lgca.fields import PDESpec
from lgca.lattice_state import LatticeState
from lgca.model import ModelSpec, SpaceSpec, StateSpec, TimeSpec, build_model
from lgca.pipeline import InteractionPipelineSpec, ReorientationSpec, ReorientationTermSpec
from lgca.rules import interaction

FAMILIES = {"classical": (True, False), "nove": (False, False), "ib": (True, True), "nove_ib": (False, True)}
IDENTITY = ("ib", "nove_ib")
DIMS = {"lin": (12,), "square": (6, 6), "hex": (6, 6), "cubic": (4, 4, 4), "moore": (3, 3, 3)}


def _spec(operators, family="classical", geometry="square", *, dims=None, steps=1, seed=3, boundary="periodic",
          **state):
    volume_exclusion, identity_based = FAMILIES[family]
    state = {"density": 1.5, "restchannels": 1, **state}
    return ModelSpec(
        space=SpaceSpec(geometry=geometry, dims=dims or DIMS[geometry], boundary=boundary),
        state=StateSpec(volume_exclusion=volume_exclusion, identity_based=identity_based, **state),
        time=TimeSpec(steps=steps, seed=seed),
        dynamics=InteractionPipelineSpec(operators=operators))


def _step(rule, family="classical", geometry="square", **options):
    """Run one step of ``rule``; returns the compiled model."""
    model = build_model(_spec([rule()], family, geometry, **options))
    model.step()
    return model


# ------------------------------------------------------------------ cell table


@pytest.mark.parametrize("family", IDENTITY)
@pytest.mark.parametrize("positions", [[7, 2, 5], [-1, 0], [3, -2, 0, 9], [4], [], "reversed", "mask"])
def test_set_trait_gives_every_position_its_own_value(family, positions):
    seen = {}

    @interaction(kind="phenotype_switch", families=IDENTITY)
    def write(state):
        cells = state.cells
        which = (np.arange(len(cells))[::-1] if positions == "reversed"
                 else cells["x"] % 2 == 0 if positions == "mask" else positions)
        expected = cells["x"].copy()
        index = which if len(which) else np.zeros(0, dtype=int)
        values = 100.0 + np.arange(len(expected[index]))
        expected[index] = values
        cells.set_trait(which, "x", values)
        seen["got"], seen["expected"] = cells["x"], expected

    model = build_model(_spec([write()], family, traits={"x": 0.0}))
    model.lgca.props["x"][:] = np.arange(len(model.lgca.props["x"]), dtype=float)
    model.step()
    np.testing.assert_array_equal(seen["got"], seen["expected"])


@pytest.mark.parametrize("family", IDENTITY)
def test_repeated_positions_take_one_value_but_not_several(family):
    @interaction(kind="phenotype_switch", families=IDENTITY)
    def repeat(state):
        cells = state.cells
        cells.set_trait([4, 4, 1], "x", 5.0)
        assert np.flatnonzero(cells["x"] == 5.0).tolist() == [1, 4]
        with pytest.raises(ValueError, match="cell positions repeat"):
            cells.set_trait([4, 4, 1], "x", [1.0, 2.0, 3.0])

    _step(repeat, family, traits={"x": 0.0})


@pytest.mark.parametrize("family", IDENTITY)
@pytest.mark.parametrize("operation", ["kill", "divide", "move", "pick", "set_trait", "found_families"])
@pytest.mark.parametrize("inverted", [False, True])
def test_an_integer_array_with_a_0_or_1_per_cell_is_refused_as_a_selection(family, operation, inverted):
    arguments = {"move": ("all",), "pick": (1,), "set_trait": ("infected", 1)}.get(operation, ())

    @interaction(kind="birth_death", families=IDENTITY)
    def select(state):
        cells = state.cells
        infected = (np.arange(len(cells)) % 3 == 0).astype(int)
        with pytest.raises(ValueError, match="which == 1"):
            getattr(cells, operation)(~infected if inverted else infected, *arguments)
        getattr(cells, operation)(infected == 1, *arguments)
        getattr(cells, operation)([0, 1], *arguments)  # positions

    _step(select, family, traits={"infected": 0})


# --------------------------------------------------------------- lattice state


@pytest.mark.parametrize("family,n_species", [("classical", 1), ("classical", 2), ("nove", 1), ("nove", 2),
                                              ("ib", 1), ("nove_ib", 1)])
def test_counts_read_before_an_operation_keep_their_values(family, n_species):
    @interaction(kind="birth_death", families=tuple(FAMILIES))
    def grow_and_die(state):
        operations = {"remove": lambda: state.remove_cells(0.5), "divide": lambda: state.divide_cells(0.5),
                      "shuffle": state.shuffle_cells}
        if not state.volume_exclusion:
            operations["divide into the same channel"] = lambda: state.divide_cells(0.5, channels="same")
        if not state.identity_based:
            operations["add"] = lambda: state.add_cells(1)
        if state.n_species == 2:
            operations["switch"] = lambda: state.switch_phenotype([[0, 0.5], [0.5, 0]])
        for name, operation in operations.items():
            before, copy, dtype = state.counts, state.counts.copy(), state.counts.dtype
            change = operation()
            np.testing.assert_array_equal(before, copy, err_msg=name)
            assert np.any(state.counts != before), name
            if name in ("remove", "divide", "add"):
                np.testing.assert_array_equal(np.abs(state.counts.astype(int) - before).sum(axis=-1), change)
            if not state.identity_based:
                assert state.counts.dtype == dtype, name  # small integers with volume exclusion

    _step(grow_and_die, family, n_species=n_species)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("geometry", DIMS)
def test_the_velocities_shared_by_all_models_are_read_only(geometry, family):
    @interaction(kind="reorientation", families=tuple(FAMILIES))
    def unit_velocities(state):
        c = state.c
        c /= 2 * np.linalg.norm(c, axis=0)

    model = build_model(_spec([unit_velocities()], family, geometry))
    shared = {name: value for base in type(model.lgca).__mro__ for name, value in vars(base).items()
              if isinstance(value, np.ndarray)}
    before = {name: value.copy() for name, value in shared.items()}
    assert "c" in shared
    try:
        with pytest.raises(ValueError, match="read-only"):
            model.step()
        for name, value in shared.items():
            assert not value.flags.writeable, name
            np.testing.assert_array_equal(value, before[name])
    finally:  # do not spoil the other tests where the write succeeds
        for name, value in shared.items():
            if value.flags.writeable:
                value[...] = before[name]


@pytest.mark.parametrize("family,n_species", [("classical", 2), ("nove", 2), ("ib", 1), ("nove_ib", 1)])
def test_a_sensing_state_refuses_every_operation(family, n_species):
    @interaction(kind="birth_death", families=tuple(FAMILIES))
    def change_the_view(state):
        view, before = state.sensing(state.n_species - 1), state.counts
        operations = [lambda: view.remove_cells(1.0), lambda: view.divide_cells(1.0), view.shuffle_cells,
                      lambda: view.set_field("signal", np.zeros(state.dims))]
        if state.identity_based:
            everyone = np.ones(len(view.cells), dtype=bool)
            np.testing.assert_array_equal(view.cells.label, state.cells.label)
            operations += [lambda: view.cells.kill(everyone), lambda: view.cells.set_trait(everyone, "x", 1.0)]
        else:
            operations += [lambda: view.add_cells(1), lambda: setattr(view, "counts", 0 * view.counts)]
        for operation in operations:
            with pytest.raises(TypeError, match="sensing.. is for reading only and cannot .*change the state itself"):
                operation()
        with pytest.raises(TypeError, match="cannot be committed"):
            view.commit()
        np.testing.assert_array_equal(state.counts, before)
        assert np.all(state.field("signal") == 1)

    traits = {"traits": {"x": 0.0}} if family in IDENTITY else {}
    _step(change_the_view, family, n_species=n_species, fields={"signal": 1.0}, **traits)


@pytest.mark.parametrize("family", IDENTITY)
def test_a_term_with_a_trait_and_sensed_species_runs_in_identity_based_models(family):
    def run(**sensed):
        term = ReorientationTermSpec("resting", parameters={"probability": {"max": "p_rest"}}, **sensed)
        model = build_model(_spec([ReorientationSpec(terms=[term])], family, traits={"p_rest": 0.7}))
        model.step()
        return model.lgca.cell_density.copy(), model.lgca.rng.random()

    (density, draw), (sensed_density, sensed_draw) = run(), run(sensed_species=0)  # the only species
    np.testing.assert_array_equal(sensed_density, density)
    assert sensed_draw == draw


@pytest.mark.parametrize("family", FAMILIES)
def test_repeated_channel_indices_are_refused(family):
    @interaction(kind="birth_death", families=tuple(FAMILIES))
    def aim(state):
        operations = [lambda channels: state.shuffle_cells(channels),
                      lambda channels: state.divide_cells(0.5, channels=channels)]
        if state.identity_based:
            operations += [lambda channels: state.cells.move([0, 1, 2], channels), state.cells.in_channels,
                           lambda channels: state.cells.divide([0, 1, 2], channels=channels)]
        else:
            operations += [lambda channels: state.add_cells(1, channels=channels)]
        for operation in operations:
            for channels in ([0, 0, 0, 0, 1], np.arange(30) % state.K):  # a 0/1 mask, a channel per cell
                with pytest.raises(ValueError, match="channel indices repeat.*one set for all cells"):
                    operation(channels)
            operation([4, 0])

    _step(aim, family)


@pytest.mark.parametrize("channels,message", [
    (4, r"got 4; write one channel as a list, e.g. \[4\]"), ([[1]], "a sequence of channel indices"),
    ([0.0, 1.0], "must be integers"), ([5], "between 0 and 4"), ([], "is empty")])
def test_a_wrong_channel_set_is_refused_with_its_own_reason(channels, message):
    from lgca.lattice_state import channel_mask

    with pytest.raises(ValueError, match=message):
        channel_mask(channels, 5, 4)


@pytest.mark.parametrize("boundary", ["periodic", "reflecting", "pde"])
@pytest.mark.parametrize("geometry", DIMS)
def test_the_gradient_follows_a_field_written_through_nonborder(geometry, boundary):
    pde = PDESpec(field="signal", diffusion=0.1, decay=0.1, boundary={"value": 2.0})
    model = build_model(_spec([pde] if boundary == "pde" else [{"name": "random_walk"}], geometry=geometry,
                              boundary="periodic" if boundary == "periodic" else "reflecting",
                              fields={"signal": 0.0}))
    lgca, dims = model.lgca, DIMS[geometry]
    for values in (np.random.default_rng(5).random(dims), np.full(dims, 2.0)):
        lgca.signal[lgca.nonborder] = values  # the ghost nodes keep the initial values
        reference = LatticeState(lgca)
        reference.set_field("signal", values)
        gradient = LatticeState(lgca).gradient("signal")
        np.testing.assert_allclose(gradient, reference.gradient("signal"), atol=1e-12)
    np.testing.assert_allclose(gradient, 0, atol=1e-12)  # of the uniform field


@pytest.mark.parametrize("boundary", ["periodic", "reflecting"])
def test_chemotaxis_does_not_follow_the_edge_of_a_uniform_field_written_between_steps(boundary):
    """With a uniform signal no cell prefers a direction, also next to the edge."""
    operator = ReorientationSpec(terms=[ReorientationTermSpec("chemotaxis", beta=2.0, parameters={"field": "signal"})])
    model = build_model(_spec([operator], geometry="lin", dims=(4,), density=0.5, boundary=boundary,
                              fields={"signal": 0.0}))
    lgca = model.lgca
    lgca.signal[lgca.nonborder] = 1.0
    term = model.pipeline.operators[0].terms[0]
    term.prepare(lgca)
    np.testing.assert_allclose(term.weights, 0, atol=1e-12)
