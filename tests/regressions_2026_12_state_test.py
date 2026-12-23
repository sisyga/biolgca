"""Regression tests for the lattice state, the cell table, mutations and rules (December 2026)."""

import copy
import pickle
import warnings

import numpy as np
import pytest

from lgca.fields import PDESpec, reaction
from lgca.lattice_state import LatticeState
from lgca.model import ModelSpec, SpaceSpec, StateSpec, TimeSpec, build_model
from lgca.mutations import mutation_effect, parse_mutation
from lgca.pipeline import (
    InteractionPipelineSpec,
    ReorientationSpec,
    ReorientationTermSpec,
)
from lgca.rules import interaction, reorientation_term, stack
from lgca.switching import switch_cue
from lgca.testing import InteractionCheckError, check_interaction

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
def test_an_integer_array_with_a_0_or_1_per_cell_warns_as_a_selection(family, operation, inverted):
    arguments = {"move": ("all",), "pick": (1,), "set_trait": ("infected", 1)}.get(operation, ())

    @interaction(kind="birth_death", families=IDENTITY)
    def select(state):
        cells = state.cells
        infected = (np.arange(len(cells)) % 3 == 0).astype(int)
        with pytest.warns(UserWarning, match="which == 1"):  # valid positions, so it goes on with them
            getattr(cells, operation)(~infected if inverted else infected, *arguments)
        infected = (np.arange(len(cells)) % 3 == 0).astype(int)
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
def test_a_channel_mask_of_integers_is_refused(family):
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
            with pytest.raises(ValueError, match="0/1 mask of integers"):
                operation([0, 0, 0, 0, 1])
            operation([4, 0, 4])  # a repeated index counts once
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


# -------------------------------------------------------- parameters and rules


def _in_place(kind, default):
    """A model step whose user function edits its array parameter ``a`` in place; ``a`` is given unless ``default``."""
    array = np.array([0.5, 0.5])
    given = {} if default else {"a": np.array([0.5, 0.5])}
    rate = {"max": 0.5}

    if kind == "interaction":
        @interaction(kind="birth_death", families=tuple(FAMILIES))
        def halve(state, a=array):
            a *= 0.5

        return array, halve(**given)
    if kind == "stack":
        @stack(kind="reorientation", families=tuple(FAMILIES))
        def halve(state, a=array):
            a *= 0.5
            return [{"name": "random_walk"}]

        return array, halve(**given)
    if kind == "term":
        @reorientation_term(coupling="rest")
        def halve(state, a=array):
            a *= 0.5
            return a[0]

        return array, ReorientationSpec(terms=[halve(**given)])
    if kind == "reaction":
        @reaction(name="halve")
        def halve(state, c, a=array):
            a *= 0.5
            return a[0], 0.0

        return array, PDESpec(field="signal", diffusion=0.1, reactions=[{"name": "halve", **given}])
    if kind == "cue":
        @switch_cue(name="halve")
        def halve(state, a=array):
            a *= 0.5
            return np.full(state.dims, a[0])

        return array, {"name": "birth_death",
                       "parameters": {"birth_rate": {**rate, "cues": [{"name": "halve", **given}]}}}
    if kind == "effect":
        @mutation_effect(name="halve")
        def halve(rng, size, a=array):
            a *= 0.5
            return np.full(size, a[0])

        effect = {"function": "halve", **given}
    else:  # a function itself as the effect
        def effect(rng, size, a=array):
            a *= 0.5
            return np.full(size, a[0])
    return array, {"name": "birth_death", "parameters": {"birth_rate": 0.5, "mutation": {"x": effect}}}


@pytest.mark.parametrize("kind,default", [
    (kind, default) for kind in ("interaction", "stack", "term", "reaction", "cue", "effect", "effect function")
    for default in (False, True) if default or kind != "effect function"])
def test_an_array_parameter_cannot_be_edited_in_place(kind, default):
    """The edit would last for the rest of the run and, of a default, reach every later model."""
    array, operator = _in_place(kind, default)
    traits = {"traits": {"x": 0.0}} if kind.startswith("effect") else {}
    spec = _spec([operator], "nove_ib" if traits else "nove", density=5, fields={"signal": 1.0}, **traits)
    with pytest.raises(ValueError, match="read-only"):
        build_model(spec).step()
    np.testing.assert_array_equal(array, 0.5)


def test_an_array_parameter_keeps_its_value_and_the_callers_array_stays_writable():
    seen, half = [], np.array([0.5])

    @interaction(kind="phenotype_switch", families="nove", n_species=2)
    def switch(state, rates, factor=half):
        rates = rates * factor
        seen.append(rates[0, 1])
        state.switch_phenotype(rates)

    rates = np.array([[0.0, 0.4], [0.0, 0.0]])
    model = build_model(_spec([switch(rates=rates)], "nove", n_species=2))
    for _ in range(3):
        model.step()
    assert seen == [0.2] * 3
    assert rates.flags.writeable and rates[0, 1] == 0.4


# ------------------------------------------------------------------ mutations


@pytest.mark.parametrize("options", [{}, {"operation": "multiply"}, {"operation": "set"},
                                     {"bounds": [-9, 9], "at_bounds": "redraw"}])
@pytest.mark.parametrize("returned", ["a number", "one entry"])
def test_an_effect_function_must_return_one_effect_per_daughter(options, returned):
    """One number gave all daughters that mutated in the same step the same effect."""
    @mutation_effect(name="forgets_size")
    def forgets_size(rng, size):
        return rng.normal() if returned == "a number" else rng.normal(size=1)

    (event,) = parse_mutation({"x": {"function": "forgets_size", **options}})
    effect, rng = event.traits["x"], np.random.default_rng(1)
    with pytest.raises(ValueError, match="one value per daughter.*pass size"):
        effect.apply(rng, np.zeros(5))
    with pytest.raises(ValueError, match="one value per daughter"):
        effect.apply(rng, np.zeros(0))  # so the error does not depend on whether a daughter mutates


@pytest.mark.parametrize("scale", [np.int64(1), np.float32(0.5), np.float64(0.5), 1])
def test_a_mutation_takes_numpy_numbers_as_standard_deviations(scale):
    effect = parse_mutation({"kappa": scale})[0].traits["kappa"]
    expected = np.random.default_rng(1).normal(0, scale, 4)
    np.testing.assert_array_equal(effect.apply(np.random.default_rng(1), np.zeros(4)), expected)


def test_a_mutation_takes_arrays_as_bounds_and_ranges():
    (event,) = parse_mutation({"when": {"x": np.array([0, 5]), "y": np.float32(2)}, "traits": {
        "kappa": {"value": 9.0, "bounds": np.array([0, 5])}, "theta": {"value": 9.0, "bounds": []}}})
    assert event.when == {"x": (0, 5), "y": (2, 2)}
    assert event.traits["kappa"].apply(None, np.zeros(2)).tolist() == [5, 5]
    assert event.traits["theta"].apply(None, np.zeros(2)).tolist() == [9, 9]


@pytest.mark.parametrize("key,value", [("probability", 0.1), ("when", {"x": 0})])
def test_an_event_without_traits_is_not_read_as_a_dict_of_traits(key, value):
    with pytest.raises(ValueError, match=f"mutation has .'{key}'. but no 'traits'"):
        parse_mutation({key: value, "r_b": {"value": 0.1}})
    assert list(parse_mutation({"traits": {key: 0.1}})[0].traits) == [key]  # a trait of that name


# --------------------------------------------------- rules: results and checks


@pytest.mark.parametrize("family,n_species,species_axis", [
    ("classical", 1, True), ("classical", 1, False), ("nove", 2, True), ("ib", 1, True), ("nove_ib", 1, False)])
def test_new_counts_that_a_rule_returns_are_not_lost_in_silence(family, n_species, species_axis):
    @interaction(kind="birth_death", families=tuple(FAMILIES))
    def everyone_dies(state):
        counts = np.zeros_like(state.counts)
        return counts if species_axis else counts[..., 0, :]

    with pytest.raises(TypeError, match="everyone_dies returned an array of cell numbers.*state.counts = counts"):
        _step(everyone_dies, family, n_species=n_species)


def test_other_return_values_of_a_rule_are_ignored():
    @interaction(kind="birth_death", families=("classical", "nove"))
    def returns_the_result_of_an_operation(state, last):
        if last == "switch":  # shape dims + (2, 2), as the counts of two species in two channels
            return state.switch_phenotype([[0, 0.5], [0.5, 0]])
        if last == "remove":
            return state.remove_cells(0.5)
        if last == "field":
            state.set_field("signal", np.ones(state.dims))
            return 2 * state.counts
        return state.counts  # as they were

    for last in ("switch", "remove", "field", "counts"):
        for family in ("classical", "nove"):
            operator = returns_the_result_of_an_operation(last=last)
            build_model(_spec([operator], family, "lin", n_species=2, restchannels=0, density=1,
                              fields={"signal": 0.0})).step()


@pytest.mark.parametrize("geometry", ["square", "hex"])
@pytest.mark.parametrize("cells", [10, 1_000_000, 10**15])
def test_momentum_is_checked_to_the_last_cell(cells, geometry):
    @interaction(kind="reorientation", families="nove", conserves="momentum")
    def collide(state, turn_one_back):
        counts = state.counts.copy()
        half = state.velocitychannels // 2
        counts[..., [0, half]] -= 1  # a head-on collision of two cells keeps the momentum
        counts[..., [1, 1 + half]] += 1
        if turn_one_back:
            counts[..., 0] -= 1
            counts[..., half] += 1
        state.counts = counts

    nodes = np.zeros(DIMS[geometry] + ({"square": 4, "hex": 6}[geometry],), dtype=np.int64)
    nodes[..., 0], nodes[..., 1], nodes[..., nodes.shape[-1] // 2] = cells, cells // 3, 5
    for turn_one_back in (False, True):
        model = build_model(_spec([collide(turn_one_back=turn_one_back)], "nove", geometry, restchannels=0,
                                  density=None, nodes=nodes))
        if turn_one_back:
            with pytest.raises(ValueError, match="conserves momentum"):
                model.step()
        else:
            model.step()


def _returns_nothing(state):
    """A function whose author forgot the return."""


@pytest.mark.parametrize("kind", ["term", "cue", "stack", "stack of one entry"])
def test_a_missing_return_is_named(kind):
    if kind == "term":
        operator = ReorientationSpec(terms=[reorientation_term(_returns_nothing, coupling="rest")()])
    elif kind == "cue":
        switch_cue(_returns_nothing)
        operator = {"name": "birth_death", "parameters": {"birth_rate": {"max": 1, "cues": [
            {"name": "_returns_nothing"}]}}}
    else:
        function = _returns_nothing if kind == "stack" else lambda state: {"name": "random_walk"}
        operator = stack(function, kind="reorientation", families=tuple(FAMILIES), name="_returns_nothing")()
    message = "must return a list of operator entries.*random_walk" if kind == "stack of one entry" else \
        "is a return missing"
    with pytest.raises(ValueError, match=f"_returns_nothing.*{message}"):
        build_model(_spec([operator])).step()


def test_check_interaction_says_how_to_pass_the_parameters_of_an_entry():
    @interaction(kind="birth_death", families="classical", name="decay")
    def decay(state, rate=0.1):
        state.remove_cells(rate)

    with pytest.raises(TypeError, match=r"separately, e.g. check_interaction\('decay', {'rate': 0.2}\)"):
        check_interaction(decay(rate=0.2))
    with pytest.raises(InteractionCheckError, match="returned an array of cell numbers"):
        check_interaction(interaction(lambda state: state.counts + 1, kind="birth_death", families="nove",
                                      name="lost"), geometries=("lin",))


# ------------------------------------------------------------- misspelt attributes


@pytest.mark.parametrize("family", FAMILIES)
def test_an_attribute_that_the_state_does_not_have_warns_once_and_names_the_right_one(family):
    @interaction(kind="birth_death", families=tuple(FAMILIES), name="slips_of_the_pen")
    def slips(state):
        state.count = 0 * state.counts
        state.signal = np.zeros(state.dims)
        state.helper = 1  # may be meant
        assert state.helper == 1
        if state.identity_based:
            state.cells.r_b = 0.9

    traits = {"traits": {"r_b": 0.2}} if family in IDENTITY else {}
    model = build_model(_spec([slips()], family, steps=3, fields={"signal": 1.0}, **traits))
    before = model.lgca.cell_density[model.lgca.nonborder].sum()
    with warnings.catch_warnings(record=True) as shown:
        warnings.simplefilter("always")
        model.run(showprogress=False)
    messages = [str(warning.message) for warning in shown if "changes nothing in the model" in str(warning.message)]
    expected = ["did you mean state.counts?", "state.set_field('signal', values)", "a local variable"]
    expected += ["state.cells.set_trait(which, 'r_b', values)"] if family in IDENTITY else []
    assert len(messages) == len(expected)
    assert all(advice in message for advice, message in zip(expected, messages))
    assert all(warning.filename == __file__ for warning in shown)
    assert model.lgca.cell_density[model.lgca.nonborder].sum() == before


def test_the_attributes_of_a_state_can_be_set_and_copied_without_a_warning():
    model = build_model(_spec([], "nove"))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        state = LatticeState(model.lgca)
        state.counts = state.counts
        copy.copy(state).fields_read = {"signal"}
        pickle.loads(pickle.dumps(state))
    with pytest.raises(AttributeError):
        state.density = 1  # follows from the counts


def test_check_interaction_shows_a_misspelt_attribute_once():
    @interaction(kind="birth_death", families=("classical", "nove"), register=False)
    def slip(state):
        state.count = 0 * state.counts

    with pytest.warns(UserWarning, match="did you mean state.counts") as shown:
        assert check_interaction(slip).passed
    assert len(shown) == 1
