"""Regression tests for the review of the December 2026 fixes: runs, rollback, reconfigure and changed lattices."""

import copy
import warnings

import numpy as np
import pytest

from lgca import get_lgca, stack
from lgca.base import LGCA_base
from lgca.model import (
    AnalysisSpec,
    ModelSpec,
    SpaceSpec,
    StateSpec,
    TimeSpec,
    build_model,
)
from lgca.operator_base import ConservationLaw, InteractionOperator, PluginInfo
from lgca.pipeline import InteractionPipelineSpec

FAMILIES = {"classical": {}, "nove": {"ve": False}, "ib": {"ib": True}, "nove_ib": {"ve": False, "ib": True}}
GROWING = ["classical", "ib", "nove_ib"]  # the families with birthdeath


def _cells(lgca):
    return int(lgca.cell_density[lgca.nonborder].sum())


# ------------------------------------------------------- named interactions called from a function

def _growing(family, **kwargs):
    options = {**FAMILIES[family], "restchannels": 1 if family == "nove_ib" else 2}
    return get_lgca(geometry="square", dims=(12, 12), density=1.0, seed=1, **options,
                    **{"interaction": "birthdeath", "r_b": 0.9, "r_d": 0.0, **kwargs})


@pytest.mark.parametrize("other", [{"interaction": "random_walk"},
                                   {"interaction": "birthdeath", "r_b": 0.0, "r_d": 0.5}])
@pytest.mark.parametrize("family", GROWING)
def test_a_kept_interaction_runs_with_its_own_parameters(family, other):
    """It took those of the interaction that was set after it, or their defaults, without a warning."""
    lgca, expected = _growing(family), _growing(family)
    grow = lgca.interaction
    lgca.set_interaction(**other)
    lgca.set_interaction(interaction=lambda lattice: grow(lattice))
    if family != "classical":  # the second birthdeath set the trait of the living cells
        lgca.props["r_b"][:] = 0.9
    for _ in range(3):
        lgca.timestep()
        expected.timestep()
    assert _cells(expected) > 2 * 144
    np.testing.assert_array_equal(lgca.nodes, expected.nodes)


@pytest.mark.parametrize("family", GROWING)
def test_two_kept_interactions_can_be_combined(family):
    """The second one refused the parameters of the first."""
    lgca = _growing(family)
    grow = lgca.interaction
    lgca.set_interaction(interaction="random_walk")
    walk, calls = lgca.interaction, []

    def both(lattice):
        before = _cells(lattice)
        grow(lattice)
        grown = _cells(lattice)
        walk(lattice)
        calls.append((before, grown, _cells(lattice)))

    lgca.set_interaction(interaction=both)
    lgca.timestep()
    [(before, grown, walked)] = calls
    assert before < grown == walked


def test_a_function_around_a_named_interaction_has_parameters_of_its_own():
    """The named interaction refused them as unknown, and took one with the name of its own parameter."""
    lgca = _growing("classical", r_d=0.0)
    grow = lgca.interaction

    def treated(lattice):
        grow(lattice)
        lattice.nodes &= lattice.rng.random(lattice.nodes.shape) >= lattice.interaction_params["dose"]

    lgca.set_interaction(interaction=treated, dose=0.01, r_d=1.0)
    before = _cells(lgca)
    lgca.timestep()
    assert _cells(lgca) > before
    lgca.interaction_params["dose"] = 1.0  # the function reads the dictionary
    lgca.timestep()
    assert _cells(lgca) == 0


def test_a_named_interaction_that_is_set_follows_changed_parameters_when_it_is_called():
    lgca = _growing("classical")
    lgca.interaction_params.update(r_b=0.0, r_d=1.0)
    lgca.interaction(lgca)
    assert _cells(lgca) == 0


@pytest.mark.parametrize("family", GROWING)
@pytest.mark.parametrize("between", [{"interaction": "random_walk"}, {"interaction": lambda lattice: None, "dose": 1}])
def test_a_kept_interaction_can_be_set_again(family, between):
    """It ran, but lgca.interaction_params did not hold its parameters, and new ones were ignored."""
    lgca, expected = _growing(family), _growing(family)
    grow, parameters = lgca.interaction, dict(lgca.interaction_params)
    lgca.set_interaction(**between)
    lgca.set_interaction(interaction=grow)
    assert lgca.interaction.__name__ == "birthdeath" and lgca.interaction_params == parameters
    for _ in range(2):
        lgca.timestep()
        expected.timestep()
    assert np.array_equal(lgca.nodes, expected.nodes)

    lgca.set_interaction(**between)
    before = dict(lgca.__dict__)
    with pytest.raises(ValueError, match="r_d must be"):
        lgca.set_interaction(interaction=grow, r_d=7.0)
    assert all(lgca.__dict__[name] is value for name, value in before.items())
    lgca.set_interaction(interaction=grow, r_d=1.0)
    expected.interaction_params["r_d"] = 1.0
    assert lgca.interaction_params == {**parameters, "r_d": 1.0}
    cells = _cells(lgca)
    lgca.timestep()
    expected.timestep()
    assert np.array_equal(lgca.nodes, expected.nodes)
    assert _cells(lgca) < cells  # only new daughters are left


@pytest.mark.parametrize("family", ["ib", "nove_ib"])
def test_cells_keep_their_traits_when_a_kept_interaction_is_set_again(family):
    """As with the name: a value reaches the living cells only if it is given now."""
    lgca = _growing(family)
    grow = lgca.interaction
    lgca.set_interaction(interaction=lambda lattice: grow(lattice))
    lgca.props["r_b"][:] = 0.4
    lgca.set_interaction(interaction=grow)
    assert set(lgca.props["r_b"]) == {0.4} and lgca.interaction_params["r_b"] == 0.9
    lgca.random_reset(1.0)
    assert set(lgca.props["r_b"]) == {0.9}
    lgca.set_interaction(interaction=grow, r_b=0.1)
    assert set(lgca.props["r_b"]) == {0.1}


def test_a_kept_interaction_that_is_set_again_brings_its_field():
    """It ran with the gradient of the interaction before it."""
    lgca = _growing("classical")
    gradient = np.zeros(lgca.nodes.shape[:-1] + (2,))
    gradient[..., 0] = 1.0
    lgca.set_interaction(interaction="chemotaxis", beta=50.0, gradient=gradient)
    climb = lgca.interaction
    lgca.set_interaction(interaction="chemotaxis", beta=50.0, gradient=-gradient)
    lgca.set_interaction(interaction=climb)
    lgca.timestep()
    assert lgca.calc_flux(lgca.nodes[lgca.nonborder])[..., 0].sum() > 50


def test_an_interaction_with_changed_parameters_can_be_set_again_or_in_another_model():
    """In another model it stepped the model it came from."""
    lgca, other = _growing("classical"), _growing("classical")
    other.set_interaction(interaction="random_walk")
    lgca.interaction_params["r_d"] = 1.0  # not used by a step yet
    nodes = lgca.nodes.copy()
    other.set_interaction(interaction=lgca.interaction)
    other.timestep()
    assert np.array_equal(lgca.nodes, nodes) and _cells(other) > nodes[lgca.nonborder].sum()  # as compiled: r_d=0
    lgca.set_interaction(interaction=lgca.interaction)
    assert lgca.interaction_params == {"r_b": 0.9, "r_d": 1.0}
    lgca.timestep()
    assert _cells(lgca) < nodes[lgca.nonborder].sum()


@pytest.mark.parametrize("family", GROWING)
def test_a_function_in_a_copy_of_the_model_does_not_step_the_original(family):
    """A copied function still calls the interaction of the original, which was stepped instead of the copy."""
    lgca = _growing(family)
    named = copy.deepcopy(lgca)
    named.timestep()  # the interaction itself is copied with the model
    assert _cells(named) > _cells(lgca)
    grow = lgca.interaction
    lgca.set_interaction(interaction=lambda lattice: grow(lattice))
    other, before = copy.deepcopy(lgca), copy.deepcopy(lgca.nodes)
    with pytest.raises(ValueError, match="belongs to another model"):
        other.timestep()
    assert np.array_equal(lgca.nodes, before) and np.array_equal(other.nodes, before)
    lgca.timestep()
    assert np.array_equal(lgca.nodes, named.nodes)


@pytest.mark.parametrize("family", FAMILIES)
def test_a_function_that_changes_the_cells_before_a_named_interaction_is_rolled_back(family):
    """The checkpoint of the named interaction overwrote the one of the step, so the change stayed."""
    lgca = get_lgca(geometry="square", dims=(6, 6), density=1.0, seed=1, interaction="random_walk",
                    **FAMILIES[family])
    walk = lgca.interaction

    def clear_and_walk(lattice):
        for index in np.ndindex(lattice.nodes.shape):
            lattice.nodes[index] = [] if family == "nove_ib" else 0  # in place
        walk(lattice)
        walk(lattice)
        raise RuntimeError("after the named interaction")

    before, density = copy.deepcopy(lgca.nodes), lgca.cell_density.copy()
    lgca.set_interaction(interaction=clear_and_walk)
    for _ in range(2):  # the second step uses the buffers of the first
        with pytest.raises(RuntimeError, match="after the named interaction"):
            lgca.timestep()
        assert before.astype(bool).any() and np.array_equal(lgca.nodes, before)
        np.testing.assert_array_equal(lgca.cell_density, density)
    lgca.set_interaction(interaction=walk)
    lgca.timestep()
    assert _cells(lgca) == density[lgca.nonborder].sum()


# ------------------------------------------------------------------------- reconfigure

class _Counter(InteractionOperator):
    """An operator object of a user's own, which stays an object in the spec."""

    def __init__(self):
        super().__init__(info=PluginInfo(name="mine.counter", operator_kind="reorientation",
                                         backend_families=("classical", "nove_ib"),
                                         conservation_law=ConservationLaw(True, True, False)))
        self.calls = 0

    def apply(self, context, step):
        self.calls += 1


@pytest.mark.parametrize("analysis", [None, AnalysisSpec()])
def test_reconfigure_tries_the_change_in_a_model_without_analysis(analysis):
    """The trial failed on analysis=None, so a wrong value was applied unchecked."""
    birth_death = {"name": "birth_death", "parameters": {"birth_rate": 0.1, "death_rate": 0.1}}
    model = build_model(ModelSpec(
        space=SpaceSpec("square", (6, 6)), state=StateSpec(density=1.0), time=TimeSpec(steps=2, seed=1),
        dynamics=InteractionPipelineSpec(operators=[_Counter(), birth_death]), analysis=analysis))
    model.step()
    before = model.spec
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match="birth_rate must be probabilities"):
            model.reconfigure({"birth_rate": 7.0})
        assert model.spec is before
        model.reconfigure({"birth_rate": 0.2})
        model.step()
    assert model.pipeline.operators[0].calls == 1  # of the operators of the model, compiled again: one step


def test_reconfigure_without_analysis_says_that_living_cells_keep_their_trait():
    model = build_model(ModelSpec(
        space=SpaceSpec("square", (6, 6)), time=TimeSpec(steps=2, seed=1), analysis=None,
        state=StateSpec(density=1.0, restchannels=1, capacity=8, volume_exclusion=False, identity_based=True),
        dynamics=InteractionPipelineSpec(operators=[_Counter(), {"name": "evo_steric"}])))
    with pytest.warns(UserWarning, match="initial trait 'r_b'.*living cells keep"):
        model.reconfigure({"r_b": 0.6})


# ---------------------------------------------------------------- random_reset with a function as interaction

@pytest.mark.parametrize(("name", "traits"), [("birthdeath", {"r_b"}), ("birthdeath_cancerdfe", {"r_b"}),
                                              ("evo_steric", {"r_b", "family"})])
def test_random_reset_refuses_traits_that_a_function_cannot_set_again(name, traits):
    """The new cells got the traits of the cells they replaced, or none if they were more."""
    family = "ib" if name == "birthdeath" else "nove_ib"
    lgca = get_lgca(geometry="square", dims=(8, 8), density=1.0, seed=1, restchannels=1, interaction=name,
                    **FAMILIES[family])
    for _ in range(3):
        lgca.timestep()
    named = lgca.interaction
    lgca.set_interaction(interaction=lambda lattice: None)
    before, stream = copy.deepcopy(lgca.nodes), lgca.rng.bit_generator.state
    assert traits <= set(lgca.props)
    with pytest.raises(ValueError, match="the interaction is a function.*lgca.props.clear"):
        lgca.random_reset(2.0)
    assert np.array_equal(lgca.nodes, before) and lgca.rng.bit_generator.state == stream

    # the two ways that the message names
    other = copy.deepcopy(lgca)
    other.props.clear()
    other.random_reset(2.0)
    assert _cells(other) > 64 and not other.props
    assert not hasattr(other, "family_props") and not hasattr(other, "maxfamily")
    other.timestep()

    lgca.set_interaction(interaction=named.__name__)
    lgca.random_reset(2.0)
    assert {len(values) for values in lgca.props.values()} == {lgca.maxlabel + 1}
    assert len(np.unique(np.asarray(lgca.props["r_b"])[1:])) == 1


def test_random_reset_of_cells_without_traits_runs_with_a_function():
    lgca = get_lgca(geometry="square", dims=(8, 8), density=1.0, seed=1, ib=True, interaction=lambda lattice: None)
    lgca.random_reset(2.0)
    assert _cells(lgca) == lgca.maxlabel > 64


# ------------------------------------------------------------ hexagonal lattices with an odd number of rows

@pytest.mark.parametrize("r_int", [1, 2])
@pytest.mark.parametrize("dims", [(6, 5), (5, 3), (4, 1), (1, 1)])
def test_an_odd_periodic_hexagonal_lattice_of_labels_can_be_built_and_read(dims, r_int):
    """The tables of the cells refused it, although the message and the docs allow it for static plots."""
    counts = np.random.default_rng(1).poisson(0.5, dims + (7,))
    built = {family: get_lgca(geometry="hex", nodes=counts, interaction="only_propagation", r_int=r_int,
                              **FAMILIES[family]) for family in ("nove", "nove_ib")}
    lgca = built["nove_ib"]
    np.testing.assert_array_equal(lgca._channel_counts(lgca.nodes), built["nove"].nodes)
    np.testing.assert_array_equal(lgca.cell_density, built["nove"].cell_density)
    before = copy.deepcopy(lgca.nodes)
    for move in (lgca.timestep, lgca.propagation, lambda: lgca._cell_table() and lgca.propagation()):
        with pytest.raises(ValueError, match="need an even number of rows to evolve"):
            move()
        assert np.array_equal(lgca.nodes, before)


@pytest.mark.parametrize("family", FAMILIES)
def test_set_bc_of_an_odd_hexagonal_lattice_for_a_plot(family):
    """Without volume exclusion the labels could no longer be read after a set_bc that failed halfway."""
    lgca, untouched = (get_lgca(geometry="hex", dims=(6, 5), density=2.0, seed=1, bc="reflecting",
                                interaction="random_walk", **FAMILIES[family]) for _ in range(2))
    for model in (lgca, untouched):
        model.timestep()
    lgca.set_bc("periodic")
    assert lgca.bc == "periodic"
    inside = lgca._channel_counts(untouched.nodes)[untouched.nonborder]
    np.testing.assert_array_equal(lgca._channel_counts(lgca.nodes)[lgca.nonborder], inside)
    lgca.plot_density()
    lgca.set_bc("reflecting")  # which can evolve
    for model in (lgca, untouched):
        model.timestep()
    assert np.array_equal(lgca.nodes[lgca.nonborder], untouched.nodes[untouched.nonborder])


# ------------------------------------------------------------------------------------------ set_r_int

def _guided(name, **parameters):
    """A model of the rule that earlier versions named ``name``, on its own and within a stack."""
    @stack(kind="reorientation", families=("classical",), name=f"mine.{name}")
    def nested(state):
        return [{"name": f"classical.{name}", "parameters": parameters}]

    for operator in ({"name": f"classical.{name}", "parameters": parameters}, nested()):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)  # the old name
            yield build_model(ModelSpec(
                space=SpaceSpec("square", (8, 6)), state=StateSpec(density=1.0), time=TimeSpec(seed=1),
                dynamics=InteractionPipelineSpec(operators=[operator])))


@pytest.mark.parametrize(("name", "field"), [("chemotaxis", "gradient"), ("contact_guidance", "director")])
def test_set_r_int_is_refused_for_a_padded_array_of_a_model_from_a_spec(name, field):
    """Only the arrays given to get_lgca were found; the next step of the model raised an error."""
    values = np.zeros((10, 8, 2))
    values[..., 0] = 1.0
    for model in _guided(name, **{field: values}):
        with pytest.raises(ValueError, match=f"{field} is set up for 1; build a new model"):
            model.lgca.set_r_int(2)
        assert model.lgca.r_int == 1
        model.step()
    for model in _guided(name):  # the default field follows
        model.lgca.set_r_int(2)
        model.step()


def test_set_r_int_accepts_a_stack_with_lists_of_unequal_lengths():
    @stack(kind="reorientation", families=("classical",), name="mine.sets")
    def sets(state, channel_sets=None):
        return [{"name": "random_walk", "parameters": {}}]

    model = build_model(ModelSpec(
        space=SpaceSpec("square", (8, 6)), state=StateSpec(density=1.0), time=TimeSpec(seed=1),
        dynamics=InteractionPipelineSpec(operators=[sets(channel_sets=[[0, 1], [2, 3, 4]])])))
    model.lgca.set_r_int(2)
    model.step()
    assert model.lgca.r_int == 2


@pytest.mark.parametrize("family", FAMILIES)
def test_the_documentation_of_set_r_int_is_that_of_the_base_class(family):
    lgca = get_lgca(geometry="square", dims=(4, 4), interaction="only_propagation", **FAMILIES[family])
    assert type(lgca).set_r_int.__doc__ == LGCA_base.set_r_int.__doc__
