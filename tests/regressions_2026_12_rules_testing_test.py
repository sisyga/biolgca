"""Regression tests of the bug hunt of December 2026: the built-in rules and ``lgca.testing``."""

import numpy as np
import pytest

from lgca.model import ModelSpec, SpaceSpec, StateSpec, TimeSpec, build_model
from lgca.pipeline import InteractionPipelineSpec

_DIMS = {"lin": (6,), "square": (4, 4), "hex": (4, 4), "cubic": (3, 3, 3), "moore": (3, 3, 3)}
_FAMILIES = {"classical": {}, "nove": {"volume_exclusion": False}, "ib": {"identity_based": True},
             "nove_ib": {"volume_exclusion": False, "identity_based": True}}


def _model(rule, geometry="square", dims=None, seed=1, propagation=False, **state):
    return build_model(ModelSpec(
        space=SpaceSpec(geometry=geometry, dims=dims or _DIMS[geometry]), state=StateSpec(**state),
        time=TimeSpec(steps=1, seed=seed),
        dynamics=InteractionPipelineSpec(propagation=propagation, operators=[rule])))


def _birth_death(**parameters):
    return {"name": "birth_death", "parameters": parameters}


def _species_cells(model):
    """Cells of each species at every node."""
    lgca = model.lgca
    return lgca.nodes[lgca.nonborder].sum(-1).astype(int)


# birth_death(crowding=False): the limits of growth

@pytest.mark.parametrize("n_species", [2, 3])
@pytest.mark.parametrize("geometry", list(_DIMS))
def test_growth_without_crowding_fills_every_channel_if_the_model_sets_no_capacity(geometry, n_species):
    """The default capacity, K for all species together, used to be a hard limit."""
    model = _model(_birth_death(birth_rate=1.0, crowding=False), geometry, density=0, restchannels=1, n_species=n_species)
    lgca = model.lgca
    lgca.nodes[..., 0] = True  # a cell of every species at every node
    for _ in range(8):
        model.step()
    assert np.all(_species_cells(model) == lgca.K)


@pytest.mark.parametrize("n_species, capacity", [(1, 3), (2, 3), (2, 7), (3, 11)])
def test_a_capacity_of_the_model_stays_a_hard_limit(n_species, capacity):
    model = _model(_birth_death(birth_rate=1.0, crowding=False), density=0, restchannels=1, n_species=n_species,
                   capacity=capacity)
    model.lgca.nodes[..., 0] = True  # a cell of every species at every node
    for _ in range(8):
        model.step()
    assert np.all(_species_cells(model).reshape(4, 4, -1).sum(-1) == capacity)


def test_divisions_without_a_free_channel_take_no_room_from_the_others():
    """The room below the capacity was raffled among all divisions, also those that then found no channel."""
    nodes = np.zeros((300, 2, 6), dtype=bool)
    nodes[:, 0] = True  # no channel is left for species 0
    nodes[:, 1, 0] = True  # species 1 has free channels, and the node room for one more cell
    model = _model(_birth_death(birth_rate=1.0, crowding=False), "lin", (300,), nodes=nodes, restchannels=4,
                   n_species=2, capacity=8)
    model.step()
    assert np.all(_species_cells(model) == [6, 2])


def test_divisions_without_a_free_channel_of_the_set_take_no_room_from_the_others():
    nodes = np.zeros((300, 2, 4), dtype=bool)
    nodes[:, 0, 2:] = True  # species 0 fills its rest channels
    nodes[:, 1, 2] = True  # species 1 has one free rest channel
    model = _model(_birth_death(birth_rate=1.0, crowding=False, channels="rest"), "lin", (300,), nodes=nodes,
                   restchannels=2, n_species=2, capacity=4)
    model.step()
    assert np.all(_species_cells(model) == [2, 2])


def test_rare_deaths_with_volume_exclusion_happen_at_their_rate():
    """Decided by a float32 random number, a multiple of 2**-24, a death probability of 1e-8 was 6e-8."""
    class Zeros:
        """A generator whose random numbers are the smallest: 0 or, as float64, just above the rate."""

        def __init__(self, rng):
            self.rng = rng

        def __getattr__(self, name):
            return getattr(self.rng, name)

        def random(self, size=None, dtype=np.float64):
            value = 0.0 if dtype == np.float32 else 2e-8  # float32 cannot tell 2e-8 from 0
            return np.full(size, value, dtype=dtype)

    model = _model(_birth_death(death_rate=1e-8), nodes=np.ones((4, 4, 5), dtype=bool), restchannels=1)
    model.lgca.rng = Zeros(model.lgca.rng)
    model.step()
    assert np.all(_species_cells(model) == 5)


# parameters that make no sense

_RATES = [("birth_death", "birth_rate"), ("birth_death", "death_rate"), ("go_or_grow.growth", "r_b"),
          ("go_or_grow.growth", "r_d"), ("go_or_grow.growth", "r_d_resting")]


@pytest.mark.parametrize("value", [1.5, -0.2, float("nan"), None])
@pytest.mark.parametrize("rule, name", _RATES)
@pytest.mark.parametrize("family", list(_FAMILIES))
def test_constant_rates_that_are_no_probabilities_are_refused(family, rule, name, value):
    if name == "r_d_resting" and value is None:
        pytest.skip("None is the default: the rate of the moving cells")
    with pytest.raises(ValueError, match=f"{name} must be"):
        _model({"name": rule, "parameters": {name: value}}, density=2, restchannels=1, **_FAMILIES[family]).step()


@pytest.mark.parametrize("family", ["ib", "nove_ib"])
def test_rates_read_from_a_trait_may_drift_beyond_probabilities(family):
    """Mutations may carry a trait beyond 0 or 1; it then acts as probability 0 or 1."""
    for rule in (_birth_death(death_rate="r"), {"name": "go_or_grow.growth", "parameters": {"r_b": 0.0, "r_d": "r"}}):
        for rate, left in ((1.5, False), (-0.2, True)):
            model = _model(rule, density=2, restchannels=1, traits={"r": rate}, **_FAMILIES[family])
            model.step()
            assert bool(model.lgca.cell_density[model.lgca.nonborder].sum()) is left


@pytest.mark.parametrize("parameters", [{"mutation": {"kappa": 0.2}}, {"new_family": True}])
@pytest.mark.parametrize("rule", ["birth_death", "go_or_grow.growth"])
@pytest.mark.parametrize("family", ["classical", "nove"])
def test_mutations_need_identities(family, rule, parameters):
    """go_or_grow.growth ignored mutation=, and new_family=True ended in an AttributeError about lgca.props."""
    with pytest.raises(ValueError, match="only identity-based models have"):
        _model({"name": rule, "parameters": parameters}, density=2, restchannels=1, **_FAMILIES[family]).step()


# the density of random initial states with several species

@pytest.mark.parametrize("n_species", [2, 3])
@pytest.mark.parametrize("geometry", list(_DIMS))
def test_a_density_up_to_all_channels_of_all_species_is_accepted(geometry, n_species):
    """The constructor refused densities above K, although a node holds n_species * K cells."""
    velocities = {"lin": 2, "square": 4, "hex": 6, "cubic": 6, "moore": 26}[geometry]
    places = n_species * (velocities + 1)
    rule = {"name": "random_walk"}
    assert np.all(_species_cells(_model(rule, geometry, density=places, restchannels=1, n_species=n_species))
                  == velocities + 1)
    lgca = _model(rule, geometry, density=0.8 * places, restchannels=1, n_species=n_species).lgca
    channels = lgca.nodes[lgca.nonborder]
    assert abs(channels.mean() - 0.8) < 4 * np.sqrt(0.8 * 0.2 / channels.size)
    with pytest.raises(ValueError, match="must not exceed the available channel count"):
        _model(rule, geometry, density=places + 1, restchannels=1, n_species=n_species)
