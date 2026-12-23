"""Regression tests of the bug hunt of December 2026: the built-in rules and ``lgca.testing``."""

import warnings

import numpy as np
import pytest

from lgca.lattice_state import ContractWarning
from lgca.model import ModelSpec, SpaceSpec, StateSpec, TimeSpec, build_model
from lgca.operator_base import InteractionOperator, PluginInfo
from lgca.pipeline import InteractionPipelineSpec
from lgca.plugins import register_plugin
from lgca.rules import interaction, reorientation_term, stack
from lgca.study import sweep
from lgca.testing import InteractionCheckError, check_interaction, strict_contracts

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


# check_interaction: which rule and which models are checked

def _cases(report):
    return [case for case, _ in report.rows]


def test_a_rule_given_by_name_is_checked_as_the_rule_itself():
    """By name, the geometries, species and kind the rule declares were ignored."""
    @interaction(kind="phenotype_switch", families="nove", geometries="square", n_species=2, name="hunt.swap")
    def swap(state):
        state.switch_phenotype([[0, 0.3], [0.1, 0]])

    @interaction(kind="phenotype_switch", families=("classical", "ib"), geometries="lin", name="hunt.stay")
    def stay(state):
        pass

    @stack(kind="reorientation", families="nove", name="hunt.walkers")
    def walkers(state):
        return [{"name": "random_walk"}]

    for rule, models in ((swap, ["nove, 2"]), (stay, ["classical, 2", "classical, 3", "ib, 1"]),
                         (walkers, ["nove, 1", "nove, 2"])):
        report = check_interaction(rule.name)
        assert _cases(report) == _cases(check_interaction(rule))
        assert list(dict.fromkeys(case.split(", ", 1)[1].rpartition(" species")[0] for case in _cases(report))) == models


def test_a_rule_given_by_name_is_checked_with_two_species_without_volume_exclusion():
    @interaction(kind="reorientation", families="nove", name="hunt.leaks_with_two")
    def leaks_with_two(state):
        if state.n_species == 2:
            state.counts = 0 * state.counts

    with pytest.raises(InteractionCheckError, match="nove, 2 species"):
        check_interaction("hunt.leaks_with_two", geometries=("square",))


def test_operator_classes_with_several_species_are_checked_in_both_families():
    models = {case.split(", ", 1)[1].rpartition(",")[0] for case in
              _cases(check_interaction("polar_alignment", geometries=("square",)))}
    assert models == {"classical, 1 species", "classical, 2 species", "nove, 1 species", "nove, 2 species",
                      "ib, 1 species", "nove_ib, 1 species"}


def test_a_classical_phenotype_switch_passes_with_the_defaults():
    """Its models with three species asked for a density the constructor refused."""
    @interaction(kind="phenotype_switch", families=("classical", "nove"), name="hunt.cycle")
    def cycle(state, rate=0.2):
        rates = np.zeros((state.n_species, state.n_species))
        rates[np.arange(state.n_species), (np.arange(state.n_species) + 1) % state.n_species] = rate
        state.switch_phenotype(rates)

    report = check_interaction(cycle)
    assert {case.split(", ")[2] for case in _cases(report)} == {"2 species", "3 species"}


def test_the_rule_given_is_checked_not_another_of_its_name():
    def death(p, **options):
        @interaction(kind="reorientation" if p else "birth_death", families="nove", geometries="square", **options)
        def rule(state):
            state.remove_cells(p)
        return rule

    correct, broken = death(0, name="hunt.same", register=False), death(0.5, name="hunt.same", register=False)
    assert check_interaction(correct).passed  # was: unknown operator
    death(0, name="hunt.same")  # registers a correct rule of the name
    with pytest.raises(InteractionCheckError, match="4 problems"):
        check_interaction(broken)


def test_two_rules_that_differ_only_in_what_their_functions_do_are_two_rules():
    """The operator object of a replaced rule turned into a mapping, which names the rule that replaced it."""
    def define(p):
        @interaction(kind="birth_death", families="nove", name="hunt.death")
        def death(state):
            state.remove_cells(p)
        return death

    first, second, again = define(0.0), define(1.0), define(1.0)
    kept, mapped = (InteractionPipelineSpec(operators=[rule._factory({})]).operators[0] for rule in (first, second))
    assert not isinstance(kept, dict)
    assert mapped == {"name": "hunt.death", "parameters": {}}  # the same rule, defined again in a notebook
    assert _model(kept, density=2, volume_exclusion=False).pipeline.operators[0].rule is first
    assert check_interaction(first, geometries=("square",), expected_growth=0.0).passed
    assert check_interaction(again, geometries=("square",), expected_growth=-1.0).passed


def test_a_term_whose_name_stands_for_another_one_is_refused():
    @reorientation_term(coupling="rest", name="aggregation", register=False)
    def aggregation(state):
        raise RuntimeError("never correct")

    with pytest.raises(ValueError, match="'aggregation' is not registered or names another term"):
        check_interaction(aggregation)


@pytest.mark.parametrize("options, message", [
    ({"families": "clasical"}, "families must be chosen from"), ({"geometries": ("sqare",)}, "geometries must be"),
    ({"families": ("multispecies",)}, r"n_species=\(2,\)"), ({"families": ()}, "no model to check"),
    ({"geometries": ()}, "no model to check")])
def test_unknown_families_and_geometries_are_refused(options, message):
    """Every unknown word was run as a model without volume exclusion."""
    with pytest.raises(ValueError, match=message):
        check_interaction("random_walk", **options)


def test_one_family_geometry_and_species_number_may_be_given_without_a_sequence():
    report = check_interaction("random_walk", families="classical", geometries="square", n_species=2)
    assert _cases(report) == ["square, classical, 2 species, periodic", "square, classical, 2 species, reflecting"]


# check_interaction: what is checked

def test_unseeded_traits_and_fields_are_reported():
    """Only the cells of two runs with the same seed were compared."""
    @interaction(kind="phenotype_switch", families=("ib", "nove_ib"), name="hunt.drift")
    def drift(state, seeded=True):
        cells, rng = state.cells, state.rng if seeded else np.random
        cells.set_trait(np.ones(len(cells), dtype=bool), "r_b", rng.random(len(cells)))

    @interaction(kind="field", families=("classical", "nove"), name="hunt.noise")
    def noise(state, seeded=True):
        state.set_field("signal", (state.rng if seeded else np.random).random(state.dims))

    for rule, given, name in ((drift, {"traits": {"r_b": 0.2}}, "trait 'r_b'"),
                              (noise, {"fields": {"signal": 1.0}}, "field 'signal'")):
        assert check_interaction(rule, geometries=("square",), **given).passed
        report = check_interaction(rule, {"seeded": False}, geometries=("square",), raise_on_failure=False, **given)
        assert len(report.failures) == len(report.rows)
        assert f"the same seed gave different results ({name})" in report.failures[0]


@pytest.mark.parametrize("kind, family, change, problem", [
    ("reorientation", "nove_ib", "empties lists", "a reorientation must keep the cells"),
    ("reorientation", "nove_ib", "fills ghost lists", "changes to ghost nodes reach the lattice"),
    ("field", "classical", "zeros", "a field rule changes fields only"),
    ("field", "nove", "zeros", "a field rule changes fields only"),
    ("field", "ib", "swaps", "a field rule changes fields only"),
    ("field", "nove_ib", "empties lists", "a field rule changes fields only")])
def test_operator_classes_that_change_cells_against_their_kind_are_reported(kind, family, change, problem):
    """Label lists changed in place were compared with themselves, and field operators with nothing."""
    class Broken(InteractionOperator):
        def apply(self, context, step):
            lgca = context.lgca
            if change == "zeros":
                lgca.nodes = np.zeros_like(lgca.nodes)
            elif change == "swaps":  # the same channels, other cells in them
                lgca.nodes = np.where(lgca.nodes > 0, lgca.maxlabel + 1 - lgca.nodes.astype(int), 0).astype(
                    lgca.nodes.dtype)
            else:
                where = np.ones(lgca.nodes.shape[:len(lgca.dims)], dtype=bool)
                if "ghost" in change:
                    where[lgca.nonborder] = False
                for node in lgca.nodes[where]:
                    for channel in node:
                        channel.append(lgca.maxlabel + 1) if "ghost" in change else channel.clear()

    info = PluginInfo(name="hunt.broken", operator_kind=kind, backend_families=(family,))
    register_plugin(info, lambda parameters=None: Broken(info, parameters))
    report = check_interaction("hunt.broken", geometries=("square",), raise_on_failure=False)
    reported = [case for case, problems in report.rows if any(problem in text for text in problems)]
    assert reported == _cases(report)[1 if "ghost" in change else 0:]  # periodic boundaries overwrite ghost nodes


def test_vector_fields_can_be_given():
    """An array of shape dims + (d,) ended in a broadcast error that named no field."""
    def director(dims):
        return np.broadcast_to(np.eye(len(dims))[0], dims + (len(dims),))

    check_interaction("contact_guidance", fields={"director": director}, geometries=("lin", "square", "hex", "cubic"))
    with pytest.raises(InteractionCheckError, match=r"fields\['director'\] has shape \(3, 2\), .* shape \(8, 6\)"):
        check_interaction("contact_guidance", fields={"director": np.ones((3, 2))}, geometries=("square",))


# check_interaction: expected_growth

def test_balanced_turnover_has_no_growth():
    """The tolerance was that of the net change alone: 81 of 100 seeds of this correct rule were reported."""
    @interaction(kind="birth_death", families="nove", name="hunt.turnover")
    def turnover(state, r_b=0.2, r_d=0.2):
        births = state.rng.binomial(state.counts.sum(-1), r_b)
        state.remove_cells(r_d)
        state.add_cells(births)

    options = {"geometries": ("square",), "families": ("nove",), "n_species": (1,), "raise_on_failure": False}
    assert all(check_interaction(turnover, seed=seed, expected_growth=0.0, **options).passed for seed in range(25))
    # 7200 cells: the standard error is sqrt(0.32 / 7200) = 0.0067, so 0.06 is 9 of them
    assert not any(check_interaction(turnover, {"r_b": 0.26}, seed=seed, expected_growth=0.0, **options).passed
                   for seed in range(10))


def test_the_growth_of_a_failing_rule_is_reported_not_raised():
    @interaction(kind="birth_death", families="nove", name="hunt.hypoxia")
    def hypoxia(state, largest=None):
        if largest is not None and np.prod(state.dims) > largest:
            raise RuntimeError("only on the large lattice")
        state.remove_cells(0.2 * (state.field("oxygen") < 0.5))

    options = {"geometries": ("square",), "expected_growth": -0.2, "raise_on_failure": False}
    report = check_interaction(hypoxia, **options)
    assert len(report.failures) == len(report.rows) and "fields={...}" in report.failures[0]
    options["fields"] = {"oxygen": 0.1}
    assert check_interaction(hypoxia, **options).passed
    report = check_interaction(hypoxia, {"largest": 1000}, **options)
    assert len(report.growth) == 2 and "RuntimeError: only on the large lattice" in report.growth[0]
    with pytest.raises(InteractionCheckError) as caught:
        check_interaction(hypoxia, {"largest": 1000}, **{**options, "raise_on_failure": True})
    assert isinstance(caught.value.__cause__, RuntimeError)


def test_growth_per_species_is_compared_with_the_models_of_that_many_species():
    @interaction(kind="birth_death", families=("classical", "nove"), name="hunt.second_dies")
    def second_dies(state):
        state.remove_cells(np.arange(state.n_species) * 0.2)

    options = {"geometries": ("square",), "raise_on_failure": False}
    assert check_interaction(second_dies, expected_growth=[0.0, -0.2], **options).passed
    assert len(check_interaction(second_dies, expected_growth=[-0.2, 0.0], **options).growth) == 4
    assert check_interaction(second_dies, expected_growth=[0.0], n_species=(1,), **options).passed
    with pytest.raises(ValueError, match="no model checked has 3 species.*n_species"):
        check_interaction(second_dies, expected_growth=[0.0, -0.2, 0.0], **options)


# strict_contracts

_LEAKY = '''
from lgca import interaction, stack

@interaction(kind="reorientation", families="nove", name="hunt.leaky")
def leaky(state):
    state.remove_cells(0.1)

@stack(kind="reorientation", families="nove", name="hunt.leaky_stack")
def leaky_stack(state):
    return [{"name": "hunt.leaky"}]
'''


@pytest.mark.parametrize("name", ["hunt.leaky", "hunt.leaky_stack"])
def test_contracts_are_strict_for_a_model_that_has_warned_before(name):
    exec(_LEAKY, {"__name__": "hunt_rules"})  # noqa: S102 - the rules of the sweep test below
    model = _model({"name": name}, density=5, volume_exclusion=False)
    with pytest.warns(ContractWarning):
        model.step()
    with warnings.catch_warnings(record=True) as again:
        warnings.simplefilter("always")
        model.step()
    # once per model where it only warns
    assert not [warning for warning in again if issubclass(warning.category, ContractWarning)]
    cells = model.lgca.nodes[model.lgca.nonborder].sum()
    for strict in (strict_contracts, warnings.catch_warnings):  # the pytest filter is an error, too
        with strict(), pytest.raises(ContractWarning):
            model.step()
    assert model.lgca.nodes[model.lgca.nonborder].sum() == cells


@pytest.mark.needs_processes
def test_contracts_are_strict_in_the_worker_processes_of_a_sweep(tmp_path, monkeypatch):
    (tmp_path / "hunt_leaky_rules.py").write_text(_LEAKY)
    monkeypatch.syspath_prepend(str(tmp_path))
    __import__("hunt_leaky_rules")
    spec = ModelSpec(space=SpaceSpec(geometry="square", dims=(4, 4)), state=StateSpec(density=5, volume_exclusion=False),
                     time=TimeSpec(steps=2, seed=1), dynamics=InteractionPipelineSpec(operators=[{"name": "hunt.leaky"}]))
    options = {"seeds": [1, 2], "n_jobs": 2, "plugins": ["hunt_leaky_rules"], "showprogress": False}
    with strict_contracts(), pytest.raises(RuntimeError, match="ContractWarning"):
        sweep(spec, {}, **options)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ContractWarning)
        assert len(sweep(spec, {}, **options)) == 2
