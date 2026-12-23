"""Regression tests of the review of the December 2026 fixes: the built-in rules and ``lgca.testing``."""

import functools
import os
import warnings

import numpy as np
import pytest

from lgca import (
    get_lgca,
    interaction,
    mutation_effect,
    reorientation_term,
    stack,
    switch_cue,
)
from lgca.fields import PDESpec, reaction
from lgca.legacy_names import _NAMES
from lgca.model import ModelSpec, SpaceSpec, StateSpec, TimeSpec, build_model
from lgca.operator_base import InteractionOperator, PluginInfo
from lgca.pipeline import (
    InteractionPipelineSpec,
    ReorientationSpec,
    ReorientationTermSpec,
)
from lgca.plugins import register_plugin
from lgca.switching import without_rounding
from lgca.testing import InteractionCheckError, check_interaction


def _model(*operators, seed=1, **state):
    state = {"density": 2, "restchannels": 1, "volume_exclusion": False, **state}
    return build_model(ModelSpec(space=SpaceSpec(geometry="square", dims=(6, 6)), state=StateSpec(**state),
                                 time=TimeSpec(steps=2, seed=seed),
                                 dynamics=InteractionPipelineSpec(operators=list(operators))))


# functions behind a decorator of the user's own

def _hands_on(function):
    """A decorator whose wrapper takes everything and hands it on."""
    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        return function(*args, **kwargs)
    return wrapper


def _positional(function):
    """A decorator whose wrapper takes no parameters, such as ``wrapper(state)``."""
    @functools.wraps(function)
    def wrapper(*args):
        return function(*args)
    return wrapper


def _decorated(kind, decorator, default, change=lambda values: values[0]):
    """An operator that calls a decorated function whose parameter ``a`` has the default ``default``."""
    if kind == "interaction":
        @interaction(kind="birth_death", families="nove", name="hunt.decorated")
        @decorator
        def rule(state, a=default):
            state.remove_cells(change(a))
        return rule()
    if kind == "stack":
        @stack(kind="birth_death", families="nove", name="hunt.decorated")
        @decorator
        def rule(state, a=default):
            return [{"name": "birth_death", "parameters": {"death_rate": change(a)}}]
        return rule()
    if kind == "term":
        @reorientation_term(coupling="rest", name="hunt.decorated")
        @decorator
        def term(state, a=default):
            return np.full(state.dims, change(a))
        return ReorientationSpec(terms=[term()])
    if kind == "reaction":
        reaction(name="hunt.decorated")(decorator(lambda state, c, a=default: (change(a), 0.0)))
        return PDESpec(field="signal", diffusion=0.1, reactions=[{"name": "hunt.decorated"}])
    if kind == "cue":
        switch_cue(name="hunt.decorated")(decorator(lambda state, a=default: np.full(state.dims, change(a))))
        rate = {"max": 0.5, "cues": [{"name": "hunt.decorated", "kappa": 1.0, "theta": 0.0}]}
        return {"name": "birth_death", "parameters": {"birth_rate": rate}}
    mutation_effect(name="hunt.decorated")(decorator(lambda rng, size, a=default: np.full(size, change(a))))
    return {"name": "birth_death", "parameters": {
        "birth_rate": 0.5, "mutation": {"x": {"function": "hunt.decorated"}}}}


def _decorated_model(kind, *args):
    identity = {"identity_based": True, "traits": {"x": 0.0}} if kind == "effect" else {}
    return _model(_decorated(kind, *args), fields={"signal": 1.0}, **identity)


_KINDS = ("interaction", "stack", "term", "reaction", "cue", "effect")


@pytest.mark.parametrize("decorator", [_positional, _hands_on, lambda function: _hands_on(_positional(function))])
@pytest.mark.parametrize("kind", _KINDS)
def test_a_decorated_function_with_an_array_default_runs(kind, decorator):
    """The default was passed by name to a wrapper that does not take it."""
    _decorated_model(kind, decorator, np.array([0.5])).step()


def _sets_a_default(function):
    """A decorator that gives the parameter another default."""
    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        kwargs.setdefault("a", np.array([0.25]))
        return function(*args, **kwargs)
    return wrapper


def _sets_the_value(function):
    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        return function(*args, a=np.array([0.25]), **kwargs)
    return wrapper


@pytest.mark.parametrize("decorator", [_sets_a_default, _sets_the_value])
@pytest.mark.parametrize("kind", [kind for kind in _KINDS if kind != "stack"])
def test_a_decorator_may_set_a_parameter_with_an_array_default(kind, decorator):
    """The default of the function inside was passed to the wrapper, as if the user had given it."""
    seen = []

    def change(values):
        seen.append(float(values[0]))
        return values[0]

    _decorated_model(kind, decorator, np.array([0.5]), change).step()
    assert set(seen) == {0.25}


@pytest.mark.parametrize("kind, decorator", [*((kind, lambda function: function) for kind in _KINDS),
                                             ("stack", _hands_on)])
def test_an_array_default_is_read_only(kind, decorator):
    def halve(values):
        values *= 0.5
        return values[0]

    default = np.array([0.5])
    with pytest.raises(ValueError, match="read-only"):
        _decorated_model(kind, decorator, default, halve).step()
    np.testing.assert_array_equal(default, 0.5)


# probabilities that miss 0 or 1 by a rounding error

_FAMILIES = {"classical": {"volume_exclusion": True}, "nove": {}, "ib": {"volume_exclusion": True, "identity_based": True},
             "nove_ib": {"identity_based": True}}
_ABOVE, _BELOW = float(np.arange(0.3, 1.05, 0.1)[-1]), 1 - 0.9 - 0.1  # 1.0000000000000002 and -2.8e-17
_SWITCH = {"max": _ABOVE, "cues": [{"name": "density", "kappa": 2.0, "theta": 0.3}]}


def _cells(entry, family, n_species):
    model = _model(entry, n_species=n_species, traits={"x": 0} if "ib" in family else {}, **_FAMILIES[family])
    model.step()
    return model.lgca.nodes.tolist()


@pytest.mark.parametrize("name, parameters, families, n_species", [
    ("birth_death", {"birth_rate": _ABOVE, "death_rate": _BELOW}, tuple(_FAMILIES), 1),
    ("birth_death", {"birth_rate": 0.2, "death_rate": _ABOVE}, tuple(_FAMILIES), 1),
    ("birth_death", {"birth_rate": _ABOVE, "crowding": False}, tuple(_FAMILIES), 1),
    ("birth_death", {"birth_rate": _SWITCH}, tuple(_FAMILIES), 1),
    ("birth_death", {"birth_rate": [_ABOVE, _SWITCH], "death_rate": [_BELOW, 0.1]}, ("classical", "nove"), 2),
    ("birth_death", {"birth_rate": 0.5, "mutation_matrix": [[_ABOVE, _BELOW], [0.5, 0.5]]}, ("classical", "nove"), 2),
    ("go_or_grow.growth", {"r_b": _ABOVE, "r_d": _BELOW, "r_d_resting": _ABOVE}, tuple(_FAMILIES), 1),
    ("phenotype_switch", {"rates": [[0, _ABOVE], [_BELOW, 0]]}, ("classical", "nove"), 2),
    ("trait_switch", {"switch": {"probability": _ABOVE, "traits": {"x": {"value": 1, "operation": "set"}}}},
     ("ib", "nove_ib"), 1)])
def test_a_probability_may_miss_0_or_1_by_a_rounding_error(name, parameters, families, n_species):
    """A sweep over np.arange(0.3, 1.05, 0.1) stopped at its last value, 1.0000000000000002."""
    def exact(value):
        if isinstance(value, dict):
            return {key: exact(entry) for key, entry in value.items()}
        if isinstance(value, list):
            return [exact(entry) for entry in value]
        return {_ABOVE: 1.0, _BELOW: 0.0}.get(value, value)

    assert _ABOVE > 1 and _BELOW < 0
    for family in families:
        assert (_cells({"name": name, "parameters": parameters}, family, n_species)
                == _cells({"name": name, "parameters": exact(parameters)}, family, n_species)), family


@pytest.mark.parametrize("family", _FAMILIES)
@pytest.mark.parametrize("name, parameter", [("birth_death", "birth_rate"), ("birth_death", "death_rate"),
                                             ("go_or_grow.growth", "r_b"), ("go_or_grow.growth", "r_d"),
                                             ("go_or_grow.growth", "r_d_resting")])
@pytest.mark.parametrize("value", [1 + 1e-6, -1e-6, np.nan, np.inf])
def test_other_values_beyond_0_and_1_are_still_refused(name, parameter, family, value):
    with pytest.raises(ValueError, match=f"{parameter} must be probabilities"):
        _cells({"name": name, "parameters": {parameter: value}}, family, 1)


def test_only_values_beyond_0_and_1_are_rounded():
    values = [1e-12, 0.0, 0.3, 1 - 1e-12, 1.0]
    assert without_rounding(values).tolist() == values
    assert without_rounding([_BELOW, _ABOVE, -1e-6]).tolist() == [0.0, 1.0, -1e-6]


# check_interaction: the numbers of species

def _models(report):
    """The (family, number of species) of the models checked."""
    return {tuple(case.split(", ")[1:3]) for case, _ in report.rows}


def test_a_species_number_leaves_out_the_identity_based_families():
    """Rules that also support identity-based models, which have one species, failed for n_species=2."""
    options = {"geometries": ("lin",), "n_species": (2,)}
    report = check_interaction("birth_death", {"death_rate": [0.1, 0.3]}, expected_growth=(-0.1, -0.3), **options)
    assert _models(report) == {("classical", "2 species"), ("nove", "2 species")}
    assert _models(check_interaction("polar_alignment", {"beta": 1.0}, **options)) == _models(report)
    report = check_interaction("birth_death", {"death_rate": 0.1}, geometries=("lin",), n_species=(1, 2))
    assert _models(report) == {(family, "1 species") for family in _FAMILIES} | {
        ("classical", "2 species"), ("nove", "2 species")}


def test_an_identity_based_family_with_two_species_is_an_error():
    with pytest.raises(InteractionCheckError, match="Multi-species identity-based LGCA"):
        check_interaction("birth_death", {"death_rate": 0.1}, geometries=("lin",), families=("ib",), n_species=(2,))
    with pytest.raises(ValueError, match="no model to check"):  # a rule for identity-based models only
        check_interaction("trait_switch", geometries=("lin",), n_species=(2,))


@pytest.mark.parametrize("prefix, name", [(prefix, name) for prefix, names in _NAMES.items() for name in names])
def test_a_stack_of_a_legacy_name_is_checked_in_the_species_numbers_it_works_with(prefix, name):
    """classical.go_or_grow failed with 2 species and multispecies.excitable_medium_ms with 1."""
    legacy = _NAMES[prefix][name]
    report = check_interaction(legacy.stack, geometries=("hex",), raise_on_failure=False)
    assert not [failure for failure in report.failures if " works with " in failure]
    if legacy.species is not None:
        assert _models(report) == {(family, f"{count} species") for family in legacy.stack.families
                                   for count in legacy.species}
        assert report.passed
        assert _models(check_interaction(legacy.stack.name, geometries=("hex",))) == _models(report)


# errors that are found while the operators of a model are validated

_WALK = {"name": "random_walk"}


def _reorientation(trait=None, **parameters):
    return ReorientationSpec(terms=[ReorientationTermSpec("polar_alignment", trait=trait)], parameters=parameters)


@pytest.mark.parametrize("operator, message", [
    (_reorientation(channels="velocities"), "[2].parameters.channels: channels must be 'all'"),
    (_reorientation(species=[4]), "[2].parameters.species [4] does not exist"),
    (_reorientation(trait="x"), "[2].terms[0] trait='x' needs an identity-based model"),
    (_reorientation(sweeps=0), "[2].parameters.sweeps must be a positive integer"),
    ({"name": "trait_switch", "parameters": {"switch": {"x": 0.1}}}, "[2] trait_switch is written for models"),
    ({"name": "phenotype_switch"}, "[2] phenotype_switch.rates is required"),
    ({"name": "classical.go_or_grow", "parameters": {"r_b": 0.2}}, "[2] go_or_grow works with 1 species")])
def test_an_error_of_an_operator_says_which_one_it_is(operator, message):
    """With several reorientations, ".parameters.channels: ..." did not say which of them was wrong."""
    with pytest.raises(ValueError) as caught, warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)  # the legacy name
        _model(_reorientation(), _WALK, operator, volume_exclusion=True, n_species=2)
    assert str(caught.value).startswith("dynamics.operators" + message)


def test_an_error_in_a_stack_is_written_as_a_path():
    @stack(kind="reorientation", families="classical", name="hunt.stack")
    def walks(state, wrong):
        return [_WALK, wrong]

    for wrong, message in ((_reorientation(channels="velocities"), "operators[1].parameters.channels: "),
                           (_reorientation(sweeps=0), "operators[1].parameters.sweeps must"),
                           (_reorientation(trait="x"), "operators[1].terms[0] trait='x'"),
                           ({"name": "phenotype_switch"}, "operators[1] phenotype_switch.rates is required")):
        with pytest.raises(ValueError) as caught:
            _model(_WALK, walks(wrong=wrong), volume_exclusion=True)
        assert str(caught.value).startswith("dynamics.operators[1] hunt.stack: " + message)


def test_errors_of_get_lgca_name_no_operators():
    """Its models have an interaction, not a list of operators."""
    with pytest.raises(ValueError, match="^go_or_grow requires at least one rest channel"):
        get_lgca(geometry="lin", interaction="go_or_grow", restchannels=0)


def test_check_interaction_reports_the_line_of_an_error_in_validate():
    class Fussy(InteractionOperator):
        def validate(self, context):
            raise ValueError("never satisfied")

    info = PluginInfo(name="hunt.fussy", operator_kind="reorientation", backend_families=("classical",))
    register_plugin(info, lambda parameters=None: Fussy(info, parameters))
    report = check_interaction("hunt.fussy", geometries=("lin",), raise_on_failure=False)
    line = Fussy.validate.__code__.co_firstlineno + 1
    assert report.failures[0].endswith(
        f"ValueError: dynamics.operators[0] never satisfied ({os.path.basename(__file__)}:{line})")
