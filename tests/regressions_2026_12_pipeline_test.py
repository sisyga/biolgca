"""Regression tests of the December 2026 bug hunt: registration and compilation of operators, terms and cues."""

import numpy as np
import pytest

from lgca import interaction, reorientation_term, stack
from lgca.model import ModelSpec, SpaceSpec, StateSpec, TimeSpec, build_model
from lgca.pipeline import (
    InteractionPipelineSpec,
    ReorientationSpec,
    ReorientationTermSpec,
)
from lgca.plugins import create_plugin, default_registry, describe_plugin


def _model(*operators, geometry="square", dims=(12, 12), steps=1, seed=1, propagation=False, **state):
    state = {"density": 1.0, "restchannels": 1, **state}
    return ModelSpec(space=SpaceSpec(geometry=geometry, dims=dims), state=StateSpec(**state),
                     time=TimeSpec(steps=steps, seed=seed),
                     dynamics=InteractionPipelineSpec(operators=list(operators), propagation=propagation))


def _term(channel, **options):
    """A term that puts the cells of a node into one channel, given ``beta=50``."""
    def favour(state):
        """Cells prefer one channel."""
        return 1.0 * (np.arange(state.K) == channel)

    return reorientation_term(favour, coupling="channels", **options)


def _favoured_channel(*terms):
    """The channel that a term with ``beta=50`` puts the cells of a model without volume exclusion into."""
    model = build_model(_model(ReorientationSpec(terms=list(terms)), volume_exclusion=False, capacity=5))
    model.step()
    cells = model.lgca.nodes[model.lgca.nonborder].reshape(-1, model.lgca.K).sum(axis=0)
    assert cells.max() == cells.sum() > 0
    return int(cells.argmax())


# Names and aliases of reorientation terms


@pytest.mark.parametrize("name", ["alignment", "nematic", "uniform", "persistent_motion", "nematic_alignment"])
def test_a_term_that_replaces_a_name_or_alias_runs(name):
    with pytest.raises(ValueError, match="already registered by module 'lgca.builtin_rules'.*replace=True"):
        _term(2, name=name)
    mine = _term(2, name=name, replace=True)

    assert _favoured_channel(mine(beta=50.0)) == 2  # no DeprecationWarning about 'alignment' either
    assert _favoured_channel(ReorientationTermSpec(name, beta=50.0)) == 2


def test_the_composed_alignment_alias_still_warns():
    with pytest.warns(DeprecationWarning, match="nematic_alignment"):
        build_model(_model(ReorientationSpec(terms=[ReorientationTermSpec("alignment")])))


def test_a_term_does_not_take_a_name_or_alias_of_another_term_silently():
    left = _term(1, name="test_left", aliases="test_drift")
    with pytest.raises(ValueError, match="'test_drift' is already registered.* as an alias of 'test_left'"):
        _term(0, name="test_drift")
    with pytest.raises(ValueError, match="'test_drift' is already registered.* as an alias of 'test_left'"):
        _term(0, name="test_right", aliases="test_drift")
    with pytest.raises(ValueError, match="alias 'test_left' .* is already registered as the name of another term"):
        _term(0, name="test_right", aliases="test_left", replace=True)

    # nothing changed
    assert _favoured_channel(ReorientationTermSpec("test_drift", beta=50.0)) == 1
    assert _favoured_channel(left(beta=50.0)) == 1
    with pytest.raises(ValueError, match="unknown reorientation term 'test_right'"):
        build_model(_model(ReorientationSpec(terms=[ReorientationTermSpec("test_right")])))

    drift = _term(0, name="test_drift", replace=True)
    assert _favoured_channel(drift(beta=50.0)) == 0
    assert _favoured_channel(left(beta=50.0)) == 1


def test_registering_a_term_again_drops_its_old_aliases():
    _term(1, name="test_left", aliases=("test_old", "test_kept"))
    _term(1, name="test_left", aliases="test_kept")

    assert _favoured_channel(ReorientationTermSpec("test_kept", beta=50.0)) == 1
    with pytest.raises(ValueError, match="unknown reorientation term 'test_old'"):
        build_model(_model(ReorientationSpec(terms=[ReorientationTermSpec("test_old")])))


@pytest.mark.parametrize("name", ["aggregation", "nematic"])
def test_an_unregistered_term_does_not_stand_for_another_one(name):
    mine = _term(2, name=name, register=False)
    with pytest.raises(ValueError, match=f"'{name}' is not registered .register=False., and another term"):
        mine(beta=50.0)
    assert _term(2, name="test_unregistered", register=False)(beta=2.0).name == "test_unregistered"


def test_an_unregistered_rule_does_not_stand_for_another_one():
    @interaction(kind="birth_death", families=("classical",), name="birth_death", register=False)
    def mine(state):
        """Do nothing."""

    with pytest.raises(ValueError, match="'birth_death' is not registered .register=False., and another rule"):
        mine()


def test_a_rule_replaces_an_alias_only_with_replace():
    def rule(state):
        """Do nothing."""

    options = {"kind": "birth_death", "families": ("classical",), "name": "birth"}
    with pytest.raises(ValueError, match="alias of 'classical.birth'. Choose another name or pass replace=True"):
        interaction(rule, **options)
    assert "birth" in describe_plugin("classical.birth").aliases

    mine = interaction(rule, replace=True, **options)
    assert create_plugin("birth").rule is mine
    assert "birth" not in describe_plugin("classical.birth").aliases  # which keeps its own name
    assert default_registry.resolve("classical.birth") is not mine._factory


# Entries of the pipeline


@pytest.mark.parametrize("entry, message", [
    ({"name": "polar_alignment", "beta": 3.0},
     r"has unknown keys \['beta'\]; .*'parameters': \{'beta': \.\.\.\}"),
    ({"name": "polar_alignment", "beta": 3.0, "parameters": {"include_center": True}}, r"unknown keys \['beta'\]"),
    ({"name": "birth_death", "params": {"birth_rate": 0.2}}, "unknown keys .*did you mean 'parameters'"),
    ({"name": "birth_death", "Parameters": {"birth_rate": 0.2}}, "unknown keys .*did you mean 'parameters'"),
    ({"name": "birth_death", 1: 2, "comment": "growth"}, r"unknown keys \[1, 'comment'\]"),
    ({"name": "no_such_rule", "beta": 3.0}, "unknown operator 'no_such_rule'"),
])
def test_unknown_keys_of_an_operator_entry_are_refused(entry, message):
    with pytest.raises(ValueError, match=r"dynamics.operators\[0\].*" + message):
        build_model(_model(entry))

    @stack(kind="birth_death", families="classical")
    def stacked(state):
        return [{"name": "random_walk"}, entry]

    message = message.replace("unknown operator", "Unknown plugin")
    with pytest.raises(ValueError, match=r"operators\[1\].*" + message):
        build_model(_model(stacked()))


def test_unknown_keys_of_an_initializer_are_refused():
    initializer = {"name": "region", "parameters": {"extent": 5}, "density": 0.5}
    with pytest.raises(ValueError, match=r"model.state.initializer has unknown keys \['density'\].*'parameters'"):
        build_model(_model(initializer=initializer, density=None))


def _uncalled():
    @interaction(kind="reorientation", families="classical", name="test_stir")
    def stir(state, only_moving=False):
        """Do nothing."""

    @stack(kind="reorientation", families="classical", name="test_stack")
    def stacked(state, beta=1.0):
        return []

    @reorientation_term(coupling="rest", name="test_rest")
    def rest(state):
        """Cells rest."""
        return 1.0

    return stir, stacked, rest


@pytest.mark.parametrize("index, message", [
    (0, r"is the rule 'test_stir' itself; call it to get an entry: stir\(\)"),
    (1, r"is the rule 'test_stack' itself; call it to get an entry: stacked\(\)"),
    (2, r"is the reorientation term 'test_rest' itself; .*ReorientationSpec\(terms=\[rest\(beta=2.0\)\]\)"),
])
def test_an_uncalled_rule_is_refused(index, message):
    with pytest.raises(ValueError, match=r"dynamics.operators\[0\] " + message):
        build_model(_model(_uncalled()[index]))


def test_a_rule_description_is_not_an_entry():
    with pytest.raises(ValueError, match=r"operators\[0\] is the description of the rule 'birth_death'"):
        build_model(_model(describe_plugin("birth_death")))


@pytest.mark.parametrize("terms, message", [
    (lambda rest: [rest], r"\.terms\[0\] is the term 'test_rest' itself; call it to get an entry: rest\(beta="),
    (lambda rest: [rest(), "polar_alignment"], r"\.terms\[1\] must be a term, .* got 'polar_alignment'"),
    (lambda rest: [{"name": "polar_alignment"}], r"\.terms\[0\] must be a term, .* got \{'name'"),
    (lambda rest: rest(), r"\.terms must be a list of terms, .* got ReorientationTermSpec"),
    (lambda rest: "polar_alignment", r"\.terms must be a list of terms, .* got 'polar_alignment'"),
    (lambda rest: None, r"\.terms must be a list of terms, .* got None"),
])
def test_entries_that_are_no_reorientation_terms_are_refused(terms, message):
    with pytest.raises(ValueError, match=r"dynamics.operators\[0\]" + message):
        build_model(_model(ReorientationSpec(terms=terms(_uncalled()[2]))))
