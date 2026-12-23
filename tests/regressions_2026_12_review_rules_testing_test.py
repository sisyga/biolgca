"""Regression tests of the review of the December 2026 fixes: the built-in rules and ``lgca.testing``."""

import functools

import numpy as np
import pytest

from lgca import interaction, mutation_effect, reorientation_term, stack, switch_cue
from lgca.fields import PDESpec, reaction
from lgca.model import ModelSpec, SpaceSpec, StateSpec, TimeSpec, build_model
from lgca.pipeline import InteractionPipelineSpec, ReorientationSpec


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


@pytest.mark.parametrize("kind", _KINDS)
def test_an_array_default_behind_a_decorator_that_hands_it_on_stays_read_only(kind):
    def halve(values):
        values *= 0.5
        return values[0]

    default = np.array([0.5])
    with pytest.raises(ValueError, match="read-only"):
        _decorated_model(kind, _hands_on, default, halve).step()
    np.testing.assert_array_equal(default, 0.5)
