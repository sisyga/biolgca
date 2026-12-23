"""Regression tests of the December 2026 bug hunt: registration and compilation of operators, terms and cues."""

import subprocess
import sys
import types
import warnings
from pathlib import Path

import numpy as np
import pytest

from lgca import interaction, mutation_effect, reorientation_term, stack, switch_cue
from lgca.explorer import _value_at
from lgca.fields import _REACTIONS, PDESpec, reaction
from lgca.model import ModelSpec, SpaceSpec, StateSpec, TimeSpec, build_model
from lgca.mutations import _EFFECTS
from lgca.pipeline import (
    InteractionPipelineSpec,
    ReorientationSpec,
    ReorientationTermSpec,
)
from lgca.plugins import (
    PluginInfo,
    create_plugin,
    default_registry,
    describe_plugin,
    validate_plugin_parameters,
)
from lgca.rules import CellWeights
from lgca.switching import _CUES, parse_probability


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


# Registered functions: switch cues, reactions, mutation effects


def _cue(state):
    return state.density.astype(float)


def _reaction(state, c):
    return 1.0, 0.0


def _effect(rng, size):
    return rng.normal(size=size)


_DECORATORS = {"switch cue": (switch_cue, _cue, _CUES), "reaction": (reaction, _reaction, _REACTIONS),
               "mutation effect": (mutation_effect, _effect, _EFFECTS)}


def _of_module(function, module):
    copy = types.FunctionType(function.__code__, function.__globals__, function.__name__)
    copy.__module__ = module
    return copy


@pytest.mark.parametrize("kind", list(_DECORATORS))
def test_a_function_of_another_module_is_not_replaced_silently(kind):
    register, function, registry = _DECORATORS[kind]
    first = register(_of_module(function, "tumour"), name="test_shared")
    with pytest.raises(ValueError, match=f"The {kind} 'test_shared' is already registered by module 'tumour'"):
        register(_of_module(function, "stroma"), name="test_shared")
    assert registry["test_shared"] is first

    again = register(_of_module(function, "tumour"), name="test_shared")  # a notebook cell that is run again
    assert registry["test_shared"] is again
    other = register(name="test_shared", replace=True)(_of_module(function, "stroma"))
    assert registry["test_shared"] is other


@pytest.mark.parametrize("name", ["density", "field", "gradient", "flux"])
def test_the_built_in_cues_are_not_replaced_silently(name):
    with pytest.raises(ValueError, match=f"'{name}' is already registered by module 'lgca.switching'"):
        switch_cue(_cue, name=name)


def test_a_cue_cannot_be_called_trait():
    with pytest.raises(ValueError, match="choose another name"):
        switch_cue(_cue, name="trait", replace=True)


@pytest.mark.parametrize("parameter, cue", [
    ("name", lambda state, name="": _cue(state)),
    ("kappa", lambda state, kappa=1.0: _cue(state)),
    ("theta", lambda state, theta=1.0: _cue(state)),
    ("beta", lambda state, beta=1.0: _cue(state)),
    ("sensed_species", lambda state, sensed_species=None: _cue(state)),
])
def test_a_cue_parameter_that_is_never_passed_on_is_refused(parameter, cue):
    with pytest.raises(TypeError, match=f"test_crowd: {parameter} .* rename the parameter"):
        switch_cue(cue, name="test_crowd")
    assert "test_crowd" not in _CUES


def test_cue_parameters_called_K_and_n_work_in_all_forms_but_hill():
    received = []

    @switch_cue(name="test_crowd_power")
    def crowd_power(state, n=1, K=1.0):
        received.append((n, K))
        return state.density.astype(float)

    cue = {"name": "test_crowd_power", "K": 2.0, "n": 3}
    for probability in ({"cues": [{**cue, "kappa": 1.0}]}, {"rate": 0.1, "cues": [{**cue, "beta": 1.0}]}):
        rates = {"rates": [[0, probability], [0, 0]]}
        build_model(_model({"name": "phenotype_switch", "parameters": rates}, n_species=2)).step()
    assert received and set(received) == {(3, 2.0)}
    with pytest.raises(ValueError, match="'test_crowd_power' has parameters called n, K, .* rename them"):
        parse_probability({"hill": [cue]})


def test_keys_of_reactions_and_effects_are_no_parameters():
    with pytest.raises(TypeError, match="'name' is the name of the reaction"):
        reaction(lambda state, c, name="a": (1.0, 0.0))
    with pytest.raises(TypeError, match="bounds are keys of the effect"):
        mutation_effect(lambda rng, size, bounds=(0, 1): rng.normal(size=size))


# Rules of shipped examples and zoo entries, registered on demand


def _in_a_new_process(code):
    """The output of ``code`` in a process that has not imported the zoo (conftest.py has)."""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300, check=False,
                            cwd=Path(__file__).resolve().parents[1])
    assert result.returncode == 0, result.stderr
    return result.stdout.split()


@pytest.mark.needs_processes
@pytest.mark.needs_threads
def test_a_rule_that_another_thread_is_importing_is_found():
    names = _in_a_new_process("""
import threading, time
from lgca.plugins import (
    PluginInfo,
    create_plugin,
    default_registry,
    describe_plugin,
    validate_plugin_parameters,
)

register, importing = default_registry.register, threading.Event()

def slow_register(*args, **options):
    importing.set()  # the module is in sys.modules, its rules are not registered yet
    time.sleep(0.2)
    register(*args, **options)

default_registry.register = slow_register
thread = threading.Thread(target=describe_plugin, args=("jamming.influx",))
thread.start()
importing.wait()
print(describe_plugin("jamming.influx").name, create_plugin("jamming.influx").name)
thread.join()
""")
    assert names == ["jamming.influx", "jamming.influx"]


@pytest.mark.needs_processes
def test_short_names_of_a_shipped_term_do_not_depend_on_an_earlier_import():
    output = _in_a_new_process("""
from lgca.model import ModelSpec
from lgca.pipeline import InteractionPipelineSpec, ReorientationSpec, ReorientationTermSpec
from lgca.study import _get, _tokens, resolve_path, vary

terms = [ReorientationTermSpec("jamming.pressure", parameters={"rho_0": 2.0}),
         ReorientationTermSpec("jamming.adhesion")]
spec = ModelSpec(dynamics=InteractionPipelineSpec(operators=[ReorientationSpec(terms=terms[1:])]))
print(_get(spec, _tokens("dynamics.operators[0].terms[0].parameters.scale")))
print(resolve_path(spec, "scale"))
spec = ModelSpec(dynamics=InteractionPipelineSpec(operators=[ReorientationSpec(terms=terms)]))
try:
    vary(spec, {"rho_0": 1.0})
except KeyError as exc:
    print("several" if "several places" in str(exc) else exc)
""")
    assert output == ["1.0", "dynamics.operators[0].terms[0].parameters.scale", "several"]


@pytest.mark.parametrize("name, value, default", [("sweeps", 5, 10), ("channels", "velocity", "all"),
                                                  ("species", 0, None)])
def test_defaults_of_a_reorientation_can_be_reconfigured_and_explored(name, value, default):
    spec = _model(ReorientationSpec(terms=[ReorientationTermSpec("polar_alignment", beta=2.0)]))
    model = build_model(spec)
    path = f"dynamics.operators[0].parameters.{name}"
    model.reconfigure({path: value})

    assert model.metadata["reconfigurations"][0]["changes"] == {path: {"old": default, "new": value}}
    assert getattr(model.pipeline.operators[0], name) == value
    assert _value_at(spec, path) == default


# The trial call of a term when the model is built


def test_a_term_is_tried_with_a_step_that_it_will_see():
    @reorientation_term(coupling="rest", name="test_protocol")
    def protocol(state, strengths):
        """Cells rest with a strength per time step."""
        return strengths[state.step]

    @reorientation_term(coupling="rest", name="test_adapting")
    def adapting(state):
        """Cells rest less and less."""
        return np.float64(1.0) / state.step

    spec = _model(ReorientationSpec(terms=[protocol(strengths={1: 0.0, 2: 1.0}), adapting()]), steps=2)
    model = build_model(spec)
    model.run(showprogress=False)

    # the next step is 3; the protocol of the running model has entries from then on only
    model.reconfigure({"strengths": {3: 5.0}})
    model.step()
    with pytest.raises(KeyError, match="4"):
        model.step()


# Traits that stacks give the cells


def _kappa_stacks():
    @stack(kind="reorientation", families=("ib", "nove_ib"), traits="kappa", name="test_inner")
    def inner(state, kappa=1.0):
        """Give the cells a kappa."""
        return [{"name": "random_walk"}]

    @stack(kind="reorientation", families=("ib", "nove_ib"), name="test_outer")
    def outer(state, kappa=1.0):
        """A stack around a stack that gives the cells a kappa."""
        return [inner(kappa=kappa)]

    return inner, outer


def _reader(kind):
    @reorientation_term(coupling="rest", name="test_lazy")
    def lazy(state):
        """Cells with a large kappa rest."""
        return CellWeights(state.cells.label, state.cells["kappa"])

    @stack(kind="reorientation", families=("ib", "nove_ib"), name="test_reader")
    def reading(state):
        return [ReorientationSpec(terms=[lazy()])]

    return {"term": ReorientationSpec(terms=[lazy()]),
            "trait": ReorientationSpec(terms=[ReorientationTermSpec("polar_alignment", trait="kappa")]),
            "pde": PDESpec(field="signal", diffusion=1.0, decay=0.1, cells=[{"production": "kappa"}]),
            "stack": reading()}[kind]


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("kind", ["term", "trait", "pde", "stack"])
@pytest.mark.parametrize("state", [{}, {"volume_exclusion": False, "capacity": 8}])
def test_an_operator_may_read_a_trait_of_a_stack_listed_after_it(kind, nested, state):
    giver = _kappa_stacks()[nested](kappa=3.0)
    reader = _reader(kind)
    for operators in ([giver, reader], [reader, giver]):
        model = build_model(_model(*operators, identity_based=True, fields={"signal": 0.0}, **state))
        assert np.all(model.lgca.props["kappa"][:] == 3.0)
        assert model.pipeline.operator_names == [
            "test_outer" if operator is giver and nested else "test_inner" if operator is giver else
            {"pde": "pde", "stack": "test_reader"}.get(kind, "reorientation.boltzmann") for operator in operators]
        model.step()


def test_two_stacks_that_set_a_trait_to_different_values_warn():
    inner, outer = _kappa_stacks()
    with pytest.warns(UserWarning, match="test_inner gives the cell trait 'kappa' the initial value 5.0, but "
                                         "test_inner, listed before it, set it to 3.0"):
        model = build_model(_model(inner(kappa=3.0), outer(kappa=5.0), identity_based=True))
    assert np.all(model.lgca.props["kappa"][:] == 3.0)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        build_model(_model(inner(kappa=3.0), outer(kappa=3.0), identity_based=True))
        model = build_model(_model(inner(kappa=3.0), outer(kappa=5.0), identity_based=True, traits={"kappa": 1.0}))
        model.step()
    with pytest.warns(UserWarning, match="the living cells keep their values"):  # and no word about the two stacks
        model.reconfigure({"dynamics.operators[0].parameters.kappa": 4.0})
    assert np.all(model.lgca.props["kappa"][:] == 1.0)


def test_a_stack_of_another_family_adds_no_traits():
    inner, _ = _kappa_stacks()
    with pytest.raises(ValueError, match="test_inner is written for models identity-based"):
        build_model(_model(inner()))


# Descriptions and checks of parameters


@pytest.mark.parametrize("label, good, bad", [
    ("probability", [0, 0.5, 1, np.float32(0.5), [0.1, 0.9], np.array([[0.0, 1.0]])],
     ["0.5", "half", None, np.nan, np.inf, True, -0.1, [0.5, 1.5], [0.5, None], [[0.1], [0.1, 0.2]], {}]),
    ("finite scalar", [0, -2.5, np.float64(1.0), np.int32(3), np.array(2.0)],
     ["0.5", "half", None, np.nan, np.inf, True, [1.0], {}]),
    ("positive integer", [1, 3.0, np.int64(2)], [0, 1.5, "2", None, np.nan, np.inf, True, [1], {}]),
    ("non-negative integer", [0, 3.0, np.int64(2)], [-1, 1.5, "2", None, np.nan, np.inf, False, [1], {}]),
])
def test_numeric_parameters_are_checked_by_their_type_label(label, good, bad):
    info = PluginInfo(name="test.rule", operator_kind="birth_death", backend_families=("classical",),
                      parameters={"p": {"default": 1, "type_label": label}})
    for value in good:
        validate_plugin_parameters(info, {"p": value})
    for value in bad:
        with pytest.raises(ValueError, match=f"test.rule.p must be a {label}, got "):
            validate_plugin_parameters(info, {"p": value})


def test_a_model_names_the_parameter_that_is_no_number():
    with pytest.raises(ValueError, match="custom.rest_or_align.beta must be a finite scalar, got None"):
        build_model(_model({"name": "custom.rest_or_align", "parameters": {"beta": None}}))


def test_parameters_described_together_share_the_description():
    @interaction(kind="birth_death", families="classical", register=False, name="test_joint")
    def joint(state, r_b=0.2, r_d=0.05, scale=1.0, mode="a"):
        """Growth.

        Parameters
        ----------
        r_b, r_d : float
            Rates of division
            and death.
        scale : float
            Scale of the crowding.
        mode : {'a', 'b'}
            Which one.

        Notes
        -----
        None.
        """

    assert {name: spec.description for name, spec in joint.info.parameter_specs.items()} == {
        "r_b": "Rates of division and death.", "r_d": "Rates of division and death.",
        "scale": "Scale of the crowding.", "mode": "Which one."}
