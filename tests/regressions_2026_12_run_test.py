"""Regressions of December 2026: running, reconfiguring, rolling back, copying and recording models."""

import copy
import gc
import hashlib
import importlib
import inspect
import os
import pickle
import sys
import warnings
import weakref
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pytest

import lgca
from lgca import get_lgca, interaction
from lgca._warnings import _PACKAGE_DIR, warn_user
from lgca.model import (
    AnalysisSpec,
    ModelSpec,
    SpaceSpec,
    StateSpec,
    TimeSpec,
    UncheckedChangeWarning,
    build_model,
    run_model,
)
from lgca.operator_base import BirthDeathOperator, PluginInfo
from lgca.pipeline import (
    InteractionPipelineSpec,
    ReorientationSpec,
    ReorientationTermSpec,
)
from lgca.transaction import StepTransaction

FAMILIES = {"classical": {}, "nove": {"ve": False}, "ib": {"ib": True}, "nove_ib": {"ve": False, "ib": True}}


def _spec(operators, dims=(8, 8), steps=3, observers=(), family="classical", **state):
    exclusion = family in ("classical", "ib")
    if not exclusion:
        state.setdefault("capacity", 8)
    return ModelSpec(
        space=SpaceSpec("square", dims),
        state=StateSpec(**{"density": 1.0, "restchannels": 1, **state}, volume_exclusion=exclusion,
                        identity_based=family.endswith("ib")),
        time=TimeSpec(steps=steps, seed=1),
        dynamics=InteractionPipelineSpec(operators=operators), analysis=AnalysisSpec(observers=observers))


# ---------------------------------------------------- parameters that give the first cells a trait

STACKS = [("evo_steric", "r_b"), ("birthdeath_discrete", "r_b"), ("go_or_grow_kappa", "kappa"),
          ("nove_ib.evo_steric", "r_b")]  # the last one is a stack that holds the first


@pytest.mark.parametrize(("name", "trait"), STACKS)
def test_reconfigure_says_that_living_cells_keep_their_trait(name, trait):
    model = build_model(_spec([{"name": name}], family="nove_ib"))
    model.step()
    before = np.array(model.lgca.props[trait])

    with pytest.warns(UserWarning, match=f"initial trait '{trait}'.*living cells keep") as caught:
        model.reconfigure({trait: 0.6})
    assert sum("initial trait" in str(warning.message) for warning in caught) == 1  # not also for the trial step
    np.testing.assert_array_equal(np.array(model.lgca.props[trait]), before)

    model.lgca.props[trait][:] = 0.6  # as the warning advises
    assert set(np.array(model.lgca.props[trait])) == {0.6}
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)  # (the old name warns with a FutureWarning)
        model.reconfigure({trait: 0.6})  # no new value
        model.step()


def test_reconfigure_of_another_parameter_does_not_warn_about_traits():
    model = build_model(_spec([{"name": "go_or_grow_kappa"}], family="nove_ib"))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.reconfigure({"r_d": 0.05})


def test_the_trait_warning_as_an_error_leaves_the_model_unchanged():
    model = build_model(_spec([{"name": "evo_steric"}], family="nove_ib"))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(UserWarning, match="initial trait"):
            model.reconfigure({"r_b": 0.6})
    assert "reconfigurations" not in model.metadata
    assert model.spec is model.initial_spec


def test_the_explorer_builds_a_new_model_for_an_initial_trait():
    pytest.importorskip("ipywidgets")
    explorer = lgca.explore(_spec([{"name": "evo_steric"}], family="nove_ib"), {"r_b": (0.0, 1.0), "alpha": (0.0, 5.0)})
    try:
        explorer.advance(2)
        explorer.set(alpha=1.0)  # changes the running model
        assert explorer.step == 2
        explorer.set(r_b=0.5)
        assert explorer.step == 0 and explorer.last_error is None
        assert set(np.array(explorer.lgca.props["r_b"])) == {0.5}
    finally:
        explorer.close()


# ------------------------------------------------------------------ rollback of trait[index] = values

INDICES = {
    "labels": lambda n: np.array([1, 3]), "last": lambda n: -1, "negative slice": lambda n: slice(-3, None),
    "all": lambda n: slice(None), "mask": lambda n: np.arange(n) % 2 == 0, "ellipsis": lambda n: Ellipsis,
    "negative labels": lambda n: np.array([-1, -2]), "reversed": lambda n: slice(None, None, -1)}


@pytest.mark.parametrize("grow", [False, True])
@pytest.mark.parametrize("index", INDICES)
@pytest.mark.parametrize("family", ["ib", "nove_ib"])
def test_every_index_of_a_trait_is_rolled_back(family, index, grow):
    def fail(lattice):
        trait = lattice.props["a"]
        trait[INDICES[index](len(trait))] = 7
        if grow:  # a new buffer, and then a wider dtype
            trait.extend(np.zeros(500, dtype=int))
            trait[:] = 8.5
        raise RuntimeError("the rule's own error")

    @interaction(kind="birth_death", families=("ib", "nove_ib"), name="failing_trait_write")
    def failing_trait_write(state):
        fail(state._lgca)

    declared = build_model(_spec([failing_trait_write()], family=family, traits={"a": 1}))
    quick = get_lgca(geometry="square", dims=(8, 8), density=1.0, seed=1, interaction=fail, **FAMILIES[family])
    quick.props["a"] = lgca.cells.TraitArray(np.ones(quick.maxlabel + 1, dtype=int))
    for lattice, step in ((declared.lgca, declared.step), (quick, quick.timestep)):
        trait = lattice.props["a"]
        trait.extend(np.arange(2, 7))  # as after divisions: the buffer has spare room at its end
        assert len(trait._data) > len(trait)
        before = np.array(trait)
        with pytest.raises(RuntimeError, match="the rule's own error") as error:
            step()
        assert "rolled back: the model is in the state before it" in error.value.__notes__[0]
        np.testing.assert_array_equal(np.array(lattice.props["a"]), before)
        assert trait.dtype == before.dtype and trait._journal is None


@pytest.mark.parametrize("direct", [False, True])
def test_a_failed_rollback_keeps_the_error_and_stops_the_model(monkeypatch, direct):
    def broken(self):
        raise ValueError("no way back")

    def fail(lattice):
        lattice.nodes[...] = 0
        raise RuntimeError("the rule's own error")

    lattice = get_lgca(geometry="square", dims=(6, 6), density=1.0, seed=1,
                       interaction="random_walk" if direct else fail)
    if direct:  # the named interaction, called without a step
        monkeypatch.setattr(lattice._compiled_model.pipeline.operators[0], "apply",
                            lambda context, step: fail(context.lgca))
    step = (lambda: lattice.interaction(lattice)) if direct else lattice.timestep
    with monkeypatch.context() as patch:
        patch.setattr(StepTransaction, "_restore_traits", broken)
        with pytest.raises(RuntimeError, match="the rule's own error") as error:
            step()
    assert "could not be rolled back (ValueError: no way back)" in error.value.__notes__[0]
    for go_on in (step, lattice.timestep):
        with pytest.raises(RuntimeError, match="could not be rolled back.*build it again"):
            go_on()


# --------------------------------------------------------------- steps outside a compiled model

def _shuffle(lattice):
    lattice.cell_density = lattice.cell_density.copy()


@pytest.mark.parametrize("named", [False, True])
@pytest.mark.parametrize("family", FAMILIES)
def test_models_are_freed_after_a_step(family, named):
    model = get_lgca(geometry="square", dims=(6, 6), density=1.0, seed=1, **FAMILIES[family],
                     interaction="random_walk" if named else _shuffle)
    if named:
        model.interaction(model)
    else:
        model.timestep()
        model.timestep()
    alive = weakref.ref(model)
    del model
    gc.collect()
    assert alive() is None


@pytest.mark.parametrize("family", FAMILIES)
def test_a_function_that_calls_a_named_interaction_is_rolled_back(family):
    model = get_lgca(geometry="square", dims=(6, 6), density=1.0, seed=1, interaction="random_walk",
                     **FAMILIES[family])
    named = model.interaction

    def mine(lattice):
        named(lattice)
        lattice.nodes = np.empty_like(lattice.nodes) if lattice.nodes.dtype == object else 0 * lattice.nodes
        if lattice.nodes.dtype == object:
            for index in np.ndindex(lattice.nodes.shape):
                lattice.nodes[index] = []
        raise RuntimeError("after the named interaction")

    model.set_interaction(interaction=mine)
    before, stream = copy.deepcopy(model.nodes), model.rng.bit_generator.state
    with pytest.raises(RuntimeError, match="after the named interaction"):
        model.timestep()
    assert np.array_equal(model.nodes, before) and before.astype(bool).any()
    assert model.rng.bit_generator.state == stream


# ----------------------------------------------------------------------------------- interrupts

def _interrupt_at(line, step):
    """Run ``step`` with a KeyboardInterrupt before the given line (counted from 1) of the step and its
    checkpoint; return the number of lines and the exception."""
    lines, error = [0], None

    def trace(frame, event, argument):
        if frame.f_code.co_filename not in (sys.modules["lgca.model"].__file__, sys.modules["lgca.transaction"].__file__):
            return None

        def local(frame, event, argument):
            if event == "line":
                lines[0] += 1
                if lines[0] == line:
                    raise KeyboardInterrupt
            return local
        return local

    previous = sys.gettrace()
    sys.settrace(trace)
    try:
        step()
    except KeyboardInterrupt as exc:
        error = exc
    finally:
        sys.settrace(previous)
    return lines[0], error


@pytest.mark.parametrize("family", ["classical", "ib"])
def test_an_interrupted_step_is_undone_or_counted(family):
    operators = [{"name": "birth_death", "parameters": {"birth_rate": 0.3, "death_rate": 0.1}},
                 {"name": "random_walk"}]

    def model():
        made = build_model(_spec(operators, dims=(4, 4), family=family, **({"traits": {"a": 1.0}} if family == "ib" else {})))
        made.step()
        return made

    start, end = model().lgca.nodes.copy(), model()
    lines, _ = _interrupt_at(0, end.step)
    after_next = copy.deepcopy(end)
    after_next.step()
    assert lines > 20 and not np.array_equal(start, end.lgca.nodes)
    for line in range(1, lines + 1):
        cut = model()
        _, error = _interrupt_at(line, cut.step)
        assert error is not None
        applied = cut._step == 2
        np.testing.assert_array_equal(cut.lgca.nodes, end.lgca.nodes if applied else start)
        if hasattr(error, "__notes__"):
            assert not applied and "was rolled back" in error.__notes__[0]
        while cut._step < 3:
            cut.step()
        np.testing.assert_array_equal(cut.lgca.nodes, after_next.lgca.nodes)
        if family == "ib":  # an open record of the old values would grow with every step
            assert cut.lgca.props["a"]._journal is None


def test_a_second_interrupt_during_the_rollback_stops_the_model(monkeypatch):
    model = build_model(_spec([{"name": "random_walk"}]))

    def interrupted(*arguments, **keywords):
        raise KeyboardInterrupt

    monkeypatch.setattr(model.pipeline, "execute_step", interrupted)
    with monkeypatch.context() as patch:
        patch.setattr(StepTransaction, "_restore_traits", interrupted)
        with pytest.raises(KeyboardInterrupt) as error:
            model.step()
    assert "could not be rolled back" in error.value.__notes__[0]
    with pytest.raises(RuntimeError, match="rebuild the model"):
        model.step()


# -------------------------------------------------------------------------------------- pickling

def _goes_on_alike(model, step, read):
    copied = pickle.loads(pickle.dumps(model))
    for _ in range(3):
        step(model)
        step(copied)
    np.testing.assert_array_equal(read(copied), read(model))


@pytest.mark.parametrize("family", FAMILIES)
def test_models_and_results_of_every_family_can_be_pickled(family):
    spec = _spec([{"name": "birth_death", "parameters": {"birth_rate": 0.2, "death_rate": 0.1}},
                  {"name": "random_walk"}], family=family)
    model = build_model(spec)
    model.step()
    _goes_on_alike(model, lambda m: m.step(), lambda m: m.lgca.cell_density)
    result = pickle.loads(pickle.dumps(run_model(spec, showprogress=False)))
    np.testing.assert_array_equal(result.lgca.cell_density, run_model(spec, showprogress=False).lgca.cell_density)


@pytest.mark.parametrize("name", ["birthdeath_cancerdfe", "go_or_grow_kappa", "go_or_grow_kappa_chemo",
                                  "go_or_grow_glioblastoma", "evo_steric"])
def test_legacy_names_of_research_models_can_be_pickled(name):
    model = get_lgca(geometry="square", dims=(6, 6), density=1.0, seed=1, interaction=name, ve=False, ib=True)
    model.timestep()
    _goes_on_alike(model, lambda m: m.timestep(), lambda m: m.cell_density)


@pytest.mark.parametrize("copy_model", [copy.deepcopy, lambda model: pickle.loads(pickle.dumps(model))],
                         ids=["deepcopy", "pickle"])
def test_a_copy_with_a_multigrid_hierarchy_goes_on_exactly(copy_model):
    pytest.importorskip("pyamg")
    pde = {"field": "o", "diffusion": 1.0, "decay": 0.05, "production": 0.1, "cells": [{"uptake": 0.2}],
           "solver": "steady", "solver_options": {"backend": "amg"}}
    model = build_model(_spec([{"name": "random_walk"}, {"name": "pde", "parameters": pde}], dims=(20, 20),
                              family="nove", fields={"o": 1.0}))
    for _ in range(3):
        model.step()
    copied = copy_model(copy_model(model))  # also a copy whose hierarchy was not needed yet
    for _ in range(10):
        model.step()
        copied.step()
    np.testing.assert_array_equal(copied.lgca.o, model.lgca.o)
    np.testing.assert_array_equal(copied.lgca.nodes, model.lgca.nodes)
    assert copied.pipeline.operators[1].statistics == model.pipeline.operators[1].statistics


def _run_in_worker(spec):
    return run_model(spec, showprogress=False)


@pytest.mark.needs_processes
def test_a_worker_process_returns_the_result():
    spec = _spec([{"name": "random_walk"}], family="nove_ib")
    with ProcessPoolExecutor(1) as pool:
        result = pool.submit(_run_in_worker, spec).result(timeout=120)
    np.testing.assert_array_equal(result.lgca.cell_density, _run_in_worker(spec).lgca.cell_density)


# ------------------------------------------------------------------- the trial step of reconfigure

class _Log:
    def __init__(self):
        self.steps = []

    def on_step(self, lattice, step):
        pass


class _Logging(BirthDeathOperator):
    def __init__(self, log):
        super().__init__(info=PluginInfo("logging", "birth_death", ("classical",)))
        self.log = log

    def apply(self, context, step):
        self.log.steps.append(step)


def test_the_trial_step_does_not_write_into_the_observers():
    log = _Log()
    model = build_model(_spec([_Logging(log), {"name": "polar_alignment"}], observers=(log,)))
    for _ in range(3):
        model.step()
    log.lattice = model.lgca  # copied with the trial's lattice, not a second time
    model.reconfigure({"beta": 2.0})
    assert log.steps == [1, 2, 3]
    model.step()
    assert log.steps == [1, 2, 3, 4]


def test_an_observer_that_cannot_be_copied_leaves_the_change_unchecked():
    log = _Log()
    log.lock = (entry for entry in ())  # like an open file or a lock
    model = build_model(_spec([_Logging(log), {"name": "polar_alignment"}], observers=(log,)))
    with pytest.warns(UncheckedChangeWarning, match="applied unchecked"):
        model.reconfigure({"beta": 2.0})
    assert model.pipeline.operators[1].terms[0].beta == 2.0 and log.steps == []


# ------------------------------------------------------------------------------------ provenance

def _sha256(function):
    return hashlib.sha256(inspect.getsource(function).encode("utf-8")).hexdigest()


def _provenance(operators, **state):
    return build_model(_spec(operators, **state)).metadata["provenance"]


@pytest.mark.parametrize("name", ["polar_alignment", "aggregation"])
def test_a_cue_as_operator_records_the_source_of_the_cue(name):
    from lgca.pipeline import _REORIENTATION_TERMS

    expected = _sha256(_REORIENTATION_TERMS[name].function)
    as_operator = _provenance([{"name": name}])["rules"]
    as_term = _provenance([ReorientationSpec(terms=[ReorientationTermSpec(name)])])["rules"]
    assert as_operator[name]["sha256"] == expected
    assert as_operator == as_term and "reorientation.boltzmann" in as_term


def test_a_term_is_recorded_with_its_species_trait_and_defaults():
    term = ReorientationTermSpec("polar_alignment", beta=2.0, species=1, sensed_species=0)
    record, = _provenance([ReorientationSpec(terms=[term])], n_species=2)["operators"][0]["terms"]
    assert record == {"name": "polar_alignment", "beta": 2.0, "species": 1, "sensed_species": 0, "trait": None,
                      "parameters": {"include_center": False, "normalize": False}}


def test_switch_cues_and_mutation_effects_are_recorded(monkeypatch):
    from lgca import mutations, switching

    monkeypatch.setattr(switching, "_CUES", dict(switching._CUES))
    monkeypatch.setattr(mutations, "_EFFECTS", dict(mutations._EFFECTS))

    @lgca.switch_cue
    def own_cue(state):
        return state.density

    @lgca.switch_cue
    def own_factor(state):
        return state.density + 1.0

    @lgca.mutation_effect
    def own_effect(rng, size):
        return np.zeros(size)

    def direct_effect(rng, size):
        return np.ones(size)

    birth = {"max": 0.2, "cues": [{"name": "own_cue", "kappa": -1.0, "theta": 0.5}]}
    death = {"max": 0.1, "hill": [{"name": "own_factor", "K": 0.5}]}
    effects = {"a": {"function": "own_effect"}, "b": direct_effect}
    rules = _provenance(
        [{"name": "birth_death", "parameters": {
            "birth_rate": birth, "death_rate": death, "mutation": {"probability": 0.5, "traits": effects}}}],
        family="ib", traits={"a": 0.0, "b": 0.0})["rules"]
    assert rules["switch_cue.own_cue"]["sha256"] == _sha256(own_cue)
    assert rules["switch_cue.own_factor"]["sha256"] == _sha256(own_factor)
    assert rules["mutation_effect.own_effect"]["sha256"] == _sha256(own_effect)
    assert rules[f"{__name__}.{direct_effect.__qualname__}"]["sha256"] == _sha256(direct_effect)


@pytest.mark.parametrize("edit", [lambda text: text.replace("0.25", "0.75"), lambda text: "\n" * 7 + text],
                         ids=["rule changed", "lines added above"])
def test_the_recorded_source_is_the_code_that_ran(tmp_path, monkeypatch, edit):
    source = ('from lgca import interaction, reaction\n\n\n'
              '@interaction(kind="birth_death", families="classical", name="edited_a")\n'
              'def edited_a(state):\n    state.remove_cells(0.25)\n\n\n'
              '@interaction(kind="birth_death", families="classical", name="edited_b")\n'
              'def edited_b(state):\n    state.remove_cells(0.5)\n')
    path = tmp_path / "edited_rules_run.py"
    path.write_text(source, encoding="utf-8")
    monkeypatch.syspath_prepend(tmp_path)
    module = importlib.import_module("edited_rules_run")
    try:
        path.write_text(edit(source), encoding="utf-8")
        rules = _provenance([module.edited_a(), module.edited_b()])["rules"]
    finally:
        del sys.modules["edited_rules_run"]
    first, second = source.split("\n\n\n")[1:]
    for name, text in (("edited_a", first + "\n"), ("edited_b", second)):
        assert rules[name]["sha256"] == hashlib.sha256(text.encode("utf-8")).hexdigest()


# -------------------------------------------------------------------------------------- warnings

@pytest.mark.parametrize("script", ["_model.py", "_scripts" + os.sep + "run.py"])
def test_warnings_name_a_script_beside_the_package(script):
    path = _PACKAGE_DIR + script  # e.g. lgca_model.py in a checkout
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        exec(compile("\nwarn_user('look here')", path, "exec"), {"warn_user": warn_user})  # noqa: S102
    warning, = (warning for warning in caught if str(warning.message) == "look here")
    assert (warning.filename, warning.lineno) == (path, 2)
