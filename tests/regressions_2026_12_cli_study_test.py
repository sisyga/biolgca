"""Regressions of the December 2026 bug hunt: the ``biolgca`` command and :func:`lgca.study.sweep`."""

import json

import numpy as np
import pandas as pd
import pytest

from lgca.cli import _parse_value, main
from lgca.model import (
    AnalysisSpec,
    ModelSpec,
    SpaceSpec,
    StateSpec,
    TimeSpec,
    build_model,
    run_model,
    save_model_spec,
)
from lgca.pipeline import InteractionPipelineSpec
from lgca.simulation import (
    ChannelDensityRecorder,
    CSVSnapshotObserver,
    FamilyPopulationRecorder,
    NodeRecorder,
    OrderParameterRecorder,
)
from lgca.study import sweep, vary


def _growth(observers=(), steps=5, operators=None, **state):
    """Cells that divide and move on a line."""
    if not {"density", "nodes", "initializer"} & set(state):
        state["density"] = 0.4
    if operators is None:
        operators = [{"name": "birth_death", "parameters": {"birth_rate": 0.1}},
                     {"name": "random_walk", "parameters": {"channels": "velocity"}}]
    return ModelSpec(space=SpaceSpec(geometry="lin", dims=30), state=StateSpec(**{"restchannels": 1, **state}),
                     time=TimeSpec(steps=steps, seed=1), dynamics=InteractionPipelineSpec(operators=operators),
                     analysis=AnalysisSpec(observers=list(observers)))


def _alignment(**parameters):
    return ModelSpec(space=SpaceSpec(geometry="hex", dims=(10, 10)), state=StateSpec(density=0.3),
                     time=TimeSpec(steps=5, seed=3), dynamics=InteractionPipelineSpec(operators=[
                         {"name": "polar_alignment", "parameters": {"beta": 2.0, **parameters}}]))


@pytest.mark.parametrize("text, value", [
    ("True", True), ("False", False), ("None", None), ("true", True), ("null", None),
    (".5", 0.5), ("1.", 1.0), ("+0.1", 0.1), ("-.5e-3", -0.5e-3), ("+3", 3), ("3", 3), ("1e2", 100.0),
    ("velocity", "velocity"), ("TRUE", "TRUE"), ("1_000", "1_000"), ("nan", "nan"), ("inf", "inf"),
    ("a.npz", "a.npz"), ("1.2.3", "1.2.3"),
])
def test_vary_reads_python_and_json_spellings(text, value):
    parsed = _parse_value(text)
    assert parsed == value and type(parsed) is type(value)


@pytest.mark.parametrize("flag", ["include_center", "normalize"])
def test_a_sweep_row_labelled_false_ran_with_the_flag_off(flag, tmp_path):
    model = save_model_spec(_alignment(), tmp_path / "model.json")
    tables = {}
    for spelling in ("True,False", "true,false"):
        output = tmp_path / spelling
        assert main(["sweep", str(model), "--vary", f"{flag}={spelling}", "--measure", "nodes",
                     "--output", str(output)]) == 0
        tables[spelling] = pd.read_csv(output / "table.csv")
    assert tables["True,False"][flag].tolist() == [True, False]
    pd.testing.assert_frame_equal(tables["True,False"], tables["true,false"])
    on, off = tables["True,False"].nodes
    assert on != off


@pytest.mark.parametrize("flag", ["include_center", "normalize"])
@pytest.mark.parametrize("value", ["False", "", None, 2])
def test_polar_alignment_refuses_flags_that_are_not_booleans(flag, value):
    with pytest.raises(TypeError, match=f"{flag} must be True or False"):
        run_model(_alignment(**{flag: value}), showprogress=False)


@pytest.mark.parametrize("value", [0, 1, np.False_, np.True_])
def test_polar_alignment_takes_zero_and_one(value):
    given = run_model(_alignment(normalize=value), showprogress=False).lgca.nodes
    np.testing.assert_array_equal(given, run_model(_alignment(normalize=bool(value)), showprogress=False).lgca.nodes)


def _validate_and_run(spec, folder, capsys):
    """The exit code and the errors of ``validate`` and of ``run`` for a model, and the run directory."""
    model = save_model_spec(spec, folder / "model.json")
    capsys.readouterr()
    validated = main(["validate", str(model)]), capsys.readouterr().err
    ran = main(["run", str(model), "--output", str(folder / "run")]), capsys.readouterr().err
    return validated, ran, folder / "run"


@pytest.mark.parametrize("spec, message", [
    (_growth(operators=[{"name": "birth_death", "parameters": {"birth_rate": 1.5}}]), "birth_rate must be prob"),
    (_growth(operators=[{"name": "birth_death", "parameters": {"birth_rate": -0.1}}]), "birth_rate must be prob"),
    (_growth(operators=[{"name": "birth_death", "parameters": {
        "birth_rate": {"max": 0.1, "cues": [{"name": "field", "field": "oxygen"}]}}}]), "oxygen"),
    (_growth(operators=[{"name": "random_walk", "parameters": {"channels": "rest"}}], restchannels=0), "rest"),
    (ModelSpec(space=SpaceSpec(geometry="hex", dims=(8, 9)), state=StateSpec(density=0.3),
               time=TimeSpec(steps=2, seed=1)), "even number of rows"),
])
def test_validate_refuses_models_that_fail_in_their_first_step(spec, message, tmp_path, capsys):
    (code, err), (run_code, run_err), _ = _validate_and_run(spec, tmp_path, capsys)
    assert code == run_code == 2
    assert message in err and message in run_err


def test_validate_takes_a_model_without_steps_that_could_not_step(tmp_path, capsys):
    """Hexagonal lattices with an odd number of rows are allowed for models that do not evolve."""
    spec = ModelSpec(space=SpaceSpec(geometry="hex", dims=(8, 9)), state=StateSpec(density=0.3),
                     time=TimeSpec(steps=0, seed=1))
    (code, _), (run_code, _), _ = _validate_and_run(spec, tmp_path, capsys)
    assert code == run_code == 0


@pytest.mark.parametrize("observer, state, message", [
    (OrderParameterRecorder(), {}, "OrderParameterRecorder"),
    (ChannelDensityRecorder(), {}, "ChannelDensityRecorder"),
    (FamilyPopulationRecorder(), {}, "FamilyPopulationRecorder"),
    (CSVSnapshotObserver(kind="densty"), {}, "densty"),
    (CSVSnapshotObserver(kind="channel_pop"), {}, "volume exclusion"),
    (NodeRecorder(), {"steps": 10**7}, "Recording requires"),
])
def test_validate_and_run_check_the_recorders_before_anything_is_written(observer, state, message, tmp_path,
                                                                         capsys):
    (code, err), (run_code, run_err), output = _validate_and_run(_growth([observer], **state), tmp_path, capsys)
    assert code == run_code == 2
    assert message in err and message in run_err
    assert not output.exists()


@pytest.mark.parametrize("state", [{}, {"n_species": 2}, {"identity_based": True}])
def test_snapshots_of_the_channel_populations_without_volume_exclusion(state, tmp_path, capsys):
    """The kind channel_pop holds what ChannelDensityRecorder records, in every model family."""
    observers = [CSVSnapshotObserver(kind="channel_pop", filename="{step}.csv"), ChannelDensityRecorder()]
    spec = _growth(observers, steps=2, volume_exclusion=False, capacity=6, **state,
                   operators=[{"name": "random_walk"}])
    (code, err), (run_code, run_err), output = _validate_and_run(spec, tmp_path, capsys)
    assert (code, run_code) == (0, 0), err + run_err
    with np.load(output / "measurements.npz") as data:
        recorded = data["channel_pop_t"]
    for step in range(3):
        assert pd.read_csv(output / f"{step}.csv").value.tolist() == recorded[step].ravel().tolist()


@pytest.mark.parametrize("kind", ["density", "nodes", "channel_pop"])
def test_checking_a_snapshot_does_not_change_the_model(kind):
    """The check runs before the run: it must not turn the cell table into label lists."""
    model = build_model(_growth(volume_exclusion=False, capacity=6, identity_based=True,
                                operators=[{"name": "random_walk"}]))
    model.step()
    table = model.lgca.__dict__["_store"]
    assert table is not None
    CSVSnapshotObserver(kind=kind)._check(model.lgca)
    assert model.lgca.__dict__["_store"] is table
