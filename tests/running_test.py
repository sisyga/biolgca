"""Runs from the command line, sweeps, parameters changed in a running model, failed steps and continued runs."""

import copy
import importlib
import json
import shutil
import subprocess
import sys
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from lgca import interaction
from lgca.model import (
    AnalysisSpec,
    ModelSpec,
    SpaceSpec,
    StateSpec,
    TimeSpec,
    build_model,
    load_model_spec,
    run_model,
    save_model_spec,
)
from lgca.pipeline import (
    InteractionPipelineSpec,
)
from lgca.simulation import (
    CSVSnapshotObserver,
    FamilyPopulationRecorder,
    NodeRecorder,
    PopulationRecorder,
    SimulationRunner,
)
from lgca.study import final_population, sweep, vary

# ---------------------------------------------------------------------------------------------- the command line

@pytest.mark.needs_processes
def test_cli_subprocess_persists_measurements_and_sample_steps(tmp_path):
    from lgca.simulation import DensityRecorder, NodeRecorder, Schedule

    schedule = Schedule(steps=[0, 2])
    spec = ModelSpec(space=SpaceSpec(geometry="lin", dims=3),
                     state=StateSpec(density=1), time=TimeSpec(steps=2, seed=114),
                     analysis=AnalysisSpec(observers=[NodeRecorder(schedule),
                         DensityRecorder(schedule), PopulationRecorder(schedule)]))
    path = save_model_spec(spec, tmp_path / "model.json")
    output = tmp_path / "run"
    result = subprocess.run([sys.executable, "-m", "lgca.cli", "run", str(path),
                             "--output", str(output)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    with np.load(output / "measurements.npz", allow_pickle=False) as data:
        for name in ("nodes_steps", "dens_steps", "n_steps"):
            np.testing.assert_array_equal(data[name], [0, 2])
        np.testing.assert_array_equal(data["nodes_t"].sum(axis=-1), data["dens_t"])
        np.testing.assert_array_equal(data["dens_t"].sum(axis=-1), data["n_t"])


def test_moved_cli_archive_replays_companion_resource_without_touching_first_run(tmp_path):
    nodes = np.array([[True, False], [False, True], [True, False]])
    np.savez(tmp_path / "input.npz", nodes=nodes)
    spec = ModelSpec(space=SpaceSpec(geometry="lin", dims=3),
        state=StateSpec(initializer={"name": "from_npz", "parameters": {"path": "input.npz"}}),
        time=TimeSpec(steps=2, seed=115),
        dynamics=InteractionPipelineSpec(operators=[{"name": "random_walk"}]),
        analysis=AnalysisSpec(observers=[CSVSnapshotObserver(output_dir="snapshots")]))
    model = save_model_spec(spec, tmp_path / "model.json")
    first = tmp_path / "first"
    assert _main(["run", str(model), "--output", str(first)]) == 0
    before = {p.relative_to(first): p.read_bytes() for p in first.rglob("*") if p.is_file()}
    moved = tmp_path / "moved"
    shutil.copytree(first, moved)
    (tmp_path / "input.npz").unlink()
    archived = moved / "model.resolved.json"
    assert _main(["validate", str(archived)]) == 0
    second = tmp_path / "second"
    assert _main(["run", str(archived), "--output", str(second)]) == 0
    for relative, content in before.items():
        assert (first / relative).read_bytes() == content
    for original in (first / "snapshots").glob("*.csv"):
        assert (second / "snapshots" / original.name).read_bytes() == original.read_bytes()


def _main(argv):
    return importlib.import_module("lgca.cli").main(argv)


# -------------------------------------------------------------------------------------------------------- sweeps

def _growth(steps=15, seed=1):
    return ModelSpec(
        space=SpaceSpec(geometry="lin", dims=60), state=StateSpec(density=0.2, restchannels=1),
        time=TimeSpec(steps=steps, seed=seed),
        dynamics=InteractionPipelineSpec(operators=[
            {"name": "birth_death", "parameters": {"birth_rate": 0.1}},
            {"name": "go_or_rest"},
            {"name": "random_walk", "parameters": {"channels": "velocity"}},
        ]))


def test_a_sweep_has_one_row_per_run_in_order():
    table = sweep(_growth(), grid={"birth_rate": [0.0, 0.3], "steps": [5, 10]}, seeds=[4, 5],
                  showprogress=False)
    assert table.columns.tolist() == ["birth_rate", "steps", "seed", "population"]
    assert table[["birth_rate", "steps", "seed"]].values.tolist() == [
        [b, s, seed] for b in (0.0, 0.3) for s in (5, 10) for seed in (4, 5)]
    expected = final_population(run_model(vary(_growth(seed=5), {"birth_rate": 0.3, "steps": 10}),
                                          showprogress=False))
    assert table.population.iloc[-1] == expected
    assert table.attrs["paths"]["birth_rate"] == "dynamics.operators[0].parameters.birth_rate"
    assert table.attrs["biolgca_version"]


@pytest.mark.parametrize("backend", ["processes", "threads"])
def test_results_do_not_depend_on_the_number_of_workers(backend):
    grid = {"birth_rate": [0.0, 0.2, 0.4]}
    measure = {"final": final_population, "population": "population"}
    serial = sweep(_growth(), grid=grid, seeds=range(3), measure=measure, showprogress=False)
    parallel = sweep(_growth(), grid=grid, seeds=range(3), measure=measure, n_jobs=3, backend=backend,
                     showprogress=False)
    pd.testing.assert_frame_equal(serial.drop(columns="population"), parallel.drop(columns="population"))
    for a, b in zip(serial.population, parallel.population):
        np.testing.assert_array_equal(a, b)


def test_the_command_line_sweeps_into_a_table(tmp_path):

    from lgca.cli import main
    from lgca.model import save_model_spec

    save_model_spec(_growth(steps=4), tmp_path / "model.json")
    output = tmp_path / "runs"
    assert main([
        "sweep", str(tmp_path / "model.json"), "--vary", "birth_rate=0,0.5", "--vary", "channels=velocity,all",
        "--seeds", "0:2", "--output", str(output),
    ]) == 2  # channels occurs in two places
    assert main([
        "sweep", str(tmp_path / "model.json"), "--vary", "birth_rate=0,0.5",
        "--vary", "dynamics.operators[2].parameters.channels=velocity,all", "--seeds", "0:2",
        "--measure", "population", "--output", str(output),
    ]) == 0
    table = pd.read_csv(output / "table.csv")
    assert table.columns.tolist() == ["birth_rate", "channels", "seed", "population"]
    first = table.population.map(lambda values: json.loads(values)[0])
    assert len(table) == 8 and first.iloc[0] == first.iloc[2]  # seed 0 starts the same for every value
    description = json.loads((output / "sweep.json").read_text())
    assert description["seeds"] == [0, 1] and description["grid"]["birth_rate"] == [0, 0.5]
    long = tmp_path / "long"
    assert main(["sweep", str(tmp_path / "model.json"), "--vary", "birth_rate=0,0.5", "--measure", "population",
                 "--long", "--n-jobs", "2", "--output", str(long)]) == 0
    assert len(pd.read_csv(long / "table.csv")) == 10


def test_a_sweep_row_labelled_false_ran_with_the_flag_off(tmp_path):
    spec = ModelSpec(space=SpaceSpec(geometry="square", dims=(8, 8)), state=StateSpec(density=1.0),
                     time=TimeSpec(steps=3, seed=1), dynamics=InteractionPipelineSpec(operators=[
                         {"name": "polar_alignment", "parameters": {"include_center": True}}]))
    model = save_model_spec(spec, tmp_path / "model.json")
    assert _main(["sweep", str(model), "--vary", "include_center=True,False", "--measure", "nodes",
                  "--output", str(tmp_path / "sweep")]) == 0
    table = pd.read_csv(tmp_path / "sweep" / "table.csv")
    assert table.include_center.tolist() == [True, False] and table.nodes[0] != table.nodes[1]


def test_saving_a_model_keeps_the_array_file_of_another_model(tmp_path):
    nodes = np.random.default_rng(1).random((300, 3)) < 0.5
    large = replace(_growth(), state=StateSpec(nodes=nodes, restchannels=1))
    save_model_spec(large, tmp_path / "model.json", max_inline_array=100)
    save_model_spec(_growth(), tmp_path / "model.yaml")
    np.testing.assert_array_equal(load_model_spec(tmp_path / "model.json").state.nodes, nodes)


# ------------------------------------------------------------------------------------------- a changed parameter

def _dividing(steps=4, observers=(), **state):
    state.setdefault("density", 0.3)
    return ModelSpec(
        space=SpaceSpec(geometry="square", dims=(10, 8)), state=StateSpec(restchannels=1, **state),
        time=TimeSpec(steps=steps, seed=5),
        dynamics=InteractionPipelineSpec(operators=[
            {"name": "birth_death", "parameters": {"birth_rate": 0.1, "death_rate": 0.05}},
            {"name": "random_walk"}]),
        analysis=AnalysisSpec(observers=tuple(observers)),
    )


def _everything(model):
    return model.lgca.nodes.tolist(), model.lgca.rng.bit_generator.state, model._step


@pytest.mark.parametrize("state", [{}, {"identity_based": True}, {"volume_exclusion": False, "capacity": 4}])
def test_a_reconfigured_model_runs_as_a_replay_of_its_record(state):
    live = build_model(_dividing(**state))
    live.run(showprogress=False)
    live.reconfigure({"birth_rate": 0.4})
    live.run(showprogress=False)

    record = live.metadata["reconfigurations"]
    assert record == [{"from_step": 5, "changes": {
        "dynamics.operators[0].parameters.birth_rate": {"old": 0.1, "new": 0.4}}}]
    assert live.initial_spec.dynamics.operators[0]["parameters"]["birth_rate"] == 0.1
    assert live.spec.dynamics.operators[0]["parameters"]["birth_rate"] == 0.4
    replay = build_model(live.initial_spec)
    for _ in range(record[0]["from_step"] - 1):
        replay.step()
    replay.reconfigure({path: change["new"] for path, change in record[0]["changes"].items()})
    for _ in range(4):
        replay.step()
    assert _everything(replay) == _everything(live)


# ------------------------------------------------------------------------------------------------- a failed step

_FAMILIES = {  # (identity_based, volume_exclusion, n_species)
    "classical": (False, True, 1), "nove": (False, False, 1), "multispecies": (False, True, 2),
    "ib": (True, True, 1), "nove_ib": (True, False, 1)}
_FAIL = {"at": None, "error": RuntimeError}


@pytest.fixture(autouse=True)
def _rules():  # removed after every test by the fixture in conftest.py
    families =("classical", "nove", "ib", "nove_ib")

    @interaction(kind="birth_death", families=families, name="turnover_with_families")
    def turnover_with_families(state):
        if state.identity_based:  # traits, labels and families change: all of it must come back
            cells = state.cells
            cells.set_trait(np.arange(len(cells)) % 3 == 0, "r_b", 0.3)
            cells.divide(state.rng.random(len(cells)) < 0.3, new_family=True)
            cells.kill(state.rng.random(len(cells)) < 0.2)
        else:
            state.divide_cells(0.3)
            state.remove_cells(0.2)

    @interaction(kind="field", families=families, name="mark")
    def mark(state):
        state.set_field("u", state.field("u") * 0.9 + state.density)

    @interaction(kind="birth_death", families=families, name="failing")
    def failing(state):
        state.remove_cells(0.1)  # draws random numbers and changes cells before it fails
        if state.step == _FAIL["at"]:
            _FAIL["at"] = None  # once: the retried step succeeds
            raise _FAIL["error"]("injected")

    yield
    _FAIL["at"], _FAIL["error"] = None, RuntimeError


def _model(family, boundary="reflecting"):
    identity, volume_exclusion, n_species = _FAMILIES[family]
    return build_model(ModelSpec(
        space=SpaceSpec(geometry="square", dims=(8, 6), boundary=boundary),
        state=StateSpec(density=0.4 if volume_exclusion else 2.0, restchannels=1, identity_based=identity,
                        volume_exclusion=volume_exclusion, n_species=n_species,
                        traits={"r_b": 0.2} if identity else {}, fields={"u": np.zeros((8, 6))}),
        time=TimeSpec(steps=3, seed=7),
        dynamics=InteractionPipelineSpec(operators=[
            {"name": "turnover_with_families"}, {"name": "mark"}, {"name": "failing"},
            {"name": "random_walk"}]),
    ))


def _snapshot(model):
    """Everything a step changes, in a comparable form."""
    lgca = model.lgca
    table = lgca._cell_table() if hasattr(lgca, "_cell_table") else None
    state = {"step": model._step, "random": lgca.rng.bit_generator.state,
             "cells": (table[0].tolist(), table[1].tolist()) if table is not None else lgca.nodes.tolist(),
             "u": np.asarray(lgca.u).tolist(), "density": np.asarray(lgca.cell_density).tolist()}
    if hasattr(lgca, "props"):
        state["traits"] = {name: (np.asarray(values).dtype.str, np.asarray(values).tolist())
                           for name, values in lgca.props.items()}
        state["labels"] = int(lgca.maxlabel)
        state["families"] = (getattr(lgca, "maxfamily", None), repr(getattr(lgca, "family_props", None)))
    return state


def _fail_once(model, name, call):
    """Make ``lgca.<name>`` fail at its ``call``-th call after doing its work; once only.

    The flag lives in the closure: the rollback restores the model's attributes, the wrapper included.
    """
    lgca = model.lgca
    method = getattr(lgca, name)
    calls = []

    def failing(*args, **kwargs):
        method(*args, **kwargs)
        calls.append(1)
        if len(calls) == call:
            raise RuntimeError("injected")

    setattr(lgca, name, failing)


_INJECTIONS = {
    "rule": lambda model: _FAIL.update(at=model._step + 1),
    "interrupt": lambda model: _FAIL.update(at=model._step + 1, error=KeyboardInterrupt),
    "propagation": lambda model: _fail_once(model, "propagation", 1),  # the cells moved, then it fails
    "boundaries": lambda model: _fail_once(model, "apply_boundaries", 2),  # after the operators
}


@pytest.mark.parametrize("injection", list(_INJECTIONS))
@pytest.mark.parametrize("family", list(_FAMILIES))
def test_a_failed_step_leaves_the_model_as_before_and_retries_give_the_same_run(family, injection):
    model, clean = _model(family), _model(family)
    model.step()
    before = copy.deepcopy(_snapshot(model))
    _INJECTIONS[injection](model)

    with pytest.raises((RuntimeError, KeyboardInterrupt), match="injected") as error:
        model.step()

    assert "step 2 was rolled back" in "".join(getattr(error.value, "__notes__", []))
    assert _snapshot(model) == before
    for _ in range(3):  # the retried step and two more, as if nothing had failed
        model.step()
    for _ in range(4):
        clean.step()
    assert _snapshot(model) == _snapshot(clean)


# ----------------------------------------------------------------------------------------------- a continued run

@pytest.mark.parametrize("entry", ["compiled", "timeevo", "runner"])
def test_compiled_family_growth_recording_and_continuation(entry):
    spec = ModelSpec(
        space=SpaceSpec(geometry="lin", dims=1),
        state=StateSpec(identity_based=True, nodes=np.array([[1, 0, 0, 0]], dtype=np.uint64)),
        time=TimeSpec(steps=4, seed=42),
        dynamics=InteractionPipelineSpec(operators=[{"name": "go_and_grow_mutations",
            "parameters": {"r_b": 1., "r_d": 0., "r_m": 1.}}], propagation=False),
        analysis=AnalysisSpec(observers=[FamilyPopulationRecorder(), NodeRecorder()]),
    )
    uninterrupted = build_model(spec)
    uninterrupted.run(False)
    model = build_model(replace(spec, time=replace(spec.time, steps=2)))
    for _ in range(2):
        if entry == "compiled":
            model.run(False)
        elif entry == "timeevo":
            model.lgca.timeevo(2, record=True, recordfampop=True, showprogress=False)
        else:
            SimulationRunner(model.lgca, timesteps=2,
                             observers=[FamilyPopulationRecorder(), NodeRecorder()], showprogress=False).run()
        populations = np.count_nonzero(model.lgca.nodes_t, axis=(1, 2))
        np.testing.assert_array_equal(model.lgca.fam_pop_t.sum(-1), populations)
        # Every birth creates a new family; no deaths: one living cell per family.
        assert np.all(model.lgca.fam_pop_t[:, 1:] <= 1)
        assert np.all(np.diff(populations) >= 0)
        labels = model.lgca.nodes[model.lgca.nonborder]
        living = labels[labels > 0]
        families = np.asarray(model.lgca.props["family"])[living]
        assert len(np.unique(families)) == len(living)
    assert model._step == 4
    assert model.lgca.maxfamily > 1
    assert model.lgca.enable_propagation is False
    np.testing.assert_array_equal(model.lgca.nodes, uninterrupted.lgca.nodes)
    assert model.lgca.props.keys() == uninterrupted.lgca.props.keys()
    for name, values in model.lgca.props.items():
        np.testing.assert_array_equal(np.asarray(values), np.asarray(uninterrupted.lgca.props[name]))
    assert model.lgca.rng.bit_generator.state == uninterrupted.lgca.rng.bit_generator.state
