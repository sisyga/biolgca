"""Regressions of the December 2026 bug hunt: the ``biolgca`` command and :func:`lgca.study.sweep`."""

import importlib
import json
import os
import sys
import textwrap
import warnings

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
    PopulationRecorder,
    ScalarTimeSeriesRecorder,
    Schedule,
)
from lgca.study import final_population, sweep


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
    for number, spelling in enumerate(("True,False", "true,false")):
        output = tmp_path / f"sweep_{number}"  # not the spelling: Windows and macOS ignore the case of names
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


def _files(folder):
    return sorted(path.relative_to(folder).as_posix() for path in folder.rglob("*") if path.is_file())


def _archive(tmp_path):
    """A run directory with recordings, snapshots and a copied initial state, and files of the user."""
    nodes = np.zeros((30, 3), dtype=bool)
    nodes[:10] = True
    np.savez(tmp_path / "start.npz", nodes=nodes)
    first = _growth([PopulationRecorder(), CSVSnapshotObserver(output_dir="snapshots")], steps=3,
                    initializer={"name": "from_npz", "parameters": {"path": "start.npz"}})
    output = tmp_path / "run"
    assert main(["run", str(save_model_spec(first, tmp_path / "first.json")), "--output", str(output)]) == 0
    assert "resources/initial_state.npz" in _files(output) and "measurements.npz" in _files(output)
    (output / "notes.txt").write_text("keep", encoding="utf-8")
    (output / "snapshots" / "density_mine.csv").write_text("keep", encoding="utf-8")
    return output


def test_run_with_overwrite_leaves_nothing_of_the_earlier_run(tmp_path):
    output = _archive(tmp_path)
    second = save_model_spec(_growth(steps=1), tmp_path / "second.json")
    assert main(["run", str(second), "--output", str(output), "--overwrite"]) == 0
    assert _files(output) == ["metadata.json", "model.resolved.json", "notes.txt", "snapshots/density_mine.csv"]
    archive = json.loads((output / "metadata.json").read_text(encoding="utf-8"))["provenance"]["archive"]
    assert list(archive) == ["model.resolved.json"]


def test_run_with_overwrite_that_fails_at_a_step_leaves_no_results_of_the_earlier_model(tmp_path):
    output = _archive(tmp_path)
    broken = _growth(steps=7, operators=[{"name": "birth_death", "parameters": {"birth_rate": 1.5}}])
    assert main(["run", str(save_model_spec(broken, tmp_path / "broken.json")), "--output", str(output),
                 "--overwrite"]) == 2
    assert _files(output) == ["metadata.json", "model.resolved.json", "notes.txt", "snapshots/density_mine.csv"]
    assert "birth_rate" in json.loads((output / "metadata.json").read_text(encoding="utf-8"))["failed"]


def test_run_with_overwrite_of_a_model_that_cannot_be_built_keeps_the_earlier_run(tmp_path):
    output = _archive(tmp_path)
    before = _files(output)
    second = save_model_spec(_growth([OrderParameterRecorder()]), tmp_path / "second.json")
    assert main(["run", str(second), "--output", str(output), "--overwrite"]) == 2
    assert _files(output) == before


def test_run_with_overwrite_removes_no_files_outside_its_directory(tmp_path):
    output = _archive(tmp_path)
    metadata = json.loads((output / "metadata.json").read_text(encoding="utf-8"))
    metadata["output_paths"] += [str(tmp_path / "first.json"), str(output / ".." / "start.npz"), 3]
    (output / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    second = save_model_spec(_growth(steps=1), tmp_path / "second.json")
    assert main(["run", str(second), "--output", str(output), "--overwrite"]) == 0
    assert (tmp_path / "first.json").is_file() and (tmp_path / "start.npz").is_file()


def test_an_archived_model_runs_again_in_its_own_directory(tmp_path):
    output = _archive(tmp_path)
    nodes = np.zeros((30, 3), dtype=bool)
    nodes[::2] = True
    inline = _growth([PopulationRecorder()], steps=2, nodes=nodes)
    model = save_model_spec(inline, output / "model.resolved.json", max_inline_array=10)
    assert (output / "model.resolved.arrays.npz").is_file()
    with pytest.warns(UserWarning, match="changed after the run"):  # model.resolved.json is not the run's
        assert main(["run", str(model), "--output", str(output), "--overwrite"]) == 0
    for _ in range(2):  # again, from what the run archived
        assert main(["run", str(model), "--output", str(output), "--overwrite"]) == 0
        with np.load(output / "measurements.npz") as data:
            assert data["n_t"][0] == 45


@pytest.mark.parametrize("broken", [False, True])
def test_sweep_with_overwrite_leaves_no_inputs_of_the_earlier_sweep(broken, tmp_path):
    for cells, name in enumerate(("a.npz", "b.npz"), start=1):
        nodes = np.zeros((30, 3), dtype=bool)
        nodes.flat[:cells] = True
        np.savez(tmp_path / name, nodes=nodes)
    initial = _growth(initializer={"name": "from_npz", "parameters": {"path": "a.npz"}})
    first, output = save_model_spec(initial, tmp_path / "first.json"), tmp_path / "sweep"
    assert main(["sweep", str(first), "--vary", "state.initializer.parameters.path=a.npz,b.npz",
                 "--output", str(output)]) == 0
    before = _files(output)
    assert {"resources/initial_state_1.npz", "resources/initial_state_2.npz"} < set(before)
    (output / "resources" / "initial_state_mine.npz").write_bytes(b"keep")
    second = save_model_spec(_growth(steps=1), tmp_path / "second.json")
    assert main(["sweep", str(second), "--vary", f"birth_rate={1.5 if broken else 0.2}", "--output", str(output),
                 "--overwrite"]) == (2 if broken else 0)
    if broken:  # a sweep that fails writes nothing, and the earlier one stays as it was
        assert _files(output) == sorted([*before, "resources/initial_state_mine.npz"])
    else:
        assert _files(output) == ["resources/initial_state_mine.npz", "sweep.json", "table.csv"]


def _keep_files(spec, folder, *options):
    model = save_model_spec(spec, folder / "model.json")
    output = folder / "sweep"
    return main(["sweep", str(model), "--keep-files", "--output", str(output), *options]), output


@pytest.mark.parametrize("observers", [
    [ScalarTimeSeriesRecorder(), ScalarTimeSeriesRecorder(schedule=Schedule(every=5))],
    [CSVSnapshotObserver(filename="density.csv")],
])
def test_a_sweep_that_keeps_files_refuses_files_that_overwrite_each_other(observers, tmp_path, capsys):
    code, output = _keep_files(_growth(observers), tmp_path, "--vary", "birth_rate=0.1,0.2")
    assert code == 2 and "Output collision" in capsys.readouterr().err
    assert not output.exists()


@pytest.mark.parametrize("path", ["steps", "time.steps"])
@pytest.mark.parametrize("values, collides", [("5,10", True), ("10,5", True), ("3,5", False), ("5,1e1", True)])
def test_the_files_of_the_longest_run_of_a_sweep_are_checked(path, values, collides, tmp_path, capsys):
    spec = _growth([CSVSnapshotObserver(filename="density.csv", schedule=Schedule(steps=[0, 8]))], steps=9)
    code, output = _keep_files(spec, tmp_path, "--vary", f"{path}={values}")
    assert code == (2 if collides else 0), capsys.readouterr().err
    assert output.exists() != collides


def test_kept_files_may_have_the_names_of_the_files_of_a_run(tmp_path):
    """They lie in the folder of their run, where the command writes nothing else."""
    code, output = _keep_files(_growth([ScalarTimeSeriesRecorder(output_path="measurements.npz")]), tmp_path)
    assert code == 0
    assert _files(output) == ["seed=1/measurements.npz", "sweep.json", "table.csv"]


@pytest.fixture
def no_runs(monkeypatch):
    """Fails the test if the sweep starts."""
    def forbidden(*args, **kwargs):
        raise AssertionError("the output directory must be checked before the runs")

    monkeypatch.setattr("lgca.study._execute", forbidden)


def _one_line_error(code, capsys):
    err = capsys.readouterr().err
    return code == 2 and err.startswith("error: ") and "Traceback" not in err


@pytest.mark.parametrize("output, options", [
    ("a_file", []), ("a_file", ["--overwrite"]), ("a_file/sweep", []), ("a_file/sweep", ["--overwrite"])])
def test_a_sweep_checks_its_output_directory_before_the_runs(output, options, tmp_path, no_runs, capsys):
    (tmp_path / "a_file").write_text("keep", encoding="utf-8")
    model = save_model_spec(_growth(), tmp_path / "model.json")
    assert _one_line_error(main(["sweep", str(model), "--output", str(tmp_path / output), *options]), capsys)
    assert _one_line_error(main(["run", str(model), "--output", str(tmp_path / output), *options]), capsys)
    assert (tmp_path / "a_file").read_text(encoding="utf-8") == "keep"


@pytest.mark.skipif(os.name == "nt" or not hasattr(os, "geteuid") or os.geteuid() == 0,
                    reason="needs a directory that this user cannot write into")
@pytest.mark.parametrize("output, options", [("read_only/new", []), ("read_only", ["--overwrite"])])
def test_a_sweep_that_may_not_write_its_output_stops_before_the_runs(output, options, tmp_path, no_runs, capsys):
    model = save_model_spec(_growth(), tmp_path / "model.json")
    (tmp_path / "read_only").mkdir()
    (tmp_path / "read_only").chmod(0o500)
    try:
        code = main(["sweep", str(model), "--output", str(tmp_path / output), *options])
        assert _one_line_error(code, capsys)
        code = main(["examples", "export", "random_walk", str(tmp_path / "read_only" / "model.json")])
        assert _one_line_error(code, capsys)
    finally:
        (tmp_path / "read_only").chmod(0o700)


@pytest.mark.parametrize("existing", [False, True])
def test_a_sweep_that_fails_removes_only_the_directories_it_made(existing, tmp_path):
    model = save_model_spec(_growth(), tmp_path / "model.json")
    output = tmp_path / "results" / "sweep"
    if existing:
        output.mkdir(parents=True)
    arguments = ["sweep", str(model), "--vary", "birth_rate=1.5", "--output", str(output)]
    assert main([*arguments, "--overwrite"] if existing else arguments) == 2
    assert output.exists() == existing == (tmp_path / "results").exists()


def test_a_sweep_that_fails_keeps_the_files_of_its_finished_runs(tmp_path):
    code, output = _keep_files(_growth([ScalarTimeSeriesRecorder()]), tmp_path, "--vary", "birth_rate=0.1,1.5")
    assert code == 2
    assert "birth_rate=0.1_seed=1/time_series.csv" in _files(output)


def _empty_start(tmp_path):
    """A model whose from_npz initializer names no file, and two files with 1 and 2 cells."""
    for cells, name in enumerate(("a.npz", "b.npz"), start=1):
        nodes = np.zeros((30, 3), dtype=bool)
        nodes.flat[:cells] = True
        np.savez(tmp_path / name, nodes=nodes)
    spec = _growth(steps=0, initializer={"name": "from_npz", "parameters": {}})
    return save_model_spec(spec, tmp_path / "model.json")


def test_a_missing_path_of_the_initial_state_is_named(tmp_path, capsys):
    model = _empty_start(tmp_path)
    for arguments in (["validate", str(model)], ["run", str(model), "--output", str(tmp_path / "run")],
                      ["sweep", str(model), "--output", str(tmp_path / "sweep")]):
        assert main(arguments) == 2
        assert "from_npz path is required" in capsys.readouterr().err


def test_a_sweep_may_give_the_path_of_every_run(tmp_path):
    output = tmp_path / "sweep"
    assert main(["sweep", str(_empty_start(tmp_path)), "--vary",
                 "state.initializer.parameters.path=a.npz,b.npz", "--output", str(output)]) == 0
    table = pd.read_csv(output / "table.csv")
    assert table.path.tolist() == ["a.npz", "b.npz"] and table.population.tolist() == [1, 2]
    description = json.loads((output / "sweep.json").read_text(encoding="utf-8"))
    assert description["resources"] == {"resources/initial_state_1.npz": "a.npz",
                                        "resources/initial_state_2.npz": "b.npz"}


def _damaged(data, damage):
    if damage == "cut":
        return data[:200]
    if damage == "empty":
        return b""
    if damage == "text":
        return b"not an archive"
    position = data.index(b"\x93NUMPY") + 200  # in the values of the array: its checksum is wrong
    return data[:position] + bytes(255 - byte for byte in data[position:position + 8]) + data[position + 8:]


@pytest.mark.parametrize("damage", ["cut", "empty", "text", "bytes"])
def test_a_damaged_npz_file_is_named_in_one_line(damage, tmp_path, capsys):
    nodes = np.zeros((30, 3), dtype=bool)
    nodes[::2] = True
    np.savez(tmp_path / "start.npz", nodes=nodes)
    (tmp_path / "start.npz").write_bytes(_damaged((tmp_path / "start.npz").read_bytes(), damage))
    read = save_model_spec(_growth(initializer={"name": "from_npz", "parameters": {"path": "start.npz"}}),
                           tmp_path / "read.json")
    inline = save_model_spec(_growth(nodes=nodes), tmp_path / "inline.json", max_inline_array=10)
    with np.load(tmp_path / "inline.arrays.npz") as data:
        np.savez(tmp_path / "inline.arrays.npz", **dict(data))  # not compressed, as above
    (tmp_path / "inline.arrays.npz").write_bytes(_damaged((tmp_path / "inline.arrays.npz").read_bytes(), damage))
    for model, name in ((read, "start.npz"), (inline, "inline.arrays.npz")):
        assert _one_line_error(main(["validate", str(model)]), capsys)
        main(["validate", str(model)])
        err = capsys.readouterr().err
        assert name in err and len(err.splitlines()) == 1


@pytest.fixture
def plugin(tmp_path, monkeypatch):
    """Writes a module that worker processes can import, with rules or measures of the user."""
    names = []

    def write(name, source):
        (tmp_path / f"{name}.py").write_text(textwrap.dedent(source), encoding="utf-8")
        names.append(name)
        return name

    monkeypatch.syspath_prepend(str(tmp_path))
    yield write
    for name in names:
        sys.modules.pop(name, None)


@pytest.mark.parametrize("n_jobs", [1, pytest.param(2, marks=pytest.mark.needs_processes)])
def test_an_error_in_the_users_rule_shows_its_traceback_from_a_worker_too(n_jobs, tmp_path, plugin, capsys):
    plugin("sweep_mistake", '''
        from lgca import interaction

        @interaction(kind="birth_death", families="classical", name="sweep_mistake.rule")
        def rule(state, level=1, rate=0.1):
            if level > 2:
                {}["a mistake in my rule"]
            state.remove_cells(rate)
    ''')
    model = save_model_spec(_growth(), tmp_path / "model.json")
    data = json.loads(model.read_text(encoding="utf-8"))
    data["model"]["dynamics"]["operators"] = [{"name": "sweep_mistake.rule"}]
    model.write_text(json.dumps(data), encoding="utf-8")
    arguments = ["sweep", str(model), "--plugins", "sweep_mistake", "--n-jobs", str(n_jobs), "--output",
                 str(tmp_path / "sweep")]
    assert main([*arguments, "--vary", "level=1,3"]) == 2
    err = capsys.readouterr().err
    assert "level=3, seed=1 failed" in err and "Traceback" in err
    assert "sweep_mistake.py" in err and '{}["a mistake in my rule"]' in err
    # what lgca finds wrong stays one line
    assert main([*arguments, "--vary", "rate=0.1,3.0"]) == 2
    err = capsys.readouterr().err
    assert err.startswith("error: the run with rate=3.0, seed=1 failed") and "Traceback" not in err


@pytest.mark.parametrize("long", [False, True])
@pytest.mark.parametrize("rates", [[0.1, 1.5], [1.5, 0.1], [0.1], [1.5]])
def test_tables_with_recorded_errors_have_all_columns_and_none_for_good_runs(rates, long):
    measure = {"population": "population"} if long else {"population": final_population}
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".* runs failed")
        table = sweep(_growth(steps=2), grid={"birth_rate": rates}, measure=measure, errors="record", long=long,
                      showprogress=False)
    assert table.columns.tolist() == ["birth_rate", "seed", "error", *(["step"] if long else []), "population"]
    good = table.birth_rate == 0.1
    assert good.any() == (0.1 in rates)
    assert all(error is None for error in table.error[good])
    assert all("birth_rate must be prob" in error for error in table.error[~good])
    assert table.population.isna().tolist() == (~good).tolist()


@pytest.mark.parametrize("errors, runs", [("raise", 1), ("record", 3)])
def test_a_measure_that_does_not_fit_a_long_table_fails_with_its_run(errors, runs):
    measured = []

    def profile(result):
        measured.append(result)
        return np.zeros(3)

    def table():
        return sweep(_growth(steps=1), seeds=[1, 2, 3], measure={"profile": profile}, long=True, errors=errors,
                     showprogress=False)

    if errors == "raise":
        with pytest.raises(RuntimeError, match="seed=1 failed: ValueError: measure 'profile' gave an array"):
            table()
    else:
        with pytest.warns(UserWarning, match="3 of 3 runs failed"):
            assert table().error.str.contains("measure 'profile' gave an array").all()
    assert len(measured) == runs


@pytest.mark.needs_processes
@pytest.mark.parametrize("rates, errors", [([0.1, 0.2, 0.3, 0.9], "record"), ([0.9, 0.95], "record"),
                                           ([0.1, 0.9], "raise")])
def test_a_worker_that_was_killed_is_not_only_a_missing_main_guard(rates, errors, plugin):
    module = importlib.import_module(plugin("sweep_killed_worker", '''
        import os

        def measure(result):
            if result.spec.dynamics.operators[0]["parameters"]["birth_rate"] > 0.5:
                os._exit(1)  # as if the system had killed the process
            return 7
    '''))

    def table():
        return sweep(_growth(steps=1), grid={"birth_rate": rates}, measure={"value": module.measure}, n_jobs=2,
                     errors=errors, showprogress=False)

    if errors == "raise" or min(rates) > 0.5:  # no run finished: perhaps the main guard is missing
        with pytest.raises(RuntimeError, match="memory ran out .use a smaller n_jobs.*__main__"):
            table()
        return
    with pytest.warns(UserWarning, match="of 4 runs failed"):
        result = table()
    finished = result.error.isna()
    assert finished.any() and not finished.iloc[-1]  # the last run ends its worker; others had finished before
    assert (result.value[finished] == 7).all()
    assert result.error[~finished].str.contains("memory ran out").all()
