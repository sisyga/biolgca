"""Regressions found in the review of the bug hunt of December 2026: files of the observers and of ``biolgca``."""

import json
import shutil

import numpy as np
import pytest

from lgca import interaction
from lgca.cli import main
from lgca.model import (
    AnalysisSpec,
    ModelSpec,
    SpaceSpec,
    StateSpec,
    TimeSpec,
    build_model,
    save_model_spec,
)
from lgca.pipeline import InteractionPipelineSpec
from lgca.plotting import PlotSnapshotObserver
from lgca.simulation import (
    CSVSnapshotObserver,
    PopulationRecorder,
    ScalarTimeSeriesRecorder,
    Schedule,
)


def _spec(observers=(), steps=2, operators=("random_walk",), **state):
    if not {"density", "initializer"} & set(state):
        state["density"] = 0.3
    return ModelSpec(space=SpaceSpec(geometry="square", dims=(4, 4)), state=StateSpec(**state),
                     time=TimeSpec(steps=steps, seed=1),
                     dynamics=InteractionPipelineSpec(operators=[{"name": name} for name in operators]),
                     analysis=AnalysisSpec(observers=list(observers)))


def _needs_file_permissions(path):
    """Skip where a write-protected file can be written (root, Pyodide)."""
    path.chmod(0o444)
    try:
        path.open("a").close()
    except PermissionError:
        return
    pytest.skip("this user can write write-protected files")


# ------------------------------------------------------------------------------- snapshots of observers

@pytest.mark.parametrize("observer, suffix", [(CSVSnapshotObserver, "csv"), (PlotSnapshotObserver, "png")])
def test_a_snapshot_that_cannot_be_opened_stays_as_it_was(observer, suffix, tmp_path):
    """The failed run deleted the write-protected file of an earlier run."""
    kept = tmp_path / f"density_00002.{suffix}"
    kept.write_bytes(b"an earlier result")
    _needs_file_permissions(kept)
    snapshots = observer(output_dir=tmp_path)
    with pytest.raises(PermissionError):
        build_model(_spec([snapshots], steps=3)).run(showprogress=False)
    assert kept.read_bytes() == b"an earlier result"
    assert [path.name for path in snapshots.paths] == [f"density_0000{step}.{suffix}" for step in (0, 1)]
    assert all(path.is_file() for path in snapshots.paths)
    assert len(list(tmp_path.iterdir())) == 3


def test_a_plot_in_an_unknown_format_leaves_the_file_of_that_name(tmp_path):
    kept = tmp_path / "density.thesis"
    kept.write_bytes(b"mine")
    snapshots = PlotSnapshotObserver(output_dir=tmp_path, filename="density.thesis")
    with pytest.raises(ValueError, match="thesis"):
        build_model(_spec([snapshots])).run(showprogress=False)
    assert kept.read_bytes() == b"mine" and snapshots.paths == []


@pytest.mark.parametrize("observer, writer", [
    (CSVSnapshotObserver, "lgca.simulation._write_array_csv"), (PlotSnapshotObserver, "lgca.plotting._save_figure")])
def test_a_snapshot_written_in_part_is_deleted(observer, writer, tmp_path, monkeypatch):
    def half(*arguments):
        path, = (argument for argument in arguments if hasattr(argument, "write_bytes"))
        path.write_bytes(b"half")
        if "00001" in path.name:
            raise OSError("no space left on device")

    monkeypatch.setattr(writer, half)
    snapshots = observer(output_dir=tmp_path)
    with pytest.raises(OSError, match="no space left"):
        build_model(_spec([snapshots])).run(showprogress=False)
    assert [path.name for path in tmp_path.iterdir()] == [path.name for path in snapshots.paths]
    assert len(snapshots.paths) == 1


# ------------------------------------------------------------------------------- --overwrite

def _files(folder):
    return sorted(path.relative_to(folder).as_posix() for path in folder.rglob("*") if path.is_file())


def _nodes(path, cells):
    """An initial state with this number of cells."""
    nodes = np.zeros((4, 4, 4), dtype=bool)
    nodes.flat[:cells] = True
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, nodes=nodes)
    return path


def _from_npz(path, *observers, **options):
    return _spec(observers, initializer={"name": "from_npz", "parameters": {"path": path}}, **options)


def _command(command, spec, output, *options):
    """The exit code of ``biolgca run`` or ``sweep`` with a model that is saved beside the output directory."""
    model = save_model_spec(spec, output.parent / "models" / "model.json")
    return main([command, str(model), "--output", str(output), *options])


@pytest.fixture
def models(tmp_path):
    (tmp_path / "models").mkdir()
    return tmp_path / "models"


def test_overwrite_keeps_files_with_reserved_names_that_no_run_wrote(tmp_path):
    """A project folder in which nothing ran before lost its input and its data."""
    project = tmp_path / "project"
    _nodes(project / "resources" / "initial_state.npz", 5)
    (project / "measurements.npz").write_bytes(b"my data")
    save_model_spec(_from_npz("resources/initial_state.npz"), project / "a.json")
    save_model_spec(_spec(), project / "b.json")
    before = _files(project)
    for _ in range(2):  # also when the run's own metadata.json is there
        assert main(["run", str(project / "b.json"), "--output", str(project), "--overwrite"]) == 0
        assert _files(project) == sorted([*before, "metadata.json", "model.resolved.json"])
        assert (project / "measurements.npz").read_bytes() == b"my data"
        metadata = json.loads((project / "metadata.json").read_text(encoding="utf-8"))
        assert list(metadata["provenance"]["archive"]) == list(metadata["written_files"]) == ["model.resolved.json"]
    assert main(["validate", str(project / "a.json")]) == 0


@pytest.mark.parametrize("command, record, key", [
    ("run", "metadata.json", "output_paths"), ("run", "metadata.json", "written_files"),
    ("sweep", "sweep.json", "resources"), ("sweep", "sweep.json", "written_files")])
@pytest.mark.parametrize("value", [["thesis.txt"], {"thesis.txt": "0" * 64}, {"thesis.txt": None}, "thesis.txt", 3])
def test_overwrite_does_not_trust_the_files_of_other_programs(command, record, key, value, models, tmp_path):
    output = tmp_path / "out"
    output.mkdir()
    for name in ("thesis.txt", "t"):
        (output / name).write_text("mine", encoding="utf-8")
    (output / record).write_text(json.dumps({key: value}), encoding="utf-8")
    assert _command(command, _spec(), output, "--overwrite") == 0
    assert {"thesis.txt", "t"} < set(_files(output))


def test_overwrite_keeps_a_result_that_changed_after_the_run(models, tmp_path):
    output = tmp_path / "out"
    assert _command("run", _spec([PopulationRecorder(), CSVSnapshotObserver()]), output) == 0
    (output / "density_00001.csv").write_text("my notes", encoding="utf-8")
    assert _command("run", _spec(), output, "--overwrite") == 0
    assert _files(output) == ["density_00001.csv", "metadata.json", "model.resolved.json"]


def test_overwrite_keeps_the_files_of_a_run_in_a_subdirectory(models, tmp_path):
    """The metadata.json of a run was copied to the folder above it."""
    output = tmp_path / "out"
    output.mkdir()
    assert main(["run", str(save_model_spec(_spec([ScalarTimeSeriesRecorder()]), models / "x.json")),
                 "--output", str(output / "x")]) == 0
    before = _files(output)
    shutil.copy(output / "x" / "metadata.json", output)
    assert _command("run", _spec(), output, "--overwrite") == 0
    assert _files(output) == sorted([*before, "metadata.json", "model.resolved.json"])


@pytest.mark.parametrize("first, second", [("run", "sweep"), ("sweep", "run")])
def test_overwrite_keeps_an_input_that_the_other_command_archived_too(first, second, models, tmp_path):
    output = tmp_path / "out"
    _nodes(models / "a.npz", 3)
    assert _command(first, _from_npz("a.npz"), output) == 0
    assert _command(second, _from_npz("a.npz"), output, "--overwrite") == 0
    assert _command(second, _spec(), output, "--overwrite") == 0
    assert "resources/initial_state.npz" in _files(output)  # the archive of the first command still needs it
    assert _command(first, _spec(), output, "--overwrite") == 0
    assert "resources/initial_state.npz" not in _files(output)


@pytest.fixture
def breaks_at():
    @interaction(kind="field", families=("classical",), name="review.breaks_at")
    def rule(state, at=1):
        if state.step == at:
            raise KeyboardInterrupt if at == 3 else ValueError("broken")


@pytest.mark.parametrize("at", [1, 2, 3])
def test_overwrite_removes_the_files_of_a_run_that_failed(breaks_at, at, models, tmp_path):
    """Its snapshots stayed among those of the next model."""
    output = tmp_path / "out"
    _nodes(models / "a.npz", 9)
    failing = _from_npz("a.npz", CSVSnapshotObserver(output_dir="snapshots"), ScalarTimeSeriesRecorder(), steps=5,
                        operators=("random_walk", "review.breaks_at"))
    failing.dynamics.operators[1]["parameters"] = {"at": at}
    if at == 3:
        with pytest.raises(KeyboardInterrupt):
            _command("run", failing, output)
    else:
        assert _command("run", failing, output) == 2
    snapshots = [f"snapshots/density_0000{step}.csv" for step in range(at)]
    archive = ["model.resolved.json", "resources/initial_state.npz"]
    assert _files(output) == sorted(["metadata.json", "time_series.csv", *archive, *snapshots])
    metadata = json.loads((output / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["failed"] == ("KeyboardInterrupt()" if at == 3 else "ValueError('broken')")
    assert metadata["runtime"]["failed_step"] == at
    assert sorted(metadata["written_files"]) == sorted(["time_series.csv", *archive, *snapshots])
    assert sorted(metadata["provenance"]["archive"]) == archive

    later = _spec([CSVSnapshotObserver(output_dir="snapshots", schedule=Schedule(every=5))], steps=5)
    assert _command("run", later, output, "--overwrite") == 0
    assert _files(output) == ["metadata.json", "model.resolved.json", "snapshots/density_00000.csv",
                              "snapshots/density_00005.csv"]
    assert "failed" not in json.loads((output / "metadata.json").read_text(encoding="utf-8"))


def test_a_failed_run_does_not_claim_a_file_that_it_did_not_write(models, tmp_path, monkeypatch):
    """The time series is written at the end: a file of this name was there, and the run never reached it."""
    def broken(*arguments):
        raise ValueError("broken")

    output = tmp_path / "out"
    output.mkdir()
    (output / "time_series.csv").write_text("mine", encoding="utf-8")
    with monkeypatch.context() as patch:
        patch.setattr("lgca.simulation._write_array_csv", broken)
        assert _command("run", _spec([CSVSnapshotObserver(), ScalarTimeSeriesRecorder()]), output, "--overwrite") == 2
    assert "time_series.csv" not in json.loads((output / "metadata.json").read_text(encoding="utf-8"))["written_files"]
    assert _command("run", _spec(), output, "--overwrite") == 0
    assert (output / "time_series.csv").read_text(encoding="utf-8") == "mine"


def test_overwrite_removes_the_files_of_a_run_whose_recordings_could_not_be_saved(models, tmp_path, monkeypatch):
    def full(path, **arrays):
        path.write_bytes(b"half")
        raise OSError("no space left on device")

    output = tmp_path / "out"
    with monkeypatch.context() as patch:
        patch.setattr(np, "savez_compressed", full)
        assert _command("run", _spec([PopulationRecorder(), CSVSnapshotObserver()]), output) == 2
    assert {"measurements.npz", "density_00002.csv"} < set(_files(output))
    assert _command("run", _spec(), output, "--overwrite") == 0
    assert _files(output) == ["metadata.json", "model.resolved.json"]


@pytest.mark.parametrize("move", [shutil.copytree, shutil.move])
def test_overwrite_cleans_a_run_directory_that_was_moved(move, models, tmp_path):
    first = tmp_path / "first"
    assert _command("run", _spec([CSVSnapshotObserver(), ScalarTimeSeriesRecorder()]), first) == 0
    before, output = _files(first), tmp_path / "out"
    move(first, output)
    assert _command("run", _spec(), output, "--overwrite") == 0
    assert _files(output) == ["metadata.json", "model.resolved.json"]
    assert _files(first) == (before if move is shutil.copytree else [])


def _link(link, target, hard=False):
    link.parent.mkdir(parents=True, exist_ok=True)
    try:
        if hard:
            link.hardlink_to(target)
        else:
            link.symlink_to(target, target_is_directory=target.is_dir())
    except (OSError, NotImplementedError):
        pytest.skip("this system or user cannot make such links")


@pytest.mark.parametrize("hard", [False, True])
@pytest.mark.parametrize("command, names", [
    ("run", ["model.resolved.json", "metadata.json", "measurements.npz", "resources/initial_state.npz"]),
    ("sweep", ["table.csv", "sweep.json", "resources/initial_state.npz"])])
def test_overwrite_does_not_write_through_links_to_files(command, names, hard, models, tmp_path):
    output = tmp_path / "out"
    _nodes(models / "a.npz", 3)
    for number, name in enumerate(names):
        mine = tmp_path / "mine" / str(number)
        mine.parent.mkdir(exist_ok=True)
        mine.write_text("mine", encoding="utf-8")
        _link(output / name, mine, hard)
    assert _command(command, _from_npz("a.npz", PopulationRecorder()), output, "--overwrite") == 0
    assert {path.read_text(encoding="utf-8") for path in (tmp_path / "mine").iterdir()} == {"mine"}
    assert _files(output) == sorted(names) and not any((output / name).is_symlink() for name in names)


def test_overwrite_does_not_write_results_through_hard_links(models, tmp_path):
    """A backup made with ``cp -al`` of a directory whose metadata.json does not list the files, as before."""
    output, observers = tmp_path / "out", [CSVSnapshotObserver(), ScalarTimeSeriesRecorder()]
    assert _command("run", _spec(observers), output) == 0
    metadata = json.loads((output / "metadata.json").read_text(encoding="utf-8"))
    del metadata["written_files"]
    (output / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    names = [name for name in _files(output) if name.endswith(".csv")]
    for name in names:
        (output / name).write_text("mine", encoding="utf-8")
        _link(tmp_path / "backup" / name, output / name, hard=True)
    assert _command("run", _spec(observers), output, "--overwrite") == 0
    assert len(names) > 1 and _files(tmp_path / "backup") == names
    for name in names:
        assert (tmp_path / "backup" / name).read_text(encoding="utf-8") == "mine"
        assert (output / name).read_text(encoding="utf-8") != "mine"


@pytest.mark.parametrize("command", ["run", "sweep"])
def test_a_resources_folder_that_leads_out_of_the_output_directory_is_refused(command, models, tmp_path, capsys):
    output = tmp_path / "out"
    _nodes(models / "a.npz", 3)
    mine = _nodes(tmp_path / "inputs" / "initial_state.npz", 64)
    _link(output / "resources", mine.parent)
    assert _command(command, _from_npz("a.npz"), output, "--overwrite") == 2
    assert "resources is a link to" in capsys.readouterr().err
    assert _files(tmp_path / "inputs") == ["initial_state.npz"] and np.load(mine)["nodes"].sum() == 64
    assert [path.name for path in output.iterdir()] == ["resources"]
    assert _command(command, _spec(), output, "--overwrite") == 0  # copies nothing
