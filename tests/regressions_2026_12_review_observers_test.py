"""Regressions found in the review of the bug hunt of December 2026: files of the observers and of ``biolgca``."""

import pytest

from lgca.model import (
    AnalysisSpec,
    ModelSpec,
    SpaceSpec,
    StateSpec,
    TimeSpec,
    build_model,
)
from lgca.pipeline import InteractionPipelineSpec
from lgca.plotting import PlotSnapshotObserver
from lgca.simulation import CSVSnapshotObserver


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
