"""Bugs in model specifications and their files, found in December 2026."""

import shutil
import sys

import numpy as np
import pytest

from lgca.cli import main
from lgca.model import (
    ModelSpec,
    SpaceSpec,
    StateSpec,
    TimeSpec,
    load_model_spec,
    save_model_spec,
)
from lgca.pipeline import InteractionPipelineSpec


def _spec(operators=({"name": "random_walk"},), dims=(6, 6), steps=1, **state):
    state = {"density": 1.0, "restchannels": 1, **state}
    return ModelSpec(space=SpaceSpec(geometry="square", dims=dims), state=StateSpec(**state),
                     time=TimeSpec(steps=steps, seed=1), dynamics=InteractionPipelineSpec(operators=operators))


def _large():
    return _spec(density=None, nodes=np.random.default_rng(1).random((12, 12, 5)) < 0.3)


@pytest.fixture
def without_yaml(monkeypatch):
    """Make ``import yaml`` fail, as in the base installation; returns a function that ends it."""
    monkeypatch.setitem(sys.modules, "yaml", None)
    return monkeypatch.undo


# ----------------------------------------------------------------------- array files


@pytest.mark.parametrize("sibling, file_format", [("model.json", None), ("model.yaml", None), ("model.yml", None),
                                                  ("model", "json"), ("model_v2.json", None)])
@pytest.mark.parametrize("existed", [False, True])
def test_saving_a_model_keeps_the_array_file_of_other_model_files(tmp_path, sibling, file_format, existed):
    if "y" in sibling:
        pytest.importorskip("yaml")
    target = tmp_path / ("model.yaml" if sibling == "model.json" else "model.json")
    if target.suffix == ".yaml":
        pytest.importorskip("yaml")
    if sibling == "model_v2.json":  # a copy of model.json, which refers to the arrays of model.json
        shutil.copy(save_model_spec(_large(), tmp_path / "model.json"), tmp_path / sibling)
    else:
        save_model_spec(_large(), tmp_path / sibling, file_format)
    if existed:
        save_model_spec(_large(), target)
    save_model_spec(_spec(), target)
    loaded = load_model_spec(tmp_path / sibling, file_format)
    np.testing.assert_array_equal(loaded.state.nodes, _large().state.nodes)


def test_an_array_file_that_no_model_file_needs_is_removed(tmp_path):
    save_model_spec(_large(), tmp_path / "model.json")
    save_model_spec(_large(), tmp_path / "other.json")
    (tmp_path / "metadata.json").write_text("{}")
    (tmp_path / "model.png").write_bytes(b"\x89PNG")
    save_model_spec(_spec(), tmp_path / "model.json")
    assert not (tmp_path / "model.arrays.npz").exists()
    assert (tmp_path / "other.arrays.npz").exists()


def test_an_array_file_is_kept_if_a_model_file_beside_it_cannot_be_read(tmp_path):
    pytest.importorskip("yaml")
    save_model_spec(_large(), tmp_path / "model.json")
    (tmp_path / "draft.yaml").write_text("nodes: {__ndarray_file__: model.arrays.npz")
    save_model_spec(_spec(), tmp_path / "model.json")
    assert (tmp_path / "model.arrays.npz").exists()


@pytest.mark.parametrize("example", ["random_walk", "chemotaxis"])  # without and with large arrays
def test_exporting_an_example_does_not_replace_the_arrays_of_another_model(tmp_path, capsys, example):
    pytest.importorskip("yaml")
    model = save_model_spec(_large(), tmp_path / "model.json")
    assert main(["examples", "export", example, str(tmp_path / "model.yaml")]) == 2
    assert "model.arrays.npz. Use --overwrite" in capsys.readouterr().err
    assert not (tmp_path / "model.yaml").exists()
    np.testing.assert_array_equal(load_model_spec(model).state.nodes, _large().state.nodes)
    assert main(["examples", "export", example, str(tmp_path / "model.yaml"), "--overwrite"]) == 0
