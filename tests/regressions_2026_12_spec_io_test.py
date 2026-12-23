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
    model_spec_from_json,
    model_spec_from_yaml,
    model_spec_to_dict,
    model_spec_to_yaml,
    run_model,
    save_model_spec,
)
from lgca.pipeline import InteractionPipelineSpec


def _spec(operators=({"name": "random_walk"},), dims=(6, 6), steps=1, **state):
    state = {"density": 1.0, "restchannels": 1, **state}
    return ModelSpec(space=SpaceSpec(geometry="square", dims=dims), state=StateSpec(**state),
                     time=TimeSpec(steps=steps, seed=1), dynamics=InteractionPipelineSpec(operators=operators))


def _large():
    return _spec(density=None, nodes=np.random.default_rng(1).random((12, 12, 5)) < 0.3)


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


# ----------------------------------------------------------------------- numbers in YAML


@pytest.mark.parametrize("written_without", [False, True])
@pytest.mark.parametrize("read_without", [False, True])
def test_numbers_and_text_in_yaml_files_come_back(tmp_path, monkeypatch, written_without, read_without):
    pytest.importorskip("yaml")
    values = {"small": 1e-05, "large": 1e+20, "minus": -2.5e-7, "infinite": np.inf, "text": "1e5",
              "signed text": "-1.5E+3", "word": "Infinity", "whole": 3}
    spec = _spec([{"name": "birth_death", "parameters": {"birth_rate": 0.25, "death_rate": 1e-05}}],
                 parameters=values)
    with monkeypatch.context() as patch:
        if written_without:
            patch.setitem(sys.modules, "yaml", None)
        path = save_model_spec(spec, tmp_path / "model.yaml")
    if read_without:
        if not written_without:
            pytest.skip("reading YAML needs PyYAML")
        monkeypatch.setitem(sys.modules, "yaml", None)
    loaded = load_model_spec(path)
    assert loaded.state.parameters == values
    assert loaded.dynamics.operators[0]["parameters"] == {"birth_rate": 0.25, "death_rate": 1e-05}
    assert model_spec_to_dict(loaded) == model_spec_to_dict(spec)


@pytest.mark.parametrize("written, value", [
    ("1e-3", 1e-3), ("1e2", 100.0), ("1E+2", 100.0), ("1.0e3", 1000.0), ("1.e3", 1000.0), (".5e1", 5.0),
    ("+1e1", 10.0), ("-1e1", -10.0), ("1.0e-3", 1e-3), ("12", 12), ("'1e2'", "1e2"), ("1e", "1e"), ("e5", "e5"),
    ("1e5x", "1e5x"), ("v1e5", "v1e5")])
def test_exponents_in_handwritten_yaml_are_numbers(written, value):
    yaml = pytest.importorskip("yaml")
    loaded = model_spec_from_yaml(f"model:\n  state:\n    parameters: {{x: {written}}}\n")
    assert loaded.state.parameters == {"x": value} and type(loaded.state.parameters["x"]) is type(value)
    assert yaml.safe_load("1e-3") == "1e-3"  # the loader of the package, not PyYAML, has changed


def test_a_model_with_exponents_written_by_hand_runs():
    pytest.importorskip("yaml")
    spec = model_spec_from_yaml("""
model:
  space: {geometry: square, dims: [8, 8]}
  state: {density: 1e0, restchannels: 1, capacity: 1e1}
  time: {steps: 2e0, seed: 1}
  dynamics:
    operators:
      - {name: birth_death, parameters: {birth_rate: 1e-1, death_rate: 1e-3}}
""")
    result = run_model(spec, showprogress=False)
    assert result.metadata["steps"] == 2


# ----------------------------------------------------------------------- broken files


@pytest.mark.parametrize("name, text, message", [
    ("capacity.json", '{"model": {"state": {"capacity": "many"}}}', "model.state.capacity must be an integer, got 'many'"),
    ("rest.json", '{"model": {"state": {"restchannels": [1]}}}',
     "model.state.restchannels must be an integer, got [1]"),
    ("species.json", '{"model": {"state": {"n_species": true}}}', "model.state.n_species must be an integer, got True"),
    ("text.json", '{"model": {"time": {"steps": "10"}}}', "model.time.steps must be an integer, got '10'"),
    ("inf.json", '{"model": {"time": {"steps": Infinity}}}', "model.time.steps must be an integer, got inf"),
    ("nan.yaml", "model: {time: {timing_trace: .nan}}", "model.time.timing_trace must be an integer, got nan"),
    ("keys.yaml", "model: {time: {1: 2, stps: 3}}", "unknown configuration key model.time.1"),
    ("brace.yaml", "model: {time: {steps: 1}", "not valid YAML: expected ',' or '}', but got '<stream end>', line 1"),
    ("tab.yaml", "model:\n\ttime: 1", "not valid YAML: found character '\\t' that cannot start any token, line 2"),
    ("control.yaml", "model: \x07", "not valid YAML: unacceptable character"),
])
def test_a_broken_model_file_is_reported_in_one_line_that_names_the_problem(tmp_path, capsys, name, text, message):
    if name.endswith(".yaml"):
        pytest.importorskip("yaml")
    path = tmp_path / name
    path.write_text(text)
    assert main(["validate", str(path)]) == 2
    error = capsys.readouterr().err
    assert message in error and len(error.splitlines()) == 1


def test_whole_floats_stay_valid_in_model_files():
    spec = model_spec_from_json('{"model": {"state": {"capacity": 8.0}, "time": {"steps": 2.0}}}')
    assert (spec.state.capacity, spec.time.steps) == (8, 2)
