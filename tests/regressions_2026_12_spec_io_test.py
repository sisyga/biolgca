"""Bugs in model specifications and their files, found in December 2026."""

import shutil
import sys
import warnings
from dataclasses import replace
from pathlib import PureWindowsPath

import numpy as np
import pytest

import lgca
from lgca.cli import main
from lgca.fields import PDESpec
from lgca.model import (
    AnalysisSpec,
    Description,
    ModelSpec,
    SpaceSpec,
    StateSpec,
    TimeSpec,
    build_model,
    describe_model_graph,
    load_model_spec,
    load_model_spec_schema,
    model_spec_from_dict,
    model_spec_from_json,
    model_spec_from_yaml,
    model_spec_to_dict,
    run_model,
    save_model_spec,
)
from lgca.pipeline import (
    InteractionPipelineSpec,
    ReorientationSpec,
    ReorientationTermSpec,
)
from lgca.plugins import create_plugin, describe_plugin
from lgca.simulation import CSVSnapshotObserver, FieldRecorder, ScalarTimeSeriesRecorder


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


# ----------------------------------------------------------------------- values a model accepts can be saved

FORMATS = [".json", ".yaml"]


class _Table:
    """Stands for a DataFrame or Series: not an array, but ``np.asarray`` reads it."""

    def __init__(self, values):
        self.values = np.asarray(values)

    def __array__(self, dtype=None, copy=None):
        return self.values if dtype is None else self.values.astype(dtype)


def _round_trip(spec, tmp_path, suffix):
    if suffix == ".yaml":
        pytest.importorskip("yaml")
    return load_model_spec(save_model_spec(spec, tmp_path / f"model{suffix}"))


def _nodes(spec):
    return run_model(spec, showprogress=False).lgca.nodes


@pytest.mark.parametrize("suffix", FORMATS)
def test_0d_arrays_are_saved_as_the_numbers_they_hold(tmp_path, suffix):
    term = ReorientationTermSpec("polar_alignment", beta=np.array(1.5))
    spec = _spec([ReorientationSpec([term])], restchannels=np.array(1), n_species=np.array(1), capacity=np.array(5),
                 density=np.array(0.5), fields={"signal": np.array(2.0)})
    spec = replace(spec, time=TimeSpec(steps=np.array(2), seed=1, timing_trace=np.array(3)))
    loaded = _round_trip(spec, tmp_path, suffix)
    assert (loaded.time.steps, loaded.time.timing_trace, loaded.state.capacity) == (2, 3, 5)
    assert loaded.dynamics.operators[0].terms[0].beta == 1.5 and loaded.state.fields["signal"] == 2.0
    np.testing.assert_array_equal(_nodes(loaded), _nodes(spec))


@pytest.mark.parametrize("suffix", FORMATS)
def test_text_ranges_and_tables_that_a_model_accepts_are_saved(tmp_path, suffix):
    names = np.array(["square", "periodic", "polar_alignment", "boltzmann", "signal"])
    spec = replace(
        _spec([ReorientationSpec([ReorientationTermSpec(names[2], beta=1.0)], sampler=names[3])],
              fields={"signal": _Table(np.ones((6, 7)))}),
        description=Description(title=names[4], details=names[4], tags=names[:2]),
        space=SpaceSpec(geometry=names[0], dims=range(6, 8), boundary=names[1]),
        analysis=AnalysisSpec(observers=[FieldRecorder([names[4]])]))
    loaded = _round_trip(spec, tmp_path, suffix)
    assert loaded.space == SpaceSpec(geometry="square", dims=(6, 7))
    assert loaded.description == Description(title="signal", details="signal", tags=("square", "periodic"))
    np.testing.assert_array_equal(loaded.state.fields["signal"], np.ones((6, 7)))
    np.testing.assert_array_equal(_nodes(loaded), _nodes(spec))


@pytest.mark.parametrize("suffix", FORMATS)
def test_traits_and_label_lists_of_numpy_numbers_are_saved(tmp_path, suffix):
    nodes = np.empty((4, 3), dtype=object)
    for index in np.ndindex(nodes.shape):
        nodes[index] = []
    nodes[1, 0] = [np.int64(0), np.int64(1)]
    spec = ModelSpec(space=SpaceSpec(geometry="lin", dims=4), time=TimeSpec(steps=1, seed=1),
                     state=StateSpec(nodes=nodes, identity_based=True, volume_exclusion=False, restchannels=1,
                                     traits={"kappa": _Table([1.0, 2.0])}))
    loaded = _round_trip(spec, tmp_path, suffix)
    assert loaded.state.nodes[1, 0] == [0, 1]
    np.testing.assert_array_equal(loaded.state.traits["kappa"], [1.0, 2.0])
    assert _nodes(loaded).tolist() == _nodes(spec).tolist()


@pytest.mark.parametrize("suffix", FORMATS)
def test_paths_are_saved_with_forward_slashes(tmp_path, suffix):
    (tmp_path / "data").mkdir()
    np.savez(tmp_path / "data" / "state.npz", nodes=np.ones((6, 6, 5), dtype=bool))
    path = tmp_path / "data" / "state.npz"
    spec = _spec(density=None, initializer={"name": "from_npz", "parameters": {"path": path}})
    loaded = _round_trip(spec, tmp_path, suffix)
    assert loaded.state.initializer["parameters"]["path"] == path.as_posix()
    np.testing.assert_array_equal(_nodes(loaded), _nodes(spec))

    snapshots, series = CSVSnapshotObserver("density"), ScalarTimeSeriesRecorder()
    snapshots.output_dir = PureWindowsPath("snapshots", "density")  # as a model made on Windows holds them
    series.output_path = PureWindowsPath("series", "population.csv")
    initializer = {"name": "from_npz", "parameters": {"path": PureWindowsPath("data", "state.npz")}}
    spec = replace(_spec(density=None, initializer=initializer), analysis=AnalysisSpec(observers=[snapshots, series]))
    saved = model_spec_to_dict(spec)["model"]
    assert saved["state"]["initializer"]["parameters"]["path"] == "data/state.npz"
    assert [saved["analysis"]["observers"][0]["output_dir"], saved["analysis"]["observers"][1]["output_path"]] == [
        "snapshots/density", "series/population.csv"]


@pytest.mark.parametrize("suffix", FORMATS)
@pytest.mark.parametrize("change, where", [
    ({"fields": {"signal": {1, 2}}}, "model.state.fields.signal holds a set"),
    ({"parameters": {"rate": print}}, "model.state.parameters.rate holds a builtin_function_or_method"),
    ({"parameters": {"rates": [0.5, 1 + 2j]}}, "model.state.parameters.rates holds a complex"),
    ({"parameters": {"rates": np.array([1 + 2j])}}, "model.state.parameters.rates holds a complex"),
])
def test_the_error_for_a_value_that_cannot_be_saved_names_it(tmp_path, suffix, change, where):
    if suffix == ".yaml":
        pytest.importorskip("yaml")
    with pytest.raises(TypeError, match=f"ModelSpec is not portable: {where}"):
        save_model_spec(_spec(**change), tmp_path / f"model{suffix}")
    spec = _spec([{"name": "random_walk"}, {"name": "birth_death", "parameters": {"birth_rate": print}}])
    with pytest.raises(TypeError, match=r"model\.dynamics\.operators\[1\]\.parameters\.birth_rate holds"):
        save_model_spec(spec, tmp_path / f"model{suffix}")


# ----------------------------------------------------------------------- operator objects


@pytest.mark.parametrize("name, parameters, attribute, value", [
    ("polar_alignment", {"beta": 2.0}, "channels", "velocity"), ("birth_death", {"birth_rate": 0.1}, "capacity", 99)])
def test_saving_an_operator_object_with_attributes_of_its_own_warns(tmp_path, name, parameters, attribute, value):
    plain = create_plugin(name, parameters)
    changed = create_plugin(name, parameters)
    setattr(changed, attribute, value)
    spec = _spec([{"name": "random_walk"}, changed])
    with pytest.warns(UserWarning, match=rf"operators\[1\]: a model file keeps only .*'{name}'.* {attribute} differ"):
        path = save_model_spec(spec, tmp_path / "model.json")
    assert load_model_spec(path).dynamics.operators[1] == {"name": name, "parameters": parameters}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        save_model_spec(_spec([plain]), tmp_path / "model.json")


def test_saving_an_operator_object_of_another_class_than_the_registered_one_warns(tmp_path):
    registered = create_plugin("polar_alignment", {"beta": 2.0})

    class Quiet(type(registered)):
        def apply(self, context, step):
            """Does nothing."""

    changed = create_plugin("polar_alignment", {"beta": 2.0})
    changed.__class__ = Quiet
    with pytest.warns(UserWarning, match="it is a Quiet, not the registered BoltzmannReorientationOperator"):
        save_model_spec(_spec([changed]), tmp_path / "model.json")


def test_operator_objects_that_ran_can_still_be_saved(tmp_path):
    operators = [{"name": "polar_alignment", "parameters": {"beta": 2.0}},
                 {"name": "birth_death", "parameters": {"birth_rate": 0.1, "death_rate": 0.1}}]
    ran = run_model(_spec(operators), showprogress=False).pipeline.operators
    with pytest.warns(UserWarning, match="an object that only ran in a model loses nothing"):
        path = save_model_spec(_spec(ran), tmp_path / "model.json")
    assert list(load_model_spec(path).dynamics.operators) == operators


# ----------------------------------------------------------------------- description


@pytest.mark.parametrize("description, message", [
    ("Tumour growth", r"model.description must be a Description, got a str; write description=Description\(title=...\)"),
    (None, "model.description must be a Description, got None"),
    ({"title": "Tumour growth"}, "model.description must be a Description, got a dict"),
    (Description(title=3), "model.description.title must be a string, got 3"),
    (Description("growth", details=None), "model.description.details must be a string, got None"),
    (Description("growth", tags="growth"), "model.description.tags must be a sequence of strings.*got 'growth'"),
    (Description("growth", tags=("growth", 1)), "model.description.tags must be a sequence of strings"),
    (Description("growth", tags=None), "model.description.tags must be a sequence of strings"),
])
def test_a_wrong_description_is_explained(tmp_path, description, message):
    spec = replace(_spec(), description=description)
    with pytest.raises(TypeError, match=message):
        run_model(spec, showprogress=False)
    with pytest.raises(TypeError, match=message):
        save_model_spec(spec, tmp_path / "model.json")
    assert not (tmp_path / "model.json").exists()


@pytest.mark.parametrize("tags", [("a", "b"), ["a", "b"], np.array(["a", "b"]), ()])
def test_tags_may_be_any_collection_of_strings(tmp_path, tags):
    spec = replace(_spec(), description=Description(np.str_("title"), tags=tags))
    run_model(spec, showprogress=False)
    assert load_model_spec(save_model_spec(spec, tmp_path / "model.json")).description.tags == tuple(tags)


# ----------------------------------------------------------------------- a path or text


@pytest.mark.parametrize("file_format", ["json", "yaml"])
@pytest.mark.parametrize("name", ["model", "model.txt"])
def test_a_string_names_a_file_without_a_model_suffix_and_its_arrays(tmp_path, monkeypatch, name, file_format):
    if file_format == "yaml":
        pytest.importorskip("yaml")
    monkeypatch.chdir(tmp_path)
    save_model_spec(_large(), name, file_format)
    read = {"json": model_spec_from_json, "yaml": model_spec_from_yaml}[file_format]
    for loaded in (load_model_spec(name, file_format), load_model_spec(name), read(name), read(tmp_path / name),
                   load_model_spec(str(tmp_path / name), file_format)):
        np.testing.assert_array_equal(loaded.state.nodes, _large().state.nodes)
    with pytest.raises(ValueError, match="Use a .json, .yaml, or .yml file"):
        load_model_spec(tmp_path / name)


@pytest.mark.parametrize("read, name", [(model_spec_from_json, "missing.json"), (model_spec_from_yaml, "missing.yaml"),
                                        (load_model_spec, "missing.yml")])
def test_a_missing_model_file_is_reported_as_missing(tmp_path, monkeypatch, read, name):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError, match=f"Could not find model spec file: {name}"):
        read(name)


@pytest.mark.parametrize("read", [model_spec_from_yaml, load_model_spec])
def test_one_line_of_yaml_may_be_longer_than_a_file_name(read):
    pytest.importorskip("yaml")
    assert read(f"model: {{description: {{title: {'long ' * 1000}name}}}}").description.title.endswith("long name")


def test_text_with_carriage_returns_only_is_text():
    pytest.importorskip("yaml")
    assert load_model_spec("model:\r  description: {title: model.json}\r  space: {geometry: lin}").space.geometry == "lin"
    assert load_model_spec("model:\r  description:\r    title: model.json").description.title == "model.json"


# ----------------------------------------------------------------------- fields in the model graph and the schedule

CUE = {"max": 0.5, "cues": [{"name": "field", "field": "oxygen"}]}
FIELDS = {"signal": 1.0, "oxygen": 1.0, "wind": np.ones((6, 6, 2)), "director": np.ones((6, 6, 2))}


def _reads(spec):
    edges = describe_model_graph(spec)["edges"]
    return {edge["source"].removeprefix("field:") for edge in edges if edge["target"].startswith("operator:")}


@pytest.mark.parametrize("operator, reads", [
    (PDESpec("signal", diffusion=0.1, production="oxygen", advection="wind"), {"oxygen", "wind"}),
    (PDESpec("signal", diffusion=0.1, advection=[0.1, 0.0]), set()),
    ({"name": "contact_guidance"}, {"director"}),
    ({"name": "contact_guidance", "parameters": {"field": "wind"}}, {"wind"}),
    ({"name": "chemotaxis", "parameters": {"field": "signal"}}, {"signal"}),
    (ReorientationSpec([ReorientationTermSpec("contact_guidance"),
                        ReorientationTermSpec("chemotaxis", parameters={"field": "signal"})]), {"director", "signal"}),
    (ReorientationSpec([ReorientationTermSpec("resting", parameters={"probability": CUE})]), {"oxygen"}),
    ({"name": "birth_death", "parameters": {"birth_rate": CUE}}, {"oxygen"}),
    ({"name": "go_or_rest", "parameters": {"probability": CUE}}, {"oxygen"}),
    ({"name": "birth_death", "parameters": {"birth_rate": 0.1}}, set()),
])
def test_the_graph_and_the_schedule_show_the_fields_an_operator_reads(operator, reads):
    spec = _spec([operator], fields=FIELDS)
    assert _reads(spec) == reads
    compiled = build_model(spec)
    own = {"signal"} if isinstance(operator, PDESpec) else set()  # a pde also reads the field it updates
    assert compiled.pipeline.operators[0].dependencies() == reads | own
    assert f"inputs={','.join(sorted(reads | own)) or '-'};" in compiled.metadata["schedule"]


def test_the_graph_does_not_draw_a_field_rule_as_writing_the_cells():
    @lgca.interaction(kind="field", families="classical", name="spec_io.consume")
    def consume(state, rate=0.1):
        state.set_field("oxygen", state.field("oxygen") * (1 - rate))

    spec = _spec([consume(), {"name": "random_walk"}], fields=FIELDS)
    targets = {edge["source"]: edge["target"] for edge in describe_model_graph(spec)["edges"]}
    assert targets == {"operator:1:random_walk": "output:nodes"}
    assert run_model(spec, showprogress=False).lgca.oxygen.max() < 1


def test_the_graph_describes_a_model_with_unknown_names():
    spec = _spec([{"name": "nowhere", "parameters": {"field": "signal"}},
                  ReorientationSpec([ReorientationTermSpec("nothing", parameters={"field": "oxygen"})])])
    assert _reads(spec) == {"signal", "oxygen"}


# ----------------------------------------------------------------------- the JSON schema


def _pde(**parameters):
    return {"name": "pde", "parameters": {"field": "signal", **parameters}}


PDE_DEFAULTS = {name: spec.default for name, spec in describe_plugin("pde").parameter_specs.items() if name != "field"}


@pytest.mark.parametrize("operator", [
    _pde(**PDE_DEFAULTS),
    _pde(advection=None),
    _pde(advection=[0.1, 0.0]),
    _pde(advection=np.array([0.1, 0.0])),
    _pde(cells=[{"production": 0.1, "species": None}]),
    _pde(cells=[{"production": 0.1, "species": np.array([0])}]),
    _pde(cells=[{"uptake": 0.1, "saturation": None}]),
    _pde(cells=[{"production": 0.1, "channels": [True, False, True, False, True]}]),
    _pde(cells=[{"production": 0.1, "channels": np.array([0, 2])}]),
    _pde(cells=[{"production": 0.1, "channels": [0, 2]}]),
])
def test_the_schema_accepts_the_pde_parameters_that_run(operator):
    jsonschema = pytest.importorskip("jsonschema")
    spec = _spec([operator], fields={"signal": 1.0})
    data = model_spec_to_dict(spec)
    jsonschema.validate(data, load_model_spec_schema())
    run_model(model_spec_from_dict(data), showprogress=False)


@pytest.mark.parametrize("operator", [
    _pde(advection=0.1),
    _pde(cells=[{"production": 0.1, "channels": None}]),
    _pde(cells=[{"production": 0.1, "channels": [-1]}]),
    _pde(cells=[{"uptake": 0.1, "saturation": 0}]),
])
def test_the_schema_refuses_the_pde_parameters_that_do_not_run(operator):
    jsonschema = pytest.importorskip("jsonschema")
    data = model_spec_to_dict(_spec([operator], fields={"signal": 1.0}))
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(data, load_model_spec_schema())
    with pytest.raises((TypeError, ValueError)):
        run_model(model_spec_from_dict(data), showprogress=False)
