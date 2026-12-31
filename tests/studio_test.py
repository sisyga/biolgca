"""biolgca Studio without its server: documents, lessons and sessions run the model that they show."""

import ast
import copy
import io
import json
import struct
import subprocess
import sys
import zipfile
from pathlib import Path

import matplotlib
import numpy as np
import pytest

from lgca.fields import PDESpec
from lgca.model import (
    ModelSpec,
    SpaceSpec,
    StateSpec,
    TimeSpec,
    build_model,
)
from lgca.pipeline import InteractionPipelineSpec
from lgca.studio import catalogue, course, documents, export, frames, gallery
from lgca.studio import session as session_module
from lgca.studio.documents import (
    AssetStore,
    DocumentError,
    document_from_spec,
    open_file,
    spec_from_document,
)
from lgca.studio.frames import Look, channel_counts, describe_measures, measure
from lgca.studio.patterns import (
    lattice_of,
    pattern_of_field,
    similar_cells,
    similar_field,
)
from lgca.studio.replay import core_version, replay
from lgca.studio.session import Session, _copy_model

# ------------------------------------------------------------------------------- documents, examples and scripts

SIZES = {"lin": [40], "square": [24, 30], "hex": [24, 30], "cubic": [10, 11, 12], "moore": [8, 9, 10]}


def document(geometry="hex", dims=None, boundary="periodic", operators=(), seed=1, studio=None, **state):
    return {"format": "biolgca-studio", "version": 1, "studio": studio or {}, "model": {
        "description": {"title": "Test", "details": "", "tags": []},
        "space": {"geometry": geometry, "dims": dims or SIZES[geometry], "boundary": boundary},
        "state": {"density": None, "nodes": None, "restchannels": 1, "volume_exclusion": True, "identity_based": False,
                  "n_species": 1, "capacity": None, "initializer": None, "parameters": {}, "fields": {}, "traits": {},
                  **state},
        "time": {"steps": 10, "seed": seed},
        "dynamics": {"operators": [{"_id": f"r{i}", **operator} for i, operator in enumerate(operators)],
                     "propagation": "default", "field_updates": "simultaneous"}}}


def cells(**region):
    return {"$pattern": "cells", "regions": [{"shape": "everywhere", "species": 0, "density": 1, "channels": "all",
                                              **region}]}


def spec_of(made, assets=None):
    return spec_from_document(made, assets or AssetStore())[0]


def end_of(spec, steps=10):
    model = build_model(spec)
    for _ in range(steps):
        model.step()
    return model.lgca


def same_run(first, second, steps=10):
    first, second = end_of(first, steps), end_of(second, steps)
    return np.array_equal(channel_counts(first), channel_counts(second))


def test_a_model_and_its_document_are_the_same_run():
    x, y = np.indices((20, 20))
    spec = ModelSpec(space=SpaceSpec(geometry="square", dims=(20, 20), boundary="reflecting"),
                     state=StateSpec(density=1.5, restchannels=1, fields={"signal": np.hypot(x, y)}),
                     time=TimeSpec(steps=10, seed=3), dynamics=InteractionPipelineSpec(operators=[
                         {"name": "chemotaxis", "parameters": {"beta": 1.0, "field": "signal"}}]))
    assets = AssetStore()
    made = json.loads(json.dumps(document_from_spec(spec, assets)))
    assert made["model"]["state"]["fields"]["signal"]["shape"] == [20, 20]
    assert same_run(spec, spec_of(made, assets))


def painted(assets):
    rng = np.random.default_rng(0)
    return document("hex", nodes=assets.put(rng.random((24, 30, 7)) < 0.3), fields={"f": assets.put(rng.random((24, 30)))},
                    operators=[{"name": "random_walk"}, {"name": "aggregation", "_muted": True, "parameters": {"beta": 2.0}}],
                    studio={"species": [{"name": "cells", "color": "#3ddc84"}], "notes": "“Quotes”, \\ and\nlines"})


def test_a_project_comes_back_as_it_was():
    first, second = AssetStore(), AssetStore()
    made = painted(first)
    name, data = export.project_file(made, first)
    assert name == "test.biolgca.json"
    again = open_file(name, data, second)
    assert again == made
    assert np.array_equal(second.get(made["model"]["state"]["nodes"]), first.get(made["model"]["state"]["nodes"]))


def script_run(made, assets, monkeypatch, plot=False):
    """The model after running the exported script."""
    import matplotlib.pyplot as plt

    matplotlib.use("Agg")
    monkeypatch.setattr(plt, "show", lambda: None)
    name, data = export.python_script(made, assets)
    space = {"__name__": "__main__" if plot else "script"}
    exec(compile(data.decode(), name, "exec"), space)  # noqa: S102 - the script that was just written
    if plot:
        plt.close("all")
        return space["result"].lgca
    return space["replay"](space["build_spec"](), showprogress=False).lgca


SCRIPTS = ["start:epidemic", "start:traffic_jam", "start:tumour_3d", "start:slime_mould", "start:evolution",
           "start:quorum_sensing", "start:cell_sorting", "start:chemotaxis", "example:contact_guidance",
           "example:custom_rest_or_align", "example:tumour_spheroid", "zoo:jamming", "zoo:mutational_meltdown",
           "zoo:phenotypic_plasticity"]


@pytest.mark.parametrize("identifier", SCRIPTS)
def test_the_script_gives_the_same_run(identifier, monkeypatch):
    assets = AssetStore()
    made = gallery.document(identifier, assets)
    made["model"]["time"]["steps"], made["studio"]["backend"] = 5, "numpy"
    plot = identifier in ("start:traffic_jam", "start:tumour_3d", "example:contact_guidance")
    lgca = script_run(made, assets, monkeypatch, plot)
    expected = end_of(spec_of(made, assets), 5)
    assert np.array_equal(channel_counts(lgca), channel_counts(expected))
    for name in made["model"]["state"]["fields"]:
        assert np.array_equal(getattr(lgca, name), getattr(expected, name)), name


HOSTILE = ['"); PWNED(); ("', "\n    PWNED()\n", '"""\nPWNED()\n"""', "\'\'\'\nPWNED()\n\'\'\'", '\\"); PWNED(); #', "\\", "a\rPWNED()", "a\u2028PWNED()",
           "a\x00PWNED()", "x=PWNED(), y", "x: PWNED()", "{PWNED()}", "a\ud83d", "zip", "coding: rot13", ""]


def nudged(value, factor):
    """Changes the numbers of rules, as sliders do."""
    for key, item in value.items() if isinstance(value, dict) else enumerate(value) if isinstance(value, list) else ():
        if isinstance(item, float) and key not in ("capacity", "interaction_radius"):
            value[key] = item * factor
        elif key != "program":
            nudged(item, factor)


REPEAT = """
import runpy, sys
import numpy as np
from lgca.studio.frames import Look
script = runpy.run_path(sys.argv[1], run_name="__main__")
look = Look(script["result"].lgca)
np.savez(sys.argv[1] + ".npz", counts=look.counts, **{name: look.field(name) for name in script["build_spec"]().state.fields})
"""


@pytest.mark.needs_threads
@pytest.mark.needs_processes
@pytest.mark.parametrize("identifier", ["start:epidemic", "start:quorum_sensing", "start:evolution"])
def test_a_script_repeats_the_run_with_what_was_changed_on_the_way(identifier, browser, tmp_path, monkeypatch):
    """In a new process, cell by cell: rules made of blocks, a field that NumPy solves, cells with traits."""
    page = browser()
    made = gallery.document(identifier, page.assets)
    rules = made["model"]["dynamics"]["operators"]

    def go(steps=3):
        page.ask("sync", document=made)
        page.ask("step", n=steps)

    page.ask("sync", document=made)
    rules[0]["_label"] = "before the first step"
    nudged(rules, 0.9)
    go()
    nudged(rules, 0.9)
    page.ask("sync", document=made)  # a slider on its way
    nudged(rules, 0.9)
    go()
    page.ask("paint", tool="erase", nodes=list(range(300)), species=None)
    page.ask("paint", tool="add", nodes=[3, 4, 5], amount=2)
    go()
    kept = page.ask("snapshot")["snapshot"]
    nudged(rules, 1.2)
    go()
    page.ask("restore", snapshot=kept)
    go()
    rules[0]["_muted"] = True
    go()
    made["studio"]["backend"] = "numpy"
    go()
    name, data = export.write("python", {"document": made}, page.assets, page.session)
    (tmp_path / name).write_bytes(data)
    monkeypatch.setenv("MPLBACKEND", "agg")
    subprocess.run([sys.executable, "-c", REPEAT, tmp_path / name], check=True, capture_output=True, cwd=Path(__file__).parents[1])
    look = Look(page.session.model.lgca)
    with np.load(tmp_path / f"{name}.npz") as repeated:
        assert np.array_equal(repeated["counts"], look.counts) and look.counts.sum() > 100
        assert all(np.array_equal(repeated[field], look.field(field)) for field in made["model"]["state"]["fields"])


@pytest.mark.needs_threads
def test_a_script_leaves_out_what_was_changed_and_changed_back(browser):
    page = browser()
    made = gallery.document("start:flocking", page.assets)
    changed = copy.deepcopy(made)
    nudged(changed["model"]["dynamics"]["operators"], 0.5)
    page.ask("sync", document=made)
    page.ask("step", n=2)
    page.ask("sync", document=changed)
    page.ask("sync", document=made)
    page.ask("step", n=2)
    script = export.write("python", {"document": made}, page.assets, page.session)[1].decode()
    assert "changes" not in script and "steps=4" in script


@pytest.mark.needs_threads
@pytest.mark.parametrize("backend", ["numpy", "fast"])
@pytest.mark.parametrize("identifier", ["start:evolution", "zoo:clonal_go_or_grow"])
def test_every_step_is_measured_as_it_is(identifier, backend, browser):
    """Also where the compiled core keeps the cells and their traits to itself."""
    page = browser()
    made = gallery.document(identifier, page.assets)
    made["studio"]["backend"] = backend
    page.ask("sync", document=made)
    page.ask("step", n=12)
    history = page.session.history
    model = build_model(spec_of(made, page.assets), backend=backend if core_version() else "numpy")
    for step in range(13):
        for name, value in measure(model.lgca, made["model"]["state"]["fields"]).items():
            assert history.values[name][step] == pytest.approx(value, rel=1e-9, nan_ok=True), (name, step)
        model.step()
    assert len(set(history.values["trait_sd:r_b"])) > (10 if identifier == "start:evolution" else 1)


@pytest.mark.needs_threads
@pytest.mark.skipif(core_version() is None, reason="needs the compiled core")
def test_the_page_learns_on_the_way_which_rules_numpy_runs(browser):
    """The first step of the tumour spheroid stirs its medium, which needs NumPy; the other rules stay in the core."""
    page = browser()
    made = gallery.document("example:tumour_spheroid", page.assets)
    before = page.ask("sync", document=made)["info"]["operators"]
    page.ask("step", n=1)
    told = [message["operators"] for message in page.messages if "operators" in message]
    assert before[0]["compiled"] and [rule["compiled"] for rule in told[-1]] == [False] + [True] * (len(before) - 1)
    page.ask("step", n=1)
    assert len(told) == len([message for message in page.messages if "operators" in message])


@pytest.mark.needs_threads
def test_files_say_what_ran_the_model(browser, monkeypatch):
    page = browser()
    made = gallery.document("start:flocking", page.assets)
    page.ask("sync", document=made)
    page.ask("step", n=2)
    core = core_version()
    engine = f"the compiled core (lgca_core {core})" if core else f"NumPy {np.__version__}"
    assert f"run by {engine}" in page.session.timeseries_csv() and str(page.session.state_arrays()["backend"]) == engine
    project = json.loads(export.write("project", {"document": made}, page.assets, page.session)[1])
    assert project["studio"]["backend"] == ("fast" if core else "numpy")
    assert project["studio"]["ran"]["steps"] == 2 and project["studio"]["ran"].get("lgca_core") == core
    name, model = export.write("model", {"document": made}, page.assets, page.session)
    details = json.loads(model)["model"]["description"]["details"]
    assert details.endswith(f"Run in biolgca Studio by {engine}, seed 1.")
    again = open_file(name, model, page.assets)  # the line is not part of the notes
    assert again["model"]["description"] == made["model"]["description"]
    assert again["studio"].get("backend") == (None if core else "numpy")
    # a model that runs from its start does not repeat the run; one that does not run says nothing
    assert "changes=" not in export.write("python", {"document": made, "repeat": False}, page.assets, page.session)[1].decode()
    made["model"]["time"]["seed"] = 2
    assert "ran" not in json.loads(export.write("project", {"document": made}, page.assets, page.session)[1])["studio"]

    # where the core is missing, or is another one
    project["studio"] |= {"backend": "fast", "ran": {"backend": "fast", "lgca_core": "0.0.1"}}
    page.ask("sync", document=project)
    assert any("lgca_core 0.0.1" in message.get("message", "") for message in page.messages)
    spec = spec_of(made, page.assets)
    if core:
        with pytest.warns(UserWarning, match="lgca_core 0.0.1"):
            replay(spec, backend="fast", core="0.0.1", showprogress=False)
    monkeypatch.setattr("lgca.studio.replay.available", lambda: False)
    with pytest.raises(ImportError, match=r"lgca_core 9\.9\).*not installed"):
        replay(spec, backend="fast", core="9.9")


VERSIONS = """import numpy as np

LIMIT = 3  # cells

def crowded(state):
    return state.density > LIMIT

@interaction(kind="birth_death", families=["classical"])
def crowding(state, rate=0.1):
    \"\"\"Cells die at crowded nodes.\"\"\"
    state.remove_cells(rate * crowded(state))
"""


def test_two_versions_of_a_rule_in_python_stay_apart(monkeypatch):
    from lgca.studio import python_rules

    monkeypatch.setitem(python_rules._state, "enabled", False)
    python_rules.enable()
    first, second = ({"name": python_rules.NAME, "parameters": {"source": source, "title": "", "values": {"rate": 0.5}}}
                     for source in (VERSIONS, VERSIONS.replace("= 3 ", "= 2 ")))
    made, assets = document("hex", density=4.0, operators=[first, second]), AssetStore()
    source = export.python_script(made, assets)[1].decode()
    space = {"__name__": "script"}
    exec(source, space)  # noqa: S102 - the script that was just written
    assert (space["LIMIT"], space["LIMIT_rule"]) == (3, 2) and "return state.density > LIMIT_rule" in source
    expected = build_model(spec_of(made, assets), backend="fast" if core_version() else "numpy")
    for _ in range(10):
        expected.step()
    repeated = space["replay"](space["build_spec"](), backend="fast" if core_version() else "numpy", showprogress=False).lgca
    assert np.array_equal(channel_counts(repeated), channel_counts(expected.lgca))


@pytest.mark.needs_threads
def test_a_mistake_in_a_rule_in_python_shows_before_the_model_plays(browser, monkeypatch):
    from lgca.studio import python_rules

    monkeypatch.setitem(python_rules._state, "enabled", False)
    python_rules.enable()
    wrong = VERSIONS.replace("remove_cells", "remove_cels")
    assert python_rules.check(wrong)["ok"]  # only a step can tell

    def made(source):
        return document("hex", density=4.0, operators=[{"name": python_rules.NAME, "_id": "mine", "parameters": {"source": source}}])

    page = browser()
    page.ask("sync", document=made(VERSIONS))
    page.ask("step", n=2)
    cells = channel_counts(page.session.model.lgca).copy()
    for restart in (False, True):
        answer = page.session.answer({"type": "sync", "id": 1, "document": made(wrong), "restart": restart})
        assert not answer["ok"] and answer["error"]["operator"] == "mine"
        assert answer["error"]["message"].startswith("Line 11: AttributeError") and "remove_cels" in answer["error"]["message"]
        assert page.session.step_number == 2 and np.array_equal(channel_counts(page.session.model.lgca), cells)


@pytest.mark.parametrize("text", HOSTILE)
def test_names_and_texts_cannot_write_code_into_the_script(text):
    """A model of a stranger may be exported and run: its texts stay texts."""
    assets = AssetStore()
    made = gallery.document("start:epidemic", assets)
    made["model"]["description"].update(title=text, details=text)
    made["studio"]["species"][0]["name"] = text
    made["model"]["state"]["nodes"] = {"$pattern": "cells", "regions": [{"shape": "disc", "species": 0, "density": 1}]}
    rule = made["model"]["dynamics"]["operators"][0]
    rule["_label"] = rule["parameters"]["title"] = text
    made["model"]["state"]["fields"][text] = {"$pattern": "spot"}
    for with_value in (False, True):
        if with_value:  # the name of a parameter is part of the program: refused or harmless
            rule["parameters"]["values"][text] = 1.0
        try:
            source = export.python_script(made, assets)[1]
        except ValueError:
            assert with_value
            continue
        # a field may well be called PWNED; nothing may call it
        calls = [ast.unparse(node.func) for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Call)]
        assert not any("PWNED" in call for call in calls)
    changed = copy.deepcopy(made)  # what was changed while the model ran
    del changed["model"]["dynamics"]["operators"][0]["parameters"]["values"][text]
    changed["model"]["dynamics"]["operators"].append({"name": "random_walk", "parameters": {text: text}, "_label": text})
    made["model"]["dynamics"]["operators"][0]["parameters"]["values"].pop(text)
    again = copy.deepcopy(changed)
    again["model"]["dynamics"]["operators"][-1]["parameters"][text] = 2.0
    log = [(1, "rules", changed), (2, "paint", {"tool": text, "nodes": [1], "field": text, "species": None}), (3, "rules", again)]
    run = {"document": made, "seed": 1, "backend": "numpy", "core": None, "step": 5, "changes": [(1, text)], "log": log}
    source = export.python_script(made, assets, run)[1]
    calls = [ast.unparse(node.func) for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Call)]
    assert "changes" in calls and not any("PWNED" in call for call in calls)
    json.loads(export.project_file(made, assets)[1])


def npz(**arrays):
    file = io.BytesIO()
    np.savez_compressed(file, **arrays)
    return file.getvalue()


def zipped(**members):
    file = io.BytesIO()
    with zipfile.ZipFile(file, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, content in members.items():
            archive.writestr(name.replace("_", "."), content)
    return file.getvalue()


def model_text(**state):
    return json.dumps({"schema_version": 1, "model": {"space": {"geometry": "square", "dims": [5, 5]}, "state": state,
                                                      "time": {"steps": 3}, "dynamics": {"operators": []}}})


FROM_NPZ = {"name": "from_npz", "parameters": {"path": "a.npz"}}


class Evil:
    def __reduce__(self):
        return print, ("PWNED",)


@pytest.mark.skipif(sys.platform == "emscripten", reason="Studio's server does not run there, and the stack is small")
@pytest.mark.parametrize(("name", "data", "words"), [
    ("a.zip", lambda: zipped(m_json=model_text(initializer=FROM_NPZ), a_npz=npz(nodes=np.array([Evil()], dtype=object))), "can run code"),
    ("a.zip", lambda: zipped(m_json=model_text(initializer=FROM_NPZ), a_npz=npz(nodes=np.zeros(2 * 10 ** 6, dtype=np.uint8))), "too large"),
    ("a.zip", lambda: zipped(m_json=" " * 2 * 10 ** 6), "too large"),
    ("a.zip", lambda: zipped(), "one model file"),
    ("a.json", lambda: b"[" * 200_000, "nested too deeply"),
    ("a.json", lambda: b'{"model": ' + b"1" * 10_000 + b"}", "cannot be read"),
    ("a.yaml", lambda: b"a: " + b"[" * 1000, "nested too deeply"),
    ("a.yaml", lambda: b"model: &a\n  space: *a\n", "nested too deeply"),
    ("a.yaml", lambda: ("a0: &a0 [x, x]\n" + "".join(f"a{i}: &a{i} [{', '.join([f'*a{i - 1}'] * 9)}]\n" for i in range(1, 12))).encode(),
     "nested too deeply"),
    ("a.yaml", lambda: b"model: !!python/object/apply:os.getcwd []", "neither JSON nor YAML"),
    ("a.json", lambda: model_text(nodes={"__ndarray__": [1, 2], "dtype": "S1000000000", "shape": [2]}).encode(), "arrays of numbers"),
    ("a.json", lambda: model_text(restchannels=10 ** 9).encode(), "too many"),
    ("a.biolgca.json", lambda: json.dumps({"format": "biolgca-studio", "model": {}, "arrays": [1]}).encode(), "damaged"),
])
def test_hostile_files_are_refused(name, data, words, monkeypatch, capsys):
    if name.endswith("yaml"):
        pytest.importorskip("yaml")
    monkeypatch.setattr("lgca.studio.documents.MAX_UNPACKED", 10 ** 6)
    with pytest.raises(DocumentError, match=words):
        documents.open_file(name, data(), AssetStore())
    assert "PWNED" not in capsys.readouterr().out


@pytest.mark.parametrize("exclusion, channels", [(True, "all"), (False, [0, 2, 5]), (False, "rest")])
def test_an_exact_region_holds_the_same_number_on_every_node(exclusion, channels):
    region = cells(density=2, channels=channels, exact=True, shape="disc", center=[0.5, 0.5], radius=0.3)
    nodes = np.asarray(spec_of(document("hex", [10, 8], restchannels=1, volume_exclusion=exclusion, nodes=region)).state.nodes)
    total, used = nodes.sum(-1), {"all": range(7), "rest": [6]}.get(channels) if isinstance(channels, str) else channels
    assert set(np.unique(total)) == {0, 2} and not np.delete(nodes, used, axis=-1).any()
    assert channels == "rest" or len(np.unique(nodes[total > 0], axis=0)) >= 3  # in channels drawn at random


def test_given_cells_and_fields_have_shapes_that_are_like_them():
    lattice = lattice_of(document("square", [20, 20], boundary="reflecting", restchannels=1)["model"])
    nodes = np.zeros((20, 20, 5), dtype=bool)
    nodes[:3, :, 4] = True                                    # a layer of resting cells at the left edge
    x, y = np.indices((20, 20))
    disc = (x - 12)**2 + (y - 11)**2 <= 9
    nodes[disc, 0] = nodes[disc, 1] = True                    # and a disc of moving ones
    layer, ball = similar_cells(nodes, lattice)["regions"]
    assert layer == {"shape": "rectangle", "from": [0, 0], "to": [0.15, 1], "species": 0, "density": 1, "channels": "rest", "exact": True}
    assert ball["shape"] == "disc" and ball["channels"] == "velocity" and ball["density"] == 2
    assert ball["center"] == pytest.approx([12.5 / 20, 11.5 / 20]) and ball["radius"] == pytest.approx(3 / 20, abs=0.01)
    scattered = np.random.default_rng(1).random((20, 20, 5)) < 0.05
    only, = similar_cells(scattered, lattice)["regions"]
    assert only["shape"] == "rectangle" and only["density"] == pytest.approx(0.25, abs=0.1)
    area = pattern_of_field(np.where(x < 5, 2.0, 0.5), lattice)
    assert area == {"$pattern": "area", "center": [0.125, 0.5], "size": [0.25, 1], "value": 2.0, "base": 0.5}
    assert similar_field(x + 0.1 * y, lattice)["$pattern"] == "constant"


@pytest.mark.parametrize("entry", gallery.gallery(), ids=lambda entry: entry["id"])
def test_every_example_runs(entry):
    assets = AssetStore()
    made = json.loads(json.dumps(gallery.document(entry["id"], assets)))
    untouched = copy.deepcopy(made)
    spec, ids = spec_from_document(made, assets)
    assert made == untouched and len(ids) == len(spec.dynamics.operators)
    lgca = end_of(spec, 2)
    assert channel_counts(lgca).sum() > 0
    model, studio = made["model"], made["studio"]
    given = gallery.load(entry["id"]).state.nodes
    if not entry["id"].startswith("start:") and given is not None:
        assert np.array_equal(spec.state.nodes, given)
    for part in (model["state"]["nodes"], *model["state"]["fields"].values()):  # what it becomes on another lattice
        assert not isinstance(part, dict) or "$pattern" in part or "$pattern" in part["like"]
    assert model["description"]["title"] == entry["title"] and studio["notes"]
    view, state = studio["view"], model["state"]
    assert view["mode"] in ("cells", "density", "flux", "species", "field", "trait")
    assert view.get("field") is None or view["field"] in state["fields"]
    assert view.get("trait") is None or view["trait"] in state["traits"]
    assert not studio["species"] or len(studio["species"]) == lattice_of(model).n_species


# ------------------------------------------------------------------------------------------------------- lessons

def own(rule):
    return rule["name"].startswith("blocks.")


def applied(document, steps):
    """What ``js/lessons/apply.js`` does to the document."""
    document = copy.deepcopy(document)
    dynamics = document["model"]["dynamics"]
    start = {rule["name"]: rule.get("start") or {} for rule in catalogue.catalogue()["rules"]}
    for number, action in enumerate(action for step in steps for action in step.get("do", ())):
        rules = dynamics["operators"]
        if "add_rule" in action:
            rules.append({"name": action["add_rule"], "_id": f"a{number}",
                          "parameters": {**start[action["add_rule"]], **action.get("parameters", {})}})
        elif "remove_rule" in action:
            dynamics["operators"] = [rule for rule in rules if rule["name"] != action["remove_rule"]]
        elif "own_rule" in action:
            rules.append({"name": "blocks.birth_death", "_id": f"a{number}",
                          "parameters": {"title": action["own_rule"], "program": [], "values": {}, "ranges": {}}})
        elif "program" in action:
            rule = [rule for rule in rules if own(rule)][-1]
            rule["name"] = f"blocks.{action['kind']}"
            parameters = rule["parameters"]
            values = {**action["values"], **{k: v for k, v in parameters["values"].items() if k in action["values"]}}
            parameters.update(program=action["program"], values=values, ranges={**parameters["ranges"], **action["ranges"]})
        elif "parameter" in action:
            for rule in rules:
                if action.get("rule", rule["name"]) == rule["name"]:
                    for values in (rule["parameters"].get("values", {}), rule["parameters"]):
                        if action["parameter"] in values:
                            values[action["parameter"]] = action["value"]
    return document


def after(identifier, title):
    """The document of a lesson when the step ``title`` has been done for the student."""
    lesson = course.lesson(identifier)
    titles = [step["title"] for step in lesson["steps"]]
    return applied(lesson["document"], lesson["steps"][:titles.index(title) + 1])


def measured(document, steps, seed=1, every=1):
    """The measurements of a run, one row per ``every`` steps."""
    spec, _ = documents.spec_from_document(document, documents.AssetStore(), seed=seed)
    model, fields, rows = build_model(spec), tuple(document["model"]["state"]["fields"]), []
    for step in range(steps + 1):
        if step:
            model.step()
        if step % every == 0:
            rows.append(frames.measure(model.lgca, fields=fields))
    return rows, model.lgca


def test_lesson_1_order_appears_and_breaks_down():
    aligned = after("first_model", "Let cells align instead")
    assert measured(aligned, 120)[0][-1]["alignment"] > 0.6
    weak = applied(aligned, [{"do": [{"parameter": "beta", "value": 0.3}]}])
    assert np.mean([row["alignment"] for row in measured(weak, 120)[0][-40:]]) < 0.15
    medium = applied(aligned, [{"do": [{"parameter": "beta", "value": 0.5}]}])
    assert np.mean([row["alignment"] for row in measured(medium, 200)[0][-40:]]) > 0.4


def test_lesson_2_carrying_capacity():
    """The run settles where the full mean-field equation says, below the simple one; the limit of survival too."""
    grown = after("own_interaction", "Let cells die")
    values = next(rule for rule in grown["model"]["dynamics"]["operators"] if own(rule))["parameters"]["values"]
    birth, death = values["r_b"], values["r_d"]
    exact = 1 - 6 / 5 * death / (birth * (1 - death))
    assert exact == pytest.approx(0.68, abs=0.005) and 1 - death / birth == pytest.approx(0.75)
    share = np.mean([row["cells"] for row in measured(grown, 160)[0][-60:]]) / 9600
    assert share == pytest.approx(exact, abs=0.02)
    treated = applied(grown, [{"do": [{"parameter": "r_d", "value": 0.15}]}])
    assert measured(treated, 200)[0][-1]["cells"] < 60


def test_lesson_3_a_band_travels():
    document, still = after("follow_signal", "Let the cells eat"), after("follow_signal", "Follow the nutrient")
    greedy = after("follow_signal", "Greedy cells")

    def ahead(document, steps=120):
        """Cells beyond the middle of the strip."""
        lgca = measured(document, steps)[1]
        return int(np.asarray(lgca.cell_density[lgca.nonborder])[40:].sum())

    band, few, none = ahead(document), ahead(greedy), ahead(still)
    assert none == 0 and band > 200 and 20 < few < 0.75 * band


def test_lesson_4_the_middle_invades_fastest():
    document = after("go_or_grow", "Name the numbers")

    def occupied(steepness):
        changed = applied(document, [{"do": [{"parameter": "steepness", "value": steepness}]}])
        return np.mean([measured(changed, 80, seed=seed, every=80)[0][-1]["occupied"] for seed in (1, 2)])

    slow, middle, sharp = occupied(-10), occupied(2), occupied(10)
    assert middle > 1.15 * slow and middle > 2 * sharp


def test_lesson_5_selection_needs_an_effect_and_turnover():
    neutral = measured(after("evolution", "Make room"), 150)[0][-1]
    assert neutral["trait:r_b"] == pytest.approx(0.2, abs=0.01) and neutral["trait_sd:r_b"] > 0.04
    assert measured(after("evolution", "Let the trait matter"), 300)[0][-1]["trait:r_b"] > 0.3
    frozen = measured(after("evolution", "Without death"), 150)[0]
    assert frozen[-1]["trait:r_b"] == pytest.approx(frozen[60]["trait:r_b"], abs=1e-6)


def test_lesson_6_the_python_of_the_texts_runs(tmp_path, monkeypatch):
    """The snippets, one after the other, in the folder with the model file that Studio saves."""
    monkeypatch.setenv("MPLBACKEND", "Agg")
    monkeypatch.chdir(tmp_path)
    lesson = course.lesson("to_python")
    document = lesson["document"]
    document["model"]["time"]["steps"] = 5  # what is tested is that it runs
    name, data = export.model_file(document, documents.AssetStore())
    Path(name).write_bytes(data)
    snippets = [step["code"] for step in lesson["steps"] if "code" in step]
    assert len(snippets) == 2 and f'"{name}"' in snippets[0]
    namespace = {}
    exec(snippets[0], namespace)  # noqa: S102 - our own text
    exec(snippets[1].replace("n_jobs=4", "n_jobs=1, showprogress=False"), namespace)  # noqa: S102 - our own text
    assert len(namespace["table"]) == 40
    assert "state.divide_cells" in export.python_script(document, documents.AssetStore())[1].decode()


# ------------------------------------------------------------------ a running model and the commands of the page

DIMS = {"lin": 12, "square": (6, 5), "hex": (6, 6), "cubic": (4, 3, 3), "moore": (3, 3, 4)}
FAMILIES = {"classical": {}, "nove": {"volume_exclusion": False}, "ib": {"identity_based": True},
            "nove_ib": {"identity_based": True, "volume_exclusion": False}}


def make_spec(family="classical", geometry="square", *, operators=None, seed=3, **state):
    options = {"density": 1.5, "restchannels": 1, **FAMILIES[family], **state}
    if options.get("identity_based"):
        options.setdefault("traits", {"kappa": 2.0})
    if operators is None:
        operators = [{"name": "birth_death", "parameters": {"birth_rate": 0.1, "death_rate": 0.05}}, {"name": "random_walk"}]
    return ModelSpec(space=SpaceSpec(geometry=geometry, dims=DIMS[geometry]), state=StateSpec(**options),
                     time=TimeSpec(steps=10, seed=seed), dynamics=InteractionPipelineSpec(operators=operators))


class Browser:
    """What the page does: sends commands, keeps messages and acknowledges frames."""

    def __init__(self, spec=None):
        self.assets = AssetStore()
        self.messages, self.frames = [], []
        self.session = Session(self.assets, self.receive)
        self.document = None
        if spec is not None:
            self.document = document_from_spec(spec, self.assets)
            self.synced = self.ask("sync", document=self.document)

    def receive(self, message):
        if isinstance(message, bytes):
            length = struct.unpack("<I", message[:4])[0]
            header = json.loads(message[4:4 + length])
            header["data"] = {name: np.frombuffer(message, dtype=np.dtype(meta["dtype"]).newbyteorder("<"), offset=4 + length + meta["offset"],
                                                  count=int(np.prod(meta["shape"]))).reshape(meta["shape"])
                              for name, meta in header["arrays"].items()}
            self.frames.append(header)
            self.session.do_ack({"frame": header["frame"]})
        else:
            self.messages.append(json.loads(json.dumps(message, allow_nan=False)))

    def ask(self, kind, **fields):
        answer = self.session.answer(json.loads(json.dumps({"id": 1, "type": kind, **fields})))
        assert answer["ok"], answer
        return json.loads(json.dumps(answer, allow_nan=False))

    def series(self):
        return [step for frame in self.frames for step in frame["series"]["steps"]]


@pytest.fixture
def browser():
    opened = []

    def start(*args, **kwargs):
        opened.append(Browser(*args, **kwargs))
        return opened[-1]

    yield start
    for one in opened:
        one.session.close()
        one.session.thread.join(5)
        assert not one.session.thread.is_alive()


def same_state(one, other):
    first, second = Look(one.lgca), Look(other.lgca)
    np.testing.assert_array_equal(first.counts, second.counts)
    if first.cells is not None:
        for look in (first, second):
            look.order = np.argsort(look.cells.label)
        np.testing.assert_array_equal(first.cells.label[first.order], second.cells.label[second.order])
        np.testing.assert_array_equal(first.cells.index[first.order], second.cells.index[second.order])
        np.testing.assert_array_equal(first.cells.channel[first.order], second.cells.channel[second.order])
        for name in first.traits():
            np.testing.assert_array_equal(first.trait(name)[first.order], second.trait(name)[second.order])
    for name in one.spec.state.fields:
        np.testing.assert_array_equal(first.field(name), second.field(name))


@pytest.mark.needs_threads
def test_full_memory_costs_the_states_that_nobody_asked_to_keep(browser, monkeypatch):
    page = browser(make_spec())
    asked, _ = page.ask("snapshot", keep=True)["snapshot"], page.ask("snapshot")
    build, tries = session_module._new_model, []

    def full_once(*args):
        tries.append(len(page.session.snapshots))
        if len(tries) == 1:
            raise MemoryError
        return build(*args)

    monkeypatch.setattr(session_module, "_new_model", full_once)
    page.ask("sync", document=page.document, restart=True)
    assert tries == [2, 1] and list(page.session.snapshots) == [asked]


@pytest.mark.needs_threads
def test_a_picture_without_memory_is_not_the_last_one(browser, monkeypatch):
    page = browser(make_spec())
    pack, room = session_module.pack, []

    def tight(*args):
        if room and not room.pop(0):
            raise MemoryError
        return pack(*args)

    monkeypatch.setattr(session_module, "pack", tight)
    page.ask("snapshot")
    page.ask("step")
    room[:] = [0, 1]
    page.ask("step")
    assert page.frames[-1]["step"] == 2 and not page.session.snapshots
    room[:] = [0, 0] * 3
    for _ in range(3):  # more often than frames may be under way
        assert not page.session.answer({"id": 1, "type": "step"})["ok"]
    page.ask("step")
    assert page.frames[-1]["step"] == 6 and page.series() == list(range(7))


@pytest.mark.needs_threads
@pytest.mark.parametrize("fits", [True, False])
def test_two_large_models_need_not_fit_side_by_side(browser, monkeypatch, fits):
    """The one that runs goes for the new one, and comes back if that does not fit even alone."""
    page = browser(make_spec())
    page.ask("step", n=3)
    larger, build = copy.deepcopy(page.document), session_module._new_model
    larger["model"]["space"]["dims"] = [40, 40]

    def one_at_a_time(spec, backend):
        if tuple(spec.space.dims) == (40, 40) and (page.session.model is not None or not fits):
            raise MemoryError("Unable to allocate 97.7 MiB for an array")
        return build(spec, backend)

    monkeypatch.setattr(session_module, "_new_model", one_at_a_time)
    answer = page.session.answer({"id": 1, "type": "sync", "document": larger})
    assert answer["ok"] == fits
    assert page.session.model.lgca.dims == ((40, 40) if fits else tuple(page.document["model"]["space"]["dims"]))
    if not fits:
        assert "memory is full" in answer["error"]["message"] and answer["error"]["path"] == "space.dims"
        same_state(page.session.model, build(page.session.model.spec, page.session.wanted))
    page.ask("step", n=2)
    assert page.session.step_number == 2


@pytest.mark.needs_threads
@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("geometry", DIMS)
def test_watching_a_model_does_not_change_its_course(browser, family, geometry):
    spec = make_spec(family, geometry)
    page = browser(spec)
    page.ask("subscribe", traits=["kappa"], trait_values="kappa")
    page.ask("step", n=8)
    page.ask("inspect", node=1)
    page.ask("anatomy")
    page.ask("step", n=2)
    expected = build_model(spec, backend="fast" if page.session.fast else "numpy")
    for _ in range(10):
        expected.step()
    same_state(page.session.model, expected)

    info, frame, dims = page.synced["info"], page.frames[-1], tuple(np.atleast_1d(DIMS[geometry]))
    assert info["family"] == family and tuple(info["dims"]) == dims
    assert frame["step"] == 10 and page.series() == list(range(11))
    counts = frame["data"]["counts"]
    assert counts.shape == (*dims, 1, info["K"]) and counts.sum() == frame["series"]["values"]["cells"][-1]
    assert np.shape(info["c"]) == (info["velocitychannels"], len(dims))
    if info["identity_based"]:
        assert info["traits"] == ["kappa"]
        occupied = counts.sum(axis=(-2, -1)) > 0
        np.testing.assert_array_equal(np.isnan(frame["data"]["trait:kappa"]), ~occupied)
        assert frame["data"]["trait_values:kappa"].shape == (counts.sum(),)


def test_measurements_of_known_states():
    nodes = np.zeros((4, 4, 2, 5), dtype=bool)
    nodes[0, 0, 0, 0] = nodes[1, 1, 0, 0] = nodes[1, 1, 1, 0] = nodes[2, 2, 1, 4] = True  # three go right, one rests
    fields = {"oxygen": np.full((4, 4), 0.25), "way": np.ones((4, 4, 2))}
    model = build_model(ModelSpec(space=SpaceSpec(geometry="square", dims=(4, 4)),
                                  state=StateSpec(nodes=nodes, n_species=2, restchannels=1, fields=fields)))
    values = measure(model.lgca, fields)
    assert values == {"cells": 4, "cells:0": 2, "cells:1": 2, "occupied": 3 / 16, "moving": 0.75, "alignment": pytest.approx(1.0),
                      "field:oxygen": 0.25}
    labels = {item["name"]: item["label"] for item in describe_measures(values, ["go", None])}
    assert labels["cells:0"] == "go" and labels["cells:1"] == "type 2"


@pytest.mark.needs_threads
def test_a_changed_rule_goes_on_with_the_cells_that_are_there(browser):
    page = browser(make_spec())
    page.ask("step", n=4)
    before = Look(page.session.model.lgca).counts.copy()
    page.document["model"]["dynamics"]["operators"][0]["parameters"]["birth_rate"] = 1.0
    page.ask("sync", document=page.document)
    np.testing.assert_array_equal(Look(page.session.model.lgca).counts, before)
    expected = build_model(make_spec())
    for _ in range(4):
        expected.step()
    expected.reconfigure({"dynamics.operators[0].parameters.birth_rate": 1.0})
    page.ask("step", n=3)
    for _ in range(3):
        expected.step()
    same_state(page.session.model, expected)


@pytest.mark.needs_threads
@pytest.mark.parametrize("n_species", [1, 2])
@pytest.mark.parametrize("family", FAMILIES)
def test_a_drawing_becomes_the_start_of_the_document(browser, family, n_species):
    if n_species > 1 and FAMILIES[family].get("identity_based"):
        pytest.skip("identity-based models have one species")
    page = browser(make_spec(family, density=0.0, n_species=n_species, fields={"oxygen": np.zeros((6, 5)), "way": np.zeros((6, 5, 2))}))
    page.ask("subscribe", fields=["oxygen", "way"])
    page.ask("paint", tool="add", nodes=[0, 8, 8, 29], amount=3, species=n_species - 1, fresh=True)
    page.ask("paint", tool="field", nodes=[7], field="oxygen", value=0.1)
    page.ask("paint", tool="field", nodes=[7], field="way", value=[1, -2])
    drawn = page.frames[-1]["data"]
    taken = page.ask("capture", cells=True, fields=["oxygen", "way"])
    assert taken["count"] == drawn["counts"].sum() == 9 and taken["step"] == 0
    state = page.document["model"]["state"]
    state.update(nodes=taken["nodes"], density=None, initializer=None)
    state["fields"].update(taken["fields"])
    page.ask("step", n=3)
    assert page.ask("sync", document=page.document)["restarted"]
    again = page.frames[-1]
    assert again["step"] == 0 and np.array_equal(again["data"]["counts"], drawn["counts"])
    assert np.array_equal(again["data"]["field:way"], drawn["field:way"]) and page.assets.get(taken["fields"]["oxygen"])[1, 2] == 0.1
    page.ask("step", n=2)
    assert page.ask("capture", cells=False)["nodes"] is None


def _snapshot_spec(family):
    operators = [{"name": "birth_death", "parameters": {"birth_rate": 0.2, "death_rate": 0.1}}, {"name": "random_walk"},
                 PDESpec(field="oxygen", diffusion=0.5, decay=0.1, solver="implicit")]
    return make_spec(family, fields={"oxygen": np.linspace(0, 1, 30).reshape(6, 5)}, operators=operators)


@pytest.mark.needs_threads
@pytest.mark.parametrize("family", FAMILIES)
def test_a_restored_state_goes_on_exactly_as_before(browser, family):
    page = browser(_snapshot_spec(family))
    page.ask("step", n=4)
    kept = page.ask("snapshot")
    page.ask("step", n=6)
    expected, values = _copy_model(page.session.model), page.session.history.copy()
    run = page.session.run_number
    for _ in range(2):  # a snapshot can be used again
        page.ask("paint", tool="erase", nodes=list(range(10)), species=None)
        page.frames.clear()
        answer = page.ask("restore", snapshot=kept["snapshot"])
        assert answer["step"] == 4 and page.frames[-1]["step"] == 4 and page.series() == [0, 1, 2, 3, 4]
        page.ask("step", n=6)
        same_state(page.session.model, expected)
        assert page.session.history.values == values.values
    assert page.session.run_number == run + 2
