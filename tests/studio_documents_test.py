"""Documents of biolgca Studio: patterns, files, the examples and the exported script."""

import ast
import copy
import io
import json
import sys
import zipfile

import matplotlib
import numpy as np
import pytest

from lgca.model import (
    ModelSpec,
    SpaceSpec,
    StateSpec,
    TimeSpec,
    build_model,
    load_model_spec,
    model_spec_to_json,
    save_model_spec,
)
from lgca.pipeline import InteractionPipelineSpec
from lgca.studio import documents, export, gallery
from lgca.studio.documents import (
    AssetStore,
    DocumentError,
    document_from_spec,
    open_file,
    spec_from_document,
)
from lgca.studio.frames import channel_counts
from lgca.studio.patterns import (
    lattice_of,
    pattern_of_field,
    similar_cells,
    similar_field,
)

DIMS = {"lin": [40], "square": [24, 30], "hex": [24, 30], "cubic": [10, 11, 12], "moore": [8, 9, 10]}


def document(geometry="hex", dims=None, boundary="periodic", operators=(), seed=1, studio=None, **state):
    return {"format": "biolgca-studio", "version": 1, "studio": studio or {}, "model": {
        "description": {"title": "Test", "details": "", "tags": []},
        "space": {"geometry": geometry, "dims": dims or DIMS[geometry], "boundary": boundary},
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


def run(spec, steps=10):
    model = build_model(spec)
    for _ in range(steps):
        model.step()
    return model.lgca


def same_run(first, second, steps=10):
    first, second = run(first, steps), run(second, steps)
    return np.array_equal(channel_counts(first), channel_counts(second))


# ------------------------------------------------------------------ patterns

@pytest.mark.parametrize("geometry", DIMS)
@pytest.mark.parametrize("family", ["classical", "nove", "ib", "nove_ib"])
def test_patterns_of_cells_fill_every_lattice_and_family(geometry, family):
    regions = [{"shape": "disc", "species": 0, "density": 2, "channels": "all", "radius": 0.3},
               {"shape": "rectangle", "species": 0, "density": 1, "channels": "velocity", "from": [0.1], "to": [0.4]},
               {"shape": "rectangle", "species": 0, "density": 0.5, "channels": [0, -1], "to": [0.2]}]
    regions[2]["channels"] = [0, 2 if geometry != "lin" else 1]
    made = document(geometry, nodes={"$pattern": "cells", "regions": regions}, operators=[{"name": "random_walk"}],
                    volume_exclusion=family in ("classical", "ib"), identity_based="ib" in family)
    lgca = run(spec_of(made), 2)
    assert channel_counts(lgca).sum() > 0


def test_a_disc_is_round_on_a_hexagonal_lattice():
    made = document("hex", [100, 100], nodes=cells(shape="disc", density=7, center=[0.5, 0.5], radius=0.2))
    x, y = np.nonzero(spec_of(made).state.nodes.any(axis=-1))
    across, along = np.ptp(x + 0.5 * (y % 2 == 0)), np.ptp(y) * np.sqrt(3) / 2
    assert across == pytest.approx(along, abs=1.5)
    assert across == pytest.approx(2 * 0.2 * 100 * np.sqrt(3) / 2, abs=1.5)  # a fraction of the shorter side


def test_a_disc_goes_across_the_edge_of_a_periodic_lattice_only():
    corner = cells(shape="disc", density=5, center=[0, 0], radius=0.2)
    around = spec_of(document("square", nodes=corner)).state.nodes.any(axis=-1)
    inside = spec_of(document("square", boundary="reflecting", nodes=corner)).state.nodes.any(axis=-1)
    assert around[-1, -1] and around[0, 0]
    assert inside[0, 0] and not inside[-1, -1]


def test_the_smallest_disc_is_one_node():
    made = document("square", nodes=cells(shape="disc", density=5, center=[0.5, 0.5], radius=0))
    assert spec_of(made).state.nodes.any(axis=-1).sum() == 1


def test_the_density_of_a_pattern_is_met():
    for volume_exclusion in (True, False):
        made = document("hex", [80, 80], volume_exclusion=volume_exclusion, restchannels=2,
                        nodes=cells(shape="rectangle", density=3, to=[0.5, 1]))
        nodes = spec_of(made).state.nodes
        assert nodes[:40].sum(axis=-1).mean() == pytest.approx(3, rel=0.03)
        assert nodes[40:].sum() == 0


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


def test_cells_spread_evenly_are_the_density_of_the_model():
    made = document(nodes=cells(density=2))
    spec = spec_of(made)
    assert spec.state.nodes is None and spec.state.density == 2
    assert same_run(spec, spec_of(document(density=2)))
    two = {"$pattern": "cells", "regions": [{"species": 1, "density": 1}, {"species": 0, "density": 1}]}
    assert spec_of(document(nodes=two, n_species=2)).state.density == 2
    two["regions"][0]["density"] = 2
    assert spec_of(document(nodes=two, n_species=2)).state.density is None


def test_patterns_follow_the_seed():
    made = document(nodes=cells(shape="disc", density=3, radius=0.4), seed=5)
    nodes = [spec_from_document(made, AssetStore(), seed=seed)[0].state.nodes for seed in (None, 5, 6)]
    assert np.array_equal(nodes[0], nodes[1])
    assert not np.array_equal(nodes[1], nodes[2])


@pytest.mark.parametrize("geometry", DIMS)
def test_patterns_of_fields_have_the_shape_of_the_lattice(geometry):
    fields = {"slope": {"$pattern": "gradient", "axis": 0, "from": 1, "to": 3}, "noise": {"$pattern": "noise"},
              "spot": {"$pattern": "spot", "width": 0.3, "height": 2, "base": 1}, "stripes": {"$pattern": "stripes"},
              "even": {"$pattern": "constant", "value": 4}, "upwards": {"$pattern": "direction", "angle": 90},
              "outwards": {"$pattern": "radial"}, "around": {"$pattern": "vortex"}}
    made = document(geometry, density=1, fields=fields)
    found, dims = spec_of(made).state.fields, tuple(DIMS[geometry])
    assert all(found[name].shape == dims for name in ("slope", "noise", "spot", "stripes")) and found["even"] == 4
    assert all(found[name].shape == (*dims, len(dims)) for name in ("upwards", "outwards", "around"))
    assert found["slope"][0].max() == 1 and found["slope"][-1].min() == 3
    assert 1 <= found["spot"].min() and 2.6 < found["spot"].max() <= 3
    build_model(spec_of(made))


@pytest.mark.parametrize("state, words", [
    ({"nodes": cells(density=9)}, "do not fit"),
    ({"nodes": cells(species=1)}, "cell type 2"),
    ({"nodes": cells(channels="rest"), "restchannels": 0}, "no rest channels"),
    ({"nodes": cells(shape="star")}, "Unknown shape"),
    ({"nodes": cells(density="many")}, "must be a number"),
    ({"density": 1, "fields": {"signal": {"$pattern": "tartan"}}}, "no pattern"),
    ({"nodes": {"$array": "missing"}}, "Open its file"),
])
def test_what_does_not_work_is_explained(state, words):
    with pytest.raises(DocumentError, match=words):
        spec_of(document(**state))


def test_cells_painted_for_another_lattice_are_refused_with_a_reason():
    assets = AssetStore()
    made = document("hex", nodes=assets.put(np.zeros((24, 30, 7), dtype=bool)))
    spec_of(made, assets)
    made["model"]["space"]["dims"] = [24, 31]
    with pytest.raises(DocumentError, match="24 × 30"):
        spec_of(made, assets)


# ------------------------------------------------------------------ rules and models

def test_muted_rules_and_marks_of_the_interface_stay_out_of_the_model():
    made = document(density=1, operators=[{"name": "random_walk", "_muted": True},
                                          {"name": "birth_death", "_label": "Growth", "parameters": {"birth_rate": 0.1}}])
    spec, ids = spec_from_document(made, AssetStore())
    assert ids == ["r1"] and len(spec.dynamics.operators) == 1
    assert "_" not in {key[0] for key in spec.dynamics.operators[0]}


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


def test_simple_arrays_become_patterns_that_can_be_edited():
    nodes = np.zeros((20, 20, 5), dtype=bool)
    nodes[5:10, 5:15, 4] = True
    spec = ModelSpec(space=SpaceSpec(geometry="square", dims=(20, 20)), time=TimeSpec(seed=1),
                     state=StateSpec(nodes=nodes, restchannels=1, fields={"s": np.linspace(0, 1, 20)[:, None] * np.ones((20, 20))}))
    state = document_from_spec(spec, AssetStore())["model"]["state"]
    assert state["nodes"]["$pattern"] == "cells" and state["fields"]["s"]["$pattern"] == "gradient"
    again = spec_of(document_from_spec(spec, AssetStore()))
    assert np.array_equal(again.state.nodes, nodes) and np.array_equal(again.state.fields["s"], spec.state.fields["s"])


# ------------------------------------------------------------------ files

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


def test_a_model_file_runs_unchanged(tmp_path):
    assets = AssetStore()
    made = painted(assets)
    name, data = export.model_file(made, assets)
    (tmp_path / name).write_bytes(data)
    spec = load_model_spec(tmp_path / name)
    assert same_run(spec, spec_of(made, assets))
    assert len(spec.dynamics.operators) == 1 and b"_id" not in data and b"$pattern" not in data
    assert same_run(spec, spec_of(open_file(name, data, (other := AssetStore())), other))


def test_yaml_and_zip_files_can_be_opened(tmp_path):
    assets = AssetStore()
    spec = spec_of(painted(assets), assets)
    path = save_model_spec(spec, tmp_path / "model.json")
    with pytest.raises(DocumentError, match="zip"):
        open_file("model.json", path.read_bytes(), AssetStore())
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for file in tmp_path.iterdir():
            archive.write(file, f"folder/{file.name}")
    assert same_run(spec, spec_of(open_file("model.zip", buffer.getvalue(), assets), assets))
    pytest.importorskip("yaml")
    simple = spec_of(document(density=1, operators=[{"name": "random_walk"}]))
    save_model_spec(simple, tmp_path / "model.yaml")
    assert same_run(simple, spec_of(open_file("model.yaml", (tmp_path / "model.yaml").read_bytes(), AssetStore())))


@pytest.mark.parametrize("name, data, words", [
    ("a.py", b"import os", "would run them"),
    ("a.npz", b"PK", "only the arrays"),
    ("a.json", b"{", "damaged"),
    ("a.json", b"[1, 2]", "holds no biolgca model"),
    ("a.json", b"{}", "section “model” is missing"),
    ("a.json", b"\xff\xfe\x00", "no text file"),
    ("a.zip", b"PK\x03\x04 nonsense", "zip file"),
    ("a.json", b'{"format": "biolgca-studio", "version": 99, "model": {}}', "newer version"),
    ("a.json", b'{"format": "biolgca-studio", "version": 1, "model": 3}', "damaged"),
    ("a.json", b'{"schema_version": 1, "model": {"dynamics": {"operators": [{"name": "no_such_rule"}]}}}',
     "rule “no_such_rule”"),
])
def test_files_that_are_no_model_are_explained(name, data, words):
    with pytest.raises(DocumentError, match=words):
        open_file(name, data, AssetStore())


def test_yaml_files_cannot_run_code():
    pytest.importorskip("yaml")
    with pytest.raises(DocumentError):
        open_file("a.yaml", b"model: !!python/object/apply:os.getcwd []", AssetStore())


def test_a_changed_project_is_refused():
    assets = AssetStore()
    content = json.loads(export.project_file(painted(assets), assets)[1])
    for entry in content["arrays"].values():
        entry["shape"] = entry["shape"][::-1]
    with pytest.raises(DocumentError, match="damaged"):
        open_file("a.biolgca.json", json.dumps(content).encode(), AssetStore())


# ------------------------------------------------------------------ the script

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
    return space["run_model"](space["build_spec"](), showprogress=False).lgca


SCRIPTS = ["start:epidemic", "start:traffic_jam", "start:tumour_3d", "start:slime_mould", "start:evolution",
           "start:quorum_sensing", "start:cell_sorting", "start:chemotaxis", "example:contact_guidance",
           "example:custom_rest_or_align", "example:tumour_spheroid", "zoo:jamming", "zoo:mutational_meltdown",
           "zoo:phenotypic_plasticity"]


@pytest.mark.parametrize("identifier", SCRIPTS)
def test_the_script_gives_the_same_run(identifier, monkeypatch):
    assets = AssetStore()
    made = gallery.document(identifier, assets)
    made["model"]["time"]["steps"] = 5
    plot = identifier in ("start:traffic_jam", "start:tumour_3d", "example:contact_guidance")
    lgca = script_run(made, assets, monkeypatch, plot)
    expected = run(spec_of(made, assets), 5)
    assert np.array_equal(channel_counts(lgca), channel_counts(expected))
    for name in made["model"]["state"]["fields"]:
        assert np.array_equal(getattr(lgca, name), getattr(expected, name)), name


def test_the_script_of_painted_cells_and_strange_names(monkeypatch):
    assets = AssetStore()
    made = painted(assets)
    made["model"]["description"].update(title='A """ title \\', details='print("""\\')
    made["studio"]["species"][0]["name"] = "cells\nimport nonsense"
    made["model"]["state"]["fields"]["seed"] = {"$pattern": "spot"}
    made["model"]["dynamics"]["operators"][0]["_label"] = "walk\nraise SystemExit"
    lgca = script_run(made, assets, monkeypatch, plot=True)
    assert np.array_equal(channel_counts(lgca), channel_counts(run(spec_of(made, assets), 10)))


def test_the_script_imports_the_rules_of_the_user(tmp_path, monkeypatch):
    (tmp_path / "rules_of_a_student.py").write_text(
        "from lgca import interaction, reorientation_term\n\n"
        "@interaction(kind='reorientation', families='classical', name='student.turn')\n"
        "def turn(state):\n    state.shuffle_cells()\n\n"
        "@reorientation_term(coupling='channels', name='student.cue')\n"
        "def cue(state):\n    return state.flux @ state.c\n")
    monkeypatch.syspath_prepend(tmp_path)
    __import__("rules_of_a_student")
    assets = AssetStore()
    made = gallery.document("start:flocking", assets)
    made["model"]["time"]["steps"] = 5
    for rules in ([{"_id": "r0", "name": "student.turn"}],
                  [{"_id": "r0", "type": "reorientation", "terms": [{"name": "student.cue", "beta": 1.0}]}]):
        made["model"]["dynamics"]["operators"] = rules
        assert "\nimport rules_of_a_student\n" in export.python_script(made, assets)[1].decode()
    monkeypatch.setattr("rules_of_a_student.cue.module", "__main__")
    assert "The rule student.cue was defined in a notebook" in export.python_script(made, assets)[1].decode()
    assert np.array_equal(channel_counts(script_run(made, assets, monkeypatch)), channel_counts(run(spec_of(made, assets), 5)))


HOSTILE = ['"); PWNED(); ("', "\n    PWNED()\n", '"""\nPWNED()\n"""', "\'\'\'\nPWNED()\n\'\'\'", '\\"); PWNED(); #', "\\", "a\rPWNED()", "a\u2028PWNED()",
           "a\x00PWNED()", "x=PWNED(), y", "x: PWNED()", "{PWNED()}", "a\ud83d", "zip", "coding: rot13", ""]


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
    del rule["parameters"]["values"][text]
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
    ("a.json", lambda: model_text(nodes={"__ndarray__": [1, 2], "dtype": "S1000000000", "shape": [2]}).encode(), "arrays of numbers"),
    ("a.json", lambda: model_text(restchannels=10 ** 9).encode(), "too many"),
    ("a.biolgca.json", lambda: json.dumps({"format": "biolgca-studio", "model": {}, "arrays": [1]}).encode(), "damaged"),
])
def test_hostile_files_are_refused(name, data, words, monkeypatch, capsys):
    monkeypatch.setattr("lgca.studio.documents.MAX_UNPACKED", 10 ** 6)
    with pytest.raises(DocumentError, match=words):
        documents.open_file(name, data(), AssetStore())
    assert "PWNED" not in capsys.readouterr().out


@pytest.mark.parametrize("dims", [[0, 5], [-3, 5], ["a", 5], "ab", [2.5, 5], [None, 5], [float("inf"), 5], [True, 5], [10 ** 30, 5]])
def test_sizes_that_are_none_are_explained(dims):
    with pytest.raises(DocumentError, match="size of the lattice must be a whole number|axes, but|too large"):
        spec_of(document("square", dims))


# ------------------------------------------------------------------ the gallery

def test_the_gallery_lists_what_can_be_opened():
    entries = gallery.gallery()
    assert [*dict.fromkeys(entry["group"] for entry in entries)] == ["Start here", "More examples", "Published models"]
    assert len({entry["id"] for entry in entries}) == len(entries)
    for entry in entries:
        assert entry["title"] and entry["question"].endswith("?") and not entry["title"].endswith("example")
        assert entry["level"] in ("beginner", "intermediate", "advanced") and entry["geometry"] in DIMS
    assert {name for name in gallery.EXAMPLES} == {entry["id"].partition(":")[2] for entry in entries
                                                   if entry["id"].startswith("example:")}
    published = [entry for entry in entries if entry["group"] == "Published models"]
    assert {name for name in gallery.PUBLISHED_MODELS} == {entry["id"].partition(":")[2] for entry in published}
    assert sum(bool(entry["doi"]) for entry in published) >= 5
    with pytest.raises(DocumentError):
        gallery.document("start:nothing", AssetStore())


@pytest.mark.parametrize("entry", gallery.gallery(), ids=lambda entry: entry["id"])
def test_every_example_runs(entry):
    assets = AssetStore()
    made = json.loads(json.dumps(gallery.document(entry["id"], assets)))
    untouched = copy.deepcopy(made)
    spec, ids = spec_from_document(made, assets)
    assert made == untouched and len(ids) == len(spec.dynamics.operators)
    lgca = run(spec, 2)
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


def test_model_spec_json_of_an_example_opens():
    assets = AssetStore()
    spec = gallery.load("example:alignment")
    assert same_run(spec, spec_of(open_file("x.json", model_spec_to_json(spec).encode(), assets), assets))
