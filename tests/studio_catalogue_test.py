"""The catalogue of biolgca Studio: every rule and parameter has an entry, and rules are put into words."""

import json
import re
from pathlib import Path

import pytest

from lgca.plugins import list_plugins
from lgca.studio import catalogue as module
from lgca.studio import gallery
from lgca.studio.catalogue import catalogue, check_blocks, describe_operators
from lgca.studio.documents import AssetStore

STATIC = Path(module.__file__).with_name("static")
# the editors that the interface has (docs/development/studio.md, "Catalogue")
TYPES = {"number", "integer", "boolean", "probability", "rates", "channels", "species_list", "field", "vector_field",
         "trait", "mutation", "choice", "json", "advection", "pde_boundary", "pde_cells", "reactions"}


@pytest.fixture(scope="module")
def shown():
    return catalogue()


def _rules_of_the_library():
    """The rules that belong to the library itself, not to an example, the zoo or a test."""
    return [info for info in list_plugins() if info.name in module.RULES or (
        "." not in info.name and not info.name.startswith(("legacy", "test")))]


def test_every_rule_of_the_library_is_described(shown):
    described = {rule["name"]: rule for rule in shown["rules"]}
    library = _rules_of_the_library()
    assert len(library) > 15
    for info in library:
        assert info.name in module.RULES, f"{info.name} has no entry in lgca/studio/catalogue.py"
        rule = described[info.name]
        assert rule["builtin"] and rule["title"] and rule["summary"], info.name
        assert rule["kind"] == info.operator_kind


def test_every_parameter_is_described_and_has_the_default_of_the_code(shown):
    described = {rule["name"]: rule for rule in shown["rules"]}
    for info in _rules_of_the_library():
        parameters = {parameter["name"]: parameter for parameter in described[info.name]["parameters"]}
        left_out = set(info.parameter_specs) ^ set(parameters)
        # every single cue takes sensed_species, but e.g. a signal is the same whoever senses it
        assert left_out <= {"sensed_species"}, info.name
        for name, spec in info.parameter_specs.items():
            if name in left_out:
                continue
            shown_one, where = parameters[name], f"{info.name}.{name}"
            assert shown_one["default"] == module._plain(spec.default), where
            assert shown_one["required"] == spec.required, where
            assert shown_one["label"] and shown_one["type"] in TYPES, where
            if isinstance(spec.default, (int, float)) and not isinstance(spec.default, bool) and "max" in shown_one:
                assert shown_one["min"] <= spec.default <= shown_one["max"], where


def test_starting_values_are_parameters_within_the_limits_of_their_sliders(shown):
    for rule in shown["rules"]:
        parameters = {parameter["name"]: parameter for parameter in rule.get("parameters", ())}
        for name, value in (rule.get("start") or {}).items():
            assert name in parameters, f"{rule['name']}.{name}"
            if isinstance(value, (int, float)) and "max" in parameters[name]:
                assert parameters[name]["min"] <= value <= parameters[name]["max"], f"{rule['name']}.{name}"


def test_rules_of_others_get_a_form_from_their_signature():
    from lgca import interaction

    @interaction(kind="birth_death", families=("classical", "nove"), name="test_studio.fading")
    def fading(state, death_rate=0.1, field="oxygen", only_resting=False, repeats=3):
        """Cells fade away.

        Parameters
        ----------
        repeats : int
            How often.
        """

    rule = next(rule for rule in catalogue()["rules"] if rule["name"] == "test_studio.fading")
    assert not rule["builtin"] and rule["group"] == "custom" and rule["summary"].startswith("Cells fade away.")
    parameters = {parameter["name"]: parameter for parameter in rule["parameters"]}
    assert {name: parameter["type"] for name, parameter in parameters.items()} == {
        "death_rate": "number", "field": "field", "only_resting": "boolean", "repeats": "number"}
    assert parameters["death_rate"]["max"] == 1 and parameters["repeats"]["default"] == 3


def test_groups_and_icons_exist(shown):
    icons = (STATIC / "js" / "icons.js").read_text(encoding="utf-8")
    known = set(re.findall(r"^\s*['\"]?([a-z0-9-]+)['\"]?\s*:", icons, re.MULTILINE))
    groups = {group["name"] for group in shown["groups"]}
    colours = (STATIC / "css" / "tokens.css").read_text(encoding="utf-8")
    for entry in (*shown["groups"], *shown["rules"]):
        assert entry["icon"] in known, f"{entry['name']}: icon {entry['icon']} is not in js/icons.js"
    for group in shown["groups"]:
        assert group["color"].removeprefix("var(").removesuffix(")") in colours
    assert {rule["group"] for rule in shown["rules"]} <= groups


def test_the_catalogue_is_json(shown):
    assert json.loads(json.dumps(shown, allow_nan=False)) == shown


def test_blocks_are_checked_and_put_into_words():
    program = [{"block": "die", "p": {"block": "parameter", "name": "r_d"}}]
    answer = check_blocks({"kind": "rule", "program": program, "values": {"r_d": 0.1}, "document": None})
    assert answer["ok"] and answer["operator"] == "blocks.birth_death"
    assert "dies with probability r_d" in answer["text"] and "remove_cells" in answer["python"]
    assert not check_blocks({"kind": "rule", "program": program, "values": {}})["ok"]
    assert not check_blocks({"program": [{"block": "nonsense"}]})["ok"]
    assert not check_blocks({"program": "nonsense"})["ok"]


def test_every_rule_of_the_examples_is_a_sentence():
    assets = AssetStore()
    for entry in gallery.gallery():
        document = gallery.document(entry["id"], assets)
        found = describe_operators(document)
        assert [one["id"] for one in found] == [operator["_id"] for operator in
                                                document["model"]["dynamics"]["operators"]]
        for one in found:
            assert re.fullmatch(r"\S.{8,}\.", one["summary"], re.DOTALL), (entry["id"], one["summary"])


def test_a_sentence_never_fails():
    document = {"model": {"state": {"n_species": 2}, "dynamics": {"operators": [
        {"_id": "a", "name": "birth_death", "parameters": {"birth_rate": {"cues": 3}, "species": "x"}},
        {"_id": "b", "name": "not.registered", "parameters": {"r": 1}},
        {"_id": "c", "type": "reorientation", "terms": [{"name": "unknown"}, {}]},
        {"_id": "d", "name": "blocks.birth_death", "parameters": {"program": [{"block": "?"}]}},
        {"_id": "e", "name": "phenotype_switch", "parameters": {"rates": [[0, None]]}}]}}}
    assert all(one["summary"] for one in describe_operators(document))
