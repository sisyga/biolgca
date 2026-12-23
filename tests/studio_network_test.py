"""The network of a model in biolgca Studio: what cell types and fields do to each other, read from the rules."""

import copy

import pytest

pytest.importorskip("tornado")
from lgca.studio import gallery
from lgca.studio.documents import AssetStore
from lgca.studio.network import network


def opened(identifier):
    return gallery.document(identifier, AssetStore())


def said(document):
    """The network in words: links as (from, text, to), with the type that cells become as a fourth word."""
    found = network(document)
    names = {node["id"]: node["name"] for node in found["nodes"]}
    links = {(names[link["from"]], link["text"], names[link["to"]], *([names[link["into"]]] if "into" in link else []))
             for link in found["links"] if not link["off"]}
    return links, {node["name"]: [item["text"] for item in node["does"] if not item["off"]] for node in found["nodes"]}


def with_rules(document, *rules):
    document["model"]["dynamics"]["operators"] = [{"_id": f"t{i}", **rule} for i, rule in enumerate(rules)]
    return document


EXAMPLES = [example["id"] for example in gallery.gallery()]


@pytest.mark.parametrize("identifier", EXAMPLES)
def test_every_example_has_a_network(identifier):
    document = opened(identifier)
    before = copy.deepcopy(document)
    found = network(document)
    assert document == before
    nodes = {node["id"] for node in found["nodes"]}
    rules = {rule["_id"] for rule in document["model"]["dynamics"]["operators"]}
    assert len(nodes) == len(found["nodes"]) and {f"field:{name}" for name in document["model"]["state"].get("fields") or {}} <= nodes
    shown = found["links"] + [item for node in found["nodes"] for item in node["does"]]
    assert {item["rule"] for item in shown} == rules  # every rule is somewhere
    for link in found["links"]:
        assert {link["from"], link["to"]} <= nodes and link["kind"] in ("change", "influence") and link["sign"] in (-1, 0, 1)
        if "into" in link:  # it acts on a change that is there
            assert any((one["from"], one["to"], one["kind"]) == (link["to"], link["into"], "change") for one in found["links"])


def test_an_epidemic_in_blocks():
    document = opened("start:epidemic")
    links, _ = said(document)
    assert links == {("susceptible", "become", "infected"), ("infected", "trigger", "susceptible", "infected"),
                     ("infected", "become", "recovered")}
    values = document["model"]["dynamics"]["operators"][0]["parameters"]["values"]
    assert values["forgetting"] == 0
    values["forgetting"] = 0.01
    assert said(document)[0] - links == {("recovered", "become", "susceptible")}


def test_cells_and_a_field_that_act_on_each_other():
    links, does = said(opened("start:quorum_sensing"))
    assert links == {("dark cells", "release", "signal"), ("glowing cells", "release", "signal"),
                     ("dark cells", "become", "glowing cells"), ("signal", "triggers", "dark cells", "glowing cells"),
                     ("glowing cells", "become", "dark cells"), ("signal", "holds back", "glowing cells", "dark cells")}
    assert does["signal"] == ["spreads", "decays"]
    links, does = said(opened("start:spheroid"))
    assert links == {("living cells", "use up", "oxygen"), ("oxygen", "promotes division", "living cells"),
                     ("living cells", "become", "dead cells"), ("oxygen", "holds back", "living cells", "dead cells")}
    assert does["dead cells"] == []


def test_the_sign_of_a_strength_turns_the_link_around():
    document = with_rules(opened("start:cell_sorting"), {"name": "s", "type": "reorientation", "parameters": {}, "terms": [
        {"name": "aggregation", "beta": 1.0, "species": 0, "sensed_species": 1},
        {"name": "aggregation", "beta": -1.0, "species": 1, "sensed_species": 0},
        {"name": "polar_alignment", "beta": 0.0, "species": 0, "sensed_species": 0}]})
    found = network(document)["links"]
    assert [(link["from"], link["to"], link["text"], link["sign"], link["off"]) for link in found] == [
        ("cells:1", "cells:0", "attract", 1, False), ("cells:0", "cells:1", "repel", -1, False), ("cells:0", "cells:0", "align", 1, True)]


BLOCKS = {
    "a product falls with what is subtracted": (
        {"block": "die", "species": 0, "p": {"block": "arithmetic", "op": "-", "a": 1.0, "b": {"block": "field", "field": "signal"}}},
        ("signal", "protects", "cells")),
    "a condition counts for what is in it": (
        {"block": "if", "condition": {"block": "compare", "op": "<", "a": {"block": "field", "field": "signal"}, "b": 0.5},
         "then": [{"block": "divide", "species": 0, "p": 0.1}], "otherwise": []}, ("signal", "holds back division", "cells")),
    "otherwise is the opposite": (
        {"block": "if", "condition": {"block": "compare", "op": "<", "a": {"block": "field", "field": "signal"}, "b": 0.5},
         "then": [], "otherwise": [{"block": "divide", "species": 0, "p": 0.1}]}, ("signal", "promotes division", "cells")),
    "cells change a field": (
        {"block": "change_field", "field": "signal", "by": {"block": "arithmetic", "op": "*", "a": -0.1, "b": {
            "block": "count", "species": None, "where": "here"}}}, ("cells", "use up", "signal")),
    "a cue follows a gradient": (
        {"block": "choose_direction", "species": None, "cues": [
            {"block": "cue_along", "vector": {"block": "field_gradient", "field": "signal"}, "strength": -2.0}]},
        ("signal", "repels", "cells")),
}


@pytest.mark.parametrize("name", BLOCKS)
def test_blocks_are_read(name):
    block, link = BLOCKS[name]
    document = with_rules(opened("start:chemotaxis"), {"name": "blocks.birth_death", "parameters": {
        "title": "Mine", "program": [block], "values": {}, "ranges": {}}})
    assert said(document)[0] == {link}


def test_a_rule_that_is_switched_off_is_left_out():
    document = opened("start:quorum_sensing")
    for rule in document["model"]["dynamics"]["operators"]:
        rule["_muted"] = True
    found = network(document)
    assert found["links"] == [] and [node["does"] for node in found["nodes"]] == [[], [], []]


@pytest.mark.parametrize("identifier", EXAMPLES[:16])
@pytest.mark.parametrize("odd", [None, "x", -1, 7, [], {}, [[1]], {"block": "?"}, float("nan")], ids=str)
def test_odd_values_do_not_fail(identifier, odd):
    """A half-written rule still has a place in the network."""
    document = opened(identifier)
    for rule in document["model"]["dynamics"]["operators"]:
        for name in list(rule.get("parameters") or {}):
            changed = copy.deepcopy(document)
            target = next(one for one in changed["model"]["dynamics"]["operators"] if one["_id"] == rule["_id"])
            target["parameters"][name] = odd
            network(changed)
        for key in ("terms", "parameters"):
            if key in rule:
                changed = copy.deepcopy(document)
                next(one for one in changed["model"]["dynamics"]["operators"] if one["_id"] == rule["_id"])[key] = odd
                network(changed)
