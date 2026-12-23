"""The guided lessons: every step can be done, and what the texts say about the models is true."""

import copy
import json
import re
from pathlib import Path

import numpy as np
import pytest

from lgca import blocks
from lgca.model import build_model
from lgca.studio import catalogue, course, documents, export, frames

IDS = [entry["id"] for entry in course.lessons()]
STATIC = Path(course.__file__).with_name("static")
DOCUMENT_ACTIONS = ("add_rule", "remove_rule", "own_rule", "program", "parameter", "set")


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


def run(document, steps, seed=1, every=1):
    """The measurements of a run, one row per ``every`` steps."""
    spec, _ = documents.spec_from_document(document, documents.AssetStore(), seed=seed)
    model, fields, rows = build_model(spec), tuple(document["model"]["state"]["fields"]), []
    for step in range(steps + 1):
        if step:
            model.step()
        if step % every == 0:
            rows.append(frames.measure(model.lgca, fields=fields))
    return rows, model.lgca


def test_the_list_and_the_order():
    entries = course.lessons()
    assert IDS == ["first_model", "own_interaction", "follow_signal", "go_or_grow", "evolution", "to_python"]
    for entry in entries:
        assert 5 <= entry["minutes"] <= 10 and entry["learn"] and entry["steps"] >= 8
    with pytest.raises(documents.DocumentError, match="no lesson"):
        course.lesson("../examples/diffusion")


@pytest.mark.parametrize("identifier", IDS)
def test_steps_are_complete_and_can_be_done(identifier):
    """Every step with a condition has a way out; the model after every step builds, runs and has no faulty block."""
    lesson = course.lesson(identifier)
    for number, step in enumerate(lesson["steps"]):
        assert step["title"] and step["text"]
        assert ("question" in step) == ("answer" in step)
        if "check" in step:
            assert step["do"] and step["hint"] and step["where"], step["title"]
        if not any(name in action for action in step.get("do", ()) for name in DOCUMENT_ACTIONS):
            continue
        document = applied(lesson["document"], lesson["steps"][:number + 1])
        context = blocks.model_context(document["model"], studio=document["studio"])
        for rule in filter(own, document["model"]["dynamics"]["operators"]):
            parameters = rule["parameters"]
            answer = blocks.check(parameters["program"], values=parameters["values"], context=context)
            assert answer["ok"], (step["title"], answer["issues"])
            assert not parameters["program"] or not answer["issues"], (step["title"], answer["issues"])  # an empty rule warns
            assert not parameters["program"] or rule["name"] == answer["operator"], step["title"]
        run(document, 2)


def names_in(value, key):
    if isinstance(value, dict):
        for name, item in value.items():
            if name == key and isinstance(item, str):
                yield item
            yield from names_in(item, key)
    elif isinstance(value, list):
        for item in value:
            yield from names_in(item, key)


def test_the_page_knows_what_the_lessons_use():
    """Conditions, actions, blocks, rules and anchors that the files name exist."""
    checks, actions = ((STATIC / "js" / "lessons" / name).read_text(encoding="utf-8") for name in ("checks.js", "apply.js"))
    known = set(re.findall(r"^  (\w+)(?::|,|\(draft)", checks[checks.index("const KINDS"):], re.MULTILINE))
    can = set(re.findall(r"^  (?:async )?(\w+)(?::|\()", actions[actions.index("const CHANGES"):], re.MULTILINE))
    listing = catalogue.catalogue()
    types, rules = {block["type"] for block in listing["blocks"]["blocks"]}, {rule["name"] for rule in listing["rules"]}
    script = "".join(path.read_text(encoding="utf-8") for path in (STATIC / "js").rglob("*.js"))

    def conditions(check):
        inner = [*check.get("all", ()), *check.get("any", ()), *([check["no"]] if "no" in check else ())]
        return [check, *(one for item in inner for one in conditions(item))]

    for identifier in IDS:
        for step in course.lesson(identifier)["steps"]:
            for one in conditions(step["check"]) if "check" in step else ():
                assert next(iter(one)) in known, one
            for action in step.get("do", ()):
                assert next(iter(action)) in can, action
            assert set(names_in(step, "block")) <= types
            assert {*names_in(step, "add_rule"), *names_in(step.get("check", {}), "rule")} <= rules | {"blocks"}
            for anchor in re.findall(r'data-tour=\\"([\w-]+)\\"', json.dumps(step)):
                assert f'data-tour="{anchor}"' in script, anchor


def test_lesson_1_order_appears_and_breaks_down():
    aligned = after("first_model", "Let cells align instead")
    assert run(aligned, 120)[0][-1]["alignment"] > 0.6
    weak = applied(aligned, [{"do": [{"parameter": "beta", "value": 0.3}]}])
    assert np.mean([row["alignment"] for row in run(weak, 120)[0][-40:]]) < 0.15
    medium = applied(aligned, [{"do": [{"parameter": "beta", "value": 0.5}]}])
    assert np.mean([row["alignment"] for row in run(medium, 200)[0][-40:]]) > 0.4


def test_lesson_2_carrying_capacity():
    """The run settles where the full mean-field equation says, below the simple one; the limit of survival too."""
    grown = after("own_interaction", "Let cells die")
    values = next(rule for rule in grown["model"]["dynamics"]["operators"] if own(rule))["parameters"]["values"]
    birth, death = values["r_b"], values["r_d"]
    exact = 1 - 6 / 5 * death / (birth * (1 - death))
    assert exact == pytest.approx(0.68, abs=0.005) and 1 - death / birth == pytest.approx(0.75)
    measured = np.mean([row["cells"] for row in run(grown, 160)[0][-60:]]) / 9600
    assert measured == pytest.approx(exact, abs=0.02)
    treated = applied(grown, [{"do": [{"parameter": "r_d", "value": 0.15}]}])
    assert run(treated, 200)[0][-1]["cells"] < 60


def test_lesson_3_a_band_travels():
    document, still = after("follow_signal", "Let the cells eat"), after("follow_signal", "Follow the nutrient")
    greedy = after("follow_signal", "Greedy cells")

    def ahead(document, steps=120):
        """Cells beyond the middle of the strip."""
        lgca = run(document, steps)[1]
        return int(np.asarray(lgca.cell_density[lgca.nonborder])[40:].sum())

    band, few, none = ahead(document), ahead(greedy), ahead(still)
    assert none == 0 and band > 200 and 20 < few < 0.75 * band


def test_lesson_4_the_middle_invades_fastest():
    document = after("go_or_grow", "Name the numbers")

    def occupied(steepness):
        changed = applied(document, [{"do": [{"parameter": "steepness", "value": steepness}]}])
        return np.mean([run(changed, 80, seed=seed, every=80)[0][-1]["occupied"] for seed in (1, 2)])

    slow, middle, sharp = occupied(-10), occupied(2), occupied(10)
    assert middle > 1.15 * slow and middle > 2 * sharp


def test_lesson_5_selection_needs_an_effect_and_turnover():
    neutral = run(after("evolution", "Make room"), 150)[0][-1]
    assert neutral["trait:r_b"] == pytest.approx(0.2, abs=0.01) and neutral["trait_sd:r_b"] > 0.04
    assert run(after("evolution", "Let the trait matter"), 300)[0][-1]["trait:r_b"] > 0.3
    frozen = run(after("evolution", "Without death"), 150)[0]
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
