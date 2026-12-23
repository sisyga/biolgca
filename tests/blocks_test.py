"""Rules made of blocks: checked programs run as the Python code they stand for, in every model family."""

import ast
import copy
import json
import math
import pickle
import random
import re

import numpy as np
import pytest

from lgca import blocks
from lgca.blocks import (
    ProgramError,
    catalogue,
    check,
    compile_program,
    describe,
    kind_of,
    model_context,
    operator_name,
    to_python,
)
from lgca.blocks.catalogue import BLOCKS, COUNTED, FAMILIES, LABELLED
from lgca.blocks.words import many_cells, one_cell, with_article
from lgca.lattice_state import LatticeState
from lgca.model import (
    ModelSpec,
    SpaceSpec,
    StateSpec,
    TimeSpec,
    build_model,
    model_spec_from_json,
    model_spec_to_json,
    run_model,
    save_model_spec,
)
from lgca.pipeline import (
    InteractionPipelineSpec,
    ReorientationSpec,
    ReorientationTermSpec,
)
from lgca.plugins import describe_plugin
from lgca.study import sweep, vary
from lgca.testing import check_interaction

DIMS = {"lin": (30,), "square": (8, 7), "hex": (8, 8), "cubic": (4, 5, 4), "moore": (4, 4, 4)}
TEMPLATES = {template["id"]: template for template in catalogue()["templates"]}


# ------------------------------------------------------------------ programs and models

def b(type_, **arguments):
    return {"block": type_, **arguments}


def par(name):
    return b("parameter", name=name)


def calc(a, op, other):
    return b("arithmetic", a=a, op=op, b=other)


def compare(a, op, other):
    return b("compare", a=a, op=op, b=other)


def count(species=None, channels="all", where="here"):
    return b("count", species=species, channels=channels, where=where)


def when(condition, then, otherwise=()):
    return b("if", condition=condition, then=then, otherwise=otherwise)


def model(operators, family="classical", geometry="square", n_species=1, steps=4, seed=3, dims=None, density=None,
          restchannels=None, fields=None, traits=None, capacity=None, nodes=None):
    dims = DIMS[geometry] if dims is None else dims
    identity, exclusion = family in LABELLED, family in ("classical", "ib")
    if restchannels is None:
        restchannels = 1 if family == "nove_ib" else 2
    if density is None and nodes is None:  # a full node of the Moore lattice has too many states for the sampler
        density = 0.5 if geometry == "moore" else 2.0
    return ModelSpec(
        space=SpaceSpec(geometry=geometry, dims=dims),
        state=StateSpec(density=density, nodes=nodes,
                        restchannels=restchannels, volume_exclusion=exclusion, identity_based=identity,
                        n_species=n_species, capacity=capacity, fields=fields or {}, traits=traits or {}),
        time=TimeSpec(steps=steps, seed=seed),
        dynamics=InteractionPipelineSpec(operators=list(operators), propagation="none"))


def rule(program, values=None, title=""):
    return {"name": operator_name(program), "parameters": {"title": title, "program": program, "values": values or {}}}


def cue(program, values=None, beta=1.0):
    return ReorientationTermSpec("blocks.cue", beta=beta, parameters={"program": program, "values": values or {}})


def counts_of(result):
    lgca = getattr(result, "lgca", result)
    return LatticeState(lgca).counts.copy()


def final_state(spec):
    """What a run ends with: cells, labels and traits, and fields."""
    lgca = run_model(spec, showprogress=False).lgca
    state = LatticeState(lgca)
    found = {"counts": state.counts.copy(), **{name: state.field(name).copy() for name in spec.state.fields}}
    if state.identity_based:
        order = np.lexsort((state.cells.label,))
        found.update(node=state.cells.index[order], channel=state.cells.channel[order], label=state.cells.label[order],
                     **{name: np.asarray(state.cells[name])[order] for name in spec.state.traits})
    return found


def assert_same_run(first, second):
    first, second = final_state(first), final_state(second)
    assert first.keys() == second.keys()
    for name in first:
        np.testing.assert_array_equal(first[name], second[name], err_msg=name)


def pasted(source):
    """The rule that a source defines when it is pasted into a script."""
    namespace = {"__name__": "a_script"}
    exec(compile(source, "a_script", "exec"), namespace)  # noqa: S102 - the source is what is tested
    name = re.search(r"^def (\w+)\(", source, re.MULTILINE)[1]
    return namespace[name]


def context(family="classical", n_species=1, restchannels=1, dimensions=2, fields=("signal",), traits=("r_b",)):
    return {"family": family, "n_species": n_species, "restchannels": restchannels, "dimensions": dimensions,
            "fields": {**dict.fromkeys(fields, "scalar"), "flow": "vector"},
            "traits": list(traits) if family in LABELLED else []}


def template_model(template, family, geometry="hex", operator=None, steps=4, restchannels=None):
    needs = template["needs"]
    dims = DIMS[geometry]
    rng = np.random.default_rng(1)
    parameters = {"title": template["title"], "program": template["program"], "values": template["values"],
                  "ranges": template["ranges"]}
    if operator is None:
        operator = (ReorientationSpec(terms=[ReorientationTermSpec("blocks.cue", parameters=parameters)])
                    if template["kind"] == "cue" else
                    {"name": operator_name(template["program"]), "parameters": parameters})
    if restchannels is None:
        restchannels = max(1, needs["restchannels"])
    return model([operator], family, geometry, n_species=needs["n_species"], steps=steps, restchannels=restchannels,
                 fields={name: rng.uniform(0, 2, dims) for name in needs["fields"]}, traits=needs["traits"])


# ------------------------------------------------------------------ the catalogue

def test_the_catalogue_is_data_that_describes_itself():
    data = catalogue()
    assert json.loads(json.dumps(data)) == data
    categories = {category["name"] for category in data["categories"]}
    for block in data["blocks"]:
        names = [argument["name"] for argument in block["arguments"]]
        assert sorted(re.findall(r"%(\w+)", block["message"])) == sorted(names), block["type"]
        assert block["category"] in categories and block["help"].endswith((".", "ⁿ).")), block["type"]
        assert block["shape"] in ("statement", "value") and set(block["families"]) <= set(FAMILIES)
        assert (block["output"] is None) == (block["shape"] == "statement")
        for argument in block["arguments"]:
            if argument["type"] in ("choice", "channels"):
                assert argument["default"] in [option["value"] for option in argument["options"]]
    data["blocks"].clear()
    assert catalogue()["blocks"], "a copy that may be changed"


@pytest.mark.parametrize("name", sorted(BLOCKS))
def test_a_block_with_its_defaults_works_or_says_what_is_missing(name):
    """What the interface inserts: only the empty slots and the choices of a field or trait are left to fill in."""
    definition = BLOCKS[name]
    program = _around(name, b(name))
    family = definition["families"][0]
    issues = check(program, "cue" if definition["context"] == "cue" else "rule", {"rate": 0.5},
                   context(family, n_species=1 if family in LABELLED else 2))["issues"]
    allowed = r"A slot is empty|Choose a (field|trait|field with a direction)|does nothing yet|'if' is empty"
    assert [issue for issue in issues if issue["level"] == "error" and not re.search(allowed, issue["message"])] == []


def _around(name, block):
    """A program that contains ``block`` where it fits."""
    definition = BLOCKS[name]
    if definition["shape"] == "statement":
        return {"cue": [block], "rule": [block], "any": [block],
                "daughter": [b("divide_mutate", changes=[block])]}[definition["context"]]
    if definition["output"] == "vector":
        block = b("vector_length", vector=block)
    elif definition["output"] == "boolean":
        block = b("choose", condition=block)
    first = [b("remember", name="before")] if name == "variable" else []
    return [*first, b("die", p=block)]


# ------------------------------------------------------------------ kinds and checks

@pytest.mark.parametrize("program, kind", [
    ([], "field"),
    ([b("remember")], "field"),
    ([b("change_field", field="signal")], "field"),
    ([b("change_field", field="signal"), b("shuffle")], "reorientation"),
    ([b("choose_direction", cues=[b("cue_keep")])], "reorientation"),
    ([b("move"), b("set_trait", trait="r_b")], "phenotype_switch"),
    ([when(True, [when(False, [], [b("add_cells")])])], "birth_death"),
    ([when(True, [b("become")])], "phenotype_switch"),
    ([b("cue_keep")], "cue"),
    ([when(True, [when(False, [], [b("cue_keep")])])], "cue"),
    ("nonsense", "field"), ([None, 3, b("no_such_block")], "field"),
])
def test_the_kind_is_the_widest_thing_that_the_statements_do(program, kind):
    assert kind_of(program) == kind
    assert operator_name(program) == f"blocks.{kind}"


P = ["program", 0]


@pytest.mark.parametrize("program, model_, message, path", [
    ([b("dye")], {}, "Did you mean 'die'", P),
    ([3], {}, "not a block", P),
    ([b("die", probability=1)], {}, "no slot 'probability'; it has species, channels, p", P),
    ([b("die", p=None)], {}, "A slot is empty. Put a number", [*P, "p"]),
    ([b("die", p="0.1")], {}, "'0.1' is not a number", [*P, "p"]),
    ([b("die", p=math.nan)], {}, "is not a number", [*P, "p"]),
    ([b("die", p=True)], {}, "is a condition", [*P, "p"]),
    ([b("die", p=b("flux"))], {}, "This is a direction, but a number is needed", [*P, "p"]),
    ([b("die", p=b("shuffle"))], {}, "an action, not a value", [*P, "p"]),
    ([count()], {}, "a value, not an action", P),
    ([b("cue_keep")], {}, "fits only inside 'each cell chooses its channel anew", P),
    ([b("choose_direction", cues=[b("die")])], {}, "Only cues", [*P, "cues", 0]),
    ([b("daughter_set")], {}, "inside 'the daughter", P),
    ([b("die", p=par("r_d"))], {}, "parameter 'r_d' has no value yet", [*P, "p", "name"]),
    ([b("die", p=b("variable", name="n"))], {}, "used before it is remembered", [*P, "p"]),
    ([b("die", p=b("field", field="oxygen"))], {}, "The model has no field 'oxygen'. The model has: signal",
     [*P, "p", "field"]),
    ([b("die", p=b("field", field="flow"))], {}, "no field 'flow'", [*P, "p", "field"]),
    ([b("change_field", field="signal", by=b("vector_length", vector=b("vector_field", field="signal")))], {},
     "no field with a direction 'signal'", [*P, "by", "vector", "field"]),
    ([b("die", p=b("own_trait", trait="speed"))], {"family": "ib"}, "no trait 'speed'", [*P, "p", "trait"]),
    ([b("die", p=b("own_trait", trait="r_b"))], {}, "needs cells with an identity", [*P, "p"]),
    ([b("become")], {"family": "ib"}, "needs cells without an identity", P),
    ([b("become")], {}, "at least two cell types", P),
    ([b("die", species=2)], {"n_species": 2}, "only 2 cell types", [*P, "species"]),
    ([b("become", species=1, to=1)], {"n_species": 2}, "already are", [*P, "to"]),
    ([b("die", channels="rest")], {"restchannels": 0}, "no rest channels", P),
    ([b("rest_or_move")], {"restchannels": 0}, "no rest channels", P),
    ([b("divide", into="same")], {}, "The mother's channel is taken", [*P, "into"]),
    ([b("die", p=b("position", axis="z"))], {}, "no z axis", [*P, "p"]),
    ([b("choose_direction", cues=[b("cue_along", vector=b("rotate", vector=b("flux")))])], {"dimensions": 3},
     "two-dimensional", [*P, "cues", 0, "vector"]),
    ([b("change_field", field="signal", by=b("own_trait", trait="r_b"))], {"family": "ib"},
     "needs one value per node", [*P, "by"]),
    ([b("remember", value=count("own"))], {"n_species": 2}, "needs one value per node", [*P, "value"]),
    ([when(b("own_state_is"), [b("change_field", field="signal")])], {}, "must be about the node", [*P, "then", 0]),
    ([when(b("own_state_is"), [b("shuffle")])], {}, "choose together", [*P, "then", 0]),
    ([when(b("own_state_is"), [b("move", channels="all", to="velocity"), b("die")])], {}, "no longer known",
     [*P, "then", 1]),
    ([b("die", p=b("random_uniform", low=2, high=1))], {}, "lower limit (2) is above", [*P, "p", "low"]),
    ([b("die", p=b("hill", half=0))], {}, "must be above 0", [*P, "p", "half"]),
    ([b("die", p=b("random_normal", each="cell"))], {}, "or choose 'node'", [*P, "p"]),
    ([b("remember", name="class")], {}, "has a meaning in Python", [*P, "name"]),
    ([b("remember", name="state")], {}, "has a meaning in Python or biolgca", [*P, "name"]),
    ([b("remember", name="hill")], {}, "has a meaning in Python or biolgca", [*P, "name"]),
    ([b("remember", name="a b")], {}, "Use up to 40 letters", [*P, "name"]),
    ("die", {}, "must be a list of blocks", ["program"]),
])
def test_issues_say_what_to_do_and_where(program, model_, message, path):
    answer = check(program, context=context(**model_))
    errors = [issue for issue in answer["issues"] if issue["level"] == "error"]
    assert [issue["path"] for issue in errors if message in issue["message"]] == [path], errors
    assert not answer["ok"] and answer["python"] is None
    with pytest.raises(ProgramError) as error:
        to_python(program, context=context(**model_))
    assert error.value.issues == answer["issues"]


def test_warnings_do_not_stop_a_program():
    answer = check([b("die", p=1.5), when(True, [])], values={"unused": 1}, ranges={"unused": [1, 0]})
    assert answer["ok"] and answer["python"]
    messages = " ".join(issue["message"] for issue in answer["issues"])
    for part in ("1.5 counts as 1", "'if' is empty", "'unused' is not used", "the smaller one first"):
        assert part in messages
    assert check([])["ok"] and "does nothing yet" in check([])["issues"][0]["message"]


@pytest.mark.parametrize("values, message", [
    ({"class": 1}, "has a meaning in Python"), ({"x": "1"}, "must be a number"), ({"x": math.inf}, "must be a number"),
    ({"x": [1, 2]}, "must be a number"), ({3: 1}, "cannot be the name"), ({"": 1}, "cannot be the name"),
    ([1], "must map the names"),
])
def test_values_are_checked(values, message):
    issues = check([b("die")], values=values)["issues"]
    assert any(message in issue["message"] and issue["level"] == "error" for issue in issues), issues


def test_cues_cannot_be_named_like_the_settings_of_a_term():
    issues = check([b("cue_keep", strength=par("beta"))], "cue", {"beta": 1})["issues"]
    assert "is a setting of every cue" in issues[0]["message"]


JUNK = [None, True, 1, -3.5, math.nan, math.inf, 10 ** 400, "", "die", "\x00", [], {}, [[]], {"block": []},
        {"block": {"block": "die"}}, {"block": "die", "p": {"block": "die"}}, {1: 2}, object(), b"bytes", {"block": None},
        {"block": "if", "condition": [], "then": 3, "otherwise": "x"}, [None], np.float64(2), np.arange(3)]


def test_malformed_programs_never_raise():
    for junk in JUNK:
        for program in (junk, [junk], [b("die", p=junk)], [b("divide", into=junk, species=junk, channels=junk)],
                        [when(junk, junk, junk)], [b("divide_mutate", changes=junk)], [b("choose_direction", cues=[junk])],
                        [b("change_field", field=junk, by=junk)], [b("remember", name=junk)], [b("set_trait", trait=junk)]):
            for kind in ("rule", "cue"):
                for context_ in (None, context("ib"), context("nove", 2)):
                    answer = check(program, kind, context=context_)
                    assert answer["ok"] == (answer["python"] is not None)
            describe(program)
            blocks.fields_read(program)
        check([b("die")], values=junk, ranges=junk, title=junk)


def test_damaged_programs_never_raise():
    """Programs of the templates in which one part is replaced by something else."""
    generator = random.Random(1)

    def places(value):
        for key in list(value) if isinstance(value, dict) else range(len(value)) if isinstance(value, list) else ():
            yield value, key
            yield from places(value[key])

    for _ in range(300):
        template = copy.deepcopy(generator.choice(list(TEMPLATES.values())))
        parent, key = generator.choice(list(places(template["program"])))
        parent[key] = generator.choice([*JUNK, *(b(name) for name in BLOCKS)])
        answer = check(template["program"], template["kind"], template["values"], context("nove", 3), "Damaged")
        assert answer["ok"] == (answer["python"] is not None)


def test_programs_without_limits_are_refused_rather_than_followed(monkeypatch):
    # `json` follows a program recursively, which ends Python where the stack is small (in a browser)
    monkeypatch.setattr("lgca.blocks.compiler.json.dumps", lambda *args, **settings: pytest.fail("followed"))
    deep = 1
    for _ in range(500):  # freeing 5000 ends Python in a browser too
        deep = b("function", f="abs", a=deep)
    endless = [b("die")]
    endless[0]["p"] = endless
    for program, message in (([b("die", p=deep)], "nested too deeply"), (endless, "nested too deeply"),
                             ([b("die")] * 2000, "too many blocks")):
        answer = check(program)
        assert not answer["ok"] and message in answer["issues"][0]["message"]
        assert describe(program) == "" and kind_of(program) == "field"
        with pytest.raises(ProgramError, match=message):
            to_python(program)


# ------------------------------------------------------------------ the source

ATTACKS = ['x"); import os; os.abort(); ("', "x'''\"\"\"", "a\\", "a\nimport os", "\u2028import os", "{x}", "__import__('os')",
           "％s", "é ü 𝐱", '"""', "\\\"\"\"\nraise SystemExit\n\"\"\"", "#", "  ", "x" * 500]


@pytest.mark.parametrize("text", ATTACKS)
def test_names_and_titles_cannot_become_code(text):
    program = [b("change_field", field=text, by=b("own_trait", trait=text)), b("die")]
    check(program, title=text)
    # accepted names of fields stand in string literals and nowhere else; so does the title in the docstring
    answer = check([b("change_field", field=text), b("die", p=b("mean_trait", trait=text))], title=text)
    if answer["ok"]:
        tree = ast.parse(answer["python"])
        _assert_harmless(tree)
        strings = {node.value for node in ast.walk(tree) if isinstance(node, ast.Constant) and isinstance(node.value, str)}
        assert text in strings
    source = to_python([b("die")], title=text)
    tree = ast.parse(source)
    _assert_harmless(tree)
    assert [type(node).__name__ for node in tree.body][-1] == "FunctionDef" and len(tree.body[-1].body) == 2
    for name in ("remember", "variable", "parameter"):
        issues = check([b(name, name=text)] if name == "remember" else [b("die", p=b(name, name=text))],
                       values={text: 1})["issues"]
        assert any("cannot be the name" in issue["message"] for issue in issues)


def _assert_harmless(tree):
    """Imports of NumPy and lgca only, no private names or attributes, and calls of known functions only."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert [alias.name for alias in node.names] == ["numpy"]
        elif isinstance(node, ast.ImportFrom):
            assert node.module in ("lgca", "lgca.blocks", "lgca.builtin_rules", "lgca.rules")
        elif isinstance(node, ast.Attribute):
            assert not node.attr.startswith("_")
        elif isinstance(node, ast.Name):
            assert not node.id.startswith("_") and node.id not in ("eval", "exec", "open", "getattr")
        else:
            assert not isinstance(node, (ast.Global, ast.Lambda, ast.ClassDef, ast.While, ast.With, ast.Try))


@pytest.mark.parametrize("title, name", [
    ("Contact-inhibited growth", "contact_inhibited_growth"), ("", "my_rule"), ("2nd try", "rule_2nd_try"),
    ("Birth death", "my_birth_death"), ("Chemotaxis", "my_chemotaxis"), ("import", "my_import"), ("state", "my_state"),
    ("Hill", "my_hill"), ("Größe", "gre"), ("np", "my_np"), ("match", "my_match"),
])
def test_functions_are_named_after_the_title(title, name):
    assert f"\ndef {name}(state):" in to_python([b("die")], title=title)


def test_the_source_reads_like_a_rule_written_by_hand():
    program = [b("divide", channels="rest", into="rest", p=calc(par("r_b"), "*", calc(1, "-", b("crowding")))),
               when(compare(count(where="both"), ">", 6), [b("die", p=par("r_d"))])]
    assert to_python(program, {"r_b": 0.2, "r_d": 0.01}, title="Contact-inhibited growth") == '''\
import numpy as np

from lgca import interaction


@interaction(kind="birth_death", families=("classical", "nove", "ib", "nove_ib"))
def contact_inhibited_growth(state, r_b=0.2, r_d=0.01):
    """Contact-inhibited growth: every resting cell divides with probability r_b × (1 − crowding here); the
    daughter rests. If the number of cells here and at the neighbours is above 6: every cell dies with
    probability r_d.
    """
    # the last axis of state.counts are the channels: the velocity channels, then the rest channels
    resting = np.zeros(state.counts.shape, dtype=bool)
    resting[..., state.velocitychannels:] = True
    crowding = state.density / state.capacity
    state.divide_cells(np.clip(r_b * (1 - crowding), 0, 1)[..., None, None] * resting, channels="rest")
    around = state.density + state.neighbor_sum(state.density)
    here = around > 6
    state.remove_cells(np.clip(r_d, 0, 1) * here)
'''


# ------------------------------------------------------------------ the pasted source gives the same run

CLAIMS = [(name, family) for name, template in TEMPLATES.items() for family in template["needs"]["families"]]


@pytest.mark.parametrize("name, family", CLAIMS)
def test_templates_run_as_the_python_code_that_is_shown(name, family):
    template = TEMPLATES[name]
    needs = template["needs"]
    spec = template_model(template, family)
    answer = check(template["program"], template["kind"], template["values"], model_context(spec), template["title"],
                   template["ranges"])
    assert answer["ok"] and answer["issues"] == []
    assert answer["families"] == needs["families"]
    pasted_rule = pasted(answer["python"])
    operator = (ReorientationSpec(terms=[pasted_rule(**template["values"])]) if template["kind"] == "cue" else
                {"name": pasted_rule.name, "parameters": template["values"]})
    assert_same_run(spec, template_model(template, family, operator=operator))


@pytest.mark.parametrize("name", sorted(TEMPLATES))
def test_templates_keep_the_contract_of_their_kind_on_every_lattice(name):
    template = TEMPLATES[name]
    needs = template["needs"]
    pasted_rule = pasted(to_python(template["program"], template["values"], title=template["title"],
                                   kind=template["kind"]))
    cues = "cue_along" in json.dumps(template["program"])  # too many states of a node of the Moore lattice
    geometries = [geometry for geometry, dims in DIMS.items() if len(dims) in (needs["dimensions"] or (1, 2, 3))
                  and not (geometry == "moore" and cues)]
    for families, n_species in ((COUNTED, {1, 2}), (LABELLED, {1})):
        n_species = {number for number in n_species | {needs["n_species"]} if number >= needs["n_species"]}
        if set(families) & set(needs["families"]):
            check_interaction(pasted_rule, template["values"], geometries=geometries, families=families,
                              n_species=sorted(n_species), density=2.0, fields=dict.fromkeys(needs["fields"], 0.7),
                              traits=needs["traits"] if families == LABELLED else None)


def test_templates_say_what_they_need_and_span_the_families():
    assert 8 <= len(TEMPLATES) <= 20
    assert {family for _, family in CLAIMS} == set(FAMILIES)
    for template in TEMPLATES.values():
        assert 1 <= len(template["program"]) <= 6
        assert set(template["ranges"]) == set(template["values"])
        for name, (low, high) in template["ranges"].items():
            assert low <= template["values"][name] <= high
        assert blocks.fields_read(template["program"]) == set(template["needs"]["fields"])


# ------------------------------------------------------------------ the same results as the rules of the library

VECTOR = {"polar_alignment": b("flux", where="neighbours"), "persistent_walk": b("flux", where="here"),
          "aggregation": b("density_gradient"), "chemotaxis": b("field_gradient", field="signal"),
          "directed_motion": b("vector_field", field="flow")}
CUES = {**{name: b("cue_along", vector=vector) for name, vector in VECTOR.items()},
        "nematic_alignment": b("cue_nematic"), "steric_repulsion": b("cue_neighbours", strength=-1),
        "contact_guidance": b("cue_axis", vector=b("vector_field", field="flow")), "resting_bias": b("cue_rest")}
FIELD_OF = {"chemotaxis": {"field": "signal"}, "directed_motion": {"field": "flow"}, "contact_guidance": {"field": "flow"}}


def _cue_fields(geometry):
    rng, dims = np.random.default_rng(5), DIMS[geometry]
    return {"signal": rng.random(dims), "flow": rng.normal(size=(*dims, len(dims)))}


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("geometry, names", [
    ("hex", list(CUES)), ("lin", ["polar_alignment", "nematic_alignment"]), ("square", ["chemotaxis", "resting_bias"]),
    ("cubic", ["aggregation"]), ("moore", ["steric_repulsion"])])
def test_choosing_a_direction_is_the_reorientation_with_the_same_cues(family, geometry, names):
    """The same scores and the same sampler: the runs are equal cell by cell."""
    fields = _cue_fields(geometry)
    n_species = 1 if family in LABELLED else 2
    for name in names:
        beta = 1.7
        strength = -beta if name == "steric_repulsion" else beta
        term = ReorientationTermSpec(name, beta=beta, parameters=FIELD_OF.get(name, {}))
        block = {**CUES[name], "strength": strength}
        reference = model([ReorientationSpec(terms=[term])], family, geometry, n_species, fields=fields)
        assert_same_run(reference, model([rule([b("choose_direction", cues=[block])])], family, geometry, n_species,
                                         fields=fields))
        assert_same_run(reference, model([ReorientationSpec(terms=[cue([{**block, "strength": strength / beta}], beta=beta)])],
                                         family, geometry, n_species, fields=fields))


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("channels", ["all", "velocity"])
def test_several_cues_act_in_one_decision_of_the_chosen_cells(family, channels):
    species = None if family in LABELLED else 1
    n_species = 1 if family in LABELLED else 2
    fields = _cue_fields("hex")
    terms = [ReorientationTermSpec("polar_alignment", beta=0.8), ReorientationTermSpec("resting_bias", beta=-0.5),
             ReorientationTermSpec("chemotaxis", beta=2, parameters={"field": "signal"})]
    parameters = {"channels": channels, **({} if species is None else {"species": species})}
    cues = [b("cue_along", vector=VECTOR["polar_alignment"], strength=0.8), b("cue_rest", strength=-0.5),
            b("cue_along", vector=VECTOR["chemotaxis"], strength=par("s"))]
    program = [b("choose_direction", species=species, channels=channels, cues=cues)]
    assert_same_run(model([ReorientationSpec(terms=terms, parameters=parameters)], family, "hex", n_species, fields=fields),
                    model([rule(program, {"s": 2})], family, "hex", n_species, fields=fields))


@pytest.mark.parametrize("family", LABELLED)
def test_a_strength_per_cell_is_the_trait_of_a_term(family):
    term = ReorientationTermSpec("polar_alignment", trait="r_b")
    program = [b("choose_direction", cues=[b("cue_along", vector=b("flux"), strength=b("own_trait", trait="r_b"))])]
    traits = {"r_b": 2.0}
    first = model([ReorientationSpec(terms=[term])], family, traits=traits)
    assert_same_run(first, model([rule(program)], family, traits=traits))


@pytest.mark.parametrize("family", FAMILIES)
def test_shuffling_is_the_random_walk(family):
    n_species = 1 if family in LABELLED else 2
    for channels in ("all", "velocity"):
        walk = {"name": "random_walk", "parameters": {"channels": channels}}
        assert_same_run(model([walk], family, n_species=n_species),
                        model([rule([b("shuffle", channels=channels)])], family, n_species=n_species))


@pytest.mark.parametrize("family", LABELLED)
def test_resting_or_moving_is_go_or_rest_cell_by_cell(family):
    go_or_rest = {"name": "go_or_rest", "parameters": {"when_full": "reject", "kappa": 4.0, "theta": 0.4}}
    program = [b("rest_or_move", p=b("switch", x=b("crowding"), threshold=0.4, steepness=4.0))]
    assert_same_run(model([go_or_rest], family), model([rule(program)], family))


# ------------------------------------------------------------------ single operations against probabilities

LARGE = {"geometry": "square", "dims": (60, 60), "steps": 1}


def one_step(program, family, values=None, **options):
    """Cells before and after one step (without propagation), shape ``dims + (n_species, K)``."""
    options = {**LARGE, **options}
    spec = model([rule(program, values)], family, **options)
    built = build_model(spec)
    before = counts_of(built.lgca)
    built.step()
    return before, counts_of(built.lgca), built


def assert_share(happened, tried, p):
    """``happened`` of ``tried`` independent events agree with the probability ``p`` (4.5 standard errors)."""
    assert tried > 200
    assert abs(happened / tried - p) < 4.5 * np.sqrt(p * (1 - p) / tried), (happened / tried, p)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("channels, slices", [("rest", slice(4, None)), ("velocity", slice(4)), ("all", slice(None))])
def test_only_the_chosen_cells_die(family, channels, slices):
    several = family in COUNTED
    before, after, _ = one_step([b("die", species=1 if several else None, channels=channels, p=0.3)], family,
                                n_species=2 if several else 1)
    index = (..., -1, slices)
    assert_share((before - after)[index].sum(), before[index].sum(), 0.3)
    changed = before != after
    changed[index] = False
    assert not changed.any()


@pytest.mark.parametrize("family", FAMILIES)
def test_probabilities_differ_between_nodes_and_cells(family):
    p = calc(b("choose", a=1, condition=b("own_state_is", state="rest"), b=0.5), "*", b("position", axis="x"))
    before, after, _ = one_step([b("die", p=p)], family)
    x = np.broadcast_to((np.arange(60) / 59)[:, None, None], (60, 60, 4))
    moving = before[..., 0, :4]
    assert_share((moving - after[..., 0, :4])[x > 0.8].sum(), moving[x > 0.8].sum(),
                 (0.5 * x * moving)[x > 0.8].sum() / moving[x > 0.8].sum())
    resting = before[..., 0, 4:].sum(-1)
    died = resting - after[..., 0, 4:].sum(-1)
    assert_share(died[:10].sum(), resting[:10].sum(), (x[..., 0] * resting)[:10].sum() / resting[:10].sum())
    assert died[-1].sum() == resting[-1].sum()


@pytest.mark.parametrize("family", ["nove", "nove_ib"])
@pytest.mark.parametrize("into", ["all", "rest", "velocity", "same"])
def test_daughters_go_where_they_should(family, into):
    before, after, _ = one_step([b("divide", channels="velocity", p=0.4, into=into)], family)
    born = after - before
    assert (born >= 0).all()
    assert_share(born.sum(), before[..., :4].sum(), 0.4)
    if into == "same":
        assert (born <= before).all() and born[..., 4:].sum() == 0
    else:
        rest = {"all": before.shape[-1] - 4, "rest": 1, "velocity": 0}[into]
        share = {"all": rest / before.shape[-1], "rest": 1, "velocity": 0}[into]
        if share in (0, 1):
            assert born[..., 4:].sum() == share * born.sum()
        else:
            assert_share(born[..., 4:].sum(), born.sum(), share)


@pytest.mark.parametrize("family", COUNTED)
def test_daughters_of_another_species(family):
    before, after, _ = one_step([b("divide_other", species=0, daughter=1, p=0.2, into="rest")], family, n_species=2,
                                restchannels=3, density=0.4 if family == "classical" else 1)
    np.testing.assert_array_equal(before[..., 0, :], after[..., 0, :])
    born = after - before
    assert (born >= 0).all() and born[..., :4].sum() == 0
    if family == "nove":  # with volume exclusion some daughters find no free channel
        assert_share(born.sum(), before[..., 0, :].sum(), 0.2)
    assert born.sum() > 20


@pytest.mark.parametrize("family", COUNTED)
def test_cells_appear_on_average_or_exactly(family):
    left = when(compare(b("position", axis="x"), "<", 0.5), [b("add_cells", species=1, n=0.4)])
    before, after, _ = one_step([left], family, n_species=2, restchannels=4, density=0.0)
    assert before.sum() == 0 and after[30:].sum() == 0 and after[..., 0, :].sum() == 0
    assert abs(after[:30].sum() - 0.4 * 1800) < 4.5 * np.sqrt(0.4 * 1800)
    _, after, _ = one_step([b("add_cells", species=0, n=2, how="exactly", into="velocity")], family, n_species=2, density=0.0)
    assert (after[..., 0, :4].sum(-1) == 2).all() and after.sum() == 2 * 3600


@pytest.mark.parametrize("family", COUNTED)
@pytest.mark.parametrize("channels", ["all", "rest"])
@pytest.mark.parametrize("into", ["same", "all", "rest"])
def test_cells_become_another_species(family, channels, into):
    before, after, _ = one_step([b("become", species=0, to=2, channels=channels, p=0.25, into=into)], family, n_species=3,
                                density=0.4 if family == "classical" else 1.0)
    np.testing.assert_array_equal(before.sum(axis=(-2, -1)), after.sum(axis=(-2, -1)))
    np.testing.assert_array_equal(before[..., 1, :], after[..., 1, :])
    lost = (before - after)[..., 0, :]
    gained = (after - before)[..., 2, :]
    assert (lost >= 0).all() and (gained >= 0).all()
    if channels == "rest":
        assert lost[..., :4].sum() == 0
    if into == "same":
        np.testing.assert_array_equal(lost, gained)
    if into == "rest":
        assert gained[..., :4].sum() == 0
    tried = before[..., 0, 4 if channels == "rest" else 0:].sum()
    if family == "nove":
        assert_share(lost.sum(), tried, 0.25)
    else:  # fails where the new species has a cell already
        assert 0.7 * 0.25 < lost.sum() / tried < 0.3


def test_switching_by_channel_agrees_with_switch_phenotype():
    """``switch_cells`` (a probability per channel) and the operation of the state follow the same distribution."""
    for family in COUNTED:
        moved = []
        for p in (0.6, calc(0.6, "*", b("choose", a=1, b=1, condition=b("own_state_is")))):
            for into in ("same", "all"):
                before, after, _ = one_step([b("become", species=0, to=1, p=p, into=into)], family, n_species=2,
                                            density=2.0)
                moved.append([(after - before)[..., 1, :4].sum(), (after - before)[..., 1, 4:].sum()])
        first, second = np.array(moved[:2]), np.array(moved[2:])
        assert (np.abs(first - second) < 4.5 * np.sqrt(first + second)).all(), (first, second)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("channels, to", [("velocity", "rest"), ("rest", "velocity"), ("all", "all")])
def test_cells_change_their_channel(family, channels, to):
    before, after, _ = one_step([b("move", channels=channels, to=to, p=0.3)], family,
                                density=0.5)
    np.testing.assert_array_equal(before.sum(axis=-1), after.sum(axis=-1))
    if channels == "all":
        assert not np.array_equal(before, after)
        return
    source = slice(4) if channels == "velocity" else slice(4, None)
    left = (before - after)[..., source]
    if family in ("nove", "nove_ib"):
        assert_share(left.sum(), before[..., source].sum(), 0.3)
    else:
        assert 0.75 * 0.3 < left.sum() / before[..., source].sum() < 0.33


@pytest.mark.parametrize("family", ["classical", "ib"])
def test_with_volume_exclusion_as_many_cells_rest_as_there_is_room(family):
    for program in ([b("move", channels="velocity", to="rest", p=1)], [b("rest_or_move", p=1)],
                    [b("become", species=0, to=1, channels="velocity", into="rest", p=1)]):
        if program[0]["block"] == "become" and family == "ib":
            continue
        n_species = 2 if family == "classical" else 1
        before, after, _ = one_step(program, family, density=5.0, n_species=n_species)
        np.testing.assert_array_equal(before.sum(axis=(-2, -1)), after.sum(axis=(-2, -1)))
        assert after.max() == 1
        if program[0]["block"] != "become":
            np.testing.assert_array_equal(after[..., 4:].sum(-1), np.minimum(before.sum(-1), 2))
            assert (after[..., :4] <= before[..., :4]).all()  # a cell without room keeps its channel
        else:  # the room of the new species, less where a cell aims at a channel that is taken
            assert (after[..., 1, 4:].sum(-1) >= before[..., 1, 4:].sum(-1)).all()
            empty = before[..., 1, 4:].sum(-1) == 0
            np.testing.assert_array_equal(after[..., 1, 4:].sum(-1)[empty],
                                          np.minimum(before[..., 0, :4].sum(-1), 2)[empty])


@pytest.mark.parametrize("family", COUNTED)
def test_resting_or_moving_agrees_with_go_or_rest(family):
    """The library's rule samples in another order, so numbers of resting cells are compared."""
    resting = []
    for operator in ({"name": "go_or_rest", "parameters": {"when_full": "reject", "probability": 0.3}},
                     rule([b("rest_or_move", p=0.3)])):
        spec = model([operator], family, n_species=2, steps=3, **{k: v for k, v in LARGE.items() if k != "steps"})
        resting.append(counts_of(run_model(spec, showprogress=False))[..., 4:].sum())
    assert abs(resting[0] - resting[1]) < 4.5 * np.sqrt(sum(resting))


def test_resting_or_moving_respects_conditions():
    program = [when(b("own_species_is", species=1), [b("rest_or_move", p=1)])]
    before, after, _ = one_step(program, "nove", n_species=2)
    np.testing.assert_array_equal(before[..., 0, :], after[..., 0, :])
    assert after[..., 1, :4].sum() == 0


def test_a_reorientation_can_be_limited_to_nodes():
    program = [when(compare(b("position", axis="x"), ">", 0.5), [
        b("choose_direction", cues=[b("cue_along", vector=b("direction", x=1), strength=50)]), b("shuffle", channels="rest")])]
    for family in FAMILIES:
        before, after, _ = one_step(program, family)
        np.testing.assert_array_equal(before[:30], after[:30])
        right = after[30:, :, 0]
        occupied = right.sum(-1) > 0
        assert (right[occupied][:, 0] > 0).all()  # the first velocity channel points to the right


# ------------------------------------------------------------------ conditions, remembered values, traits

@pytest.mark.parametrize("family", LABELLED)
def test_a_condition_about_cells_is_decided_once(family):
    """Cells divide, change the trait of the condition and die: always the cells it meant, with their daughters."""
    slow = compare(b("own_trait", trait="r_b"), "<", 0.5)
    program = [b("set_trait", trait="r_b", value=b("random_uniform", low=0, high=1, each="cell")),
               b("set_trait", trait="kappa", value=b("own_trait", trait="r_b")),
               when(slow, [b("divide", p=1), b("set_trait", trait="r_b", value=9), b("set_trait", trait="kappa", value=2)],
                    [b("set_trait", trait="r_b", value=0.0), b("die", p=0.5)])]
    before, _, built = one_step(program, family, traits={"r_b": 0.2, "kappa": 1.0}, density=0.5)
    cells = LatticeState(built.lgca).cells
    slow_cells = np.asarray(cells["r_b"]) == 9
    assert (np.asarray(cells["kappa"])[slow_cells] == 2).all(), "the daughters follow their mothers"
    fast = np.asarray(cells["r_b"]) == 0
    assert (slow_cells | fast).all() and (np.asarray(cells["kappa"])[fast] >= 0.5).all()
    assert_share(fast.sum(), before.sum(), 0.25)
    if family == "nove_ib":
        assert_share(slow_cells.sum() / 2, before.sum(), 0.5)


@pytest.mark.parametrize("family", LABELLED)
def test_a_condition_about_the_state_of_cells_holds_after_some_of_them_died(family):
    """The same with a condition that needs no identity by itself: the cells are followed by their labels."""
    program = [when(b("own_state_is", state="rest"), [
        b("die", p=0.5), b("move", channels="all", to="velocity", p=1), b("set_trait", trait="r_b", value=1), b("die", p=0.5)],
        [b("set_trait", trait="r_b", value=2)])]
    before, _, built = one_step(program, family, traits={"r_b": 0.0}, density=1.0)
    cells = LatticeState(built.lgca).cells
    rested = np.asarray(cells["r_b"]) == 1
    assert (np.asarray(cells["r_b"])[~rested] == 2).all() and (~rested).sum() == before[..., :4].sum()
    assert_share(rested.sum(), before[..., 4:].sum(), 0.25)
    assert cells.in_channels("velocity")[rested].mean() > 0.9


def test_values_remembered_among_cues_respect_the_condition_around_them():
    left = compare(b("position", axis="x"), "<", 0.5)
    program = [when(left, [b("choose_direction", cues=[b("remember", value=3, name="v"), b("cue_rest", strength=b("variable", name="v"))])]),
               b("set_field", field="signal", value=b("variable", name="v"))]
    _, _, built = one_step(program, "nove", fields={"signal": np.ones((60, 60))})
    signal = LatticeState(built.lgca).field("signal")
    assert (signal[:30] == 3).all() and (signal[30:] == 0).all()


def test_names_of_parameters_and_variables_do_not_meet_those_of_the_code():
    names = ["weights", "here", "crowding", "resting", "p", "around", "rates", "chosen", "part"]
    program = [b("remember", value=count(where="both"), name="dying"),
               when(compare(b("crowding"), "<", par("here")), [b("die", channels="rest", p=calc(par("p"), "*", b("crowding")))]),
               when(compare(count(where="both"), ">", par("around")), [
                   b("choose_direction", cues=[b("cue_rest", strength=calc(par("weights"), "*", par("crowding")))])]),
               b("die", channels="rest", p=calc(calc(par("resting"), "*", par("part")), "*", b("variable", name="dying")))]
    values = dict.fromkeys(names, 0.5)
    renamed = json.loads(re.sub(r'"name": "(\w+)"', r'"name": "my_\1"', json.dumps(program)))
    for family in FAMILIES:
        assert_same_run(model([rule(program, values)], family),
                        model([rule(renamed, {f"my_{name}": 0.5 for name in names})], family))


@pytest.mark.parametrize("family", LABELLED)
def test_mutations_change_daughters_only(family):
    program = [b("divide_mutate", p=0.5, changes=[
        b("daughter_change", trait="r_b", by=b("random_normal", mean=0, sd=0.3, each="cell"), low=0.1, high=0.3, p=1),
        b("daughter_set", trait="kappa", value=5, p=0.25)])]
    before, after, built = one_step(program, family, traits={"r_b": 0.2, "kappa": 1.0}, density=0.5)
    cells = LatticeState(built.lgca).cells
    order = np.argsort(cells.label)
    mothers, daughters = order[:before.sum()], order[before.sum():]
    assert len(daughters) == after.sum() - before.sum() > 100
    assert (np.asarray(cells["r_b"])[mothers] == 0.2).all() and (np.asarray(cells["kappa"])[mothers] == 1).all()
    r_b = np.asarray(cells["r_b"])[daughters]
    assert r_b.min() == 0.1 and r_b.max() == 0.3 and len(np.unique(r_b)) > 20
    assert_share((np.asarray(cells["kappa"])[daughters] == 5).sum(), len(daughters), 0.25)


@pytest.mark.parametrize("family", LABELLED)
def test_every_change_of_the_daughters_is_drawn_on_its_own(family):
    program = [b("divide_mutate", p=0.5, changes=[b("daughter_set", trait="r_b", value=3, p=0.3),
                                                  b("daughter_set", trait="kappa", value=5, p=0.4)])]
    before, _, built = one_step(program, family, traits={"r_b": 0.2, "kappa": 1.0}, density=0.5)
    cells = LatticeState(built.lgca).cells
    daughters = np.argsort(cells.label)[before.sum():]
    first, second = np.asarray(cells["r_b"])[daughters] == 3, np.asarray(cells["kappa"])[daughters] == 5
    assert_share(first.sum(), len(daughters), 0.3)
    assert_share(second.sum(), len(daughters), 0.4)
    assert (first & second).any() and (second & ~first).any()


@pytest.mark.parametrize("family", FAMILIES)
def test_statements_see_the_cells_as_the_ones_before_left_them(family):
    fields = {"early": np.zeros((60, 60)), "late": np.zeros((60, 60))}
    program = [b("remember", value=count(), name="before"), b("die", p=0.5),
               b("set_field", field="early", value=b("variable", name="before")), b("set_field", field="late", value=count())]
    before, after, built = one_step(program, family, fields=fields)
    state = LatticeState(built.lgca)
    np.testing.assert_array_equal(state.field("early"), before.sum(axis=(-2, -1)))
    np.testing.assert_array_equal(state.field("late"), after.sum(axis=(-2, -1)))


def test_values_are_remembered_only_where_the_condition_holds():
    left = compare(b("position", axis="x"), "<", 0.5)
    program = [when(left, [b("remember", value=5, name="v")], [b("remember", value=b("position", axis="y", unit="nodes"), name="v")]),
               when(left, [b("remember", value=7, name="w")]),
               b("set_field", field="signal", value=calc(b("variable", name="v"), "+", b("variable", name="w")))]
    _, _, built = one_step(program, "classical", fields={"signal": np.ones((60, 60))})
    signal = LatticeState(built.lgca).field("signal")
    assert (signal[:30] == 12).all()
    np.testing.assert_array_equal(signal[30:], np.broadcast_to(np.arange(60), (30, 60)))


def test_a_condition_on_the_time_step():
    program = [when(compare(b("step"), ">", 2), [b("die", p=1)], [b("change_field", field="signal", by=1, low=None)])]
    spec = model([rule(program)], fields={"signal": np.zeros(DIMS["square"])}, steps=2)
    built = build_model(spec)
    for _ in range(2):
        built.step()
    state = LatticeState(built.lgca)
    assert state.density.sum() > 0 and (state.field("signal") == 2).all()
    built.step()
    state = LatticeState(built.lgca)
    assert state.density.sum() == 0 and (state.field("signal") == 2).all()


LEFT = compare(b("position", axis="x"), "<", 0.5)
RESTING = b("own_state_is", state="rest")
SAME_FOR_SINGLE_CELLS = {
    "rates per node": [b("divide", p=calc(0.5, "*", b("position", axis="x"))), b("die", p=calc(1, "-", b("crowding")))],
    "rates per channel": [b("die", p=b("choose", a=0.7, condition=RESTING, b=0.2)), b("divide", into="rest", channels="velocity", p=0.3)],
    "conditions on nodes": [when(LEFT, [b("die", p=0.5), b("move", to="rest", p=0.4)], [b("divide", p=0.3, into="velocity")]),
                            when(b("not", a=LEFT), [b("rest_or_move", p=0.8)], [b("shuffle")])],
    "conditions on channels": [when(RESTING, [b("die", p=0.5)], [b("divide", p=0.4)]),
                               when(b("logic", a=LEFT, op="and", b=b("not", a=RESTING)), [b("move", channels="all", to="rest", p=0.6)])],
    "nested conditions": [when(LEFT, [when(RESTING, [b("die", p=0.4), b("die", p=0.4)], [b("divide", p=0.5, into="velocity")])],
                               [when(compare(count(), ">", 2), [b("rest_or_move", p=0.3)], [b("divide", p=1.0)])])],
    "cues": [when(LEFT, [b("choose_direction", cues=[b("cue_rest", strength=1), when(compare(count(), ">", 1), [b("cue_rest", strength=1)])])],
                  [b("choose_direction", cues=[b("cue_rest", strength=-1)])]), b("die", channels="rest", p=0.3)],
}


@pytest.mark.parametrize("families", [("classical", "ib"), ("nove", "nove_ib")])
@pytest.mark.parametrize("name", sorted(SAME_FOR_SINGLE_CELLS))
def test_statements_mean_the_same_when_cells_are_counted_or_followed(families, name):
    """The same numbers of cells in three ways: counted, labelled, and labelled with a program that acts on the
    cells one by one, because another of its blocks needs their identity."""
    program = SAME_FOR_SINGLE_CELLS[name]
    single = [*program, b("set_trait", trait="r_b", value=1)]
    assert to_python(program) != to_python(single) and "state.cells" in to_python(single)
    found = []
    for family, statements in ((families[0], program), (families[1], program), (families[1], single)):
        _, after, _ = one_step(statements, family, restchannels=1, traits={"r_b": 0.0} if family in LABELLED else None)
        moving, resting = after[..., :4].sum((-2, -1)), after[..., 4:].sum((-2, -1))
        found.append([moving[:30].sum(), moving[30:].sum(), resting[:30].sum(), resting[30:].sum()])
    found = np.array(found)
    assert (found.sum(axis=1) > 500).all()
    for first, second in ((0, 1), (0, 2), (1, 2)):  # the initial cells are random as well
        assert (np.abs(found[first] - found[second]) < 4.5 * np.sqrt(2 * (found[first] + found[second]) + 1)).all(), found


# ------------------------------------------------------------------ values

def value_at(value, family="nove", geometry="hex", values=None, vector=False, n_species=2, **options):
    """A value at every node, read by writing it into a field; and the state it was read from."""
    dims = DIMS[geometry]
    fields = {"signal": np.random.default_rng(4).random(dims), "flow": np.random.default_rng(6).normal(size=(*dims, len(dims))),
              "out": np.zeros(dims)}
    n_species = 1 if family in LABELLED else n_species
    program = [b("set_field", field="out", value=value)]
    built = build_model(model([rule(program, values)], family, geometry, n_species, fields=fields, steps=1, **options))
    state = LatticeState(built.lgca)
    expected = {"state": state, **{name: state.field(name).copy() for name in fields}}
    built.step()
    return LatticeState(built.lgca).field("out"), expected


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("geometry", list(DIMS))
def test_what_cells_sense(family, geometry):
    def neighbours(state, values):
        return state.neighbor_sum(np.asarray(values, dtype=float))

    v = {"lin": 2, "square": 4, "hex": 6, "cubic": 6, "moore": 26}[geometry]
    for value, expected in (
            (count(), lambda s: s.density),
            (count(channels="rest", where="both"),
             lambda s: s.counts[..., v:].sum((-2, -1)) + neighbours(s, s.counts[..., v:].sum((-2, -1)))),
            (count(species=None if family in LABELLED else 1, channels="velocity", where="neighbours"),
             lambda s: neighbours(s, s.counts[..., -1, :v].sum(-1))),
            (b("crowding"), lambda s: s.density / s.capacity),
            (b("crowding", where="neighbours"), lambda s: neighbours(s, s.density) / (v * s.capacity)),
            (b("crowding", where="both"), lambda s: (s.density + neighbours(s, s.density)) / ((v + 1) * s.capacity)),
            (b("alignment", where="here"), lambda s: np.linalg.norm(
                s.counts[..., :v].sum(-2) @ (s.c / np.linalg.norm(s.c, axis=0)).T, axis=-1) / np.maximum(s.density, 1)),
            (b("vector_length", vector=b("flux", where="both")),
             lambda s: np.linalg.norm(s.flux + s.neighbor_sum(s.flux), axis=-1)),
            (b("vector_length", vector=b("density_gradient")), lambda s: np.linalg.norm(s.gradient(s.density), axis=-1)),
            (b("capacity"), lambda s: np.full(s.dims, float(s.capacity)))):
        found, model_ = value_at(value, family, geometry)
        np.testing.assert_allclose(found, expected(model_["state"]), atol=1e-12, err_msg=str(value))


def test_fields_and_places():
    found, model_ = value_at(b("field", field="signal", where="neighbours"))
    state = model_["state"]
    np.testing.assert_allclose(found, state.neighbor_sum(model_["signal"]) / 6)
    for geometry, dims in DIMS.items():
        for axis in "xyz"[:len(dims)]:
            fraction = value_at(b("position", axis=axis), geometry=geometry)[0]
            assert fraction.min() == 0 and fraction.max() == 1
            assert np.all(np.diff(fraction, axis="xyz".index(axis)) > 0)
        distance = value_at(b("centre_distance"), geometry=geometry)[0]
        centre = tuple(size // 2 for size in dims)
        assert distance[centre] <= 1
        if geometry != "hex":  # its rows are shifted, so the corners differ
            assert distance.max() == distance[(0,) * len(dims)]
    x, y = (value_at(b("position", axis=axis, unit="nodes"))[0] for axis in "xy")
    np.testing.assert_allclose(y[0], np.arange(8) * np.sqrt(3) / 2)
    np.testing.assert_allclose(x[0], 0.5 * (np.arange(8) % 2 == 0))


NUMBERS = [
    (calc(7, "/", 2), 3.5), (calc(7, "/", 0), 0), (calc(calc(1, "-", 2), "-", calc(3, "-", 4)), 0),
    (calc(8, "/", calc(2, "/", 4)), 16), (calc(calc(2, "+", 3), "*", calc(4, "-", 6)), -10), (calc(2, "-", -3), 5),
    (b("power", a=-2, b=2), 4), (b("power", a=2, b=-1), 0.5), (b("power", a=calc(1, "+", 1), b=3), 8),
    (b("function", f="log", a=b("function", f="exp", a=1.5)), 1.5), (b("function", f="sqrt", a=9), 3),
    (b("function", f="abs", a=-2), 2), (b("function", f="round", a=2.6), 3), (b("extremum", which="min", a=1, b=2), 1),
    (b("extremum", which="max", a=1, b=2), 2), (b("limit", a=5, low=0, high=2), 2),
    (b("switch", x=1, threshold=0.5, steepness=2), (1 + math.tanh(1)) / 2), (b("hill", x=3, half=1, n=2), 0.9),
    (b("hill", x=0, half=1, n=-1), 1), (b("hill", x=0, half=1, n=2), 0), (b("ramp", x=1, low=0, high=4), 0.25),
    (b("ramp", x=9, low=0, high=4), 1), (b("ramp", x=1, low=1, high=1), 1), (par("a"), 0.25), (calc(par("a"), "*", 4), 1),
    (b("choose", a=1, condition=compare(par("a"), ">", 0.2), b=2), 1),
    (b("choose", a=1, condition=b("not", a=b("logic", a=True, op="or", b=False)), b=2), 2),
    (b("choose", a=1, condition=b("logic", a=compare(1, "!=", 2), op="and", b=compare(3, "<=", 3)), b=2), 1),
    (b("vector_length", vector=b("direction", x=3, y=4, z=7)), 5),
    (b("vector_length", vector=b("add_vectors", a=b("direction", x=3, y=0), b=b("scale", a=-4, vector=b("direction", x=0, y=1)))), 5),
    (b("vector_length", vector=b("unit", vector=b("direction", x=0, y=0))), 0),
]


@pytest.mark.parametrize("value, expected", NUMBERS)
def test_numbers(value, expected):
    """As one number for the model, and with a part of the same value at every node."""
    values = {"a": 0.25}
    np.testing.assert_allclose(value_at(value, values=values)[0], expected, atol=1e-12)

    def spread(item):
        if type(item) in (int, float):
            return calc(item, "+", calc(0, "*", count()))
        return {key: spread(x) for key, x in item.items()} if isinstance(item, dict) else item

    np.testing.assert_allclose(value_at(spread(value), values=values)[0], expected, atol=1e-12)


def test_random_numbers():
    uniform = value_at(b("random_uniform", low=1, high=3), geometry="square")[0]
    assert 1 <= uniform.min() < uniform.max() <= 3 and len(np.unique(uniform)) == uniform.size
    program = [b("set_trait", trait="r_b", value=b("random_normal", mean=b("position", axis="x"), sd=0.1, each="cell"))]
    _, _, built = one_step(program, "nove_ib", traits={"r_b": 0.0})
    cells = LatticeState(built.lgca).cells
    deviation = np.asarray(cells["r_b"]) - np.arange(60)[cells.node[0]] / 59
    assert abs(deviation.mean()) < 0.45 / np.sqrt(len(cells)) and abs(deviation.std() - 0.1) < 0.45 / np.sqrt(len(cells))


@pytest.mark.parametrize("vector, expected", [
    (b("direction", x=1, y=0), [1, 0]), (b("rotate", vector=b("direction", x=1, y=0), angle=90), [0, 1]),
    (b("rotate", vector=b("direction", x=2, y=0), angle=-90), [0, -2]), (b("scale", a=-2, vector=b("direction", x=1)), [-2, 0]),
    (b("unit", vector=b("direction", x=0, y=-7)), [0, -1]),
])
def test_directions(vector, expected):
    """Cells with a strong cue go to the channel that points along the vector."""
    before, after, built = one_step([b("choose_direction", cues=[b("cue_along", vector=vector, strength=200)])], "nove")
    channel = np.argmax(np.asarray(expected) @ LatticeState(built.lgca).c)
    assert after[..., channel].sum() == before.sum()


def test_the_centre_and_the_own_direction():
    for way, sign in (("towards", 1), ("away", -1)):
        _, after, built = one_step([b("choose_direction", cues=[
            b("cue_along", vector=b("centre_direction", way=way), strength=200)])], "nove")
        flux = LatticeState(built.lgca).flux
        assert (sign * flux[:20, 30, 0] >= 0).all() and (sign * flux[40:, 30, 0] <= 0).all()
    program = [b("choose_direction", channels="velocity", cues=[b("cue_along", vector=b("own_direction"), strength=200)])]
    for family in LABELLED:
        before, after, _ = one_step(program, family)
        kept = np.minimum(before, after)[..., :4].sum() / before[..., :4].sum()
        # with volume exclusion the cells of a node settle in a Markov chain of finite length
        assert kept == 1 if family == "nove_ib" else kept > 0.99
        assert not np.array_equal(before, one_step([b("shuffle", channels="velocity")], family)[1])


def test_how_well_a_direction_matches():
    program = [b("die", channels="velocity", p=b("direction_match", vector=b("direction", x=1, y=0)))]
    for family in FAMILIES:
        before, after, _ = one_step(program, family)
        assert after[..., 0].sum() == 0
        np.testing.assert_array_equal(before[..., 1:], after[..., 1:])


def test_swirling_cells_turn_clockwise():
    """One flock that moves to the right: with the angle −90 its cells turn down."""
    nodes = np.zeros((*DIMS["square"], 6), dtype=int)
    nodes[..., 0] = 5
    program = [b("choose_direction", cues=[b("cue_along", strength=100, vector=b(
        "rotate", angle=-90, vector=b("flux", where="neighbours")))])]
    built = build_model(model([rule(program)], "nove", nodes=nodes))
    built.step()
    state = LatticeState(built.lgca)
    down = np.argmax(np.array([0, -1]) @ state.c)
    assert state.counts[..., down].sum() == nodes.sum()


# ------------------------------------------------------------------ random programs

class Programs:
    """Random programs from the catalogue, for whatever blocks do in combinations that nobody thought of."""

    def __init__(self, seed, family, n_species, dimensions):
        self.random, self.family, self.n_species, self.dimensions = random.Random(seed), family, n_species, dimensions
        self.variables = []

    def program(self, kind):
        return [self.statement("cue" if kind == "cue" else "rule", 3) for _ in range(self.random.randint(1, 3))]

    def fits(self, block):
        return (self.family in block["families"] and block.get("min_species", 1) <= self.n_species
                and self.dimensions in block.get("dimensions", [1, 2, 3]))

    def statement(self, place, depth):
        options = [block for block in BLOCKS.values() if block["shape"] == "statement" and self.fits(block) and (
            block["context"] == place or block["context"] == "any" and place != "daughter")]
        if depth <= 0:
            options = [block for block in options if block["type"] not in ("if", "choose_direction")]
        return self.block(self.random.choice(options), depth, place)

    def value(self, output, depth):
        if output == "number" and (depth <= 0 or self.random.random() < 0.3):
            return self.random.choice([0, 1, 0.3, 2.5, -1, par("a"), par("b"), 3])
        options = [block for block in BLOCKS.values() if block["output"] == output and self.fits(block)
                   and (block["type"] != "variable" or self.variables)]
        if depth <= 0:
            options = [block for block in options if not {"number", "vector", "boolean"} & {
                argument["type"] for argument in block["arguments"]}] or options
        return self.block(self.random.choice(options), depth - 1)

    def block(self, definition, depth, place="rule"):
        found = {"block": definition["type"]}
        for argument in definition["arguments"]:
            found[argument["name"]] = self.argument(definition, argument, depth, place)
        if definition["type"] == "remember":
            self.variables.append(found["name"])
        return found

    def argument(self, definition, argument, depth, place):
        choose, type_ = self.random.choice, argument["type"]
        if type_ in ("number", "vector", "boolean"):
            return None if argument.get("optional") and self.random.random() < 0.3 else self.value(type_, depth)
        if type_ in ("choice", "channels"):
            return choose(argument["options"])["value"]
        if type_ == "species":
            return choose([None] * argument.get("any", False) + ["own"] * argument.get("own", False) + list(range(self.n_species)))
        if type_ == "statements":
            number = self.random.randint(0 if definition["type"] == "if" else 1, 2)
            return [self.statement(argument["context"] or place, depth - 1) for _ in range(number)]
        if type_ == "name":
            names = {"parameter": ["a", "b"], "variable": self.variables if definition["type"] == "variable" else ["m", "n"]}
            return choose(names[argument["of"]])
        return {"field": "signal", "vector_field": "flow", "trait": choose(["r_b", "kappa"])}[type_]


# what only the running model can know
EXPECTED = "not a number|finite|random number|too large|must be above 0"


@pytest.mark.parametrize("seed", range(6))
def test_random_programs_run_if_they_pass_the_check(seed):
    """Every program that passes runs in its model, within its kind (else ContractWarning), as shown."""
    ran, used = 0, set()
    for index in range(1000 * seed, 1000 * seed + 40):
        generator = random.Random(index)
        family, geometry = generator.choice(FAMILIES), generator.choice(list(DIMS))
        n_species = 1 if family in LABELLED else generator.choice([1, 2, 3])
        kind = "cue" if generator.random() < 0.2 else "rule"
        dims = {"lin": (12,), "square": (4, 5), "hex": (4, 4), "cubic": (3, 3, 3), "moore": (3, 3, 3)}[geometry]
        program = Programs(index, family, n_species, len(dims)).program(kind)
        rng, values = np.random.default_rng(index), {"a": 0.3, "b": -1.5}
        spec = model([], family, geometry, n_species, dims=dims, steps=2,
                     fields={"signal": rng.random(dims), "flow": rng.normal(size=(*dims, len(dims)))},
                     traits={"r_b": 0.2, "kappa": 1.0} if family in LABELLED else None)
        answer = check(program, kind, values, model_context(spec), "Random")
        assert answer["text"] or kind_of(program) in ("field", "cue")
        if not answer["ok"] or (n_species == 1 and answer["kind"] == "phenotype_switch" and family in COUNTED):
            continue
        _assert_harmless(ast.parse(answer["python"]))
        operator = ReorientationSpec(terms=[cue(program, values)]) if kind == "cue" else rule(program, values, "Random")
        try:
            run_model(vary(spec, {"dynamics.operators": [operator]}), showprogress=False)
        except ValueError as error:
            assert re.search(EXPECTED, str(error)), (index, str(error), answer["python"])
        ran += 1
        used |= set(re.findall(r'"block": "(\w+)"', json.dumps(program)))
    assert ran >= 12 and len(used) >= 40


@pytest.mark.parametrize("name", sorted(BLOCKS))
def test_every_block_runs_in_every_family_it_claims(name):
    definition = BLOCKS[name]
    kind = "cue" if definition["context"] == "cue" else "rule"
    dims, values = (6, 6), {"a": 0.3, "b": -1.5}
    for family in definition["families"]:
        n_species = 1 if family in LABELLED else 2
        ran = 0
        for seed in range(100):
            generator = Programs(seed, family, n_species, 2)
            generator.variables = ["before"]
            program = _around(name, generator.block(definition, 2, kind))
            spec = model([ReorientationSpec(terms=[cue(program, values)]) if kind == "cue" else rule(program, values)], family,
                         "hex", n_species, dims=dims, steps=2, density=1.0, traits={"r_b": 0.2, "kappa": 1.0} if family in LABELLED else {},
                         fields={"signal": np.full(dims, 0.5), "flow": np.ones((*dims, 2))})
            if not check(program, kind, values, model_context(spec))["ok"]:
                continue
            try:
                run_model(spec, showprogress=False)
            except ValueError as error:
                assert re.search(EXPECTED, str(error)), (seed, str(error))
                continue
            ran += 1
            if ran == 2:
                break
        assert ran == 2, family


# ------------------------------------------------------------------ operators in models

GROWTH = [b("divide", p=calc(par("r_b"), "*", calc(1, "-", b("crowding")))), b("die", p=par("r_d"))]


def growth(**options):
    return model([rule(GROWTH, {"r_b": 0.4, "r_d": 0.05}, "Growth")], **options)


@pytest.mark.parametrize("family", FAMILIES)
def test_models_with_blocks_are_saved_and_loaded(family, tmp_path):
    spec = growth(family=family)
    save_model_spec(spec, tmp_path / "model.json")
    loaded = model_spec_from_json(tmp_path / "model.json")
    assert loaded.dynamics.operators[0]["parameters"]["program"] == GROWTH
    assert_same_run(spec, loaded)
    assert model_spec_to_json(loaded) == model_spec_to_json(spec)
    with_cue = model([ReorientationSpec(terms=[cue([b("cue_keep")], beta=2.0)])], family)
    assert_same_run(with_cue, model_spec_from_json(model_spec_to_json(with_cue)))


def test_parameters_change_while_the_model_runs():
    path = "dynamics.operators[0].parameters.values"
    built = build_model(growth(steps=5))
    built.step()
    cells = counts_of(built.lgca)
    built.reconfigure({f"{path}.r_b": 0.0, f"{path}.r_d": 1.0})
    np.testing.assert_array_equal(counts_of(built.lgca), cells)
    built.step()
    assert counts_of(built.lgca).sum() == 0
    with pytest.raises(ValueError, match="'r_d' has no value yet"):
        built.reconfigure({path: {"r_b": 0.1}})


def test_values_can_be_varied_and_swept():
    path = "dynamics.operators[0].parameters.values.r_d"
    spec = growth(steps=6)
    assert vary(spec, {path: 0.5}).dynamics.operators[0]["parameters"]["values"] == {"r_b": 0.4, "r_d": 0.5}
    table = sweep(spec, grid={path: np.array([0.0, 0.2, 1.0])}, seeds=[1, 2], showprogress=False)
    population = table.groupby(table.columns[0])["population"].mean()
    assert population[0.0] > population[0.2] > population[1.0] == 0


@pytest.mark.needs_processes
def test_sweeps_in_other_processes_give_the_same_results():
    path = "dynamics.operators[0].parameters.values.r_b"
    tables = [sweep(growth(), grid={path: [0.1, 0.3]}, seeds=[1], n_jobs=n_jobs, showprogress=False) for n_jobs in (1, 2)]
    assert tables[0].population.tolist() == tables[1].population.tolist()


def test_operators_and_compiled_programs_are_copied():
    built = build_model(growth())
    operator = built.pipeline.operators[0]
    for duplicate in (copy.deepcopy(operator), pickle.loads(pickle.dumps(operator))):
        assert duplicate.parameters == operator.parameters and duplicate.compiled.source == operator.compiled.source
    assert copy.deepcopy(operator).compiled is operator.compiled, "code is shared"
    parameters = operator.parameters
    first = compile_program(parameters["program"], parameters["values"], parameters["title"])
    assert first is compile_program(copy.deepcopy(parameters["program"]), dict(parameters["values"]), parameters["title"])


def test_operators_say_what_they_read_and_write():
    program = [b("set_field", field="signal", value=b("field", field="other")), b("die")]
    dims = DIMS["square"]
    built = build_model(model([rule(program)], fields={"signal": np.zeros(dims), "other": np.ones(dims)}))
    operator = built.pipeline.operators[0]
    assert operator.dependencies() == {"signal", "other"} and operator.outputs() == {"signal", "nodes"}
    assert blocks.fields_read(program) == {"signal", "other"}
    assert describe_plugin("blocks.field").operator_kind == "field"


@pytest.mark.parametrize("operator, message", [
    (rule([b("die", p=par("r_d"))], title="Decay"), (
        r"'Decay' cannot run\. The parameter 'r_d' has no value yet.*In block 1, 'each cell dies with probability …'")),
    (rule([b("shuffle"), b("die", p=b("field", field="oxygen"))]), r"no field 'oxygen'.*In block 2"),
    ({"name": "blocks.reorientation", "parameters": {"program": [b("die")]}}, "must be 'blocks.birth_death'"),
    ({"name": "blocks.field", "parameters": {"program": [b("shuffle")]}}, "must be 'blocks.reorientation'"),
    (rule([b("die", p=b("own_trait", trait="r_b"))]), "needs cells with an identity"),
    ({"name": "blocks.birth_death", "parameters": {"program": [b("die")], "values": [1]}}, "must map the names"),
    ({"name": "blocks.birth_death", "parameters": {"programme": []}}, "programme"),
])
def test_errors_at_build_time_name_the_place(operator, message):
    with pytest.raises(ValueError, match=message):
        build_model(model([operator]))


def test_errors_of_cues_name_the_place():
    for program, message in (([b("cue_along", vector=b("field_gradient", field="oxygen"))], "no field 'oxygen'"),
                             ([b("die")], "Only cues for a direction fit here")):
        with pytest.raises(ValueError, match=message):
            build_model(model([ReorientationSpec(terms=[cue(program)])]))
    term = ReorientationTermSpec("blocks.cue", parameters={"program": [b("cue_keep")]}, sensed_species=0)
    with pytest.raises(ValueError, match="leave out sensed_species"):
        build_model(model([ReorientationSpec(terms=[term])]))


def test_a_wider_operator_may_run_a_narrow_program():
    assert_same_run(model([rule([b("shuffle")])]),
                    model([{"name": "blocks.birth_death", "parameters": {"program": [b("shuffle")]}}]))


@pytest.mark.parametrize("family", FAMILIES)
def test_a_failed_step_changes_nothing_and_names_the_block(family):
    dims = DIMS["square"]
    program = [b("die", p=0.5), b("set_field", field="signal", value=2),
               when(compare(b("step"), ">", 1), [b("divide", p=b("function", f="log", a=calc(b("step"), "-", 3)))])]
    built = build_model(model([rule(program, title="Logs")], family, fields={"signal": np.zeros(dims)}, steps=3))
    built.step()
    before = counts_of(built.lgca)
    with pytest.raises(ValueError, match=r"'Logs' failed: a probability is not a number.*In block 3\.1, 'each cell divides"):
        built.step()
    np.testing.assert_array_equal(counts_of(built.lgca), before)


def test_the_command_line_runs_models_with_blocks(tmp_path):
    from lgca.cli import main

    save_model_spec(growth(), tmp_path / "model.json")
    assert main(["validate", str(tmp_path / "model.json")]) == 0
    assert main(["run", str(tmp_path / "model.json"), "--output", str(tmp_path / "out")]) == 0
    assert (tmp_path / "out" / "metadata.json").exists()


def test_the_context_of_a_document():
    document = {"space": {"geometry": "lin", "dims": 30}, "state": {
        "n_species": 2, "restchannels": 1, "volume_exclusion": False, "fields": {
            "signal": {"$pattern": "constant", "value": 1}, "flow": {"$pattern": "vortex"},
            "map": {"$array": "ab", "shape": [30], "dtype": "f8"}, "matrix": {"$array": "ab", "shape": [30, 1]}}}}
    assert model_context(document, {"species": [{"name": "stem cells"}, {"name": "T"}]}) == {
        "family": "nove", "n_species": 2, "species": ["stem cells", "T"], "traits": [], "restchannels": 1, "dimensions": 1,
        "fields": {"signal": "scalar", "flow": "vector", "map": "scalar", "matrix": "vector"}}
    spec = model([], "ib", "cubic", traits={"r_b": 1.0}, fields={"flow": np.zeros((4, 5, 4, 3))})
    found = model_context(spec)
    assert (found["family"], found["dimensions"], found["traits"], found["fields"]) == ("ib", 3, ["r_b"], {"flow": "vector"})


# ------------------------------------------------------------------ words

@pytest.mark.parametrize("program, text", [
    ([b("die", species=1, channels="velocity", p=0.1)], "Every moving T cell dies with probability 0.1."),
    ([b("die", p=1)], "Every cell dies."),
    ([b("divide", p=calc(calc(1, "-", par("a")), "*", 2), into="same")],
     "Every cell divides with probability (1 − a) × 2; the daughter stays in its mother's channel."),
    ([b("become", species=0, to=1, p=0.5, into="same")], "Every stem cell becomes a T cell with probability 0.5."),
    ([when(compare(count(where="both"), ">=", 3), [b("die"), b("shuffle")], [b("change_field", field="signal", by=-1)])],
     ("If the number of cells here and at the neighbours is at least 3: every cell dies with probability 0.1; then cells spread at "
      "random over all channels; otherwise: signal falls by 1, but not below 0.")),
    ([when(b("own_species_is", species=1), [], [b("die")])], "Unless a cell is a T cell: every cell dies with probability 0.1."),
    ([b("choose_direction", species=0, cues=[b("cue_along", vector=b("flux", species=1), strength=2),
                                             b("cue_rest", strength=par("strength"))])],
     ("Every stem cell chooses its direction anew and prefers to move the way T cells at the neighbours move "
      "(strength 2) and to rest (strength).")),
    ([b("choose_direction", cues=[b("cue_keep"), when(compare(b("crowding"), ">", 0.5), [b("cue_rest")], [b("cue_nematic")])])],
     ("Every cell chooses its direction anew and prefers to go on the way the cells of its node move (strength 2), if crowding "
      "here is above 0.5, to rest (strength 1), otherwise to line up with the cells at the neighbours, either way (strength 2).")),
    ([when(b("logic", a=b("own_state_is"), op="and", b=compare(b("own_trait", trait="r_b"), "<", 1)),
           [b("die"), b("set_trait", trait="r_b", value=2)], [b("divide", p=0.5)])],
     ("If a cell rests and its r_b is below 1: every such cell dies with probability 0.1; then r_b of every such cell becomes 2; "
      "otherwise: every other cell divides with probability 0.5.")),
    ([b("remember", value=b("power", a=count(1), b=2), name="n")],
     "(number of T cells here)² is remembered as n."),
    ([b("die", p=calc(1, "-", b("power", a=calc(1, "-", par("attack")), b=count(1))))],
     "Every cell dies with probability attack for each of the T cells here."),
    ([b("rest_or_move", p=b("switch", x=b("crowding"), threshold=par("limit"), steepness=-5))],
     "Every cell rests with a probability that falls from 1 to 0 as crowding here passes limit (steepness −5), and moves otherwise."),
    ([b("die", p=calc(par("kill"), "*", b("hill", x=b("field", field="drug"), half=1, n=2)))],
     "Every cell dies with a probability that rises from 0 to kill with drug here (half of it at 1, steepness 2)."),
    ([b("choose_direction", cues=[b("cue_along", strength=1, vector=b("scale", a=-1, vector=b("density_gradient")))])],
     "Every cell chooses its direction anew and prefers to go away from cells (strength 1)."),
    ([], ""),
])
def test_programs_in_words(program, text):
    assert describe(program, context={"species": ["stem cells", "T"], "n_species": 2}) == text


@pytest.mark.parametrize("name, one, many", [
    ("infected", "an infected cell", "infected cells"), ("hunters", "a hunter", "hunters"), ("prey", "a prey", "prey"),
    ("tumour cells", "a tumour cell", "tumour cells"), ("type B", "a cell of type B", "cells of type B"),
    ("NK", "an NK cell", "NK cells"), ("T cell", "a T cell", "T cells"), ("macrophages", "a macrophage", "macrophages"),
    ("virus", "a virus cell", "virus cells"), ("bacteria", "a bacterium", "bacteria"), ("cells", "a cell", "cells"),
])
def test_names_of_cell_types_in_the_singular_and_the_plural(name, one, many):
    assert with_article(one_cell(name)) == one and many_cells(name) == many


def test_every_block_has_words():
    for name, definition in BLOCKS.items():
        kind = "cue" if definition["context"] == "cue" else "rule"
        text = describe(_around(name, b(name)), kind=kind)
        assert "%" not in text and "None" not in text and "  " not in text
        assert text or name == "if", name


# ------------------------------------------------------------------ phrases and keywords

@pytest.mark.parametrize("phrase", catalogue()["phrases"], ids=lambda phrase: phrase["id"])
def test_phrases_are_complete_rules(phrase):
    text = json.dumps(phrase["block"]).replace('"field": null', '"field": "signal"')
    found = check([json.loads(text)], context={"family": "ib" if "own_direction" in text else "classical", "species": ["a", "b"],
                                               "n_species": 1 if "own_direction" in text else 2, "traits": [], "restchannels": 1,
                                               "dimensions": 2, "fields": {"signal": "scalar"}})
    assert found["ok"] and not found["issues"] and "…" not in found["text"]


def test_keywords_belong_to_blocks():
    from lgca.blocks.phrases import KEYWORDS

    assert set(KEYWORDS) <= set(BLOCKS)
    assert not [name for name in BLOCKS if name not in KEYWORDS and name not in ("not", "choose", "variable")]


def test_a_check_gives_the_sentence_of_every_statement():
    program = [{"block": "die", "p": 0.1}, {"block": "divide", "p": 0.2}]
    answer = check(program)
    assert len(answer["sentences"]) == len(program)
    assert " ".join(answer["sentences"]) == answer["text"]
    assert check([{"block": "no_such_block"}])["sentences"] == []


def test_own_parameters_of_block_rules_have_short_names_in_studies():
    from lgca.model import ModelSpec, SpaceSpec, StateSpec, TimeSpec
    from lgca.pipeline import (
        InteractionPipelineSpec,
        ReorientationSpec,
        ReorientationTermSpec,
    )
    from lgca.study import sweep, vary
    growth = {"name": "blocks.birth_death", "parameters": {
        "program": [{"block": "die", "species": None, "channels": "all", "p": {"block": "parameter", "name": "loss"}}],
        "values": {"loss": 0.0}}}
    cue = ReorientationTermSpec(name="blocks.cue", parameters={
        "program": [{"block": "cue_rest", "strength": {"block": "parameter", "name": "calm"}}], "values": {"calm": 1.0}})
    spec = ModelSpec(space=SpaceSpec(geometry="square", dims=(6, 6)), state=StateSpec(density=0.5, restchannels=1),
                     time=TimeSpec(steps=1, seed=1),
                     dynamics=InteractionPipelineSpec(operators=[growth, ReorientationSpec(terms=[cue])]))
    changed = vary(spec, {"loss": 0.5, "calm": 3.0})
    assert changed.dynamics.operators[0]["parameters"]["values"] == {"loss": 0.5}
    assert changed.dynamics.operators[1].terms[0].parameters["values"] == {"calm": 3.0}
    table = sweep(spec, {"loss": [0.0, 1.0]}, seeds=[1], measure={"cells": lambda run: int(run.lgca.cell_density.sum())},
                  showprogress=False)
    assert table["cells"][0] > 0 and table["cells"][1] == 0
