"""Rules made of blocks do what their Python code, the built-in rules and calculations by hand say, in every family."""

import ast
import dataclasses
import itertools
import re

import numpy as np
import pytest

import lgca.zoo.evolution_modes
import lgca.zoo.jamming  # noqa: F401 - registers its rules
from lgca.blocks import (
    catalogue,
    check,
    model_context,
    node_positions,
    operator_name,
    to_python,
)
from lgca.blocks.catalogue import BLOCKS, COUNTED, FAMILIES, LABELLED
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

# --------------------------------------------------------------------------------------- programs and their code

DIMS = {"lin": (30,), "square": (8, 7), "hex": (8, 8), "cubic": (4, 5, 4), "moore": (4, 4, 4)}
TEMPLATES = {template["id"]: template for template in catalogue()["templates"]}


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


VALUES = {"rate": 0.3}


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


LARGE = {"geometry": "square", "dims": (60, 60), "steps": 1}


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


def assert_share(happened, tried, p):
    """``happened`` of ``tried`` independent events agree with the probability ``p`` (4.5 standard errors)."""
    assert tried > 200
    assert abs(happened / tried - p) < 4.5 * np.sqrt(p * (1 - p) / tried), (happened / tried, p)


def one_step(program, family, values=None, **options):
    """Cells before and after one step (without propagation), shape ``dims + (n_species, K)``."""
    options = {**LARGE, **options}
    spec = model([rule(program, values)], family, **options)
    built = build_model(spec)
    before = counts_of(built.lgca)
    built.step()
    return before, counts_of(built.lgca), built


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


EMPTY = {"field": "signal", "vector_field": "flow", "trait": "r_b", "boolean": compare(count(), ">", 1),
         "vector": b("flux", species=None, where="here")}


def from_the_toolbox(block):
    """A block with the defaults of the catalogue, and something in the slots that it leaves empty."""
    if isinstance(block, list):
        return [from_the_toolbox(one) for one in block]
    if not isinstance(block, dict):
        return block
    definition, found = BLOCKS[block["block"]], {"block": block["block"]}
    for argument in definition["arguments"]:
        value = block.get(argument["name"], argument["default"])
        found[argument["name"]] = EMPTY.get(argument["type"]) if value is None else from_the_toolbox(value)
    return found


@pytest.mark.parametrize("name", sorted(BLOCKS))
def test_every_block_runs_in_every_family_it_claims(name):
    definition = BLOCKS[name]
    program = _around(name, from_the_toolbox(b(name)))
    for family in definition["families"]:
        options = {"n_species": 1 if family in LABELLED else 2, "dims": (6, 6), "steps": 2, "density": 1.0,
                   "traits": {"r_b": 0.2} if family in LABELLED else {},
                   "fields": {"signal": np.full((6, 6), 0.5), "flow": np.ones((6, 6, 2))}}
        operator = (ReorientationSpec(terms=[cue(program, VALUES)]) if definition["context"] == "cue" else
                    rule(program, VALUES))
        run_model(model([operator], family, "hex", **options), showprogress=False)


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


# -------------------------------------------------------------------------- against the library and calculations

EXCLUSION = ("classical", "ib")
VELOCITIES = {"lin": 2, "square": 4, "hex": 6, "cubic": 6, "moore": 26}


def with_boundary(spec, boundary):
    return dataclasses.replace(spec, space=dataclasses.replace(spec.space, boundary=boundary))


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("channels", ["all", "velocity"])
def test_directions_have_the_boltzmann_weights_of_the_scores(family, channels):
    """Two moving cells and a resting one at every node; scores 0.8 to the right, 0.8 back to the left, 0.5 at rest."""
    nodes = np.zeros((60, 60, 5), dtype=bool if family in EXCLUSION else int)
    nodes[..., [0, 1, 4]] = 1
    right = b("direction", x=0.4, y=0)
    program = [b("choose_direction", channels=channels, cues=[b("cue_along", vector=right, strength=2),
                                                              b("cue_rest", strength=0.5)])]
    _, after, built = one_step(program, family, nodes=nodes, restchannels=1)
    c = LatticeState(built.lgca).c
    scores = np.append(0.8 * c[0], 0.5)
    chosen, moving = (range(5), 3) if channels == "all" else (range(4), 2)
    weights = np.exp(scores[chosen])
    if family in EXCLUSION:  # every set of distinct channels, by the product of the weights of its channels
        states = list(itertools.combinations(chosen, moving))
        p = np.array([weights[list(state)].prod() for state in states])
        expected = [p[[channel in state for state in states]].sum() / p.sum() for channel in chosen]
        found = after[..., 0, chosen].sum((0, 1))
        for channel in chosen:
            assert_share(found[channel], 3600, expected[channel])
    else:
        for channel in chosen:
            assert_share(after[..., 0, channel].sum(), 3600 * moving, weights[channel] / weights.sum())
    if channels == "velocity":
        assert (after[..., 0, 4] == 1).all()


@pytest.mark.parametrize("geometry", list(DIMS))
def test_directions_on_the_lattice_are_those_in_which_cells_move(geometry):
    """A gradient along x points along x, in every row of a hexagonal lattice, and cells go where they look."""
    dims = DIMS[geometry]
    inside = (slice(1, -1),) * len(dims)
    for axis in "xyz"[:len(dims)]:
        place = b("position", axis=axis, unit="nodes")
        for other in "xyz"[:len(dims)]:
            ones = b("direction", x=int(other == "x"), y=int(other == "y"), z=int(other == "z"))
            # |g + e| for the unit vector e along the axis is 2, across it √2
            length, _ = value_at(b("vector_length", vector=b("add_vectors", a=b("gradient", value=place), b=ones)),
                                 geometry=geometry)
            np.testing.assert_allclose(length[inside], 2 if axis == other else np.sqrt(2), atol=1e-9)
    v = VELOCITIES[geometry]
    for channel in range(v):
        nodes = np.zeros((*dims, v), dtype=int)
        centre = tuple(size // 2 for size in dims)
        for row in {centre, (*centre[:-1], centre[-1] - 1)}:
            nodes[:] = 0
            nodes[(*row, channel)] = 1
            spec = model([], "nove", geometry, nodes=nodes, restchannels=0, steps=1)
            spec = dataclasses.replace(spec, dynamics=dataclasses.replace(spec.dynamics, propagation="default"))
            built = build_model(spec)
            state = LatticeState(built.lgca)
            positions = node_positions(state)
            built.step()
            after = LatticeState(built.lgca).density
            there = positions[np.unravel_index(np.argmax(after), dims)]
            np.testing.assert_allclose(there - positions[row], state.c[:, channel], atol=1e-9)


def moments(spec):
    """Moving cells, resting cells, and the mean square of the density: enough to tell rules apart."""
    counts = counts_of(run_model(spec, showprogress=False))
    density = counts.sum((-1, -2))
    v = VELOCITIES[spec.space.geometry]
    return [*counts[..., :v].sum((0, 1, 3)), *counts[..., v:].sum((0, 1, 3)), (density ** 2).sum()]


def assert_same_distribution(operators, program, family, values=None, **options):
    options = {"dims": (40, 40), "geometry": "hex", "density": 3.0, "steps": 3, **options}
    found = np.array([[moments(model(rules, family, seed=seed, **options)) for seed in range(6)]
                      for rules in (operators, [rule(program, values)])], dtype=float)
    error = np.sqrt(found.var(axis=1, ddof=1).sum(0) / 6)
    assert (np.abs(found[0].mean(0) - found[1].mean(0)) < 5.5 * error + 1e-9).all(), found.mean(1)


ROOM = calc(1, "-", b("crowding"))


@pytest.mark.parametrize("family", FAMILIES)
def test_birth_and_death_is_birth_death(family):
    """With volume exclusion a daughter of the library's rule falls on a taken channel in proportion to the crowding."""
    assert_same_distribution([{"name": "birth_death", "parameters": {"birth_rate": 0.4, "death_rate": 0.2}}],
                             [b("divide_or_die", p_divide=calc(par("r_b"), "*", ROOM), p_die=0.2)], family, {"r_b": 0.4})


@pytest.mark.parametrize("family", FAMILIES)
def test_go_or_grow_is_that_of_the_library(family):
    """Death, division of resting cells and the density switch, as the rules go_or_grow.growth and go_or_rest."""
    rate = calc(0.4, "*", calc(1, "-", b("variable", name="crowd"))) if family not in EXCLUSION else 0.4
    program = [b("remember", value=b("crowding"), name="crowd"), b("die", p=0.1),
               b("divide", channels="rest", into="rest", p=rate),
               b("rest_or_move", p=b("switch", x=b("crowding"), threshold=0.4, steepness=4))]
    assert_same_distribution([
        {"name": "go_or_grow.growth", "parameters": {"r_b": 0.4, "r_d": 0.1, "when_full": "reject"}},
        {"name": "go_or_rest", "parameters": {"kappa": 4, "theta": 0.4, "when_full": "reject"}}], program, family)


@pytest.mark.parametrize("family", COUNTED)
def test_becoming_another_species_is_phenotype_switch(family):
    operators = [{"name": "phenotype_switch", "parameters": {"rates": [[0, 0.3], [0, 0]], "channels": channels}}
                 for channels in ("all", "same")]
    for operator, into in zip(operators, ("all", "same"), strict=True):
        assert_same_distribution([operator], [b("become", species=0, to=1, p=0.3, into=into)], family, n_species=2)


def test_the_rules_of_the_jamming_model():
    """Pressure, confinement, adhesion and the degraded matrix of the zoo's model, in one reorientation (Fig. 5)."""
    dims, K, rho_0, beta = (10, 10), 9, 2, 2.0
    ecm = b("field", field="ecm")
    neighbours = count(where="neighbours")
    critical = 7 * rho_0
    adhesion = calc(calc(neighbours, "*", b("extremum", which="max", a=calc(1, "-", calc(neighbours, "/", critical)), b=0)),
                    "/", 2 * critical)
    excess = calc(b("extremum", which="max", a=calc(count(), "-", rho_0), b=0), "/", K - rho_0)
    # the paper's gradient Σ c_i u(r + c_i) is 3 times the gradient on the hexagonal lattice
    program = [
        b("choose_direction", cues=[
            b("cue_along", vector=b("gradient", value=excess), strength=-6),
            b("cue_rest", strength=ecm),
            b("cue_along", vector=b("gradient", value=adhesion), strength=3 * beta),
            b("cue_along", vector=b("flux", where="neighbours"), strength=beta / 12),
            b("cue_rest", strength=calc(calc(beta, "*", count(channels="rest", where="neighbours")), "/", 6 * rho_0))]),
        b("set_field", field="ecm", value=calc(ecm, "*", calc(1, "-", calc(count(), "/", K))))]
    operators = [ReorientationSpec(terms=[
        ReorientationTermSpec("jamming.pressure", beta=2, parameters={"rho_0": rho_0}),
        ReorientationTermSpec("jamming.confinement", beta=1, parameters={"field": "ecm"}),
        ReorientationTermSpec("jamming.adhesion", beta=beta, parameters={"rho_0": rho_0})]),
        {"name": "jamming.degradation", "parameters": {"field": "ecm", "alpha": 1.0}}]
    specs = [with_boundary(model(rules, "classical", "hex", dims=dims, restchannels=K - 6, fields={"ecm": 1.0}), "reflecting")
             for rules in (operators, [rule(program[:1]), rule(program[1:])])]
    assert_same_run(*specs)


def test_the_rules_of_the_evolution_modes():
    """Drivers that multiply the birth rate and found clones, and cells that avoid crowds (zoo.evolution_modes)."""
    drivers = b("daughter_event", p=0.3, changes=[
        b("daughter_set", trait="r_b", value=calc(b("own_trait", trait="r_b"), "*", 1.1)), b("daughter_clone")])
    birth = b("choose", a=b("own_trait", trait="r_b"), condition=compare(count(), "<", 8), b=0)
    walk = [b("choose_direction", cues=[b("cue_neighbours", value=b("crowding"), strength=-2), b("cue_rest", strength=0.5)])]
    zoo_walk = ReorientationSpec(terms=[ReorientationTermSpec("evolution_modes.contact_inhibition", beta=2),
                                        ReorientationTermSpec("resting_bias", beta=0.5)])
    options = {"traits": {"r_b": 0.2}, "capacity": 8, "dims": (12, 12), "density": 3.0, "restchannels": 1}
    assert_same_run(model([zoo_walk], "nove_ib", "hex", **options), model([rule(walk)], "nove_ib", "hex", **options))
    found = []
    zoo_growth = {"name": "birth_death", "parameters": {
        "birth_rate": "r_b", "death_rate": 0.1, "crowding": False, "new_family": True,
        "mutation": {"probability": 0.3, "traits": {"r_b": {"value": 1.1, "operation": "multiply"}}}}}
    for growth in (zoo_growth, rule([b("divide_mutate", p=birth, changes=[drivers]), b("die", p=0.1)])):
        built = build_model(model([growth], "nove_ib", "hex", **{**options, "dims": (60, 60), "density": 2.0}))
        built.step()
        cells = LatticeState(built.lgca).cells
        changed = ~np.isclose(cells["r_b"], 0.2)
        np.testing.assert_allclose(np.asarray(cells["r_b"])[changed], 0.22)
        assert len(np.unique(np.asarray(cells["family"])[changed])) == changed.sum()
        found.append([len(cells), changed.sum()])
    # the zoo's daughters cannot die in the step of their birth, those of 'divide' and then 'die' can
    assert abs(found[0][0] - found[1][0]) < 0.03 * found[0][0]
    assert abs(found[0][1] - found[1][1]) < 5 * np.sqrt(2 * found[0][1])
