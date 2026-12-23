"""Values of blocks at a node: the numbers of the running state, without touching the model."""

import copy

import numpy as np
import pytest

from lgca import get_lgca
from lgca.studio.values import busiest_node, values_at


def b(name, /, **arguments):
    return {"block": name, **arguments}


COUNT = b("count", species=None, channels="all", where="here")


@pytest.fixture
def lattice():
    np.random.seed(3)
    return get_lgca(geometry="hex", dims=(8, 6), density=0.4, restchannels=1, seed=3)


def test_values_are_those_of_the_state(lattice):
    program = [b("remember", name="before", value=COUNT),
               b("if", condition=b("compare", a=COUNT, op=">=", b=b("parameter", name="least")),
                 then=[b("die", p=b("arithmetic", a=b("variable", name="before"), op="*", b=0.5))], otherwise=[])]
    before, state = lattice.nodes.copy(), copy.deepcopy(lattice.rng.bit_generator.state)
    density = lattice.cell_density[lattice.nonborder]
    for node in (0, 17, 47):
        found = values_at(lattice, program, {"least": 2}, node)
        cells = density.flat[node]
        values = {tuple(entry["path"]): entry["value"] for entry in found["values"]}
        assert found["position"] == [node // 6, node % 6]
        assert values["program", 0, "value"] == cells
        assert values["program", 1, "condition"] is bool(cells >= 2)
        assert values["program", 1, "condition", "b"] == 2
        assert values["program", 1, "then", 0, "p"] == cells / 2
    assert (lattice.nodes == before).all() and lattice.rng.bit_generator.state == state


def test_what_has_no_number_says_why(lattice):
    program = [b("die", p=b("random_uniform", low=0, high=1, each="node")), b("die", p=b("parameter", name="missing")),
               b("choose_direction", cues=[b("cue_along", strength=1, vector=b("direction", x=3, y=4, z=0))]), 7, b("no such")]
    found = [(entry["value"], entry["why"]) for entry in values_at(lattice, program)["values"]]
    assert found == [(None, "random"), (None, "error"), ([5.0], None)]


def test_a_value_of_single_cells_has_none_at_a_node():
    lattice = get_lgca(ib=True, geometry="square", dims=(5, 5), density=0.5, seed=1)
    lattice.props["r_b"] = np.full(lattice.maxlabel + 1, 0.3)
    [entry] = values_at(lattice, [b("die", p=b("own_trait", trait="r_b"))])["values"]
    assert entry["value"] is None and entry["why"] == "cells"


def test_the_node_to_show_has_cells(lattice):
    density = lattice.cell_density[lattice.nonborder]
    assert density.flat[busiest_node(lattice)] > 0
