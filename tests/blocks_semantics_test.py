"""What blocks do, against calculations that do not use the library's samplers, and against its built-in rules."""

import dataclasses
import itertools

import numpy as np
import pytest
from blocks_test import (
    COUNTED,
    DIMS,
    FAMILIES,
    LABELLED,
    assert_same_run,
    assert_share,
    b,
    calc,
    check,
    compare,
    context,
    count,
    counts_of,
    model,
    one_step,
    par,
    rule,
    value_at,
    when,
)

import lgca.zoo.evolution_modes
import lgca.zoo.jamming  # noqa: F401 - registers its rules
from lgca.blocks import node_positions
from lgca.lattice_state import LatticeState
from lgca.model import build_model, run_model
from lgca.pipeline import ReorientationSpec, ReorientationTermSpec

EXCLUSION = ("classical", "ib")
VELOCITIES = {"lin": 2, "square": 4, "hex": 6, "cubic": 6, "moore": 26}


def with_boundary(spec, boundary):
    return dataclasses.replace(spec, space=dataclasses.replace(spec.space, boundary=boundary))


def full_nodes(family, number, channels, dims=(60, 60)):
    """The first ``number`` of the ``channels`` of every node hold one cell each."""
    nodes = np.zeros((*dims, channels), dtype=bool if family in EXCLUSION else int)
    nodes[..., :number] = 1
    return nodes


# ------------------------------------------------------------------ choose a direction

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


# ------------------------------------------------------------------ walls, crowds and order

@pytest.mark.parametrize("boundary", ["periodic", "reflecting", "absorbing"])
@pytest.mark.parametrize("geometry", list(DIMS))
def test_a_wall_is_no_empty_neighbour(geometry, boundary):
    nodes = np.ones((*DIMS[geometry], VELOCITIES[geometry] + 1), dtype=bool)
    for where in ("neighbours", "both"):
        program = [b("set_field", field="out", value=b("crowding", where=where))]
        spec = model([rule(program)], "classical", geometry, nodes=nodes, restchannels=1, steps=1,
                     fields={"out": np.zeros(DIMS[geometry])})
        built = build_model(with_boundary(spec, boundary))
        built.step()
        np.testing.assert_allclose(LatticeState(built.lgca).field("out"), 1)


@pytest.mark.parametrize("geometry", list(DIMS))
def test_cells_that_move_the_same_way_have_the_alignment_1(geometry):
    """Also on the Moore lattice, whose diagonal steps are longer."""
    for channel in range(VELOCITIES[geometry]):
        nodes = np.zeros((*DIMS[geometry], VELOCITIES[geometry]), dtype=int)
        nodes[..., channel] = 3
        for where in ("here", "both"):
            found, _ = value_at(b("alignment", where=where), geometry=geometry, nodes=nodes, n_species=1, restchannels=0)
            np.testing.assert_allclose(found, 1)


# ------------------------------------------------------------------ who acts

@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("single", [False, True])
def test_cells_that_rest_take_no_free_rest_channel_when_others_start_to_rest(family, single):
    """One cell rests, one moves, two rest channels: with probability 1 both rest afterwards."""
    if single and family in COUNTED:
        return
    rest = 1 if family == "nove_ib" else 2
    nodes = np.zeros((20, 20, 4 + rest), dtype=bool if family in EXCLUSION else int)
    nodes[..., [0, 4]] = 1
    program = [b("move", channels="all", to="rest", p=1), *[b("set_trait", trait="x", value=1)] * single]
    _, after, _ = one_step(program, family, nodes=nodes, dims=(20, 20), restchannels=rest,
                           traits={"x": 0.0} if family in LABELLED else None)
    assert after[..., 4:].sum() == 800 and after[..., 4].min() >= 1


@pytest.mark.parametrize("family", ["nove", "nove_ib"])
def test_blocks_act_on_the_cells_that_the_blocks_above_left(family):
    options = {"nodes": np.ones((20, 20, 5), dtype=int), "dims": (20, 20), "restchannels": 1}
    for program, factor in (([b("divide", p=1), b("divide", p=1)], 4),  # daughters divide again
                            ([b("divide", p=1), b("die", p=1)], 0), ([b("die", p=1), b("divide", p=1)], 0),
                            ([b("divide_or_die", p_divide=1, p_die=1)], 1),  # the mothers die, their daughters stay
                            ([b("divide_or_die", p_divide=1, p_die=0)], 2)):
        before, after, _ = one_step(program, family, **options)
        assert after.sum() == factor * before.sum(), program


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("single", [False, True])
def test_dividing_or_dying_at_once(family, single):
    """The numbers follow from the cells at the start; with volume exclusion the free channels do as well."""
    if single and family in COUNTED:
        return
    rest = 1 if family == "nove_ib" else 2
    nodes = full_nodes(family, 2, 4 + rest)
    program = [b("divide_or_die", p_divide=0.3, p_die=0.2), *[b("set_trait", trait="x", value=1)] * single]
    _, after, _ = one_step(program, family, nodes=nodes, restchannels=rest,
                           traits={"x": 0.0} if family in LABELLED else None)
    if family in EXCLUSION:
        assert_share(7200 - after[..., :2].sum(), 7200, 0.2)
        assert_share(after[..., 2:].sum(), 7200, 0.3)
    else:
        mean = after.sum() / 7200
        assert abs(mean - 1.1) < 4.5 * np.sqrt((0.21 + 0.16) / 7200)
    # a full node has no room, whoever dies
    _, after, _ = one_step([b("divide_or_die", p_divide=1, p_die=0.5)], "classical", nodes=full_nodes("classical", 6, 6),
                           restchannels=2)
    assert_share(after.sum(), 21600, 0.5)


@pytest.mark.parametrize("family", LABELLED)
def test_a_condition_follows_cells_that_divide_or_die(family):
    resting = b("own_state_is", state="rest")
    program = [when(resting, [b("divide_or_die", p_divide=0.5, p_die=0.5, into="velocity"),
                              b("set_trait", trait="x", value=1)], [b("set_trait", trait="x", value=2)])]
    before, _, built = one_step(program, family, traits={"x": 0.0}, density=1.0)
    cells = LatticeState(built.lgca).cells
    x = np.asarray(cells["x"])
    first = before.sum()
    assert set(x) == {1, 2}
    assert (x == 2).sum() == before[..., :4].sum()  # neither died nor were born
    assert (x[cells.label > first] == 1).all() and (cells.label > first).any()


# ------------------------------------------------------------------ traits

@pytest.mark.parametrize("family", LABELLED)
@pytest.mark.parametrize("into", ["all", "rest"])
def test_a_shared_trait_is_neither_lost_nor_gained(family, into):
    program = [b("set_trait", trait="x", value=b("random_uniform", low=0, high=1, each="cell"), p=b("switch", x=b("step"), threshold=1.5, steepness=-99)),
               b("divide_mutate", p=0.7, into=into, changes=[b("daughter_share", trait="x", share=0.25)])]
    first = model([rule(program[:1])], family, dims=(20, 20), traits={"x": 0.0, "y": 3.0})
    both = model([rule(program)], family, dims=(20, 20), traits={"x": 0.0, "y": 3.0})
    states = []
    for spec in (first, both):
        built = build_model(spec)
        built.step()
        states.append(LatticeState(built.lgca).cells)
    old, new = states
    assert len(new) > 1.1 * len(old) and (np.asarray(new["y"]) == 3).all()
    # node by node, and for the cells one by one: a quarter goes to the daughter
    totals = [np.bincount(cells.index, weights=cells["x"], minlength=400) for cells in states]
    np.testing.assert_allclose(*totals)
    values = dict(zip(old.label.tolist(), np.asarray(old["x"]).tolist(), strict=True))
    kept = np.array([new["x"][i] / values[label] for i, label in enumerate(new.label.tolist()) if label in values])
    assert np.isclose(kept, 1).sum() + np.isclose(kept, 0.75).sum() == len(old)
    assert np.isclose(kept, 0.75).sum() == len(new) - len(old)


@pytest.mark.parametrize("family", LABELLED)
def test_one_event_brings_all_its_changes_or_none(family):
    program = [b("divide_mutate", p=1, changes=[b("daughter_event", p=0.4, changes=[
        b("daughter_change", trait="x", by=1, high=None), b("daughter_set", trait="y", value=5), b("daughter_clone")])])]
    _, _, built = one_step(program, family, traits={"x": 0.0, "y": 3.0}, density=1.0)
    cells = LatticeState(built.lgca).cells
    x, y, clone = (np.asarray(cells[name]) for name in ("x", "y", "family"))
    daughters = cells.label > cells.label.max() - (len(cells) - np.sum(cells.label <= len(cells) // 2))
    np.testing.assert_array_equal(x == 1, y == 5)
    assert len(np.unique(clone[x == 1])) == (x == 1).sum() and len(np.unique(clone[x == 0])) == 1
    assert daughters[x == 1].all()


# ------------------------------------------------------------------ numbers that go wrong

def test_powers_of_cell_numbers_do_not_overflow():
    nodes = np.full((8, 8, 8), 5)
    for value, expected in ((b("power", a=count(), b=20), 40.0 ** 20), (b("power", a=count(), b=count()), 40.0 ** 40),
                            (b("power", a=2, b=count(where="both")), 2.0 ** 280), (b("power", a=par("two"), b=count(where="both")), 2.0 ** 280),
                            (b("power", a=count(), b=2), 1600), (b("power", a=calc(1, "-", par("p")), b=count()), 0.5 ** 40)):
        found, _ = value_at(value, nodes=nodes, restchannels=2, n_species=1, values={"two": 2, "p": 0.5})
        np.testing.assert_allclose(found, expected)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("single", [False, True])
def test_a_condition_keeps_undefined_numbers_out(family, single):
    """'If the signal is above 0' protects the logarithm of the signal, whichever block is inside."""
    if single and family in COUNTED:
        return
    signal = np.linspace(-1, 1, 3600).reshape(60, 60)
    log = b("function", f="log", a=calc(b("field", field="signal"), "+", 1))
    positive = compare(calc(b("field", field="signal"), "+", 1), ">", 1)
    extra = [b("set_trait", trait="x", value=1)] * single
    for inside in (b("die", p=log), b("divide", p=log), b("move", p=log, to="rest"), b("rest_or_move", p=log),
                   b("divide_or_die", p_divide=log, p_die=log), b("choose_direction", cues=[b("cue_rest", strength=log)])):
        before, after, _ = one_step([when(positive, [inside, *extra])], family, fields={"signal": signal * 2},
                                    traits={"x": 0.0} if family in LABELLED else None)
        np.testing.assert_array_equal(before[:30], after[:30])
        assert (before[30:] != after[30:]).any()
    cues = [when(positive, [b("cue_rest", strength=log)])]
    one_step([b("choose_direction", cues=cues), *extra], family, fields={"signal": signal * 2},
             traits={"x": 0.0} if family in LABELLED else None)


def test_undefined_numbers_say_what_to_do():
    log = b("function", f="log", a=-1)
    with pytest.raises(ValueError, match="'if' that leaves out"):
        one_step([b("die", p=log)], "nove")
    term = ReorientationTermSpec("blocks.cue", parameters={"title": "Up", "program": [b("cue_keep", strength=log)]})
    spec = model([ReorientationSpec(terms=[term])], "nove")
    with pytest.raises(ValueError, match="The rule 'Up' failed: a strength or a direction is not a finite number"):
        run_model(spec, showprogress=False)


def test_turning_needs_resting_cells_where_only_they_start_to_move():
    assert not check([b("move", channels="all", to="velocity")], context=context(restchannels=0))["ok"]
    assert check([b("move", channels="velocity", to="velocity")], context=context(restchannels=0))["ok"]


def test_a_schedule_is_true_again_and_again():
    treated = when(b("schedule", duration=2, period=par("cycle"), start=4), [b("change_field", field="signal", by=1)])
    spec = model([rule([treated], {"cycle": 5})], "nove", dims=(4, 4), fields={"signal": np.zeros((4, 4))})
    built, doses = build_model(spec), []
    for _ in range(12):
        built.step()
        doses.append(LatticeState(built.lgca).field("signal")[0, 0])
    np.testing.assert_array_equal(np.flatnonzero(np.diff([0, *doses])) + 1, [4, 5, 9, 10])
    answer = check([when(b("schedule"), [b("die")])])
    assert answer["text"] == "If the time step is one of the first 5 of every 50: every cell dies with probability 0.1."
    assert "if (state.step - 1) % 50 < 5:" in answer["python"]
    assert not check([when(b("schedule", period=0), [b("die")])])["ok"]


# ------------------------------------------------------------------ rules of the library, made of blocks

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


def test_new_blocks_in_words():
    for program, text in (
            ([b("divide_or_die", p_divide=0.2, p_die=0.1)],
             "Every cell divides with probability 0.2 and dies with probability 0.1, both decided at once."),
            ([b("choose_direction", cues=[b("cue_along", vector=b("gradient", value=count(channels="rest")))])],
             "Every cell chooses its direction anew and prefers to go towards more resting cells (strength 2)."),
            ([b("divide_mutate", changes=[b("daughter_event", p=0.1, changes=[b("daughter_change", trait="r_b", by=1), b("daughter_clone")]),
                                          b("daughter_share", trait="x")])],
             ("Every cell divides with probability 0.1; in the daughter, with probability 0.1 (r_b changes by 1, between 0 and 1 "
              "and it founds a new clone) and x is shared: the daughter takes 0.5 × that of its mother, which keeps the rest."))):
        assert check(program)["text"] == text
