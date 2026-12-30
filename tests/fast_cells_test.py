"""The compiled core for identity-based models: cells with labels, traits and families (lgca/fast/cells.py, table.py)."""

import copy
import sys
import warnings
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from lgca import interaction, mutation_effect, reorientation_term
from lgca.lattice_state import LatticeState
from lgca.model import (
    AnalysisSpec,
    ModelSpec,
    SpaceSpec,
    StateSpec,
    TimeSpec,
    build_model,
    run_model,
)
from lgca.pipeline import InteractionPipelineSpec, ReorientationSpec
from lgca.pipeline import ReorientationTermSpec as Term
from lgca.rules import CellWeights
from lgca.simulation import (
    CallbackObserver,
    DensityRecorder,
    NodeRecorder,
    PopulationRecorder,
)

pytest.importorskip("lgca_core")

GEOMETRIES = {"lin": (150,), "square": (24, 18), "hex": (20, 16), "cubic": (7, 6, 5), "moore": (6, 5, 7)}
WALK = {"name": "random_walk"}


def model(geometry, operators, boundary="periodic", backend="fast", seed=1, volume_exclusion=True, **state):
    dims = GEOMETRIES[geometry]
    return build_model(ModelSpec(
        space=SpaceSpec(geometry=geometry, dims=dims, boundary=boundary),
        state=StateSpec(**{"density": 1.5, "restchannels": 2 if volume_exclusion else 1, "capacity": 8, "identity_based": True,
                           "volume_exclusion": volume_exclusion, **state}),
        dynamics=InteractionPipelineSpec(operators=operators), time=TimeSpec(steps=5, seed=seed)), backend=backend)


def cells(lgca):
    """label, node, channel and traits of all cells, by label."""
    own = LatticeState(lgca).cells
    order = np.argsort(own.label)
    return {"label": own.label[order], "node": own.index[order], "channel": own.channel[order],
            **{name: np.asarray(own[name])[order] for name in own.traits}}


def same(first, second):
    first, second = cells(first.lgca), cells(second.lgca)
    assert first.keys() == second.keys()
    for name in first:
        np.testing.assert_allclose(first[name], second[name], rtol=1e-12, err_msg=name)


def compiled(*models):
    for own in models:
        assert all(row["compiled"] for row in own.backend.report()), own.backend.report()


@pytest.mark.parametrize("volume_exclusion", [True, False])
@pytest.mark.parametrize("boundary", ["periodic", "reflect", "absorb"])
@pytest.mark.parametrize("geometry", GEOMETRIES)
def test_rules_without_chance_give_the_same_cells(geometry, boundary, volume_exclusion):
    """Traits, positions, coordinates, sums over nodes, fields and deaths; and where the cells go."""
    @interaction(kind="phenotype_switch", families=("ib", "nove_ib"))
    def learn(state):
        cells, density = state.cells, state.density
        gradient = state.gradient("food")[cells.node]
        around = state.neighbor_sum(density)[cells.node]
        flux = state.flux[cells.node][:, 0]
        age = cells["age"] + 1 + np.zeros(state.K, dtype=int)[cells.channel]
        cells.set_trait(np.ones(len(cells), dtype=bool), "age", age)
        energy = cells["energy"] + 0.1 * state.field("food")[cells.node] - 0.01 * around + 0.05 * gradient[:, 0] + 0.02 * flux
        energy[cells.in_channels("rest")] += 0.5
        cells.set_trait(np.arange(len(cells)), "energy", np.where(age % 2 == 0, energy, cells["energy"]))
        crowd = np.bincount(cells.index, weights=cells["energy"], minlength=density.size).reshape(state.dims)
        state.set_field("food", state.field("food") * 0.9 + 0.01 * crowd)

    @interaction(kind="birth_death", families=("ib", "nove_ib"))
    def starve(state):
        cells = state.cells
        x = cells.node[0]
        weak = (cells["energy"] < 0.2) | (x == 3) & (cells.channel == 1) | (cells["age"] > 3) & (cells["type"] == 1)
        cells.kill(weak)
        cells.set_trait(cells["type"] == 0, "energy", cells["energy"][cells["type"] == 0] * 1.01)

    dims = GEOMETRIES[geometry]
    fields = {"food": np.random.default_rng(3).random(dims)}
    slow, fast = (model(geometry, [learn(), starve()], boundary, backend, volume_exclusion=volume_exclusion, fields=fields,
                        traits={"energy": 0.5, "age": 0, "type": 0}) for backend in ("numpy", "fast"))
    for own in (slow, fast):
        energy, kind = own.lgca.props["energy"], own.lgca.props["type"]
        energy[:] = np.random.default_rng(4).random(len(energy))
        kind[:] = np.random.default_rng(5).integers(0, 2, len(kind))
    for _ in range(6):
        slow.step()
    fast.step()
    fast.advance(5)
    compiled(fast)
    assert 0 < len(cells(fast.lgca)["label"]) < fast.lgca.maxlabel
    same(slow, fast)
    np.testing.assert_allclose(slow.lgca.food, fast.lgca.food, rtol=1e-12)
    np.testing.assert_array_equal(slow.lgca.cell_density, fast.lgca.cell_density)
    assert [own.lgca.props["age"].dtype for own in (slow, fast)] == [int] * 2


@pytest.mark.parametrize("volume_exclusion", [True, False])
def test_daughters_inherit_and_get_new_labels(volume_exclusion):
    @interaction(kind="birth_death", families=("ib", "nove_ib"))
    def split(state):
        cells = state.cells
        cells.set_trait(np.ones(len(cells), dtype=bool), "steps", cells["steps"] + 1)  # not read after the division
        eager = (cells["generation"] < 2) & (state.density[cells.node] < 3)
        daughters = cells.divide(eager, new_family=True)
        cells.set_trait(daughters, "generation", cells["generation"][daughters] + 1)
        cells.set_trait(daughters, "mother", cells["own"][daughters])
        cells.set_trait(np.ones(len(cells), dtype=bool), "own", cells.label)

    fast = model("square", [split(), WALK], volume_exclusion=volume_exclusion, density=0.8,
                 traits={"generation": 0, "mother": 0, "own": 0, "steps": 0})
    lgca = fast.lgca
    lgca.props["own"][:] = np.arange(lgca.maxlabel + 1)
    first = lgca.maxlabel
    fast.advance(1)
    before = lgca.maxlabel
    fast.advance(3)
    compiled(fast)
    table = cells(lgca)
    labels = lgca.maxlabel + (not volume_exclusion)  # label 0 is a cell without volume exclusion, else an empty channel
    assert len(np.unique(table["label"])) == len(table["label"]) == labels and lgca.maxlabel > before > first  # nobody dies
    assert all(len(values) == lgca.maxlabel + 1 for values in lgca.props.values())
    np.testing.assert_array_equal(table["own"], table["label"])
    np.testing.assert_array_equal(table["steps"], 4)
    new = table["label"] > first
    mothers = table["mother"][new]
    assert np.all(mothers < table["label"][new])
    everyone = np.asarray(lgca.props["generation"])
    np.testing.assert_array_equal(table["generation"][new] >= 1, True)
    assert np.all(everyone <= 2)
    # the family tree is the tree of the cells
    family = np.asarray(lgca.props["family"])
    assert lgca.maxfamily == len(lgca.family_props["ancestor"]) - 1 == 1 + np.count_nonzero(new)
    np.testing.assert_array_equal(np.asarray(lgca.family_props["ancestor"])[family[table["label"][new]]], family[mothers])
    for parent, children in enumerate(lgca.family_props["descendants"]):
        assert all(lgca.family_props["ancestor"][child] == parent for child in children)
    assert lgca.nodes.dtype == (np.uint if volume_exclusion else object)


OPERATORS = [{"name": "birth_death", "parameters": {
    "birth_rate": "r_b", "death_rate": 0.05, "new_family": True, "mutation": {
        "probability": 0.3, "traits": {"r_b": {"distribution": "normal", "scale": 0.05, "bounds": [0, 1], "at_bounds": "redraw"}}}}},
    ReorientationSpec(terms=[Term("polar_alignment", beta=1.0, trait="turn"), Term("aggregation", beta=0.2)])]


@pytest.mark.parametrize("volume_exclusion", [True, False])
def test_a_seed_repeats_a_run_and_a_run_goes_on_from_its_state(volume_exclusion):
    def start():
        return model("hex", OPERATORS, seed=7, volume_exclusion=volume_exclusion, traits={"r_b": 0.4, "turn": 0.5})

    at_once, in_parts, stopped = start(), start(), start()
    at_once.advance(20)
    for _ in range(4):
        in_parts.advance(5)
    compiled(at_once)
    same(at_once, in_parts)
    assert at_once.lgca.family_props == in_parts.lgca.family_props
    stopped.advance(7)
    stopped.lgca.nodes  # noqa: B018 - reading the cells changes nothing
    stopped.step(export=False)
    other = copy.deepcopy(stopped)
    other.advance(12)
    same(at_once, other)
    stopped.use_backend("numpy")
    stopped.advance(2)
    stopped.use_backend("fast")
    stopped.advance(2)
    assert stopped._step == 12
    different = model("hex", OPERATORS, seed=8, volume_exclusion=volume_exclusion, traits={"r_b": 0.4, "turn": 0.5})
    different.advance(20)
    assert different.lgca.maxlabel != at_once.lgca.maxlabel or not np.array_equal(cells(different.lgca)["node"], cells(at_once.lgca)["node"])


@pytest.mark.parametrize("volume_exclusion", [True, False])
def test_changes_by_python_between_steps_count(volume_exclusion):
    grow = {"name": "birth_death", "parameters": {"birth_rate": 0.2}}
    own = model("square", [grow, WALK], volume_exclusion=volume_exclusion, traits={"r_b": 0.4, "extra": 1.0})
    own.advance(2)
    lgca = own.lgca
    extra = lgca.props.pop("extra")  # comes back after some divisions, with the values from before for the old cells
    own.advance(3)
    lgca.props["extra"] = np.append(extra, np.arange(len(extra), lgca.maxlabel + 1.0))
    own.advance(2)
    np.testing.assert_array_equal(lgca.props["extra"][:len(extra)], extra)
    assert set(lgca.props["extra"].tolist()) == {1.0, *range(len(extra), max(map(int, lgca.props["extra"])) + 1)}
    own.reconfigure({"birth_rate": 0.0})
    lgca.props["r_b"][5] = 0.9
    state = LatticeState(lgca, kind="birth_death")
    state.cells.kill(state.cells.label > 100)
    state.commit()
    own.advance(2)
    table = cells(lgca)
    assert table["label"].max() == 100 and table["r_b"][table["label"] == 5] == [0.9]
    assert lgca.cell_density[lgca.nonborder].sum() == len(table["label"]) == 100 + (not volume_exclusion)


def test_a_failed_step_leaves_no_trace():
    """The step in which a check of a rule fails is not made, by the core or by NumPy after it."""
    @interaction(kind="birth_death", families=("ib", "nove_ib"))
    def grow(state):
        cells = state.cells
        daughters = cells.divide(state.rng.random(len(cells)) < 0.3, new_family=True)
        cells.set_trait(daughters, "size", cells["size"][daughters] / 2)
        if len(cells) > 900:
            raise ValueError("too many cells")

    own = model("square", [grow(), WALK], volume_exclusion=False, traits={"size": 1.0})
    with pytest.raises(ValueError, match="too many cells") as caught:
        own.advance(50)
    assert "rolled back" in "".join(caught.value.__notes__)
    compiled_steps, lgca = own._step, own.lgca
    assert 0 < compiled_steps < 50
    table = cells(lgca)
    assert 500 < len(table["label"]) <= 900 and len(table["label"]) == lgca.maxlabel + 1
    assert all(len(values) == lgca.maxlabel + 1 for values in lgca.props.values())
    assert lgca.maxfamily == max(table["family"]) == len(lgca.family_props["descendants"]) - 1


def test_a_step_that_fails_after_the_core_changed_a_field():
    """NumPy runs a part of the step: the core has to forget its own part of it, too."""
    @interaction(kind="field", families=("ib", "nove_ib"))
    def rise(state):
        state.set_field("u", state.field("u") + 1.0)

    @interaction(kind="birth_death", families=("ib", "nove_ib"))
    def sort(state):
        np.argsort(state.cells.label)

    own = model("square", [sort(), rise(), WALK], fields={"u": np.zeros(GEOMETRIES["square"])})
    own.advance(2)
    run, backend = own.backend._run, own.backend

    def interrupted(*args):
        run(*args)
        raise RuntimeError("after the step of the core")

    backend._run = interrupted
    with pytest.raises(RuntimeError, match="after the step"):
        own.advance(1)
    backend._run = run
    own.advance(2)
    np.testing.assert_array_equal(own.lgca.u, 4.0)


def test_a_rule_of_numpy_in_between():
    """A rule that cannot be recorded runs in NumPy, the others around it in the core."""
    seen = []

    @interaction(kind="phenotype_switch", families=("ib", "nove_ib"))
    def ages(state):
        cells = state.cells
        order = np.argsort(cells.label)  # sorting is not recorded
        cells.set_trait(order[:3], "old", True)
        seen.append(len(cells))

    own = model("square", [OPERATORS[0], ages(), WALK], traits={"r_b": 0.4, "old": False})
    own.advance(6)
    assert [row["compiled"] for row in own.backend.report()] == [True, False, True]
    assert len(seen) >= 6 and own.lgca.props["old"].dtype == bool
    assert np.count_nonzero(own.lgca.props["old"].values) >= 3
    assert all(len(values) == own.lgca.maxlabel + 1 for values in own.lgca.props.values())


def test_a_rule_of_numpy_finds_the_cells_in_their_order():
    """Without volume exclusion the oldest cells come first, also after the core has moved them."""
    @interaction(kind="birth_death", families="nove_ib")
    def the_oldest_die(state):
        state.cells.divide(np.argsort(state.cells["age"])[-3:])
        state.cells.kill(np.argsort(state.cells.label * 0, kind="stable")[:3])

    own = model("square", [the_oldest_die(), WALK], volume_exclusion=False, traits={"age": 0})
    own.advance(5)
    assert [row["compiled"] for row in own.backend.report()] == [False, True]
    assert cells(own.lgca)["label"].tolist() == list(range(15, own.lgca.maxlabel + 1))


@pytest.mark.parametrize("volume_exclusion", [True, False])
def test_weights_per_cell(volume_exclusion):
    """Cells with strong preferences go where these say; the others share what is left."""
    @reorientation_term(coupling="channels", name="fast_cells_test.home", replace=True)
    def home(state):
        cells = state.cells
        wanted = np.arange(state.K) == cells["home"][:, None]
        return CellWeights(cells.label, np.where(wanted, 40.0, 0.0))

    own = model("square", [ReorientationSpec(terms=[home(beta=1.0)])], volume_exclusion=volume_exclusion, density=1.0, traits={"home": 0})
    homes = own.lgca.props["home"]
    homes[:] = np.random.default_rng(0).integers(0, own.lgca.K, len(homes))
    own.lgca.enable_propagation = False
    own.advance(1)
    compiled(own)
    table = cells(own.lgca)
    at_home = table["channel"] == table["home"]
    if volume_exclusion:  # one of the cells of a node with the same home gets it
        assert np.all(np.unique(table["node"] * 100 + table["home"]).size == at_home.sum())
    else:
        assert at_home.all()

        @interaction(kind="phenotype_switch", families=("ib", "nove_ib"))
        def gather(state):  # all channels are the same number then
            state.cells.move(np.ones(len(state.cells), dtype=bool), [2])
            state.cells.set_trait(np.ones(len(state.cells), dtype=bool), "home", state.counts[..., 0, 2][state.cells.node])

        own = model("square", [gather()], volume_exclusion=False, density=1.0, traits={"home": 0})
        own.lgca.enable_propagation = False
        own.advance(1)
        compiled(own)
        table = cells(own.lgca)
        np.testing.assert_array_equal(table["home"], np.bincount(table["node"])[table["node"]])


def test_effects_written_in_python_and_floats_in_a_trait_of_integers():
    @mutation_effect(name="fast_cells_test.jump", replace=True)
    def jump(rng, size, large=0.5):
        return np.where(rng.random(size) < 0.5, large, -0.25 * rng.exponential(1.0, size))

    mutation = {"level": {"function": "fast_cells_test.jump", "large": 0.5}}
    own = model("square", [{"name": "birth_death", "parameters": {"birth_rate": 0.3, "mutation": mutation}}, WALK], traits={"level": 0})
    own.advance(10)
    compiled(own)
    levels = own.lgca.props["level"]
    assert levels.dtype == float
    changed = levels.values[levels.values != 0]
    assert np.any(changed == 0.5) and np.any(changed < 0)


@pytest.mark.parametrize("numbers", [
    pytest.param("labels", marks=pytest.mark.skipif(sys.maxsize < 2 ** 32, reason="NumPy has 32 bits for them, too")), "integers"])
def test_numbers_that_the_core_cannot_hold_are_left_to_numpy(numbers):
    """Labels of more than 32 bits, and integers that a float rounds, here codes that name all ancestors of a cell."""
    @interaction(kind="birth_death", families=("ib", "nove_ib"))
    def grow(state):
        cells = state.cells
        cells.set_trait(np.ones(len(cells), dtype=bool), "code", 2 * cells["code"] + 1)
        cells.divide(state.rng.random(len(cells)) < 0.02, "rest")

    if numbers == "integers":
        own = model("square", [grow()], traits={"code": 0})
    else:
        own = model("square", [{"name": "birth_death", "parameters": {"birth_rate": 0.3, "death_rate": 0.1}}, WALK])
        own.lgca.maxlabel = 2 ** 32 - 2000
    own.advance(5)
    compiled(own)
    own.advance(55)
    table = cells(own.lgca)
    assert own.backend.unsupported and len(np.unique(table["label"])) == len(table["label"])
    if numbers == "labels":
        assert own.lgca.maxlabel > 2 ** 32
    else:
        assert set(table["code"].tolist()) == {2 ** 60 - 1}


def test_the_core_refuses_programs_that_do_not_fit():
    """A mistake in what it is given must not make it read or write outside its memory, or read old values."""
    import lgca_core

    core = lgca_core.Core(64, 4, True, True)
    nodes, cell = core.add_global(64), core.add_global(0)

    def add(*stages, registers=8, version=1):
        stages = [(before, np.array(code, dtype=np.int32), over) for before, code, over in stages]
        return core.add_program(stages, [1.0], registers, [], [], None, None if version is None else (version, None, None, []))

    copy_one, fill, read = [61, 1, 1, 1, 0], [2, 0, 2, cell, 0], [1, 1, 1, 1, cell]
    divide = [(9, 1, [cell], [], [])]
    add(([], copy_one + fill, 1), ([], read, 1))
    for stages, options in [
            ([([], copy_one, 0)], {"registers": 2 ** 22}),  # whose size in memory overflows with 32 bits
            ([([], copy_one, 0)], {"version": None}),  # does not say what becomes of the cells
            ([([], [61, 1, 1, 0, 1], 0)], {}),  # writes over the constant
            ([([], [61, 1, 1, 8, 0], 0)], {}),  # behind the last register
            ([([], [91, 2, 1, 1, 2, 0, 61, 1, 1, 3, 0, 92, 0, 6, 5, 1, 1, 3, 0, 0], 0)], {}),  # one register twice
            ([([], read, 1)], {}),  # never written
            ([([], fill, 1), (divide, read, 2)], {"version": 2}),  # written for the cells before the division
            ([([], [1, 1, 1, 1, nodes], 1)], {}),  # nodes read as cells
            ([([(1, 0, [nodes], [None], [])], [], 0)], {}),  # a sum that goes nowhere
            ([([], [96, 1, 2, 1, nodes, 0], 0)], {})]:  # a sum over neighbours that nobody has described
        with pytest.raises(ValueError):
            add(*stages, **options)
    with pytest.raises((ValueError, OverflowError)):
        lgca_core.Core(2 ** 40, 2 ** 40, True, False)


@pytest.mark.parametrize("volume_exclusion", [True, False])
def test_recorders_get_the_cells_from_the_core(volume_exclusion):
    spec = model("hex", OPERATORS, volume_exclusion=volume_exclusion, traits={"r_b": 0.4, "turn": 0.5}).spec
    results = []
    for observers in ([NodeRecorder(), DensityRecorder(), PopulationRecorder()], [DensityRecorder(), CallbackObserver(lambda *_: None)]):
        results.append(run_model(replace(spec, analysis=AnalysisSpec(observers=observers)), False, backend="fast").lgca)
    first, second = results  # recorders alone read the core, together with others the model
    np.testing.assert_array_equal(first.dens_t, second.dens_t)
    np.testing.assert_array_equal(first.dens_t[-1], first.cell_density[first.nonborder])
    np.testing.assert_array_equal(first.n_t, first.dens_t.sum(axis=(1, 2)))
    np.testing.assert_array_equal(first.nodes_t[-1], first.nodes[first.nonborder])
    counts = np.vectorize(len)(first.nodes_t) if first.nodes_t.dtype == object else first.nodes_t > 0
    np.testing.assert_array_equal(counts.sum(axis=-1), first.dens_t)
    same(SimpleNamespace(lgca=first), SimpleNamespace(lgca=second))


@pytest.mark.parametrize("name", ["evolving_front", "evolution_modes", "clonal_go_or_grow", "phenotypic_plasticity"])
def test_published_models_run_in_the_core(name):
    from lgca import zoo

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        own = build_model(zoo.load(name).build_spec(), backend="fast")
        own.advance(3)
    compiled(own)
