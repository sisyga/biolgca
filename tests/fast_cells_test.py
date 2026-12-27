"""The compiled core for identity-based models: cells with labels, traits and families (lgca/fast/cells.py, table.py)."""

import copy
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
        age = cells["age"] + 1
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
    assert [own.lgca.props["age"].dtype for own in (slow, fast)] == [np.int64] * 2


@pytest.mark.parametrize("volume_exclusion", [True, False])
def test_daughters_inherit_and_get_new_labels(volume_exclusion):
    @interaction(kind="birth_death", families=("ib", "nove_ib"))
    def split(state):
        cells = state.cells
        eager = (cells["generation"] < 2) & (state.density[cells.node] < 3)
        daughters = cells.divide(eager, new_family=True)
        cells.set_trait(daughters, "generation", cells["generation"][daughters] + 1)
        cells.set_trait(daughters, "mother", cells["own"][daughters])
        cells.set_trait(np.ones(len(cells), dtype=bool), "own", cells.label)

    fast = model("square", [split(), WALK], volume_exclusion=volume_exclusion, density=0.8,
                 traits={"generation": 0, "mother": 0, "own": 0})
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
    assert lgca.nodes.dtype == (np.uint64 if volume_exclusion else object)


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
    stopped.advance(8)
    stopped.lgca.nodes  # noqa: B018 - reading the cells changes nothing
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
    own = model("square", [WALK], volume_exclusion=volume_exclusion, traits={"r_b": 0.4})
    own.advance(2)
    lgca = own.lgca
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
