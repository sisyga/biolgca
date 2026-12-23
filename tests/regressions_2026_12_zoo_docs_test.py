"""Regressions in the examples, the model zoo and their notebooks, found in the December 2026 bug hunt."""

import re
import textwrap
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.distance import cdist

from lgca.model import build_model, run_model

# ------------------------------------------------------------------ examples


def _cells_per_species(spec):
    lgca = run_model(spec, showprogress=False).lgca
    return lgca.species_density[lgca.nonborder].sum((0, 1))


def test_the_species_of_the_multispecies_example_compete():
    """Without a capacity every species was limited by its own channels only, and the slow one grew as if it
    were alone."""
    from lgca.examples.multispecies_birth_death import build_spec

    spec = build_spec()
    alone = np.array(spec.dynamics.operators[0].parameters["birth_rate"]) * [0, 1]
    slow, slow_alone = [], []
    for seed in range(4):
        time = replace(spec.time, steps=300, seed=seed)
        slow.append(_cells_per_species(replace(spec, time=time))[1])
        operators = [{"name": "birth_death", "parameters": {"birth_rate": list(alone), "death_rate": [1.0, 0.01]}}]
        slow_alone.append(_cells_per_species(replace(
            spec, time=time, dynamics=replace(spec.dynamics, operators=operators)))[1])
    error = np.sqrt((np.var(slow, ddof=1) + np.var(slow_alone, ddof=1)) / 4)
    assert np.mean(slow) < np.mean(slow_alone) - 5 * error
    assert np.mean(slow) < 0.6 * np.mean(slow_alone)


def _far_from(geometry, dims, occupied, layer):
    """The nodes farther than ``layer`` from every occupied one."""
    from lgca.examples import tumour_spheroid as ts

    positions = np.stack([axis.ravel() for axis in ts._positions(geometry, dims)], axis=-1)
    return (cdist(positions, positions[occupied.ravel()]).min(axis=1) > layer + 1e-9).reshape(dims)


@pytest.mark.parametrize("geometry, dims", [("hex", (30, 30)), ("square", (30, 30)), ("moore", (24, 24, 24))])
def test_a_hollow_in_the_tissue_is_not_stirred_medium(geometry, dims):
    """A hole wider than the unstirred layer counted as medium and got its oxygen, in the middle of the tissue."""
    from lgca.examples import tumour_spheroid as ts

    distance = ts._distance(geometry, dims)
    shell = (distance >= 5) & (distance <= 8)
    far = _far_from(geometry, dims, shell, 3.0)
    assert far[distance < 5].any()
    np.testing.assert_array_equal(ts._stirred(geometry, dims, shell, 3.0), far & (distance > 8))
    # half a shell is open: the medium reaches in as far as the unstirred layer lets it
    half = shell & (ts._positions(geometry, dims)[0] < dims[0] / 2)
    np.testing.assert_array_equal(ts._stirred(geometry, dims, half, 3.0), _far_from(geometry, dims, half, 3.0))


@pytest.mark.parametrize("layer", [0.0, 1.0])
def test_a_closed_ring_of_single_nodes_encloses_its_hollow(layer):
    """Medium reaches the neighbours of the lattice, not the next but one: a ring one node thick is closed."""
    from lgca.examples import tumour_spheroid as ts

    dims = (20, 20)
    for row in (9, 10):  # the hexagonal rows are shifted by turns
        x, y = ts._positions("hex", dims)
        distance = np.hypot(x - x[9, row], y - y[9, row])
        disc = distance < 4.5
        ring = np.zeros(dims, dtype=bool)
        for i, j in np.argwhere(disc):  # the nodes of the disc with a neighbour outside
            ring[i, j] = not disc[np.hypot(x - x[i, j], y - y[i, j]) < 1.01].all()
        stirred = ts._stirred("hex", dims, ring, layer)
        np.testing.assert_array_equal(stirred, _far_from("hex", dims, ring, layer) & ~disc)


def test_the_core_of_a_spheroid_stays_without_oxygen_when_it_dissolves():
    """The stirred medium inside the dissolved core supplied it with 140 mmHg of oxygen, and cells divided there."""
    from lgca.examples import tumour_spheroid as ts

    spec = ts.build_spec("hex", dims=(40, 40), steps=1, radius=360.0)
    distance = ts._distance("hex", (40, 40))
    nodes = spec.state.nodes.copy()
    nodes[distance <= 5] = 0  # the necrotic core has dissolved
    fields = {**spec.state.fields, "medium": ts._stirred("hex", (40, 40), nodes.any(axis=(-2, -1)), 3.0)}
    model = build_model(replace(spec, state=replace(spec.state, nodes=nodes, fields=fields)))
    model.step()
    oxygen = model.lgca.oxygen[model.lgca.nonborder] * ts.DEFAULT.medium_oxygen
    assert oxygen[distance <= 5].max() < 1
    assert oxygen[0, 0] == pytest.approx(140, rel=1e-3)


@pytest.mark.parametrize("doubling_time", [20.0, 5.0, 1.0])
def test_the_cells_of_a_spheroid_double_in_the_doubling_time(doubling_time):
    """Cells that divide with probability p per step grow by the factor 1 + p, but p was 1 - 2^(-1/T), the
    probability of an event that a cell undergoes once: they doubled in 20.7 instead of 20 hours."""
    from lgca.examples import tumour_spheroid as ts

    parameters = ts.Parameters(doubling_time=doubling_time)
    assert (1 + ts.lattice_parameters(parameters)["division"]) ** doubling_time == pytest.approx(2)


def test_a_spheroid_refuses_to_double_faster_than_once_per_step():
    from lgca.examples import tumour_spheroid as ts

    with pytest.raises(ValueError, match="doubling_time must be at least 1 hour, one step"):
        ts.lattice_parameters(ts.Parameters(doubling_time=0.5))


# ------------------------------------------------------------------ zoo


@pytest.mark.parametrize("changes", [{"s_p": 2e-3}, {"s_d": 0.1}, {"p_p": 0.1}, {"p_d": 14e-6}])
def test_the_tumour_starts_at_the_critical_size_of_its_own_mutations(changes):
    """The start, the length and the end of a run used N* of the thesis' parameters whatever was passed."""
    from lgca.zoo import mutational_meltdown as meltdown

    size = {"s_p": 2 * 178.57, "s_d": 4 * 178.57, "p_p": 2 * 178.57, "p_d": 178.57 / 2}[next(iter(changes))]
    isolated = meltdown.isolated_nodes(1.0, nodes=2, **changes)
    np.testing.assert_allclose(isolated.state.nodes.sum(axis=1), size, atol=1)
    spec = meltdown.build_spec(n0=0.25, **changes)
    assert spec.state.nodes.sum() == pytest.approx(size / 4, abs=1)
    assert spec.space.dims == pytest.approx(16, abs=1)  # 4 N* / N0 nodes
    result, _, history = meltdown.outcome(meltdown.build_spec(n0=0.25, gamma=0.0, seed=1, **changes), history=True)
    assert result == "cancer" and history["cells"][-1] >= size - 1 and np.all(history["cells"][:-1] < size + 1)


@pytest.mark.parametrize("changes", [{}, {"p_p": 0.0, "p_d": 0.0}, {"p_p": 0.0}, {"p_d": 0.0}, {"s_p": 0.0}])
def test_a_tumour_without_a_critical_size_is_measured_by_that_of_the_thesis(changes):
    from lgca.zoo import mutational_meltdown as meltdown

    spec = meltdown.build_spec(n0=0.25, **changes)
    assert spec.state.nodes.sum() == 45 and spec.state.capacity == 179 and spec.space.dims == 16
    assert meltdown.isolated_nodes(1.0, nodes=2, **changes).state.nodes.sum() == 2 * 178
    assert meltdown.outcome(replace(spec, time=replace(spec.time, steps=0)))[0] == "undecided"


@pytest.mark.parametrize("changes", [
    {"r_b": np.linspace(0.4, 0.6, 45)}, {"mutation": None},
    {"mutation": {"probability": 0.1, "traits": {"r_b": 0.01}}},
])
def test_an_outcome_does_not_need_the_mutations_of_the_entry(changes):
    """``outcome`` reads N* from the spec's mutations, but runs a spec with others too."""
    from lgca.zoo import mutational_meltdown as meltdown

    spec = meltdown.build_spec(n0=0.25, steps=1)
    if "mutation" in changes:
        birth_death, *others = spec.dynamics.operators
        birth_death = {**birth_death, "parameters": {**birth_death["parameters"], **changes}}
        spec = replace(spec, dynamics=replace(spec.dynamics, operators=[birth_death, *others]))
    else:
        spec = replace(spec, state=replace(spec.state, traits=changes))
    assert meltdown.outcome(spec) == ("undecided", 1)


@pytest.mark.parametrize("excess", [0.0, 0.1])
def test_a_start_at_equilibrium_needs_more_births_than_deaths(excess):
    """The equilibrium 1 - delta / alpha_0 is empty or negative: an empty strip, 'n < 0', a division by zero or
    a tumour of one cell."""
    from lgca.zoo import evolving_front, mutational_meltdown

    for builder, alpha_0 in ((evolving_front.build_spec, 0.2), (mutational_meltdown.build_spec, 0.5),
                             (mutational_meltdown.isolated_nodes, 0.5)):
        with pytest.raises(ValueError, match=r"delta must be below alpha_0.*lgca\.study\.vary"):
            builder(alpha_0=alpha_0, delta=alpha_0 + excess)


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_a_front_without_an_equilibrium_ends_at_the_first_empty_column():
    """With delta >= alpha_0 the threshold 0.1 (1 - delta / alpha_0) K is not positive, and the front of an
    empty strip was its far end."""
    from lgca.study import vary
    from lgca.zoo import evolving_front

    assert evolving_front.front_position([5, 3, 0, 1, 0], -2.0) == 2
    assert evolving_front.front_position([0, 0, 0], 0.0) == 0
    assert evolving_front.front_position([5, 3, 1], 2.0) == 2  # as before
    spec = evolving_front.build_spec(length=30, width=2, capacity=20, steps=100, p_mu=0.0)
    record = evolving_front.record(vary(spec, {"death_rate": 0.4}), every=50)
    assert record["front"][0] == 2 and record["density"][-1].sum() == 0 and record["front"][-1] == 0


def test_a_founder_survives_as_often_as_the_meltdown_notebook_says():
    """The notebook gave 1 - delta / alpha_0 = 1/4, the formula of continuous time."""
    from lgca.zoo import mutational_meltdown as meltdown

    founders, alpha_0, delta = 1500, 0.5, 0.375
    spec = meltdown.isolated_nodes(nodes=founders, alpha_0=alpha_0, delta=delta, p_d=0.0, p_p=0.0, steps=40)
    nodes = np.zeros((founders, 3), dtype=np.int64)
    nodes[:, -1] = 1
    lgca = run_model(replace(spec, state=replace(spec.state, nodes=nodes, capacity=10_000)), showprogress=False).lgca
    survived = np.mean(lgca.cell_density[lgca.nonborder] > 0)
    expected = (alpha_0 - delta) / (alpha_0 * (1 - delta))
    assert expected == pytest.approx(0.4)
    assert survived == pytest.approx(expected, abs=4 * np.sqrt(0.4 * 0.6 / founders))


# ------------------------------------------------------------------ documentation


def test_the_research_models_page_counts_living_clones():
    """The page counted the families of ``lgca.props``, which keeps those of dead cells."""
    page = (Path(__file__).resolve().parents[1] / "docs/source/how_to/research_models.rst").read_text(encoding="utf-8")
    block = re.search(r"\.\. code-block:: python\n\n((?:(?: {3}.*)?\n)+)", page).group(1)
    namespace = {}
    exec(textwrap.dedent(block), namespace)  # noqa: S102
    lgca = namespace["result"].lgca
    living = {lgca.props["family"][label] for channel in lgca.nodes[lgca.nonborder].flat for label in channel}
    assert namespace["clones"] == len(living) < len(np.unique(np.asarray(lgca.props["family"])))
