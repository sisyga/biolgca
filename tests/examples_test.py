"""Each curated example shows the effect its description promises, reruns from its model file, and runs as a
script."""

import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from lgca.examples import alignment_spec, example_names, run_example
from lgca.examples import tumour_spheroid as ts
from lgca.model import (
    ModelSpec,
    SpaceSpec,
    StateSpec,
    TimeSpec,
    build_model,
    model_spec_from_json,
    model_spec_to_json,
    run_model,
)
from lgca.pipeline import InteractionPipelineSpec


def _polarization(lgca, nodes):
    flux = lgca.calc_flux(nodes.astype(float)).sum(axis=(0, 1))
    return float(np.linalg.norm(flux) / nodes.sum())


def _nematic_order(lgca, nodes):
    velocities = nodes[..., :lgca.velocitychannels].astype(float)
    angles = np.arctan2(lgca.c[1], lgca.c[0])
    return float(abs((velocities * np.exp(2j * angles)).sum()) / velocities.sum())


def _agreement_with_neighbours(lgca):
    occupied = lgca.cell_density[lgca.nonborder] > 0
    return lgca.calc_velocity_correlation()[lgca.nonborder][occupied].mean()


def test_alignment_orders_random_headings_into_streams():
    start, final = build_model(alignment_spec()).lgca, run_example("alignment").lgca

    # over 12 seeds: 0.00 +- 0.02 at the start and 0.85 +- 0.03 after 100 steps
    assert abs(_agreement_with_neighbours(start)) < 0.1
    assert _agreement_with_neighbours(final) > 0.7
    assert _polarization(final, final.nodes_t[0]) < 0.1


def test_nematic_alignment_orders_axes_but_not_directions():
    lgca = run_example("nematic_interaction").lgca
    final = lgca.nodes_t[-1]

    assert _nematic_order(lgca, final) > 0.2
    assert _polarization(lgca, final) < 0.1


def test_aggregation_concentrates_cells():
    lgca = run_example("aggregation").lgca

    assert lgca.dens_t[-1].var() > 2 * lgca.dens_t[0].var()


def test_chemotaxis_gathers_cells_at_high_signal():
    density = run_example("chemotaxis").lgca.dens_t[-1]

    assert density[40:].sum() / density.sum() > 0.4


def test_go_or_grow_shows_an_allee_effect_that_negative_kappa_removes():
    from lgca.examples.go_or_grow import build_spec
    from lgca.model import run_model

    allee = run_example("go_or_grow").lgca.n_t
    invasion = run_model(build_spec(kappa=-4.0), showprogress=False).lgca.n_t

    assert allee[0] == invasion[0] == 12
    assert allee[-1] < allee[0]
    assert invasion[-1] > 1000


def test_identity_tumor_grows_and_its_trait_varies():
    lgca = run_example("identity_tumor_growth", steps=60).lgca

    assert lgca.n_t[-1] > 5 * lgca.n_t[0]
    assert np.std(lgca.props["kappa"][1:]) > 0


def test_faster_dividing_species_dominates():
    lgca = run_example("multispecies_birth_death", steps=40).lgca
    per_species = lgca.nodes[lgca.nonborder].sum(axis=(0, 1, 3))

    assert per_species[0] > 2 * per_species[1]


def test_birth_rate_evolves_upwards():
    lgca = run_example("evolutionary_go_and_grow").lgca
    birth_rates = np.asarray(lgca.props["r_b"])

    def mean_birth_rate(nodes):
        return birth_rates[nodes[nodes > 0]].mean()

    assert mean_birth_rate(lgca.nodes_t[-1]) > mean_birth_rate(lgca.nodes_t[0]) + 0.05


# --------------------------------------------------------------------------------------- model files and scripts

@pytest.mark.parametrize("example_name", example_names())
def test_portable_examples_round_trip_and_reproduce_seeded_run(example_name):
    from lgca.examples import get_example_spec

    spec = get_example_spec(example_name)
    spec = replace(spec, time=replace(spec.time, steps=1))
    loaded = model_spec_from_json(model_spec_to_json(spec))

    original = run_model(spec, showprogress=False)
    replay = run_model(loaded, showprogress=False)

    np.testing.assert_array_equal(replay.lgca.nodes, original.lgca.nodes)


@pytest.mark.needs_processes
def test_example_runs_as_a_script_from_the_examples_folder():
    completed = subprocess.run(
        [sys.executable, "random_walk.py", "--steps", "1"],
        capture_output=True,
        text=True,
        cwd=Path(__file__).parents[1] / "lgca" / "examples",
    )

    assert completed.returncode == 0, completed.stderr
    assert "Random walk example" in completed.stdout


# ------------------------------------------------------------------------------------------- the tumour spheroid

@pytest.mark.parametrize("seed", [2002, 1])
def test_the_spheroid_grows_into_a_necrotic_core_a_quiescent_ring_and_a_proliferating_rim(seed):
    result = run_model(ts.build_spec("hex", dims=(50, 50), steps=120, seed=seed), showprogress=False)
    density = np.asarray(result.data["density"])  # every 24 hours
    radii = ts.layers(density, "hex")
    assert np.all(np.diff(radii["spheroid"]) > 25)  # µm per day: 33 +- 2 on the first, more later
    assert radii["necrotic"][0] == radii["quiescent"][0] == 0  # it starts with proliferating cells
    assert 0 < radii["necrotic"][-1] < radii["quiescent"][-1] < radii["spheroid"][-1]
    # outside in: proliferating cells (uptake 1), quiescent cells (0.4) and necrotic material (0)
    _, uptake = ts.radial_profile(ts.mean_uptake(result.lgca), "hex", density[-1])
    assert uptake[:3].max() < 0.3 and 0.3 < uptake[6] < 0.7 and uptake[11] > 0.95
    # oxygen runs out at the centre and is the medium's beyond the unstirred layer
    _, oxygen = ts.radial_profile(result.lgca.oxygen[result.lgca.nonborder], "hex", density[-1])
    assert oxygen[:4].max() * 140 < 0.5 and oxygen[-1] == pytest.approx(1)


def test_the_spheroid_runs_on_the_moore_lattice():
    model = build_model(ts.build_spec("moore", dims=(14, 14, 14), steps=2))
    oxygen = model.lgca.oxygen[model.lgca.nonborder]
    assert oxygen[7, 7, 7] < oxygen[0, 0, 0] == pytest.approx(1)  # solved when the model is built
    for _ in range(2):
        model.step()
    medium = model.lgca.medium[model.lgca.nonborder]
    cells = model.lgca.cell_density[model.lgca.nonborder]
    assert medium[cells > 0].max() == 0 and medium[0, 0, 0] == 1


def test_the_custom_rule_follows_its_formula():
    """One node with 2 cells and known neighbours: P(s') ~ exp(beta J_nb · J(s') + alpha R_nb · cells at rest)."""
    from itertools import combinations

    from lgca.examples.custom_rest_or_align import rest_or_align

    beta, alpha, runs = 0.6, 0.5, 4000
    nodes = np.zeros((3 * runs, 4), dtype=bool)  # 1D, 2 rest channels; independent copies of three nodes
    nodes[0::3] = [True, False, True, False]     # left: a cell moving right and one at rest
    nodes[1::3] = [True, True, False, False]     # the node that is looked at
    nodes[2::3] = [True, False, True, True]      # right: a cell moving right and two at rest
    model = build_model(ModelSpec(
        space=SpaceSpec(geometry="lin", dims=3 * runs), state=StateSpec(nodes=nodes, restchannels=2),
        time=TimeSpec(steps=1, seed=4),
        dynamics=InteractionPipelineSpec(operators=[rest_or_align(beta=beta, alpha=alpha)], propagation=False)))
    model.step()
    states = np.array([[channel in pair for channel in range(4)] for pair in combinations(range(4), 2)])
    flux, resting = 1 + 1, 1 + 2  # of the two neighbours
    weights = np.exp(beta * flux * (states[:, 0].astype(int) - states[:, 1]) + alpha * resting * states[:, 2:].sum(1))
    expected = weights / weights.sum()
    after = model.lgca.nodes[model.lgca.nonborder][1::3]
    found = np.array([np.all(after == state, axis=1).mean() for state in states])
    assert np.all(np.abs(found - expected) < 4.5 * np.sqrt(expected * (1 - expected) / runs))


def test_the_custom_rule_works_on_every_lattice_and_model():
    from lgca.examples.custom_rest_or_align import rest_or_align, rest_with_neighbors
    from lgca.testing import check_interaction

    check_interaction(rest_with_neighbors)
    check_interaction(rest_or_align)


@pytest.mark.needs_processes
def test_a_model_file_finds_the_custom_rule_by_its_name():
    """Files written before the rule was a stack name it ``custom.rest_or_align``; nothing imports the example."""
    code = ("from lgca.plugins import create_plugin, describe_plugin\n"
            "print(sorted(describe_plugin('custom.rest_or_align').parameter_specs))\n"
            "print(create_plugin('custom.rest_or_align', {'beta': 1.0}).parameters)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.splitlines() == ["['alpha', 'beta']", "{'beta': 1.0}"]
