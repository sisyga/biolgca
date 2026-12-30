"""The model zoo reproduces the results of its papers."""

from dataclasses import replace

import numpy as np
import pytest

from lgca import zoo
from lgca.lattice_state import LatticeState
from lgca.model import run_model
from lgca.zoo import allee_effect as allee
from lgca.zoo import clonal_go_or_grow as clonal
from lgca.zoo import evolution_modes as modes
from lgca.zoo import evolving_front, excitable_media, jamming
from lgca.zoo import mutational_meltdown as meltdown
from lgca.zoo import phenotypic_plasticity as plasticity


@pytest.mark.needs_processes
def test_every_entry_is_saved_and_runs_in_a_new_process(tmp_path):
    """build_spec is the model alone, without functions, so that it can be saved as a model file; a
    new Python process runs it, with or without ``--plugins``: a model file that names a rule of an
    entry imports the entry, which registers its rules."""
    import subprocess
    import sys

    from lgca.model import save_model_spec

    for name in zoo.ENTRIES:
        save_model_spec(zoo.load(name).build_spec(), tmp_path / f"{name}.json")
    script = (
        "import sys\n"
        "from lgca.cli import main\n"
        "for name in sys.argv[2:]:\n"
        "    path = f'{sys.argv[1]}/{name}.json'\n"
        "    if main(['validate', path, '--plugins', f'lgca.zoo.{name}']) != 0:\n"
        "        sys.exit(f'{name} does not validate')\n"
    )
    done = subprocess.run([sys.executable, "-c", script, str(tmp_path), *zoo.ENTRIES], capture_output=True,
                          text=True, cwd=tmp_path, timeout=300, check=False)
    assert done.returncode == 0, done.stderr
    fresh = subprocess.run([sys.executable, "-m", "lgca.cli", "validate", str(tmp_path / "jamming.json")],
                           capture_output=True, text=True, cwd=tmp_path, timeout=120, check=False)
    assert fresh.returncode == 0, fresh.stderr


def _grown(density, kappa=4.4, seeds=range(4), steps=600):
    runs = [run_model(allee.build_spec(density=density, kappa=kappa, seed=seed, steps=steps, record_every=steps),
                      showprogress=False) for seed in seeds]
    return [allee.final_density(run) > density for run in runs]


@pytest.mark.slow
def test_below_the_threshold_populations_decline_above_they_grow():
    """The simulated threshold lies near 0.25 (Fig 3), far below the mean-field 0.42."""
    assert not any(_grown(0.18))
    assert all(_grown(0.34))


@pytest.mark.slow
def test_with_repulsion_small_populations_grow():
    assert all(_grown(0.1, kappa=-4.4))


SMALL = {"hex": {"size": 60, "steps": 120}, "lin": {"geometry": "lin", "size": 401, "steps": 400}}


@pytest.mark.slow
@pytest.mark.parametrize("geometry", ["hex", "lin"])
@pytest.mark.parametrize("seed", [3, 4])
def test_the_three_regimes_of_the_paper(geometry, seed):
    summary = {number: plasticity.core_and_rim(run_model(plasticity.regime(number, seed=seed, **SMALL[geometry]),
                                                         showprogress=False).lgca)
               for number in (1, 2, 3)}
    # 1: no death; independent cells (κ ≈ 0) and the most migration
    assert -1.5 < summary[1]["all"] < 0.5
    # (without selection κ drifts: over 16 seeds 0.44 to 0.81 migrate, in regime 2 at most 0.32 on hex and 0.12 on lin)
    assert summary[1]["migrating"] > 1.3 * summary[2]["migrating"]
    # 2: attractive core (κ > 0), repulsive rim (κ < 0)
    assert summary[2]["core"] > 0.5 and summary[2]["rim"] < -0.5
    # 3: repulsive throughout, weaker at the rim
    assert summary[3]["all"] < -0.5 and summary[3]["core"] < summary[3]["rim"] < 0


@pytest.mark.slow
@pytest.mark.parametrize("seed", [3, 4])
def test_an_evolving_switch_turns_repulsive_and_speeds_up_growth(seed):
    runs = {evolve: clonal.core_and_rim(run_model(clonal.build_spec(size=80, steps=250, evolve_kappa=evolve,
                                                                    seed=seed), showprogress=False).lgca)
            for evolve in (True, False)}
    assert runs[True]["kappa"]["all"] < -0.4 and runs[False]["kappa"]["all"] == 0
    assert runs[True]["cells"] > 1.1 * runs[False]["cells"]
    assert runs[True]["r_b"]["all"] > 0.21 and runs[False]["r_b"]["all"] > 0.2  # drivers are selected


@pytest.mark.parametrize("alpha", [0.0, 2.0])
def test_contact_inhibition_sets_the_moving_fraction_in_a_full_tissue(alpha):
    spec = modes.build_spec(alpha=alpha, start="full", size=12, r_b=0.0, r_d=0.0, steps=1)
    spec = replace(spec, space=replace(spec.space, boundary="periodic"))  # every neighbour is full
    lattice = run_model(spec, showprogress=False).lgca
    counts = lattice.channel_pop[lattice.nonborder]
    moving = counts[..., :6].sum() / counts.sum()
    expected = modes.moving_fraction(alpha)
    assert abs(moving - expected) < 4 * np.sqrt(expected * (1 - expected) / counts.sum())


@pytest.mark.slow
@pytest.mark.parametrize("seed", [1, 2])
def test_contact_inhibition_holds_evolution_back(seed):
    """Drivers spread through a mixing tissue, but hardly beyond their gland when cells stop moving."""
    final = {}
    for alpha in (0.0, 10.0):
        _, record = modes.record(modes.build_spec(alpha=alpha, size=20, capacity=32, steps=600, r_m=1e-3,
                                                  seed=seed), every=600)
        final[alpha] = {key: record[key][-1] for key in ("n", "D", "r_b")}
        assert record["cells"][-1] > 0.9 * 20 * 20 * 32 * 0.5  # the tissue is full
    assert final[0.0]["n"] > 2 and final[10.0]["n"] < 1.5
    assert final[0.0]["D"] > final[10.0]["D"] and final[0.0]["r_b"] > final[10.0]["r_b"] + 0.01
    n, D = final[0.0]["n"], final[0.0]["D"]
    assert n >= 2 or D <= 1 / (2 - n) ** 2  # the bound of Noble et al.


def _observed(spec):
    """The model with the observables of Fig 5e recorded after the transient, as in the notebook."""
    from lgca.model import AnalysisSpec
    from lgca.simulation import ScalarTimeSeriesRecorder, Schedule

    recorder = ScalarTimeSeriesRecorder(
        metrics={"single_cells": jamming.single_cells, "correlation": jamming.velocity_correlation},
        schedule=Schedule(steps=range(jamming.TRANSIENT + 1, spec.time.steps + 1)))
    return replace(spec, analysis=AnalysisSpec(observers=[recorder]))


@pytest.mark.slow
def test_the_invasion_modes(tmp_path, monkeypatch):
    """Weak adhesion and a sparse matrix release single cells; a dense matrix or strong adhesion stops
    it; only adhesion correlates the movement of neighbours (Fig 5d, e)."""
    monkeypatch.chdir(tmp_path)

    def mode(beta, ecm):
        runs = [jamming.invasion_mode(run_model(_observed(jamming.build_spec(beta=beta, ecm=ecm, seed=seed)),
                                                showprogress=False)) for seed in (1, 2)]
        return {key: np.mean([run[key] for run in runs]) for key in runs[0]}

    free, confined, adhesive = mode(0.2, 0.2), mode(0.2, 5.0), mode(10.0, 0.2)
    assert free["single_cells"] > 4 * confined["single_cells"]
    assert free["single_cells"] > 4 * adhesive["single_cells"]
    assert adhesive["correlation"] > free["correlation"] + 0.2
    assert abs(confined["correlation"] - free["correlation"]) < 0.1
    assert list(tmp_path.iterdir()) == []  # the recordings are in the results, not in files


def test_the_first_deaths_do_not_depend_on_the_starting_kappa():
    change = []
    for seed in range(30):
        spec = plasticity.build_spec(geometry="lin", size=11, steps=1, seed=seed)
        kappa = LatticeState(run_model(spec, showprogress=False).lgca).cells["kappa"]
        change.append(np.mean(kappa) - np.mean(spec.state.traits["kappa"]))
    assert abs(np.mean(change)) < 0.15  # 0.8 if both came from the same random numbers


def test_gamma_sets_the_diffusion_coefficient():
    gamma = evolving_front.gamma_for(0.14)
    assert 4 / (4 + np.exp(gamma)) == pytest.approx(4 * 0.14)
    with pytest.raises(ValueError, match="between 0 and 1/4"):
        evolving_front.gamma_for(0.3)
    np.testing.assert_allclose(evolving_front.predicted_front([0, 10, 20], 0.2, 5.0),
                               5.0 + evolving_front.wave_speed(0.2) * np.array([0, 10, 20]))
    # Brunet and Derrida's correction for the discreteness of the front: 1 - π² / (2 ln²K), 0.77 at K = 100
    assert evolving_front.discreteness(100) == pytest.approx(0.7673, abs=1e-4)
    np.testing.assert_allclose(evolving_front.predicted_front([0, 10, 20], 0.2, 5.0, capacity=100),
                               5.0 + 0.7673 * evolving_front.wave_speed(0.2) * np.array([0, 10, 20]), rtol=1e-4)


def test_without_mutation_the_front_moves_near_the_fisher_kpp_speed():
    """Slower by the discreteness of the leading edge: 0.27 instead of 0.33 at K = 30."""
    record = evolving_front.record(evolving_front.build_spec(p_mu=0.0, length=200, width=4, capacity=30,
                                                             steps=400, seed=3), every=20)
    speed = np.polyfit(record["steps"][5:], record["front"][5:], 1)[0]
    assert 0.7 * evolving_front.wave_speed(0.2) < speed < evolving_front.wave_speed(0.2)
    assert np.all(record["alpha_mean"] == pytest.approx(0.2))


def test_the_fastest_cells_gather_at_the_front():
    record = evolving_front.record(evolving_front.build_spec(length=200, width=4, capacity=30, steps=400, seed=3),
                                   every=400)
    alpha, position = record["alpha"][-1], record["front"][-1]
    assert np.nanmean(alpha[position - 20:position]) > np.nanmean(alpha[:20]) + 0.1
    assert record["alpha_mean"][-1] > 0.25 and record["alpha_top"][-1] > record["alpha_mean"][-1]


@pytest.mark.slow
def test_spirals_persist_in_the_lgca_and_its_mean_field():
    run = run_model(excitable_media.build_spec(size=60, steps=300, record_every=100), showprogress=False)
    x, y = excitable_media.fractions(np.asarray(run.data["nodes"])[-1])
    assert 0.1 < x.mean() < 0.6 and 0.1 < y.mean() < 0.6  # still excited after 300 steps
    x_0, y_0 = excitable_media.fractions(np.asarray(run.data["nodes"])[0])
    pde = excitable_media.barkley(run.lgca, x_0, y_0, steps=300, record_every=100, probe=(30, 30))
    assert pde["x"].shape == (4, 60, 60) and pde["probe"].shape == (301, 2)
    assert 0.1 < pde["x"][-1].mean() < 0.6
    assert np.ptp(pde["probe"][150:, 0]) > 0.8  # the node goes around the excitation loop


@pytest.mark.slow
def test_moving_rescues_small_tumours_that_die_out_without_any_mutation():
    """At N₀ = N*/10 a node holds 18 cells: immobile tumours die out by chance, mobile ones invade."""
    table = meltdown.scan([0.1], [0.0, 16.0], seeds=range(3), p_p=0.0, p_d=0.0)
    assert list(table.columns) == ["n0", "gamma", "seed", "outcome"] and len(table) == 6
    outcomes = table.groupby("gamma")["outcome"].agg(set)
    assert outcomes[0.0] == {"cancer"} and outcomes[16.0] == {"extinct"}
    result, steps, history = meltdown.outcome(meltdown.build_spec(n0=0.1, gamma=0.0, seed=1), history=True)
    assert result == "cancer" and history["cells"][-1] >= meltdown.critical_size() and history["extent"][-1] > 1
