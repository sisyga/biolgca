"""Runs, sweeps and the command line with the compiled core (backend="fast"): the same observations as step by step,
the same statistics as NumPy, and a record from which a run can be repeated."""

import json
import os
import signal
import threading
import warnings
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from lgca import explore, interaction
from lgca.lattice_state import ContractWarning, LatticeState
from lgca.model import (
    AnalysisSpec,
    ModelSpec,
    SpaceSpec,
    StateSpec,
    TimeSpec,
    build_model,
    run_model,
    save_model_spec,
)
from lgca.pipeline import (
    InteractionPipelineSpec,
    ReorientationSpec,
    ReorientationTermSpec,
)
from lgca.provenance import sha256
from lgca.simulation import (
    CallbackObserver,
    DensityRecorder,
    FieldRecorder,
    NodeRecorder,
    PerTypeRecorder,
    PopulationRecorder,
    RunData,
    ScalarTimeSeriesRecorder,
    Schedule,
    SimulationRunner,
)
from lgca.study import final_population, sweep, vary

pytest.importorskip("lgca_core")

GROWTH = {"name": "birth_death", "parameters": {"birth_rate": 0.1, "death_rate": 0.02}}


def model(*rules, dims=(16, 14), steps=23, seed=5, observers=(), **state):
    return ModelSpec(space=SpaceSpec(geometry="hex", dims=dims, boundary="reflect"),
                     state=StateSpec(**{"density": 1.0, "restchannels": 1, "capacity": 8, **state}),
                     time=TimeSpec(steps=steps, seed=seed),
                     dynamics=InteractionPipelineSpec(operators=[GROWTH, *rules, {"name": "random_walk"}]),
                     analysis=AnalysisSpec(observers=observers))


def backend_of(metadata):
    record = metadata["provenance"]["backend"]
    return record["name"], {row["name"].rpartition(".")[2]: row["compiled"] for row in record.get("rules", ())}


@pytest.mark.parametrize("volume_exclusion", [True, False])
@pytest.mark.parametrize("n_species", [1, 2])
@pytest.mark.parametrize("numpy_too", [False, True])
def test_observers_see_the_same_as_in_a_run_step_by_step(volume_exclusion, n_species, numpy_too):
    """The runner makes the steps that nobody looks at in one go; a rule that the core cannot run is in between."""
    @interaction(kind="field", families=("classical", "nove"))
    def trace(state):
        state.set_field("u", 0.9 * state.field("u") + 0.1 * state.density)

    @interaction(kind="birth_death", families=("classical", "nove"))
    def mean_death(state):
        state.remove_cells(0.01 * float(state.density.mean()))  # a number from the state: runs in NumPy

    seen = []

    def observers():
        seen.append([])
        return [PopulationRecorder(), DensityRecorder(Schedule(every=2)), NodeRecorder(Schedule(steps=[0, 3, 4, 22])),
                PerTypeRecorder(Schedule(every=7)), FieldRecorder("u", Schedule(every=10)),
                ScalarTimeSeriesRecorder({"left": lambda lgca: int(lgca.cell_density[lgca.nonborder][0].sum())},
                                         Schedule(every=5)),
                CallbackObserver(lambda lgca, step, own=seen[-1]: own.append(lgca.nodes.sum()), Schedule(steps=[9, 23]))]

    rules = [trace(), *([mean_death()] if numpy_too else [])]
    first, second = (build_model(model(*rules, observers=observers(), volume_exclusion=volume_exclusion,
                                       n_species=n_species, fields={"u": np.zeros((16, 14))}), backend="fast")
                     for _ in range(2))
    for _ in range(2):  # the second run goes on where the first one ended
        result = first.run(showprogress=False)
        watched = second.spec.analysis.observers
        SimulationRunner(second.lgca, 23, watched, showprogress=False, context=second,
                         step_function=lambda lgca, step, runner: second.step()).run()
        expected = RunData.from_run(second.lgca, watched)
        assert list(result.data) == list(expected)
        for name in expected:
            np.testing.assert_array_equal(result.data.steps(name), expected.steps(name))
            np.testing.assert_array_equal(result.data[name], expected[name])
        for name in ("nodes", "cell_density", "u"):
            np.testing.assert_array_equal(getattr(first.lgca, name), getattr(second.lgca, name))
    assert seen[0] == seen[1]
    assert backend_of(result.metadata) == ("fast", {"birth_death": True, "trace": True, "random_walk": True,
                                                    **({"mean_death": False} if numpy_too else {})})


def test_a_step_that_fails_ends_the_run_as_with_numpy():
    @interaction(kind="birth_death", families=("classical", "nove"))
    def breaks(state, at=17):
        state.remove_cells(0.01 if state.step < at else 1.5)

    ends = []
    for backend in ("numpy", "fast"):
        observers = [PopulationRecorder(Schedule(every=5)), NodeRecorder(Schedule(steps=[2, 16, 17, 18]))]
        compiled = build_model(model(breaks(), observers=observers), backend=backend)
        with pytest.raises(ValueError, match="between 0 and 1") as failure:
            compiled.run(showprogress=False)
        lgca, runtime = compiled.lgca, compiled.metadata["runtime"]
        np.testing.assert_array_equal(lgca.nodes_t[-1], lgca.nodes[lgca.nonborder])  # the state after step 16
        ends.append((failure.value.__notes__, lgca.n_steps.tolist(), lgca.nodes_steps.tolist(), runtime["failed_step"],
                     runtime["end_step"]))
    assert ends[0] == ends[1] and ends[0][1:] == ([0, 5, 10, 15], [2, 16], 17, 16)


@pytest.mark.needs_threads
@pytest.mark.skipif(os.name == "nt", reason="os.kill ends the process on Windows")
def test_an_interrupted_run_keeps_the_state_and_the_number_of_steps_together():
    compiled = build_model(model(steps=10 ** 6, observers=[PopulationRecorder(Schedule(every=1000)), CallbackObserver(
        lambda lgca, step: threading.Timer(0.2, os.kill, (os.getpid(), signal.SIGINT)).start(),
        Schedule(steps=[1000]))]), backend="fast")
    before = signal.signal(signal.SIGINT, signal.default_int_handler)  # shells let programs in the background ignore it
    try:
        with pytest.raises(KeyboardInterrupt):
            compiled.run(showprogress=False)
    finally:
        signal.signal(signal.SIGINT, before)
    done, end, lgca = compiled._step, compiled.metadata["runtime"]["end_step"], compiled.lgca
    assert 1000 <= done < 10 ** 6 and done - end in (0, 1)  # 1: interrupted while the observers read the last step
    assert lgca.n_steps[-1] == end - end % 1000 and len(lgca.n_t) == len(lgca.n_steps)
    again = build_model(model(), backend="fast")
    again.advance(done)
    np.testing.assert_array_equal(again.lgca.nodes, lgca.nodes)
    again.advance(3)
    compiled.advance(3)
    np.testing.assert_array_equal(again.lgca.nodes, lgca.nodes)


@pytest.mark.parametrize("volume_exclusion, cells, expected", [
    (True, "species", "0801646d00194318"), (False, "species", "223f0a8ea7c21295"),
    (True, "traits", "ffe04dc67bd91758"), (False, "traits", "953c8fd7c4933971")])
def test_a_seed_gives_the_same_cells_on_every_computer(volume_exclusion, cells, expected):
    """A published run can be repeated. If the cells change, a seed means another run: give the core a new version."""
    if cells == "species":
        rules, state = [{"name": "polar_alignment", "parameters": {"beta": 1.5}}], {"n_species": 2}
    else:
        rules = [{"name": "birth_death", "parameters": {"birth_rate": "r_b", "death_rate": 0.1, "mutation": {
                     "r_b": {"distribution": "normal", "scale": 0.05, "bounds": [0, 1]},
                     "s": {"distribution": "gamma", "shape": 2.5, "scale": 0.4, "operation": "multiply", "bounds": [0, 9]}}}},
                 ReorientationSpec(terms=[ReorientationTermSpec("polar_alignment", beta=1.5, trait="s")])]
        state = {"identity_based": True, "traits": {"r_b": 0.3, "s": 1.0}}
    compiled = build_model(model(*rules, steps=40, volume_exclusion=volume_exclusion, **state), backend="fast")
    compiled.advance(40)
    lgca = compiled.lgca
    if cells == "species":
        found = lgca.nodes[lgca.nonborder].astype("<i8").tobytes()
    else:
        table = LatticeState(lgca).cells
        found = b"".join(np.asarray(own).astype("<f8").tobytes() for own in (
            table.index, table.channel, table.label, lgca.props["r_b"], lgca.props["s"]))
    assert all(rule["compiled"] for rule in compiled.backend.report())
    assert sha256(found)[:16] == expected


@pytest.mark.needs_threads
@pytest.mark.parametrize("identity", [False, True])
@pytest.mark.parametrize("volume_exclusion", [True, False])
def test_the_number_of_threads_does_not_change_the_cells(volume_exclusion, identity):
    """On a lattice with empty and with full regions, where the threads have different amounts of work."""
    dims, birth = (180, 100), "r_b" if identity else 0.3
    nodes = np.random.default_rng(1).random((*dims, 7)) < 0.4
    nodes[:, :40], nodes[:, 70:] = False, True
    rules = [{"name": "birth_death", "parameters": {"birth_rate": birth, "death_rate": 0.05, **(
                 {"mutation": {"r_b": {"distribution": "normal", "scale": 0.05, "bounds": [0, 1]}}} if identity else {})}},
             ReorientationSpec(terms=[ReorientationTermSpec("polar_alignment", beta=1.5)])]
    state = {"identity_based": True, "traits": {"r_b": 0.3}} if identity else {}
    spec = model(*rules, dims=dims, steps=9, density=None, nodes=nodes if volume_exclusion else nodes.astype(int),
                 volume_exclusion=volume_exclusion, **state)
    results = [run_model(spec, showprogress=False, backend="fast", threads=threads).lgca for threads in (1, 2, 4)]
    for other in results[1:]:
        same = np.array_equal if other.nodes.dtype != object else lambda a, b: a.tolist() == b.tolist()
        assert same(results[0].nodes, other.nodes)
        if identity:
            np.testing.assert_array_equal(np.asarray(results[0].props["r_b"]), np.asarray(other.props["r_b"]))


def test_the_backend_can_change_while_the_model_runs():
    first, second = (build_model(model(), backend=backend) for backend in ("fast", "auto"))
    for compiled in (first, second):
        compiled.step(export=False)  # the cells are in the core alone
        compiled.use_backend("numpy")
        compiled.advance(4)
        compiled.use_backend("fast")
        compiled.advance(4)
    np.testing.assert_array_equal(first.lgca.nodes, second.lgca.nodes)
    assert first.metadata["reconfigurations"] == [
        {"from_step": 2, "changes": {"backend": {"old": "fast", "new": "numpy"}}},
        {"from_step": 6, "changes": {"backend": {"old": "numpy", "new": "fast"}}}]
    numpy_only = build_model(model())
    numpy_only.advance(9)
    assert not np.array_equal(first.lgca.nodes, numpy_only.lgca.nodes)


def test_without_the_core_auto_runs_with_numpy(monkeypatch):
    from lgca import fast

    expected = run_model(model(), showprogress=False)
    monkeypatch.setattr(fast, "available", lambda: False)
    result = run_model(model(), showprogress=False, backend="auto")
    np.testing.assert_array_equal(result.lgca.nodes, expected.lgca.nodes)
    assert backend_of(result.metadata) == ("numpy", {})
    with pytest.raises(ImportError, match="biolgca\\[fast\\]"):
        run_model(model(), showprogress=False, backend="fast")


def test_the_archive_of_a_run_repeats_it(tmp_path):
    from lgca.cli import main

    unseeded = model(seed=None, observers=[PopulationRecorder(), NodeRecorder()])
    path = save_model_spec(unseeded, tmp_path / "model.json")
    first, again, other = (tmp_path / name for name in ("first", "again", "other"))
    archived = str(first / "model.resolved.json")
    assert main(["run", str(path), "--backend", "fast", "--output", str(first)]) == 0
    assert main(["run", archived, "--output", str(again)]) == 0  # the core: metadata.json names it
    assert main(["run", archived, "--backend", "numpy", "--output", str(other)]) == 0
    recorded = [np.load(folder / "measurements.npz") for folder in (first, again, other)]
    for name in recorded[0].files:
        np.testing.assert_array_equal(recorded[0][name], recorded[1][name])
    assert not np.array_equal(recorded[0]["nodes_t"], recorded[2]["nodes_t"])
    metadata = [json.loads((folder / "metadata.json").read_text()) for folder in (first, again, other)]
    assert [backend_of(entry)[0] for entry in metadata] == ["fast", "fast", "numpy"]
    assert all(backend_of(metadata[0])[1].values())


@pytest.mark.needs_processes
def test_a_sweep_has_the_statistics_of_numpy_and_does_not_depend_on_the_workers():
    options = {"grid": {"birth_rate": [0.05, 0.3]}, "seeds": range(24), "showprogress": False}
    spec = model(dims=(12, 12), steps=12)
    slow, fast = (sweep(spec, backend=backend, **options) for backend in ("numpy", "fast"))
    pd.testing.assert_frame_equal(fast, sweep(spec, backend="fast", n_jobs=2, **options))
    a, b = (table.groupby("birth_rate").population.agg(["mean", "sem"]) for table in (slow, fast))
    assert (np.abs(a["mean"] - b["mean"]) < 4 * np.hypot(a["sem"], b["sem"])).all()
    assert not slow.population.equals(fast.population)
    assert backend_of(slow.attrs)[0] == "numpy"
    assert [(row["name"], row["compiled"], row["runs"]) for row in fast.attrs["provenance"]["backend"]["rules"]] == [
        ("birth_death", True, 48), ("random_walk", True, 48)]
    alone = run_model(vary(spec, {"birth_rate": 0.05, "time.seed": 0}), showprogress=False, backend="fast")
    assert fast.population[0] == final_population(alone)
    with pytest.warns(DeprecationWarning, match="workers='threads'"):  # what backend selected up to version 2.2
        old = sweep(spec, backend="threads", n_jobs=2, **options)
    pd.testing.assert_frame_equal(slow, old)


def test_the_explorer_runs_the_model_in_the_core():
    explorer = explore(model(), {"birth_rate": (0.0, 1.0), "density": (0.1, 2.0)}, backend="fast")
    expected = build_model(model(), backend="fast")
    explorer.advance(6)
    expected.advance(6)
    np.testing.assert_array_equal(explorer.lgca.nodes, expected.lgca.nodes)
    explorer.set(birth_rate=0.5)
    expected.reconfigure({"birth_rate": 0.5})
    explorer.advance(3)
    expected.advance(3)
    np.testing.assert_array_equal(explorer.lgca.nodes, expected.lgca.nodes)
    assert explorer._series["population"][-1] == expected.lgca.nodes[expected.lgca.nonborder].sum()
    explorer.set(density=0.5)  # builds the model again
    assert explorer.model.backend is not None
    explorer.close()


def rare_events(state, p=2e-4):
    unused = state.rng.poisson(1.0, state.dims)
    event = state.rng.binomial(1, p, state.dims)
    if event.sum() > 0:
        state.set_field("count", state.field("count") + event)
        state.set_field("other", state.rng.random(state.dims))
    else:
        state.set_field("other", unused)


@pytest.mark.parametrize("backend", ["fast", "gpu"])
def test_rare_events_are_as_frequent_as_they_should_be(backend):
    """A step in which a branch is taken for the first time is repeated with another program, but with the same events."""
    if backend == "gpu":
        pytest.importorskip("gpu_test")
    rule, dims, count = interaction(kind="field", families=("classical",))(rare_events), (20, 20), 0
    for seed in range(20):
        spec = model(rule(), dims=dims, seed=seed, fields={"count": np.zeros(dims), "other": np.zeros(dims)})
        compiled = build_model(spec, backend=backend)
        compiled.advance(200)
        count += LatticeState(compiled.lgca).field("count").sum()
        assert all(own["compiled"] for own in compiled.backend.report())
    expected = 20 * 200 * 400 * 2e-4
    assert abs(count - expected) < 5 * expected ** 0.5


@pytest.mark.parametrize("case", ["not recorded", "other type"])
def test_numpy_runs_a_rule_from_the_start_if_a_rare_branch_needs_it(case):
    """Else the first event would be lost: NumPy cannot repeat the random numbers of the core."""
    dims, start = (20, 20), {"not recorded": np.zeros((20, 20)), "other type": np.zeros((20, 20), dtype=int)}[case]

    @interaction(kind="field", families=("classical",))
    def first_mutants(state, p=5e-5):
        event = state.rng.random(state.dims) < p
        if event.any():
            count = state.field("count") + 1.5 * event
            if case == "not recorded":
                count = np.array(count)
                for node in np.argwhere(event):
                    count[tuple(node)] += 1
            state.set_field("count", count)

    spec, seen = model(dims=dims, fields={"count": start}), []
    spec = replace(spec, dynamics=InteractionPipelineSpec(operators=[first_mutants()]))
    for backend in ("numpy", "fast"):
        compiled, first = build_model(spec, backend=backend), 0
        while first < 1000 and not LatticeState(compiled.lgca).field("count").any():
            compiled.advance(1)
            first += 1
        seen.append((first, LatticeState(compiled.lgca).field("count").tolist()))
    assert seen[0] == seen[1] and 3 < seen[0][0] < 1000


@pytest.mark.parametrize("backend", ["numpy", "fast"])
def test_a_rule_is_warned_about_what_it_does_and_not_about_what_it_might_do(backend):
    """The core records rare branches beforehand; one that breaks the contract of the rule is reported once it is taken."""
    @interaction(kind="reorientation", families=("classical",))
    def cells_die_rarely(state, p=5e-5):
        event = state.rng.random(state.dims) < p
        if event.any():
            state.set_field("events", state.field("events") + event)
            state.remove_cells(np.where(event, 1.0, 0.0)[..., None])

    with warnings.catch_warnings(record=True) as shown:
        warnings.simplefilter("always")
        compiled = build_model(model(cells_die_rarely(), dims=(20, 20), seed=3, fields={"events": np.zeros((20, 20))}),
                               backend=backend)
        happened = []
        for _ in range(200):
            compiled.advance(1)
            happened.append(LatticeState(compiled.lgca).field("events").any())
            assert bool(shown) == happened[-1]
    assert 1 < sum(happened) < 199 and len(shown) == 1 and issubclass(shown[0].category, ContractWarning)
