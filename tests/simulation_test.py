import numpy as np
import pytest

from lgca import get_lgca
from lgca.simulation import (
    CallbackObserver,
    DensityRecorder,
    NodeRecorder,
    PerTypeRecorder,
    PopulationRecorder,
    ScalarTimeSeriesRecorder,
    Schedule,
    SimulationRunner,
)


def test_per_type_recorder_counts_sparse_identity_labels():
    lgca = get_lgca(geometry="lin", ib=True, restchannels=1,
                    nodes=np.array([[1, 7, 2], [0, 0, 0]], dtype=np.uint),
                    interaction="only_propagation")
    SimulationRunner(lgca, timesteps=2, observers=[PerTypeRecorder(), PopulationRecorder()],
                     showprogress=False).run()
    np.testing.assert_array_equal(lgca.velcells_t[0], [2, 0])
    np.testing.assert_array_equal(lgca.restcells_t[0], [1, 0])
    np.testing.assert_array_equal((lgca.velcells_t + lgca.restcells_t).sum(axis=-1), lgca.n_t)


@pytest.mark.parametrize("same_schedule", [False, True])
@pytest.mark.parametrize("dtype", [None, np.float32])
def test_duplicate_recorders_fail_before_state_or_output_changes(same_schedule, dtype):
    from lgca.simulation import ChannelDensityRecorder, OrderParameterRecorder, FamilyPopulationRecorder

    lgca = get_lgca(geometry="lin", dims=3, density=1, seed=119, interaction="random_walk")
    before = lgca.nodes.copy()
    for kind in (NodeRecorder, DensityRecorder, PopulationRecorder, ChannelDensityRecorder,
                 PerTypeRecorder, OrderParameterRecorder, FamilyPopulationRecorder):
        first = kind(Schedule(every=2))
        second = kind(Schedule(every=2) if same_schedule else Schedule(steps=[0, 3]))
        if kind is DensityRecorder:
            second.dtype = dtype
        with pytest.raises(ValueError, match=f"Multiple {kind.__name__}"):
            SimulationRunner(lgca, timesteps=4, observers=[first, second], showprogress=False).run()
        np.testing.assert_array_equal(lgca.nodes, before)
        assert not hasattr(lgca, "nodes_t")


def test_recording_estimate_and_budget_precede_allocation():
    from types import SimpleNamespace
    from lgca.simulation import estimate_recording_bytes

    fake = SimpleNamespace(dims=(128, 128, 128), K=6, nodes=np.empty((0, 0, 0, 6), dtype=bool))
    stamp = np.dtype(int).itemsize  # the step of every frame: 8 bytes, 4 on 32-bit platforms (Pyodide)
    assert estimate_recording_bytes(fake, 1000, [DensityRecorder()]) == 1001 * (128**3 * 2 + stamp)
    assert estimate_recording_bytes(fake, 1000, [DensityRecorder(dtype=float)]) == 1001 * (128**3 * 8 + stamp)
    assert estimate_recording_bytes(fake, 1000, [DensityRecorder(Schedule(every=100))]) == 11 * (128**3 * 2 + stamp)
    lgca = get_lgca(geometry="lin", dims=3, density=1, seed=127, interaction="random_walk")
    before = lgca.nodes.copy()
    with pytest.raises(ValueError, match="Recording requires"):
        SimulationRunner(lgca, timesteps=3, observers=[DensityRecorder()],
                         max_recording_bytes=1, showprogress=False).run()
    assert not hasattr(lgca, "dens_t")
    np.testing.assert_array_equal(lgca.nodes, before)
    SimulationRunner(lgca, timesteps=3, observers=[DensityRecorder()],
                     max_recording_bytes=None, showprogress=False).run()
    assert lgca.dens_t.shape == (4, 3)


class StepCollector:
    def __init__(self, schedule=None):
        self.schedule = schedule
        self.steps = []

    def on_step(self, lgca, step):
        self.steps.append(step)


def _random_walker(seed):
    return get_lgca(geometry="square", dims=(4, 5), density=0.5, restchannels=1, interaction="random_walk",
                    bc="periodic", seed=seed)


def _replay_frames(seed, steps):
    replay, frames = _random_walker(seed), {}
    for step in range(max(steps) + 1):
        if step in steps:
            frames[step] = (replay.nodes[replay.nonborder].copy(), replay.cell_density[replay.nonborder].copy())
        replay.timestep()
    return frames


@pytest.mark.parametrize("via", ["runner", "timeevo"])
def test_every_recorded_frame_is_the_state_at_its_step(via):
    # oracle: the same seeded model stepped by hand
    lgca = _random_walker(1)
    if via == "runner":
        SimulationRunner(lgca, timesteps=4, observers=[NodeRecorder(), PopulationRecorder(), DensityRecorder()],
                         showprogress=False).run()
    else:
        lgca.timeevo(timesteps=4, record=True, recordN=True, recorddens=True, recordpertype=True,
                     showprogress=False)
    frames = _replay_frames(1, range(5))
    for name in ("nodes_steps", "dens_steps", "n_steps"):
        np.testing.assert_array_equal(getattr(lgca, name), np.arange(5))
    for step, (nodes, density) in frames.items():
        np.testing.assert_array_equal(lgca.nodes_t[step], nodes)
        np.testing.assert_array_equal(lgca.dens_t[step], density)
        assert lgca.n_t[step] == density.sum()
    if via == "timeevo":
        np.testing.assert_array_equal(lgca.velcells_t + lgca.restcells_t, lgca.dens_t)
        np.testing.assert_array_equal(lgca.restcells_t, lgca.nodes_t[..., -1])
    assert not np.array_equal(lgca.nodes_t[0], lgca.nodes_t[-1])  # the cells did move


def test_observer_schedule_runs_at_selected_steps():
    lgca = get_lgca(
        geometry="1d",
        dims=(6,),
        density=0.5,
        interaction="only_propagation",
        seed=3,
    )
    collector = StepCollector(schedule=Schedule(every=2))

    SimulationRunner(lgca, timesteps=5, observers=[collector], showprogress=False).run()

    assert collector.steps == [0, 2, 4]


def test_callback_observer_calls_function_with_lgca_and_selected_step():
    """Removing callback invocation or scheduling must fail this test."""

    lgca = get_lgca(
        geometry="1d",
        dims=(6,),
        density=0.5,
        interaction="only_propagation",
        seed=30,
    )
    calls = []

    def collect(current_lgca, step):
        calls.append((current_lgca, step))

    observer = CallbackObserver(collect, schedule=Schedule(every=2))
    SimulationRunner(
        lgca,
        timesteps=3,
        observers=[observer],
        showprogress=False,
    ).run()

    assert calls == [(lgca, 0), (lgca, 2)]


def test_callback_observer_rejects_non_callable_during_construction():
    """A bad callback must fail before a simulation starts."""

    with pytest.raises(TypeError, match="callback must be callable"):
        CallbackObserver(None)


def test_runner_uses_pluggable_step_function_with_same_lifecycle():
    """A custom dynamics callback must share setup, scheduling, and finalization."""

    lgca = get_lgca(
        geometry="1d",
        dims=(4,),
        density=0.0,
        interaction="only_propagation",
        seed=31,
    )
    collector = StepCollector()
    called_steps = []

    def step_function(current_lgca, step, runner):
        called_steps.append(step)
        current_lgca.nodes[current_lgca.nonborder][0, 0] = True
        current_lgca.update_dynamic_fields()

    runner = SimulationRunner(
        lgca,
        timesteps=2,
        observers=[collector],
        showprogress=False,
        step_function=step_function,
    )

    assert runner.run() is lgca
    assert called_steps == [1, 2]
    assert collector.steps == [0, 1, 2]
    assert runner.elapsed_seconds >= 0.0


@pytest.mark.parametrize("every", [True, 1.5, 0, -1])
def test_schedule_rejects_invalid_every_without_coercion(every):
    with pytest.raises(ValueError, match="every"):
        Schedule(every=every)


@pytest.mark.parametrize("steps", [[True], [-1], [1.5]])
def test_schedule_rejects_invalid_explicit_steps(steps):
    with pytest.raises(ValueError, match="steps"):
        Schedule(steps=steps)


def test_sparse_array_recorders_store_only_samples_and_explicit_steps():
    lgca = _random_walker(4)
    schedule = Schedule(every=2)

    SimulationRunner(
        lgca,
        timesteps=4,
        observers=[
            NodeRecorder(schedule),
            DensityRecorder(schedule),
            PopulationRecorder(schedule),
            PerTypeRecorder(schedule),
        ],
        showprogress=False,
    ).run()

    expected_steps = np.array([0, 2, 4])
    for name in ("nodes_steps", "dens_steps", "n_steps", "velcells_steps", "restcells_steps"):
        np.testing.assert_array_equal(getattr(lgca, name), expected_steps)
    # row i holds the state at step expected_steps[i], not at step i
    for row, (nodes, density) in enumerate(_replay_frames(4, expected_steps).values()):
        np.testing.assert_array_equal(lgca.nodes_t[row], nodes)
        np.testing.assert_array_equal(lgca.dens_t[row], density)
        assert lgca.n_t[row] == density.sum()
        np.testing.assert_array_equal(lgca.restcells_t[row], nodes[..., -1])
        np.testing.assert_array_equal(lgca.velcells_t[row], density - nodes[..., -1])
    assert lgca.nodes_t.shape[0] == lgca.dens_t.shape[0] == lgca.velcells_t.shape[0] == 3


def test_scalar_recorder_can_be_reused_without_retaining_previous_run(tmp_path):
    recorder = ScalarTimeSeriesRecorder(output_path=tmp_path / "population.csv")
    lgca = get_lgca(
        geometry="1d", dims=(4,), density=0.5, interaction="only_propagation", seed=6
    )

    SimulationRunner(lgca, timesteps=2, observers=[recorder], showprogress=False).run()
    SimulationRunner(lgca, timesteps=1, observers=[recorder], showprogress=False).run()

    assert [record["step"] for record in recorder.records] == [0, 1]


@pytest.mark.parametrize(
    "kwargs,expected",
    [
        (dict(geometry="square", interaction="random_walk"), np.int16),
        (dict(geometry="square", ib=True, interaction="random_walk"), np.int16),
        (dict(geometry="square", ve=False, restchannels=0, interaction="dd_alignment"), np.int32),
        (dict(geometry="square", ve=False, n_species=2, restchannels=1, interaction="birth"), np.int32),
    ],
)
def test_density_recorder_stores_compact_signed_integers(kwargs, expected):
    lgca = get_lgca(dims=4, density=1, seed=3, **kwargs)

    lgca.timeevo(timesteps=3, showprogress=False)

    assert lgca.dens_t.dtype == expected
    np.testing.assert_array_equal(lgca.dens_t[-1], getattr(lgca, "species_density", lgca.cell_density)[lgca.nonborder])


def test_density_recorder_widens_unbounded_counts_instead_of_overflowing():
    nodes = np.zeros((3, 3), dtype=np.int64)
    nodes[1, 2] = np.iinfo(np.int32).max + 10
    lgca = get_lgca(geometry="lin", ve=False, nodes=nodes, interaction="only_propagation")

    lgca.timeevo(timesteps=1, showprogress=False)

    assert lgca.dens_t.dtype == np.int64
    assert lgca.dens_t[0, 1] == np.iinfo(np.int32).max + 10


@pytest.mark.parametrize("volume_exclusion", [True, False])
def test_family_recorder_follows_families_founded_in_a_rule_body(volume_exclusion):
    from lgca import interaction
    from lgca.model import (
        AnalysisSpec,
        ModelSpec,
        SpaceSpec,
        StateSpec,
        TimeSpec,
        build_model,
    )
    from lgca.pipeline import InteractionPipelineSpec
    from lgca.simulation import FamilyPopulationRecorder

    @interaction(kind="birth_death", families=("ib", "nove_ib"), name="simulation_test.found_families")
    def found_families(state):
        cells = state.cells
        cells.found_families(cells.divide(np.ones(len(cells), dtype=bool),
                                          channels="rest" if state.volume_exclusion else "same"))

    nodes = np.zeros((3, 3), dtype=bool if volume_exclusion else int)
    nodes[:, 0] = 1
    model = build_model(ModelSpec(
        space=SpaceSpec(geometry="lin", dims=3), time=TimeSpec(steps=3, seed=1),
        state=StateSpec(nodes=nodes, restchannels=1, volume_exclusion=volume_exclusion, identity_based=True),
        dynamics=InteractionPipelineSpec(operators=[found_families()]),
        analysis=AnalysisSpec(observers=[FamilyPopulationRecorder(), PopulationRecorder()]),
    ))
    model.lgca.init_families(type="homogeneous", mutation=True)
    result = model.run(showprogress=False)
    populations = result.data["family_population"]
    assert model.lgca.maxfamily > 1
    assert populations.shape == (4, model.lgca.maxfamily + 1)
    np.testing.assert_array_equal(populations.sum(axis=1), result.data["population"])
    np.testing.assert_array_equal(populations[-1], model.lgca.calc_family_pop_alive())
    assert not populations[0, 2:].any()


def test_family_recorder_on_a_model_without_cell_identities_explains_itself():
    from lgca.model import AnalysisSpec, ModelSpec, TimeSpec, run_model
    from lgca.simulation import FamilyPopulationRecorder

    spec = ModelSpec(time=TimeSpec(steps=1, seed=1), analysis=AnalysisSpec(observers=[FamilyPopulationRecorder()]))
    with pytest.raises(RuntimeError, match="needs an identity-based model"):
        run_model(spec, showprogress=False)
