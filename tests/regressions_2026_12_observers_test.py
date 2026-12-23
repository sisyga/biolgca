"""Regressions of the bug hunt of December 2026 in the observers, the recordings and ``timeevo``."""

import csv

import numpy as np
import pytest

from lgca import get_lgca, interaction
from lgca.cli import _check_recorders
from lgca.model import (
    AnalysisSpec,
    ModelSpec,
    SpaceSpec,
    StateSpec,
    TimeSpec,
    build_model,
    run_model,
)
from lgca.pipeline import InteractionPipelineSpec
from lgca.plotting import AnimationObserver, PlotSnapshotObserver
from lgca.simulation import (
    ChannelDensityRecorder,
    CSVSnapshotObserver,
    DensityRecorder,
    FamilyPopulationRecorder,
    NodeRecorder,
    Observer,
    PopulationRecorder,
    ScalarTimeSeriesRecorder,
    Schedule,
    SimulationRunner,
    estimate_recording_bytes,
)

FAMILIES = {  # volume exclusion, identities
    "classical": (True, False), "nove": (False, False), "ib": (True, True), "nove_ib": (False, True)}
IDENTITY = ("ib", "nove_ib")
GEOMETRIES = {"lin": 6, "square": (4, 4), "hex": (4, 4), "cubic": (3, 3, 3), "moore": (3, 3, 3)}


def _spec(family, *operators, observers=(), steps=6, geometry="square", dims=(6, 6), boundary="periodic", seed=3,
          **state):
    volume_exclusion, identity = FAMILIES[family]
    state = {"density": 0.5 if volume_exclusion else 2.0, "restchannels": 1, **state}
    return ModelSpec(
        space=SpaceSpec(geometry=geometry, dims=dims, boundary=boundary),
        state=StateSpec(volume_exclusion=volume_exclusion, identity_based=identity, **state),
        time=TimeSpec(steps=steps, seed=seed),
        dynamics=InteractionPipelineSpec(operators=[
            operator if isinstance(operator, dict) else {"name": operator} for operator in operators]),
        analysis=AnalysisSpec(observers=tuple(observers)))


def _operator(name, **parameters):
    return {"name": name, "parameters": parameters}


@pytest.mark.parametrize("family", FAMILIES)
def test_recorded_counts_are_signed(family):
    """Differences of a shrinking population wrapped around to 1.8e19."""
    volume_exclusion, _ = FAMILIES[family]
    observers = [PopulationRecorder(), DensityRecorder(), ScalarTimeSeriesRecorder({"cells": _cells})]
    observers += [] if volume_exclusion else [ChannelDensityRecorder()]
    result = run_model(_spec(family, _operator("birth_death", death_rate=0.3), observers=observers),
                       showprogress=False)
    population = result.data["population"]
    assert population.dtype == np.int64
    np.testing.assert_array_equal(np.diff(population), np.diff(result.data["cells"]))
    assert np.diff(population).min() < 0 and population[-1] - population[0] < 0
    for name in result.data:
        assert result.data[name].dtype.kind == "i", name
    if not volume_exclusion:
        channels = result.data["channel_population"]
        np.testing.assert_array_equal(channels.sum(axis=(1, 2, 3)), population)
        assert np.diff(channels, axis=0).min() < 0
    assert result.lgca.cell_density.dtype == np.int64


def _cells(lgca):
    return int(lgca.cell_density[lgca.nonborder].sum())


@pytest.fixture
def clone_rules():  # removed after the test by the fixture in conftest.py
    def dividing(state):
        return state.rng.random(len(state.cells)) < 0.3

    @interaction(kind="birth_death", families=IDENTITY, name="clones_divide")
    def clones_divide(state):
        state.cells.divide(dividing(state), new_family=True)

    @interaction(kind="birth_death", families=IDENTITY, name="clones_found")
    def clones_found(state):
        state.cells.found_families(state.cells.divide(dividing(state)))

    @interaction(kind="birth_death", families=tuple(FAMILIES), name="clones_default")
    def clones_default(state, new_family=True):
        if state.identity_based:
            state.cells.divide(dividing(state), new_family=new_family)
        else:
            state.divide_cells(0.3)


@pytest.mark.parametrize("family", IDENTITY)
@pytest.mark.parametrize("rule", ["clones_divide", "clones_found", "clones_default"])
def test_families_founded_by_a_rule_of_ones_own_are_recorded(clone_rules, rule, family):
    """The recorder refused the run: "Interaction does not deal with families"."""
    recorder = FamilyPopulationRecorder()
    result = run_model(_spec(family, rule, "random_walk", observers=[recorder, PopulationRecorder()]),
                       showprogress=False)
    lgca = result.lgca
    populations = result.data["family_population"]
    assert lgca.maxfamily > 5 and populations.shape == (7, lgca.maxfamily + 1)
    assert populations.dtype.kind == "i"  # were floats, which the analyses could not add up
    np.testing.assert_array_equal(populations.sum(axis=1), result.data["population"])
    np.testing.assert_array_equal(lgca.calc_generation_pop_t().sum(axis=1), result.data["population"])
    np.testing.assert_array_equal(lgca.calc_init_families_pop_t()[0].sum(axis=1), result.data["population"])
    lgca.muller_plot()

    unrecorded = run_model(_spec(family, rule, "random_walk"), showprogress=False).lgca
    np.testing.assert_array_equal(np.asarray(unrecorded.props["family"]), np.asarray(lgca.props["family"]))
    np.testing.assert_array_equal(unrecorded.calc_family_pop_alive(), populations[-1])

    model = build_model(_spec(family, rule, "random_walk"))
    model.lgca.timeevo(6, recordfampop=True, showprogress=False)
    np.testing.assert_array_equal(model.lgca.fam_pop_t, populations)


@pytest.mark.parametrize("family", IDENTITY)
def test_a_rule_with_new_family_by_default_tracks_families_from_the_start(clone_rules, family):
    assert "family" in build_model(_spec(family, "clones_default")).lgca.props
    assert "family" not in build_model(_spec(family, _operator("clones_default", new_family=False))).lgca.props
    assert "family" not in build_model(_spec(family, _operator("birth_death", birth_rate=0.1))).lgca.props


@pytest.mark.parametrize("family", ["classical", "nove"])
def test_a_rule_with_new_family_by_default_runs_without_identities(clone_rules, family):
    result = run_model(_spec(family, "clones_default", observers=[PopulationRecorder()]), showprogress=False)
    assert result.data["population"][-1] > result.data["population"][0]


@pytest.mark.parametrize("family", IDENTITY)
def test_the_family_recorder_says_how_to_found_families(family):
    spec = _spec(family, _operator("birth_death", birth_rate=0.1), observers=[FamilyPopulationRecorder()])
    with pytest.raises(RuntimeError, match=r"new_family=True.*found_families.*init_families"):
        run_model(spec, showprogress=False)

    volume_exclusion, _ = FAMILIES[family]
    lgca = get_lgca(geometry="lin", dims=6, density=1.0, ib=True, ve=volume_exclusion, seed=1,
                    interaction=lambda lgca: None)
    with pytest.raises(RuntimeError, match="init_families"):
        lgca.timeevo(2, recordfampop=True, showprogress=False)
    lgca.init_families()
    lgca.timeevo(2, recordfampop=True, showprogress=False)
    assert lgca.fam_pop_t[:, 1].tolist() == [_cells(lgca)] * 3


class _FamiliesFounded(Observer):
    """The number of families founded so far, at every recorded step."""

    def setup(self, lgca, runner):
        self.values = []

    def on_step(self, lgca, step):
        self.values.append(int(lgca.maxfamily))


_DIVISION = _operator("birth_death", birth_rate=0.5, new_family=True)
_DEATH = _operator("birth_death", death_rate=0.15)


@pytest.mark.parametrize("family", IDENTITY)
@pytest.mark.parametrize("division", [_DIVISION, _operator("clones_found")], ids=["built-in", "own rule"])
@pytest.mark.parametrize("options, every", [
    ({}, 1), ({}, 4), ({"boundary": "absorbing"}, 1)], ids=["every step", "sparse", "absorbing"])
def test_the_number_of_families_counts_those_that_no_sample_shows(clone_rules, family, division, options, every):
    """Families that died before a sample, or in the step that founded them, were left out."""
    schedule = Schedule(every=every)
    founded = _FamiliesFounded(schedule=schedule)
    spec = _spec(family, division, _DEATH, "random_walk", steps=8, dims=(8, 8),
                 observers=[FamilyPopulationRecorder(schedule=schedule), founded], **options)
    model = build_model(spec)
    for run in range(2):  # a second run knows the families of the first one
        lgca = model.run(showprogress=False).lgca
        never_seen = ~np.any(lgca.fam_pop_t[:, 1:] > 0, axis=0)
        assert never_seen.any()
        total = lgca.num_families_total_t()
        assert total.dtype.kind == "i" and total.tolist() == founded.values
        assert total[-1] == lgca.num_families_total()

        # with a cutoff: the families above it that exist by then
        kept = np.any(lgca.fam_pop_t >= 2, axis=0)
        assert run or 0 < kept.sum() < kept.size
        expected = [np.count_nonzero(kept[:number + 1]) for number in founded.values]
        assert lgca.num_families_total_t(cutoff_abs=2).tolist() == expected
        assert not lgca.num_families_total_t(cutoff_abs=10 ** 6).any()  # raised a ValueError


@pytest.mark.parametrize("family", IDENTITY)
def test_the_number_of_families_of_an_extinct_population(family):
    spec = _spec(family, _DIVISION, _operator("birth_death", death_rate=1.0), steps=3)
    lgca = build_model(spec).lgca
    lgca.timeevo(1, showprogress=False)
    assert _cells(lgca) == 0
    lgca.timeevo(3, recordfampop=True, showprogress=False)  # raised a ValueError
    assert lgca.num_families_total_t().tolist() == [lgca.num_families_total()] * 4

    lgca.fam_pop_t = np.array([[0, 2, 0, 0], [0, 1, 0, 2], [0, 1, 0, 0]])  # a record of one's own
    assert lgca.num_families_total_t().tolist() == [1, 3, 3]


@pytest.mark.parametrize("family", IDENTITY)
@pytest.mark.parametrize("rule", ["clones_default", "clones_found"])
def test_the_number_of_families_of_a_failed_run(clone_rules, family, rule):
    @interaction(kind="field", families=IDENTITY, name="breaks_at_3")
    def breaks_at_3(state):
        if state.step == 3:
            raise ValueError("broken")

    model = build_model(_spec(family, rule, "breaks_at_3", observers=[FamilyPopulationRecorder()]))
    with pytest.raises(ValueError, match="broken"):
        model.run(showprogress=False)
    total = model.lgca.num_families_total_t()
    assert len(total) == len(model.lgca.fam_pop_t) == 3
    assert total[-1] == model.lgca.num_families_total()


@pytest.mark.parametrize("dtype, wide", [(np.uint8, np.int32), (np.int8, np.int32), (np.int16, np.int32)])
def test_a_small_density_dtype_is_widened_before_it_overflows(dtype, wide):
    """300 cells were recorded as 44 with uint8, without a message."""
    nodes = np.zeros((4, 3), dtype=int)
    nodes[:, 2] = [100, 200, 300, 40000]
    lgca = get_lgca(geometry="lin", nodes=nodes, ve=False, interaction="only_propagation")
    with pytest.warns(UserWarning, match=f"40000 cells.*{np.dtype(dtype)}") as caught:
        SimulationRunner(lgca, timesteps=2, observers=[DensityRecorder(dtype=dtype)], showprogress=False).run()
    assert sum("40000 cells" in str(warning.message) for warning in caught) == 1
    assert lgca.dens_t.tolist() == [[100, 200, 300, 40000]] * 3
    assert lgca.dens_t.dtype == wide


def test_the_density_of_many_channels_does_not_overflow_with_volume_exclusion():
    lgca = get_lgca(geometry="lin", nodes=np.ones((3, 200), dtype=bool), interaction="only_propagation")
    with pytest.warns(UserWarning, match="200 cells.*int8"):
        SimulationRunner(lgca, timesteps=1, observers=[DensityRecorder(dtype=np.int8)], showprogress=False).run()
    assert lgca.dens_t.tolist() == [[200] * 3] * 2


@pytest.mark.parametrize("dtype", [np.uint8, np.int16, float])
def test_a_density_dtype_that_fits_is_kept(dtype, recwarn):
    nodes = np.full((4, 3), 40)
    lgca = get_lgca(geometry="lin", nodes=nodes, ve=False, interaction="only_propagation")
    SimulationRunner(lgca, timesteps=1, observers=[DensityRecorder(dtype=dtype)], showprogress=False).run()
    assert lgca.dens_t.dtype == dtype and lgca.dens_t.tolist() == [[120] * 4] * 2
    assert not [warning for warning in recwarn if "cells" in str(warning.message)]


@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
def test_lgca_data_is_that_of_the_last_run_also_if_it_failed(error):
    """After a failed or interrupted run, lgca.data still held the run before it."""
    calls = []

    def breaks(lgca):
        calls.append(1)
        if len(calls) == 6:
            raise error("broken")

    lgca = get_lgca(geometry="lin", dims=6, density=1.0, interaction=breaks, seed=1)
    lgca.timeevo(4, recordN=True, showprogress=False)
    lgca.nodes[lgca.nonborder] = True
    with pytest.raises(error, match="broken"):
        lgca.timeevo(4, recordN=True, showprogress=False)
    assert lgca.data["population"].tolist() == lgca.n_t.tolist() == [6 * lgca.K] * 2
    assert lgca.data.steps("population").tolist() == [0, 1]


def test_lgca_data_of_a_run_that_did_not_start():
    lgca = get_lgca(geometry="lin", dims=6, density=1.0, interaction="random_walk", ib=True, seed=1)
    lgca.timeevo(2, recordN=True, showprogress=False)
    population = lgca.n_t
    with pytest.raises(ValueError, match="Recording requires"):  # refused: the recordings are still there
        lgca.timeevo(10 ** 12, showprogress=False)
    assert lgca.n_t is population and lgca.data["population"] is population

    with pytest.raises(RuntimeError, match="families"):  # an observer cannot start: they are gone
        lgca.timeevo(2, recordN=True, recordfampop=True, showprogress=False)
    assert list(lgca.data) == []


@pytest.mark.parametrize("density", [0.1, 1.0, 7.0])
@pytest.mark.parametrize("bc", ["periodic", "reflecting"])
def test_the_recording_estimate_of_cell_tables(bc, density):
    """The estimate was that of the counts per channel, 23 times the memory of the recorded cells."""
    lgca = get_lgca(geometry="hex", dims=(10, 10), ib=True, ve=False, density=density, bc=bc, seed=1,
                    interaction="random_walk")
    stamps = 21 * np.dtype(int).itemsize
    estimate = estimate_recording_bytes(lgca, 20, [NodeRecorder()])
    lgca.timeevo(20, record=True, recorddens=False, showprogress=False)
    assert estimate - stamps == sum(cells.label.nbytes + cells.index.nbytes + cells.channel.nbytes
                                    for cells in lgca.cells_t)


def test_a_run_that_fits_is_not_refused_and_a_refused_one_says_how_to_run():
    lgca = get_lgca(geometry="hex", dims=(100, 100), ib=True, ve=False, density=0.1, seed=1)
    assert estimate_recording_bytes(lgca, 1000, [NodeRecorder()]) < 30e6  # was 560 MB
    with pytest.raises(ValueError, match=r"SimulationRunner\(lgca, .*max_recording_bytes="):
        lgca.timeevo(10 ** 9, record=True, showprogress=False)


@pytest.mark.parametrize("family", FAMILIES)
def test_the_recording_estimate_of_channel_states(family):
    volume_exclusion, identity = FAMILIES[family]
    lgca = get_lgca(geometry="lin", dims=8, ib=identity, ve=volume_exclusion, density=1.0, bc="absorbing", seed=1,
                    interaction="only_propagation")
    estimate = estimate_recording_bytes(lgca, 0, [NodeRecorder()]) - np.dtype(int).itemsize
    assert estimate == (24 * _cells(lgca) if family == "nove_ib" else lgca.nodes[lgca.nonborder].nbytes)


def _snapshots(folder, **options):
    return PlotSnapshotObserver(output_dir=folder, cbar=False, **options)


@pytest.mark.parametrize("first, second", [
    ({"kind": "density", "species": 0}, {"kind": "density", "species": 1}),
    ({"kind": "scalarfield", "field": "oxygen"}, {"kind": "scalarfield", "field": "drug"}),
    ({"kind": "density", "schedule": Schedule(every=2)}, {"kind": "density", "schedule": Schedule(steps=[4])}),
    ({"kind": "density", "filename": "last.png"}, {"kind": "flux", "filename": "last.png"}),
])
def test_plot_snapshots_do_not_overwrite_each_other(tmp_path, first, second):
    """The files of the second observer replaced those of the first, which listed them as its own."""
    folder = tmp_path / "plots"
    spec = _spec("nove", "random_walk", n_species=2, fields={"oxygen": np.ones((6, 6)), "drug": np.zeros((6, 6))},
                 observers=[_snapshots(folder, **first), _snapshots(tmp_path / "a" / ".." / "plots", **second)])
    with pytest.raises(ValueError, match="filename=.*output_dir="):
        run_model(spec, showprogress=False)
    assert not folder.exists()


def test_plot_snapshots_share_a_folder_if_their_files_differ(tmp_path):
    observers = [_snapshots(tmp_path, schedule=Schedule(steps=[0, 50])),
                 _snapshots(tmp_path, schedule=Schedule(steps=[1, 50])),
                 _snapshots(tmp_path, kind="flux", schedule=Schedule(steps=[0])),
                 _snapshots(tmp_path, filename="again_{step}.png", schedule=Schedule(steps=[0])),
                 _snapshots(tmp_path / "more", schedule=Schedule(steps=[0])),
                 PlotSnapshotObserver(cbar=False, schedule=Schedule(steps=[0]))]
    run_model(_spec("classical", "random_walk", steps=2, observers=observers), showprogress=False)
    paths = [path for observer in observers for path in observer.paths]
    assert len(paths) == len(set(paths)) == 5 and all(path.is_file() for path in paths)


@pytest.mark.parametrize("geometry", GEOMETRIES)
def test_timeevo_records_order_parameters_and_cell_types_of_several_species(geometry):
    """The method of the models with several species did not know recordorderparams."""
    dims = GEOMETRIES[geometry]
    lgca = get_lgca(geometry=geometry, dims=dims, density=2.0, ve=False, n_species=2, restchannels=1, seed=1,
                    interaction="only_propagation")
    nodes = lgca.nodes[lgca.nonborder]
    single = get_lgca(geometry=geometry, nodes=nodes.sum(axis=-2), ve=False, interaction="only_propagation")
    for model in (lgca, single):
        model.timeevo(2, record=True, recordN=True, recordorderparams=True, recordpertype=True, showprogress=False)
    for name in ("population", "polar_alignment", "mean_alignment"):
        np.testing.assert_allclose(lgca.data[name], single.data[name], err_msg=name)
    for name in ("moving", "resting"):
        np.testing.assert_array_equal(lgca.data[name].sum(axis=-1), single.data[name], err_msg=name)
    assert np.isfinite(lgca.data["entropy"]).all()


@pytest.mark.parametrize("family", FAMILIES)
def test_timeevo_records_moving_and_resting_cells_of_every_family(family):
    """The hint of lgca.data named recordpertype, which identity-based models did not take."""
    volume_exclusion, identity = FAMILIES[family]
    lgca = get_lgca(geometry="square", dims=(5, 5), density=1.5, ib=identity, ve=volume_exclusion, restchannels=1,
                    interaction="random_walk", seed=1)
    lgca.timeevo(3, showprogress=False)
    with pytest.raises(KeyError, match="recordpertype=True"):
        lgca.data["moving"]
    lgca.timeevo(3, record=True, recordN=True, recordpertype=True, showprogress=False)
    np.testing.assert_array_equal(lgca.data["moving"] + lgca.data["resting"], lgca.data["density"])
    assert lgca.data["moving"].sum() > 0 < lgca.data["resting"].sum()


def _read_values(path):
    with open(path, encoding="utf-8") as handle:
        return [float(row["value"]) for row in csv.DictReader(handle)]


@pytest.mark.parametrize("family, n_species", [("nove", 1), ("nove", 2), ("nove_ib", 1)])
@pytest.mark.parametrize("kind", ["channel_pop", "channel_population"])
def test_csv_snapshots_of_the_cells_per_channel(tmp_path, family, n_species, kind):
    """With one species and no identities: AttributeError: no attribute 'channel_pop'."""
    snapshots = CSVSnapshotObserver(kind=kind, output_dir=tmp_path)
    result = run_model(_spec(family, "random_walk", observers=[snapshots, ChannelDensityRecorder()], steps=2,
                             n_species=n_species), showprogress=False)
    assert len(snapshots.paths) == 3
    for path, recorded in zip(snapshots.paths, result.data["channel_population"], strict=True):
        assert _read_values(path) == recorded.ravel().tolist()


@pytest.mark.parametrize("family, kind, error, message", [
    ("classical", "channel_pop", RuntimeError, "volume exclusion.*kind='nodes'"),
    ("ib", "channel_pop", RuntimeError, "volume exclusion.*kind='nodes'"),
    ("nove", "densities", ValueError, "Unknown CSV snapshot kind 'densities'.*'channel_pop'"),
])
def test_csv_snapshots_that_a_model_does_not_have_fail_before_the_run(tmp_path, family, kind, error, message):
    folder = tmp_path / "snapshots"
    observer = CSVSnapshotObserver(kind=kind, output_dir=folder, schedule=Schedule(steps=[5]))
    model = build_model(_spec(family, "random_walk", observers=[observer]))
    with pytest.raises(error, match=message):
        model.run(showprogress=False)
    assert not folder.exists()
    with pytest.raises(error, match=message):  # also biolgca validate and biolgca run
        _check_recorders(model)


class _Breaks(Observer):
    def __init__(self, at):
        super().__init__()
        self.at = at

    def on_step(self, lgca, step):
        if step == self.at:
            raise ValueError("broken")


@pytest.mark.parametrize("at", [0, 3])
def test_files_hold_the_completed_steps_of_a_run_that_an_observer_stopped(tmp_path, at):
    """The observers before the broken one kept what they had recorded in the failed step."""
    series = ScalarTimeSeriesRecorder({"mean": lambda lgca: float(lgca.cell_density.mean()), "population": _cells},
                                      output_path=tmp_path / "series.csv")
    snapshots = CSVSnapshotObserver(output_dir=tmp_path)
    last = CSVSnapshotObserver(output_dir=tmp_path, filename="last.csv")
    plots = PlotSnapshotObserver(output_dir=tmp_path, cbar=False, retain_results=True)
    movie = AnimationObserver(cbar=False)
    observers = [series, snapshots, last, plots, movie, DensityRecorder(), _Breaks(at)]
    model = build_model(_spec("classical", "random_walk", observers=observers))
    with pytest.raises(ValueError, match="broken") as error:
        model.run(showprogress=False)

    assert not [note for note in error.value.__notes__ if "could not" in note]
    done = list(range(at))
    assert [row["step"] for row in series.records] == done
    assert (tmp_path / "series.csv").exists() == bool(done)
    if done:
        with open(tmp_path / "series.csv", encoding="utf-8") as handle:
            assert [int(row["step"]) for row in csv.DictReader(handle)] == done
    assert sorted(path.name for path in tmp_path.glob("density_*.csv")) == [f"density_{step:05d}.csv" for step in done]
    assert sorted(path.name for path in tmp_path.glob("*.png")) == [f"density_{step:05d}.png" for step in done]
    assert len(snapshots.paths) == len(plots.paths) == len(last.paths) == len(done)
    assert (tmp_path / "last.csv").exists() == bool(done)  # one file for all steps: that of a completed step stays
    assert [step for step, _ in plots.results] == movie.frame_steps == done
    assert len(model.lgca.dens_t) == len(done)


def test_a_failed_rule_leaves_no_note_on_a_metric_of_ones_own():
    calls = []

    def breaks(lgca):
        calls.append(1)
        if len(calls) == 2:
            raise ValueError("broken")

    lgca = get_lgca(geometry="lin", dims=6, density=1.0, interaction=breaks, seed=1)
    series = ScalarTimeSeriesRecorder({"mean": lambda lgca: float(lgca.cell_density.mean())})
    with pytest.raises(ValueError, match="broken") as error:
        SimulationRunner(lgca, timesteps=3, observers=[series], showprogress=False).run()
    assert not [note for note in error.value.__notes__ if "could not drop" in note]
    assert [row["step"] for row in series.records] == [0, 1]
