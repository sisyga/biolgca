"""Regressions of the bug hunt of December 2026 in identity-based models: labels, families and their plots."""
import warnings

import numpy as np
import pytest

from lgca import get_lgca
from lgca.model import (
    AnalysisSpec,
    ModelSpec,
    SpaceSpec,
    StateSpec,
    TimeSpec,
    build_model,
)
from lgca.pipeline import InteractionPipelineSpec
from lgca.plots import IdentityColourMapper, PropertyColourMapper
from lgca.simulation import FamilyPopulationRecorder

pytest.importorskip("matplotlib", reason="requires matplotlib for plotting tests")

BOUNDARIES = ("periodic", "reflecting", "absorbing")
GEOMETRIES = (("lin", 8), ("square", (5, 5)), ("hex", (6, 6)), ("cubic", 4), ("moore", 4))


def _labels(lgca):
    """Sorted labels of the cells at interior nodes."""
    nodes = lgca.nodes[lgca.nonborder]
    if nodes.dtype == object:
        return np.array(sorted(label for channel in nodes.flat for label in channel), dtype=int)
    return np.sort(nodes[nodes > 0]).astype(int)


def _with_record(fam_pop_t, ancestor):
    """A model with this record of family populations and this family tree."""
    lgca = get_lgca(geometry="lin", dims=4, ib=True, interaction="only_propagation", seed=0)
    descendants = [[child for child, parent in enumerate(ancestor) if parent == family and child]
                   for family in range(len(ancestor))]
    lgca.family_props = {"ancestor": list(ancestor), "descendants": descendants}
    lgca.maxfamily = len(ancestor) - 1
    lgca.fam_pop_t = np.array(fam_pop_t)
    lgca.fam_pop_steps = np.arange(len(fam_pop_t))
    return lgca


def _wedges(axis):
    """Height of every wedge at every time it is drawn at, keyed by family (the legend label)."""
    heights = {}
    for wedge in axis.collections:
        vertices = wedge.get_paths()[0].vertices
        heights[wedge.get_label()] = {time: np.ptp(vertices[vertices[:, 0] == time, 1])
                                      for time in np.unique(vertices[:, 0])}
    return heights


# Muller plots and the recorded family populations

def test_muller_plot_skips_times_without_a_cell():
    """Frequencies were 0/0 at times without a cell, and the plot stopped with "zero-size array"."""
    # family 2 (child of 1) has a child but no recorded cell, and the population dies out
    record = [[0, 4, 0, 0], [0, 3, 0, 1], [0, 0, 0, 2], [0, 0, 0, 0], [0, 0, 0, 0]]
    lgca = _with_record(record, ancestor=[0, 0, 1, 2])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _, axis, _, _ = lgca.muller_plot(label_map=lambda family: str(family))
    heights = _wedges(axis)
    assert heights["1"][0] == heights["1"][1] == heights["1"][2] == pytest.approx(1)  # with its descendants
    assert heights["3"][1] == pytest.approx(0.25) and heights["3"][2] == pytest.approx(1)
    assert all(height == 0 for family in heights.values() for time, height in family.items() if time > 2)

    # nothing to draw after the extinction, and around it only the times before
    lgca.muller_plot(t_slice=slice(3, None))
    lgca.muller_plot(t_slice=slice(2, None))


@pytest.mark.parametrize("cutoff", [{"cutoff_rel": 0.5}, {"cutoff_abs": 6}])
def test_muller_plot_of_a_living_population_whose_families_are_below_the_cutoff(cutoff):
    """After the founders had died out, no family above the cutoff had a cell: the same ValueError."""
    record = [[0, 6, 0, 0, 0], [0, 4, 1, 1, 1], [0, 0, 2, 2, 2], [0, 0, 2, 2, 2]]
    lgca = _with_record(record, ancestor=[0, 0, 1, 1, 2])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        kept = lgca.filter_family_population_t(**cutoff)
        _, axis, _, _ = lgca.muller_plot(label_map=lambda family: str(family), **cutoff)
    np.testing.assert_array_equal(kept.sum(1), [6, 4, 0, 0])
    assert _wedges(axis)["1"] == {0: 1, 1: 1, 2: 0}


def test_muller_plot_of_a_run_with_a_cutoff():
    lgca = get_lgca(geometry="lin", dims=30, ib=True, ve=False, density=4, seed=0,
                    interaction="go_or_grow_glioblastoma", r_m=0.5, r_b=0.9, r_d=0.25, kappa=0)
    lgca.timeevo(60, recordfampop=True, showprogress=False)
    lgca.muller_plot(cutoff_rel=0.3)


def test_family_analyses_of_a_record_that_ends_before_the_last_family_was_founded():
    """Families founded after the last recorded time have no column in the record: IndexError."""
    lgca = _with_record([[0, 3, 0], [0, 2, 1]], ancestor=[0, 0, 1])
    before, founders = lgca.calc_init_families_pop_t()
    lgca.add_family(2)
    lgca.add_family(1)
    after, founders_after = lgca.calc_init_families_pop_t()
    np.testing.assert_array_equal(after, before)
    np.testing.assert_array_equal(founders_after, founders)
    _, axis, _, _ = lgca.muller_plot(label_map=lambda family: str(family))
    assert _wedges(axis)["2"][1] == pytest.approx(1 / 3)
    assert set(_wedges(axis)) == {"0", "1", "2"}
    assert lgca.fam_pop_t.shape == (2, 3)  # the record itself, which result.data may hold, is unchanged


@pytest.mark.parametrize("ve", [True, False])
def test_a_model_steps_on_after_a_run_and_plots_the_recorded_times(ve):
    model = build_model(ModelSpec(
        space=SpaceSpec(geometry="lin", dims=20), time=TimeSpec(steps=5, seed=1),
        state=StateSpec(density=1, restchannels=1, identity_based=True, volume_exclusion=ve,
                        capacity=None if ve else 10),
        dynamics=InteractionPipelineSpec(operators=[
            {"name": "birth_death", "parameters": {"birth_rate": 0.4, "new_family": True}}]),
        analysis=AnalysisSpec(observers=[FamilyPopulationRecorder()])))
    model.run(showprogress=False)
    recorded = model.lgca.fam_pop_t.shape[1]
    for _ in range(3):
        model.step()
    assert model.lgca.maxfamily + 1 > recorded
    model.lgca.muller_plot()
    population, _ = model.lgca.calc_init_families_pop_t()
    np.testing.assert_array_equal(population.sum(1), model.lgca.fam_pop_t.sum(1))


@pytest.mark.parametrize("cmap", [None, ["red", "green", "blue"], [[1, 0, 0], [0, 1, 0], [0, 0, 1]]])
def test_families_do_not_share_a_colour_with_their_relatives(cmap):
    """Only the colour of the parent was avoided: 40 sisters got 19 colours of tab20."""
    # family 1 has 40 daughters, the first of which has a daughter of its own
    ancestor = [0, 0] + [1] * 40 + [2]
    descendants = [[1], list(range(2, 42)), [42]] + [[] for _ in range(40)]
    mapper = IdentityColourMapper(cmap, descendants, ancestor)
    colours = [mapper.get_colour(family) for family in range(43)]
    assert len(set(colours[1:42])) == 41
    assert colours[42] != colours[2] and colours[0] != colours[1]
    # the random colours after the end of the cycle are the same in the next plot
    again = IdentityColourMapper(cmap, descendants, ancestor)
    assert [again.get_colour(family) for family in range(43)] == colours


def test_the_colour_of_a_daughter_can_be_asked_for_before_that_of_the_mother():
    """KeyError of the mother when a second daughter was asked for."""
    mapper = IdentityColourMapper(["red", "green", "blue"], [[1], [2, 3], [], []], [0, 0, 1, 1])
    assert len({mapper.get_colour(family) for family in (2, 3, 1)}) == 3


@pytest.mark.parametrize("values, limits", [([0, -1.0, 0.5, -0.2], (-1.0, 0.5)), ([0, -1.0, -0.5], (-1.0, 0)),
                                            ([-2.0, -1.0], (-2.0, 0)), ([0, 0.2, 0.4], (0, 0.4))])
def test_negative_family_properties_have_colours_of_their_own(values, limits):
    """The colours ran from 0 to the maximum: one colour for all negative values, and an error without a positive one."""
    mapper = PropertyColourMapper(values, None, None)
    _, norm = mapper.get_colour_scale()
    assert (norm.vmin, norm.vmax) == limits
    assert len({mapper.get_colour(family) for family in range(len(values))}) == len(set(values))
