"""Regressions of the bug hunt of December 2026 in identity-based models: labels, families and their plots."""
import re
import warnings

import numpy as np
import pytest

from lgca import get_lgca, interaction
from lgca.ib_base import IBLGCA_base
from lgca.initializers import apply_initializer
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
from lgca.simulation import (
    RECORDED,
    FamilyPopulationRecorder,
    OrderParameterRecorder,
    PerTypeRecorder,
    Schedule,
    SimulationRunner,
)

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
        warnings.simplefilter("error", RuntimeWarning)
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
        warnings.simplefilter("error", RuntimeWarning)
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


def test_family_analyses_of_a_rule_that_founds_families_in_its_body():
    """Its record was padded only up to the last recorded time, and its floats did not add to integers."""
    @interaction(kind="birth_death", families="ib")
    def clones(state):
        state.cells.divide(state.rng.random(len(state.cells)) < 0.3, new_family=True)

    model = build_model(ModelSpec(
        space=SpaceSpec(geometry="lin", dims=20), time=TimeSpec(steps=5, seed=1),
        state=StateSpec(density=1, restchannels=1, identity_based=True),
        dynamics=InteractionPipelineSpec(operators=[clones(), {"name": "random_walk"}]),
        analysis=AnalysisSpec(observers=[FamilyPopulationRecorder(Schedule(every=3))])))
    model.lgca.init_families()
    model.run(showprogress=False)
    lgca = model.lgca
    assert lgca.fam_pop_t.shape[1] < lgca.maxfamily + 1  # families were founded after step 3
    total = lgca.fam_pop_t.sum(1)
    np.testing.assert_array_equal(lgca.calc_init_families_pop_t()[0].sum(1), total)
    np.testing.assert_array_equal(lgca.calc_generation_pop_t().sum(1), total)
    lgca.muller_plot()


# labels, ghost nodes and traits of a new population

def _region_model(ve, boundary="periodic", geometry="square", dims=(10, 10), **state):
    return build_model(ModelSpec(
        space=SpaceSpec(geometry=geometry, dims=dims, boundary=boundary), time=TimeSpec(steps=3, seed=1),
        state=StateSpec(identity_based=True, volume_exclusion=ve, restchannels=1, capacity=None if ve else 8,
                        initializer={"name": "region", "parameters": {"extent": 3, "density": 2.0}}, **state),
        dynamics=InteractionPipelineSpec(operators=[
            {"name": "birth_death", "parameters": {"birth_rate": 0.5}}, {"name": "random_walk"}])))


@pytest.mark.parametrize("ve", [True, False])
@pytest.mark.parametrize("boundary", BOUNDARIES)
def test_the_cells_of_a_region_have_the_first_labels(boundary, ve):
    """``maxlabel`` was that of the cells removed outside the region (periodic, or without volume exclusion)."""
    model = _region_model(ve, boundary, traits={"r_b": 0.2})
    lgca = model.lgca
    labels = _labels(lgca)
    assert labels.size > 5
    np.testing.assert_array_equal(labels, np.arange(labels.size) + ve)
    assert lgca.maxlabel == labels.max()
    assert len(lgca.props["r_b"]) == lgca.maxlabel + 1
    model.run(showprogress=False)
    labels = _labels(lgca)
    assert np.unique(labels).size == labels.size


@pytest.mark.parametrize("ve", [True, False])
@pytest.mark.parametrize("geometry, dims", [("lin", 20), ("hex", (8, 8)), ("cubic", 5), ("moore", 5)])
def test_the_labels_of_a_region_are_counted_in_every_geometry(geometry, dims, ve):
    lgca = _region_model(ve, geometry=geometry, dims=dims).lgca
    np.testing.assert_array_equal(_labels(lgca), np.arange(int(ve), lgca.maxlabel + 1))


@pytest.mark.parametrize("ve", [True, False])
@pytest.mark.parametrize("boundary", BOUNDARIES)
def test_a_region_in_a_model_whose_cells_have_traits(boundary, ve):
    """The trait tables kept the length of the full lattice: a ValueError at the first division."""
    interaction = {"interaction": "birthdeath", "track_inheritance": True} if ve else {"interaction": "birthdeath"}
    lgca = get_lgca(geometry="square", dims=(10, 10), ib=True, ve=ve, bc=boundary, restchannels=1, seed=1,
                    density=1, r_b=0.9, **interaction)
    apply_initializer(lgca, {"name": "region", "parameters": {"extent": 3, "density": 2.0}})
    labels = _labels(lgca)
    assert all(len(values) == labels.max() + 1 for values in lgca.props.values())
    if ve:
        assert lgca.maxfamily == labels.size  # every initial cell founds a family
    lgca.timeevo(2, showprogress=False)
    assert _labels(lgca).size > labels.size


@pytest.mark.parametrize("ve", [True, False])
@pytest.mark.parametrize("geometry, dims", GEOMETRIES)
def test_random_reset_refreshes_the_ghost_nodes_and_counts_the_labels(geometry, dims, ve):
    """Without volume exclusion, the ghost nodes kept the old cells and ``maxlabel`` was one too large."""
    lgca = get_lgca(geometry=geometry, dims=dims, ib=True, ve=ve, density=1, restchannels=1, seed=1,
                    interaction="random_walk")
    lgca.timeevo(1, showprogress=False)
    lgca.random_reset(2.0)
    assert lgca.maxlabel == _labels(lgca).max()
    neighbours = lgca.nb_sum(lgca.cell_density)[lgca.nonborder]
    lgca.apply_boundaries()
    lgca.update_dynamic_fields()
    np.testing.assert_array_equal(neighbours, lgca.nb_sum(lgca.cell_density)[lgca.nonborder])
    lgca.init_families("heterogeneous")
    assert lgca.num_families_total() == _labels(lgca).size


def test_random_reset_keeps_the_capacity_a_default_of_the_interaction():
    """The capacity 8 of ``birthdeath`` counted as given by the user after ``random_reset``."""
    def capacities(reset, **kwargs):
        lgca = get_lgca(geometry="lin", dims=10, ib=True, ve=False, density=1, seed=1, interaction="birthdeath",
                        **kwargs)
        if reset:
            lgca.random_reset(1.0)
        found = [lgca.capacity]
        lgca.set_interaction(interaction="random_walk")
        return found + [lgca.capacity]

    assert capacities(True) == capacities(False) == [8, 3]
    assert capacities(True, capacity=5) == capacities(False, capacity=5) == [5, 5]


@pytest.mark.parametrize("ve", [True, False])
def test_random_reset_refuses_traits_given_per_cell_before_anything_changes(ve):
    """The cells were replaced and the traits removed before the error."""
    nodes = np.zeros((6, 4 if ve else 3), dtype=int)
    nodes[:5, 0] = 1
    lgca = get_lgca(geometry="lin", nodes=nodes.astype(bool) if ve else nodes, ib=True, ve=ve, seed=1,
                    interaction="go_or_grow", kappa=[1.0, 2.0, 3.0, 4.0, 5.0], theta=0.5)
    state = lgca.rng.bit_generator.state
    with pytest.raises(ValueError, match="one value per cell for kappa"):
        lgca.random_reset(1.0)
    assert lgca.rng.bit_generator.state == state
    np.testing.assert_array_equal(_labels(lgca), np.arange(5) + ve)
    np.testing.assert_array_equal(np.asarray(lgca.props["kappa"])[_labels(lgca)], [1, 2, 3, 4, 5])
    lgca.timeevo(2, showprogress=False)

    lgca.set_interaction(interaction="go_or_grow", kappa=2.0, theta=0.5)  # as the message says
    lgca.random_reset(1.0)
    lgca.timeevo(2, showprogress=False)


# family tracking

def _check_family_tree(lgca):
    """Families are numbered 1 to maxfamily, and both directions of the tree agree."""
    ancestor, descendants = lgca.family_props["ancestor"], lgca.family_props["descendants"]
    assert len(ancestor) == len(descendants) == lgca.maxfamily + 1 == lgca.num_families_total() + 1
    for family, children in enumerate(descendants):
        assert children == [child for child in range(1, len(ancestor)) if ancestor[child] == family]


@pytest.mark.parametrize("ve", [True, False])
def test_every_living_cell_founds_a_family(ve):
    """Families were founded for every label up to ``maxlabel``, also for those of dead cells."""
    lgca = get_lgca(geometry="lin", dims=20, ib=True, ve=ve, density=1, restchannels=1, seed=1,
                    interaction="birthdeath", r_b=0.3, r_d=0.2)
    lgca.timeevo(20, showprogress=False)
    labels = _labels(lgca)
    assert 0 < labels.size < lgca.maxlabel
    lgca.init_families("heterogeneous")
    _check_family_tree(lgca)
    np.testing.assert_array_equal(np.asarray(lgca.props["family"])[labels], np.arange(1, labels.size + 1))
    assert len(lgca.props["family"]) == lgca.maxlabel + 1
    population, founders = lgca.calc_init_families_pop()
    np.testing.assert_array_equal(population, 1)
    np.testing.assert_array_equal(founders, np.arange(1, labels.size + 1))
    lgca.timeevo(3, showprogress=False, recordfampop=True)
    assert lgca.fam_pop_t.shape == (4, labels.size + 1)


def test_labels_given_by_the_user_do_not_count_as_families():
    nodes = np.array([[5, 0, 0], [0, 9, 0]])
    lgca = get_lgca(geometry="lin", nodes=nodes, restchannels=1, ib=True, interaction="birthdeath",
                    track_inheritance=True)
    assert lgca.maxfamily == 2
    assert np.asarray(lgca.props["family"])[[5, 9]].tolist() == [1, 2]


@pytest.mark.parametrize("ve", [True, False])
@pytest.mark.parametrize("type", ["homogeneous", "heterogeneous"])
def test_families_of_a_new_model(type, ve):
    """For the labels of a new model the numbers are those of earlier versions."""
    lgca = get_lgca(geometry="lin", dims=6, ib=True, ve=ve, density=1, seed=1, interaction="random_walk")
    cells = _labels(lgca).size
    lgca.init_families(type)
    placeholder = [0] if ve else []  # label 0 is a cell without volume exclusion
    families = [1] * cells if type == "homogeneous" else list(range(1, cells + 1))
    assert list(lgca.props["family"]) == placeholder + families
    _check_family_tree(lgca)
    # a list of its own: a function interaction may append the families of daughters to props["family"]
    assert lgca.family_props["descendants"][0] is not lgca.props["family"]


def test_families_without_a_tree_replace_an_earlier_tree():
    """The tree of the earlier interaction stayed, and the family analyses combined it with the new families."""
    lgca = get_lgca(geometry="lin", dims=20, ib=True, density=1, restchannels=2, seed=1,
                    interaction="go_and_grow_mutations", r_m=0.5)
    lgca.timeevo(5, showprogress=False)
    assert lgca.num_families_total() > 1
    families, before = lgca.maxfamily, lgca.num_families_total()
    lgca.set_interaction(interaction="birthdeath", track_inheritance=True)  # keeps the families and their tree
    assert (lgca.maxfamily, lgca.num_families_total()) == (families, before)
    lgca.init_families("heterogeneous", mutation=False)
    assert lgca.maxfamily == _labels(lgca).size
    for analysis in (lgca.num_families_total, lgca.calc_init_families_pop, lgca.calc_generation_pop):
        with pytest.raises(RuntimeError, match="no family tree"):
            analysis()

    # an interaction with mutations says how to start a tree again
    lgca.set_interaction(interaction="go_and_grow_mutations", r_m=1.0, r_b=1.0)
    with pytest.raises(ValueError, match=r"lgca.init_families\(mutation=True\)"):
        lgca.timeevo(5, showprogress=False)
    lgca.init_families(mutation=True)
    lgca.timeevo(5, showprogress=False)
    _check_family_tree(lgca)


@pytest.mark.parametrize("ve", [True, False])
def test_an_unknown_type_of_families_is_an_error(ve):
    """A misspelt type did nothing."""
    lgca = get_lgca(geometry="lin", dims=6, ib=True, ve=ve, density=1, seed=1, interaction="random_walk")
    lgca.init_families("heterogeneous")
    families, tree = list(lgca.props["family"]), lgca.family_props
    with pytest.raises(ValueError, match="'homogeneous' or 'heterogeneous', got 'heterogenous'"):
        lgca.init_families("heterogenous")
    assert lgca.props["family"] == families and lgca.family_props is tree


# geometries without volume exclusion

@pytest.mark.parametrize("ve", [True, False])
@pytest.mark.parametrize("geometry, dims", GEOMETRIES)
def test_set_r_int_keeps_the_labels_and_refreshes_the_ghost_nodes(geometry, dims, ve):
    """Without volume exclusion ``maxlabel`` fell to the largest living label, and the ghost nodes were empty."""
    lgca = get_lgca(geometry=geometry, dims=dims, ib=True, ve=ve, density=2, restchannels=1, seed=1,
                    interaction="birthdeath", r_b=0.9)
    nodes = lgca.nodes
    if ve:
        nodes[nodes == lgca.maxlabel] = 0  # the newest cell dies
    else:
        for channel in nodes.flat:
            if lgca.maxlabel in channel:
                channel.remove(lgca.maxlabel)
    lgca.update_dynamic_fields()
    maxlabel, labels = lgca.maxlabel, _labels(lgca)
    assert labels.max() < maxlabel

    lgca.set_r_int(3)

    assert lgca.maxlabel == maxlabel
    np.testing.assert_array_equal(_labels(lgca), labels)
    density = lgca.cell_density.copy()
    assert density.sum() > density[lgca.nonborder].sum()  # periodic copies in the ghost nodes
    lgca.apply_boundaries()
    lgca.update_dynamic_fields()
    np.testing.assert_array_equal(density, lgca.cell_density)
    lgca.timeevo(2, showprogress=False)
    assert lgca.maxlabel > maxlabel
    assert np.unique(_labels(lgca)).size == _labels(lgca).size


@pytest.mark.parametrize("geometry, dims, channels", [("lin", (4,), 3), ("square", (3, 3), 5), ("hex", (4, 4), 7),
                                                      ("cubic", (3, 3, 3), 7), ("moore", (3, 3, 3), 27)])
def test_the_lists_of_labels_of_the_caller_are_copied(geometry, dims, channels):
    """A function interaction that edits ``lgca.nodes`` in place changed the initial state of the next model."""
    nodes = np.empty(dims + (channels,), dtype=object)
    for index in np.ndindex(nodes.shape):
        nodes[index] = []
    nodes[(1,) * len(dims) + (0,)] = [0, 1, 2]

    def loses_a_cell(lgca):
        next(channel for channel in lgca.nodes[lgca.nonborder].flat if channel).pop()

    for _ in range(2):
        lgca = get_lgca(geometry=geometry, nodes=nodes, ib=True, ve=False, interaction=loses_a_cell, seed=1)
        assert _labels(lgca).tolist() == [0, 1, 2]
        lgca.timeevo(2, showprogress=False)
        assert _labels(lgca).size == 1
    assert nodes[(1,) * len(dims) + (0,)] == [0, 1, 2]


@pytest.mark.parametrize("boundary", BOUNDARIES)
@pytest.mark.parametrize("channels", [2, 3])
def test_1d_cells_move_alike_whether_or_not_a_rule_reads_the_nodes(boundary, channels):
    """Without a rest channel, the propagation of the lists kept the left-moving cells where they were."""
    nodes = np.empty((7, channels), dtype=object)
    for index in np.ndindex(nodes.shape):
        nodes[index] = []
    for channel in range(channels):
        nodes[3, channel] = [channel]
    models = [get_lgca(geometry="lin", nodes=nodes, ib=True, ve=False, bc=boundary, interaction=interaction)
              for interaction in ("only_propagation", lambda lgca: lgca.nodes)]
    for _ in range(9):
        states = []
        for lgca in models:
            lgca.timeevo(1, showprogress=False)
            states.append(lgca.nodes[lgca.nonborder].tolist())
        assert states[0] == states[1]


@pytest.mark.parametrize("channels", [2, 3])
def test_1d_cells_without_a_rest_channel_move_left(channels):
    nodes = np.zeros((7, channels), dtype=int)
    nodes[3, :2] = 1
    lgca = get_lgca(geometry="lin", nodes=nodes, ib=True, ve=False, interaction=lambda lgca: lgca.nodes)
    lgca.timeevo(2, showprogress=False)
    np.testing.assert_array_equal(lgca.cell_density[lgca.nonborder], [0, 1, 0, 0, 0, 1, 0])


# plots of cell properties

def _recorded_model(ve, geometry="lin", dims=8, record=True):
    lgca = get_lgca(geometry=geometry, dims=dims, ib=True, ve=ve, density=2, restchannels=1, seed=1,
                    interaction="birthdeath")
    lgca.timeevo(3, record=record, showprogress=False)
    lgca.props["r_b_max"] = np.asarray(lgca.props["r_b"]) * 2
    return lgca


@pytest.mark.parametrize("ve", [True, False])
def test_property_plots_can_be_drawn_for_every_name(ve):
    """The name was set in math mode: "Double subscript" for r_b_max, when the figure was drawn."""
    lgca = _recorded_model(ve)
    line, _ = lgca.plot_prop_timecourse(propname="r_b_max")
    assert line.axes.get_ylabel() == "r_b_max"
    line.figure.canvas.draw()
    image = lgca.plot_prop_spatial(propname="r_b_max")
    assert "Property r_b_max" in [axis.get_ylabel() for axis in image.figure.axes + image.axes.child_axes]
    image.figure.canvas.draw()


@pytest.mark.parametrize("ve", [True, False])
def test_plot_prop_timecourse_has_the_defaults_and_results_of_its_docstring(ve):
    lgca = _recorded_model(ve)
    line, _ = lgca.plot_prop_timecourse()  # labelled None with volume exclusion, a list of lines without
    assert line.axes.get_ylabel() == "r_b"
    # a table of one's own: KeyError of the first property of the model without volume exclusion
    line, _ = lgca.plot_prop_timecourse(props={"mine": np.full(lgca.maxlabel + 1, 0.25)})
    assert line.axes.get_ylabel() == "mine"
    np.testing.assert_allclose(line.get_ydata(), 0.25)


@pytest.mark.parametrize("ve", [True, False])
@pytest.mark.parametrize("geometry, dims", [("square", (5, 5)), ("hex", (6, 6))])
def test_plot_prop_spatial_names_the_property(geometry, dims, ve):
    """With volume exclusion, the colour bar said "Scalar field"."""
    figure, _, _ = _recorded_model(ve, geometry, dims).plot_prop_spatial()
    axes = figure.axes + [child for axis in figure.axes for child in axis.child_axes]
    assert "r_b" in [axis.get_ylabel() for axis in axes]


@pytest.mark.parametrize("ve", [True, False])
def test_plot_prop_timecourse_opens_a_figure_of_its_own(ve):
    """The curve was drawn over the previous plot."""
    lgca = _recorded_model(ve, "square", (5, 5))
    figure, *_ = lgca.plot_density()
    title, artists = figure.axes[0].get_title(), len(figure.axes[0].get_children())
    line, _ = lgca.plot_prop_timecourse()
    assert line.figure is not figure
    assert figure.axes[0].get_title() == title and len(figure.axes[0].get_children()) == artists
    second, _ = lgca.plot_prop_timecourse(propname="r_b_max", ax=line.axes)
    assert second.axes is line.axes and len(line.axes.lines) == 2


@pytest.mark.parametrize("ve", [True, False])
@pytest.mark.parametrize("plot", ["plot_prop_timecourse", "plot_prop_spatial"])
def test_property_plots_say_which_recording_they_need(plot, ve):
    """A bare AttributeError of nodes_t."""
    lgca = _recorded_model(ve, record=False)
    with pytest.raises(RuntimeError, match="record=True, or run the model with a NodeRecorder"):
        getattr(lgca, plot)()


# texts that contradicted the code

@pytest.mark.parametrize("family", [{}, {"ve": False}, {"ib": True}, {"ib": True, "ve": False}, {"n_species": 2},
                                    {"n_species": 2, "ve": False}],
                         ids=lambda family: "-".join(family) or "classical")
def test_the_error_of_a_missing_recording_names_keywords_of_the_model(family):
    """It told users of identity-based models to pass recordpertype=True, which their timeevo refuses."""
    lgca = get_lgca(geometry="lin", dims=6, density=1, seed=1, interaction="random_walk", **family)
    for run in (lambda: None, lambda: lgca.timeevo(1, showprogress=False)):
        run()
        with pytest.raises(KeyError, match="was not recorded") as error:
            lgca.data["entropy"]
        keywords = dict.fromkeys(re.findall(r"(record\w*)=True", str(error.value)), True)
        assert {"record", "recordN", "recordpertype"} <= set(keywords)
    if family.get("ib"):
        lgca.init_families()
    lgca.timeevo(1, showprogress=False, **keywords)

    SimulationRunner(lgca, 1, observers=[PerTypeRecorder()], showprogress=False).run()  # the other way it names
    assert lgca.velcells_t.shape[0] == 2


def test_the_normalized_entropy_is_one_minus_the_share_of_the_largest():
    """The texts said entropy / largest entropy."""
    nodes = np.zeros((8, 3), dtype=int)
    lgca = get_lgca(geometry="lin", nodes=nodes, ve=False, interaction="only_propagation")
    assert lgca.calc_entropy() == 0 and lgca.calc_normalized_entropy() == 1
    nodes[:, 2] = np.arange(8)
    lgca = get_lgca(geometry="lin", nodes=nodes, ve=False, interaction="only_propagation")
    assert lgca.calc_entropy() == pytest.approx(3) and lgca.calc_normalized_entropy() == pytest.approx(0)
    for text in (type(lgca).calc_normalized_entropy.__doc__, RECORDED["normalized_entropy"][3],
                 OrderParameterRecorder.__doc__):
        assert "1 - " in text


def test_a_family_that_reaches_the_cutoff_is_kept_and_the_shapes_are_as_documented():
    lgca = _with_record([[0, 4, 0], [0, 3, 1]], ancestor=[0, 0, 1])
    np.testing.assert_array_equal(lgca.filter_family_population_t(cutoff_abs=4), [[0, 4, 0], [0, 3, 0]])
    np.testing.assert_array_equal(lgca.total_population_t(cutoff_rel=0.25), [4, 4])
    population, founders = lgca.calc_init_families_pop_t()
    assert population.shape == (2, 1) and founders.tolist() == [1]
    assert "exceeded" not in "".join(getattr(IBLGCA_base, name).__doc__ or "" for name in dir(IBLGCA_base)
                                     if name.endswith("_t") or name == "muller_plot")
    _, _, _, colour_of = lgca.muller_plot()
    assert colour_of(1) != colour_of(2)
