"""lgca.explore: a model running live in a notebook, with controls for its parameters."""

import asyncio
import doctest
import sys
import time

import ipywidgets as widgets
import matplotlib
import numpy as np
import pytest

import lgca
import lgca.explorer
from lgca.explorer import explore
from lgca.fields import PDESpec
from lgca.model import ModelSpec, SpaceSpec, StateSpec, TimeSpec, build_model, run_model
from lgca.pipeline import (
    InteractionPipelineSpec,
    ReorientationSpec,
    ReorientationTermSpec,
)
from lgca.simulation import _total_population

matplotlib.use("Agg")

PNG = b"\x89PNG"


def _spec(geometry="square", dims=(12, 12), operators=None, **state):
    state.setdefault("density", 0.3)
    state.setdefault("restchannels", 1)
    return ModelSpec(space=SpaceSpec(geometry=geometry, dims=dims), state=StateSpec(**state),
                     time=TimeSpec(steps=5, seed=3),
                     dynamics=InteractionPipelineSpec(operators=operators or [{"name": "random_walk"}]))


def _growth(**state):
    return _spec(operators=[{"name": "birth_death", "parameters": {"birth_rate": 0.2}}, {"name": "random_walk"}],
                 **state)


def _chemotaxis(geometry="square", dims=(12, 12), solver="implicit"):
    return _spec(geometry, dims, fields={"signal": 0.0}, operators=[
        PDESpec(field="signal", diffusion=1.0, decay=0.1, cells=[{"production": 0.2}], solver=solver),
        ReorientationSpec(terms=[ReorientationTermSpec("random_walk"),
                                 ReorientationTermSpec("chemotaxis", beta=2.0, parameters={"field": "signal"})])])


@pytest.fixture
def close():
    explorers = []
    yield explorers.append
    for explorer in explorers:
        explorer.close()


def test_the_examples_of_the_module_run():
    assert doctest.testmod(lgca.explorer).failed == 0


def test_it_is_exported():
    assert lgca.explore is explore


def test_a_model_starts_from_a_given_state_also_from_a_file(tmp_path, monkeypatch, close):
    nodes = np.random.default_rng(1).random((12, 12, 5)) < 0.3
    np.savez(tmp_path / "start.npz", nodes=nodes)
    from_file = _spec(density=None, initializer={"name": "from_npz", "parameters": {"path": "start.npz"}})
    monkeypatch.chdir(tmp_path)
    explorers = [explore(_spec(density=None, nodes=nodes), {"seed": [3, 4]}),
                 explore(from_file, {"seed": [3, 4]}),  # found as np.load finds it
                 explore(from_file, {"seed": [3, 4]}, resource_base=tmp_path)]  # as for a model file
    monkeypatch.chdir(tmp_path.parent)  # the model is built again from the file found when the explorer was made
    for explorer in explorers:
        close(explorer)
        for rebuild in ("reset", "control"):
            explorer.advance(2)
            explorer.reset() if rebuild == "reset" else explorer.set(seed=4)
            np.testing.assert_array_equal(explorer.model.lgca.nodes[explorer.model.lgca.nonborder], nodes)


def _channel_counts(lgca):
    """Cells in each channel of the interior nodes, read from the public ``lgca.nodes``."""
    nodes = lgca.nodes[lgca.nonborder]
    if nodes.dtype == object:  # label lists
        return np.vectorize(len, otypes=[int])(nodes)
    return (nodes > 0).astype(int) if nodes.dtype.kind == "u" else nodes.astype(int)  # labels or numbers


def _expected(lgca, view):
    """What a view shows at each node, from the public state of the model."""
    if view == "density":
        return lgca.cell_density[lgca.nonborder]
    if view.startswith("density: species "):
        return lgca.species_density[lgca.nonborder][..., int(view[-1])]
    if view == "flux":
        counts = _channel_counts(lgca)
        if counts.ndim == len(lgca.dims) + 2:  # several species
            counts = counts.sum(-2)
        return counts[..., 0] - counts[..., 1] if len(lgca.dims) == 1 else counts.sum(-1)
    return np.broadcast_to(getattr(lgca, view), lgca.cell_density.shape)[lgca.nonborder]


def _assert_shows(explorer, view, plane=None):
    """The panel shows ``view``; a plane (axis, position) of a 3D lattice is drawn like a square lattice."""
    panel = explorer._panel
    values = _expected(explorer.lgca, view)
    if plane is not None:
        values = np.take(values, plane[1], axis="xyz".index(plane[0]))
    if len(explorer.lgca.dims) == 1:  # a kymograph: the newest row is the current step
        np.testing.assert_allclose(panel.image.get_array()[-1], values)
    elif view == "flux":  # coloured by direction, clear where there are no cells
        np.testing.assert_array_equal(np.asarray(panel.artist.get_facecolor())[:, -1], np.sign(values).ravel())
    elif hasattr(panel.artist, "set_data"):  # an image
        np.testing.assert_allclose(panel.artist.get_array(), values.T)
    else:  # one patch per node
        np.testing.assert_allclose(panel.artist.get_facecolor(), panel.mappable.to_rgba(values.ravel()))


FAMILIES = [{}, {"volume_exclusion": False}, {"identity_based": True},
            {"identity_based": True, "volume_exclusion": False}, {"n_species": 2}]


@pytest.mark.parametrize("geometry, dims", [("lin", 30), ("square", (12, 10)), ("hex", (12, 10))])
@pytest.mark.parametrize("family", FAMILIES)
def test_every_view_shows_its_values_on_every_lattice_and_family(geometry, dims, family, close):
    spec = _spec(geometry, dims, operators=[{"name": "random_walk"}], fields={"signal": 0.5}, **family)
    explorer = explore(spec)
    close(explorer)
    expected = ["density"] + ([f"density: species {i}" for i in range(2)] if "n_species" in family else []) + [
        "flux", "signal"]
    assert list(explorer._view.options) == expected
    for view in expected:
        explorer._view.value = view
        explorer.advance(2)
        _assert_shows(explorer, view)
    assert explorer.frame().startswith(PNG)
    assert explorer._image.value == explorer.frame()
    assert explorer.step == 2 * len(expected)
    assert explorer._status.value == ""




def test_advance_runs_the_model_as_run_model_does(close):
    spec = _growth()
    explorer = explore(spec, steps_per_frame=3)
    close(explorer)
    explorer.advance()  # the steps per frame
    explorer.advance(2)
    reference = run_model(spec, showprogress=False)  # its five steps
    np.testing.assert_array_equal(explorer.lgca.nodes, reference.lgca.nodes)
    assert explorer._steps == list(range(6))
    assert explorer._series["population"][-1] == _total_population(explorer.lgca)


def test_a_parameter_of_the_dynamics_changes_the_running_model(close):
    explorer = explore(_growth(), {"birth_rate": (0.0, 1.0), "death_rate": (0.0, 1.0)})
    close(explorer)
    explorer.advance(3)
    lattice, nodes = explorer.lgca, explorer.lgca.nodes.copy()
    cells = _total_population(lattice)
    explorer.set(birth_rate=0.0)  # no division, no death: the cells stay
    assert explorer.step == 3 and explorer.lgca is lattice
    np.testing.assert_array_equal(lattice.nodes, nodes)
    explorer.advance(5)
    assert _total_population(lattice) == cells
    explorer.set(death_rate=1.0)
    explorer.advance(1)
    assert _total_population(lattice) == 0
    assert explorer.spec.dynamics.operators[0]["parameters"] == {"birth_rate": 0.0, "death_rate": 1.0}
    assert explorer._changes == [3, 8]


def test_a_steady_field_is_solved_again_when_its_parameters_change(close):
    spec = _chemotaxis(solver="steady")
    explorer = explore(spec, {"decay": (0.01, 1.0)}, view="signal")
    close(explorer)
    explorer.advance(4)
    explorer.set(decay=0.5)
    # the same cells in a model built with the new decay
    nodes = explorer.lgca.nodes[explorer.lgca.nonborder]
    rebuilt = build_model(lgca.study.vary(spec, {"decay": 0.5, "state.nodes": nodes, "state.density": None}))
    np.testing.assert_allclose(explorer.lgca.signal, rebuilt.lgca.signal, rtol=1e-9)


def test_other_values_build_the_model_again(close):
    spec = _growth()
    explorer = explore(spec, {"density": (0.1, 2.0), "dims": [(12, 12), (20, 8)]})
    close(explorer)
    explorer.advance(4)
    explorer.set(density=1.5)
    assert explorer.step == 0 and explorer._steps == [0]
    np.testing.assert_array_equal(explorer.lgca.nodes,
                                  build_model(lgca.study.vary(spec, {"density": 1.5})).lgca.nodes)
    explorer.set(dims=(20, 8))
    assert explorer.lgca.dims == (20, 8) and explorer.frame().startswith(PNG)


def test_reset_starts_again_with_the_current_values(close):
    spec = _growth()
    explorer = explore(spec, {"birth_rate": (0.0, 1.0)})
    close(explorer)
    explorer.advance(3)
    explorer.set(birth_rate=0.5)
    explorer.reset()
    assert explorer.step == 0 and explorer._changes == []
    reference = build_model(lgca.study.vary(spec, {"birth_rate": 0.5}))
    np.testing.assert_array_equal(explorer.lgca.nodes, reference.lgca.nodes)
    for _ in range(3):
        reference.step()
    explorer.advance(3)
    np.testing.assert_array_equal(explorer.lgca.nodes, reference.lgca.nodes)


@pytest.mark.parametrize("name, control, value", [
    ("birth_rate", (-1.0, 1.0), -0.5),  # live: rejected by the operator
    ("density", (0.1, 20.0), 19.0),  # a new model: more cells per node than channels
])
def test_an_invalid_value_is_explained_and_the_control_goes_back(name, control, value, close):
    explorer = explore(_growth(), {name: control})
    close(explorer)
    explorer.advance(2)
    before, nodes = explorer.spec, explorer.lgca.nodes.copy()
    with pytest.raises(ValueError):
        explorer.set(**{name: value})
    assert "ValueError" in explorer._status.value
    assert explorer.spec is before and explorer.step == 2
    np.testing.assert_array_equal(explorer.lgca.nodes, nodes)
    assert explorer._controls[0].widget.value != value
    explorer.advance(1)


@pytest.mark.parametrize("live", [False, True])
def test_a_rejected_change_leaves_the_running_model_as_it_was(live, close):
    from lgca import interaction
    from lgca.plugins import create_plugin
    from lgca.rules import FunctionInteractionOperator

    @interaction(kind="birth_death", families=("nove",), register=False, name="explore_test.at_most_capacity_10")
    def at_most_capacity_10(state):
        """Rejects a capacity above 10 when it runs."""
        if state.capacity > 10:
            raise ValueError("this rule needs a capacity of at most 10")

    def spec():
        # a change is tried on a model built from the spec, and before, its operator objects were those of the
        # running model; the growth and the field, objects of registered rules, count as their mappings
        return _spec("lin", 40, operators=[
            create_plugin("pde", {"field": "u", "diffusion": 0.5, "decay": 0.1, "cells": [{"production": 1.0}]}),
            create_plugin("birth_death", {"birth_rate": 0.5}),
            FunctionInteractionOperator(at_most_capacity_10),
            {"name": "birth_death", "parameters": {"death_rate": 0.1}}],
            density=1.0, volume_exclusion=False, capacity=2, fields={"u": 0.0})

    reference = build_model(spec())
    death_rate = "dynamics.operators[3].death_rate"  # the growth also has one
    explorer = explore(spec(), {"capacity": [2, 50], death_rate: (-1.0, 1.0)})
    close(explorer)
    explorer.advance(3)
    with pytest.raises(ValueError):
        if live:
            explorer.set(**{death_rate: -0.5})  # rejected when the new pipeline is set up, after the field
        else:
            explorer.set(capacity=50)  # rejected by the rule when the new model is tried for a step
    explorer.advance(10)
    for _ in range(13):
        reference.step()
    np.testing.assert_array_equal(explorer.lgca.nodes, reference.lgca.nodes)
    np.testing.assert_array_equal(explorer.lgca.u, reference.lgca.u)
    assert explorer.model.metadata["fields"]["u"] == reference.metadata["fields"]["u"]
    # the spec of the explorer holds the mappings and templates: the model runs copies of the templates
    assert explorer.spec.dynamics.operators[0]["name"] == "pde"
    assert explorer.spec.dynamics.operators[2] is not explorer.model.pipeline.operators[2]


def test_the_explorer_keeps_one_copy_of_the_initial_state(close):
    nodes = np.zeros((12, 12, 5), dtype=int)
    nodes[4:8, 4:8] = 1
    spec = _growth(nodes=nodes, density=None, volume_exclusion=False, capacity=4)
    explorer = explore(spec, {"birth_rate": (0.0, 1.0), "capacity": [4, 6]})
    close(explorer)
    nodes[:] = 0  # the caller's later changes do not reach the explorer
    explorer.reset()
    assert explorer.spec.state.nodes is not nodes and explorer.spec.state.nodes.sum() == 80
    # the model keeps the explorer's copy: a second one would only take memory (large label lists)
    for change in (lambda: None, lambda: explorer.set(birth_rate=0.5), lambda: explorer.set(capacity=6)):
        change()
        assert explorer.model.spec.state.nodes is explorer.spec.state.nodes


def test_controls_are_made_from_ranges_lists_and_widgets(close):
    log = widgets.FloatLogSlider(min=-3, max=0)
    explorer = explore(_chemotaxis(), {
        "dynamics.operators[1].terms[chemotaxis].beta": (0.0, 5.0),
        "restchannels": (0, 3),
        "geometry": ["square", "hex"],
        "decay": log,
    })
    close(explorer)
    beta, rest, geometry, decay = (control.widget for control in explorer._controls)
    assert isinstance(beta, widgets.FloatSlider) and beta.value == 2.0 and beta.description == "beta"
    assert beta.continuous_update and not rest.continuous_update  # a new model only when released
    assert isinstance(rest, widgets.IntSlider) and rest.value == 1
    assert isinstance(geometry, widgets.Dropdown) and geometry.value == "square"
    assert decay is log and decay.value == pytest.approx(0.1)
    explorer.set(geometry="hex")
    assert explorer.lgca.geometry == "hex"
    explorer.set(beta=4.0)  # by its label
    assert explorer.spec.dynamics.operators[1].terms[1].beta == 4.0


def test_a_control_starts_at_the_default_of_a_parameter_the_model_leaves_out(close):
    explorer = explore(_growth(), {"death_rate": (0.0, 1.0)})
    close(explorer)
    assert explorer._controls[0].widget.value == 0.0


def test_a_value_outside_its_range_is_moved_into_it_with_a_warning(close):
    with pytest.warns(UserWarning, match="lies outside its control"):
        explorer = explore(_growth(), {"birth_rate": (0.3, 1.0)})
    close(explorer)
    assert explorer.spec.dynamics.operators[0]["parameters"]["birth_rate"] == 0.3


def test_labels_tell_equal_names_apart(close):
    spec = _spec(operators=[ReorientationSpec(terms=[ReorientationTermSpec("polar_alignment", beta=1.0),
                                                     ReorientationTermSpec("persistent_walk", beta=0.5)])])
    explorer = explore(spec, {"dynamics.operators[0].terms[0].beta": (0.0, 3.0),
                              "dynamics.operators[0].terms[1].beta": (0.0, 3.0)})
    close(explorer)
    assert [control.widget.description for control in explorer._controls] == ["terms[0].beta", "terms[1].beta"]


@pytest.mark.parametrize("controls, error, message", [
    ({"beta": (0.0, 1.0)}, KeyError, "no field or parameter"),
    ({"birth_rate": (1.0, 0.0)}, ValueError, "min < max"),
    ({"birth_rate": "fast"}, TypeError, "must be"),
    ({"birth_rate": []}, ValueError, "lists no values"),
    ({"birth_rate": (0.0, 1.0), "dynamics.operators[0].parameters.birth_rate": (0.0, 1.0)}, ValueError,
     "the same place"),
    ({"birth_rate": (0.0, 1.0), "dynamics.operators[birth_death].birth_rate": (0.0, 1.0)}, ValueError,
     "the same place"),
    ({"birth_rate": (0.0, 1.0), "dynamics.operators[-2].parameters.birth_rate": (0.0, 1.0)}, ValueError,
     "the same place"),
    # one control sets a part of what another sets: a change of the whole would undo the part
    ({"birth_rate": (0.0, 1.0), "dynamics.operators[0]": [{"name": "birth_death"}]}, ValueError, "the same place"),
    ({"dynamics.operators[0].parameters": [{"birth_rate": 0.2}], "birth_rate": (0.0, 1.0)}, ValueError,
     "the same place"),
])
def test_invalid_controls_are_explained(controls, error, message):
    with pytest.raises(error, match=message):
        explore(_growth(), controls)


@pytest.mark.parametrize("arguments, error, message", [
    ({"view": "oxygen"}, ValueError, "not available"),
    ({"measure": "oxygen"}, ValueError, "unknown measure"),
    ({"measure": {"cells": 3}}, TypeError, "function of the LGCA object"),
    ({"steps_per_frame": 0}, ValueError, "positive integer"),
    ({"window": 1}, ValueError, "at least 2"),
])
def test_invalid_options_are_explained(arguments, error, message):
    with pytest.raises(error, match=message):
        explore(_growth(), **arguments)


def test_it_takes_a_model_spec():
    with pytest.raises(TypeError, match="ModelSpec"):
        explore(lgca.get_lgca(geometry="lin", dims=10))


@pytest.mark.slow
@pytest.mark.parametrize("geometry, family", [("cubic", family) for family in FAMILIES] + [("moore", {})])
def test_every_view_shows_its_values_in_3d_and_in_every_plane(geometry, family, close):
    spec = _spec(geometry, (6, 5, 4), fields={"signal": 0.5}, **family)
    explorer = explore(spec)
    close(explorer)
    for show in explorer._slice.options:
        explorer._slice.value = show
        for view in explorer._view.options:
            explorer._view.value = view
            explorer.advance(1)
            if show != "3D":
                _assert_shows(explorer, view, plane=(show[-1], explorer._position.value))
            elif view.startswith("density"):  # the nodes with cells, coloured by their number
                values = _expected(explorer.lgca, view)
                points = np.column_stack(explorer._panel.artist._offsets3d)
                np.testing.assert_array_equal(np.sort(points, axis=0), np.sort(np.argwhere(values > 0), axis=0))
                np.testing.assert_array_equal(np.sort(explorer._panel.artist.get_array()),
                                              np.sort(values[values > 0]))
            elif view == "signal":  # uniform: nothing is high
                assert explorer._panel.artist is None
    assert explorer.frame().startswith(PNG)
    assert explorer._status.value == ""


def test_a_plane_shows_the_values_of_its_nodes(close):
    explorer = explore(_chemotaxis("cubic", (6, 5, 4)), view="signal", slice=("y", 1))
    close(explorer)
    explorer.advance(2)
    assert explorer._panel.axes.get_title() == "$y = 1$"
    signal = explorer.lgca.signal[explorer.lgca.nonborder]
    np.testing.assert_allclose(explorer._panel.artist.get_array(), signal[:, 1, :].T)
    explorer._position.value = 3
    np.testing.assert_allclose(explorer._panel.artist.get_array(), signal[:, 3, :].T)

    explorer._view.value = "density"
    density = explorer.lgca.cell_density[explorer.lgca.nonborder]
    np.testing.assert_array_equal(explorer._panel.artist.get_array(), density[:, 3, :].T)


def test_a_plane_shows_the_flux_in_the_plane(close):
    explorer = explore(_spec("cubic", (4, 4, 4), density=0.0), view="flux", slice="x")
    close(explorer)
    nodes = np.zeros_like(explorer.lgca.nodes)
    inside = tuple(1 + np.array([2, 1, 3]))  # x = 2, y = 1, z = 3 with a border of one node
    nodes[inside + (0,)] = True  # +x: normal to the plane, no flux in it
    nodes[inside[:1] + (1, 1) + (2,)] = True  # +y at x = 2, y = 0, z = 0: flux in the plane
    explorer.lgca.nodes[...] = nodes
    explorer.lgca.update_dynamic_fields()
    explorer._redraw()

    assert explorer._position.value == 2 and explorer._position.description == "x"
    colours = explorer._panel.artist.get_facecolor().reshape(4, 4, 4)  # the plane's (y, z) nodes
    np.testing.assert_allclose(colours[1, 3], [0.5, 0.5, 0.5, 1])  # a cell, but no flux in the plane
    assert colours[0, 0, 3] == 1 and not np.allclose(colours[0, 0, :3], 0.5)  # coloured by its direction
    assert colours[2, 2, 3] == 0  # empty


def test_the_perspective_view_shows_the_nodes_with_cells_and_turns(close):
    explorer = explore(_spec("cubic", (6, 5, 4), volume_exclusion=False, capacity=8))
    close(explorer)
    explorer.advance(1)
    density = explorer.lgca.cell_density[explorer.lgca.nonborder]
    points = np.column_stack(explorer._panel.artist._offsets3d)
    np.testing.assert_array_equal(np.sort(points, axis=0), np.sort(np.argwhere(density > 0), axis=0))
    np.testing.assert_array_equal(np.sort(explorer._panel.artist.get_array()), np.sort(density[density > 0]))
    assert explorer._position.layout.display == "none" and explorer._turn.layout.display is None
    explorer._turn.value = 30
    assert explorer._panel.axes.azim == 30


def test_the_perspective_view_shows_where_a_field_is_high(close):
    explorer = explore(_chemotaxis("cubic", (6, 5, 4)), view="signal")
    close(explorer)
    assert explorer._panel.artist is None  # the field starts uniform
    assert "everywhere" in explorer._panel.axes.get_title()
    explorer.advance(3)
    signal = explorer.lgca.signal[explorer.lgca.nonborder]
    high = signal >= (signal.min() + signal.max()) / 2
    assert len(explorer._panel.artist.get_array()) == high.sum()


@pytest.mark.parametrize("option, message", [
    ("w", "must be 'x', 'y' or 'z'"),
    (("z", 1.5), "must be 'x', 'y' or 'z'"),
    (("z", 4), "outside the lattice"),
])
def test_invalid_planes_are_explained(option, message):
    with pytest.raises(ValueError, match=message):
        explore(_spec("cubic", (6, 5, 4)), slice=option)


def test_only_3d_lattices_have_planes(close):
    with pytest.raises(ValueError, match="cuts 3D lattices"):
        explore(_growth(), slice="z")
    explorer = explore(_growth())
    close(explorer)
    assert explorer._slice.layout.display == "none" and explorer._turn.layout.display == "none"


def test_measures_are_plotted_every_step(close):
    spec = _chemotaxis()
    explorer = explore(spec, measure=["population", "signal"])
    close(explorer)
    explorer.advance(3)
    signal = explorer.lgca.signal[explorer.lgca.nonborder]
    assert list(explorer._series) == ["population", "mean signal"]
    assert explorer._series["mean signal"][-1] == pytest.approx(signal.mean())
    assert len(explorer._series["population"]) == 4

    moving = explore(spec, measure={"moving": lambda lattice: lattice.nodes[lattice.nonborder][..., :4].sum()})
    close(moving)
    moving.advance(1)
    assert moving._series["moving"][-1] == moving.lgca.nodes[moving.lgca.nonborder][..., :4].sum()

    alone = explore(spec, measure=None)
    close(alone)
    assert alone._series_axes is None and alone.frame().startswith(PNG)


def test_the_colour_scale_grows_with_the_cells(close):
    explorer = explore(_growth(volume_exclusion=False, density=0.5), {"birth_rate": (0.0, 1.0)})
    close(explorer)
    explorer.set(birth_rate=1.0)
    top = explorer._panel.vmax
    explorer.advance(12)
    assert explorer._panel.vmax >= explorer.lgca.cell_density[explorer.lgca.nonborder].max() > top


@pytest.mark.parametrize("backend", ["agg", "tkagg"])
def test_the_figure_is_drawn_without_pyplot(backend, close):
    # a figure of pyplot is shown by the notebook, and closing it early broke windowed backends such as TkAgg
    import matplotlib.pyplot as plt

    before = matplotlib.get_backend()
    try:
        plt.switch_backend(backend)
    except ImportError:  # no display, e.g. on a server
        pytest.skip(f"the {backend} backend needs a display")
    try:
        for spec in (_growth(), _spec("lin", 20), _spec("cubic", (4, 4, 4))):
            explorer = explore(spec, view="flux")
            close(explorer)
            explorer.advance(2)
            explorer._view.value = "density"
            assert explorer.frame().startswith(PNG)
            assert explorer._status.value == ""
            assert plt.get_fignums() == []
    finally:
        plt.switch_backend(before)


def test_the_figure_works_where_pyplot_takes_only_its_own_figures(monkeypatch, close):
    # the plots of 2D lattices make their axes current: for a figure without a manager, matplotlib < 3.11 (the
    # minimum is 3.9) refuses, and 3.11 opens a window of the backend, with TkAgg a crash in the playing thread
    import matplotlib.pyplot as plt
    from matplotlib.figure import Figure

    figure = plt.figure

    def older_figure(num=None, *args, **kwargs):
        if isinstance(num, Figure) and num.canvas.manager is None:
            raise ValueError("The passed figure is not managed by pyplot")
        return figure(num, *args, **kwargs)

    monkeypatch.setattr(plt, "figure", older_figure)
    for spec in (_growth(), _spec("hex", (6, 6)), _spec("cubic", (4, 4, 4))):
        explorer = explore(spec, view="flux", slice="z" if len(spec.space.dims) == 3 else None)
        close(explorer)
        explorer.advance(1)
        explorer._view.value = "density"
        assert explorer.frame().startswith(PNG)
        assert explorer._status.value == ""
        assert plt.get_fignums() == []


def test_a_kymograph_keeps_every_view_when_switching(close):
    explorer = explore(_chemotaxis("lin", 40), window=10)
    close(explorer)
    explorer.advance(4)
    explorer._view.value = "signal"
    explorer.advance(8)
    history = explorer._histories["density"]
    np.testing.assert_array_equal(history[-1], explorer.lgca.cell_density[explorer.lgca.nonborder])
    assert not np.isnan(history).any()  # 13 steps fill the window of 10
    np.testing.assert_allclose(explorer._histories["signal"][-1],
                               explorer.lgca.signal[explorer.lgca.nonborder])


def _wait(condition, timeout=10.0):
    end = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > end:
            raise TimeoutError
        time.sleep(0.01)


@pytest.mark.needs_threads
def test_play_runs_frames_until_paused_and_one_model_runs_at_a_time(close):
    first, second = explore(_growth(), interval=0.0), explore(_growth(), interval=0.0)
    close(first)
    close(second)
    first.play()
    _wait(lambda: first.step >= 3)
    second.play()
    assert not first._play.value
    first._thread.join()
    stopped = first.step
    _wait(lambda: second.step >= 3)
    second.pause()
    second._thread.join()
    assert first.step == stopped and second._play.description == "Play"


@pytest.mark.needs_threads
def test_a_failing_step_pauses_and_is_shown(close):
    explorer = explore(_growth(), interval=0.0)
    close(explorer)

    def fail(**timing):
        raise RuntimeError("the model broke")

    explorer.model.step = fail
    explorer.play()
    _wait(lambda: not explorer._play.value)
    assert "the model broke" in explorer._status.value


# asyncio.run cannot run on Pyodide's loop, which is the browser's; tests/pyodide/run_tests.mjs plays there
_NATIVE_LOOP = pytest.mark.skipif(sys.platform == "emscripten", reason="Pyodide's event loop is the browser's")


async def _until(condition):
    while not condition():
        await asyncio.sleep(0)


@_NATIVE_LOOP
def test_without_threads_play_runs_as_a_task_of_the_event_loop(close, monkeypatch):
    # Pyodide (JupyterLite) starts no threads: play runs on the event loop of the kernel
    monkeypatch.setattr(lgca.explorer, "_THREADS", False)
    first, second = explore(_growth(), interval=0.0), explore(_growth(), interval=0.0)
    close(first)
    close(second)

    async def session():
        first.play()
        assert isinstance(first._thread, asyncio.Task)
        await asyncio.wait_for(_until(lambda: first.step >= 3), 10)
        second.play()
        assert not first._play.value
        await asyncio.wait_for(_until(first._thread.done), 10)
        stopped = first.step
        await asyncio.wait_for(_until(lambda: second.step >= 3), 10)
        second.pause()
        await asyncio.wait_for(_until(second._thread.done), 10)
        return stopped

    stopped = asyncio.run(session())
    assert first.step == stopped and second._play.description == "Play"


@_NATIVE_LOOP
def test_without_threads_a_failing_step_pauses_and_is_shown(close, monkeypatch):
    monkeypatch.setattr(lgca.explorer, "_THREADS", False)
    explorer = explore(_growth(), interval=0.0)
    close(explorer)

    def fail(**timing):
        raise RuntimeError("the model broke")

    explorer.model.step = fail

    async def session():
        explorer.play()
        await asyncio.wait_for(_until(explorer._thread.done), 10)

    asyncio.run(session())
    assert not explorer._play.value and "the model broke" in explorer._status.value


def test_the_current_spec_runs_on_its_own(close):
    explorer = explore(_growth(), {"birth_rate": (0.0, 1.0)})
    close(explorer)
    explorer.set(birth_rate=0.7)
    result = run_model(explorer.spec, showprogress=False)
    assert result.spec.dynamics.operators[0]["parameters"]["birth_rate"] == 0.7


@pytest.mark.parametrize("geometry, dims, volume_exclusion", [("hex", (12, 10), False), ("square", (10, 10), True),
                                                              ("lin", 30, False)])
def test_identity_based_models_show_the_mean_trait_per_node(geometry, dims, volume_exclusion, close):
    operators = [{"name": "go_or_grow_kappa", "parameters": {"kappa": 2.0}}]
    spec = _spec(geometry, dims, operators=operators, identity_based=True, volume_exclusion=volume_exclusion,
                 restchannels=1, **({} if volume_exclusion else {"capacity": 8}))
    explorer = explore(spec, view="mean kappa", measure=["population", "kappa"])
    close(explorer)
    assert "mean kappa" in explorer._view.options
    explorer.advance(3)
    assert explorer.frame().startswith(PNG)
    from lgca.lattice_state import LatticeState
    from lgca.plot_data import mean_trait

    cells = LatticeState(explorer.lgca).cells
    assert explorer._series["mean kappa"][-1] == pytest.approx(np.mean(cells["kappa"]))
    means = mean_trait(explorer.lgca, "kappa")
    occupied = explorer.lgca.cell_density[explorer.lgca.nonborder] > 0
    assert np.isnan(means[~occupied]).all() and np.isfinite(means[occupied]).all()
    first = tuple(np.argwhere(occupied)[0])
    here = np.all(np.stack(cells.node, -1) == np.array(first), axis=-1)
    assert means[first] == pytest.approx(np.mean(cells["kappa"][here]))


def test_an_unknown_trait_measure_is_explained():
    spec = _spec(operators=[{"name": "random_walk"}], identity_based=True)
    with pytest.raises(KeyError, match="no trait 'speed'"):
        explore(spec, measure="speed")
