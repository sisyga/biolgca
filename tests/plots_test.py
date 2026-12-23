"""Every plot and animation runs with its defaults, and the explorer shows and runs the model it was given."""

import warnings

import matplotlib
import numpy as np
import pytest
from matplotlib import pyplot as plt
from matplotlib.animation import Animation

from lgca import get_lgca
from lgca.explorer import explore
from lgca.model import ModelSpec, SpaceSpec, StateSpec, TimeSpec, run_model
from lgca.pipeline import (
    InteractionPipelineSpec,
)
from lgca.simulation import _total_population

# ------------------------------------------------------------------------------------------ plots and animations

MODELS = {
    "classical": dict(ve=True, ib=False, interaction="alignment", restchannels=1),
    "identity": dict(ve=True, ib=True, interaction="birth", restchannels=1),
    "nove": dict(ve=False, ib=False, interaction="dd_alignment", restchannels=0),
    "nove_identity": dict(ve=False, ib=True, interaction="go_or_grow", restchannels=1),
    "multispecies": dict(ve=True, n_species=2, interaction="random_walk", restchannels=1),
    "multispecies_nove": dict(ve=False, n_species=2, interaction="birth", restchannels=1),
}
GEOMETRIES = {"lin": 12, "square": 6, "hex": (6, 6)}
NEEDS_ARGUMENTS = {"plot_scalarfield", "animate_scalarfield", "plot_vectorfield"}


def _recorded(family, geometry, steps=4, seed=2):
    lgca = get_lgca(geometry=geometry, dims=GEOMETRIES[geometry], density=0.5, seed=seed,
                    **MODELS[family])
    lgca.timeevo(timesteps=steps, record=True, showprogress=False)
    return lgca


@pytest.mark.parametrize("geometry", GEOMETRIES)
@pytest.mark.parametrize("family", MODELS)
def test_every_plot_and_animation_runs_with_default_arguments(family, geometry):
    lgca = _recorded(family, geometry)
    names = sorted(name for name in dir(lgca)
                   if name.startswith(("plot", "animate", "live_animate")) and name not in NEEDS_ARGUMENTS)
    for name in names:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Live .* not available")
            result = getattr(lgca, name)()
        if isinstance(result, Animation):
            for frame in range(2):  # run the frame update, which is otherwise only executed when rendering
                result._func(frame)
        plt.close("all")


@pytest.mark.parametrize("family", ["classical", "multispecies_nove"])
def test_every_frame_of_animate_flux_is_plot_flux_of_the_recorded_state(family):
    lgca = _recorded(family, "hex", steps=3)
    animation = lgca.animate_flux()
    for n in range(4):
        frame = np.array(animation._func(n)[0].get_facecolor())
        np.testing.assert_allclose(frame, lgca.plot_flux(nodes=lgca.nodes_t[n])[1].get_facecolor())


# -------------------------------------------------------------------------------------------------- the explorer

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


@pytest.fixture
def close():
    explorers = []
    yield explorers.append
    for explorer in explorers:
        explorer.close()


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


@pytest.mark.parametrize("geometry, dims, family", [
    ("lin", 30, {"volume_exclusion": False}), ("lin", 30, {"n_species": 2}), ("square", (12, 10), {}),
    ("square", (12, 10), {"identity_based": True}), ("hex", (12, 10), {"n_species": 2}),
    ("hex", (12, 10), {"identity_based": True, "volume_exclusion": False})])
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
