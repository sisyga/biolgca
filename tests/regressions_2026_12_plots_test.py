"""Regressions of the 2D and 1D plots, their animations and the explorer (bug hunt of December 2026)."""

import inspect
import re
import warnings

import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib", reason="requires matplotlib for plotting tests")
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from lgca import get_lgca

FAMILIES = {
    "classical": {"interaction": "alignment", "restchannels": 1},
    "identity": {"ib": True, "interaction": "birth", "restchannels": 1},
    "species": {"n_species": 2, "interaction": "random_walk", "restchannels": 1},
    "nove": {"ve": False, "interaction": "dd_alignment", "restchannels": 0},
    "nove-identity": {"ve": False, "ib": True, "interaction": "go_or_grow", "restchannels": 1},
    "nove-species": {"ve": False, "n_species": 3, "interaction": "birth", "restchannels": 1},
}
PLANAR = ["square", "hex"]


def _frame(animation, n):
    """Draw frame ``n`` of an animation; no warning that it was never rendered."""
    animation._draw_was_started = True
    return animation._func(n)


def _colours(artist):
    """One colour per node, transparent ones without their invisible RGB."""
    if hasattr(artist, "get_facecolors"):
        colours = artist.get_facecolors().copy()
    else:  # an image, drawn (y, x)
        colours = np.moveaxis(artist.to_rgba(artist.get_array()), 0, 1).reshape(-1, 4).copy()
    colours[colours[:, 3] == 0] = 0
    return colours


# ------------------------------------------------------------------ flux


@pytest.mark.parametrize("geometry", PLANAR)
@pytest.mark.parametrize("family", FAMILIES)
def test_every_frame_of_animate_flux_is_plot_flux_of_the_recorded_state(geometry, family):
    lgca = get_lgca(geometry=geometry, dims=(6, 6), density=0.6, seed=3, **FAMILIES[family])
    lgca.timeevo(3, record=True, showprogress=False)

    animation = lgca.animate_flux()

    for n in range(4):
        artist = _frame(animation, n)[0]
        static = lgca.plot_flux(nodes=lgca.nodes_t[n])[1]
        np.testing.assert_allclose(_colours(artist), _colours(static))


@pytest.mark.parametrize("geometry", PLANAR)
def test_animate_flux_paints_cells_without_net_flux_grey(geometry):
    lgca = get_lgca(geometry=geometry, dims=(4, 4), density=0, ve=False, interaction="random_walk", restchannels=1)
    nodes_t = np.zeros((2, 4, 4, lgca.K), dtype=int)
    nodes_t[:, 1, 2, -1] = 3  # resting cells only

    artist = _frame(lgca.animate_flux(nodes_t=nodes_t), 1)[0]

    expected = np.zeros((4, 4, 4))
    expected[1, 2] = [0.5, 0.5, 0.5, 1.0]
    np.testing.assert_allclose(_colours(artist), expected.reshape(-1, 4))


# ------------------------------------------------------------------ numbers of cells and their colours


def _read_off(colour, colorbar):
    """The number of cells that the colour bar shows for ``colour``, by its own tick labels."""
    mappable, axis = colorbar.mappable, colorbar.ax.yaxis
    values = np.linspace(mappable.norm.vmin, mappable.norm.vmax, 20001)[:-1]
    matching = values[np.all(np.isclose(mappable.to_rgba(values), colour), axis=1)]
    assert matching.size, "the colour is not on the colour bar"
    numbers = [float(label.get_text()) for label in axis.get_ticklabels()]
    return np.interp(matching.mean(), axis.get_ticklocs(), numbers)


def _nove(geometry, resting, n_species=1, restchannels=1, **kwargs):
    """A model without volume exclusion with ``resting`` cells at the first nodes."""
    lgca = get_lgca(geometry=geometry, dims=(4, 4), density=0, ve=False, interaction="random_walk",
                    restchannels=restchannels, n_species=n_species, **kwargs)
    density = np.zeros(16, dtype=int)
    density[:len(resting)] = resting
    nodes = np.zeros(lgca.nodes[lgca.nonborder].shape, dtype=int)
    nodes[..., -1] = density.reshape((4, 4) + (1,) * (n_species > 1))
    lgca.nodes[lgca.nonborder] = nodes
    lgca.nodes_t = nodes[None]
    lgca.nodes_steps = np.array([0])
    return lgca


@pytest.mark.parametrize("top", [2, 200, 256, 257, 300, 1000, 12345])
def test_the_scale_of_cell_numbers_covers_one_to_its_top(top):
    from lgca.plots import count_norm

    numbers = np.arange(top + 3)
    bins = np.asarray(count_norm(top, 256)(numbers))

    assert bins[0] < 0  # empty nodes are below the scale: transparent
    assert bins[1] == 0
    assert bins[top] == 255
    assert (np.diff(bins) >= 0).all()
    if top <= 256:
        assert np.unique(bins[1:top + 1]).size == top
    else:  # equal bins
        assert np.abs(bins[1:top + 1] - (numbers[1:top + 1] - 1) * 256 / top).max() <= 1


@pytest.mark.parametrize("draw", ["plot_density", "animate_density", "plot_config", "animate_config"])
@pytest.mark.parametrize("top", [200, 256, 300, 1000])
@pytest.mark.parametrize("geometry", PLANAR)
def test_colours_match_the_colour_bar_for_many_cells(geometry, top, draw):
    """Above 256 cells the nodes were coloured in units of the bar's bins."""
    cells = [top // 10, top // 2, top * 3 // 4, top]
    lgca = _nove(geometry, cells)

    if draw == "plot_density":
        mappable = lgca.plot_density()[2]
        artist = plt.gcf().axes[0].collections[0]
    elif draw == "plot_config":
        _, _, artist, mappable = lgca.plot_config()
    elif draw == "animate_density":
        artist = _frame(lgca.animate_density(density_t=lgca.nodes_t.sum(-1)), 0)[0]
    else:
        artist = _frame(lgca.animate_config(), 0)[1]
    if draw.startswith("animate"):
        colorbar = _colorbar(artist)
    else:
        colorbar = mappable.colorbar

    read = [_read_off(colour, colorbar) for colour in artist.get_facecolors()[:4]]

    np.testing.assert_allclose(read, cells, atol=1 + top / 256)
    labels = [int(label.get_text()) for label in colorbar.ax.get_yticklabels()]
    assert labels[-1] == top and len(labels) <= 32


def _all_axes(figure):
    return [axes for parent in figure.axes for axes in (parent, *parent.child_axes)]


@pytest.mark.parametrize("geometry", PLANAR)
@pytest.mark.parametrize("vmax", [None, 300, 40.0])
def test_volume_exclusion_draws_scales_above_256(geometry, vmax):
    """More channels, or a larger ``vmax``, than the colour map has colours stopped with a ValueError."""
    lgca = get_lgca(geometry=geometry, dims=(3, 3), density=0.5, seed=1, restchannels=300, interaction="only_propagation")
    top = lgca.K if vmax is None else int(vmax)

    _, _, mappable = lgca.plot_density(vmax=vmax)

    assert mappable.norm.vmax == top + 1
    labels = [int(label.get_text()) for label in mappable.colorbar.ax.get_yticklabels()]
    assert labels[-1] == top and len(labels) <= 32


@pytest.mark.parametrize("geometry", PLANAR)
@pytest.mark.parametrize("n_species", [1, 2])
@pytest.mark.parametrize("cells", [1, 3])
def test_empty_nodes_are_clear_in_an_occupancy_map(geometry, n_species, cells):
    lgca = get_lgca(geometry=geometry, dims=(4, 4), density=0, n_species=n_species, interaction="only_propagation")
    density = np.zeros((4, 4), dtype=int)
    density[1, 2] = cells

    fig, artist, mappable = lgca.plot_density(density, vmax=1)
    fig.canvas.draw()

    alpha = _colours(artist)[:, 3].reshape(4, 4)
    np.testing.assert_array_equal(alpha, density > 0)
    assert mappable.colorbar.extend == ("both" if cells > 1 else "min")
    np.testing.assert_allclose(_colours(artist)[6], plt.get_cmap("viridis")(1.0))
    assert [label.get_text() for label in mappable.colorbar.ax.get_yticklabels()] == ["1"]


@pytest.mark.parametrize("geometry", PLANAR)
def test_the_scale_of_plot_config_covers_the_resting_cells(geometry):
    """It ended at the largest single channel, while the circles show the sum over the rest channels."""
    lgca = _nove(geometry, [], restchannels=3)
    nodes = np.zeros((2, 4, 4, lgca.K), dtype=int)
    nodes[0, 0, :3, -3:] = np.arange(1, 4)[:, None]  # 3, 6 and 9 resting cells
    nodes[1, 1, 1, -3:] = 5
    nodes[:, 3, 3, 0] = 4

    _, _, circles, mappable = lgca.plot_config(nodes[0])
    assert mappable.norm.vmax == 9 + 1
    assert mappable.colorbar.extend == "min"
    assert len(np.unique(circles.get_facecolors()[:3], axis=0)) == 3

    animation = lgca.animate_config(nodes)
    circles = _frame(animation, 0)[1]
    colours = [circles.get_facecolors()[2], _frame(animation, 1)[1].get_facecolors()[5]]
    np.testing.assert_allclose(colours, plt.get_cmap("viridis")([8 * 255 // 14, 255]))

    assert lgca.plot_config(nodes[0], vmax=5)[3].colorbar.extend == "both"
    lgca.animate_config(nodes, vmax=20)._draw_was_started = True


@pytest.mark.parametrize("geometry", PLANAR)
@pytest.mark.parametrize("n_species", [1, 2])
def test_the_scale_of_plot_flow_covers_the_cells(geometry, n_species):
    """It ended at the number of channels, also without volume exclusion and for several species."""
    lgca = _nove(geometry, [40], n_species=n_species)
    top = 40 * n_species
    few = np.zeros_like(lgca.nodes_t)

    _, arrows = lgca.plot_flow(cbar=True)
    colorbar = _colorbar(arrows)
    assert colorbar.norm.vmax == top + 1 and colorbar.extend == "min"
    assert _read_off(arrows.to_rgba(top), colorbar) == pytest.approx(top, abs=0.01)

    assert _colorbar(lgca.plot_flow(few[0], cbar=True)[1]).norm.vmax == lgca.K * n_species + 1
    assert _colorbar(lgca.plot_flow(cbar=True, vmax=7)[1]).extend == "both"
    animation = lgca.animate_flow(np.concatenate((few, lgca.nodes_t)), cbar=True)  # a later frame has more
    assert _colorbar(_frame(animation, 0)[0]).norm.vmax == top + 1
    live = lgca.live_animate_flow(cbar=True)  # the largest number of cells is not known
    assert _colorbar(_frame(live, 0)[0]).extend == "both"


@pytest.mark.parametrize("vmax", [None, 300])
def test_plot_flow_with_volume_exclusion_scales_with_the_channels(vmax):
    lgca = get_lgca(geometry="hex", dims=(4, 4), density=0.5, seed=1, n_species=2, restchannels=1,
                    interaction="random_walk")

    _, arrows = lgca.plot_flow(cbar=True, vmax=vmax)

    assert _colorbar(arrows).norm.vmax == (vmax or 2 * lgca.K) + 1
    assert _colorbar(_frame(lgca.live_animate_flow(cbar=True), 0)[0]).extend == "min"


def _colorbar(artist):
    return _all_axes(artist.figure)[-1]._colorbar


# ------------------------------------------------------------------ fields with hidden nodes


HIDDEN = np.zeros((4, 5), dtype=bool)
HIDDEN[0, :2] = HIDDEN[3, 4] = True


def _hide(field, how):
    """The field with the nodes of HIDDEN hidden in one of the supported ways, and the ``mask`` argument."""
    if how == "mask":
        return np.where(HIDDEN, 1000.0, field), HIDDEN
    if how == "masked array":
        return np.ma.array(np.where(HIDDEN, 1000.0, field), mask=np.broadcast_to(HIDDEN, field.shape)), None
    values = np.where(HIDDEN, np.nan if how in ("nan", "nan and mask") else np.inf, field)
    return values, HIDDEN if how == "nan and mask" else None


@pytest.mark.parametrize("how", ["nan", "inf", "nan and mask", "mask", "masked array"])
@pytest.mark.parametrize("geometry", PLANAR)
def test_hidden_nodes_of_a_field_are_clear_and_do_not_set_the_scale(geometry, how):
    """On hexagonal lattices one NaN painted all nodes black; animations showed the masked nodes."""
    lgca = get_lgca(geometry=geometry, dims=(4, 5), density=0, interaction="only_propagation")
    field_t = np.arange(40, dtype=float).reshape(2, 4, 5)
    norm = plt.Normalize(*field_t[:, ~HIDDEN][[0, -1], [0, -1]])
    values, mask = _hide(field_t, how)

    _, artist, mappable = lgca.plot_scalarfield(values[0], mask=mask)
    np.testing.assert_array_equal(_colours(artist)[:, 3], ~HIDDEN.ravel())
    assert mappable.get_clim() == (field_t[0][~HIDDEN].min(), field_t[0][~HIDDEN].max())
    assert len(np.unique(_colours(artist), axis=0)) == 18  # all other nodes differ

    animation = lgca.animate_scalarfield(values, mask=mask)
    for n in range(2):
        artist = _frame(animation, n)[0]
        artist.figure.canvas.draw()
        expected = plt.get_cmap("cividis")(norm(field_t[n].ravel()))
        expected[HIDDEN.ravel()] = 0
        np.testing.assert_allclose(_colours(artist), expected)


@pytest.mark.parametrize("geometry", PLANAR)
def test_a_field_can_be_hidden_in_some_frames_or_everywhere(geometry):
    lgca = get_lgca(geometry=geometry, dims=(4, 5), density=0, interaction="only_propagation")
    field_t = np.arange(40, dtype=float).reshape(2, 4, 5)

    animation = lgca.animate_scalarfield(field_t, mask=np.stack([HIDDEN, ~HIDDEN]))
    for n, hidden in enumerate([HIDDEN, ~HIDDEN]):
        np.testing.assert_array_equal(_colours(_frame(animation, n)[0])[:, 3], ~hidden.ravel())

    lgca.plot_scalarfield(np.full((4, 5), np.nan))[0].canvas.draw()
    artist = _frame(lgca.animate_scalarfield(field_t, mask=True), 1)[0]
    artist.figure.canvas.draw()
    assert not _colours(artist).any()


@pytest.mark.parametrize("geometry", PLANAR)
def test_the_mean_of_a_species_property_is_drawn_with_empty_nodes(geometry):
    from lgca.plot_data import mean_species_property

    lgca = get_lgca(geometry=geometry, dims=(6, 6), density=0.1, n_species=2, seed=2, interaction="only_propagation")
    cells = lgca.cell_density[lgca.nonborder].ravel() > 0

    _, artist, mappable = lgca.plot_scalarfield(mean_species_property(lgca, [1.0, 3.0]))

    assert 0 < cells.sum() < 36
    np.testing.assert_array_equal(_colours(artist)[:, 3], cells)
    assert mappable.get_clim() == (1.0, 3.0)


def test_masked_entries_of_a_1d_field_are_not_drawn():
    lgca = get_lgca(geometry="1d", dims=5, density=0, interaction="only_propagation")
    field = np.ma.masked_greater(np.array([[1.0, 2.0, 999.0, 4.0, 5.0]] * 3), 100)

    kymograph = lgca.plot_scalarfield(field)
    assert kymograph.get_clim() == (1.0, 5.0)
    np.testing.assert_array_equal(np.ma.getmaskarray(kymograph.get_array()), field.mask)

    line = lgca.plot_scalarfield(field[0])
    np.testing.assert_array_equal(np.isfinite(np.ma.filled(line.get_ydata(orig=False), np.nan)), ~field.mask[0])


# ------------------------------------------------------------------ animations of a running model and of one species


@pytest.mark.parametrize("geometry", PLANAR)
@pytest.mark.parametrize("kind, restchannels", [("density", 1), ("flux", 1), ("flow", 1), ("config", 1), ("config", 0)])
def test_live_animations_start_at_the_initial_state_and_label_the_step_shown(geometry, kind, restchannels):
    """They made a step in every call, also in the two of Matplotlib for frame 0."""
    lgca = get_lgca(geometry=geometry, dims=(5, 6), density=0.5, seed=1, restchannels=restchannels,
                    interaction="random_walk")
    steps = []
    timestep = lgca.timestep
    lgca.timestep = lambda: (steps.append(1), timestep())

    animation = getattr(lgca, f"live_animate_{kind}")()
    title = plt.gca().title

    animation._fig.canvas.draw()  # draws frame 0
    assert (len(steps), title.get_text()) == (0, "Time $k =$0")
    for n in range(3):  # the timer starts at frame 0 again
        animation._step()
        assert (len(steps), title.get_text()) == (n, f"Time $k =${n}")


@pytest.mark.parametrize("geometry", PLANAR)
@pytest.mark.parametrize("species", [None, 1])
def test_live_density_shows_the_chosen_species_in_every_frame(geometry, species):
    lgca = get_lgca(geometry=geometry, dims=(5, 6), density=0.5, seed=1, n_species=2, interaction="random_walk")

    animation = lgca.live_animate_density(species=species)

    for n in range(3):
        artist = _frame(animation, n)[0]
        density = lgca.species_density[lgca.nonborder]
        density = density.sum(-1) if species is None else density[..., species]
        static = lgca.plot_density(density, vmax=lgca.K * (2 if species is None else 1))[1]
        np.testing.assert_allclose(_colours(artist), _colours(static))


@pytest.mark.parametrize("geometry", PLANAR)
@pytest.mark.parametrize("options, top", [({}, 1), ({"vmax": None}, 1), ({"vmax": 2}, None)])
def test_the_animation_of_one_species_has_the_scale_of_its_plot(geometry, options, top):
    lgca = get_lgca(geometry=geometry, dims=(5, 6), density=0.5, seed=1, n_species=3, interaction="random_walk")
    lgca.timeevo(1, record=True, showprogress=False)
    top = 2 if top is None else lgca.K

    animated = _frame(lgca.animate_density(species=1, **options), 1)[0]
    static = lgca.plot_density(species=1, **options)[1]

    np.testing.assert_allclose(_colours(animated), _colours(static))
    assert _colorbar(animated).norm.vmax == top + 1
    assert _colorbar(_frame(lgca.animate_density(), 0)[0]).norm.vmax == 3 * lgca.K + 1


@pytest.mark.parametrize("geometry", ["cubic", "moore"])
def test_the_3d_scale_of_one_species_is_its_own_capacity(geometry):
    lgca = get_lgca(geometry=geometry, dims=(3, 3, 3), density=0, n_species=2, interaction="only_propagation")

    assert lgca._density_capacity() == 2 * lgca.K
    assert lgca._density_capacity(species=1) == lgca.K
    assert lgca._density_capacity(slice(0, 2), species=0) == 2


# ------------------------------------------------------------------ 1D density without volume exclusion


@pytest.fixture
def recorded_1d():
    def run(n_species=1):
        lgca = get_lgca(geometry="1d", dims=12, density=2, ve=False, n_species=n_species, seed=1, restchannels=1,
                        interaction="random_walk")
        lgca.timeevo(8, showprogress=False)
        return lgca
    return run


@pytest.mark.parametrize("species", [None, 1])
def test_a_given_1d_history_is_reduced_like_the_recorded_one(recorded_1d, species):
    lgca = recorded_1d(n_species=2)

    given = lgca.plot_density(lgca.dens_t, species=species)

    np.testing.assert_array_equal(given.get_array(), lgca.plot_density(species=species).get_array())
    np.testing.assert_array_equal(given.get_array(),
                                  lgca.dens_t.sum(-1) if species is None else lgca.dens_t[..., species])
    with pytest.raises(ValueError, match="species"):  # there is no species axis left
        lgca.plot_density(lgca.dens_t.sum(-1), species=1)


def test_a_given_1d_history_of_one_species_and_a_cut_one_are_drawn(recorded_1d):
    lgca = recorded_1d()

    np.testing.assert_array_equal(lgca.plot_density(lgca.dens_t).get_array(), lgca.dens_t)
    cut = lgca.plot_density(lgca.dens_t[:, 4:], offset_x=4)
    assert cut.get_extent()[:2] == [3.5, 11.5]
    for data in (None, lgca.dens_t):
        with pytest.raises(ValueError, match="species"):
            lgca.plot_density(data, species=1)


def test_1d_density_without_volume_exclusion_takes_the_arguments_of_the_others(recorded_1d):
    lgca = recorded_1d()
    top = int(lgca.dens_t.max())

    assert lgca.plot_density().get_clim() == (0, top)
    assert lgca.plot_density(vmax=3).get_clim() == lgca.plot_density(absolute_max=3).get_clim() == (0, 3)
    assert lgca.plot_density(vmax=None).get_clim() == (0, lgca.K)
    assert lgca.plot_density(relative_max=0.5).get_clim() == (0, int(0.5 * top))
    assert lgca.plot_density(tight_layout=False, colorbarwidth=0.5).figure.get_layout_engine() is None
    with pytest.raises(TypeError, match="vmaxx"):
        lgca.plot_density(vmaxx=3)


@pytest.mark.parametrize("offsets", [{"offset_x": 5}, {"offset_t": 3}, {"offset_x": 2, "offset_t": 4}])
def test_numpy_integers_cut_a_1d_history_like_python_ones(recorded_1d, offsets):
    lgca = recorded_1d()

    image = lgca.plot_density(**{name: np.int64(value) for name, value in offsets.items()})

    expected = lgca.plot_density(**offsets)
    np.testing.assert_array_equal(image.get_array(), expected.get_array())
    np.testing.assert_array_equal(image.get_array(),
                                  lgca.dens_t[offsets.get("offset_t", 0):, offsets.get("offset_x", 0):])
    assert image.get_extent() == expected.get_extent()
    with pytest.raises(TypeError):
        lgca.plot_density(offset_x=1.5)


# ------------------------------------------------------------------ figures, panels and colour bars


DRAW = {
    "1d": ["plot_density", "plot_flux"],
    "square": ["plot_density", "plot_flux", "plot_flow", "plot_config", "animate_density"],
    "hex": ["plot_density", "plot_flux", "plot_flow", "plot_config", "animate_density"],
}


def _recorded(geometry, ve=True):
    lgca = get_lgca(geometry=geometry, dims=8 if geometry == "1d" else (8, 4), density=0.5, seed=1, ve=ve,
                    interaction="random_walk")
    lgca.timeevo(2, record=True, showprogress=False)
    return lgca


@pytest.mark.parametrize("ve", [True, False])
@pytest.mark.parametrize("geometry, method", [(geometry, method) for geometry in DRAW for method in DRAW[geometry]])
def test_an_empty_figure_keeps_its_size_unless_the_plot_gives_one(geometry, method, ve):
    lgca = _recorded(geometry, ve)

    def size(**kwargs):
        artist = getattr(lgca, method)(**kwargs)
        if method.startswith("animate"):
            artist._draw_was_started = True
        width, height = plt.gcf().get_size_inches()
        plt.close("all")
        return width, height

    default = size()
    assert default[0] == 8  # the plot chooses the size of a figure that it makes
    plt.figure(figsize=(3, 2.5))
    assert size() == (3, 2.5)
    plt.figure(figsize=(3, 2.5))
    assert size(figsize=(5, 4)) == (5, 4)
    if method not in ("animate_density",):
        assert size(figindex=7) == default
        plt.figure(num=7, figsize=(3, 2.5))
        plt.figure()
        assert size(figindex=7) == (3, 2.5)


@pytest.mark.parametrize("geometry", ["1d", "square", "hex"])
def test_scalar_fields_keep_the_size_of_an_empty_figure(geometry):
    lgca = _recorded(geometry)
    field = np.arange(float(np.prod(lgca.dims))).reshape(lgca.dims)
    for data in (field, field[None]) if geometry == "1d" else (field,):
        plt.figure(figsize=(3, 2.5))
        lgca.plot_scalarfield(data)
        assert tuple(plt.gcf().get_size_inches()) == (3, 2.5)
        plt.close("all")


@pytest.mark.parametrize("ve", [True, False])
@pytest.mark.parametrize("geometry, method", [(geometry, method) for geometry in DRAW for method in DRAW[geometry]])
def test_plots_with_colour_bars_fit_into_subfigures(geometry, method, ve):
    lgca = _recorded(geometry, ve)
    figure = plt.figure(figsize=(8, 4), layout="constrained")
    axes = figure.subfigures(1, 2)[1].subplots()

    result = getattr(lgca, method)(ax=axes)
    figure.canvas.draw()

    if method.startswith("animate"):
        assert result._fig is figure
        assert figure.get_layout_engine() is None or type(figure.get_layout_engine()).__name__ == "PlaceHolderLayoutEngine"
        assert result.to_jshtml(fps=5)


@pytest.mark.parametrize("subfigure", [False, True])
@pytest.mark.parametrize("aspect", ["auto", "equal"])
def test_a_colour_bar_in_a_constrained_figure_keeps_its_width(aspect, subfigure):
    """Its width in inches holds for the axes as drawn: with an equal aspect they are narrower than their slot."""
    from lgca.plots import colorbar_axes

    figure = plt.figure(figsize=(9, 4), layout="constrained")
    axes = (figure.subfigures(1, 2)[1] if subfigure else figure).subplots()
    axes.set_aspect(aspect)

    cax = colorbar_axes(axes, size=0.3, pad=0.1)

    figure.set_layout_engine("none")  # the layout is made for the first draw, from this width
    figure.canvas.draw()
    left, right = axes.get_window_extent(), cax.get_window_extent()
    np.testing.assert_allclose([right.width / figure.dpi, (right.x0 - left.x1) / figure.dpi], [0.3, 0.1])


def test_colorbar_index_without_axes_takes_space_from_the_current_ones():
    from lgca.plots import colorbar_index

    figure, axes = plt.subplots()

    colorbar = colorbar_index(4, "viridis")

    assert figure.axes == [axes, colorbar.ax]
    np.testing.assert_array_equal(colorbar.get_ticks(), [0, 1, 2, 3])


@pytest.mark.parametrize("geometry, ve", [("1d", False), ("square", True), ("hex", True)])
def test_the_docstring_of_plot_density_describes_its_arguments(geometry, ve):
    method = get_lgca(geometry=geometry, dims=4, ve=ve, density=0, interaction="only_propagation").plot_density
    text = inspect.getdoc(method).split("Returns\n---")[0].split("Parameters\n----------\n")[1]

    documented = {name for line in re.findall(r"^(\w[\w, ]*) : ", text, re.MULTILINE) for name in line.split(", ")}

    assert documented == set(inspect.signature(method).parameters) - {"kwargs"}


# ------------------------------------------------------------------ explorer


def _spec(geometry="square", dims=(4, 4), operators=(), seed=1, dynamics=None, **state):
    from lgca.model import ModelSpec, SpaceSpec, StateSpec, TimeSpec
    from lgca.pipeline import InteractionPipelineSpec

    return ModelSpec(space=SpaceSpec(geometry=geometry, dims=dims), state=StateSpec(**{"restchannels": 1, **state}),
                     time=TimeSpec(steps=5, seed=seed),
                     dynamics=InteractionPipelineSpec(operators=list(operators), **(dynamics or {})))


@pytest.mark.parametrize("geometry, dims, options", [
    ("square", (4, 4), {}),
    ("cubic", (3, 3, 3), {}),
    ("cubic", (3, 3, 3), {"slice": "z"}),
    ("moore", (3, 3, 3), {}),
])
@pytest.mark.parametrize("capacity, cells", [(300, 20), (200, 190)])
def test_the_explorer_shows_scales_above_256_cells(geometry, dims, options, capacity, cells):
    """3D views stopped with a ValueError, at once or when the scale doubled while the model ran."""
    pytest.importorskip("ipywidgets")
    import lgca

    channels = {"square": 5, "cubic": 7, "moore": 27}[geometry]
    nodes = np.zeros(dims + (channels,), dtype=int)
    nodes[..., -1] = cells
    growth = {"name": "birth_death", "parameters": {"birth_rate": 1.0, "crowding": False}}
    explorer = lgca.explore(_spec(geometry, dims, [growth], volume_exclusion=False, nodes=nodes, capacity=capacity),
                            **options)

    explorer.advance(1)

    top = explorer._panel.vmax
    assert top > 256
    norm = explorer._panel.mappable.norm
    assert norm(top) == 255 and norm(top // 2) == pytest.approx(127, abs=1)
    explorer.close()


def test_a_view_that_fails_leaves_no_figure_in_pyplot(monkeypatch):
    pytest.importorskip("ipywidgets")
    import lgca
    from lgca import explorer as module

    explorer = lgca.explore(_spec("cubic", (3, 3, 3)))
    figure, panel = explorer._figure, explorer._panel

    def fail(self, axes):
        plt.sca(axes)
        raise RuntimeError("cannot draw")

    monkeypatch.setattr(module._Slice, "__init__", lambda self, lgca, view, axes, explorer: fail(self, axes))
    explorer._slice.value = "slice z"

    assert str(explorer.last_error) == "cannot draw"
    assert plt.get_fignums() == []
    assert explorer._figure is figure and explorer._panel is panel
    explorer.frame()
    explorer.close()


GROWTH = [{"name": "birth_death", "parameters": {"birth_rate": 0.2}}, {"name": "random_walk"}]


@pytest.fixture
def explore():
    """``lgca.explore``; the explorers are closed after the test, and warnings are errors unless expected."""
    pytest.importorskip("ipywidgets")
    import lgca

    explorers = []

    def make(*args, **kwargs):
        explorers.append(lgca.explore(*args, **kwargs))
        return explorers[-1]

    yield make
    for explorer in explorers:
        explorer.close()


def _alias_spec(geometry="square", dims=(6, 6), boundary="periodic", seed=1, **state):
    from dataclasses import replace

    spec = _spec(geometry, dims, GROWTH, seed=seed, density=0.5, **state)
    return replace(spec, space=replace(spec.space, boundary=boundary))


@pytest.mark.parametrize("model, name, control, start", [
    ({"volume_exclusion": False}, "capacity", (1, 20), 5),
    ({"volume_exclusion": False}, "capacity", [2, 5, 9], 5),
    ({"volume_exclusion": False, "capacity": 7}, "capacity", (1, 20), 7),
    ({"geometry": "hexagonal"}, "geometry", ["square", "hex"], "hex"),
    ({"geometry": "hex"}, "geometry", ["square", "hexagonal"], "hexagonal"),
    ({"boundary": "rbc"}, "boundary", ["periodic", "reflecting"], "reflecting"),
    ({"dims": [6, 6]}, "dims", [(4, 4), (6, 6)], (6, 6)),
    ({"dims": 6}, "dims", [(4, 4), (6, 6)], (6, 6)),
    ({"dims": (6, 6)}, "dims", [4, 6], 6),
    ({"dims": (6, 6)}, "dims", (4, 10), 6),
    ({"seed": None}, "seed", (3, 10), 3),  # any seed is one of the runs of a model without one
])
@pytest.mark.parametrize("own_widget", [False, True])
def test_a_control_starts_at_the_value_of_the_model(explore, model, name, control, start, own_widget):
    """Other spellings of the model's value, and its default capacity, silently started another model."""
    import ipywidgets as widgets

    if own_widget:
        control = (widgets.Dropdown(options=[(str(option), option) for option in control]) if isinstance(control, list)
                   else widgets.IntSlider(min=control[0], max=control[1]))

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # an animation of another test that the garbage collector deletes here
        warnings.filterwarnings("ignore", "Animation was deleted")
        explorer = explore(_alias_spec(**model), {name: control})

    assert explorer._controls[0].widget.value == start


@pytest.mark.parametrize("model, name, control, start", [
    ({}, "capacity", (1, 20), 1),  # with volume exclusion no capacity means no crowding, which no number does
    ({"volume_exclusion": False}, "capacity", [2, 4], 2),
    ({"boundary": "reflecting"}, "boundary", ["periodic", "absorbing"], "periodic"),
    ({"dims": (6, 8)}, "dims", [(4, 4), (6, 6)], (4, 4)),
    ({"dims": (6, 8)}, "dims", (4, 10), 4),
])
@pytest.mark.parametrize("own_widget", [False, True])
def test_a_control_that_cannot_show_the_value_of_the_model_warns_once(explore, model, name, control, start, own_widget):
    import ipywidgets as widgets

    if own_widget:
        control = (widgets.Dropdown(options=[(str(option), option) for option in control]) if isinstance(control, list)
                   else widgets.IntSlider(min=control[0], max=control[1]))

    with pytest.warns(UserWarning, match="lies outside its control") as caught:
        explorer = explore(_alias_spec(**model), {name: control})

    assert len(caught) == 1
    assert explorer._controls[0].widget.value == start


def _fail_at(steps, error="no cells"):
    """A measure that raises at its calls number ``steps``."""
    calls = []

    def measure(lgca):
        calls.append(None)
        if len(calls) - 1 in steps:
            raise RuntimeError(error)
        return len(calls) - 1
    return measure


@pytest.mark.parametrize("geometry, dims", [("1d", (6,)), ("square", (6, 6))])
def test_a_measure_that_fails_once_shows_its_error_and_leaves_a_gap(explore, geometry, dims):
    """It left the time series with lists of different lengths, so every later frame failed."""
    explorer = explore(_spec(geometry, dims, GROWTH, density=0.5), measure={"a": _fail_at([2]), "b": _fail_at([])})
    explorer.advance(1)

    with pytest.raises(RuntimeError, match="no cells"):
        explorer.advance(3)

    assert explorer.step == 2 and explorer._label.value == "step 2"
    explorer.advance(1)
    np.testing.assert_array_equal(explorer._steps, [0, 1, 2, 3])
    np.testing.assert_array_equal(explorer._series["a"], [0, 1, np.nan, 3])
    np.testing.assert_array_equal(explorer._series["b"], [0, 1, 2, 3])
    if geometry == "1d":
        np.testing.assert_array_equal(np.isfinite(explorer._histories["density"]).all(1).sum(), 4)


def test_a_measure_that_fails_on_a_new_lattice_rejects_the_change(explore):
    explorer = explore(_spec(dims=(6, 6), operators=GROWTH, density=0.5), {"dims": [(6, 6), (8, 8)]},
                       measure={"a": _fail_at([2])})
    explorer.advance(1)
    model = explorer.model

    with pytest.raises(RuntimeError, match="no cells"):
        explorer.set(dims=(8, 8))

    assert explorer.model is model and explorer.spec.space.dims == (6, 6) and explorer.step == 1
    assert explorer._controls[0].widget.value == (6, 6)
    explorer.set(dims=(8, 8))
    assert explorer.lgca.dims == (8, 8) and explorer._series["a"] == [3]


def test_a_measure_that_fails_after_a_reset_leaves_a_working_explorer(explore):
    explorer = explore(_spec("1d", (6,), GROWTH, density=0.5), measure={"a": _fail_at([2])})
    explorer.advance(1)

    with pytest.raises(RuntimeError, match="no cells"):
        explorer.reset()
    explorer.advance(1)

    assert explorer.step == 1 and explorer._panel.history is explorer._histories["density"]


def test_an_error_of_the_drawing_does_not_replace_the_one_of_the_step(explore, monkeypatch):
    explorer = explore(_spec(operators=GROWTH, density=0.5), measure={"a": _fail_at([1])})

    def fail():
        raise ValueError("cannot draw")

    monkeypatch.setattr(explorer, "_draw", fail)
    with pytest.raises(RuntimeError, match="no cells") as caught:
        explorer.advance(1)
    assert any("cannot draw" in note for note in caught.value.__notes__)
    with pytest.raises(ValueError, match="cannot draw"):
        explorer.advance(1)


@pytest.mark.parametrize("values", [
    {"birth_rate": 5.0},
    {"density": 3.0},
    {"restchannels": 2.7},
    {"birth_rate": 0.4, "density": 3.0},
])
def test_a_value_outside_its_control_changes_nothing(explore, values):
    """The clamped value was applied, and the model perhaps built again, before the error was raised."""
    explorer = explore(_spec(operators=GROWTH, density=0.5),
                       {"birth_rate": (0.0, 0.5), "density": (0.1, 1.0), "restchannels": (0, 5)})
    explorer.advance(2)
    model, nodes = explorer.model, explorer.lgca.nodes.copy()

    with pytest.raises(ValueError, match="lies outside its control"):
        explorer.set(**values)

    assert explorer.model is model and explorer.step == 2 and explorer._changes == []
    np.testing.assert_array_equal(explorer.lgca.nodes, nodes)
    assert [control.widget.value for control in explorer._controls] == [0.2, 0.5, 1]
    explorer.set(birth_rate=0.4, restchannels=2)
    assert explorer.spec.dynamics.operators[0]["parameters"]["birth_rate"] == 0.4
    assert explorer.lgca.restchannels == 2


def test_the_running_model_holds_the_seed_of_a_model_without_one(explore):
    from lgca.model import build_model

    explorer = explore(_spec(operators=GROWTH, density=0.5, seed=None))
    initial = explorer.lgca.nodes.copy()

    assert explorer.spec.time.seed is None
    np.testing.assert_array_equal(build_model(explorer.model.spec).lgca.nodes, initial)
