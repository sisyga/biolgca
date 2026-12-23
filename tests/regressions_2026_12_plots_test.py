"""Regressions of the 2D and 1D plots, their animations and the explorer (bug hunt of December 2026)."""

import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib", reason="requires matplotlib for plotting tests")
matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

from lgca import get_lgca  # noqa: E402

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
