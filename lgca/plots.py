# biolgca is a Python package for simulating different kinds of lattice-gas
# cellular automata (LGCA) in the biological context.
# Copyright (C) 2018-2026 Technische Universität Dresden, Germany.
# The full license notice is found in the file lgca/__init__.py.
"""Utilities for plotting properties and outputs of all LGCA types."""

from ._warnings import warn_user
import numpy as np
import random
from itertools import cycle
from pathlib import Path
try:  # optional plotting dependencies
    import matplotlib.colors as mplcolors
    import matplotlib.pyplot as plt
    import matplotlib.ticker as ticker
    from matplotlib.ticker import FuncFormatter
    import matplotlib.cm as cm
    from matplotlib.animation import FuncAnimation
    from matplotlib.layout_engine import ConstrainedLayoutEngine
    from mpl_toolkits.axes_grid1 import make_axes_locatable
except ImportError:  # pragma: no cover - handled at runtime
    from lgca.base import _MissingPlotLib

    mplcolors = plt = ticker = FuncFormatter = cm = make_axes_locatable = _MissingPlotLib(
        "matplotlib"
    )
    FuncAnimation = ConstrainedLayoutEngine = object


class IdentityColourMapper:
    """
    Maps from the family ID to a matplotlib colour that encodes the family identity.
    Prevents families from sharing a colour with their children, siblings and parent
    """

    def __init__(self, cmap, children_nlist, parent_list):
        """
        Initialise an instance of an identity colour mapper.
        :param cmap: string, list or matplotlib.colors.ListedColormap - optionally ordered colormap to choose the colors from.
                     cmap can be 'viridis', 'plasma', 'inferno', 'magma', 'cividis', 'twilight', 'twilight_shifted',
                     'Pastel1', 'Pastel2', 'Paired', 'Accent', 'Dark2', 'Set1', 'Set2', 'Set3', 'tab10', 'tab20',
                     'tab20b', 'tab20c' or 'turbo', but the fine grained colormaps make families hard to distinguish
        :param children_nlist: family tree as nested list of child family IDs, index=parent of the children
        :param parent_list: list of parent family IDs, index=child of this parent
        """
        # dictionary to save already requested family colours
        self.fam_colour = {}

        # colours to choose from
        if cmap is not None:
            if type(cmap) == str:
                if not isinstance(plt.get_cmap(cmap), mplcolors.ListedColormap):
                    raise TypeError("Requested colormap must be a matplotlib.colors.ListedColormap!")
                    # it must be a ListedColormap and not just a Colormap as of now to construct the cycler
                self.cmap = plt.get_cmap(cmap)
            else:
                if not isinstance(cmap, mplcolors.ListedColormap) and not isinstance(cmap, list):
                    raise TypeError("Colormap must be string (colormap name), list or matplotlib.colors.ListedColormap!")
                    # it must be a ListedColormap and not just a Colormap as of now to construct the cycler
                self.cmap = cmap
        else:
            self.cmap = plt.get_cmap('tab20')
            # deprecated: shuffle colours because similar colours for non-closely related families can be confusing
            #cols = list(self.cmap.colors)
            #random.shuffle(cols)
            #self.cmap.colors = tuple(cols)

        # cycler to iterate through colours (as tuples, because the colours of a list can be lists)
        colours = self.cmap if type(self.cmap) == list else self.cmap.colors
        colours = [colour if isinstance(colour, str) else tuple(colour) for colour in colours]
        self.col_cycler = cycle(colours)
        self.cycle_len = len(colours)
        # random colours for families with more relatives than colours: the same ones in every plot
        self.random = random.Random(0)

        # be able to navigate the family tree
        all_lists = True
        for el in children_nlist:
            if not isinstance(el, list):
                all_lists = False
                break
        if not isinstance(children_nlist, list) and not all_lists:
            raise TypeError("Children must be a nested list!")
        self.children_nlist = children_nlist
        if not isinstance(parent_list, list):
            raise TypeError("Parents must be a list!")
        self.parent_list = parent_list

    def get_colour(self, fam_ID):
        """
        Pick a colour for a family, if it has been requested before return the old colour.
        :param fam_ID: some hashable identifier for each family
        :returns: 3-tuple of RGB-values or name of a colour
        """
        # if it has not been requested before, get a new colour and save it
        if fam_ID not in self.fam_colour.keys():
            # fetch the colours of the parent, the siblings and the children
            parent = self.parent_list[fam_ID]
            relatives = [parent] + self.children_nlist[parent] + self.children_nlist[fam_ID]
            used = {self.fam_colour[fam] for fam in relatives if fam in self.fam_colour}

            # take the next colour of the cycle that none of them has
            for _ in range(self.cycle_len):
                col_candidate = next(self.col_cycler)
                if col_candidate not in used:
                    break
            else:  # they have already used the whole cycle
                col_candidate = tuple(self.random.uniform(0, 1) for _ in range(3))

            # save result
            self.fam_colour[fam_ID] = col_candidate
        return self.fam_colour[fam_ID]


class PropertyColourMapper:
    """
    Maps from the family ID to a matplotlib colour that encodes the value of
    a family property, e.g. the birth rate
    """

    def __init__(self, prop_list, cmap, norm):
        """
        Initialise an instance of a property colour mapper.
        :param prop_list: list with the family property, indexed by family ID
        :param cmap: string (name of a matplotlib colour) or matplotlib.colors.Colormap
        :param norm: matplotlib.colors.Normalize that maps property values in prop_list to a range between 0 and 1.
                     Default: linear over the range of the values, extended to include 0
        """
        # property list for lookup
        if type(prop_list) != list:
            raise TypeError("Properties must be passed as a list!")
        self.proplist = prop_list

        # colour map to encode the values between 0 and 1
        if cmap is not None:
            if type(cmap) == str:
                self.cmap = plt.get_cmap(cmap)
            else:
                if not isinstance(cmap, mplcolors.Colormap):
                    raise TypeError("Colormap must be string (colormap name) or matplotlib.colors.Colormap!")
                self.cmap = cmap
        else:
            self.cmap = plt.get_cmap('jet')

        # function to map from property values to the range [0,1]
        if norm is not None:
            if isinstance(norm, mplcolors.Normalize):
                self.norm = norm
            else:
                raise ValueError("Provided 'norm' keyword must be an instance of matplotlib.colors.Normalize "
                                 "or its subclasses.")
        else:
            self.norm = mplcolors.Normalize(vmin=min(0, min(self.proplist)), vmax=max(0, max(self.proplist)))

    def get_colour(self, fam_ID):
        """
        Return the colour that encodes the property value of a family.
        :param fam_ID: int, family identifier that indexes the property list passed to the constructor
        :returns: 3-tuple of RGB-values
        """
        # obtain value
        val = self.proplist[fam_ID]
        # scale it for the colourmap and encode into colour
        return self.cmap(self.norm(val))

    def get_colour_scale(self):
        """
        Return how the instance translates between property values and colours.
        """
        return self.cmap, self.norm


def _fraction(part, total):
    """``part / total`` over time, 0 at the times without a cell."""
    return np.divide(part, total, out=np.zeros(np.shape(part)), where=total > 0)


def clip_frequencies(y):
    """Clip a frequency trace to the non-zero span used by Muller plots.

    Adapted from
    https://phylo-baltic.github.io/baltic-gallery/advanced-muller-plots-raw/.

    Parameters
    ----------
    y : numpy.ndarray
        Frequency values over time.

    Returns
    -------
    tuple of numpy.ndarray
        ``(x_clipped, x)`` where ``x_clipped`` indexes the clipped trace and
        ``x`` indexes the full trace.
    """
    # obtain indices and filter them according to y's content
    x = np.arange(len(y), dtype=int)
    relevant = x[np.where(y > 0)[0]]
    start = np.min(relevant)
    end = np.max(relevant)

    # use start-1 and end+1 for nice fade in and out in the population plot
    if start == 0:
        start = 1

    return x[start-1:end+2], x


# this Muller plot can't deal with >1 starter family, in Bio-LGCA that starter
# family is 0, effectively (holds the whole population)
def draw_wedges(ax, family, cum_pop_t, children_nlist, timeline, facecolour_map,
                edgecolour, label_map=None, lw=0.7, bottom=None, level=None, rel_freq=None,
                clipped_x=None):
    """
    Plot a Muller plot on ax along a timeline grid starting from one family.
    Adapted from https://phylo-baltic.github.io/baltic-gallery/advanced-muller-plots-raw/
    :param ax: matplotlib.Axes.axes: the axis to draw wedges on

    # content parameters
    :param family: family ID
    :param cum_pop_t: array of shape (time, families): cumulative populations of all families and all their children
    :param children_nlist: family tree as nested list of child family IDs, index=parent of the children
    :param timeline: array, timesteps of the simulation

    # plot customisation
    :param facecolour_map: callable that returns the facecolour of a wedge from the family ID
    :param edgecolour: edgecolour of wedges
    :param label_map: callable that returns the label for a wedge from the family ID
    :param lw: line width of the wedge edges

    # parameters for recursion
    :param bottom: lower boundary of wedge area to be filled
    :param level: level of family in the family tree
    :param rel_freq: array, relative cumulative population of the family and its children over time
    :param clipped_x: subset of the array indices where rel_freq > 0
    """

    # level is only provided in recursion, if not: this is the root family
    if level is None:
        level = 1

    # for root family: determine relative frequencies and where they are > 0
    if rel_freq is None or clipped_x is None:
        # relative frequencies
        abs_freq = cum_pop_t[:, family]  # population of family over time
        rel_freq = _fraction(abs_freq, cum_pop_t[:, 0])

        # define lower boundary of wedge to be filled
        if bottom is None:
            bottom = 0 - rel_freq / 2

        # skip drawing if population levels are never big enough
        # (make sure that clipping doesn't crash)
        if sum(rel_freq) <= 0.0:
            return bottom

        # find frequency indices to clip zeroes at the beginning and end
        clipped_x, x = clip_frequencies(rel_freq)
    # for branch/leaf families: skip drawing if population levels are never big enough
    else:
        if sum(rel_freq) <= 0.0:
            return bottom  # new bottom is old bottom, no drawing needs to be done

    # clip zeroes at the beginning and end
    clipped_timeline = timeline[clipped_x]  # x axis
    clipped_bottom = bottom[clipped_x]  # lower boundary of filled area
    clipped_values = clipped_bottom + rel_freq[clipped_x]  # upper boundary of filled area

    # plot customisation
    fc = facecolour_map(family)
    if edgecolour != 'align':
        ec = edgecolour
    else:
        ec = fc
    lab = label_map(family)

    # draw the wedge
    ax.fill_between(clipped_timeline, clipped_bottom, clipped_values, facecolor=fc,
                    edgecolor=ec, alpha=1.0, zorder=level, label=lab, lw=lw)  # plot frequency

    # recurse if family has children to draw smaller wedges over this wedge
    if children_nlist[family]:
        # filter children (relevant if they have children or an own population)
        children_ids = np.array([ch for ch in children_nlist[family] if (children_nlist[ch] != [] or np.any(cum_pop_t[:, ch] > 0))])
        # calculate relative frequencies of children
        child_rel_freqs = np.array([_fraction(cum_pop_t[:, ch], cum_pop_t[:, 0]) for ch in children_ids])

        # calculate padding for drawing children wedges
        #paddings = np.sum(child_rel_freqs > 0, axis=0) + 1  # number of paddings = number of children + 1
        # extend x reach of children to fade in and out
        #extend_left = np.where(N_paddings[:-1] < N_paddings[1:])
        #N_paddings[extend_left] += 1
        #extend_right = np.where(N_paddings[:-1] > N_paddings[1:])[0] + 1
        #N_paddings[extend_right] += 1
        children_sum = np.sum(child_rel_freqs, axis=0)  # sum of all children frequencies for next step
        available_space = rel_freq - children_sum  # family frequency - all children frequencies = total padding space
        individual_space = available_space / 2  # padding space between children and at top and bottom

        # start with parent's bottom, recursively add area and padding of each child
        # this is updated after drawing each child
        temp_bottom = bottom.copy()

        # draw children wedges from bottom to top and add calculated individual padding below each
        for c, child in enumerate(children_ids):
            # pad bottom with space available if this child is present
            padded_bottom = temp_bottom
            if c == 0:
                padded_bottom += individual_space

            # find frequency indices to clip zeroes at the beginning and end
            # skip drawing if population levels are never big enough
            # (make sure that clipping doesn't crash)
            if sum(child_rel_freqs[c]) == 0.0:
                # padding is needed for other children even if this one is not there
                temp_bottom = padded_bottom
                continue
            clipped_child_x, _ = clip_frequencies(child_rel_freqs[c])

            # draw frequency wedges for this child and its children, update bottom
            temp_bottom = draw_wedges(ax, child, cum_pop_t, children_nlist, timeline, bottom=padded_bottom,
                                      facecolour_map=facecolour_map, edgecolour=edgecolour, label_map=label_map, level=level + 1,
                                      rel_freq=child_rel_freqs[c], clipped_x=clipped_child_x)


    # if called in the recursion: update temp_bottom to old_bottom + this node's values
    return bottom + rel_freq


# can be called with **kwargs
def muller_plot(root_ID, cum_pop_t, children_nlist, parent_list, timeline, facecolour='identity',
                facecolour_map=None, cmap=None, norm=None, edgecolour=None,
                xlabel=r"Time $k$", ylabel="Relative frequency", title=None,
                label_map=None, legend_title=None, sort_labels=False, legend_on=False, **kwargs):
    """Draw a Muller plot from family-tree population data.

    Parameters
    ----------
    root_ID : int
        ID of the root family in ``children_nlist``.
    cum_pop_t : numpy.ndarray
        Cumulative population of all families and descendants with shape
        ``(time, families)``.
    children_nlist : list
        Nested list of child family IDs indexed by parent family ID.
    parent_list : list
        Parent family ID indexed by child family ID.
    timeline : numpy.ndarray
        Timesteps of the simulation.
    facecolour : {'identity', 'property'} or str or None, default='identity'
        Colouring strategy for wedges.
    facecolour_map : callable or list, optional
        Mapping from family ID to a colour or property value.
    cmap : str or matplotlib.colors.Colormap, optional
        Colormap used for identity or property colouring.
    norm : matplotlib.colors.Normalize, optional
        Normalization used for property colouring. Default: linear over the
        range of the values, extended to include 0.
    edgecolour : str, optional
        Edge colour for wedges. ``'align'`` reuses each wedge face colour.
    xlabel, ylabel, title : str, optional
        Axis labels and title.
    label_map : callable or list, optional
        Mapping from family ID to legend label.
    legend_title : str, optional
        Legend or colourbar title.
    sort_labels : bool, default=False
        If ``True``, sort identity legend labels alphabetically.
    legend_on : bool, default=False
        Whether to show the legend for identity colouring.

    Returns
    -------
    tuple
        ``(fig, ax, ret, fc_map)`` where ``ret`` is the legend, colourbar or
        ``None`` and ``fc_map`` maps family IDs to face colours.
    """
    # set up drawing mode
    legend = False
    colourbar = False
    ret = None
    # colour wedges by family identity
    if facecolour == 'identity':
        legend = True
        colourbar = False
        if legend_title is None:
            legend_title = "Family"
        # custom function that determines the colour
        if callable(facecolour_map):
            fc_map = facecolour_map
        # predefined list with a colour for each family
        elif type(facecolour_map) == list:
            fc_map = lambda fam_ID: facecolour_map[fam_ID]
        # default: cycle through cmap, cmap default is 'tab 20'
        elif facecolour_map is None:
            fc_mapper = IdentityColourMapper(cmap, children_nlist, parent_list)
            fc_map = fc_mapper.get_colour
        else:
            raise TypeError("facecolour_map must be callable, list or None.")
    # colour wedges by a property of the family
    elif facecolour == 'property':
        legend = False
        colourbar = True
        # custom function that determines the colour from a property
        if callable(facecolour_map):
            fc_map = facecolour_map
            # colour scaling must be passed to interpret the values
            if cmap is None or norm is None:
                raise AttributeError("When facecolour mapping is set to a custom property mapping the colour scaling of "
                                     "the property values must be provided with keywords 'cmap' and 'norm'.")
            prop_cmap = cmap
            prop_norm = norm
        # list with property values for each family
        elif type(facecolour_map) == list:
            fc_mapper = PropertyColourMapper(facecolour_map, cmap, norm)
            fc_map = fc_mapper.get_colour
            prop_cmap, prop_norm = fc_mapper.get_colour_scale()
        else:
            raise TypeError("When facecolour mapping is set to property, the property value for each family must "
                                 "be provided as keyword 'facecolour_map' as a list or callable.")
        if legend_title is None:
            if callable(facecolour_map):
                legend_title = facecolour_map.__name__
            else:
                legend_title = "Property"
    # colour all wedges the same colour, user provided
    elif type(facecolour) == str:
        try:
            _ = mplcolors.to_rgba(facecolour)
            fc_map = lambda fam_ID: facecolour
            if edgecolour is None:
                edgecolour = 'k'
        except ValueError as e:
            raise ValueError("Colour not found! Facecolour string was interpreted as matplotlib colour name.") from e
    # colour all wedges the same colour, default colour
    else:
        fc_map = lambda fam_ID: 'tan'
        if edgecolour is None:
            edgecolour = 'k'

    # label wedges according to family identity
    if label_map is None:
        if facecolour == 'property':
            l_map = lambda fam_ID: None
            warn_user("Labels overwritten by property colour coding!")
        else:
            l_map = lambda fam_ID: None if fam_ID == 0 else fam_ID
    # label wedges according to custom function
    elif callable(label_map):
        l_map = label_map
    # label wedges according to custom list
    elif type(label_map) == list:
        l_map = lambda fam_ID: label_map[fam_ID]
    else:
        raise TypeError("label_map must be callable, list or None.")
    legend = legend_on
    # set up figure and draw wedges=relative frequencies for each family
    fig = plt.figure()
    ax = plt.gca()
    draw_wedges(ax, root_ID, cum_pop_t, children_nlist, timeline, facecolour_map=fc_map, edgecolour=edgecolour, label_map=l_map)
    plt.title(title)

    # axes layout
    plt.xlim([timeline.min(), timeline.max()])
    plt.ylim([-0.5, 0.5])
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    ax.yaxis.set_major_locator(ticker.MultipleLocator(0.25))
    ax.yaxis.set_minor_locator(ticker.MultipleLocator(0.1))
    ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
    # shift tick labels to start from 0 and stop at 1
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, pos: x + 0.5))

    if legend:
        # set up legend, with sorted entries if desired
        # this is done for facecolour = 'identity'
        handles, labels = ax.get_legend_handles_labels()  # retrieve list of artists and label strings
        if sort_labels:
            sorted_handles = [han for _, han in sorted(zip(labels, handles))]
            sorted_labels = sorted(labels)
            handles = sorted_handles
            labels = sorted_labels
        leg = plt.legend(handles, labels, title=legend_title, loc='center left', bbox_to_anchor=[1.01, 0.5],
                         ncol=int(np.ceil(len(handles)/20)))
        ret = leg

    if colourbar:
        # set up a colour bar to interpret property values that colours reflect
        # this is done for facecolour = 'property'
        cax = colorbar_axes(ax, size=0.12, pad=0.1)
        cbar = plt.colorbar(cm.ScalarMappable(norm=prop_norm, cmap=prop_cmap), cax=cax, spacing='proportional', label=legend_title)
        ret = cbar

    plt.tight_layout()
    return fig, ax, ret, fc_map
def colorbar_index(ncolors: int, cmap, use_gridspec: bool=False, cax=None):
    """
    Create a colorbar with `ncolors` colors.

    Builds a discrete colormap with `ncolors` colors from the near-continuous colormap `cmap`,
    adds it to the axis `cax` and draws tick labels in the center of each color. If
    ncolors is high, tick positions are determined automatically using
    :class:`~matplotlib.ticker.MaxNLocator` and labels are formatted with
    :class:`~matplotlib.ticker.FuncFormatter`.

    Parameters
    ----------
    ncolors : int
        Desired number of colors for the discretized colormap.
    cmap : str or :py:class:`matplotlib.colors.Colormap`
        Near-continuous colormap to create discrete colormap from, e.g. ``matplotlib.cm.jet`` or ``'jet'``.
    use_gridspec : bool, optional
        Passed on to :py:func:`matplotlib.pyplot.colorbar`.
    cax : :py:class:`matplotlib.axes.Axes` object, optional
        Axis into which the colorbar will be drawn. By default, it takes space from the current axes.

    Returns
    -------
    colorbar : :py:class:`matplotlib.colorbar.Colorbar`
        Colorbar instance.

    """
    # discretize the colormap
    cmap = cmap_discretize(cmap, ncolors)

    # map colors to values
    mappable = cm.ScalarMappable(cmap=cmap)
    mappable.set_array([])
    mappable.set_clim(-0.5, ncolors - 0.5)

    # create colorbar with discrete boundaries
    boundaries = np.arange(-0.5, ncolors, 1)
    colorbar = plt.colorbar(
        mappable, use_gridspec=use_gridspec, cax=cax, ax=plt.gca() if cax is None else None, boundaries=boundaries
    )

    # integer ticks at the centres of the colour bins; set through the colorbar,
    # which otherwise replaces an axis locator with ticks at the bin edges
    ticks = ticker.MaxNLocator(nbins=10, integer=True).tick_values(0, ncolors - 1)
    colorbar.set_ticks(ticks[(ticks >= 0) & (ticks <= ncolors - 1)])
    colorbar.ax.yaxis.set_major_formatter(FuncFormatter(lambda val, pos: int(round(val))))
    return colorbar


def cmap_discretize(cmap, N: int):
    """
    Downsample the near-continuous colormap `cmap` to the number of colors `N`.

    Parameters
    ----------
    cmap : str or :py:class:`matplotlib.colors.Colormap`
        Colormap to be discretized, e.g. ``matplotlib.cm.jet`` or ``'jet'``.
    N : int
        Number of colors of the new colormap.

    Returns
    -------
    :py:class:`matplotlib.colors.LinearSegmentedColormap`
        Discretized colormap with `N` colors.

    Examples
    --------
    >>> import numpy as np
    >>> import matplotlib.cm as cm
    >>> import matplotlib.pyplot as plt
    >>> x = np.resize(np.arange(100), (5,20))
    >>> # discretize jet colormap
    >>> djet = cmap_discretize(cm.jet, 5)
    >>> # show color limits
    >>> plt.imshow(x, cmap=djet)

    The name of the colormap is updated to ``cmap.name + '_N'``:

    >>> djet.name
    'jet_5'

    """
    # see https://matplotlib.org/stable/tutorials/colors/colormap-manipulation.html#creating-linear-segmented-colormaps
    # for details
    if type(cmap) == str:
        cmap = plt.get_cmap(cmap)
    # create anchor points and fill them with colors from the colormap
    colors_i = np.concatenate((np.linspace(0, 1., N), (0., 0., 0., 0.)))
    colors_rgba = cmap(colors_i)
    # index rgba values according to discretization
    indices = np.linspace(0, 1., N + 1)
    cdict = {}
    for ki, key in enumerate(('red', 'green', 'blue')):
        cdict[key] = [(indices[i], colors_rgba[i - 1, ki], colors_rgba[i, ki]) for i in range(N + 1)]
    # create new linear segmented colormap
    return plt.matplotlib.colors.LinearSegmentedColormap(cmap.name + "_%d" % N, cdict, 1024)


class LatticeAnimation(FuncAnimation):
    """Animation of recorded LGCA frames.

    A :py:class:`matplotlib.animation.FuncAnimation` that plays in Jupyter
    notebooks when it is the last expression of a cell, and that saves GIF
    files with Pillow, so ``animation.save("movie.gif")`` works without ffmpeg.
    Other formats, e.g. ``.mp4``, use Matplotlib's default writer (ffmpeg).
    """

    def _repr_html_(self):
        html = self.to_jshtml()
        # The frames are rendered now; tell Matplotlib not to warn when the object is deleted.
        self._draw_was_started = True
        # The player replaces the static figure the inline backend would show.
        plt.close(self._fig)
        return html

    def save(self, filename, writer=None, *args, **kwargs):
        if writer is None and Path(filename).suffix.lower() == ".gif":
            writer = "pillow"
        return super().save(filename, writer, *args, **kwargs)


def freeze_layout(fig):
    """Keep the layout of the first draw of `fig` for all following draws; return the figure, also of a subfigure.

    Animations redraw the figure for every frame; recomputing the layout each
    time is slow and lets the axes shift as the time label changes.
    """
    fig = fig.figure  # the figure that holds a subfigure, its layout and its canvas; a figure is its own
    if isinstance(fig.get_layout_engine(), ConstrainedLayoutEngine):
        def keep_first_layout(event):
            fig.set_layout_engine("none")
            fig.canvas.mpl_disconnect(connection)

        connection = fig.canvas.mpl_connect("draw_event", keep_first_layout)
    return fig


def make_animation(fig, update, frames, interval=100, save_path=None, save_kwargs=None, **kwargs):
    """Create a :class:`LatticeAnimation` and optionally save it.

    Parameters
    ----------
    fig : :py:class:`matplotlib.figure.Figure`
        Figure that `update` draws into.
    update : callable
        Called with the frame index; updates the artists and returns them.
    frames : int
        Number of frames.
    interval : float, default=100
        Delay between frames in milliseconds; also sets the frame rate of saved movies.
    save_path : str or pathlib.Path, optional
        Movie file to write, e.g. ``density.gif`` or ``density.mp4``.
    save_kwargs : dict, optional
        Options of :py:meth:`matplotlib.animation.Animation.save`, e.g. ``{"dpi": 150}``.
    **kwargs
        Passed on to :py:class:`matplotlib.animation.FuncAnimation`.
    """
    anim = LatticeAnimation(freeze_layout(fig), update, frames=frames, interval=interval, **kwargs)
    if save_path is not None:
        anim.save(save_path, **dict(save_kwargs or {}))
    return anim


def colorbar_axes(ax, size="5%", pad=0.1):
    """Return axes for a colour bar right of `ax`, as tall as `ax`.

    Parameters
    ----------
    ax : :py:class:`matplotlib.axes.Axes`
        Axes the colour bar belongs to.
    size : str or float, default="5%"
        Width of the colour bar as a percentage of the axes width, or in inches.
    pad : float, default=0.1
        Gap between the axes and the colour bar in inches.

    Notes
    -----
    In figures with constrained layout (``plt.subplots(layout="constrained")``)
    the colour bar is an inset of `ax`, so the layout keeps it and its label
    clear of neighbouring panels. Otherwise it is appended with
    :py:func:`mpl_toolkits.axes_grid1.make_axes_locatable`.
    """
    fig = ax.figure  # or a subfigure
    if isinstance(fig.get_layout_engine(), ConstrainedLayoutEngine):
        width = ax.get_position().width * fig.bbox.width / fig.dpi
        fraction = float(size.rstrip("%")) / 100 if isinstance(size, str) else size / width
        return ax.inset_axes([1 + pad / width, 0, fraction, 1])
    return make_axes_locatable(ax).append_axes("right", size=size, pad=pad)


def _nice_steps():
    """Yield 1, 2, 5, 10, 20, 50, ... for readable tick spacings."""
    scale = 1
    while True:
        for base in (1, 2, 5):
            yield base * scale
        scale *= 10


def lattice_axes(figindex=None, figsize=None, tight_layout=True, ax=None, default_figsize=None):
    """Return the figure and axes a lattice plot draws into.

    Parameters
    ----------
    figindex : int or str, optional
        Identifier of a figure to draw into, passed to
        :py:func:`matplotlib.pyplot.figure`.
    figsize : tuple of float, optional
        Figure size in inches. Ignored when `ax` is given. By default, a figure
        that exists already keeps its size.
    tight_layout : bool, default=True
        Use Matplotlib's tight layout engine. Ignored when `ax` is given.
    ax : :py:class:`matplotlib.axes.Axes`, optional
        Axes to draw into, e.g. one panel of :py:func:`matplotlib.pyplot.subplots`.
    default_figsize : tuple of float, optional
        Size of a new figure if `figsize` is not given.

    Returns
    -------
    fig, ax
        Without `ax` and `figindex`, a new figure, unless the current figure is
        still empty (e.g. just created with ``plt.figure(figsize=...)``).
        The returned axes are made the current axes.
    """
    if ax is None:
        existing = plt.get_fignums()
        if figindex is not None:
            fig = plt.figure(num=figindex)
        elif existing and not plt.gcf().axes:
            fig = plt.gcf()
        else:
            fig = plt.figure()
        if figsize is None and fig.number not in existing:
            figsize = default_figsize
        if figsize is not None:
            fig.set_size_inches(figsize)
        # Constrained layout keeps colour bars (inset axes, see colorbar_axes) and labels inside the figure.
        if tight_layout:
            fig.set_layout_engine("constrained", compress=True)
        else:
            fig.set_layout_engine(None)
        ax = fig.gca()
    plt.sca(ax)
    return ax.figure, ax


def estimate_figsize(array, x: float=8., cbar: bool=False, dy: float=1.):
    """
    Estimate a figure size in which a lattice plot of `array` fills the width.

    The height follows the aspect ratio of the lattice, plus room for axis
    labels, and is limited to between 2.5 and 10 inches.

    Parameters
    ----------
    array : :py:class:`numpy.ndarray`
        Array holding the data to be plotted, with shape ``(lx, ly)``.
    x : float, default=8.0
        Figure width in inches.
    cbar : bool, optional
        If the figure will contain a colorbar.
    dy : float, default=1.0
        Scale of a unit in the y direction as compared to the x direction.

    Returns
    -------
    figsize : tuple(float, float)
        Figure size in inches.

    """
    lx, ly = array.shape
    # width of the y axis labels and ticks, plus the colour bar with its label
    decorations_x = 1.8 if cbar else 0.9
    # height of the x axis labels and ticks and a title
    decorations_y = 1.2
    y = (x - decorations_x) * ly * dy / lx + decorations_y
    return x, min(max(y, 2.5), 10.)


def count_norm(top, ncolors: int=256):
    """
    Colour norm for numbers of cells: 1 to `top` span the colour map, 0 lies below it.

    Every number has its own colour. If there are more numbers than colours,
    neighbouring ones share a colour, in bins of equal width.

    Parameters
    ----------
    top : float
        Largest number of cells of the scale, rounded up to an integer.
    ncolors : int, default=256
        Number of colours of the colour map (``cmap.N``).

    Returns
    -------
    :py:class:`matplotlib.colors.Normalize`
    """
    top = int(np.ceil(top))
    if top <= 1:  # one colour, the last of the colour map
        return mplcolors.Normalize(vmin=1e-6, vmax=1)
    edges = 1 + np.arange(top + 1) if top <= ncolors else np.linspace(1, top + 1, ncolors + 1)
    return mplcolors.BoundaryNorm(edges, ncolors)


def count_colorbar(mappable, cax, top, label="", extend="min"):
    """Draw the colour bar of a `mappable` with the norm ``count_norm(top)``, labelled with numbers of cells.

    Returns
    -------
    :py:class:`matplotlib.colorbar.Colorbar`
    """
    top = int(np.ceil(top))
    options = {"cax": cax, "extend": extend, "use_gridspec": True}
    if top <= 1:
        # requires extra treatment because there is only one colour, from 0.5 to 1 between the ends
        above = extend == "both"
        colorbar = cax.figure.colorbar(mappable, boundaries=[0, 0.5, 1] + [1.5] * above, values=[0, 1] + [1] * above,
                                       **options)
        ticks, numbers = [0.75], [1]
    else:
        colorbar = cax.figure.colorbar(mappable, **options)
        # set a numbering interval for high densities (e.g. 1-6-11-16)
        if top <= 101:
            stride = 1 if top <= 31 else 2 if top <= 51 else 5
        else:
            stride = next(step for step in _nice_steps() if step >= 10 and top <= 26 * step)
        # from 257 cells on at round numbers
        numbers = np.maximum(np.arange(1 if top <= 256 else 0, top + 1, stride), 1)
        if numbers[-1] != top:  # always label the top, not too close to the number before
            numbers = np.append(numbers[:-1] if top - numbers[-1] < stride / 2 else numbers, top)
        # at the centre of the colour of each number
        edges = mappable.norm.boundaries
        colours = np.searchsorted(edges, numbers, side="right") - 1
        ticks = (edges[colours] + edges[colours + 1]) / 2
    colorbar.set_ticks(ticks, labels=numbers)
    colorbar.set_label(label)
    return colorbar


def get_cmap(
    density,
    ax=None,
    vmax=None,
    cmap="viridis",
    cbar=True,
    cbarlabel="",
    colorbarwidth="5%",
    pad=0.1,
):
    top = int(np.ceil(np.max(density) if vmax is None else vmax))
    cmap = plt.get_cmap(cmap).with_extremes(under=(0, 0, 0, 0))
    cmap = plt.cm.ScalarMappable(cmap=cmap, norm=count_norm(top, cmap.N))
    cmap.set_array(density)

    if not cbar:
        return cmap

    if ax is None:
        ax = plt.gca()
    cax = colorbar_axes(ax, size=colorbarwidth, pad=pad)
    # values above the colour bar are drawn in its top colour: say so with an arrow
    count_colorbar(cmap, cax, top, label=cbarlabel, extend="both" if np.max(density) > top else "min")
    plt.sca(ax)
    return cmap
