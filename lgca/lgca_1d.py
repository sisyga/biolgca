# biolgca is a Python package for simulating different kinds of lattice-gas
# cellular automata (LGCA) in the biological context.
# Copyright (C) 2018-2026 Technische Universität Dresden, Germany.
# The full license notice is found in the file lgca/__init__.py.
"""
Classes for one-dimensional LGCA. They specify geometry-dependent LGCA behavior
and inherit properties and structure from the respective abstract base classes.
Objects of these classes can be used to simulate.

Supported LGCA types:

- classical LGCA (:py:class:`LGCA_1D`)
- identity-based LGCA (:py:class:`IBLGCA_1D`)
- LGCA without volume exclusion and without identities (:py:class:`NoVE_LGCA_1D`)
- identity-based LGCA without volume exclusion (:py:class:`NoVE_IBLGCA_1D`)
"""

import operator

from .plot_data import history_steps, label_history_axis, select_density_history, select_scalar_field

try:  # optional plotting dependency
    import matplotlib.ticker as mticker
    from mpl_toolkits.axes_grid1 import make_axes_locatable
except ImportError:  # pragma: no cover - handled at runtime
    from lgca.base import _MissingPlotLib
    mticker = make_axes_locatable = _MissingPlotLib("matplotlib")

from lgca.base import (
    IBLGCA_base,
    LGCA_base,
    NoVE_IBLGCA_base,
    NoVE_LGCA_base,
    cm,
    colorbar_index,
    colors,
    cmap_discretize,
    estimate_figsize,
    COUNT_DTYPE,
    normalize_dims,
    np,
    plt,
)
from lgca.list_utils import _copy_arr_of_lists, get_arr_of_empty_lists
from lgca.plots import colorbar_axes, lattice_axes


class LGCA_1D(LGCA_base):
    """
    Classical LGCA with volume exclusion on a 1D lattice.

    It holds all methods and attributes that are specific for a linear geometry. See :py:class:`lgca.base.LGCA_base` for
    the documentation of inherited attributes.

    Attributes
    ----------
    l : int
        Lattice dimension.
    xcoords : :py:class:`numpy.ndarray`
        Logical coordinates of non-border nodes starting with 0. Dimensions: ``(lgca.l,)``.

    See Also
    --------
    lgca.base.LGCA_base : Base class with geometry-independent methods and attributes.

    """
    # set class attributes
    geometry = 'lin'
    velocitychannels = 2
    c = np.array([1., -1.])[None, ...] #directions of velocity channels; shape: (1,2)
    c.flags.writeable = False  # shared by all models

    def set_dims(self, dims=None, nodes=None, restchannels=0):
        """
        Set LGCA dimensions.

        Initializes :py:attr:`self.K`, :py:attr:`self.restchannels`, :py:attr:`self.dims` and
        :py:attr:`self.l`.

        Parameters
        ----------
        dims : int or tuple, default=100
            Number of nodes: an integer or a sequence with one integer.
        nodes : :py:class:`numpy.ndarray`
            Custom initial lattice configuration.
        restchannels : int, default=0
            Number of resting channels.

        See Also
        --------
        init_nodes : Initialize LGCA lattice configuration.
        init_coords : Initialize LGCA coordinates.

        """
        # set dimensions according to provided initial condition
        if nodes is not None:
            self.l, self.K = nodes.shape
            if self.K < self.velocitychannels:
                raise RuntimeError(
                    'Not enough channels specified for the chosen geometry! '
                    f'Required: {self.velocitychannels}, provided: {self.K}'
                )
            self.restchannels = self.K - self.velocitychannels
            self.dims = self.l,
            return

        self.dims = normalize_dims(dims, 1, default=(100,))
        self.l, = self.dims
        self.restchannels = restchannels
        self.K = self.velocitychannels + self.restchannels

    def init_nodes(self, density=0.1, nodes=None, **kwargs):
        """
        Initialize LGCA lattice configuration. Create the lattice and then assign particles to
        channels in the nodes.

        Initializes :py:attr:`self.nodes`. If `nodes` is not provided, the lattice is initialized randomly so that
        each node contains on average ``density`` particles. For a fixed number of particles
        per node, pass `nodes`.

        Parameters
        ----------
        density : float, default=0.1
            If `nodes` is None, initialize lattice randomly with this average number of particles per node.
        nodes : :py:class:`numpy.ndarray`
            Custom initial lattice configuration. Dimensions: ``(self.dims[0], self.K)``.

        See Also
        --------
        base.LGCA_base.random_reset : Initialize lattice nodes with average density `density`.
        set_dims : Set LGCA dimensions.
        init_coords : Initialize LGCA coordinates.

        """
        self.nodes = np.zeros((self.l + 2 * self.r_int, self.K), dtype=bool)

        # random initialization
        if nodes is None:
            self.random_reset(density)
        # initialization with provided initial condition
        else:
            self._warn_nodes_shape(nodes)
            self.nodes[self.r_int:-self.r_int, :] = self._ensure_bool_nodes(nodes)
            self.apply_boundaries()

    def init_coords(self):
        """
        Initialize LGCA coordinates.

        These are used to index the lattice nodes logically and programmatically (see below).
        Initializes :py:attr:`self.nonborder` and :py:attr:`self.xcoords`.

        See Also
        --------
        set_dims : Set LGCA dimensions.
        init_nodes : Initialize LGCA lattice configuration.
        set_r_int : Change the number of layers of border nodes.

        Notes
        -----
        :py:attr:`self.xcoords` holds the logical coordinates of non-border nodes starting with 0. Non-border nodes
        belong to the lattice in the mathematical definition of the LGCA, while border nodes (=shadow nodes) are only
        included in order to implement boundary conditions.

        >>> lgca = get_lgca(geometry='lin', dims=3)
        >>> lgca.xcoords
        array([0., 1., 2.])

        :py:attr:`self.nonborder` holds the programmatical coordinates of non-border nodes, i.e. the indices of the
        :py:attr:`self.nodes` array where non-border nodes are stored. This is why it is a tuple: Because it
        is used to index a numpy array. All non-border lattice nodes can be called as ``self.nodes[self.nonborder]``.

        >>> lgca = get_lgca(geometry='lin', dims=3)  # default: periodic boundary conditions
        >>> lgca.r_int
        1
        >>> lgca.nodes.sum(-1)  # show contents of the lattice
        array([0, 0, 1, 0, 0])
        >>> lgca.nodes[lgca.nonborder].sum(-1)
        array([0, 1, 0])

        Summing along the last axis means summing over all channels of a node since we are interested in the geometry.
        The first and the last element in the output of ``lgca.nodes.sum(-1)`` are the contents of the border (=shadow)
        nodes, one layer on each side (``r_int=1``). The innermost three elements are the contents of the
        non-border nodes. Accordingly we find their indices to be:

        >>> lgca.nonborder
        (array([1, 2, 3]),)

        In one dimension the y component of the tuple is empty.
        Changing ``r_int`` updates the shape of :py:attr:`self.nodes` by including more border (=shadow)
        nodes. This also changes the coordinates. With ``r_int=3`` there are 3 border nodes on each side
        enveloping the non-border nodes whose contents remain the same. Therefore the first non-border node has the
        index 3.

        >>> lgca.set_r_int(3)  # change the number of border layers
        >>> lgca.r_int
        3
        >>> lgca.nodes.sum(-1)  # show contents of the lattice
        array([0, 1, 0, 0, 1, 0, 0, 1, 0])
        >>> lgca.nonborder
        (array([3, 4, 5]),)

        """
        self.nonborder = (np.arange(self.l) + self.r_int,)
        self.xcoords = np.arange(self.l + 2 * self.r_int) - self.r_int
        self.xcoords = self.xcoords[self.nonborder].astype(float)

    def propagation(self):
        """
        Perform the transport step of the LGCA: Move particles through the lattice according to their velocity.

        Updates :py:attr:`self.nodes` such that resting particles (the contents of ``self.nodes[:, 2:]``) stay in their
        position and particles in velocity channels (the contents of ``self.nodes[:, :2]``) are relocated according to
        the direction of the channel they reside in. Boundary conditions are enforced later by
        :py:meth:`apply_boundaries`.

        See Also
        --------
        base.LGCA_base.nodes : State of the lattice showing the structure of the ``lgca.nodes`` array.

        Notes
        -----
        >>> lgca = get_lgca(geometry='lin', density=0.1, dims=5, restchannels=1)
        >>> lgca.cell_density[lgca.nonborder]
        array([0, 0, 0, 3, 0])
        >>> lgca.nodes[lgca.nonborder]
        array([[False, False, False],
               [False, False, False],
               [False, False, False],
               [ True,  True, True],
               [False, False, False]])

        Before propagation, three particles occupy the fourth node. One resides in the velocity channel to the right,
        one in the velocity channel to the left and one in the resting channel.

        >>> lgca.propagation()
        >>> lgca.update_dynamic_fields()  # to update lgca.cell_density
        >>> lgca.cell_density[lgca.nonborder]
        array([0, 0, 1, 1, 1])
        >>> lgca.nodes[lgca.nonborder]
        array([[False, False, False],
               [False, False, False],
               [False,  True, False],
               [False, False, True],
               [ True, False, False]])

        The particle with velocity 1 has moved to the right velocity channel in the fifth node. The particle in the
        velocity channel to the left has moved to the respective channel in the third node. The resting particle stayed
        in its channel in the fourth node.

        """
        newnodes = np.zeros_like(self.nodes)
        # resting particles stay
        newnodes[..., 2:] = self.nodes[..., 2:]

        # propagation to the right
        newnodes[1:, ..., 0] = self.nodes[:-1, ..., 0]

        # propagation to the left
        newnodes[:-1, ..., 1] = self.nodes[1:, ..., 1]

        self.nodes = newnodes

    def apply_pbc(self):
        # documented in parent class
        self._wrap_ghosts(0)

    def apply_rbc(self):
        # documented in parent class
        # left boundary cell inside domain: right channel gets added left channel from the left
        self.nodes[self.r_int, ..., 0] += self.nodes[self.r_int - 1, ..., 1]
        # right boundary cell inside domain: left channel gets added right channel from the right
        self.nodes[-self.r_int - 1, ..., 1] += self.nodes[-self.r_int, ..., 0]
        self.apply_abc()

    def apply_abc(self):
        # documented in parent class
        self.nodes[:self.r_int, ...] = 0
        self.nodes[-self.r_int:, ...] = 0

    def nb_sum(self, qty):
        """
        For each node, sum up the contents of `qty` for the left and right neighboring nodes, excluding the center.

        `qty` is assumed to contain the value of a calculated quantity for each node in the lattice. `nb_sum` calculates
        the "neighborhood sum" of this quantity for each node, excluding the value for the node's own position.

        Parameters
        ----------
        qty : :py:class:`numpy.ndarray`
            Array holding some quantity of the LGCA, e.g. a flux. Of shape ``self.cell_density.shape + x``, ghost
            nodes included, where ``x`` is the shape of the quantity for one node, e.g. ``(2,)`` if it is a vector
            with 2 elements. Lattice positions are indexed the same way as in ``self.nodes``.

        Returns
        -------
        :py:class:`numpy.ndarray`
            Sum of the content of `qty` in each node's neighborhood, shape: ``qty.shape``. Lattice positions can be
            indexed the same way as in ``self.nodes``.

        Examples
        --------
        >>> lgca = get_lgca(geometry='lin', density=0.5, dims=5) # periodic boundary conditions
        >>> lgca.cell_density[lgca.nonborder]
        array([1, 0, 2, 2, 0])
        >>> lgca.nb_sum(lgca.cell_density).astype(int)[lgca.nonborder]
        array([0, 3, 2, 2, 3])

        ``lgca.cell_density`` is used as the argument `qty`. The value at each position in the resulting array is the
        sum of the values at the neighboring positions in the source array. Note that the reduction to the non-border
        nodes can only be done after the sum calculation in order to preserve boundary conditions.

        """
        self._check_ghosts(qty)
        sum = np.zeros(qty.shape)
        sum[:-1, ...] += qty[1:, ...]
        sum[1:, ...] += qty[:-1, ...]
        # shift to left without padding and add to shift to the right without padding
        # sums up configurations (in qty) of neighboring particles
        return sum

    def gradient(self, qty):
        # documented in parent class
        self._check_ghosts(qty)
        return np.gradient(np.asarray(qty, dtype=float), axis=0)[..., None]

    def channel_weight(self, qty):
        """
        Calculate weights for the velocity channels in interactions depending on a field `qty`.

        The weight for the right rsp. left velocity channel is given by the value of `qty` of the right rsp. left
        neighboring node.

        Parameters
        ----------
        qty : :py:class:`numpy.ndarray`
            Scalar field with the same shape as ``self.cell_density``, ghost nodes included.

        Returns
        -------
        :py:class:`numpy.ndarray` of `float`
            Weights for the velocity channels of shape ``qty.shape + (self.velocitychannels,)``.

        """
        self._check_ghosts(qty)
        weights = np.zeros(qty.shape + (self.velocitychannels,))
        weights[:-1, ..., 0] = qty[1:, ...]
        weights[1:, ..., 1] = qty[:-1, ...]
        return weights

    def setup_figure(self, tmax, figindex=None, figsize=None, tight_layout=True, ax=None,
                     default_figsize=(8, 8)):
        """
        Create a :py:mod:`matplotlib` figure and manage basic layout.

        Used by the class' plotting functions.

        Parameters
        ----------
        figindex : int or str, optional
            An identifier for the figure (passed to :py:func:`matplotlib.pyplot.figure`). If it is a string, the
            figure label and the window title is set to this value.
        figsize : tuple of int or tuple of float with 2 elements, optional
            Desired figure size in inches ``(x, y)``. By default, a new figure has the size `default_figsize` and
            an existing one keeps its size.
        tight_layout : bool, default=True
            If :py:meth:`matplotlib.figure.Figure.tight_layout` is called for padding between and around subplots.
        tmax : int or float
            Maximum simulation time to plot in order to scale the y axis.
        ax : :py:class:`matplotlib.axes.Axes`, optional
            Axes to draw into, e.g. one panel of :py:func:`matplotlib.pyplot.subplots`. By default, the plot
            opens a new figure (or uses the current figure if it is still empty).
        default_figsize : tuple of float, default=(8, 8)
            Size of a new figure if `figsize` is not given.

        Returns
        -------
        fig : :py:class:`matplotlib.figure.Figure`
            New customized figure.
        ax : :py:class:`matplotlib.axes.Axes`
            Drawing axis associated with `fig`.

        See Also
        --------
        plot_density : Plot particle density over time.
        plot_flux : Plot flux over time.

        """
        fig, ax = lattice_axes(figindex=figindex, figsize=figsize, default_figsize=default_figsize,
                               tight_layout=tight_layout, ax=ax)
        xmax = self.xcoords.max() + 0.5
        xmin = self.xcoords.min() - 0.5
        ymax = tmax - 0.5
        ymin = -0.5
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymax, ymin)
        ax.set_aspect('equal')

        # label axes, set tick positions and adjust their appearance
        ax.set_xlabel('Lattice node $r \\, (\\varepsilon)$')
        ax.set_ylabel('Time $k \\, (\\tau)$')
        ax.xaxis.set_major_locator(mticker.MaxNLocator(nbins=9, steps=[1, 2, 5, 10], integer=True))
        ax.yaxis.set_major_locator(mticker.MaxNLocator(nbins=9, steps=[1, 2, 5, 10], integer=True))
        ax.spines['top'].set_visible(True)
        ax.spines['right'].set_visible(True)
        ax.yaxis.set_ticks_position('both')
        ax.xaxis.set_ticks_position('both')
        ax.set_autoscale_on(False)
        ax.xaxis.set_label_position('top')
        ax.xaxis.tick_top()

        return fig, ax

    def plot_density(self, density_t=None, cmap='hot_r', vmax='auto', colorbarwidth=0.03, cbar=True, species=None,
                     **kwargs):
        """
        Plot particle density over time. X axis: 1D lattice, y axis: time. A color bar on the right side shows the
        color coding of density values. Empty nodes are white.

        Parameters
        ----------
        cmap : str or :py:class:`matplotlib.colors.Colormap`
            Color map for the density values. Passed on to :py:func:`lgca.base.cmap_discretize`.
        colorbarwidth : float
            Width of the additional axis for the color bar, passed to
            :py:meth:`mpl_toolkits.axes_grid1.axes_divider.AxesDivider.append_axes`.
        density_t : :py:class:`numpy.ndarray`, optional
            Particle density values for a lattice over time to plot. If set to None and a simulation has been performed
            before, the result of the simulation is plotted. Dimensions: ``(timesteps + 1,) + self.dims``.
        vmax : int or 'auto', default='auto'
            Maximum density value for the color scaling. The minimum value is zero. All density values higher than
            `vmax` are drawn in the color at the end of the color bar. If None, `vmax` is set to the number of channels
            ``self.K``. 'auto' sets it to the maximum value found in `density_t`.
        species : int, optional
            For multi-species LGCA, plot only this species. By default all species are summed.
        **kwargs
            Arguments to be passed on to :py:meth:`setup_figure`.

        Returns
        -------
        :py:class:`matplotlib.image.AxesImage`
            Density plot over time.

        See Also
        --------
        setup_figure : Manage basic layout.

        """

        # set image content
        implicit_history = density_t is None
        sample_steps = kwargs.pop("steps", None)
        if density_t is None:
            if hasattr(self, 'dens_t'):
                density_t = self.dens_t
            else:
                raise RuntimeError("Node-wise state of the lattice required for density plotting but not recorded " +
                                   "in past LGCA run, call lgca.timeevo with keyword recorddens=True")
        density_t = select_density_history(self, density_t, species=species)

        # prepare plot
        tmax = density_t.shape[0]
        fig, ax = self.setup_figure(tmax, **kwargs)

        if vmax is None:
            vmax = self.K

        elif vmax == 'auto':
            vmax = int(density_t.max())

        cmap = cmap_discretize(cmap, 1 + vmax)

        # create plot
        plot = ax.imshow(density_t, interpolation='None', vmin=0, vmax=vmax, cmap=cmap)
        if cbar:
            cax = colorbar_axes(ax, size=colorbarwidth, pad=0.1)
            cbar = colorbar_index(ncolors=1 + vmax, cmap=cmap, use_gridspec=True, cax=cax)

            cbar.set_label('Particle number $n$')
        plt.sca(ax)
        times = history_steps(self, len(density_t), "dens_steps", sample_steps, implicit=implicit_history)
        label_history_axis(ax, times)
        return plot


    def plot_scalarfield(self, field, steps=None, cmap='cividis', cbar=True, cbarlabel='Scalar field', vmin=None,
                         vmax=None, colorbarwidth=0.03, **kwargs):
        """
        Plot a field on the lattice: its history as a kymograph (x axis: lattice, y axis: time), or one profile.

        Parameters
        ----------
        field : array_like
            A history of shape ``(frames,) + self.dims``, e.g. ``result.data["signal"]`` recorded by a
            :class:`~lgca.simulation.FieldRecorder`, or one profile of shape ``self.dims`` (with or without
            ghost nodes), drawn as a line.
        steps : array_like, optional
            Time step of each frame of a history, e.g. ``result.data.steps("signal")``; default 0, 1, 2, ...
        cmap : str or :py:class:`matplotlib.colors.Colormap`, default='cividis'
            Colour map of a kymograph.
        cbar : bool, default=True
            Draw a colour bar next to a kymograph.
        cbarlabel : str, default='Scalar field'
            Label of the colour bar, or of the y axis of a profile.
        vmin, vmax : float, optional
            Limits of the colour scale; default the range of the values.
        colorbarwidth : float, default=0.03
            Width of the colour bar axis.
        **kwargs
            Passed on to :py:meth:`setup_figure` for a kymograph, e.g. ``figsize`` or ``ax``.

        Returns
        -------
        :py:class:`matplotlib.image.AxesImage` or :py:class:`matplotlib.lines.Line2D`
            The kymograph, or the line of the profile.
        """
        field = np.ma.asarray(field, dtype=float)  # masked entries are not drawn
        if field.ndim == 1:
            profile = select_scalar_field(self, field)
            fig, ax = lattice_axes(figindex=kwargs.get("figindex"), figsize=kwargs.get("figsize"),
                                   ax=kwargs.get("ax"))
            line, = ax.plot(self.xcoords, profile)
            ax.set_xlabel('Lattice node $r \\, (\\varepsilon)$')
            ax.set_ylabel(cbarlabel)
            return line
        if field.ndim != 2 or field.shape[1:] != tuple(self.dims):
            raise ValueError(f"field must have shape {tuple(self.dims)} or (frames,) + {tuple(self.dims)}, "
                             f"got {field.shape}")
        fig, ax = self.setup_figure(field.shape[0], **kwargs)
        plot = ax.imshow(field, interpolation='None', cmap=cmap, vmin=vmin, vmax=vmax)
        if cbar:
            cax = colorbar_axes(ax, size=colorbarwidth, pad=0.1)
            fig.colorbar(plot, cax=cax, use_gridspec=True).set_label(cbarlabel)
        plt.sca(ax)
        label_history_axis(ax, history_steps(self, len(field), None, steps))
        return plot

    def plot_flux(self, nodes_t=None, cbar=True, colorbarwidth=0.03, **kwargs):
        """
        Plot flux in each node over time. X axis: 1D lattice, y axis: time.

        A flux vector to the left is indicated by a blue color of the node, a flux vector to the right by red. If the
        velocities of all particles cancel out, the node is colored in black. Empty nodes are white. A color bar
        illustrates the mapping from colors to flux direction.

        Parameters
        ----------
        nodes_t : :py:class:`numpy.ndarray`, optional
            Node configurations for a lattice over time, used to calculate the flux and plot it. If set to None and a
            simulation has been performed before with ``record=True``, the result of the simulation is plotted.
            Dimensions: ``(timesteps + 1,) + self.dims + (self.K,)``.
        cbar : bool, default=True
            Draw a color bar indicating the flux coding.
        colorbarwidth : float
            Width of the additional axis for the color bar, passed to
            :py:meth:`mpl_toolkits.axes_grid1.axes_divider.AxesDivider.append_axes`.
        **kwargs
            Arguments to be passed on to :py:meth:`setup_figure`.

        Returns
        -------
        :py:class:`matplotlib.image.AxesImage`
            Density plot over time.

        See Also
        --------
        setup_figure : Manage basic layout.

        """

        # set image content
        implicit_history = nodes_t is None
        sample_steps = kwargs.pop("steps", None)
        if nodes_t is None:
            if hasattr(self, 'nodes_t'):
                nodes_t = self.nodes_t
            else:
                raise RuntimeError("Channel-wise state of the lattice required for flux calculation but not recorded " +
                                   "in past LGCA run, call lgca.timeevo() with keyword record=True")
        nodes_t = self._channel_counts(nodes_t, history=True)
        dens_t = nodes_t.sum(-1)
        tmax, l = dens_t.shape
        flux_t = nodes_t[..., 0].astype(int) - nodes_t[..., 1].astype(int)

        # color code flux
        rgba = np.zeros((tmax, l, 4))  # 4: RGBA, A=alpha for visibility
        rgba[dens_t > 0, -1] = 1.0
        rgba[flux_t > 0, 0] = 1.0
        rgba[flux_t < 0, 2] = 1.0
        rgba[flux_t == 0, :-1] = 0.0  # unpopulated lattice sites are white

        # create mapping for the optional color bar
        flux_code = np.zeros((tmax, l), dtype=int)
        flux_code[(dens_t > 0) & (flux_t < 0)] = 1
        flux_code[(dens_t > 0) & (flux_t == 0)] = 2
        flux_code[(dens_t > 0) & (flux_t > 0)] = 3
        cmap = colors.ListedColormap(['white', 'blue', 'black', 'red'])
        norm = colors.BoundaryNorm(np.arange(-0.5, 4, 1), cmap.N)

        # create plot
        fig, ax = self.setup_figure(tmax, **kwargs)
        plot = ax.imshow(rgba, interpolation='None', origin='upper')
        plt.xlabel(r'Lattice node $r \, (\varepsilon)$', )
        plt.ylabel(r'Time step $k \, (\tau)$')
        ax.xaxis.set_label_position('top')
        ax.xaxis.set_ticks_position('top')
        ax.xaxis.tick_top()
        if cbar:
            cax = colorbar_axes(ax, size=colorbarwidth, pad=0.1)
            mappable = cm.ScalarMappable(norm=norm, cmap=cmap)
            cbar_handle = fig.colorbar(mappable, use_gridspec=True, cax=cax)
            cbar_handle.set_ticks(range(4))
            cbar_handle.set_ticklabels(['empty', 'left', 'no flux', 'right'])
            cbar_handle.set_label('Flux direction')
            plt.sca(ax)
        times = history_steps(self, len(nodes_t), "nodes_steps", sample_steps, implicit=implicit_history)
        label_history_axis(ax, times)
        return plot



class IBLGCA_1D(IBLGCA_base, LGCA_1D):
    """
    Identity-based LGCA with volume exclusion on a 1D lattice.

    It holds all methods and attributes that are specific for a linear geometry. See :py:class:`lgca.base.LGCA_base`
    and :py:class:`lgca.base.IBLGCA_base` for the documentation of inherited attributes.

    Attributes
    ----------
    l : int
        Lattice dimension.
    xcoords : :py:class:`numpy.ndarray`
        Logical coordinates of non-border nodes starting with 0. Dimensions: ``(lgca.l,)``.

    See Also
    --------
    lgca.base.LGCA_base : Base class for LGCA with volume exclusion with geometry-independent methods and attributes.
    lgca.base.IBLGCA_base : Base class for IBLGCA with volume exclusion with geometry-independent methods and attributes.

    """

    def init_nodes(self, density, nodes=None, **kwargs):
        self.nodes = np.zeros((self.l + 2 * self.r_int, self.K), dtype=np.uint)
        if nodes is None:
            self.random_reset(density)

        else:
            self._warn_nodes_shape(nodes)
            self.nodes[self.nonborder] = nodes.astype(np.uint)
            self.apply_boundaries()

    def plot_flux(self, nodes_t=None, **kwargs):
        if nodes_t is None:
            if hasattr(self, 'nodes_t'):
                nodes_t = self.nodes_t.astype('bool')
                kwargs.setdefault("steps", getattr(self, "nodes_steps", None))
            else:
                raise RuntimeError("Channel-wise state of the lattice required for flux calculation but not recorded " +
                                   "in past LGCA run, call lgca.timeevo() with keyword record=True")

        return LGCA_1D.plot_flux(self, self._channel_counts(nodes_t), **kwargs)

    def plot_prop_spatial(self, nodes_t=None, props=None, propname=None, cmap='cividis', cbarlabel=None, cbar=True,
                          figkwargs=None, **kwargs):
        """
        Plot the mean of the cell property `propname` at every node and recorded time step.

        Parameters
        ----------
        nodes_t : :py:class:`numpy.ndarray`, optional
            Recorded nodes. Default: those of the last run (``lgca.nodes_t``).
        props : dict, optional
            Cell properties. Default: ``lgca.props``.
        propname : str, optional
            Name of the property. Default: the first one.
        cmap : str
            Matplotlib colour map.
        cbarlabel : str, optional
            Label of the colour bar. Default: the name of the property.
        cbar : bool
            Whether to draw a colour bar.
        figkwargs : dict, optional
            Keyword arguments for the figure (``setup_figure``).
        **kwargs
            Passed to ``imshow``; ``steps`` gives the time steps of `nodes_t`.
        """
        implicit_history = nodes_t is None
        sample_steps = kwargs.pop("steps", None)
        if nodes_t is None:
            nodes_t = self._recorded_nodes()

        if props is None:
            props = self.props

        if propname is None:
            propname = next(iter(props))

        tmax, l, _ = nodes_t.shape
        fig, ax = self.setup_figure(tmax, **(figkwargs or {}))
        mean_prop_t = self.calc_prop_mean(propname=propname, props=props, nodes=nodes_t)

        plot = plt.imshow(mean_prop_t, interpolation='none', aspect='equal', cmap=cmap, **kwargs)
        if cbar:
            cax = colorbar_axes(ax, size=0.3, pad=0.1)
            cbar = fig.colorbar(plot, use_gridspec=True, cax=cax)
            cbar.set_label('Property {}'.format(propname) if cbarlabel is None else cbarlabel)
        plt.sca(ax)
        times = history_steps(self, len(nodes_t), "nodes_steps", sample_steps, implicit=implicit_history)
        label_history_axis(ax, times)
        return plot



class NoVE_LGCA_1D(LGCA_1D, NoVE_LGCA_base):
    """
    1D version of an LGCA without volume exclusion.
    """

    def set_dims(self, dims=None, nodes=None, restchannels=None, capacity=None):
        """
        Set the lattice dimensions.

        Sets :py:attr:`self.l`, :py:attr:`self.K`, :py:attr:`self.dims`, :py:attr:`self.restchannels` and
        :py:attr:`self.capacity`.

        Parameters
        ----------
        dims : int or sequence of int, optional
            Lattice size.
        nodes : :py:class:`numpy.ndarray`, optional
            Initial lattice configuration; its shape then sets the dimensions.
        restchannels : int, optional
            Number of rest channels; every one is a channel of the state.
        capacity : int, optional
            Number of cells per node at which growth stops. Default: one cell per channel.
        """
        # set instance dimensions according to passed lattice
        if nodes is not None:
            try:
                self.l, self.K = nodes.shape
            except ValueError as e:
                raise ValueError("Node shape does not match the 1D geometry! Shape must be (x,channels)") from e
        # set instance dimensions according to required dimensions
        else:
            self.l, = normalize_dims(dims, 1, default=(100,))
        self.dims = self.l,
        self._set_channels(restchannels, capacity, from_nodes=nodes is not None)

    def init_nodes(self, density, nodes=None):
        """
        Initialize nodes for the instance.
        :param density: mean number of particles per node of the random start, used if no nodes are given
        :param nodes: existing lattice to use, optionally containing particles (ndarray)
        """
        # create lattice according to size specified earlier
        self.nodes = np.zeros((self.l + 2 * self.r_int, self.K), dtype=COUNT_DTYPE)
        # if no lattice given, populate randomly
        if nodes is None:
            self.random_reset(density)
        # if lattice given, populate lattice with given particles. Virtual lattice sites for boundary conditions not included
        else:
            self._warn_nodes_shape(nodes)
            self.nodes[self.r_int:-self.r_int, :] = nodes.astype(COUNT_DTYPE)
            self.apply_boundaries()

    def plot_density(self, density_t=None, figindex=None, figsize=None, cmap='hot_r', relative_max=None, cbar=True,
                     absolute_max=None, offset_t=0, offset_x=0, cbarlabel=None, species=None, ax=None, vmax='auto',
                     colorbarwidth=0.2, **kwargs):
        """
        Plot the number of particles at every node over time. X axis: 1D lattice, y axis: time.

        Parameters
        ----------
        density_t : :py:class:`numpy.ndarray`, optional
            Particle numbers over time, of shape ``(timesteps + 1,) + self.dims``, with a species axis at the end for
            several species, e.g. ``lgca.dens_t``. Default: the density recorded in the last run.
        figindex : int or str, optional
            Identifier of the figure to draw into.
        figsize : tuple of float, optional
            Figure size in inches. Default: estimated from the data.
        cmap : str or :py:class:`matplotlib.colors.Colormap`, default='hot_r'
            Colour map for the number of particles.
        vmax : int or 'auto', default='auto'
            Particle number at the end of the colour scale. ``'auto'`` is the largest one in the data, None the
            number of channels ``self.K``.
        relative_max : float, optional
            Fraction of the largest particle number at which the scale ends for ``vmax='auto'``.
        absolute_max : int, optional
            Older name of `vmax`.
        offset_t, offset_x : int, default=0
            First time step and first node to plot. A given `density_t` is not cut: it holds the data from these
            on, and `steps` gives its times.
        cbar : bool, default=True
            Whether to draw a colour bar.
        cbarlabel : str, optional
            Label of the colour bar.
        colorbarwidth : float, default=0.2
            Width of the colour bar in inches.
        species : int, optional
            For multi-species LGCA, plot only this species. By default all species are summed.
        ax : :py:class:`matplotlib.axes.Axes`, optional
            Axes to draw into.
        **kwargs
            ``steps``, the time step of each row of `density_t`; others are passed on to :py:meth:`setup_figure`.

        Returns
        -------
        :py:class:`matplotlib.image.AxesImage`
        """
        offset_t, offset_x = operator.index(offset_t), operator.index(offset_x)
        # set values for unused arguments
        implicit_history = density_t is None
        sample_steps = kwargs.pop("steps", None)
        if density_t is None:
            if hasattr(self, 'dens_t'):
                density_t = self.dens_t
            else:
                raise RuntimeError("Node-wise state of the lattice required for density plotting but not recorded " +
                                   "in past LGCA run, call lgca.timeevo with keyword recorddens=True")
        density_t = np.asarray(density_t)
        if implicit_history or species is not None or density_t.ndim != 2:  # a given one may be cut already
            density_t = select_density_history(self, density_t, species=species)
        if implicit_history:
            density_t = density_t[:, offset_x:]
            if offset_t:
                sample_steps = history_steps(self, len(density_t), "dens_steps", sample_steps,
                                             implicit=True)[offset_t:]
                density_t = density_t[offset_t:, :]
        default_figsize = estimate_figsize(density_t.T, cbar=True)

        # set up figure
        fig, ax = self.setup_figure(density_t.shape[0], figindex=figindex, figsize=figsize,
                                    default_figsize=default_figsize, ax=ax, **kwargs)
        # set up color scaling
        if absolute_max is not None:
            vmax = absolute_max
        if vmax is None:
            vmax = self.K
        elif isinstance(vmax, str) and vmax == 'auto':
            vmax = (1.0 if relative_max is None else relative_max) * density_t.max()
        max_part_per_cell = int(vmax)

        cmap = cmap_discretize(cmap, max_part_per_cell+1)
        # create plot with color bar, axis labels, title and layout
        plot = ax.imshow(density_t, interpolation='None', vmin=0, vmax=max_part_per_cell, cmap=cmap,
                            extent =[offset_x-0.5, density_t.shape[1] + offset_x-0.5,
                                     density_t.shape[0] + offset_t - 0.5, offset_t-0.5])
        loc = mticker.MaxNLocator(nbins='auto', steps=[1, 2, 5, 10], integer=True)
        ax.xaxis.set_major_locator(loc)
        loc = mticker.MaxNLocator(nbins='auto', steps=[1, 2, 5, 10], integer=True)
        ax.yaxis.set_major_locator(loc)
        if cbar:
            cax = colorbar_axes(ax, size=colorbarwidth, pad=0.1)
            cbar = colorbar_index(ncolors=max_part_per_cell + 1, cmap=cmap, use_gridspec=True, cax=cax)
            cbar.set_label(cbarlabel)
            plt.sca(ax)
        plt.xlabel(r'Lattice node $r \, (\varepsilon)$', )
        plt.ylabel(r'Time step $k \, (\tau)$')
        ax.xaxis.set_label_position('top')
        ax.xaxis.tick_top()
        times = history_steps(self, len(density_t), "dens_steps", sample_steps, implicit=implicit_history)
        label_history_axis(ax, times, offset=offset_t)
        return plot


    def nb_sum(self, qty, addCenter=False):
        """
        Calculate sum of values in neighboring lattice sites of each lattice site.

        :param qty: ndarray in which neighboring values have to be added
                  first dimension indexes lattice sites, ghost nodes included
        :param addCenter: toggle adding central value
        :return: sum as ndarray
        """
        self._check_ghosts(qty)
        sum = np.zeros(qty.shape)
        # shift to left padding 0 and add to shift to the right padding 0
        sum[:-1, ...] += qty[1:, ...]
        sum[1:, ...] += qty[:-1, ...]
        # add central value
        if addCenter:
           sum += qty
        return sum


class NoVE_IBLGCA_1D(NoVE_IBLGCA_base, NoVE_LGCA_1D):
    def propagation(self):
        """
        :return:
        """
        newnodes = get_arr_of_empty_lists(self.nodes.shape)

        # prop. to the right
        newnodes[1:, 0] = self.nodes[:-1, 0]

        # prop. to the left
        newnodes[:-1, 1] = self.nodes[1:, 1]

        # resting cells stay
        newnodes[:, 2:] = self.nodes[:, 2:]

        self.nodes = newnodes

    def apply_abc(self):
        """
        Apply absorbing boundary conditions to the 1D lattice, removing all particles at the boundaries.
        """
        self.nodes[:self.r_int] = get_arr_of_empty_lists(self.nodes[:self.r_int].shape)
        self.nodes[-self.r_int:] = get_arr_of_empty_lists(self.nodes[-self.r_int:].shape)

    def init_nodes(self, density, nodes=None):
        """Initialize NoVE identity-based 1D nodes.

        Parameters
        ----------
        density : float
            Mean number of cells per node when ``nodes`` is not supplied.
        nodes : numpy.ndarray, optional
            Custom initial state. Integer arrays are interpreted as cell counts
            per channel. Object arrays must contain lists of unique cell labels.
        """
        self.nodes = get_arr_of_empty_lists(((self.l + 2 * self.r_int, self.K)))
        if nodes is None:
            self.random_reset(density)

        elif nodes.dtype == object:
            self._warn_nodes_shape(nodes)
            self.nodes[self.nonborder] = _copy_arr_of_lists(nodes)

        else:
            self._warn_nodes_shape(nodes)
            occ = nodes.astype(int)
            self.nodes[self.nonborder] = self.convert_int_to_ib(occ)

        self.calc_max_label()

    def plot_flux(self, nodes_t=None, **kwargs):
        if nodes_t is None:
            if hasattr(self, 'nodes_t'):
                nodes_t = self.nodes_t
                kwargs.setdefault("steps", getattr(self, "nodes_steps", None))
            else:
                raise RuntimeError("Channel-wise state of the lattice required for flux calculation but not recorded " +
                                   "in past LGCA run, call lgca.timeevo() with keyword record=True")

        return LGCA_1D.plot_flux(self, self._channel_counts(nodes_t), **kwargs)

    def plot_prop_spatial(self, nodes_t=None, props=None, propname=None, cmap='cividis', cbarlabel=None, cbar=True,
                          figkwargs=None, **kwargs):
        """
        Plot the mean of the cell property `propname` at every node and recorded time step. Empty nodes are masked.

        Parameters
        ----------
        nodes_t : :py:class:`numpy.ndarray`, optional
            Recorded nodes. Default: those of the last run (``lgca.nodes_t``).
        props : dict, optional
            Cell properties. Default: ``lgca.props``.
        propname : str, optional
            Name of the property. Default: the first one.
        cmap : str
            Matplotlib colour map.
        cbarlabel : str, optional
            Label of the colour bar. Default: the name of the property.
        cbar : bool
            Whether to draw a colour bar.
        figkwargs : dict, optional
            Keyword arguments for the figure (``setup_figure``).
        **kwargs
            Passed to ``imshow``; ``steps`` gives the time steps of `nodes_t`.
        """
        implicit_history = nodes_t is None
        sample_steps = kwargs.pop("steps", None)
        if nodes_t is None:
            nodes_t = self._recorded_nodes()
        if props is None:
            props = self.props
        if propname is None:
            propname = next(iter(props))

        tmax, l, _ = nodes_t.shape
        fig, ax = self.setup_figure(tmax, **(figkwargs or {}))
        mean_prop_t = self.calc_prop_mean(propname=propname, props=props, nodes=nodes_t)

        plot = plt.imshow(mean_prop_t, interpolation='none', cmap=cmap, aspect='equal', **kwargs)
        if cbar:
            cax = colorbar_axes(ax, size=0.2, pad=0.1)
            cbar = fig.colorbar(plot, use_gridspec=True, cax=cax)
            if cbarlabel is None:
                cbar.set_label('Property {}'.format(propname))
            else:
                cbar.set_label(cbarlabel)
        plt.sca(ax)
        times = history_steps(self, len(nodes_t), "nodes_steps", sample_steps, implicit=implicit_history)
        label_history_axis(ax, times)
        return plot
