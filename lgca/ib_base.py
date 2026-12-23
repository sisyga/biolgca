# biolgca is a Python package for simulating different kinds of lattice-gas
# cellular automata (LGCA) in the biological context.
# Copyright (C) 2018-2026 Technische Universität Dresden, Germany.
# The full license notice is found in the file lgca/__init__.py.
"""Extensions to the base LGCA classes.

Provides abstract classes for identity-based models with or without
volume exclusion.
"""


import logging
from abc import ABC
from copy import copy, deepcopy

import numpy as np
from .plot_data import history_steps
from numpy import random as npr

from .base import (
    warn_user,
    LGCA_base,
    _validate_density,
    _validate_nonnegative_int,
    _validate_positive_int,
)
from .plots import _fraction, lattice_axes, muller_plot

_NO_FAMILIES = ("Family properties are not recorded by the LGCA, choose suitable interaction: families are "
                "founded by birth_death(..., new_family=True), by cells.found_families(...) in a rule of your "
                "own, and by the get_lgca interactions with mutations or track_inheritance=True.")

logger = logging.getLogger(__name__)


class IBLGCA_base(LGCA_base, ABC):
    """
    Abstract base class for identity-based LGCA with volume exclusion.

    It holds all methods and attributes that are common for all geometries.
    Cannot simulate on its own.
    If you want to use it, instantiate one of the geometry-specific derived classes.

    Parameters
    ----------
    bc : {'absorbing', 'reflecting', 'periodic'}, default='periodic'
        Boundary conditions. The ``'inflow'`` boundary is not available: cells that enter would need labels,
        traits and families of their own.

        Aliases: absorbing: ``'absorb', 'abs', 'abc'``; reflecting: ``'reflect', 'refl', 'rbc'``;
        periodic: ``'pbc'``.
    density : float, default=0.1
        If `nodes` is None, initialize lattice randomly with this particle density.
    dims : tuple or int
        Lattice dimensions. Must match with specified geometry. An integer for a 2D geometry is interpreted as
        ``(dims, dims)``.
    nodes : :py:class:`numpy.ndarray`
        Custom initial lattice configuration.
    restchannels : int, default=0
        Number of resting channels.
    propagation : bool, default=True
        Toggle whether the propagation step is executed during a timestep.
    **kwargs
        Further arguments for the initial condition and/or the interaction.

    Attributes
    ----------
    occupied : :py:class:`numpy.ndarray`
        Boolean array indicating which channels are filled in the current
        lattice state. Dimensions: ``lgca.nodes.shape``, shadow nodes included.
    props : dict
        Dictionary storing properties of individual cells indexed by their
        particle label.
    maxlabel : int
        Identifier of the highest particle label currently in use.
    family_props : dict, optional
        Dictionary storing properties of cell families if inheritance is
        tracked.
    maxfamily : int, optional
        Identifier of the highest family in :py:attr:`family_props`.
    apply_boundaries : callable
        Function implementing the boundary conditions.
    c
    cell_density : :py:class:`numpy.ndarray`
        Number of particles at each lattice node in the current LGCA state. Computed field. Includes shadow nodes
        as :py:attr:`lgca.nodes` does: ``2*lgca.r_int`` more nodes per axis than :py:attr:`lgca.dims`.
    dens_t : :py:class:`numpy.ndarray`
        Number of particles at each lattice node for all timesteps in the previous simulation, the initial state
        first. Only available after a simulation performed with ``timeevo(recorddens=True)``.
        Dimensions: ``(timesteps + 1,) + lgca.dims``.
    dims : tuple
        Lattice dimensions/size of the lattice as ``(xdim,)`` (1D LGCA) or ``(xdim, ydim)`` (2D LGCA),
        excluding shadow nodes on the border.
    interaction : callable
        Interaction rule assigned to the LGCA.
    interactions
    K : int
        Number of channels per node. Equal to ``lgca.velocitychannels + lgca.restchannels``.
    n_t : :py:class:`numpy.ndarray`
        Sum of particles in the lattice for all timesteps in the previous simulation.
        Only available after a simulation performed with ``timeevo(recordN=True)``.
        Dimensions: ``(timesteps + 1,)``.
    nodes : :py:class:`numpy.ndarray`
        State of the lattice, configuration of all channels. Dimensions: ``(lgca.l + 2*lgca.r_int, lgca.K)``
        (in 1D LGCA) or ``(lgca.lx + 2*lgca.r_int, lgca.ly + 2*lgca.r_int, lgca.K)``. Includes shadow nodes
        on all borders for implementing boundary conditions.
    nodes_t : :py:class:`numpy.ndarray`
        Full lattice configuration of non-border nodes for all timesteps in the previous simulation.
        Only available after a simulation performed with ``timeevo(record=True)``.
        Dimensions: ``(timesteps + 1,) + lgca.dims + (K,)``.
    nonborder : tuple of :py:class:`numpy.ndarray`
        Indices of non-border nodes in the :py:attr:`lgca.nodes` array as ``(x-indices,)`` (in 1D LGCA) or
        ``(x-indices, y-indices)`` (in 2D LGCA), i.e. all nodes excluding shadow nodes for boundary conditions.
        Both arrays x-indices and y-indices have the dimensions :py:attr:`lgca.dims`.
    r_int : int, default=1
        Number of layers of ghost nodes (shadow nodes) around the lattice, at least 1 to handle propagation. The
        built-in rules, ``nb_sum``, ``gradient`` and ``channel_weight`` use the nearest neighbours whatever its
        value; more layers are for interaction functions of your own that read :py:attr:`lgca.nodes` further away.
    restchannels : int
        Number of resting channels.
    velcells_t, restcells_t : :py:class:`numpy.ndarray`
        Sum of particles in velocity/rest channels, respectively, for all timesteps in the previous simulation.
        Only available after a simulation performed with the observer
        :class:`~lgca.simulation.PerTypeRecorder`.
        Dimensions: ``(timesteps + 1,) + lgca.dims``.
    velocitychannels

    See Also
    --------
    lgca.lgca_1d.IBLGCA_1D : Identity-based LGCA in a 1D geometry.
    lgca.lgca_square.IBLGCA_Square : Identity-based LGCA in a 2D square geometry.
    lgca.lgca_hex.IBLGCA_Hex : Identity-based LGCA in a 2D hexagonal geometry.

    """

    _LOCAL_ENSEMBLE_INTERACTIONS = {
        "birth",
        "birthdeath",
        "birthdeath_discrete",
        "go_and_grow",
        "go_or_grow",
        "only_propagation",
        "random_walk",
    }

    def __init__(self, nodes=None, dims=None, restchannels=0, density=0.1,
                 bc='periodic', seed=None, propagation=True, **kwargs):
        """Initialize class instance. See class docstring."""
        self._validate_kwargs(kwargs)
        self.enable_propagation = propagation
        self.r_int = _validate_positive_int(kwargs.pop("r_int", 1), "r_int")
        self.rng = npr.default_rng(seed=seed)
        # set boundary conditions, set self.apply_boundaries
        self.set_bc(bc)

        # initialize lattice
        # define self.K, self.restchannels, self.dims, self.l or self.lx and self.ly
        restchannels = _validate_nonnegative_int(restchannels, "restchannels")
        if nodes is not None:
            nodes = np.asarray(nodes)
            if nodes.dtype == bool:
                nodes = self.convert_bool_to_ib(nodes)
            else:
                if (not np.issubdtype(nodes.dtype, np.number)
                        or not np.all(np.isfinite(nodes)) or np.any(nodes < 0)
                        or np.any(nodes != np.floor(nodes))
                        or np.any(nodes >= 2 ** (np.dtype(np.uint).itemsize * 8))):
                    raise ValueError("identity nodes must contain non-negative integer labels")
                labels = nodes[nodes > 0]
                if np.unique(labels).size != labels.size:
                    raise ValueError("identity nodes must have unique positive particle labels")
        self.set_dims(dims=dims, restchannels=restchannels, nodes=nodes)
        self._validate_model_setup(nodes=nodes)
        if nodes is None:
            _validate_density(density, max_density=self.K)
        # define self.nonborder, self.xcoords, (self.ycoords), self.coord_pairs
        self.init_coords()
        # define self.init_nodes
        self.init_nodes(density=density, nodes=nodes)

        # prepare structures for identity information
        self.props = {}  # dictionary for cells' properties
        self.maxlabel = int(self.nodes.max())  # maximum particle ID

        # compute initial value of fields computed from the lattice state
        # define self.cell_density and self.occupied
        self.update_dynamic_fields()

        # set interaction rule
        self.interaction_params = {}
        # define self.interaction and potentially self.permutations, self.j, self.cij, self.si
        self.set_interaction(**kwargs)

    def _check_inflow(self):
        raise NotImplementedError("boundary 'inflow' is not implemented for identity-based models: the cells that "
                                  "enter would need labels, traits and families of their own; use 'periodic', "
                                  "'reflecting' or 'absorbing', or a model without identities")

    def update_dynamic_fields(self):
        """
        Update "fields" from the current LGCA state that store important variables to compute other dynamic steps.

        Computes :py:attr:`self.cell_density`, number of particles at each lattice node, and :py:attr:`self.occupied`,
        a boolean array that shows which channels are occupied.
        """
        self.occupied = self.nodes > 0
        self.cell_density = self.occupied.sum(-1, dtype=np.int64)  # (int32 in Pyodide otherwise)

    @staticmethod
    def convert_bool_to_ib(conf):
        """
        Convert the booleans in the lattice configuration of a classical LGCA with volume
        exclusion into unique particle identifiers.

        Parameters
        ----------
        conf : :py:class:`numpy.ndarray`
            Lattice configuration for a classical LGCA with volume exclusion.

        Returns
        -------
        :py:class:`numpy.ndarray`
            Node configuration of `conf` converted to an identity-based LGCA. Dimensions: ``conf.shape``.

        """
        conf = conf.astype(np.uint)
        conf[conf > 0] = np.arange(1, 1 + conf.sum(), dtype=np.uint)
        return conf

    def random_reset(self, density):
        """Randomly fill channels so that each node has on average ``density`` particles.

        Each channel is independently occupied with probability ``density / self.K``.

        Parameters
        ----------
        density : float
            Desired average number of particles per node.
            ``density = total_number_of_particles / number_of_nodes``.

        Raises
        ------
        ValueError
            If the cells have traits that cannot be set again for the new ones: in a model built from a
            :class:`~lgca.model.ModelSpec`, or if the interaction is a function or has one value per cell. The
            model is then unchanged.
        """
        _validate_density(density, max_density=self.K)
        self._check_cells_replaceable()
        occupied = self.rng.random(self.dims + (self.K,)) < (density / self.K)
        self.nodes[self.nonborder] = self.convert_bool_to_ib(occupied)
        self.apply_boundaries()
        self.calc_max_label()
        self._cells_replaced()

    def calc_max_label(self):
        """Set :py:attr:`self.maxlabel` to the largest label on the lattice (0 if it is empty)."""
        self.maxlabel = int(self.nodes.max()) if self.nodes.size else 0

    def _legacy_traits(self):
        """Whether the traits of the cells are those of a get_lgca interaction, which can set them again."""
        from .legacy_names import LegacyInteraction

        interaction = getattr(self, "interaction", None)
        return (isinstance(interaction, LegacyInteraction)
                and interaction._compiled is self.__dict__.get("_compiled_model"))

    def _check_cells_replaceable(self):
        """Refuse to replace the cells of a model whose traits cannot be set again, before anything changes."""
        if getattr(self, "props", None) and not self._legacy_traits():
            if self.__dict__.get("_compiled_model") is not None:
                raise ValueError("random_reset replaces all cells, but the traits and families of this model "
                                 "were set for its cells when it was built; build a new model with the "
                                 "density you want, StateSpec(density=...)")
            raise ValueError("random_reset replaces all cells, but the interaction is a function, so the new cells "
                             f"would get the traits of the old ones ({', '.join(map(str, self.props))}); set a "
                             "built-in interaction first, which gives them its traits, or remove the traits with "
                             "lgca.props.clear() and set those of the new cells afterwards")
        if getattr(self, "props", None) and self._legacy_traits():
            per_cell = [name for name, value in self.interaction_params.items()
                        if name in self.props and np.ndim(value) > 0]
            if per_cell:
                raise ValueError("random_reset replaces all cells, but the interaction has one value per cell for "
                                 f"{', '.join(per_cell)}; set the interaction with one value for all cells "
                                 "first, or build a new model")

    def _cells_replaced(self):
        """The lattice holds a new population: give it the traits and families of a new model.

        The traits and families of a model belong to its cells. A model built with
        :func:`lgca.get_lgca` sets its interaction again, which gives the new cells the initial
        traits and families of the interaction. A model built from a
        :class:`~lgca.model.ModelSpec` took them from the spec when it was built, so it is built
        again instead.
        """
        self.update_dynamic_fields()
        for name in ("family_props", "maxfamily"):  # also if the user has removed the traits
            self.__dict__.pop(name, None)
        if not getattr(self, "props", None):  # under construction, or cells without traits
            return
        if self._legacy_traits():
            self.props = {}
            parameters = dict(self.interaction_params)
            if not self.__dict__.get("_capacity_given") and parameters.get("capacity") == self.capacity:
                del parameters["capacity"]  # a default, which leaves with the interaction; not one that was given
            self.set_interaction(interaction=self.interaction.__name__, **parameters)

    def timeevo(self, timesteps=100, record=False, recordN=False, recorddens=True, showprogress=True,
                recordfampop=False, recordpertype=False):
        """
        Perform a simulation of the LGCA for `timesteps` timesteps.

        Different quantities can be recorded during the simulation, e.g. the total number of particles at each
        timestep. They are stored in LGCA attributes.

        Parameters
        ----------
        timesteps : int, default=100
            How long the simulation should be performed.
        record : bool, default=False
            Record the full lattice configuration for each timestep in :py:attr:`self.nodes_t`.
        recorddens : bool, default=True
            Record the number of particles at each lattice site for each timestep in :py:attr:`self.dens_t`.
        recordfampop : bool, default=False
            Record the population of all families for each timestep in :py:attr:`self.fam_pop_t`.
        recordN : bool, default=False
            Record the total number of particles in the lattice for each timestep in :py:attr:`self.n_t`.
        recordpertype : bool, default=False
            Record the number of particles in velocity channels/resting channels at each lattice site for
            each timestep in :py:attr:`self.velcells_t` and :py:attr:`self.restcells_t`, respectively.
        showprogress : bool, default=True
            Show a simple progress bar with a percentage of performed timesteps in the standard output.

        """
        from .simulation import (
            DensityRecorder,
            FamilyPopulationRecorder,
            NodeRecorder,
            PerTypeRecorder,
            PopulationRecorder,
            run_timeevo,
        )

        observers = []
        if record:
            observers.append(NodeRecorder())
        if recordN:
            observers.append(PopulationRecorder())
        if recorddens:
            observers.append(DensityRecorder())
        if recordfampop:
            observers.append(FamilyPopulationRecorder())
        if recordpertype:
            observers.append(PerTypeRecorder())
        run_timeevo(self, timesteps=timesteps, observers=observers, showprogress=showprogress)

    def calc_flux(self, nodes):
        """
        Calculate the flux vector for all lattice sites in `nodes`.

        The elements of the flux vectors are computed as the dot product between the LGCA's neighborhood vectors and
        the velocity channel configuration in `nodes`.

        Parameters
        ----------
        nodes : :py:class:`numpy.ndarray`
            Lattice configuration to compute the flux for. Must have more than or the same number of
            dimensions as :py:attr:`self.nodes` and ``nodes.shape[-1] >= self.velocitychannels``.
            Is typically :py:attr:`self.nodes`.

        Returns
        -------
        :py:class:`numpy.ndarray`
            Array of flux vectors at each lattice site. Dimensions: ``nodes.shape[:-1] + (len(self.c),)``.

        """
        return super().calc_flux(self._channel_counts(nodes))

    def _channel_counts(self, nodes, history=False):
        """Return channel occupancy for particle labels (0 marks an empty channel)."""
        return np.asarray(nodes) > 0

    def _prop_arguments(self, nodes=None, props=None, propname=None):
        """The defaults of the property helpers: the interior nodes, ``self.props`` and its first property."""
        if nodes is None:
            nodes = self.nodes[self.nonborder]
        if props is None:
            props = self.props
        if propname is None:
            propname = next(iter(props))
        return nodes, props, propname

    def _recorded_nodes(self):
        """The nodes recorded in the last run, for the plots of their history."""
        if not hasattr(self, 'nodes_t'):
            raise RuntimeError("Channel-wise state of the lattice required for this plot but not recorded in the "
                               "last run: call lgca.timeevo() with keyword record=True, or run the model with a "
                               "NodeRecorder")
        return self.nodes_t

    def get_prop(self, nodes=None, props=None, propname=None):
        """
        Obtain the value of property `propname` for all particles in the lattice configuration `nodes`.

        The value is drawn from the property dictionary `props` and placed in the channel that the respective particle
        resides in.

        Parameters
        ----------
        nodes : :py:class:`numpy.ndarray`, default=``self.nodes[self.nonborder]``
            Lattice configuration with particle IDs.
        propname : hashable type, default=first key in `props`
            Key for the desired property in the `props` dictionary. If `props` is the default, `propname` needs to be a
            string.
        props : dict, default=``self.props``
            Property dictionary that maps a property identifier, e.g. a name like ``'r_b'``, to a 1d array or list of
            values for this property. Indices in the list/array must reflect the ID of the particle that the value
            is associated with. The value at the 0th element is used for empty lattice sites.

        Returns
        -------
        :py:class:`numpy.ndarray`
            Lattice configuration with value for property `propname` associated to each particle instead of particle ID,
            dimensions: ``nodes.shape``.

        See Also
        --------
        calc_prop_mean : Calculate the mean of a particle property in each node.
        plot_prop_timecourse : Plot the timecourse of the mean and standard deviation of a particle property across the
            lattice.

        """
        nodes, props, propname = self._prop_arguments(nodes, props, propname)
        # get property value for each particle ID
        prop = np.array(props[propname])
        # sort property value of particles into node configuration
        proparray = prop[nodes]
        return proparray

    def calc_prop_mean(self, nodes=None, props=None, propname=None):
        """
        Calculate the mean of particle property `propname` across the lattice configuration `nodes`.

        Parameters
        ----------
        nodes : :py:class:`numpy.ndarray`, default=``self.nodes[self.nonborder]``
            Lattice configuration with particle IDs.
        propname : hashable type, default=first key in `props`
            Key for the desired property in the `props` dictionary. If `props` is the default, `propname` needs to be a
            string.
        props : dict, default=``self.props``
            Property dictionary that maps a property identifier, e.g. a name like ``'r_b'``, to a 1d array or list of
            values for this property. Indices in the list/array must reflect the ID of the particle that the value
            is associated with. The value at the 0th element is used for empty lattice sites.

        Returns
        -------
        :py:class:`numpy.ma.core.MaskedArray`
            Mean value of property `propname` among particles in each node, dimensions: ``self.dims``.

        See Also
        --------
        lgca.lgca_1d.IBLGCA_1D.plot_prop_spatial : Plot mean value of a property in all nodes over time.
        lgca.lgca_square.IBLGCA_Square.plot_prop_spatial : Plot mean value of a property in all nodes. Also used for
            hexagonal IBLGCA.

        """
        # lattice configuration
        if nodes is None:
            nodes = self.nodes[self.nonborder]

        # obtain value of property for all particles in the lattice configuration
        prop = self.get_prop(nodes=nodes, props=props, propname=propname)
        # mask out empty lattice sites
        occupied = nodes.astype(bool)
        mask = ~occupied
        prop = np.ma.array(prop, mask=mask)
        # calculate mean within each node
        mean_prop = prop.mean(-1)
        return mean_prop

    def plot_prop_timecourse(self, nodes_t=None, props=None, propname=None, figindex=None, figsize=None, ax=None,
                             **kwargs):
        """
        Plot the time course of the mean of the particle property `propname` across the lattice.

        The mean is plotted as a line with a band of one standard error of the mean (standard deviation /
        sqrt(number of cells)) on both sides.

        Parameters
        ----------
        figindex : int or str, optional
            An identifier for the figure (passed to :py:func:`matplotlib.pyplot.figure`). If it is a string, the
            figure label and the window title is set to this value.
        figsize : tuple of int or tuple of float with 2 elements, optional
            Desired figure size in inches ``(x, y)``.
        nodes_t : :py:class:`numpy.ndarray`, default=``self.nodes_t``
            Lattice configuration with particle IDs over time, first dimension: time.
        propname : hashable type, default=first key in `props`
            Key for the desired property in the `props` dictionary. If `props` is the default, `propname` needs to be a
            string.
        props : dict, default=``self.props``
            Property dictionary that maps a property identifier, e.g. a name like ``'r_b'``, to a 1d array or list of
            values for this property. Indices in the list/array must reflect the ID of the particle that the value
            is associated with. The value at the 0th element is used for empty lattice sites.
        ax : :py:class:`matplotlib.axes.Axes`, optional
            Axes to draw into, e.g. those of an earlier call to compare two curves. Default: a new figure.
        **kwargs
            Keyword arguments for :py:meth:`matplotlib.axes.Axes.plot`; ``steps`` gives the time steps of `nodes_t`.

        Returns
        -------
        line : :py:class:`matplotlib.lines.Line2D`
            Plot of the mean property over time.
        errors : :py:class:`matplotlib.collections.PolyCollection`
            Polygons of the standard error of the mean over time, in both directions.

        """
        # set lattice configuration over time
        implicit = nodes_t is None
        steps = kwargs.pop("steps", None)
        if nodes_t is None:
            nodes_t = self._recorded_nodes()
        nodes_t, props, propname = self._prop_arguments(nodes_t, props, propname)

        # get particle property values and calculate their mean and its standard error
        prop = self.get_prop(nodes=nodes_t, props=props, propname=propname)
        occupied = nodes_t.astype(bool)
        mask = 1 - occupied
        prop = np.ma.array(prop, mask=mask)
        tocollapse = tuple(range(1, prop.ndim))
        mean_prop_t = np.mean(prop, axis=tocollapse)
        std_mean_prop_t = np.std(prop, axis=tocollapse, ddof=1) / np.sqrt(np.sum(occupied, axis=tocollapse))
        tmax = nodes_t.shape[0]
        x = history_steps(self, tmax, "nodes_steps", steps, implicit=implicit)
        y = mean_prop_t
        yerr = std_mean_prop_t

        # plot
        _, ax = lattice_axes(figindex=figindex, figsize=figsize, ax=ax)
        ax.set_xlabel('$t$')
        ax.set_ylabel(str(propname))
        ax.set_title('Time course of the cell property')
        line = ax.plot(x, y, **kwargs)[0]
        errors = ax.fill_between(x, y - yerr, y + yerr, alpha=0.5, antialiased=True, interpolate=True)
        return line, errors

    def init_families(self, type='homogeneous', mutation=True):
        """
        Initialize structures to track inheritance between cells and/or cell families.

        Initializes the ``'family'`` property in :py:attr:`self.props` and, if needed, the counter
        :py:attr:`self.maxfamily` and the dictionary :py:attr:`self.family_props`. The ``'ancestor'`` and
        ``'descendants'`` properties in the latter can be used to reconstruct a family tree.

        Parameters
        ----------
        mutation : bool, default=True
            If true, mutation can occur so that offspring can have different properties and found its own family.
            The additional dictionary ``self.family_props`` and the counter ``self.maxfamily`` keep track of this.
            If false, the number of families is not supposed to increase during the simulation, so there is no family
            tree; one of an earlier interaction is removed.
        type : {'homogeneous', 'heterogeneous'}, default='homogeneous'
            Family composition for the initial population. If homogeneous, all initial cells belong to the same family
            and have the same properties. If heterogeneous, each cell that is alive founds its own family and can have
            individual properties that it passes on to its offspring; the families are numbered from 1 in the order of
            the cells' labels.

        See Also
        --------
        add_family : Add a family to the family tree after a mutation has occurred.
        muller_plot : Draw a Muller plot for a simulation timecourse.

        """
        if type not in ('homogeneous', 'heterogeneous'):
            raise ValueError(f"type must be 'homogeneous' or 'heterogeneous', got {type!r}")
        if type == 'homogeneous':
            # all cells belong to the same family; label 0 marks an empty channel
            families = [0] + [1] * self.maxlabel
            self.maxfamily = 1
        else:
            # each living cell founds its own family; labels without a cell belong to the placeholder family 0
            labels = np.sort(self._labels_alive())
            families = np.zeros(int(self.maxlabel) + 1, dtype=int)
            families[labels] = np.arange(1, len(labels) + 1)
            families = families.tolist()
            self.maxfamily = len(labels)
        self.props.update(family=families)
        # properties of families; those of an earlier interaction belong to other families
        self.__dict__.pop('family_props', None)
        if mutation:
            # family 0 is the root for implementation purposes, all initial families descend from it
            self.family_props = {'ancestor': [0] * (self.maxfamily + 1),
                                 'descendants': [list(range(1, self.maxfamily + 1))]
                                                + [[] for _ in range(self.maxfamily)]}

    def _labels_alive(self):
        """Labels of the cells at interior nodes."""
        nodes = self.nodes[self.nonborder]
        return nodes[nodes > 0].astype(np.intp)

    def calc_family_pop_alive(self):
        """
        Calculate how many cells of each family are alive.

        Returns
        -------
        :py:class:`numpy.ndarray`
            Array of family population counts indexed by family ID.

        """
        if 'family' not in self.props:
            raise RuntimeError(_NO_FAMILIES)

        cells_alive = self.nodes[self.nonborder][
            np.where(self.nodes[self.nonborder] > 0)]  # indices of live cells # nonborder needed for uniqueness
        cell_fam = np.array(self.props['family'])  # convert for indexing
        cell_fam_alive = cell_fam[cells_alive.astype(int)]  # filter family array for families of live cells
        fam_alive, fam_pop = np.unique(cell_fam_alive, return_counts=True)  # count number of cells for each family
        # transform into array with population entry for all families that ever existed
        fam_pop_array = np.zeros(self.maxfamily+1, dtype=int)
        fam_pop_array[fam_alive] = fam_pop
        return fam_pop_array
        # alternative: look up family for each live cell, then do unique on those altered nodes

    def _straighten_family_populations(self):
        """
        Utility for the :py:meth:`self.timeevo` method. Straighten out the ragged family population record over time
        (:py:attr:`self.fam_pop_t`) in the presence of mutations.

        It is ragged because new families can appear in the course of the simulation.

        """
        for pop_arr in self.fam_pop_t:
            if len(pop_arr) < self.maxfamily + 1:
                pop_arr.resize(self.maxfamily + 1, refcheck=False)
        self.fam_pop_t = np.array(self.fam_pop_t)

    def _pad_families(self, fam_pop_t):
        """
        Return `fam_pop_t` with a column for every family of the current family tree.

        Families founded after the last recorded time are not in the record. Families are numbered in the order they
        are founded, so the missing columns are the last ones.
        """
        missing = len(self.family_props['ancestor']) - fam_pop_t.shape[1]
        return np.pad(fam_pop_t, ((0, 0), (0, missing))) if missing > 0 else fam_pop_t

    @staticmethod
    def propagate_pop_to_parents(pop_t, ancestor):
        """
        Propagate family population in `pop_t` to all ancestors recorded in `ancestor`.

        Parameters
        ----------
        pop_t : :py:class:`numpy.ndarray`
            Population of each family for all timesteps, dimensions: ``(timesteps, num_families)``.
        ancestor : list
            Record of each family's parent (initially existing families have 0), length: ``num_families + 1``.

        Returns
        -------
        cum_pop_t : :py:class:`numpy.ndarray`
            Family populations over time summed up to all ancestors recursively, cum_pop_t[:, 0] holds total
            population over time.

        See Also
        --------
        muller_plot : Draw a Muller plot for a simulation timecourse.

        """
        cum_pop_t = deepcopy(pop_t)
        # turn list around to traverse tree in reverse, leverage that parents always have lower indices than children
        ancestor_reverse = np.flip(ancestor)
        indices_reverse = np.flip(np.arange(len(ancestor)))
        for ind, el in zip(indices_reverse, ancestor_reverse):
            # don't sum elements with themselves (relevant for 0)
            if ind != el:
                cum_pop_t[:, el] += cum_pop_t[:, ind]
        return cum_pop_t

    def muller_plot(self, t_start_index=None, t_slice=slice(None), prop=None, cutoff_abs=None, cutoff_rel=None,
                    **kwargs):
        """
        Draw a Muller plot from the LGCA simulation data (runtime, family tree, recorded family populations).

        The frequencies are relative to the families that are drawn: with a cutoff, the plot is blank at times at
        which none of the families above it has a cell.

        Parameters
        ----------
        cutoff_abs : int
            Exclude families that never reached this population size in absolute numbers. `cutoff_rel` takes precedence
            over `cutoff_abs`.
        cutoff_rel : float
            Exclude families that never reached this population size, expressed as a fraction of the total population.
            `cutoff_rel` takes precedence over `cutoff_abs`.
        prop : hashable type, key of the dictionary self.family_props
            Colour the area for each family according to this family property. If None, colour area according to family
            identity.
        t_slice : slice
            Which parts of the simulation time to consider for the plot.
        t_start_index : int
            First number to appear on the x axis (time).
        **kwargs
            Keyword arguments to further style the plot drawn by :py:func:`lgca.plots.muller_plot`.

        Returns
        -------
        fig : :py:class:`matplotlib.figure.Figure`
            Matplotlib figure handle.
        ax : :py:class:`matplotlib.axes.Axes`
            Muller plot axis handle.
        ret
            Handle of legend, handle of colourbar or None. The separate colourbar axis handle can be retrieved as
            ``ret.ax``.
        fc_map : callable
            Returns the colour of a family from its ID.

        """
        # prepare content arguments for plot function from LGCA data
        root_ID = 0
        self._tracks_family_tree()
        parent_list = self.family_props['ancestor']
        children_nlist = self.family_props['descendants']
        # slice and adjust time axis
        if type(t_slice) != slice:
            raise TypeError("'t_slice' must be slice object to index the time dimension")
        if not hasattr(self, 'fam_pop_t'):
            raise AttributeError(
                "LGCA simulation must have been run before with lgca.timeevo(recordfampop=True) to draw a Muller plot.")
        if cutoff_rel or cutoff_abs:
            fam_pop_t = self.filter_family_population_t(cutoff_abs=cutoff_abs, cutoff_rel=cutoff_rel)
        else:
            fam_pop_t = self.fam_pop_t
        cum_pop_t = self.propagate_pop_to_parents(self._pad_families(fam_pop_t[t_slice]), parent_list)
        timeline = history_steps(self, len(fam_pop_t), "fam_pop_steps", implicit=True)[t_slice]
        if t_start_index is not None:
            timeline = timeline - timeline[0] + t_start_index

        # choose drawing mode depending on keyword arguments
        if 'facecolour' not in kwargs:
            # colour by family identity
            if prop is None:
                kwargs['facecolour'] = 'identity'

            # colour by family property value
            else:
                prop_values = self.family_props[prop]
                if 'facecolour_map' in kwargs:
                    warn_user("If the families should be coloured according to "+str(prop) +
                          ", facecolour mapping is done by the LGCA - 'facecolour_map' ignored")
                kwargs['facecolour'] = 'property'
                kwargs['facecolour_map'] = prop_values
                if 'legend_title' not in kwargs:
                    kwargs['legend_title'] = prop
        # else: drawing mode determined by user

        # plot
        return muller_plot(root_ID, cum_pop_t, children_nlist, parent_list, timeline, **kwargs)

    def total_population_t(self, cutoff_abs=None, cutoff_rel=None):
        """
        Calculate the total population of cells at each simulation step. Requires a previous
        :py:meth:`self.timeevo` with ``recordfampop=True`` due to the filtering option.

        Parameters
        ----------
        cutoff_abs : int
            Exclude families that never reached this population size in absolute numbers. `cutoff_rel` takes precedence
            over `cutoff_abs`.
        cutoff_rel : float
            Exclude families that never reached this population size, expressed as a fraction of the total population.
            `cutoff_rel` takes precedence over `cutoff_abs`.

        Returns
        -------
        :py:class:`numpy.ndarray`
            Number of cells at each timestep, dimensions: ``timesteps+1``.

        """
        if not hasattr(self, 'fam_pop_t'):
            raise AttributeError("LGCA simulation must have been run with lgca.timeevo(recordfampop=True) before "
                                 "in order to calculate this.")
        # filter families below cutoff
        fam_pop_t = self.filter_family_population_t(cutoff_abs=cutoff_abs, cutoff_rel=cutoff_rel)
        # fam_pop_t is of shape (timesteps + 1, number of families)
        # summing of population values along the family dimension yields total population
        return fam_pop_t.sum(-1)

    def num_families_total(self):
        """
        Calculate how many families there are in total, including extinct ones.

        Returns
        -------
        int
            Number of families.

        """
        self._tracks_family_tree()
        return len(self.family_props['ancestor'])-1  # subtract placeholder 0 family

    def _tracks_family_tree(self):
        """Raise an error that says how to record families if the model has no family tree."""
        if hasattr(self, 'family_props'):
            return True
        if 'family' in getattr(self, 'props', {}):
            raise RuntimeError("This model records the family of every cell, but not which family descends from "
                               "which (init_families(mutation=False)), so it has no family tree. Found families "
                               "in the rule instead: birth_death(..., new_family=True), or "
                               "cells.found_families(...) in a rule of your own.")
        raise RuntimeError(_NO_FAMILIES)

    def num_families_total_t(self, cutoff_abs=None, cutoff_rel=None):
        """
        Calculate how many families there are in total at each timestep, including extinct ones.

        Without a cutoff, this counts every family founded up to the timestep, as :py:meth:`self.num_families_total`
        does, also one that no recorded timestep shows alive. With a cutoff, it counts those of the recorded
        families above the cutoff that were founded up to the timestep.

        Parameters
        ----------
        cutoff_abs : int
            Exclude families that never reached this population size in absolute numbers. `cutoff_rel` takes precedence
            over `cutoff_abs`.
        cutoff_rel : float
            Exclude families that never reached this population size, expressed as a fraction of the total population.
            `cutoff_rel` takes precedence over `cutoff_abs`.

        Returns
        -------
        :py:class:`numpy.ndarray`
            Number of families at each timestep, dimensions: ``timesteps+1``.

        """
        # filter families below cutoff
        fam_pop_t = self.filter_family_population_t(cutoff_abs=cutoff_abs, cutoff_rel=cutoff_rel)
        # families founded up to each recorded timestep, also those that died out before they were recorded
        founded = self.__dict__.get('_num_families_t')
        if founded is None or len(founded) != len(fam_pop_t):  # a record of one's own: the highest ID seen so far
            seen = (self.fam_pop_t > 0) * np.arange(self.fam_pop_t.shape[1])
            founded = np.maximum.accumulate(seen.max(axis=1))
        if not cutoff_rel and not cutoff_abs:
            return np.array(founded)
        kept = np.any(fam_pop_t > 0, axis=0)
        kept[0] = False  # placeholder 0 family
        return np.cumsum(kept)[founded]

    def filter_family_population_t(self, fam_pop_t=None, cutoff_abs=None, cutoff_rel=None):
        """
        Mask out families from `fam_pop_t` that never reached the given population threshold.

        Parameters
        ----------
        cutoff_abs : int
            Exclude families that never reached this population size in absolute numbers. `cutoff_rel` takes precedence
            over `cutoff_abs`.
        cutoff_rel : float
            Exclude families that never reached this population size, expressed as a fraction of the total population.
            `cutoff_rel` takes precedence over `cutoff_abs`.
        fam_pop_t : :py:class:`numpy.ndarray`, default=``self.fam_pop_t``
            Each family's population size over time, dimensions: ``(timesteps + 1, num_families + 1)``.

        Returns
        -------
        :py:class:`numpy.ndarray`
            `fam_pop_t` with all population values for too small families set to 0, dimensions: ``(timesteps + 1,
            num_families + 1)``. Original `fam_pop_t` if both cutoff parameters are None.

        """
        if fam_pop_t is None:
            if not hasattr(self, 'fam_pop_t'):
                raise AttributeError("LGCA simulation must have been run with lgca.timeevo(recordfampop=True) before "
                                     "in order to calculate this with keyword arg fam_pop_t=None.")
            fam_pop_t = self.fam_pop_t

        if cutoff_rel:
            fam_pop_t_filtered = copy(fam_pop_t)
            # calculate fraction of the total population for each family at all timesteps
            rel_fam_pop = _fraction(fam_pop_t_filtered, fam_pop_t_filtered.sum(-1, keepdims=True))
            # obtain positions of families in the array that have never reached the threshold
            small_family_pos = ~ np.any(rel_fam_pop >= cutoff_rel, axis=0)

        elif cutoff_abs:
            fam_pop_t_filtered = copy(fam_pop_t)
            # obtain positions of families in the array that have never reached the threshold
            small_family_pos = ~ np.any(fam_pop_t_filtered >= cutoff_abs, axis=0)

        else:
            return fam_pop_t

        # filter them out
        fam_pop_t_filtered[:, small_family_pos] = 0

        return fam_pop_t_filtered

    def num_families_alive(self):
        """
        Calculate how many families are alive.

        Returns
        -------
        int
            Number of families alive.

        """
        cell_fam_alive = self.list_families_alive()  # list all live family IDs
        return len(cell_fam_alive)

    def num_families_alive_t(self, cutoff_abs=None, cutoff_rel=None):
        """
        Calculate how many families have been alive at each simulation step. Requires a previous
        :py:meth:`self.timeevo` with ``recordfampop=True``.

        Parameters
        ----------
        cutoff_abs : int
            Exclude families that never reached this population size in absolute numbers. `cutoff_rel` takes precedence
            over `cutoff_abs`.
        cutoff_rel : float
            Exclude families that never reached this population size, expressed as a fraction of the total population.
            `cutoff_rel` takes precedence over `cutoff_abs`.

        Returns
        -------
        :py:class:`numpy.ndarray`
            Number of families at each timestep, dimensions: ``timesteps+1``.

        """
        if not hasattr(self, 'fam_pop_t'):
            raise AttributeError("LGCA simulation must have been run with lgca.timeevo(recordfampop=True) before "
                                 "to calculate this.")

        # filter families below cutoff
        fam_pop_t = self.filter_family_population_t(cutoff_abs=cutoff_abs, cutoff_rel=cutoff_rel)

        # fam_pop_t is of shape (timesteps + 1, number of families)
        # filter which families are alive at which timestep
        # result is an array of Booleans
        # summing along the family dimension yields the sum of living families
        return (fam_pop_t > 0).sum(-1)

    def list_families_alive(self):
        """
        Calculate which families are alive and list their IDs.

        Returns
        -------
        :py:class:`numpy.ndarray`
            Array of family IDs in ascending order.

        """
        if 'family' not in self.props:
            raise RuntimeError(_NO_FAMILIES)
        cells_alive = self.nodes[self.nonborder][
            np.where(self.nodes[self.nonborder] > 0)]  # indices of live cells # nonborder needed for uniqueness
        cell_fam = np.array(self.props['family'])  # convert for indexing
        cell_fam_alive = cell_fam[cells_alive.astype(int)]  # filter family array for families of live cells
        return np.unique(cell_fam_alive)  # remove duplicate entries

    def calc_family_generations(self):
        """
        Calculate which generation each family belongs to, i.e. how many mutations have occurred. The list is
        returned and stored in :py:attr:`self.family_props['generation']`.

        Returns
        -------
        list
            Family generations indexed by family ID, helper root family = generation 0, families at the beginning of the
            simulation = generation 1.

        """
        # one entry per family and the helper root family; a list of another length is out of date
        self._tracks_family_tree()
        ancestor = self.family_props['ancestor']
        generation = self.family_props.get('generation')
        if generation is None or len(generation) != len(ancestor):
            # a family is founded after its ancestor, so its ancestor's generation is known when its turn comes
            generation = [0] * len(ancestor)
            for fam_ID in range(1, len(ancestor)):
                generation[fam_ID] = generation[ancestor[fam_ID]] + 1
            self.family_props['generation'] = generation
        return generation

    def calc_generation_pop(self):
        """
        Calculate the current population per family generation.

        Returns
        -------
        `numpy.ndarray`
            Cell numbers per generation, indexed by generation (helper root family is generation 0, families present at
            initialization are generation 1).

        """
        # if it has not been done or is not up to date, calculate generation of each family
        self.calc_family_generations()

        # initialise result array
        max_generation = np.array(self.family_props['generation']).max()
        generations_pop = np.zeros(max_generation+1, dtype=int)

        # filter living families by generation to add their population to the right array element
        fam_pop = self.calc_family_pop_alive()
        fam_generation = np.array([self.family_props['generation'][fam_ID] for fam_ID in range(len(fam_pop))])
        for gen in range(len(generations_pop)):
            generations_pop[gen] = fam_pop[fam_generation == gen].sum()
        return generations_pop

    def calc_generation_pop_t(self, cutoff_abs=None, cutoff_rel=None):
        """
        Calculate the population per family generation at each simulation step. Requires a previous
        :py:meth:`self.timeevo` with ``recordfampop=True``.

        Parameters
        ----------
        cutoff_abs : int
            Exclude families that never reached this population size in absolute numbers. `cutoff_rel` takes precedence
            over `cutoff_abs`.
        cutoff_rel : float
            Exclude families that never reached this population size, expressed as a fraction of the total population.
            `cutoff_rel` takes precedence over `cutoff_abs`.

        Returns
        -------
        :py:class:`numpy.ndarray`
            Cell numbers per generation at each timestep (helper root family is generation 0, families present at
            initialization are generation 1). Dimensions: ``(timesteps+1, generations+1)``.

        """
        # check existence of self.fam_pop_t
        if not hasattr(self, 'fam_pop_t'):
            raise AttributeError("LGCA simulation must have been run with lgca.timeevo(recordfampop=True) before "
                                 "to calculate this.")

        # if it has not been done or is not up to date, calculate generation of each family
        self.calc_family_generations()

        # initialise result array of shape (timesteps+1,generations+1)
        max_generation = np.array(self.family_props['generation']).max()
        generations_pop_t = np.zeros((self.fam_pop_t.shape[0], max_generation + 1), dtype=int)

        # filter families with population cutoff
        fam_pop_t = self.filter_family_population_t(cutoff_abs=cutoff_abs, cutoff_rel=cutoff_rel)
        num_families = fam_pop_t.shape[1]
        # filter families by generation to add their population to the right array element
        fam_generation = np.array([self.family_props['generation'][fam_ID] for fam_ID in range(num_families)])
        for gen in range(generations_pop_t.shape[1]):
            generations_pop_t[:, gen] += fam_pop_t[:, fam_generation == gen].sum(-1)
        return generations_pop_t

    def propagate_ancestor_to_descendants(self):
        """
        Traverse family tree to find the families that were initialised in the beginning of the simulation
        ("initial ancestors") and which families descend from them, including the 2nd, 3rd, ... generations.

        Returns
        -------
        list
            Initial ancestors indexed by family ID. The helper root family and initial ancestors have 0, all others
            their ancestor's family ID.

        """
        # check if it has been calculated and is up to date
        num_families = self.num_families_total()
        if len(self.family_props.get('init_ancestor', ())) == num_families + 1:  # with the helper root family
            return self.family_props['init_ancestor']
        # if not, initialise the property and fill it
        self.family_props['init_ancestor'] = [0] * (num_families + 1)
        # check each family's ancestor, going up the tree from the root
        for fam_ID, ancestor in enumerate(self.family_props['ancestor']):
            if fam_ID == 0:
                continue
            # all initial families have ancestor == 0 - their ID is the initial ancestor of the children
            if ancestor == 0:
                anc = fam_ID
            # otherwise, propagate own initial ancestor to children
            else:
                anc = self.family_props['init_ancestor'][fam_ID]
            # propagation step
            for child_fam_ID in self.family_props['descendants'][fam_ID]:
                self.family_props['init_ancestor'][child_fam_ID] = anc

        return self.family_props['init_ancestor']

    def calc_init_families_pop(self):
        """
        Calculate the current population per family that was initialised in the beginning of the simulation
        ("initial ancestor") and its descendants.

        Returns
        -------
        init_families_pop : :py:class:`numpy.ndarray`
            Population per initial family.
        init_ancestor_IDs : :py:class:`numpy.ndarray`
            Initial family ID corresponding to each position in init_families_pop.

        """
        # calculate population per family and initial family they descend from
        fam_pop = self.calc_family_pop_alive()
        init_ancestors = np.array(self.propagate_ancestor_to_descendants())
        # clip for indexing in case a late family already died out
        init_ancestors_alive = np.resize(init_ancestors, len(fam_pop))
        # initialise
        init_ancestor_IDs = np.arange(len(init_ancestors_alive))[init_ancestors_alive == 0][1:]
        # ignore helper root family
        init_families_pop = np.zeros(len(init_ancestor_IDs), dtype=int)
        # filter living families by initial ancestor to add their population to the right array element
        for pos, init_fam in enumerate(init_ancestor_IDs):
            init_families_pop[pos] = fam_pop[init_ancestors_alive == init_fam].sum()
            # add population of ancestor itself
            init_families_pop[pos] += fam_pop[init_fam]
        return init_families_pop, init_ancestor_IDs

    def calc_init_families_pop_t(self, cutoff_abs=None, cutoff_rel=None):
        """
        Calculate the current population per family that was initialised in the beginning of the simulation
        ("initial ancestor") and its descendants at each simulation step. Requires a previous
        :py:meth:`self.timeevo` with ``recordfampop=True``.

        Parameters
        ----------
        cutoff_abs : int
            Exclude families that never reached this population size in absolute numbers. `cutoff_rel` takes precedence
            over `cutoff_abs`.
        cutoff_rel : float
            Exclude families that never reached this population size, expressed as a fraction of the total population.
            `cutoff_rel` takes precedence over `cutoff_abs`.

        Returns
        -------
        init_families_pop : :py:class:`numpy.ndarray`
            Population per initial family at each timestep, dimensions: ``(timesteps+1, num_init_families)``.
        init_ancestor_IDs : :py:class:`numpy.ndarray`
            Family ID corresponding to each position on the family dimension in `init_families_pop`.

        """
        # check existence of self.fam_pop_t
        if not hasattr(self, 'fam_pop_t'):
            raise AttributeError("LGCA simulation must have been run with lgca.timeevo(recordfampop=True) before "
                                 "to calculate this.")

        # calculate population per family and initial family they descend from
        init_ancestors = np.array(self.propagate_ancestor_to_descendants())

        # initialise
        init_ancestor_IDs = np.arange(len(init_ancestors))[init_ancestors == 0][1:]  # ignore helper root family
        init_families_pop_t = np.zeros((self.fam_pop_t.shape[0], len(init_ancestor_IDs)), dtype=int)
        # filter families with population cutoff
        fam_pop_t = self._pad_families(self.filter_family_population_t(cutoff_abs=cutoff_abs, cutoff_rel=cutoff_rel))
        # filter living families by initial ancestor to add their population to the right array element
        for pos, init_fam in enumerate(init_ancestor_IDs):
            init_families_pop_t[:, pos] = fam_pop_t[:, init_ancestors == init_fam].sum(-1)
            # add population of ancestor itself
            init_families_pop_t[:, pos] += fam_pop_t[:, init_fam]
        return init_families_pop_t, init_ancestor_IDs

    def propagate_family_prop_to_cells(self, prop):
        """
        Propagate a family property down to all cells that belong to the family. Uses contents of
        :py:attr:`self.family_props[prop]` to create a new cell property :py:attr:`self.props[prop]`

        Parameters
        ----------
        prop : str
            Key of the family property in :py:attr:`self.family_props[prop]`.

        """
        self.props[prop] = [self.family_props[prop][fam] for fam in self.props['family']]

    def add_family(self, ancestor_fam: int):
        """
        Create a new family and register it in the family tree.

        Parameters
        ----------
        ancestor_fam : int
            Family that the new one descends from.

        Warnings
        --------
        **Please do not call this unless you are writing an interaction function that deals with mutations.**

        It accesses :py:attr:`self.maxfamily` and :py:attr:`self.family_props` which do not exist if
        :py:meth:`self.init_families` has not been called in the LGCA initialization.

        """
        if not hasattr(self, 'maxfamily') or not hasattr(self, 'family_props'):
            raise RuntimeError("No family tracking initialized. If you are writing an interaction function, please:\n"
                               "1) check if it deals with mutations. If not, you don't need this method.\n"
                               "2) if so, make sure to call self.init_families(...) in self.set_interaction(...).\n"
                               "If you are not writing an interaction function, please do not call this. It will "
                               "compromise the state of your LGCA.")
        # add new family
        self.maxfamily += 1
        # register ancestor of the new family
        self.family_props['ancestor'].append(ancestor_fam)
        # record new family as child of the old one
        self.family_props['descendants'][ancestor_fam].append(self.maxfamily)
        # create empty children list for the new family
        self.family_props['descendants'].append([])


__all__ = ["IBLGCA_base"]
