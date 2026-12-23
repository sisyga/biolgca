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

import numpy as np
from numpy import random as npr

from .base import (
    LGCA_base,
    COUNT_DTYPE,
    _validate_count_nodes,
    _validate_density,
    _validate_nonnegative_int,
    _validate_positive_int,
)

logger = logging.getLogger(__name__)


class NoVE_LGCA_base(LGCA_base, ABC):
    """
    Base class for LGCA without volume exclusion.
    """

    _LOCAL_ENSEMBLE_INTERACTIONS = {
        "go_or_grow",
        "go_or_rest",
        "only_propagation",
        "random_walk",
    }

    @classmethod
    def _get_valid_kwargs(cls):
        valid = super()._get_valid_kwargs()
        valid.add("capacity")
        return valid

    def __init__(self, nodes=None, dims=None, restchannels=None, density=0.1,
                 bc='periodic', seed=None, capacity=None,
                 propagation=True, **kwargs):
        """
        Initialize class instance.
        :param nodes: :py:class:`numpy.ndarray` initial configuration set manually
        :param dims: tuple determining lattice dimensions
        :param restchannels: number of resting channels; default: one, or those of ``nodes``
        :param density: float, if nodes is None, initialize lattice randomly with this particle density
        :param bc: boundary conditions
        :param r_int: number of layers of ghost nodes
        :param propagation: execute propagation step during a timestep
        """

        self._validate_kwargs(kwargs)
        self.enable_propagation = propagation
        self.r_int = _validate_positive_int(kwargs.pop("r_int", 1), "r_int")
        self.rng = npr.default_rng(seed=seed)
        self.set_bc(bc)
        if restchannels is not None:
            restchannels = _validate_nonnegative_int(restchannels, "restchannels")
        elif nodes is None:
            restchannels = 1
        if nodes is not None:
            nodes = _validate_count_nodes(nodes)
        self.set_dims(dims=dims, restchannels=restchannels, nodes=nodes, capacity=capacity)
        self._validate_model_setup(nodes=nodes)
        if nodes is None:
            _validate_density(density)
        self.init_coords()
        self.init_nodes(density=density, nodes=nodes)
        self.update_dynamic_fields()
        self.interaction_params = {}
        self.set_interaction(**kwargs)

    def timeevo(self, timesteps=100, record=False, recordN=False, recorddens=True, showprogress=True,
                recordorderparams=False, recordpertype=False):
        from .simulation import (
            DensityRecorder,
            NodeRecorder,
            OrderParameterRecorder,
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
        if recordorderparams:
            observers.append(OrderParameterRecorder())
        if recordpertype:
            observers.append(PerTypeRecorder())
        run_timeevo(self, timesteps=timesteps, observers=observers, showprogress=showprogress)

    def random_reset(self, density):
        """Populate the lattice from a Poisson distribution with mean ``density`` per node.

        If ``capacity`` exceeds the channel count and a rest channel exists, the rest
        channel receives the share of the surplus capacity. Without a rest channel,
        particles are distributed evenly over all velocity channels, so the initial
        state carries no net flux.
        """
        _validate_density(density)
        self.nodes = _poisson_channel_populations(self, density, self.nodes.shape)
        self.apply_abc()  # walls would reflect cells drawn in the ghost nodes back into the lattice
        self.apply_boundaries()
        self.update_dynamic_fields()


    _one_rest_channel = False  # identity-based models: one rest channel, which holds any number of cells

    def _set_channels(self, restchannels=None, capacity=None, from_nodes=False):
        """Set :py:attr:`self.restchannels`, :py:attr:`self.K` and :py:attr:`self.capacity`.

        Every rest channel is a channel of the state, on every lattice; ``nodes`` (``from_nodes``, with
        :py:attr:`self.K` read from them) set their number. The capacity is ``capacity``, or one cell per channel;
        ``restchannels`` beyond those of ``nodes`` add to it, as channels would.
        """
        if from_nodes:
            if self.K < self.velocitychannels:
                raise RuntimeError('Not enough channels specified for the chosen geometry! Required: {}, provided: {}'
                                   .format(self.velocitychannels, self.K))
            self.restchannels = self.K - self.velocitychannels
        else:
            self.restchannels = restchannels or 0
        if self._one_rest_channel and self.restchannels > 1:
            raise RuntimeError(f"Only one resting channel allowed, but {self.restchannels} resting channels "
                               "specified! Identity-based models without volume exclusion have one rest channel, "
                               f"which holds any number of cells: give nodes with {self.velocitychannels + 1} "
                               "channels")
        self.K = self.velocitychannels + self.restchannels
        if capacity is None:
            capacity = self.K
            if from_nodes and restchannels:
                capacity = max(capacity, self.velocitychannels + restchannels)
        else:  # a number of cells per node; text that reads as a number is not one
            try:
                capacity = _validate_positive_int(capacity, "capacity")
            except ValueError:
                raise ValueError(f"capacity must be a positive integer, got {capacity!r}") from None
        self.capacity = capacity

    def _channel_populations(self):
        """Cells per channel, padded like ``nodes``; measures read it instead of ``nodes``."""
        return self.nodes

    def calc_entropy(self, base=None):
        """
        Calculate entropy of the lattice: that of the distribution of the numbers of cells per node.
        :param base: base of the logarithm, defaults to 2
        :return: entropy according to information theory as scalar
        """
        if base is None:
            base = 2
        # calculate relative frequencies, self.cell_density[self.nonborder].size = number of nodes
        _, freq = np.unique(self.cell_density[self.nonborder], return_counts=True)
        freq = freq / self.cell_density[self.nonborder].size
        log_val = np.divide(np.log(freq), np.log(base))
        return -np.multiply(freq, log_val).sum()

    def calc_normalized_entropy(self, base=None):
        """
        Calculate how ordered the lattice is: 1 - S/S_max, with the entropy S of :meth:`calc_entropy` and its largest
        possible value S_max = log(number of nodes).
        :param base: base of the logarithm, defaults to 2; it does not change the result
        :return: 1 if every node has the same number of cells, 0 if no two nodes do
        """
        if base is None:
            base = 2
        # calculate maximal entropy, self.cell_density[self.nonborder].size = number of nodes
        smax = - np.divide(np.log(1/self.cell_density[self.nonborder].size), np.log(base))
        if smax == 0:  # one node: its density is the only one there is, which is full order
            return 1.0
        return 1 - self.calc_entropy(base=base)/smax

    def _directions(self, populations):
        """Sum of the directions of motion (unit vectors) of the cells in ``populations``, over the channels.

        `calc_flux` sums the velocities, which are longer than 1 in the diagonal channels of the Moore lattice.
        """
        speeds = np.linalg.norm(self.c, axis=0)
        if np.allclose(speeds, 1):
            return self.calc_flux(populations)
        return np.einsum('ij,...j', self.c / speeds, populations[..., :self.velocitychannels])

    def calc_polar_alignment_parameter(self):
        """
        Calculate the polar alignment parameter.
        The polar alignment parameter is a measure for global agreement of particle orientation in the lattice.
        It is calculated as the magnitude of the sum of the directions of motion (unit vectors) of all particles
        normalized by the number of particles. Particles in rest channels have no direction and add nothing.
        :return: Polar alignment parameter of the lattice from 0 (no alignment) to 1 (complete alignment)
        """
        N = self.cell_density[self.nonborder].sum()
        if N == 0:
            return 0.0
        # calculate flux only for non-boundary nodes, result is a flux vector at each node position
        flux = self._directions(self._channel_populations()[self.nonborder])
        # Sum every particle population, including species, before the vector norm.
        axes = tuple(range(flux.ndim - 1))
        # sum fluxes up accordingly
        flux = np.sum(flux, axis=axes)
        # take Euclidean norm and normalise by number of particles
        return np.linalg.norm(flux, ord=None) / N

    def calc_mean_alignment(self):
        """
        Calculate the mean alignment measure.
        The mean alignment is a measure for local alignment of particle orientation in the lattice.
        It is calculated as the agreement in direction between the ﬂux of a lattice site and the ﬂux of the director
        field
        summed up and normalized over all lattice sites. Every moving particle counts with the unit vector of its
        direction, whatever its speed. With several species, the flux of a site is that of the
        cells of all species.

        Periodic neighbors wrap around the physical lattice, at the inflow boundary
        along y. Walls have no exterior particles and contribute zero director
        flux. The measurement never modifies particle channels or random state.

        Returns
        -------
        float
            Local alignment parameter ranging from -1 (antiparallel alignment)
            through 0 (no alignment) to 1 (parallel alignment).
        """
        N = self.cell_density[self.nonborder].sum()
        if N == 0:
            return 0.0
        # Calculate the director field
        flux = self._directions(self._channel_populations())
        # the flux of a node is that of all its cells: sum the species, as the polar alignment parameter does
        flux = flux.sum(axis=tuple(range(len(self.dims), flux.ndim - 1)))
        # # retrieve number of particles and reshape to combine with flux
        norm_factor = np.where(self.cell_density > 0, self.cell_density, 1)
        norm_factor = 1 / norm_factor
        norm_factor = norm_factor.reshape(norm_factor.shape + (1,))
        norm_factor = np.broadcast_to(norm_factor, flux.shape)
        # # normalise flux at each node with number of cells in the node
        dir_field = np.multiply(flux, norm_factor)  # max element value: 1
        # Boundary operations on particle channels are not valid for vectors.
        # Reconstruct the field halo from physical sites without touching nodes.
        dir_field = self._with_ghosts(dir_field[self.nonborder])
        # # sum fluxes over neighbours
        dir_field = self.nb_sum(dir_field)  # max element value: no. of neighbours

        # Calculate agreement between node flux and director field flux
        alignment = np.einsum('...j,...j', dir_field, flux)

        # Average over lattice
        # # also normalise director field by no. of neighbours retrospectively -
        # #  (computation on less elements if done here)
        no_neighbours = self.c.shape[-1]
        return alignment[self.nonborder].sum() / (no_neighbours * N)

def _poisson_channel_populations(lgca, density, shape):
    """Draw Poisson channel populations with mean ``density`` particles per node.

    Rest channels are the last axis entries. When ``lgca.capacity`` exceeds the
    channel count, the surplus is added to the rest channel only; with no rest
    channel every channel receives the same mean.
    """
    if lgca.restchannels > 0 and lgca.capacity > lgca.K:
        per_channel = density / lgca.capacity
        populations = lgca.rng.poisson(lam=per_channel, size=shape)
        surplus = lgca.rng.poisson(lam=per_channel * (lgca.capacity - lgca.K), size=shape[:-1])
        populations[..., -1] += surplus
        return populations.astype(COUNT_DTYPE, copy=False)
    return lgca.rng.poisson(lam=density / lgca.K, size=shape).astype(COUNT_DTYPE, copy=False)


# create a numpy universal function (ufunc) of the python function 'list'. Can be used to create an numpy array of
# empty lists if applied to an empty array
ufunclist = np.frompyfunc(list, 0, 1)
_copylist = np.frompyfunc(list, 1, 1)


__all__ = ["NoVE_LGCA_base"]
