# biolgca is a Python package for simulating different kinds of lattice-gas
# cellular automata (LGCA) in the biological context.
# Copyright (C) 2018-2026 Technische Universität Dresden, contact: simon.syga@tu-dresden.de.
# The full license notice is found in the file lgca/__init__.py.
"""
Abstract base classes. These classes define properties and structure of the LGCA
types/subclasses and specify geometry-independent LGCA behavior.
They cannot be used to simulate.

Supported LGCA types:

- classical LGCA (:py:class:`LGCA_base`)
- identity-based LGCA (:py:class:`IBLGCA_base`)
- LGCA without volume exclusion (:py:class:`NoVE_LGCA_base`)
- identity-based LGCA without volume exclusion (:py:class:`NoVE_IBLGCA_base`)
"""

import logging
from abc import ABC, abstractmethod
from copy import deepcopy
import difflib
from functools import cached_property
from math import comb


class _MissingPlotLib:
    """Placeholder object for an optional plotting library."""

    def __init__(self, name: str, install: str = "Reinstall biolgca with 'uv sync' or 'python -m pip install -e .'."):
        self._name = name
        self._install = install

    def __getattr__(self, _):
        raise ImportError(f"Plotting requires {self._name}. {self._install}")


import numpy as np

logger = logging.getLogger(__name__)

from ._warnings import warn_user  # noqa: E402  (re-exported for the model classes)

try:  # optional plotting dependencies
    import matplotlib.colors as colors
    from matplotlib import cm, pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.ticker import MaxNLocator, FuncFormatter
    from mpl_toolkits.axes_grid1 import make_axes_locatable
except ImportError:  # pragma: no cover - handled at runtime
    colors = cm = plt = ScalarMappable = MaxNLocator = FuncFormatter = make_axes_locatable = _MissingPlotLib(
        "matplotlib"
    )
from numpy import random as npr
from itertools import combinations

from lgca.plots import muller_plot, colorbar_index, cmap_discretize, estimate_figsize, get_cmap


# configure matplotlib style
# plt.style.use('default')


_VALID_CONSTRUCTOR_KWARGS = {
    "N",
    "a_max",
    "alpha",
    "bc",
    "beta",
    "density",
    "director",
    "dims",
    "drb",
    "effect",
    "fitness_increase",
    "gamma",
    "gradient",
    "include_center",
    "interaction",
    "kappa",
    "kappa_std",
    "mutation_matrix",
    "nodes",
    "p_d",
    "p_p",
    "pmut",
    "propagation",
    "r_b",
    "r_d",
    "r_int",
    "r_m",
    "restchannels",
    "s_d",
    "s_p",
    "seed",
    "std",
    "theta",
    "theta_std",
    "track_inheritance",
}


def _as_numeric_array(value, name):
    """Return a numeric array for validation and raise a clear error otherwise."""
    try:
        arr = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric.") from exc
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain finite numeric values.")
    return arr


_DIMS_SHAPE = {
    1: "one length for a 1D lattice; use geometry='square' or 'hex' for a 2D lattice",
    2: "(lx, ly) for a 2D lattice; give rest channels with restchannels=..., and use geometry='cubic' "
       "for a 3D lattice",
    3: "(lx, ly, lz) for a 3D lattice",
}


def normalize_dims(dims, ndim, default=None):
    """The size of a lattice as a tuple of ``ndim`` positive Python integers.

    Every lattice class and :class:`~lgca.model.ModelSpec` read ``dims`` through this function.

    Parameters
    ----------
    dims : int or sequence of int or None
        One integer, the length of every axis, or one integer per axis in a tuple, list or
        array. NumPy integers and whole floats such as ``50.0`` count as integers.
    ndim : int
        Number of axes of the lattice.
    default : sequence of int, optional
        The size for ``dims=None``; without it ``None`` is returned.

    Raises
    ------
    TypeError
        If ``dims`` is not a number or a sequence of numbers.
    ValueError
        If the number of entries is not ``ndim``, or an entry is not a positive integer.

    Examples
    --------
    >>> import numpy as np
    >>> normalize_dims(np.int64(6), 2), normalize_dims([6, 4.0], 2), normalize_dims(None, 1, default=(100,))
    ((6, 6), (6, 4), (100,))
    """
    if dims is None:
        return None if default is None else tuple(int(size) for size in default)
    try:
        sizes = np.asarray(dims)
    except (TypeError, ValueError):
        sizes = None
    if (sizes is None or sizes.dtype.kind not in "iuf" or sizes.ndim > 1
            or isinstance(dims, (bool, np.bool_))):
        raise TypeError(f"dims must be an integer or a sequence of {ndim} integers, got {dims!r}")
    if sizes.ndim == 0:
        sizes = np.full(ndim, sizes)
    elif len(sizes) != ndim:
        raise ValueError(f"dims must be {_DIMS_SHAPE[ndim]}; got {dims!r}")
    if not np.all(np.isfinite(sizes)) or np.any(sizes != np.floor(sizes)) or np.any(sizes < 1):
        raise ValueError(f"dims must contain positive integers, got {dims!r}")
    return tuple(int(size) for size in sizes)


def _validate_positive_int(value, name):
    """Validate a positive integer parameter and return it as ``int``."""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive integer.")
    try:
        int_value = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a positive integer.") from exc
    if int_value != value or int_value < 1:
        raise ValueError(f"{name} must be a positive integer.")
    return int_value


def _validate_nonnegative_int(value, name):
    """Validate a non-negative integer parameter and return it as ``int``."""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a non-negative integer.")
    try:
        int_value = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a non-negative integer.") from exc
    if int_value != value or int_value < 0:
        raise ValueError(f"{name} must be a non-negative integer.")
    return int_value


def _validate_probability(value, name):
    """Validate scalar or vector probabilities."""
    arr = _as_numeric_array(value, name)
    if np.any((arr < 0) | (arr > 1)):
        raise ValueError(f"{name} must be between 0 and 1.")
    return value


def _validate_nonnegative(value, name):
    """Validate scalar or vector non-negative finite values."""
    arr = _as_numeric_array(value, name)
    if np.any(arr < 0):
        raise ValueError(f"{name} must be non-negative.")
    return value


def _validate_positive(value, name):
    """Validate scalar or vector positive finite values."""
    arr = _as_numeric_array(value, name)
    if np.any(arr <= 0):
        raise ValueError(f"{name} must be positive.")
    return value


COUNT_DTYPE = np.dtype(np.int64)
"""The type of ``nodes`` of models without volume exclusion (cells per channel), however they were filled.

Signed, so that differences of counts are differences (unsigned ones wrap around, and mix with signed integers
to floats), and the type the samplers and :func:`channel_sum` work in.
"""


def _validate_count_nodes(nodes):
    """Validate numeric particle counts before conversion to the state (:data:`COUNT_DTYPE`)."""
    nodes = np.asarray(nodes)
    if (nodes.dtype.kind not in "biuf" or not np.all(np.isfinite(nodes))
            or np.any(nodes < 0) or np.any(nodes != np.floor(nodes))):
        raise ValueError("nodes must contain finite non-negative integer counts")
    limit = np.iinfo(COUNT_DTYPE).max
    if (nodes.dtype.kind == "f" and np.any(nodes >= 2.0 ** 63)
            or nodes.dtype.kind in "iu" and np.any(nodes > limit)):
        raise ValueError(f"nodes counts exceed the representable range: a channel holds at most {limit} cells")
    return nodes


def _sampling_totals(nodes):
    """Sum channel counts in the signed range required by NumPy samplers."""
    counts = _validate_count_nodes(nodes)
    limit = np.iinfo(np.int64).max
    if (counts.dtype.kind == "f" and np.any(counts >= 2**63)
            or counts.dtype.kind in "iu" and np.any(counts > limit)):
        raise ValueError("nodes population exceeds the sampler's signed int64 range")
    counts = counts.astype(np.int64)
    totals = np.zeros(counts.shape[:-1], dtype=np.int64)
    for channel in np.moveaxis(counts, -1, 0):
        if np.any(channel > limit - totals):
            raise ValueError("nodes population exceeds the sampler's signed int64 range")
        totals += channel
    return totals


def _validate_density(density, max_density=None):
    """Validate random-initialization density before it is used as a probability or rate."""
    arr = _as_numeric_array(density, "density")
    if arr.shape != ():
        raise ValueError("density must be a scalar.")
    density_value = float(arr)
    if density_value < 0:
        raise ValueError("density must be non-negative.")
    if max_density is not None and density_value > max_density:
        raise ValueError(f"density must not exceed the available channel count ({max_density}).")
    return density


def _validate_vector_field_shape(field, expected_shape, name):
    """Validate user-supplied vector fields used by chemotaxis/contact guidance."""
    arr = np.asarray(field)
    if arr.shape != expected_shape:
        raise ValueError(f"{name} must have shape {expected_shape}; got {arr.shape}.")
    return arr


def channel_sum(nodes):
    """``nodes.sum(-1)``, for booleans and signed integers as a matrix product (two to four times faster)."""
    if nodes.size > 2 ** 24 and nodes.ndim > 2 and nodes.dtype != object:  # the product makes int64 of all channels
        total = np.empty(nodes.shape[:-1], dtype=np.int64)
        for part in np.array_split(np.arange(len(nodes)), min(len(nodes), nodes.size // 2 ** 22)):
            total[part[0]:part[-1] + 1] = channel_sum(nodes[part[0]:part[-1] + 1])
        return total
    if nodes.dtype == bool:
        return nodes.view(np.uint8) @ np.ones(nodes.shape[-1], dtype=np.int64)
    if nodes.dtype == np.int64:
        return nodes @ np.ones(nodes.shape[-1], dtype=np.int64)
    return nodes.sum(-1)


def calc_nematic_tensor(v):
    """
    Given a vector field 'v', calculate the nematic tensor ``v v^T - I / d`` at each location. This tensor can be used
    to calculate transition probabilites or characterize order; it has no trace if the vectors are unit vectors.
    See https://en.wikipedia.org/wiki/Liquid_crystal#Order_parameter

    Parameters
    ----------
    v: :py:class:`numpy.ndarray`
        The last dimension holds the ``d`` components of the vectors.

    Returns
    -------
    Array of nematic tensors.
    If 'v' has shape (nx, ny, 2) then the array of tensors has the shape (nx, ny, 2, 2).
    """
    d = np.shape(v)[-1]
    return np.einsum('...i,...j->...ij', v, v) - np.eye(d)[None, ...] / d


def _generate_permutations(K: int, n: int) -> np.ndarray:
    """Generate all boolean permutations for ``K`` channels with ``n`` occupied.

    Parameters
    ----------
    K : int
        Total number of channels.
    n : int
        Number of occupied channels.

    Returns
    -------
    numpy.ndarray
        Boolean array of shape ``(C(K, n), K)`` containing all permutations.
    """
    combs = list(combinations(range(K), n))
    perms = np.zeros((len(combs), K), dtype=bool)
    for i, idx in enumerate(combs):
        perms[i, list(idx)] = True
    return perms


_MAX_PERMUTATION_CANDIDATES = 1_000_000
_MAX_LAZY_CACHE_BYTES = 64 * 1024 * 1024


class Coordinates:
    """The coordinates of the nodes of lattices with two and more dimensions, made when somebody asks for them: those of a
    large lattice take more memory than its cells."""

    def _set_nonborder(self, *axes):
        """The indices of the nodes inside the ghost layers from those along every axis. Read only: every one is stored once."""
        for name in ("coord_pairs", "xcoords", "ycoords", "zcoords"):
            vars(self).pop(name, None)
        self.nonborder = tuple(np.broadcast_to(index, tuple(map(len, axes))) for index in np.ix_(*axes))

    def _coordinates(self, axis):
        """The logical coordinate along an axis for every node, starting with 0."""
        shape = [-1 if own == axis else 1 for own in range(len(self.dims))]
        return np.broadcast_to(np.arange(self.dims[axis], dtype=float).reshape(shape), self.dims).copy()

    @cached_property
    def coord_pairs(self):
        return list(zip(*(index.flat for index in self.nonborder)))

    @cached_property
    def xcoords(self):
        return self._coordinates(0)

    @cached_property
    def ycoords(self):
        return self._coordinates(1)


class LGCA_base(ABC):
    """
    Abstract base class for classical LGCA with volume exclusion.

    It holds all methods and attributes that are common for all geometries.
    Cannot simulate on its own.
    If you want to use it, instantiate one of the geometry-specific derived classes.

    Parameters
    ----------
    bc : {'absorbing', 'reflecting', 'periodic', 'inflow'}, default='periodic'
        Boundary conditions; :py:meth:`set_bc` lists the aliases. ``'inflow'`` exists on square and hexagonal
        lattices only, in models without identities.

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
        Only available after a simulation performed with ``timeevo(recordpertype=True)``.
        Dimensions: ``(timesteps + 1,) + lgca.dims``.
    velocitychannels

    See Also
    --------
    lgca.lgca_1d.LGCA_1D : Classical LGCA in a 1D geometry.
    lgca.lgca_square.LGCA_Square : Classical LGCA in a 2D square geometry.
    lgca.lgca_hex.LGCA_Hex : Classical LGCA in a 2D hexagonal geometry.

    """

    _LOCAL_ENSEMBLE_INTERACTIONS = {
        "birth",
        "birthdeath",
        "go_and_grow",
        "go_or_grow",
        "go_or_rest",
        "only_propagation",
        "random_walk",
    }

    @property
    @abstractmethod
    def velocitychannels(self) -> int:
        """(Class attribute.) Number of velocity channels."""
        ...

    @property
    @abstractmethod
    def c(self) -> np.ndarray:
        """(Class attribute.) Array of the velocity channel vectors. Dimensions: ``(dims, lgca.velocitychannels)``,
        where dims is 1 or 2 depending on the geometry."""
        ...

    @abstractmethod
    def set_dims(self, dims=None, nodes=None, restchannels=0):
        """
        Set LGCA dimensions. In the implementation, set :py:attr:`self.K`, :py:attr:`self.restchannels`
        and :py:attr:`self.dims` to meaningful and consistent values.

        Must match what is done in :py:meth:`init_coords` and :py:meth:`init_nodes`.
        For arguments and attribute types see :py:class:`lgca.base.LGCA_base`.
        """
        ...

    @abstractmethod
    def init_coords(self):
        """
        Initialize LGCA coordinates. These are used to index the lattice nodes. In the implementation,
        set :py:attr:`self.nonborder`, :py:attr:`self.xcoords`, :py:attr:`self.ycoords`,
        and :py:attr:`self.coord_pairs` to meaningful and consistent values.

        Must match what is done in :py:meth:`set_dims` and :py:meth:`init_nodes`.
        For the attribute types see :py:class:`lgca.base.LGCA_base`.
        """
        ...

    @abstractmethod
    def init_nodes(self, density, nodes=None, **kwargs):
        """
        Initialize LGCA lattice configuration. Create the lattice and then assign particles to
        channels in the nodes. In the implementation, set :py:attr:`self.nodes`.

        Must match what is done in :py:meth:`set_dims` and :py:meth:`init_coords`.
        For arguments and attribute types see :py:class:`lgca.base.LGCA_base`.
        """
        ...

    @abstractmethod
    def gradient(self, qty):
        """
        Compute the spatial gradient of qty in lattice units.

        Parameters
        ----------
        qty : :py:class:`numpy.ndarray`
            Quantity to take the gradient of. Its leading axes are the lattice axes of :py:attr:`self.nodes`,
            ghost nodes included. If ``qty.shape == self.cell_density.shape`` the result can be indexed with the LGCA coordinates (see example).

        Returns
        -------
        :py:class:`numpy.ndarray`
            Computed gradient. Dimensions: ``qty.shape + (len(self.c),)``. If ``self`` and ``qty`` are 2D arrays,
            ``gradient(qty)[...,0]`` is the gradient in x direction and ``gradient(qty)[...,1]`` the gradient in
            y direction.

        Notes
        -----
        The gradient is the derivative with respect to physical coordinates, with a lattice spacing of one, on
        every geometry. Interaction sensitivities such as ``beta`` in aggregation therefore have the same meaning on
        all lattices. On 1D, square, cubic and Moore lattices it is computed with :py:func:`numpy.gradient` as
        central differences, with one-sided differences at the array edges. On the hexagonal lattice it is the
        neighbour sum :math:`\\sum_i c_i q(r + c_i)` divided by :math:`b/2`, which is exact for linear fields.

        For example, the gradient at position 1 of ``np.array([1, 2, 4])`` is (4 - 1)/2 = 1.5.

        Examples
        --------
        If the input quantity has the same x (and y) dimensions as the LGCA's nodes, the gradient at each node
        position can be accessed the same way as the node itself.

        >>> from lgca import get_lgca
        >>> import numpy as np
        >>> # define a square LGCA to illustrate dimensions
        >>> lgca = get_lgca(geometry='square', dims=(2,3))
        >>> lgca.nodes.shape  # (xdim, ydim, number of channels)
        (4, 5, 4)
        >>> my_qty = np.array([[0,0,0,0,0],
        ...                    [1,1,1,1,1],
        ...                    [2,2,2,3,2],
        ...                    [3,3,3,3,3]])
        >>> my_qty.shape  # (xdim, ydim)
        (4, 5)
        >>> grad = lgca.gradient(my_qty)
        >>> grad.shape  # (xdim, ydim, number of dimensions)
        (4, 5, 2)
        >>> # address like internal LGCA fields: first dimension is x (printed vertically),
        >>> # second dimension is y (printed horizontally), this can be a bit confusing
        >>> for coord in lgca.coord_pairs:
        ...     if np.any(grad[coord] > 1):
        ...         print("Gradient at index", coord, "is", grad[coord])
        Gradient at index (1, 3) is [1.5 0. ]

        The first element of the gradient holds the gradient in x direction, the second element the gradient in
        y direction. Note that ``(1, 3)`` is the index corresponding to a logical non-border coordinate ``(0, 2)``
        if there is one layer of ghost nodes (``r_int=1``). This is relevant for defining a custom field qty: Only the field values at
        non-border indices will be "felt" by the particles in the LGCA if the interaction is defined accordingly,
        but border nodes can be used to specify the field's boundary conditions.

        The gradient in x direction is 1.5 = (3 - 0)/2. In y direction it is 0 = (1 - 1)/2.

        """
        ...

    @abstractmethod
    def propagation(self):
        """
        Perform the transport step of the LGCA: Move particles through the lattice according to their velocity.

        Propagate the particles by updating :py:attr:`self.nodes`, respecting the geometry.
        Boundary conditions are enforced later by :py:meth:`apply_boundaries`.
        """
        ...

    def apply_pbc(self):
        """
        Apply periodic boundary conditions.

        Update :py:attr:`self.nodes`, using the shadow border nodes and respecting the geometry.
        """
        raise NotImplementedError("Periodic boundary conditions not yet implemented for class " +
                                  str(self.__class__)+".")

    def apply_rbc(self):
        """
        Apply reflecting boundary conditions.

        Update :py:attr:`self.nodes`, using the shadow border nodes and respecting the geometry.
        """
        raise NotImplementedError("Reflecting boundary conditions not yet implemented for class " +
                                  str(self.__class__)+".")

    def apply_abc(self):
        """
        Apply absorbing boundary conditions.

        Update :py:attr:`self.nodes`, using the shadow border nodes and respecting the geometry.
        """
        raise NotImplementedError("Absorbing boundary conditions not yet implemented for class " +
                                  str(self.__class__) + ".")

    def apply_inflowbc(self):
        """
        Apply inflow boundary conditions.

        Update :py:attr:`self.nodes`, using the shadow border nodes and respecting the geometry.

        """
        raise NotImplementedError("Inflow boundary conditions not yet implemented for class "+str(self.__class__)+".")

    def _warn_nodes_shape(self, nodes):
        """Issue warnings if ``nodes`` do not match current geometry."""
        if nodes is None:
            return
        expected = self.dims + (self.K,)
        if nodes.shape != expected:
            warn_user(f"Provided nodes have shape {nodes.shape}, expected {expected}.")

    def _ensure_bool_nodes(self, nodes):
        """Return ``nodes`` as boolean array; raise if a channel holds anything but 0 or 1 cell.

        Casting other values to bool would change the number of cells (2 becomes 1, -1 and 0.5 become 1).
        """
        nodes = np.asarray(nodes)
        if not np.isin(nodes, [0, 1]).all():
            bad = np.unique(nodes[~np.isin(nodes, [0, 1])])[:5]
            raise ValueError(
                f"nodes contain values other than 0 or 1 (e.g. {bad.tolist()}); with volume exclusion each "
                "channel holds 0 or 1 cell of each species: use 0/1 (or booleans), or volume_exclusion=False "
                "(get_lgca: ve=False) for cell counts"
            )
        return nodes.astype(bool)

    @classmethod
    def _get_valid_kwargs(cls):
        """Return keyword arguments that may be forwarded through constructors."""
        return set(_VALID_CONSTRUCTOR_KWARGS)

    @classmethod
    def _validate_kwargs(cls, kwargs):
        """Raise on unexpected forwarded kwargs before they can be silently ignored.

        With a user-defined interaction function, unknown keywords are its
        parameters and are accepted.
        """
        if callable(kwargs.get("interaction")):
            return
        unknown = sorted(set(kwargs) - cls._get_valid_kwargs())
        if not unknown:
            return

        details = []
        valid = cls._get_valid_kwargs()
        for key in unknown:
            matches = difflib.get_close_matches(key, valid, n=1)
            if matches:
                details.append(f"{key!r} (did you mean {matches[0]!r}?)")
            else:
                details.append(repr(key))
        raise TypeError(
            f"{cls.__name__}.__init__() got unexpected keyword argument(s): "
            + ", ".join(details)
        )

    def _warn_if_nonlocal_ensemble_interaction(self, interaction_name):
        if getattr(self, "enable_propagation", True):
            return
        if interaction_name in self._LOCAL_ENSEMBLE_INTERACTIONS:
            return
        warn_user("Disabling propagation is intended for local interactions only. "
            f"The interaction {interaction_name!r} may depend on neighbourhood state.")

    def __init__(self, nodes=None, dims=None, restchannels=0, density=0.1,
                 bc='periodic', seed=None, propagation=True, **kwargs):
        """Initialize class instance. See class docstring."""
        self._validate_kwargs(kwargs)
        self.enable_propagation = propagation
        self.r_int: int = _validate_positive_int(kwargs.pop("r_int", 1), "r_int")
        self.rng = npr.default_rng(seed=seed)
        # set boundary conditions, set self.apply_boundaries
        self.set_bc(bc)

        # initialize lattice
        # define self.K, self.restchannels, self.dims, self.l or self.lx and self.ly
        restchannels = _validate_nonnegative_int(restchannels, "restchannels")
        self.set_dims(dims=dims, restchannels=restchannels, nodes=nodes)
        self._validate_model_setup(nodes=nodes)
        if nodes is None:
            _validate_density(density, max_density=self.K * getattr(self, "n_species", 1))
        # define self.nonborder, self.xcoords, (self.ycoords), self.coord_pairs
        self.init_coords()
        # define self.init_nodes
        self.init_nodes(density=density, nodes=nodes, **kwargs)

        # compute initial value of fields computed from the lattice state
        # define self.cell_density
        self.update_dynamic_fields()

        # set interaction rule
        self.interaction_params = {}
        # define self.interaction and potentially self.permutations, self.j, self.cij, self.si
        self.set_interaction(**kwargs)

    def _validate_model_setup(self, nodes=None):
        """Validate dimensions and channel metadata after geometry-specific setup."""
        dims = getattr(self, "dims", None)
        if dims is None:
            raise ValueError("dims must be specified by the geometry setup.")
        for dim in dims:
            _validate_positive_int(dim, "dims")
        self.restchannels = _validate_nonnegative_int(self.restchannels, "restchannels")
        self.K = _validate_positive_int(self.K, "channels")
        if self.K < self.velocitychannels:
            raise ValueError(
                f"channels must be at least the velocity channel count ({self.velocitychannels})."
            )
        if not hasattr(self, "capacity"):  # volume exclusion: the channels of a node, for any number of species
            self.capacity = self.K
        _validate_positive(self.capacity, "capacity")
        if nodes is not None:
            self._warn_nodes_shape(nodes)

    def _validate_interaction_params(self):
        """Validate common interaction parameters that represent probabilities or positive scales."""
        probability_params = {"r_b", "r_d", "r_m", "p_d", "p_p", "pmut"}
        nonnegative_params = {"std", "kappa_std", "theta_std", "drb", "s_d", "s_p"}
        positive_params = {"a_max", "capacity"}

        for name in probability_params & self.interaction_params.keys():
            _validate_probability(self.interaction_params[name], name)
        for name in nonnegative_params & self.interaction_params.keys():
            _validate_nonnegative(self.interaction_params[name], name)
        for name in positive_params & self.interaction_params.keys():
            _validate_positive(self.interaction_params[name], name)

    def set_r_int(self, r):
        """
        Change the number of layers of ghost nodes around the lattice.

        Extended Summary
        ----------------
        This has effects on :py:attr:`self.nodes`, the coordinates and the computed fields, and on the fields of
        the model that are stored with ghost nodes. The built-in rules sense the nearest neighbours whatever the
        number of layers.

        Parameters
        ----------
        r : int
            New number of layers of ghost nodes, at least 1.

        Raises
        ------
        ValueError
            If the model has a field that cannot follow: one of a ``pde`` operator, or an array with ghost nodes
            that was given to a built-in interaction, as ``gradient`` and ``director``. The model is then
            unchanged; build it with the wanted number of layers.

        """
        r = _validate_positive_int(r, "r_int")
        if r == self.r_int:
            return
        self._check_fields_follow(r)
        fields = self._named_fields()
        old_nodes = deepcopy(self.nodes[self.nonborder])
        self.r_int = r
        self.init_coords()
        self.init_nodes(density=0, nodes=old_nodes)
        self.update_dynamic_fields()
        self._pad_fields(fields)

    def _check_fields_follow(self, r):
        """Refuse ``r`` layers of ghost nodes if a field was set up for the present number."""
        fixed = set(self.__dict__.get("_field_sides", {}))
        model = self.__dict__.get("_compiled_model")
        if model is not None:  # a user's function may read any array it was given
            from .rules import StackOperator

            def shape(value):
                try:
                    return np.shape(value)
                except ValueError:  # lists of unequal lengths
                    return ()

            given, operators = [self.interaction_params], list(model.pipeline.operators)
            for operator in operators:  # those of the stacks are added on the way
                if isinstance(operator, StackOperator):
                    given.append(operator.parameters)
                    operators += operator.operators
            padded = self.cell_density.shape
            fixed |= {name for parameters in given for name, value in parameters.items()
                      if shape(value)[:len(padded)] == padded}
        if fixed:
            raise ValueError(
                f"the number of ghost layers cannot change from {self.r_int} to {r} in this model: "
                f"{', '.join(sorted(fixed))} is set up for {self.r_int}; build a new model with "
                f"StateSpec(parameters={{'r_int': {r}}}) or get_lgca(r_int={r})")

    def _set_callable_interaction(self, kwargs):
        """Use a user-defined function as the interaction; return whether one was given.

        All keyword arguments except ``interaction`` become interaction
        parameters, so the function can read them from ``lgca.interaction_params``.
        """
        interaction = kwargs.get('interaction')
        if not callable(interaction):
            return False
        from .rules import Interaction, ReorientationCue

        if isinstance(interaction, (Interaction, ReorientationCue)):  # they are called with parameters, not a model
            entry = f"{interaction.__name__}(...)"
            if isinstance(interaction, ReorientationCue):
                entry = f"ReorientationSpec(terms=[{entry}])"
            raise TypeError(f"interaction must be a name or a function f(lgca), not the {interaction!r}; run it in a "
                            f"model built from a ModelSpec, with dynamics=InteractionPipelineSpec(operators=[{entry}])")
        self.__dict__.pop("_compiled_model", None)
        self.interaction = interaction
        self.interaction_params.update({key: value for key, value in kwargs.items() if key != 'interaction'})
        return True

    def set_interaction(self, **kwargs):
        """
        Set the interaction rule and its parameters.

        A name selects the interaction of earlier biolgca versions for this
        model family, which now runs as a stack of the rules without family
        prefix (see :mod:`lgca.legacy_names`); its parameters come from
        ``kwargs``, and :py:attr:`self.interaction_params` holds them with their
        defaults. The model then runs a compiled pipeline, as a model built
        from a :class:`~lgca.model.ModelSpec` does.

        In identity-based models some parameters are the initial value of a
        cell trait, e.g. ``r_b`` of ``'birthdeath'``. Setting the interaction gives
        all cells the given value, or the default without one, also if the
        population has evolved.

        An entry of ``self.interaction_params`` can also be changed directly, e.g.
        ``lgca.interaction_params['r_d'] = 0.1``; the next step uses it. This does
        not reach the traits of living cells, so it is the way to change a
        parameter for a population that has evolved.

        If the interaction cannot be set, e.g. because of a wrong value, the
        error is raised and the model stays as it was.

        Parameters
        ----------
        kwargs['interaction'] : str or callable, optional
            Name of the interaction, by default ``'random_walk'`` (``'dd_alignment'``
            for models of one species without volume exclusion and without
            identities). Or a function ``f(lgca)`` that updates
            ``lgca.nodes`` in place of the interaction step; it reads its
            parameters from ``lgca.interaction_params``, which receives all
            other keyword arguments. Or an interaction kept from before
            (``kept = lgca.interaction``): as its name, with the parameters it
            was set with where no others are given. The cells then keep the
            traits that are not given, and the capacity stays the one the
            model has now.
        **kwargs
            Interaction parameters.

        """
        from .legacy_names import LegacyInteraction, compile_legacy_interaction

        interaction, kept = kwargs.get("interaction"), None
        if isinstance(interaction, LegacyInteraction):  # kept from before: its name with its parameters
            interaction, kept = interaction.__name__, interaction.given_parameters(self)
        elif self._set_callable_interaction(kwargs):
            return
        compile_legacy_interaction(self, interaction, kwargs, kept)
        self._warn_if_nonlocal_ensemble_interaction(self.interaction.__name__)

    def set_bc(self, bc):
        """
        Set the boundary conditions.

        Selects a method which is called every timestep to enforce boundary conditions.
        The methods to select from are implemented in the derived classes. The chosen one is assigned to
        :py:meth:`self.apply_boundaries`.

        On a model that holds cells already, the ghost nodes of the cells and of the named fields are filled
        anew, as in a model built with this boundary; ``'inflow'`` fills the first column at once. A model
        built from a :class:`~lgca.model.ModelSpec` keeps the boundary it was built with in its ``spec``:
        change ``SpaceSpec.boundary`` and build a new model if you want to save or rerun it.

        Parameters
        ----------
        bc : {'absorbing', 'reflecting', 'periodic', 'inflow'}
            Boundary conditions. ``'inflow'`` exists on square and hexagonal lattices only, in models without
            identities.

            Aliases: absorbing: ``'absorb', 'abs', 'abc', 'fixed'``; reflecting: ``'reflect', 'refl', 'rbc',
            'no_flux', 'noflux'``; periodic: ``'pbc'``.

        Raises
        ------
        NotImplementedError
            If the model has no inflow boundary.
        ValueError
            If the name is unknown, or if a ``pde`` operator has set up its field for the boundary the model
            was built with. The model is then unchanged.

        """
        if bc in ['absorbing', 'absorb', 'abs', 'abc', 'fixed']:
            name, apply_boundaries = 'absorbing', self.apply_abc
        elif bc in ['reflecting', 'reflect', 'refl', 'rbc', 'no_flux', 'noflux']:
            name, apply_boundaries = 'reflecting', self.apply_rbc
        elif bc in ['periodic', 'pbc']:
            name, apply_boundaries = 'periodic', self.apply_pbc
        elif bc in ['inflow']:
            self._check_inflow()
            name, apply_boundaries = 'inflow', self.apply_inflowbc
        else:
            raise ValueError(
                "Unknown boundary condition {!r}. Use one of: absorbing, reflecting, periodic, inflow.".format(bc)
            )
        # the constructors set the boundary before there are cells
        changed = "cell_density" in self.__dict__ and name != self.bc
        if changed:
            fields = self._fields_for_boundary(name)
            self._clear_ghosts()  # walls take cells in the ghost nodes for cells that cross them
        self.bc = name
        self._use_boundaries(apply_boundaries)
        if changed:
            self.apply_boundaries()
            self.update_dynamic_fields()
            self._pad_fields(fields)

    def _use_boundaries(self, apply_boundaries):
        """Enforce the boundary conditions with the method ``apply_boundaries`` from now on."""
        self.apply_boundaries = apply_boundaries

    def _check_inflow(self):
        """Refuse the inflow boundary where it is not implemented, before anything changes."""
        if type(self).apply_inflowbc is LGCA_base.apply_inflowbc:
            self.apply_inflowbc()  # raises

    def _clear_ghosts(self):
        """Empty the ghost nodes."""
        self.apply_abc()

    def _named_fields(self):
        """The values on the lattice of the fields of ``StateSpec.fields`` that are stored with ghost nodes."""
        model = self.__dict__.get("_compiled_model")
        padded = self.cell_density.shape
        fields = {name: np.asarray(getattr(self, name)) for name in (model.context.fields if model else ())}
        return {name: values[self.nonborder] for name, values in fields.items()
                if values.shape[:len(padded)] == padded}

    def _pad_fields(self, fields):
        from .lattice_state import _pad_field

        for name, values in fields.items():
            setattr(self, name, _pad_field(self, name, values))

    def _with_ghosts(self, values):
        """Interior ``values`` with ghost nodes: wrapped where the lattice is periodic, 0 beyond walls."""
        from .fields import _wrapped_axes
        from .lattice_state import _pad_by_sides

        wrapped = _wrapped_axes(self)
        sides = [("periodic", "periodic") if axis in wrapped else (0, 0) for axis in range(len(self.dims))]
        return _pad_by_sides(values, sides, self.r_int)

    def _wrap_ghosts(self, axis):
        """Fill the ghost nodes at both ends of a periodic ``axis`` with the nodes at the other end."""
        nodes = np.moveaxis(self.nodes, axis, 0)  # a view
        r, size = self.r_int, self.dims[axis]
        if size >= r:
            nodes[:r] = nodes[-2 * r:-r]
            nodes[-r:] = nodes[r:2 * r]
        else:  # the ghost layers wrap around the axis more than once
            nodes[:r] = nodes[r + np.arange(-r, 0) % size]
            nodes[-r:] = nodes[r + np.arange(size, size + r) % size]

    def _check_ghosts(self, qty):
        """Refuse an array without ghost nodes, where the neighbours of a node cannot be found."""
        if np.shape(qty)[:len(self.dims)] == self.dims:
            raise ValueError(
                f"the array has the shape {self.dims} of the lattice without its ghost nodes, which hold the "
                f"neighbours of the nodes at the edge; pass an array of shape {self.cell_density.shape} such as "
                "lgca.cell_density, or use neighbor_sum, neighbor_values or gradient of LatticeState(lgca)")

    def _fields_for_boundary(self, bc):
        """The fields to pad again if the boundary changes to ``bc``; raises if a field cannot follow."""
        if not {bc, self.bc} & {"periodic", "inflow"}:
            return {}  # walls before and after: the ghost nodes of the fields stay as they are
        owned = sorted(self.__dict__.get("_field_sides", {}))
        if owned:
            raise ValueError(f"the boundary cannot change from {self.bc!r} to {bc!r} in this model: its pde "
                             f"operators have set up {', '.join(owned)} for a {self.bc} lattice; build a new "
                             f"model with SpaceSpec(boundary={bc!r})")
        return self._named_fields()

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
        # 1st+ dim: lattice sites, last dim: channels
        # dot product between c vectors and actual configuration of site
        return np.einsum('ij,...j', self.c, nodes[..., :self.velocitychannels])

    def _channel_counts(self, nodes, history=False):
        """Return the number of particles in each channel of ``nodes`` for plotting.

        ``nodes`` is one lattice state or, with ``history=True``, a time series of
        states. States without identities already store occupancy or counts. Identity-based
        classes convert labels or label lists and multi-species classes sum over
        species. Arrays that already hold counts are returned unchanged.
        """
        return np.asarray(nodes)

    @property
    def interactions(self) -> list[str]:
        """The names of the interactions ``get_lgca`` accepts for this LGCA type."""
        from .legacy_names import legacy_family, legacy_names

        from .nove_base import NoVE_LGCA_base

        return legacy_names(legacy_family(self), len(self.dims), ve=not isinstance(self, NoVE_LGCA_base),
                            n_species=getattr(self, "n_species", 1))

    def print_interactions(self):
        """Print the names of the interactions ``get_lgca`` accepts for this LGCA type."""
        print(self.interactions)

    def print_nodes(self):
        """Print the full lattice configuration, ghost nodes included.

        Every channel shows its number of cells, or in identity-based models the label of its cell (0 for an
        empty channel); without volume exclusion the list of the labels of its cells.
        """
        nodes = self.nodes
        print(nodes if nodes.dtype == object else nodes.astype(int))

    def random_reset(self, density):
        """Randomly fill channels so that each node has on average ``density`` particles.

        Each channel is independently occupied with probability ``density / self.K``.

        Parameters
        ----------
        density : float
            Desired average number of particles per node.
            ``density = total_number_of_particles / number_of_nodes``.
        """
        _validate_density(density, max_density=self.K)
        self.nodes = self.rng.random(self.nodes.shape) < (density / self.K)
        self.apply_abc()  # walls would reflect cells drawn in the ghost nodes back into the lattice
        self.apply_boundaries()
        self.update_dynamic_fields()
        # achieved density example
        # eff_dens = self.nodes[self.nonborder].sum() / self.cell_density[self.nonborder].size

    def update_dynamic_fields(self):
        """
        Update "fields" from the current LGCA state that store important variables to compute other dynamic steps.

        Computes :py:attr:`self.cell_density`, number of particles at each lattice node.
        """
        self.cell_density = channel_sum(self.nodes)

    def _validate_evolution(self):
        """Reject unsupported transport domains before any interaction runs."""
        if self.geometry == "hex" and self.bc in ("periodic", "inflow") and self.dims[1] % 2:
            raise ValueError("Hexagonal lattices that wrap around in y direction (periodic and inflow boundaries) "
                             "need an even number of rows to evolve; odd-row domains are available for static "
                             "plotting only")

    def timestep(self):
        """
        Update the state of the LGCA from time k to k+1. Includes the interaction and propagation steps.
        """
        self._validate_evolution()
        if hasattr(self, "_compiled_model"):
            from .legacy_names import LegacyInteraction

            interaction = self.interaction
            if isinstance(interaction, LegacyInteraction) and interaction._compiled is self._compiled_model:
                interaction.follow_parameters(self)  # lgca.interaction_params may have been changed
            self._compiled_model.step()
            return
        from .transaction import StepTransaction

        transaction = StepTransaction.of(self)  # a step that raises is rolled back
        try:
            transaction.begin()
            self.interaction(self)
            self.apply_boundaries()
            if getattr(self, "enable_propagation", True):
                self.propagation()
                self.apply_boundaries()
            self.update_dynamic_fields()
        except BaseException as exc:
            transaction.undo(exc)
            raise
        transaction.commit()

    def timeevo(self, timesteps=100, record=False, recordN=False, recorddens=True, showprogress=True,
                recordpertype=False):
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
        recordN : bool, default=False
            Record the total number of particles in the lattice for each timestep in :py:attr:`self.n_t`.
        recordpertype : bool, default=False
            Record the number of particles in velocity channels/resting channels at each lattice site for
            each timestep in :py:attr:`self.velcells_t` and :py:attr:`self.restcells_t`, respectively.
        showprogress : bool, default=True
            Show a simple progress bar with a percentage of performed timesteps in the standard output.

        """
        from .simulation import DensityRecorder, NodeRecorder, PerTypeRecorder, PopulationRecorder, run_timeevo

        observers = []
        if record:
            observers.append(NodeRecorder())
        if recordN:
            observers.append(PopulationRecorder())
        if recorddens:
            observers.append(DensityRecorder())
        if recordpertype:
            observers.append(PerTypeRecorder())
        run_timeevo(self, timesteps=timesteps, observers=observers, showprogress=showprogress)

    @property
    def data(self):
        """The data recorded by the last :meth:`timeevo`, by name, e.g. ``lgca.data["density"]``.

        ``lgca.data.steps("density")`` gives the recorded steps; see
        :class:`~lgca.simulation.RunData`. ``timeevo`` records the density by
        default, the nodes with ``record=True``, the population with
        ``recordN=True`` and the moving and resting cells with
        ``recordpertype=True``.
        """
        from .simulation import RunData, timeevo_hint

        return self.__dict__.get("_run_data") or RunData(hint=timeevo_hint(self))

    def calc_permutations(self):
        """
        Initialize lazy computation structures for permutations.
        Only compute permutations when actually needed.
        """
        # geometry-dependent and small; the nematic tensors of the states are computed on demand
        # (get_si_permutations), as only nematic rules read them
        # c c^T - |c|^2 I / d, without trace in any number of dimensions and for channels of any length
        d = self.c.shape[0]
        self.cij = (np.einsum('ij,kj->jik', self.c, self.c)
                    - np.einsum('ij,ij->j', self.c, self.c)[:, None, None] / d * np.eye(d))
        self._si_cache = {}
        # For geometries with many channels, use lazy computation
        if self.K > 15:  # threshold for when precomputation becomes expensive
            self._permutation_cache = {}
            self._flux_cache = {}
            self.permutations = None  # Signal that we're using lazy computation
        else:
            # Precompute all permutations for smaller geometries
            self.permutations = [_generate_permutations(self.K, n) for n in range(self.K + 1)]
            self.j = [np.dot(self.c, self.permutations[n][:, :self.velocitychannels].T) for n in range(self.K + 1)]

    def get_permutations(self, n_particles):
        """Get permutations for ``n_particles``.

        Parameters
        ----------
        n_particles : int
            Number of occupied channels.

        Returns
        -------
        numpy.ndarray
            Array of permutations for ``n_particles``.
        """
        n_particles = int(n_particles)
        if not 0 <= n_particles <= self.K:
            raise ValueError(f"n_particles must be between 0 and K={self.K}")
        try:
            return self.permutations[n_particles]
        except (AttributeError, TypeError):
            pass

        candidates = comb(self.K, n_particles)
        estimated_bytes = candidates * self.K * np.dtype(bool).itemsize
        if (
            candidates > _MAX_PERMUTATION_CANDIDATES
            or estimated_bytes > _MAX_LAZY_CACHE_BYTES
        ):
            raise ValueError(
                "combinatorial permutation request is too large: "
                f"C({self.K}, {n_particles})={candidates:,} candidates "
                f"({estimated_bytes / 1024 ** 2:.1f} MiB before derived tensors). "
                "Use a specialized non-enumerating interaction or reduce the channel count."
            )

        if not hasattr(self, "_permutation_cache"):
            self._permutation_cache = {}
        if n_particles not in self._permutation_cache:
            permutations = _generate_permutations(self.K, n_particles)
            self._store_bounded_cache(
                self._permutation_cache, n_particles, permutations
            )
        return self._permutation_cache[n_particles]

    def get_flux_permutations(self, n_particles):
        """Get flux permutations for ``n_particles``."""
        n_particles = int(n_particles)
        if not 0 <= n_particles <= self.K:
            raise ValueError(f"n_particles must be between 0 and K={self.K}")
        try:
            return self.j[n_particles]
        except (AttributeError, TypeError):
            pass

        if not hasattr(self, "_flux_cache"):
            self._flux_cache = {}
        if n_particles not in self._flux_cache:
            estimated_bytes = (
                comb(self.K, n_particles)
                * self.c.shape[0]
                * np.dtype(float).itemsize
            )
            if estimated_bytes > _MAX_LAZY_CACHE_BYTES:
                raise ValueError(
                    "derived flux permutation request exceeds the "
                    f"{_MAX_LAZY_CACHE_BYTES / 1024 ** 2:.0f} MiB cache budget"
                )
            perms = self.get_permutations(n_particles)
            flux = np.dot(self.c, perms[:, :self.velocitychannels].T)
            self._store_bounded_cache(self._flux_cache, n_particles, flux)
        return self._flux_cache[n_particles]

    def get_si_permutations(self, n_particles):
        """Get nematic tensors for all states with ``n_particles`` particles."""
        n_particles = int(n_particles)
        if not 0 <= n_particles <= self.K:
            raise ValueError(f"n_particles must be between 0 and K={self.K}")
        if not hasattr(self, "_si_cache"):
            self._si_cache = {}
        if n_particles not in self._si_cache:
            estimated_bytes = (
                comb(self.K, n_particles)
                * self.cij.shape[-2]
                * self.cij.shape[-1]
                * np.dtype(float).itemsize
            )
            if estimated_bytes > _MAX_LAZY_CACHE_BYTES:
                raise ValueError(
                    "derived tensor permutation request exceeds the "
                    f"{_MAX_LAZY_CACHE_BYTES / 1024 ** 2:.0f} MiB cache budget"
                )
            permutations = self.get_permutations(n_particles)
            tensors = np.einsum(
                "ij,jkl",
                permutations[:, : self.velocitychannels],
                self.cij,
            )
            self._store_bounded_cache(self._si_cache, n_particles, tensors)
        return self._si_cache[n_particles]

    @staticmethod
    def _store_bounded_cache(cache, key, value):
        """Store one array while keeping a lazy cache within its byte budget."""
        if value.nbytes > _MAX_LAZY_CACHE_BYTES:
            raise ValueError(
                f"lazy permutation result requires {value.nbytes / 1024 ** 2:.1f} MiB, "
                f"exceeding the {_MAX_LAZY_CACHE_BYTES / 1024 ** 2:.0f} MiB cache budget"
            )
        cached_bytes = sum(array.nbytes for array in cache.values())
        while cache and cached_bytes + value.nbytes > _MAX_LAZY_CACHE_BYTES:
            oldest_key = next(iter(cache))
            cached_bytes -= cache.pop(oldest_key).nbytes
        cache[key] = value

    def total_population(self):
        """
        Calculate the amount of particles in the lattice.

        Returns
        -------
        int
            Total population size.
        """
        return int(self.cell_density[self.nonborder].sum())

    def __repr__(self) -> str:
        """Return a concise representation for debugging."""
        geom = getattr(self, "geometry", "unknown")
        bc = getattr(self, "bc", "periodic")
        interaction = getattr(self.interaction, "__name__", str(self.interaction))
        prop_flag = getattr(self, "enable_propagation", True)
        return (
            f"{self.__class__.__name__}(geometry={geom}, dims={self.dims}, "
            f"rest={self.restchannels}, K={self.K}, r_int={self.r_int}, bc={bc}, "
            f"propagate={prop_flag}, interaction={interaction})"
        )

    def __str__(self) -> str:
        """Human readable summary of the LGCA."""
        geom = getattr(self, "geometry", "unknown")
        bc = getattr(self, "bc", "periodic")
        interaction = getattr(self.interaction, "__name__", str(self.interaction))
        capacity = getattr(self, "capacity", self.K)
        prop_mode = "ensemble" if getattr(self, "ensemble", False) else "normal"
        prop_flag = getattr(self, "enable_propagation", True)
        lines = [
            f"Model: {self.__class__.__name__}",
            f"Geometry: {geom}",
            f"Dimensions: {self.dims}",
            f"Rest channels: {self.restchannels}",
            f"Carrying capacity: {capacity}",
            f"Ghost layers (r_int): {self.r_int}",
            f"Boundary conditions: {bc}",
            f"Propagation mode: {prop_mode}",
            f"Propagation enabled: {prop_flag}",
            f"Interaction: {interaction}",
            f"Interaction parameters: {self.interaction_params}",
        ]
        return "\n".join(lines)


from .list_utils import get_arr_of_empty_lists


def __getattr__(name):
    """Lazily expose compatibility base-class reexports."""
    if name == "IBLGCA_base":
        from .ib_base import IBLGCA_base
        return IBLGCA_base
    if name == "NoVE_LGCA_base":
        from .nove_base import NoVE_LGCA_base
        return NoVE_LGCA_base
    if name == "NoVE_IBLGCA_base":
        from .nove_ib_base import NoVE_IBLGCA_base
        return NoVE_IBLGCA_base
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "LGCA_base",
    "IBLGCA_base",  # noqa: F822 - this and the next two are provided by the module __getattr__
    "NoVE_LGCA_base",  # noqa: F822
    "NoVE_IBLGCA_base",  # noqa: F822
    "calc_nematic_tensor",
    "colorbar_index",
    "cmap_discretize",
    "estimate_figsize",
    "get_arr_of_empty_lists",
    "get_cmap",
    "muller_plot",
    "np",
]
