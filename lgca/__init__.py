# biolgca is a Python package for simulating different kinds of lattice-gas
# cellular automata (LGCA) in the biological context.
# It is made available under the BSD 3-clause license (see LICENSE.txt or
# https://opensource.org/licenses/BSD-3-Clause).
# Copyright (C) 2018-2026 Technische Universität Dresden, Germany.
# Contact: simon.syga@tu-dresden.de.
"""
biolgca is a Python package for simulating lattice-gas cellular automata
(LGCA) in the biological context, following the BIO-LGCA modelling class of
Deutsch et al. [1]_.

:func:`get_lgca` returns an LGCA object of the requested type, which runs for
a number of time steps and has plotting functions for its geometry. A
:class:`~lgca.model.ModelSpec` describes a whole model as data (lattice,
state, rules, time, analysis), which :func:`~lgca.model.run_model` runs and
which can be saved as a file. The dynamics are composed from built-in rules
(:mod:`lgca.builtin_rules`) or rules of your own, written with
:func:`interaction`.

Supported are classical LGCA (volume exclusion, no identities), LGCA without
volume exclusion and identity-based LGCA with and without volume exclusion,
models with several species, and 1D, 2D square, 2D hexagonal, 3D cubic and 3D
Moore lattices.

References
----------
.. [1] Deutsch A, Nava-Sedeño JM, Syga S, Hatzikirou H (2021) BIO-LGCA: A cellular
    automaton modelling class for analysing collective cell migration.
    PLoS Comput Biol 17(6): e1009066. https://doi.org/10.1371/journal.pcbi.1009066

"""

import difflib
import importlib.metadata
import logging

import numpy as np

from ._warnings import warn_user
from typing import Tuple, Any

from .lattice_state import ContractWarning, LatticeState
from .rules import interaction, reorientation_term, stack
from .mutations import mutation_effect
from .switching import switch_cue
from .fields import reaction
from .explorer import explore
from . import builtin_rules as _builtin_rules  # noqa: F401 - registers the decorated built-in interactions
from . import fields as _fields  # noqa: F401 - registers the pde operator
from . import research_models as _research_models  # noqa: F401 - registers the research models as stacks
from . import legacy_names as _legacy_names  # noqa: F401 - registers the legacy interaction names
from . import blocks as _blocks  # noqa: F401 - registers the operators of rules made of blocks

try:
    __version__ = importlib.metadata.version("biolgca")
except importlib.metadata.PackageNotFoundError:  # a source checkout that is not installed
    __version__ = "unknown"

# the names of ``from lgca import *``; the submodules (lgca.model, lgca.simulation, ...) are imported by name
__all__ = [
    "ContractWarning",
    "LatticeState",
    "__version__",
    "explore",
    "get_lgca",
    "interaction",
    "mutation_effect",
    "reaction",
    "reorientation_term",
    "stack",
    "switch_cue",
]

# Library loggers stay silent unless the application configures logging.
logging.getLogger(__name__).addHandler(logging.NullHandler())


_VALID_KWARGS = {
    "N",
    "a_max",
    "alpha",
    "bc",
    "beta",
    "capacity",
    "density",
    "dims",
    "director",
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


def _validate_kwargs(kwargs):
    """Raise on unknown factory kwargs and suggest likely typos.

    With a user-defined interaction function, unknown keywords are its
    parameters and are accepted.
    """
    if callable(kwargs.get("interaction")):
        return
    unknown = sorted(set(kwargs) - _VALID_KWARGS)
    if not unknown:
        return

    details = []
    for key in unknown:
        matches = difflib.get_close_matches(key, _VALID_KWARGS, n=1)
        if matches:
            details.append(f"{key!r} (did you mean {matches[0]!r}?)")
        else:
            details.append(repr(key))
    raise TypeError(
        "get_lgca() got unexpected keyword argument(s): " + ", ".join(details)
    )


def _translate_dims(dims: Any, geom_key: str) -> Tuple[int, ...]:
    """Translate the user supplied ``dims`` argument to a tuple.

    Parameters
    ----------
    dims
        Dimension argument passed to :func:`get_lgca`.
    geom_key
        Canonicalized geometry identifier.

    Returns
    -------
    tuple of int
        Dimensions interpreted in the same way as in ``set_dims``.
    """
    if dims is None:
        return None
    from .base import normalize_dims

    ndim = _SPATIAL_NDIM.get(geom_key)
    if ndim is None:
        return None
    try:
        return normalize_dims(dims, ndim)
    except (TypeError, ValueError):  # the nodes give the size: dims in any other form differs from it
        return (None,) * ndim


def _warn_on_node_mismatch(nodes, dims_arg, rest_arg, density_arg, geom_key, n_species=1):
    """Warn if provided ``nodes`` are inconsistent with ``dims`` or ``restchannels``."""
    if nodes is None:
        return

    velocity_lookup = {
        'lin': 2,
        'square': 4,
        'hex': 6,
        'cubic': 6,
        'moore': 26,
    }

    dims_from_nodes = nodes.shape[:-2] if n_species > 1 else nodes.shape[:-1]
    vel = velocity_lookup.get(geom_key)
    if vel is not None:
        rest_from_nodes = nodes.shape[-1] - vel
    else:
        rest_from_nodes = None

    dims_translated = _translate_dims(dims_arg, geom_key)
    if dims_translated is not None and dims_from_nodes != tuple(dims_translated):
        warn_user(f"Provided nodes with dimensions {dims_from_nodes} override ``dims``={dims_arg}.")

    if rest_arg is not None and rest_from_nodes is not None and rest_from_nodes != rest_arg:
        warn_user(f"Provided nodes imply {rest_from_nodes} rest channels but ``restchannels``={rest_arg} was passed.")

    if density_arg is not None:
        warn_user(f"Provided nodes override ``density``={density_arg}.")


_SPATIAL_NDIM = {'lin': 1, 'square': 2, 'hex': 2, 'cubic': 3, 'moore': 3}


def _check_nodes_ndim(nodes, geom_key, n_species):
    """Return ``nodes`` with the axes the lattice class expects, or raise saying which shape is expected.

    One species may be given with its species axis, ``dims + (1, K)``, as rules see it; it is dropped.
    """
    spatial_ndim = _SPATIAL_NDIM.get(geom_key)
    if not isinstance(nodes, np.ndarray):  # nested lists of numbers
        try:
            nodes = np.asarray(nodes)
        except ValueError as exc:  # ragged: lists of labels have no rectangular shape
            raise ValueError("nodes must be an array of shape dims + (K,); give the lists of labels of an "
                             "identity-based model without volume exclusion as a NumPy array of lists "
                             "(dtype=object)") from exc
    shape = np.shape(nodes)
    if spatial_ndim is None:
        return nodes
    if n_species == 1 and len(shape) == spatial_ndim + 2 and shape[-2] == 1:
        return np.asarray(nodes)[..., 0, :]
    expected_ndim = spatial_ndim + (2 if n_species > 1 else 1)
    if len(shape) != expected_ndim:
        expected = ("dims + (n_species, K)" if n_species > 1
                    else "dims + (K,) (or dims + (n_species, K) for n_species > 1)")
        raise ValueError(
            f"nodes must have shape {expected}, with {spatial_ndim} spatial axes for the {geom_key!r} "
            f"lattice and K the number of velocity and rest channels; got shape {shape}"
        )
    return nodes




def get_lgca(geometry: str = 'hex', ib: bool = False, ve: bool = True, n_species: int = 1, **kwargs):
    """
    Build an LGCA with the specified geometry and initial conditions. Choose the correct LGCA subclass
    from the package and pass remaining keyword parameters on to it for initialization.

    Parameters
    ----------
    geometry : {'hex', 'square', 'lin', 'cubic', 'moore'}, default='hex'
        Lattice geometry. Supported are 1D, 2D square, 2D hexagonal,
        3D cubic and 3D Moore lattices.

        Aliases: 1D: ``'1D', '1d', 'linear'``; 2D square: ``'sq', 'rect', 'rectangular'``;
        2D hexagonal: ``'hexagonal', 'hx'``; 3D cubic: ``'cubic', 'cb'``;
        3D Moore: ``'moore3d'``.
    ib : bool, default=False
        If the LGCA should be identity-based (every particle can have individual properties).
    ve : bool, default=True
        If the LGCA should comply with the volume exclusion principle (only one particle per channel).
    n_species : int, default=1
        Number of species. Values greater than one select multi-species LGCA classes.
    **kwargs : dict
        Keyword arguments for dimensions, initial conditions and interaction. Used by the constructor of the LGCA subclass.

    Returns
    -------
    lgca : subclass of :py:class:`base.LGCA_base` instance
        LGCA simulator object.

    See Also
    --------
    base.LGCA_base.set_bc : Set boundary conditions. Processes `**kwargs`.
    base.LGCA_base.set_dims : Set the lattice geometry. Processes `**kwargs`.
    base.LGCA_base.init_nodes : Initialize the lattice.  Processes `**kwargs`.
    base.LGCA_base.set_interaction : Set the interaction and corresponding parameters. Processes `**kwargs`.

    Notes
    -----
    The function mediates between user and package. It picks the correct LGCA subclass
    and initializes an instance of it. Allowed types and values of keyword arguments
    for initialization may vary. Details can be found in the documentation of the subclasses.

    How to navigate: Subclasses are structured as follows (omitting geometry inheritance):

    - :py:class:`lgca.base.LGCA_base`: classical LGCA with volume exclusion
        - :py:class:`lgca.lgca_1d.LGCA_1D`
        - :py:class:`lgca.lgca_square.LGCA_Square`
        - :py:class:`lgca.lgca_hex.LGCA_Hex`
        - :py:class:`lgca.lgca_cubic.LGCA_Cubic`
        - :py:class:`lgca.lgca_3dmoore.LGCA_Moore`
    - :py:class:`lgca.ib_base.IBLGCA_base`: identity-based LGCA with volume exclusion
        - :py:class:`lgca.lgca_1d.IBLGCA_1D`
        - :py:class:`lgca.square_ext.IBLGCA_Square`
        - :py:class:`lgca.lgca_hex.IBLGCA_Hex`
        - :py:class:`lgca.cubic_ext.IBLGCA_Cubic`
        - :py:class:`lgca.lgca_3dmoore.IBLGCA_Moore`
    - :py:class:`lgca.nove_base.NoVE_LGCA_base`: LGCA without volume exclusion and without identities
        - :py:class:`lgca.lgca_1d.NoVE_LGCA_1D`
        - :py:class:`lgca.square_ext.NoVE_LGCA_Square`
        - :py:class:`lgca.lgca_hex.NoVE_LGCA_Hex`
        - :py:class:`lgca.cubic_ext.NoVE_LGCA_Cubic`
        - :py:class:`lgca.lgca_3dmoore.NoVE_LGCA_Moore`
    - :py:class:`lgca.nove_ib_base.NoVE_IBLGCA_base`: identity-based LGCA without volume exclusion
        - :py:class:`lgca.lgca_1d.NoVE_IBLGCA_1D`
        - :py:class:`lgca.square_ext.NoVE_IBLGCA_Square`
        - :py:class:`lgca.lgca_hex.NoVE_IBLGCA_Hex`
        - :py:class:`lgca.cubic_ext.NoVE_IBLGCA_Cubic`
        - :py:class:`lgca.lgca_3dmoore.NoVE_IBLGCA_Moore`
    - :py:class:`lgca.multispecies_base.MultiSpeciesLGCA_base`: LGCA with several species, without identities
        - :py:class:`lgca.ms_1d.MSLGCA_1D`
        - :py:class:`lgca.ms_square.MSLGCA_Square`
        - :py:class:`lgca.ms_hex.MSLGCA_Hex`
        - :py:class:`lgca.ms_cubic.MSLGCA_Cubic`
        - :py:class:`lgca.ms_moore.MSLGCA_Moore`
    - :py:class:`lgca.multispecies_base.MultiSpeciesNoVE_LGCA_base`: multi-species LGCA without volume exclusion
        - :py:class:`lgca.ms_1d.MSLGCA_NoVE_1D`
        - :py:class:`lgca.ms_square.MSLGCA_NoVE_Square`
        - :py:class:`lgca.ms_hex.MSLGCA_NoVE_Hex`
        - :py:class:`lgca.ms_cubic.MSLGCA_NoVE_Cubic`
        - :py:class:`lgca.ms_moore.MSLGCA_NoVE_Moore`

    Examples
    --------
    Request a classical LGCA with a hexagonal lattice and a random walk interaction.

    >>> from lgca import get_lgca
    >>> lgca = get_lgca(interaction='random_walk')

    Default values chosen for interaction parameters are logged at INFO level.
    To see them, enable logging:

    >>> import logging
    >>> logging.basicConfig(level=logging.INFO)

    Request an identity-based LGCA in a linear geometry with a birth interaction.

    >>> lgca = get_lgca(ib=True, geometry='1d', interaction='birth')

    The returned LGCA object can then be used to simulate.

    >>> # simulate for 50 timesteps
    >>> lgca.timeevo(timesteps=50)

    Use a function of the LGCA object as the interaction and pass its parameters
    as keyword arguments; they are stored in ``lgca.interaction_params``.

    >>> def random_death(lgca):
    ...     p = lgca.interaction_params['r_d']
    ...     lgca.nodes &= lgca.rng.random(lgca.nodes.shape) >= p
    >>> lgca = get_lgca(interaction=random_death, r_d=0.05)

    """
    _validate_kwargs(kwargs)
    if (not ve and not ib and n_species == 1 and "interaction" not in kwargs
            and "restchannels" not in kwargs and kwargs.get("nodes") is None):
        # The default NoVE interaction, density-dependent alignment, needs no rest channels.
        kwargs["restchannels"] = 0

    nodes = kwargs.get('nodes')
    rest_arg = kwargs.get('restchannels')
    dims_arg = kwargs.get('dims')
    density_arg = kwargs.get('density') if 'density' in kwargs else None

    geom_map = {
        '1d': 'lin',
        'lin': 'lin',
        'linear': 'lin',
        'square': 'square',
        'sq': 'square',
        'rect': 'square',
        'rectangular': 'square',
        'hex': 'hex',
        'hx': 'hex',
        'hexagonal': 'hex',
        'cubic': 'cubic',
        'cb': 'cubic',
        'moore': 'moore',
        'moore3d': 'moore',
    }

    geom_spec = geometry.lower() if isinstance(geometry, str) else geometry
    geom_key = geom_map.get(geom_spec, geom_spec)

    from .base import _validate_positive_int

    try:
        n_species = _validate_positive_int(n_species, "n_species")
    except ValueError:
        raise ValueError(f"n_species must be a positive integer, got {n_species!r}") from None
    if nodes is not None:
        nodes = _check_nodes_ndim(nodes, geom_key, n_species)
        kwargs["nodes"] = nodes
    interaction = kwargs.get("interaction")
    interaction_name = interaction.replace(" ", "_") if isinstance(interaction, str) else interaction

    if interaction_name == "excitable_medium_ms":
        if not ve:
            raise ValueError("excitable_medium_ms requires volume exclusion.")
        if n_species != 2:
            raise ValueError("excitable_medium_ms requires a multi-species LGCA with exactly two species.")
        if kwargs.get("restchannels", 0) < 1:
            raise ValueError("excitable_medium_ms requires at least one rest channel.")

    if n_species > 1:
        kwargs["n_species"] = n_species
        if ib:
            raise NotImplementedError("Multi-species identity-based LGCA is not implemented yet.")
        if ve:
            if geom_key == 'lin':
                from lgca.ms_1d import MSLGCA_1D as _Cls
            elif geom_key == 'square':
                from lgca.ms_square import MSLGCA_Square as _Cls
            elif geom_key == 'hex':
                from lgca.ms_hex import MSLGCA_Hex as _Cls
            elif geom_key == 'cubic':
                from lgca.ms_cubic import MSLGCA_Cubic as _Cls
            elif geom_key == 'moore':
                from lgca.ms_moore import MSLGCA_Moore as _Cls
            else:
                raise ValueError(
                    "Geometry specification is unknown. Try: '1d', 'lin', 'linear', 'square', 'sq', "
                    "'rect', 'rectangular', 'hex', 'hx',  'hexagonal', 'cubic', 'cb', or 'moore3d'."
                )
        else:
            if geom_key == 'lin':
                from lgca.ms_1d import MSLGCA_NoVE_1D as _Cls
            elif geom_key == 'square':
                from lgca.ms_square import MSLGCA_NoVE_Square as _Cls
            elif geom_key == 'hex':
                from lgca.ms_hex import MSLGCA_NoVE_Hex as _Cls
            elif geom_key == 'cubic':
                from lgca.ms_cubic import MSLGCA_NoVE_Cubic as _Cls
            elif geom_key == 'moore':
                from lgca.ms_moore import MSLGCA_NoVE_Moore as _Cls
            else:
                raise ValueError(
                    "Geometry specification is unknown. Try: '1d', 'lin', 'linear', 'square', 'sq', "
                    "'rect', 'rectangular', 'hex', 'hx',  'hexagonal', 'cubic', 'cb', or 'moore3d'."
                )
    elif not ve and not ib:
        if geom_key == 'lin':
            from lgca.lgca_1d import NoVE_LGCA_1D as _Cls
        elif geom_key == 'square':
            from lgca.square_ext import NoVE_LGCA_Square as _Cls
        elif geom_key == 'hex':
            from lgca.lgca_hex import NoVE_LGCA_Hex as _Cls
        elif geom_key == 'cubic':
            from lgca.cubic_ext import NoVE_LGCA_Cubic as _Cls
        elif geom_key == 'moore':
            from lgca.lgca_3dmoore import NoVE_LGCA_Moore as _Cls
        else:
            raise ValueError(
                "Geometry specification is unknown. Try: '1d', 'lin', 'linear', 'square', 'sq', "
                "'rect', 'rectangular', 'hex', 'hx',  'hexagonal', 'cubic', 'cb', or 'moore3d'."
            )
    elif ib and ve:
        if geom_key == 'lin':
            from lgca.lgca_1d import IBLGCA_1D as _Cls
        elif geom_key == 'square':
            from lgca.square_ext import IBLGCA_Square as _Cls
        elif geom_key == 'hex':
            from lgca.lgca_hex import IBLGCA_Hex as _Cls
        elif geom_key == 'cubic':
            from lgca.cubic_ext import IBLGCA_Cubic as _Cls
        elif geom_key == 'moore':
            from lgca.lgca_3dmoore import IBLGCA_Moore as _Cls
        else:
            raise ValueError(
                "Geometry specification is unknown. Try: '1d', 'lin', 'linear', 'square', 'sq', "
                "'rect', 'rectangular', 'hex', 'hx',  'hexagonal', 'cubic', 'cb', or 'moore3d'."
            )
    elif not ve and ib:
        if geom_key == 'lin':
            from lgca.lgca_1d import NoVE_IBLGCA_1D as _Cls
        elif geom_key == 'square':
            from lgca.square_ext import NoVE_IBLGCA_Square as _Cls
        elif geom_key == 'hex':
            from lgca.lgca_hex import NoVE_IBLGCA_Hex as _Cls
        elif geom_key == 'cubic':
            from lgca.cubic_ext import NoVE_IBLGCA_Cubic as _Cls
        elif geom_key == 'moore':
            from lgca.lgca_3dmoore import NoVE_IBLGCA_Moore as _Cls
        else:
            raise ValueError(
                "Geometry specification is unknown. Try: '1d', 'lin', 'linear', 'square', 'sq', "
                "'rect', 'rectangular', 'hex', 'hx',  'hexagonal', 'cubic', 'cb', or 'moore3d'."
            )
    else:
        if geom_key == 'lin':
            from lgca.lgca_1d import LGCA_1D as _Cls
        elif geom_key == 'square':
            from lgca.lgca_square import LGCA_Square as _Cls
        elif geom_key == 'hex':
            from lgca.lgca_hex import LGCA_Hex as _Cls
        elif geom_key == 'cubic':
            from lgca.lgca_cubic import LGCA_Cubic as _Cls
        elif geom_key == 'moore':
            from lgca.lgca_3dmoore import LGCA_Moore as _Cls
        else:
            raise ValueError(
                "Geometry specification is unknown. Try: '1d', 'lin', 'linear', 'square', 'sq', "
                "'rect', 'rectangular', 'hex', 'hx',  'hexagonal', 'cubic', 'cb', or 'moore3d'."
            )

    lgca = _Cls(**kwargs)
    _warn_on_node_mismatch(nodes, dims_arg, rest_arg, density_arg, geom_key, n_species)
    return lgca
