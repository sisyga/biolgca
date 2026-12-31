"""Fields: reaction–diffusion equations on the lattice, coupled to the cells.

A field is a named array of ``StateSpec.fields``, one value per node, such as
the concentration of oxygen or of a chemoattractant. The pipeline operator
``pde`` updates one field by one LGCA time step of

.. math::

    \\partial_t c = D \\Delta c - \\nabla \\cdot (v c) + P(x) - L(x)\\, c,

where ``D`` is the diffusion coefficient, ``v`` the advection velocity, ``P``
the production per node and step (a constant, a map, and secretion by cells)
and ``L`` the loss rate (decay and uptake by cells). Parameters are in lattice
units per LGCA step: ``D`` in nodes² per step, ``v`` in nodes per step, rates
per step.

The Laplacian uses the neighbourhood of the cells,
``Δc(x) ≈ w Σ_i (c(x + c_i) − c(x))`` over the velocity channels ``c_i`` with
``w = 2d / Σ_i |c_i|²``, exact for quadratic functions on every lattice. It is
assembled once per model as a sparse matrix. Advection is upwinded along the
same channels.

The field keeps its place as an attribute of the model, with ghost nodes filled
according to its boundary condition after every update, so the cues that read
fields (``chemotaxis``, the ``field`` and ``gradient`` cues of
:mod:`lgca.switching`, ``state.field``) see the updated values.

Examples
--------
Cells that secrete a signal, which diffuses and decays:

>>> from lgca.fields import PDESpec
>>> signal = PDESpec(field="signal", diffusion=1.0, decay=0.1, cells=[{"production": 0.5}])
>>> signal.parameters["cells"]
[{'production': 0.5}]
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import inspect
import threading
from collections.abc import Mapping, Sequence
from math import isfinite, prod
from numbers import Integral, Real
from typing import Any, ClassVar, NamedTuple

import numpy as np
import scipy.sparse as sp
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.sparse import linalg as spla

from ._warnings import warn_user
from .lattice_state import LatticeState, _pad_by_sides, _species_indices, channel_mask
from .regular import outline
from .operator_base import (
    _COPYING_TEMPLATES,
    FieldOperator,
    ParameterSpec,
    PluginInfo,
    array_defaults,
    read_only,
)
from .operator_registry import register_function, reserved_parameters
from .plugins import _law_for_kind, register_plugin
from .provenance import source_hash

__all__ = ["FieldSolverError", "PDEOperator", "PDESpec", "laplacian", "list_reactions", "reaction"]

SOLVERS = ("explicit", "implicit", "steady")
_EXPLICIT_METHODS = ("RK23", "RK45", "DOP853", "BDF", "Radau")
_SOLVER_OPTIONS = {
    "explicit": {"method": "RK45", "rtol": 1e-4, "atol": None, "warn_evaluations": 200},
    "implicit": {"substeps": 1, "backend": "auto", "rtol": 1e-6, "max_iterations": None, "nonlinear": "newton"},
    "steady": {"backend": "auto", "rtol": 1e-6, "max_iterations": None, "nonlinear": "newton"},
}
# the default of max_iterations: Newton's method took up to 30 for steep saturating uptake (n > 1, K of 1 %
# of the field), where it starts with shortened steps
_MAX_ITERATIONS = {"newton": 50, "picard": 20}
# the default of the explicit solver's atol: at most _ATOL, and at most _RELATIVE_ATOL of the largest value that
# the field has had. The explicit methods leave noise of the size of atol, and setting its negative half to 0
# creates field: up to 3 % in 100 steps of diffusion with atol 1e-4 of the largest value, below 1e-6 with 1e-5
_ATOL = 1e-6
_RELATIVE_ATOL = 1e-5
_BACKENDS = ("auto", "direct", "cg", "amg")
_NONLINEAR = ("newton", "picard")
# without pyamg, the steady solver factors matrices of up to this many nodes (in 3D only constant ones) and
# iterates above
_DIRECT_LIMIT = 20_000
# by the number of dimensions, "auto" factors a constant matrix once on lattices of up to this many nodes;
# the fill-in of sparse LU grows with the dimension (about 10^7 entries and 1 s at 10^6 nodes in 1D, 10^5
# in 2D and 8000 in 3D), and above these sizes an implicit step is faster with CG. A steady matrix is
# ill-conditioned: reusing its factors beats multigrid iterations in every step up to _DIRECT_LIMIT.
_FACTOR_LIMIT = {1: 1_000_000, 2: 100_000, 3: 6_000}
# a nonlinear solve that stops within this factor of its tolerance is slow, not wrong: warn and use it
_SLOW_CONVERGENCE_FACTOR = 1e3
# Newton's method: the line search halves the step down to _MIN_STEP (small, as a step of the size of the field
# may have to end near a saturation constant orders of magnitude below) until the residual falls by the
# fraction _ARMIJO of the step; a correction is solved to a relative tolerance of at most _ETA_MAX
# (Eisenstat-Walker), the error estimate to _ESTIMATE_RTOL; a residual within _ROUNDING of the terms that make
# it is rounding
_MIN_STEP = 2.0**-60
_SHORT_STEP = 2.0**-10  # from here on the search ends where the residual does not respond to the step, at rounding
_ARMIJO = 1e-4
_ETA_MAX = 0.1
_ESTIMATE_RTOL = 0.1
# a few nodes with a strong rate hold the field where what they leave of the right side is below this fraction of it
_HELD = 0.1
_ROUNDING = 32 * np.finfo(float).eps
# the derivative of a reaction is a forward difference with this step relative to c (floored where the reaction
# enhances itself, see _FieldEquation.derivative)
_DIFFERENCE_STEP = np.sqrt(np.finfo(float).eps)
_BICGSTAB_RESTARTS = 20  # of the iterative solver with advection, see PDEOperator._cg
_AMG_LOCK = threading.Lock()  # multigrid setups of runs in threads take turns with np.random
_SIDES = ("x-", "x+", "y-", "y+", "z-", "z+")
_PER_SIDE_GEOMETRIES = ("lin", "square", "cubic")
_CELL_TERM_KEYS = {"production", "uptake", "saturation", "n", "species", "channels"}
_REACTIONS: dict[str, Any] = {}


def reaction(function=None, *, name: str | None = None, replace: bool = False):
    """Register ``function(state, c, **parameters)`` as a reaction of the ``pde`` operator.

    The function gets the lattice state (the cells as the previous operator
    left them, and every field through ``state.field``; it reads them, and
    its operations raise ``TypeError``) and the field's
    current values ``c`` (shape ``state.dims``, read-only), and returns
    ``(production, loss_rate)``: numbers or arrays of shape ``state.dims``,
    both non-negative, entering the equation as ``+ production - loss_rate
    * c``. Writing every reaction this way keeps the field non-negative in
    the implicit and steady solvers.

    The implicit and steady solvers solve a reaction that depends on ``c``
    by Newton's method (``solver_options`` ``rtol`` and ``max_iterations``),
    with its derivative taken by a finite difference. This assumes that the
    production and loss rate at a node depend on the field at that node only
    (they may read the cells and other fields). Where the production rises
    with ``c``, or the loss ``loss_rate * c`` falls, as in logistic growth
    below its capacity, autocatalysis or a switch, the equation can have
    several equilibria, and Newton's method could settle on an unstable one
    or jump into the basin of another. There the reaction enters as in
    Picard iteration, with its loss rate in place of its derivative (unless
    the derivative is larger): the solver then approaches the stable
    equilibrium that the field's dynamics reach from its current values, at
    Picard iteration's linear rate (``"floored_iterations"`` in
    ``model.metadata["fields"][field]`` counts these iterations). Elsewhere
    it converges in a few iterations. ``nonlinear="picard"`` in
    ``solver_options`` uses Picard iteration throughout, as earlier
    versions did.

    The operator uses it by name, with the parameters after ``c``:
    ``PDESpec(field="activator", reactions=[{"name": "activation", "rate": 2.0}])``.
    Fields that react with each other are updated by operator splitting,
    first order in time: ``pde`` operators that follow each other read each
    other's fields as they were before the first of them, so their order does
    not matter (``InteractionPipelineSpec.field_updates="sequential"`` makes
    each read the fields as the operators before it left them).

    A name that another module registered is refused unless ``replace=True``.

    Examples
    --------
    Self-activation that saturates, lost in proportion to an inhibitor:

    >>> from lgca.fields import reaction
    >>> @reaction
    ... def activation(state, c, rate=1.0, inhibitor="inhibitor"):
    ...     return rate * c**2 / (1 + c**2), 0.1 * state.field(inhibitor)
    """

    def register(function):
        parameters = list(inspect.signature(function).parameters)
        if len(parameters) < 2:
            raise TypeError(f"a reaction takes the lattice state and the field's values, "
                            f"function(state, c, **parameters); {function.__name__} takes {parameters}")
        if reserved_parameters(function, ("name",), 2):
            raise TypeError(f"{function.__name__}: 'name' is the name of the reaction in a model and never "
                            "reaches the function; rename the parameter")
        source_hash(function)  # for the provenance of runs, while the file holds the code that is defined
        register_function(_REACTIONS, name or function.__name__, function, replace, "reaction")
        return function

    return register if function is None else register(function)


def list_reactions() -> tuple[str, ...]:
    """The names of the registered reactions."""
    return tuple(sorted(_REACTIONS))


class _Diverges(Exception):
    """Stops BiCGSTAB where its iterates move away from the solution."""


class FieldSolverError(RuntimeError):
    """The ``pde`` operator could not update its field, which keeps its values.

    A :class:`RuntimeError`, so code that catches those also catches this.
    The operator counts its failures by kind in its statistics,
    ``model.metadata["fields"][name]["failure_kinds"]``.

    Attributes
    ----------
    kind : str
        Why the update failed:

        - ``"no_steady_state"``: a steady field has no steady state: nothing
          removes what is produced, or the cells take up less than is
          produced even when their uptake saturates;
        - ``"singular"``: the problem has no unique solution, as nothing
          removes the field;
        - ``"nonlinear"``: the iteration of the terms that depend on the
          field (saturating uptake, reactions) did not converge;
        - ``"linear"``: an iterative linear solver did not converge;
        - ``"non_finite"``: the solution overflowed;
        - ``"explicit"``: the explicit solver failed or produced negative
          values.

    Examples
    --------
    >>> error = FieldSolverError("pde 'oxygen': no steady state exists", "no_steady_state")
    >>> isinstance(error, RuntimeError), error.kind
    (True, 'no_steady_state')
    """

    KINDS: ClassVar[tuple[str, ...]] = ("no_steady_state", "singular", "nonlinear", "linear", "non_finite",
                                        "explicit")

    def __init__(self, message: str, kind: str):
        if kind not in self.KINDS:
            raise ValueError(f"FieldSolverError kind must be one of {', '.join(self.KINDS)}, got {kind!r}")
        super().__init__(message)
        self.kind = kind

    def __reduce__(self):  # pickled with its kind, e.g. from the worker processes of a sweep
        return type(self), (str(self), self.kind)


@dataclasses.dataclass(frozen=True)
class PDESpec:
    """A field updated by a reaction–diffusion equation, one LGCA step per call.

    Equivalent to ``{"name": "pde", "parameters": {...}}`` in
    :attr:`~lgca.pipeline.InteractionPipelineSpec.operators`; ``parameters``
    gives that mapping. The operator changes no cells, only the field.

    Attributes
    ----------
    field : str
        Name of a field of ``StateSpec.fields`` with one value per node (a
        number is a uniform initial value).
    diffusion : float, default=0
        Diffusion coefficient ``D`` in nodes² per step.
    decay : float, default=0
        Loss rate per step everywhere.
    production : float or str, default=0
        Production per node and step independent of the cells: a number or
        the name of a field, e.g. a map of vessels.
    cells : sequence of mapping, default=()
        Secretion and uptake by cells, each a mapping:
        ``{"production": r}`` (every cell adds ``r`` per step),
        ``{"uptake": r}`` (loss rate ``r`` per cell, so a node with ``n``
        cells loses ``r n c`` per step) or ``{"uptake": r, "saturation": K,
        "n": 1}`` (every cell takes up ``r cⁿ / (Kⁿ + cⁿ)`` per step, at most
        ``r``). Optional keys: ``"species"`` (an index or a list; default all)
        and ``"channels"`` (``"all"``, ``"rest"`` or ``"velocity"``). In
        identity-based models ``r`` may name a cell trait, so every cell
        secretes or consumes at its own rate.
    reactions : sequence of mapping, default=()
        Reactions registered with :func:`reaction`, each ``{"name": ...}``
        with its parameters, e.g. ``[{"name": "activation", "rate": 2.0}]``.
    advection : sequence of float or str, optional
        Velocity ``v`` of the term ``-∇·(v c)`` in nodes per step: a vector
        with one component per dimension (Cartesian, also on hexagonal
        lattices), or the name of a field of ``StateSpec.fields`` of shape
        ``dims + (d,)``, a velocity per node (read at every step). Upwinding
        keeps ``c ≥ 0`` and conserves the total, and adds a numerical
        diffusion of about ``|v| / 2``; the result is accurate where
        ``D`` is large against it.
    boundary : str or mapping, optional
        ``"periodic"`` (the default, and the only choice, on periodic
        lattices), ``"no_flux"`` (the default otherwise), ``{"value": c_b}``
        (fixed value beyond the edge) or, on 1D, square and cubic lattices,
        one condition per side, e.g. ``{"x-": {"value": 1.0}, "x+":
        {"value": 0.0}, "default": "no_flux"}``. On hexagonal and Moore
        lattices, no-flux walls reflect the diagonal links that end beyond
        them, so the field spreads along a wall as fast as elsewhere.
    solver : {"implicit", "explicit", "steady"}, default="implicit"
        ``"implicit"``: backward Euler, stable for any ``D`` and keeping
        ``c ≥ 0``; first order in time (use substeps for accuracy).
        ``"explicit"``: :func:`scipy.integrate.solve_ivp` with error
        control, accurate while the field changes slowly.
        ``"steady"``: the field is at equilibrium with the current cells at
        every call (quasi-steady), for fields much faster than the cells;
        it is also solved when the model is built. Something must remove
        the field (decay, uptake or a fixed value at the boundary).
    solver_options : mapping, default={}
        Implicit and steady: ``backend`` (``"auto"``, ``"direct"``,
        ``"cg"``, ``"amg"``), ``rtol`` (1e-6, for the iterative solver,
        relative to the change of the field in an implicit step and at most
        to the field itself, and for the iteration of saturating uptake and
        reactions; with uptake and fast diffusion, ``D`` of more than about
        50, ``"amg"`` is faster, see Notes), ``max_iterations``
        (50, with Picard iteration 20), ``nonlinear`` (``"newton"``;
        ``"picard"`` restores the iteration of earlier versions);
        implicit also ``substeps`` (1). Explicit: ``method`` (``"RK45"``;
        also ``"RK23"``, ``"DOP853"``, ``"BDF"``, ``"Radau"``), ``rtol``
        (1e-4), ``atol``, ``warn_evaluations`` (200). ``atol`` is an error
        in the units of the field, which must be small against its values;
        by default 1e-6, or 1e-5 of the largest value that the field has
        had in the run where that is smaller.
        The terms that depend on the field, saturating uptake and reactions,
        are solved by Newton's method (see Notes) until the estimated error
        of the field is at most ``rtol`` relative to its largest value.
        ``nonlinear="picard"`` uses Picard iteration instead (the terms
        evaluated at the last iterate, and the linear problem solved again)
        until an iteration changes the field by at most ``rtol`` relative to
        its largest value and the residual of the equation is at most
        ``rtol`` relative to its source terms. An iteration still
        within a factor 1000 of its tolerance after ``max_iterations``
        converges slowly: it warns and uses the last iterate. Further off,
        it raises :class:`FieldSolverError` (kind ``"nonlinear"``) and says
        whether to raise ``max_iterations`` or to use the explicit solver.
        ``model.metadata["fields"][field]["nonlinear"]`` records the
        iteration that a run used.

    Notes
    -----
    Newton's method linearizes the terms that depend on the field at its
    current values: its matrix ``J`` is that of the linear terms plus the
    derivative of the loss on the diagonal, exact for saturating uptake and
    a finite difference for reactions. A line search halves the step from
    the full one, keeping ``c ≥ 0``, until the residual ``F(c)`` of the
    equation falls (at every node on its own where the nodes are
    independent), so the method converges from any start, also for steep
    uptake (``n > 1``), where Picard iteration may cycle. The first
    iteration is Picard's first. The iteration stops when the error that
    remains, estimated as the next Newton correction ``J⁻¹ F(c)`` with the
    matrix of the last iteration, is at most ``rtol`` times the largest
    value of the field (but not less than ``rtol`` times its largest value
    at the start, for a field that a reaction takes to 0), or when the
    residual is as small as rounding makes it. (Without diffusion and
    advection, a node of a steady field with reactions that would still rise
    by more than ``rtol`` relative to its own value goes on to its
    equilibrium.) Unlike a residual relative to the source terms, the
    estimate does not loosen when a fixed boundary value supplies most of
    the field.

    Where the production of the reactions rises with the field, or their
    loss falls, they enter ``J`` with their loss rate, as in Picard
    iteration, unless their derivative is larger (``"floored_iterations"``
    in ``model.metadata["fields"][field]`` counts the iterations in which
    this happened somewhere): there the equation may have several equilibria,
    and a longer step than Picard iteration's may reach an unstable one or
    the basin of another, which in tests with random multistable reactions
    happened in up to 2 % of the cases for every longer step tried, and
    never with this one. The solver then approaches the equilibrium that
    the field's dynamics reach from its current values, at Picard
    iteration's rate. ``J`` stays an M-matrix like the matrix of the linear
    terms, so the backends below apply. A steady field without decay or
    fixed boundary value whose only nonlinear terms are saturating uptake
    has a steady state only if the cells can take up more than is produced
    in total; the solver checks this, and starts from the current values
    shifted uniformly until uptake and production balance. With reactions
    it does neither, as a reaction may balance the production at several
    uniform fields (logistic growth at 0 and at its capacity), except where
    nothing that removes the field responds to it, as a loss ``k c²`` at
    ``c = 0``, and ``J`` is singular: from there it raises the field
    uniformly (or lowers it in proportion) to the first balance, or at every
    node on its own without diffusion and advection. Picard iteration does
    not, and needs a start above 0.

    The ``"auto"`` backend factors a matrix that does not depend on the cells
    once (no uptake) on lattices of up to 1 000 000 nodes in 1D, 100 000 in
    2D and 6 000 in 3D (the steady solver in 3D up to 20 000), where the
    factorization stays cheap; larger lattices use the iterative backend.
    Otherwise the implicit solver uses conjugate gradients with a Jacobi
    preconditioner (its iterations rise with ``D`` per substep; from ``D`` of
    about 50 set ``backend="amg"``, whose number hardly changes: with uptake
    by moving cells on 200 x 200 hexagonal nodes 10 against 40 ms per step
    at ``D = 1``, 55 against 47 at 50 and 110 against 40 at 1000), and the
    steady solver conjugate gradients preconditioned by an algebraic
    multigrid hierarchy (pyamg) that is rebuilt only when the number of
    iterations has doubled, and built with a fixed seed so that runs repeat;
    without pyamg (Python 3.14) it factors 1D and 2D lattices of up to
    20 000 nodes and uses the Jacobi preconditioner above and in 3D. With
    advection the matrix is not symmetric: BiCGSTAB replaces conjugate
    gradients, and the multigrid hierarchy is pyamg's approximate ideal
    restriction (AIR) instead of smoothed aggregation.

    The compiled backend (``model.use_backend("fast")``) solves the same
    equations to the same tolerance, without a stored matrix: chains by
    elimination, other lattices by Chebyshev iteration or, where that
    converges slowly (large ``D``, few losses), by conjugate gradients with
    a geometric multigrid cycle. ``backend="cg"`` asks for conjugate
    gradients with the Jacobi preconditioner and ``"amg"`` for the
    multigrid cycle. ``model.metadata["fields"][field]["backend"]`` names
    the method of the last step. The explicit methods ``"RK45"`` and
    ``"RK23"`` take the same steps as SciPy's, and an implicit step with
    advection uses BiCGSTAB with the Jacobi preconditioner. Steady fields
    with advection, flows that a rule changes, Picard iteration,
    ``backend="direct"`` and the other explicit methods run in NumPy and
    SciPy, as does every step that the compiled solver cannot finish, which
    then warns or raises :class:`FieldSolverError` as described above.

    Examples
    --------
    >>> PDESpec(field="oxygen", diffusion=50.0, cells=[{"uptake": 0.2}], boundary={"value": 1.0}).parameters
    {'field': 'oxygen', 'diffusion': 50.0, 'cells': [{'uptake': 0.2}], 'boundary': {'value': 1.0}}
    """

    name: ClassVar[str] = "pde"

    field: str
    diffusion: float = 0.0
    decay: float = 0.0
    production: float | str = 0.0
    cells: Sequence[Mapping[str, Any]] = ()
    reactions: Sequence[Mapping[str, Any]] = ()
    advection: Sequence[float] | str | None = None
    boundary: str | Mapping[str, Any] | None = None
    solver: str = "implicit"
    solver_options: Mapping[str, Any] = dataclasses.field(default_factory=dict)

    @property
    def parameters(self) -> dict[str, Any]:
        """The parameters of the ``pde`` operator; defaults are left out."""
        parameters = {"field": self.field}
        defaults = {"diffusion": 0.0, "decay": 0.0, "production": 0.0, "advection": None, "boundary": None,
                    "solver": "implicit"}
        for name in ("diffusion", "decay", "production", "cells", "reactions", "advection", "boundary",
                     "solver", "solver_options"):
            value = getattr(self, name)
            if name in ("cells", "reactions", "solver_options"):
                if value:  # plain lists and dicts for model files; the operator checks the entries
                    parameters[name] = (dict(value) if isinstance(value, Mapping)
                                        else [dict(term) if isinstance(term, Mapping) else term for term in value]
                                        if isinstance(value, (list, tuple)) else value)
            elif name == "advection" and isinstance(value, (tuple, np.ndarray)):
                parameters[name] = np.asarray(value).tolist()  # a list in model files
            elif isinstance(value, np.ndarray) or value != defaults[name]:  # (the operator refuses an array)
                parameters[name] = value
        return parameters


def laplacian(lgca, boundary=None) -> tuple[sp.csr_matrix, np.ndarray]:
    """The discrete Laplacian of a field on the nodes of ``lgca``.

    Returns the sparse matrix ``A`` and the vector ``s`` with ``Δc ≈ A c + s``
    for the interior values ``c`` flattened in C order; ``s`` holds the
    contributions of fixed values beyond the edge. ``boundary`` as in
    :class:`PDESpec`. No flux drops the neighbours beyond the edge; a diagonal
    link that ends there is reflected to the next node along the wall. So ``A``
    is symmetric and conserves the total on every lattice.

    Examples
    --------
    >>> from lgca import get_lgca
    >>> lgca = get_lgca(geometry="lin", dims=4, bc="reflecting", density=0, interaction="only_propagation")
    >>> A, s = laplacian(lgca, {"x-": {"value": 1.0}, "x+": "no_flux"})
    >>> A.toarray()
    array([[-2.,  1.,  0.,  0.],
           [ 1., -2.,  1.,  0.],
           [ 0.,  1., -2.,  1.],
           [ 0.,  0.,  1., -1.]])
    >>> s
    array([1., 0., 0., 0.])
    """
    sides = _parse_boundary(boundary, lgca)
    return _assemble_laplacian(lgca, sides)


class PDEOperator(FieldOperator):
    """The ``pde`` operator: one LGCA step of a reaction–diffusion equation (see :class:`PDESpec`)."""

    def __init__(self, info: PluginInfo, parameters: Mapping[str, Any] | None = None):
        super().__init__(info, parameters)
        parameters = self.parameters
        self.field = parameters.get("field")
        if not isinstance(self.field, str) or not self.field:
            raise ValueError("pde.field must be the name of a field of StateSpec.fields")
        self.diffusion = _non_negative(parameters.get("diffusion", 0.0), "pde.diffusion")
        self.decay = _non_negative(parameters.get("decay", 0.0), "pde.decay")
        production = parameters.get("production", 0.0)
        if np.ndim(production) != 0:
            raise ValueError("pde.production must be a non-negative number or the name of a field: declare a map "
                             "in StateSpec.fields, e.g. fields={'vessels': array}, and give production='vessels'")
        self.production = production if isinstance(production, str) else _non_negative(production,
                                                                                        "pde.production")
        cells = parameters.get("cells", ())
        if isinstance(cells, (Mapping, str, bytes)) or not isinstance(cells, Sequence):
            raise TypeError("pde.cells must be a list of cell terms, e.g. [{'uptake': 0.1}]")
        self.cell_terms = [_CellTerm.parse(term, index) for index, term in enumerate(cells)]
        reactions = parameters.get("reactions", ())
        if isinstance(reactions, (Mapping, str, bytes)) or not isinstance(reactions, Sequence):
            raise TypeError("pde.reactions must be a list of reactions, e.g. [{'name': 'activation'}]")
        self.reactions = [_Reaction.parse(entry, index) for index, entry in enumerate(reactions)]
        self.advection = _advection(parameters.get("advection"))
        self.boundary = parameters.get("boundary")
        self.solver = parameters.get("solver", "implicit")
        if self.solver not in SOLVERS:
            raise ValueError(f"pde.solver must be one of {', '.join(SOLVERS)}, got {self.solver!r}")
        self.options = _solver_options(self.solver, parameters.get("solver_options") or {})
        self.statistics: dict[str, Any] = {"solver": self.solver, "calls": 0}
        self._warned = False
        self.conjugate_gradients = spla.cg  # the compiled backend puts its own here, with the same arguments

    # --------------------------------------------------------------- pipeline

    def dependencies(self) -> set[str]:
        read = {self.field}
        read.update(name for name in (self.production, self.advection) if isinstance(name, str))
        return read

    def outputs(self) -> set[str]:
        return {f"field:{self.field}"}

    def setup(self, context) -> None:
        lgca = context.lgca
        fields = context.spec.state.fields
        if self.field not in fields:
            known = ", ".join(sorted(fields)) or "none"
            raise ValueError(f"pde.field {self.field!r} is not a field of StateSpec.fields (declared: {known}); "
                             f"add it, e.g. fields={{{self.field!r}: 0.0}}")
        self._dims = tuple(int(size) for size in lgca.dims)
        self._interior = tuple(slice(lgca.r_int, lgca.r_int + size) for size in self._dims)
        values = np.asarray(getattr(lgca, self.field))
        if values.shape not in (self._dims, np.shape(lgca.cell_density)):
            raise ValueError(f"pde.field {self.field!r} must have one value per node, shape {self._dims}; "
                             f"got shape {values.shape}")
        if isinstance(self.production, str):
            if self.production not in fields:
                raise ValueError(f"pde.production names the field {self.production!r}, which is not in "
                                 "StateSpec.fields")
            production = np.asarray(getattr(lgca, self.production), dtype=float)
            if production.shape not in (self._dims, np.shape(lgca.cell_density)):
                raise ValueError(f"pde.production field {self.production!r} must have shape {self._dims}")
            self._production_values(lgca)
        self._sides = _parse_boundary(self.boundary, lgca)
        self._fixed = any(isinstance(condition, float) for pair in self._sides for condition in pair)
        n = prod(self._dims)
        self._outline = outline(lgca)
        for name in self._MATRICES:
            vars(self).pop(name, None)
        if isinstance(self.advection, str):
            self._velocity_shape = self._dims + (len(self._dims),)
            if self.advection not in fields:
                raise ValueError(f"pde.advection names the field {self.advection!r}, which is not in "
                                 "StateSpec.fields")
        elif self.advection is not None and len(self.advection) != len(self._dims):
            raise ValueError(f"pde.advection must have one component per dimension ({len(self._dims)}), got "
                             f"{list(self.advection)}")
        for term in self.cell_terms:
            term.setup(lgca, context.spec.state)
        self._backend = self._resolve_backend(n)
        self._velocity = None
        self._assemble(lgca)
        if self.solver == "steady":
            self._check_steady_state_exists()
        # a fresh record for this model, also on a copy of an operator that ran in another model
        self.statistics = {"solver": self.solver, "calls": 0}
        self._warned = False
        self._largest = 0.0  # the largest value of the field so far, for the explicit solver's tolerance
        self._stored_largest = 0.0  # that of the values stored last: the scale of a rule's rounding errors
        if self.solver != "explicit":
            self.statistics["backend"] = self._backend
            if self.reactions or any(term.saturation is not None for term in self.cell_terms):
                # the iteration of the terms that depend on the field, for the record of the run
                self.statistics["nonlinear"] = self.options["nonlinear"]
        context.metadata.setdefault("fields", {})[self.field] = self.statistics

    def _assemble(self, lgca):
        """Reads the current velocity and resets the solvers."""
        if self.advection is not None:
            self._velocity = self._read_velocity(lgca).copy()
        for name in ("_A", "_b", "_steady_base"):
            vars(self).pop(name, None)
        self._lu = self._lu_matrix = self._amg = self._amg_matrix = None
        self._base_dt = None

    def linear_part(self, lgca, laplacian=None, velocity=None):
        """``A`` and ``b`` of the linear part without cells, ``A c + b``, on a lattice."""
        matrix, source = laplacian or _assemble_laplacian(lgca, self._sides)
        A, b = (self.diffusion * matrix - self.decay * sp.identity(matrix.shape[0], format="csr")).tocsr(), self.diffusion * source
        if self.advection is not None:
            if velocity is None:
                velocity = np.broadcast_to(np.asarray(self.advection, dtype=float), (matrix.shape[0], len(self._dims)))
            advection, source = _assemble_advection(lgca, self._sides, velocity.reshape(matrix.shape[0], -1))
            A, b = (A + advection).tocsr(), b + source
        return A, b

    _MATRICES: ClassVar[tuple[str, ...]] = ("laplacian", "_laplacian_source", "_A", "_b", "_steady_base")

    def __getattr__(self, name):
        # the matrices take ten times more memory than a field, and the graphics card does without them: made when needed
        if name in ("laplacian", "_laplacian_source"):
            self.laplacian, self._laplacian_source = _assemble_laplacian(self._outline, self._sides)
        elif name in ("_A", "_b"):
            self._A, self._b = self.linear_part(self._outline, (self.laplacian, self._laplacian_source), self._velocity)
        elif name == "_steady_base":
            self._steady_base = (-self._A).tocsr()
        else:
            raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")
        return vars(self)[name]

    def _read_velocity(self, lgca):
        if not isinstance(self.advection, str):
            return np.broadcast_to(np.asarray(self.advection, dtype=float), self._dims + (len(self._dims),))
        values = np.asarray(getattr(lgca, self.advection), dtype=float)
        if values.shape[len(self._dims):] != (len(self._dims),):
            raise ValueError(f"pde.advection field {self.advection!r} must hold a velocity per node, shape "
                             f"{self._velocity_shape}; got {values.shape}")
        if values.shape[:len(self._dims)] != self._dims:
            values = values[self._interior]
        if not np.all(np.isfinite(values)):
            raise ValueError(f"pde.advection field {self.advection!r} must be finite")
        return values

    @property
    def _symmetric(self):
        return self.advection is None

    @property
    def _separable(self):
        """No diffusion and no advection: every node has an equation of its own."""
        return self.diffusion == 0 and self.advection is None

    @property
    def _singular(self):
        """A steady problem from which only the cells remove the field: its linear part is singular."""
        return self.solver == "steady" and self.decay == 0 and not self._fixed

    def _resolve_backend(self, n):
        backend = self.options.get("backend")
        if backend == "amg" and _pyamg() is None:
            raise ValueError("pde.solver_options backend 'amg' needs pyamg, which is not installed (it has no "
                             "wheels for Python 3.14 yet); use backend 'auto'")
        if backend != "auto":
            return backend
        if self.solver == "implicit":  # I - dt A is well conditioned: Jacobi suffices
            return "cg"
        if _pyamg() is not None:
            return "amg"
        # this backend solves the matrices that the cells change, one factorization per solve: in 3D the fill-in
        # makes that slow (1.8 s at 27^3 against 15 ms with CG); constant matrices are factored once regardless
        return "direct" if n <= _DIRECT_LIMIT and len(self._dims) < 3 else "cg"

    def _check_steady_state_exists(self):
        if self.reactions:  # a reaction may remove the field; a singular problem fails when solved
            return
        fixed = self._fixed
        uptake = any(term.kind == "uptake" for term in self.cell_terms)
        if self.diffusion == 0 and self.decay == 0 and (self.advection is None or not fixed):
            raise ValueError(f"pde {self.field!r}: the steady solver without diffusion needs decay, so that "
                             "every node, also one without cells, has a steady state (or a flow, advection, that "
                             "carries the field over a boundary with a fixed value)")
        if self.decay == 0 and not fixed and not uptake:
            raise ValueError(f"pde {self.field!r}: the steady solver needs something that removes the field "
                             "(decay, uptake by cells, or a fixed value at the boundary); with periodic or "
                             "no-flux boundaries and no loss there is no unique steady state")

    def attach_field(self, lgca, solve: bool = True, step: int = 0) -> None:
        """Store the field as a float array with ghost nodes filled by its boundary condition; a steady field is
        solved, unless ``solve`` is false (see :func:`_attach_together`). ``step`` is the step that the model has
        reached (0 when it is built), which reactions may read."""
        values = np.asarray(getattr(lgca, self.field), dtype=float)
        if values.shape != self._dims:
            values = values[self._interior]
        if not np.all(np.isfinite(values)) or np.any(values < 0):
            raise ValueError(f"the initial values of field {self.field!r} must be finite and non-negative")
        # rules that write the field pad it by this condition too (lattice_state._pad_field)
        lgca._field_sides = {**getattr(lgca, "_field_sides", {}), self.field: self._sides}
        setattr(lgca, self.field, self._pad(values))
        self._stored_largest = np.max(values, initial=0.0)
        if solve and self.solver == "steady":  # the first operators see the field at equilibrium
            self._store(lgca, self._new_values(lgca, step))

    def apply(self, context, step: int) -> None:
        self.store(context, self.solve(context, step))

    def solve(self, context, step: int) -> np.ndarray:
        """The field after this step, shape ``dims``, from the model as it is; the field is not changed.

        ``apply`` is ``store(context, solve(context, step))``. Consecutive ``pde`` operators that update
        their fields simultaneously (``InteractionPipelineSpec.field_updates``) all solve before any stores.
        """
        return self._new_values(context.lgca, step)

    def store(self, context, values: np.ndarray) -> None:
        """Write the values that :meth:`solve` returned to the field."""
        self._store(context.lgca, values)
        self.statistics["calls"] += 1

    def _new_values(self, lgca, step):
        with _single_threaded_blas():
            try:
                return self._advance(lgca, step)
            except RuntimeError as error:  # the solver failed; the field is unchanged
                statistics = self.statistics
                statistics["failures"] = statistics.get("failures", 0) + 1
                if isinstance(error, FieldSolverError):
                    kinds = statistics.setdefault("failure_kinds", {})
                    kinds[error.kind] = kinds.get(error.kind, 0) + 1
                raise

    def _store(self, lgca, values):
        getattr(lgca, self.field)[...] = self._pad(values)
        self._stored_largest = np.max(values, initial=0.0)
        # of several operators of one field, the one that stored it last gives the condition by which rules pad it
        # and take its gradient; a new dict, as the step may be rolled back
        owned = getattr(lgca, "_field_sides", {})
        if owned.get(self.field) != self._sides:
            lgca._field_sides = {**owned, self.field: self._sides}

    # matrices that setup computes again for every model: a copy as a template for a new model leaves them out
    _SETUP_MATRICES: ClassVar[tuple[str, ...]] = (
        "laplacian", "_laplacian_source", "_A", "_b", "_base", "_base_dt", "_steady_base", "_amg",
        "_amg_matrix", "_amg_reference", "_amg_stale", "_velocity", "_outline")
    _amg_matrix = None  # in a copy: the matrix of the original's multigrid hierarchy, until that is needed

    def __getstate__(self):
        """Copies and pickles, e.g. for the runs of a sweep, leave out the LU factors, which cannot be copied, and
        the multigrid hierarchy, which cannot be pickled; they are computed again when needed, the hierarchy
        from the matrix it was made for, so that a copy goes on exactly like the original. A copy as a template for a new model (an operator object in a
        spec, e.g. one that ran in another model) also leaves out the matrices, which its setup computes."""
        state = dict(self.__dict__)
        state["_lu"] = state["_lu_matrix"] = None
        if state.get("_amg") is not None:
            state["_amg_matrix"] = None if self._amg_stale else self._amg.levels[0].A
            state["_amg"] = None
        if _COPYING_TEMPLATES.get():
            for name in self._SETUP_MATRICES:
                state.pop(name, None)
        return state

    def _advance(self, lgca, step):
        if isinstance(self.advection, str) and not np.array_equal(self._read_velocity(lgca), self._velocity):
            self._assemble(lgca)  # the velocity field has changed
        c = np.array(getattr(lgca, self.field)[self._interior], dtype=float).ravel()
        if self.solver == "steady":  # the values are only where the solution starts
            c = np.maximum(c, 0.0)
        elif c.min() < -1e-12 * max(c.max(), self._stored_largest):  # (not rounding, which the solvers set to 0)
            raise ValueError(f"pde {self.field!r}: the field has negative values (down to {c.min():.3g}) before its "
                             "update, probably as a rule took more from it than was there (state.set_field): limit "
                             "what the rule takes, or write np.maximum(values, 0)")
        production, loss, saturating = self._sources(lgca, step)
        if self.solver == "explicit":
            c = self._explicit(c, production, loss, saturating)
        elif self.solver == "implicit":
            c = self._implicit(c, production, loss, saturating)
        else:
            c = self._steady(c, production, loss, saturating)
        if not np.all(np.isfinite(c)):
            raise self._non_finite()
        return c.reshape(self._dims)

    def _non_finite(self):
        return FieldSolverError(f"pde {self.field!r}: the solver produced non-finite field values", "non_finite")

    # ---------------------------------------------------------------- sources

    def _sources(self, lgca, step):
        """Production and linear loss rate per node from the cells and the map, and the terms that
        depend on the field: functions of its values that return (production, loss rate)."""
        n = prod(self._dims)
        production = self._b.copy()
        if isinstance(self.production, str):
            production += self._production_values(lgca).ravel()
        elif self.production:
            production += self.production
        loss = np.zeros(n)
        nonlinear = []
        if self.cell_terms or self.reactions:
            state = LatticeState(lgca, step=step)
            state._read_only = True  # terms and reactions read the cells; the field is the operator's to change
            for term in self.cell_terms:
                weights = term.weights(state)
                if term.kind == "production":
                    production += weights
                elif term.saturation is None:
                    loss += weights
                elif np.any(weights):
                    nonlinear.append(_HillUptake(weights, term.saturation, term.n))
            for entry in self.reactions:
                nonlinear.append(functools.partial(entry.evaluate, state, self._dims))
        return production, loss, nonlinear

    def _production_values(self, lgca):
        values = np.asarray(getattr(lgca, self.production), dtype=float)
        if values.shape != self._dims:
            values = values[self._interior]
        if not np.all(np.isfinite(values)) or np.any(values < 0):
            raise ValueError(f"pde.production field {self.production!r} must be finite and non-negative; "
                             "write consumption as an uptake or reaction loss rate")
        return values

    # ---------------------------------------------------------------- solvers

    def _explicit(self, c, production, loss, nonlinear):
        options = self.options
        A = self._A
        atol = options["atol"]
        if atol is None:
            atol = self._default_atol(c, production, loss, nonlinear)

        # the stages of the integrators go slightly below 0 where the field is near 0; reactions are functions of
        # c >= 0 (saturating uptake sees to it itself)
        def rhs(_t, values):
            change = A @ values + production - loss * values
            for term in nonlinear:
                made, lost = term(np.maximum(values, 0.0))
                change += made - lost * values
            return change

        method = options["method"]
        implicit = {}
        if method in ("BDF", "Radau"):
            def jacobian(_t, values):
                """d(rhs)/dc: saturating uptake by its derivative, reactions by their current loss rate."""
                rate = loss.copy()
                positive = np.maximum(values, 0.0)
                for term in nonlinear:
                    rate += term.derivative(positive) if isinstance(term, _HillUptake) else term(positive)[1]
                return (A - sp.diags(rate)).tocsc()

            implicit = {"jac": jacobian if nonlinear else jacobian(0.0, c)}
        # t_eval keeps only the final state: solve_ivp stores every step otherwise
        solution = solve_ivp(rhs, (0.0, 1.0), c, method=method, t_eval=[1.0], rtol=options["rtol"],
                             atol=atol, **implicit)
        if not solution.success:
            raise FieldSolverError(f"pde {self.field!r}: the explicit solver failed ({solution.message}); "
                                   "try solver='implicit'", "explicit")
        evaluations = int(solution.nfev)
        stats = self.statistics
        stats["method"] = method
        stats["rhs_evaluations"] = stats.get("rhs_evaluations", 0) + evaluations
        stats["max_rhs_evaluations"] = max(stats.get("max_rhs_evaluations", 0), evaluations)
        if evaluations > options["warn_evaluations"] and not self._warned:
            self._warned = True
            warn_user(f"pde {self.field!r}: the explicit solver needed {evaluations} evaluations for one "
                      "step, a sign of a field that changes fast compared with the cells; "
                      "solver='implicit' is faster")
        c = solution.y[:, -1]
        if c.min() < -atol:
            raise FieldSolverError(f"pde {self.field!r}: the explicit solver produced negative values (down to "
                                   f"{c.min():.3g}); use solver='implicit', which keeps the field non-negative",
                                   "explicit")
        return np.maximum(c, 0.0)

    def _default_atol(self, c, production, loss, nonlinear):
        """The absolute tolerance of the explicit solver where none is given: it follows the field to small
        values (a concentration in mol/l), but not one that dies out."""
        made, lost = _evaluate(nonlinear, c, loss)
        # a field that starts at 0 has the size that its sources give it, here by a Jacobi step
        first = (c + production + made) / (1 - self._A.diagonal() + lost)
        self._largest = max(self._largest, np.max(c, initial=0.0), np.max(first, initial=0.0))
        if not 0 < self._largest < np.inf:
            return _ATOL
        return min(_ATOL, max(_RELATIVE_ATOL * self._largest, 1e-300))

    def _implicit(self, c, production, loss, nonlinear):
        dt = 1.0 / self.options["substeps"]
        if getattr(self, "_base_dt", None) != dt:
            self._base = (sp.identity(self._A.shape[0], format="csr") - dt * self._A).tocsr()
            self._base_dt = dt
        for _ in range(self.options["substeps"]):
            c = self._solve_system(self._base, dt, c + dt * production, c, loss, nonlinear)
        return c

    def _steady(self, c, production, loss, nonlinear):
        if self._singular and not np.any(loss):
            if not nonlinear:
                raise FieldSolverError(f"pde {self.field!r}: no cells take up the field, and nothing else removes "
                                       "it, so it has no steady state; add decay or a fixed value at the boundary",
                                       "no_steady_state" if np.any(production) else "singular")
            if all(getattr(term, "monotone", False) for term in nonlinear):  # saturating uptake
                # the cells must be able to take up more than is produced: their uptake is at most its rate
                capacity, total = sum(term.maximum for term in nonlinear), float(np.sum(production))
                if not total < capacity:
                    raise FieldSolverError(
                        f"pde {self.field!r}: no steady state exists: the field is produced at {total:.4g} per "
                        f"step in total, and the cells take up at most {capacity:.4g} (the sum of their "
                        "saturating uptake rates); add decay or a fixed value at the boundary, or lower the "
                        "production", "no_steady_state")
        return self._solve_system(self._steady_base, 1.0, production, c, loss, nonlinear)

    def _no_unique_solution(self):
        return FieldSolverError(f"pde {self.field!r}: the steady problem has no unique solution; something must "
                                "remove the field (decay, uptake, a reaction's loss rate or a fixed boundary "
                                "value), also at the values that it starts from (a loss k c² is 0 at c = 0)",
                                "singular")

    def _solve_system(self, base, scale, right, start, loss, nonlinear):
        """Solve ``base c + scale (L + L_c(c)) c = right + scale P_c(c)`` for c, starting from ``start``.

        ``L`` is the loss rate of uptake by cells; the terms that depend on c (saturating uptake,
        reactions) add their loss rate ``L_c`` and production ``P_c``. Without them the problem is
        linear. With them it is solved by Newton's method (:meth:`_newton`), or by Picard iteration
        (:meth:`_picard`) where solver_options ``nonlinear`` is ``"picard"``.
        """
        if not nonlinear:
            return self._solve_linear(base, scale, right, start, loss)
        if self.options["nonlinear"] == "newton":
            return self._newton(base, scale, right, start, loss, nonlinear)
        return self._picard(base, scale, right, start, loss, nonlinear)

    def _picard(self, base, scale, right, start, loss, nonlinear):
        """Picard iteration for the equation of :meth:`_solve_system`.

        The terms that depend on c are evaluated at the current iterate and the linear problem solved
        again, starting from ``start``, until the terms no longer change, or until an iteration changes c
        by at most ``rtol`` relative to its largest value and the residual that updating the terms adds
        is at most ``rtol`` relative to the source terms. The linear solver's own error is left to it: in
        an ill-conditioned steady problem it exceeds ``rtol``, and solving again with the same terms
        cannot reduce it. A non-finite iterate raises at once; after ``max_iterations``, see
        :meth:`_not_converged`.
        """
        options = self.options
        stats = self.statistics
        previous = start
        made, lost = _evaluate(nonlinear, previous, loss)
        history = []  # per iteration, how far from the tolerance: at most 1 is converged
        for iteration in range(1, options["max_iterations"] + 1):
            new = self._solve_linear(base, scale, right + scale * made, previous, lost)
            if not np.all(np.isfinite(new)):
                raise self._non_finite()
            relative_change = (np.max(np.abs(new - previous), initial=0.0)
                               / max(np.max(new, initial=0.0), 1e-300))
            previous = new
            new_made, new_lost = _evaluate(nonlinear, new, loss)
            if np.array_equal(new_made, made) and np.array_equal(new_lost, lost):
                break  # new solves the equation as well as the linear solver can
            source = right + scale * new_made
            # new solves the equation with the old terms: updating them adds this to its residual
            residual = scale * ((new_lost - lost) * new - (new_made - made))
            magnitude = max(np.max(np.abs(source), initial=0.0), 1e-300)
            relative_residual = np.linalg.norm(residual / magnitude)
            tolerance = options["rtol"] * np.linalg.norm(source / magnitude)
            if tolerance > 0:
                residual_ratio = relative_residual / tolerance
            else:  # no source terms
                residual_ratio = 0.0 if relative_residual == 0 else np.inf
            history.append(max(residual_ratio, relative_change / options["rtol"]))
            if history[-1] <= 1:
                if not self._separable:
                    break
                equation = _FieldEquation(base, scale, right, loss, nonlinear, self._symmetric)
                evaluation = equation.evaluate(new)
                with np.errstate(divide="ignore", invalid="ignore"):
                    correction = -evaluation.residual / (equation.diagonal + scale * new_lost)
                behind = self._left_behind(equation, new, evaluation, correction)
                if behind is None:
                    break
                previous = self._balance_reactions(equation, new, new, behind)
                new_made, new_lost = _evaluate(nonlinear, previous, loss)
            made, lost = new_made, new_lost
        else:
            self._not_converged(
                history, f"pde {self.field!r}: the terms that depend on the field (saturating uptake, reactions) "
                f"did not converge in {options['max_iterations']} iterations (scaled residual norm "
                f"{relative_residual:.3g}, tolerance {tolerance:.3g}; relative change {relative_change:.3g}, "
                f"rtol {options['rtol']:.3g})",
                "steep saturating uptake with n > 1, or a reaction whose production rises with the field")
        stats["max_iterations_used"] = max(stats.get("max_iterations_used", 0), iteration)
        return previous

    def _newton(self, base, scale, right, start, loss, terms):
        """Newton's method for the equation of :meth:`_solve_system`, ``F(c) = base c + scale (L + Σ_k
        r_k(c)) c - right - scale Σ_k p_k(c) = 0``, with the loss rates ``r_k`` of saturating uptake and of
        reactions and the production ``p_k`` of reactions.

        Newton's matrix is ``J = base + scale diag(d)`` with the derivative ``d`` of the loss per node,
        ``L + Σ_k (r_k c - p_k)'`` (:meth:`_FieldEquation.derivative`: saturating uptake exactly, reactions
        by a forward difference, floored at their loss rate where they enhance themselves, so that no step
        is longer than Picard iteration's there). J is an M-matrix, so the backends below apply. The first
        iteration solves ``J c_new = J c - F(c)`` from c with the operator's tolerance, which is Picard's
        first iteration where ``d`` is the loss rate; later ones solve ``J δ = -F(c)`` for the correction,
        to a relative tolerance (Eisenstat and Walker) no tighter than the stopping test needs. The line
        search takes ``max(c + λ δ, 0)`` with λ halved from 1 until |F| falls by the fraction _ARMIJO λ, down
        to _MIN_STEP; every node on its own where the nodes are independent. Where the floor is active and
        F falls as c rises, Picard's step need not reduce |F|: such nodes take the full step, as in Picard
        iteration, and so does a coupled problem in which there are any.

        The error that remains is estimated as the next correction, ``J⁻¹ F(c_new)`` with the last matrix
        (the simplified Newton correction): with its factors on the direct backend, else solved to
        _ESTIMATE_RTOL. The iteration stops after a full step whose estimate is at most ``rtol`` times the
        largest value of c (but not less than ``rtol`` times its largest value at the start), or when F is
        as small as rounding makes it, or after a first iteration that was Picard's (``d`` the loss rate)
        and left the terms unchanged, so that the problem was linear (a steady one only if it was solved by
        factors: how well an iterative solver did depends on the matrix). The estimate is an error of c, so it
        does not loosen when a fixed boundary value dominates ``right``, as a residual relative to ``right``
        does. After ``max_iterations``, see :meth:`_not_converged`.
        """
        options, stats = self.options, self.statistics
        rtol = options["rtol"]
        equation = _FieldEquation(base, scale, right, loss, terms, self._symmetric)
        if not equation.reactions and not np.any(right):  # nothing produces the field: 0 is the solution
            return np.zeros_like(right)
        c = np.maximum(start, 0.0)
        if self._singular and not equation.reactions:  # (every term is monotone: see _balance)
            c = self._balance(equation, c)
            zero = np.zeros_like(c)
            equation.degenerate = not np.any(equation.derivative(zero, equation.evaluate(zero))[0])
        current = equation.evaluate(c)
        F = current.residual
        norm = _norm(F)
        # the error is measured against the largest value of the field, but not below rtol times its largest
        # value at the start: a field that a reaction takes to 0 (an equilibrium) approaches it only
        # geometrically where the solves are inexact, so that its error relative to itself does not fall
        lowest = rtol * np.max(c, initial=0.0)
        history = []  # per iteration, the estimated error relative to the tolerance: at most 1 is converged
        iteration = backtracks = floored = 0
        eta, estimate, relative_error = _ETA_MAX, None, np.inf
        previous, behind = c, None  # the iterate before c; the nodes that _left_behind finds
        norms = [norm]  # the residual before every iteration and after the last
        converged = equation.at_rounding(c, current)
        while not converged:
            if iteration == options["max_iterations"]:
                self._not_converged(
                    history, f"pde {self.field!r}: Newton's method for the terms that depend on the field did not "
                    f"converge in {iteration} iterations (estimated error {relative_error:.3g} relative to the "
                    f"largest value of the field, rtol {rtol:.3g})",
                    "no step along Newton's direction reduces the residual" if not floored else
                    "a reaction that enhances itself, solved at Picard iteration's rate, next to an equilibrium "
                    "that is nearly unstable",
                    approaching=norms[-1] < 0.9 * norms[-5:][0])
                break
            iteration += 1
            d, anti = equation.derivative(c, current)
            stuck = np.zeros(len(c), dtype=bool) if behind is None else behind.copy()
            if self._singular and equation.reactions:  # where Newton's matrix is singular
                stuck |= (d == 0) & (F != 0) if self._separable else not np.any(d)
            if stuck.any():  # go on from where loss and production balance
                c = self._balance_reactions(equation, c, previous if behind is None else np.where(behind, c, previous),
                                            stuck)
                current = equation.evaluate(c)
                F = current.residual
                norm = _norm(F)
                if equation.at_rounding(c, current):
                    break
                d, anti = equation.derivative(c, current)
            floored += anti is not None
            matrix, solve = self._newton_solver(base, scale, d)
            if iteration == 1:  # for the new iterate, from c
                full = np.maximum(solve(current.source + scale * (d - current.lost) * c, c, rtol), 0.0)
                delta = full - c
            else:  # for the correction, from the estimate of it
                full, delta = None, solve(-F, -estimate, eta)
            if not np.all(np.isfinite(delta)):
                raise self._non_finite()
            slack = None
            if self._separable:  # a node within a tenth of the tolerance, or at rounding, needs no decrease
                slack = np.maximum(_ROUNDING * equation.size(c, current),
                                   0.1 * rtol * np.max(c, initial=0.0) * matrix.diagonal())
            c_new, new, full_step, halvings = self._line_search(equation, c, delta, full, F, norm, slack, anti)
            backtracks += halvings
            F_new = new.residual
            if not np.all(np.isfinite(F_new)):
                raise self._non_finite()
            norm_new, largest = _norm(F_new), max(np.max(c_new, initial=0.0), lowest)
            solved = self.solver == "implicit" or stats["backend"] == "direct"  # (else see the estimate)
            if equation.at_rounding(c_new, new) or (solved and iteration == 1 and full_step
                                                    and np.array_equal(d, current.lost)
                                                    and equation.unchanged(current, new)):
                converged, error = True, 0.0
            else:
                estimate = solve(F_new, np.zeros_like(F_new), _ESTIMATE_RTOL)
                error = float(np.max(np.abs(estimate), initial=0.0))
                if not np.isfinite(error):
                    raise self._non_finite()
                converged = full_step and error <= rtol * largest
                # the estimate is worth nothing where the matrix at c is far from that at c_new (a long step to 0)
                if converged and self._singular and equation.reactions:
                    converged = not np.sum(F_new) < -0.5 * np.sum(new.source)
                behind = self._left_behind(equation, c_new, new, -estimate) if converged else None
                converged = converged and behind is None
            relative_error = error / largest if largest > 0 else np.inf
            history.append(relative_error / rtol)
            # the next correction: as accurate as the residual falls, and half the tolerance suffices
            eta = min(_ETA_MAX, max(0.9 * (norm_new / norm) ** 2 if 0 < norm < np.inf else 0.0,
                                    0.5 * rtol * largest / error if error > 0 else _ETA_MAX))
            norms.append(norm_new)
            previous, c, F, norm, current = c, c_new, F_new, norm_new, new
        stats["max_iterations_used"] = max(stats.get("max_iterations_used", 0), iteration)
        if backtracks:
            stats["backtracks"] = stats.get("backtracks", 0) + backtracks
        if floored:
            stats["floored_iterations"] = stats.get("floored_iterations", 0) + floored
        return c

    def _line_search(self, equation, c, delta, full, F, norm, slack, anti=None):
        """The projected line search of :meth:`_newton`, from c along delta (``full``: the iterate of the full
        step, if known). Returns the iterate, its evaluation, whether the step was full, and the number of
        halvings. ``slack``, given where the nodes are independent, is per node a residual that needs no
        decrease; every node then has a step of its own. ``anti``, if given, marks the nodes where F falls
        as c rises: the step, Picard's there, need not reduce |F| at them, and they take it in full, as does
        a coupled problem in which there are any."""
        trial, evaluation = self._trial(equation, np.maximum(c + delta, 0.0) if full is None else full)
        if not np.isfinite(norm):  # the start overflowed: the full step, or fail
            if not (np.all(np.isfinite(trial)) and np.isfinite(_norm(evaluation.residual))):
                raise self._non_finite()
            return trial, evaluation, True, 0
        halvings = 0
        if slack is not None:
            step, size = np.ones_like(c), np.abs(F)
            while True:
                decreased = np.abs(evaluation.residual) <= np.maximum((1 - _ARMIJO * step) * size, slack)
                failed = ~decreased & (step > _MIN_STEP)  # (also where the trial is not a number)
                if anti is not None:
                    failed &= ~anti | ~np.isfinite(evaluation.residual)
                if not failed.any():
                    return trial, evaluation, bool(np.all(step == 1)), halvings
                step[failed] *= 0.5
                halvings += 1
                trial = np.where(failed, np.maximum(c + step * delta, 0.0), trial)
                evaluation = equation.evaluate(trial)
        if anti is not None and anti.any() and np.isfinite(_norm(evaluation.residual)):
            return trial, evaluation, True, 0
        step, best = 1.0, None
        while True:
            norm_trial = _norm(evaluation.residual)
            if norm_trial <= (1 - _ARMIJO * step) * norm:
                return trial, evaluation, step == 1, halvings
            if np.isfinite(norm_trial) and (best is None or norm_trial < best[0]):
                best = (norm_trial, trial, evaluation, step == 1)
            if step <= _MIN_STEP or (step <= _SHORT_STEP and norm_trial <= (1 + 1e-6) * norm):
                if best is None:
                    raise self._non_finite()
                return best[1], best[2], best[3], halvings  # no step decreases |F|: the best one
            step *= 0.5
            halvings += 1
            trial, evaluation = self._trial(equation, np.maximum(c + step * delta, 0.0))

    def _trial(self, equation, c):
        """An iterate that the line search tries, and its evaluation. Where Newton's matrix is singular at
        c = 0 (see :meth:`_balance`), an iterate at which the cells take up less than half of what is
        produced is balanced first: long steps end near 0, from where Newton's method cannot go on."""
        evaluation = equation.evaluate(c)
        if equation.degenerate and np.sum(evaluation.residual) < -0.5 * np.sum(equation.right):
            c = self._balance(equation, c)
            evaluation = equation.evaluate(c)
        return c, evaluation

    def _balance(self, equation, c):
        """The start of Newton's method for a steady problem from which only the cells remove the field.

        There ``1ᵀ base = 0``, so the uptake must balance the production in total; c is shifted uniformly
        until it does. (At c = 0 with n > 1 Newton's matrix would be singular.) The total uptake rises
        with the shift, as every term is monotone, and :meth:`_steady` has checked that it can exceed the
        production.
        """
        scale, right = equation.scale, equation.right
        total = float(np.sum(right))

        def excess(shift):
            values = c + shift
            return scale * float(np.sum(equation.loss_rate(values) * values)) - total

        balance = excess(0.0)
        if abs(balance) <= self.options["rtol"] * total:
            return c
        if balance > 0:  # more uptake than production: lower the field, at most until its minimum is 0
            low, high = -float(np.min(c)), 0.0
            if excess(low) >= 0:
                return c + low
        else:
            low = 0.0
            high = max(float(np.max(c)), float(np.max(right)) / max(float(np.max(equation.diagonal)), _TINY),
                       1e-12)
            for _ in range(200):
                if excess(high) >= 0:
                    break
                low, high = high, 2 * high
            else:
                raise FieldSolverError(f"pde {self.field!r}: no uniform level of the field balances its "
                                       "production and uptake", "no_steady_state")
        shift = brentq(excess, low, high, xtol=1e-14 * max(abs(low), abs(high), _TINY), rtol=1e-12)
        return np.maximum(c + shift, 0.0)

    def _left_behind(self, equation, c, evaluation, correction):
        """The nodes of a converged iterate ``c`` of a steady problem that still have to rise by more than rtol
        relative to their own value (``correction``: the next one), or None if there are none.

        The tolerance is relative to the largest value of the lattice. Where every node has an equation of
        its own, a smaller one may lie next to the unstable equilibrium 0 of a reaction (growth), from where
        it goes up to any value. One that falls is within the tolerance: it cannot fall below 0.
        """
        if self.solver != "steady" or not self._separable or not equation.reactions:
            return None
        behind = ((correction > self.options["rtol"] * c)
                  & (evaluation.residual < -_ROUNDING * equation.size(c, evaluation)))
        return behind if behind.any() else None

    def _balance_reactions(self, equation, c, previous, stuck):
        """An iterate for a steady problem with reactions in place of ``c``, where Newton's matrix is singular:
        nothing but cells and reactions removes the field, and their loss does not respond to it at ``c`` (0
        for a loss ``k c²`` at c = 0). Also for the nodes of :meth:`_left_behind`.

        The nodes ``stuck`` go from ``previous``, the iterate before (c at the start), the way that the field's own
        dynamics go: up where it is produced faster than lost, shifted uniformly, down where it is lost
        faster, in proportion, until loss and production first balance: in total, as ``1ᵀ base = 0``, or at
        every node on its own where the nodes are independent. The way is searched in factors of 2, so of
        several equilibria this finds the first unless two lie closer together.
        """
        def excess(values):
            evaluation = equation.evaluate(values)
            if self._separable:
                return evaluation.residual
            return np.full(len(values), np.sum(equation.scale * evaluation.lost * values - evaluation.source))

        def at(t):
            return np.where(stuck, np.where(down, previous * t, previous + t), c)

        with np.errstate(over="ignore", invalid="ignore"):
            balance = excess(np.where(stuck, previous, c))
            down = balance > 0
            size = np.abs(balance) if self._separable else np.abs(balance) / len(c)
            near = np.where(down, 1.0, 0.0)  # the end of the interval on the side of previous, and the other
            far = np.where(down, 0.5, np.maximum(1e-12 * size, 1e-6 * previous) if self._separable else 1e-12 * size)
            searching = stuck & (balance != 0)
            for _ in range(2100 if self._separable else 100):  # (a node may start at any small value)
                try:
                    beyond = excess(at(far))
                except ValueError:  # a reaction that overflows
                    raise self._no_unique_solution() from None
                if np.any(searching & np.isnan(beyond)):
                    raise self._no_unique_solution()
                searching &= np.where(down, beyond > 0, beyond < 0)
                if not searching.any():
                    break
                near = np.where(searching, far, near)
                far = np.where(searching, far * np.where(down, 0.5, 2.0), far)
            if np.any(searching & ~down):  # nothing removes what is produced
                raise self._no_unique_solution()
            for _ in range(40):
                middle = 0.5 * (near + far)
                balance = excess(at(middle))
                before = np.where(down, balance > 0, balance < 0)
                near, far = np.where(before, middle, near), np.where(before, far, middle)
        return at(far)

    def _not_converged(self, history, state, cause, approaching=False):
        """The end of an iteration that did not converge in ``max_iterations``: warn and use the last
        iterate if it is within _SLOW_CONVERGENCE_FACTOR of the tolerance, else raise.

        ``history`` holds per iteration how far from the tolerance it was (at most 1 is converged),
        ``state`` describes the last iteration, ``cause`` what makes an iteration cycle or stall; the
        advice comes from the rate at which the iteration converged. ``approaching`` says that the residual
        still fell: while Newton's method shortens its steps, its error need not.
        """
        options = self.options
        # the rate per iteration from the last two against two three iterations earlier: an iteration that
        # alternates between two states, the usual way it fails, has a rate near 1
        recent = history[-5:]
        rate = ((max(recent[-2:]) / max(recent[:2])) ** (1 / 3)
                if len(recent) == 5 and np.all(np.isfinite(recent)) else None)
        if rate is None:
            advice = "raise solver_options 'max_iterations'"
        elif rate < 0.9:
            needed = options["max_iterations"] + int(np.ceil(np.log(history[-1]) / -np.log(rate)))
            advice = f"it converges slowly: set solver_options 'max_iterations' to about {needed}"
        elif approaching:
            advice = ("the residual still falls: set solver_options 'max_iterations' to about "
                      f"{2 * options['max_iterations']}")
        else:
            advice = (f"the iteration cycles or stalls, which more iterations do not cure ({cause}); "
                      + ("use solver='explicit'" if self.solver == "implicit"
                         else "a field with solver='explicit' can approach the steady state in time"))
        message = f"{state}; {advice}"
        if not history[-1] <= _SLOW_CONVERGENCE_FACTOR:  # far off, or not a number
            self.statistics["last_tolerance_ratio"] = float(history[-1])
            raise FieldSolverError(message, "nonlinear")
        if not self._warned:
            self._warned = True
            warn_user(f"{message}; the last iterate is used")

    # ------------------------------------------------------------ linear solves

    def _solve_linear(self, base, scale, right, start, loss):
        if not np.any(loss):  # the matrix does not depend on the cells
            if self._singular:  # nothing removes the field: -A is singular (SuperLU may miss it by rounding)
                raise self._no_unique_solution()
            return self._solve_constant(base, right, start)
        return self._solve(base + sp.diags(scale * loss), right, start)

    def _newton_solver(self, base, scale, d):
        """Newton's matrix ``base + scale diag(d)`` and ``solve(right, start, rtol)``, which solves with it
        (signed values; ``start`` and ``rtol`` serve the iterative backends). On the direct backend it
        solves with the factors of the matrix, which serve the error estimates as well."""
        if not np.any(d):  # the matrix does not depend on the cells
            if self._singular:
                raise self._no_unique_solution()
            if self._factors_constant(len(d)):
                factors = self._constant_factors(base)
                self.statistics["backend"] = "direct"
                return base, lambda right, start, rtol: factors.solve(right)
            matrix = base
        else:
            matrix = (base + sp.diags(scale * d)).tocsr()
        if self._backend == "direct" and not self._separable:
            factors = self._factor(matrix)
            self.statistics["backend"] = "direct"
            return matrix, lambda right, start, rtol: factors.solve(right)
        return matrix, functools.partial(self._iterate, matrix)

    def _factors_constant(self, size):
        """Whether a matrix that does not depend on the cells is factored once, rather than iterated."""
        backend = self.options["backend"]
        limit = _FACTOR_LIMIT[len(self._dims)]
        if self.solver == "steady":  # (without pyamg it also factors every other matrix of up to _DIRECT_LIMIT
            # nodes in 1D and 2D)
            limit = max(limit, _DIRECT_LIMIT)
        elif self._symmetric and self.conjugate_gradients is not spla.cg:
            limit = 0  # compiled, a few iterations take less time than the factors
        return backend == "direct" or (backend == "auto" and size <= limit)

    def _constant_factors(self, matrix):
        """The factors of a matrix that does not depend on the cells, computed once."""
        if self._lu_matrix is not matrix:
            self._lu = self._factor(matrix)
            self._lu_matrix = matrix
        return self._lu

    def _factor(self, matrix):
        """Sparse LU factors (SuperLU; the same values as spsolve)."""
        try:
            return spla.splu(matrix.tocsc())
        except RuntimeError as exc:  # SuperLU: "Factor is exactly singular"
            raise FieldSolverError(f"pde {self.field!r}: the problem has no unique solution ({exc}); something "
                                   "must remove the field (decay, uptake, a reaction's loss rate or a fixed "
                                   "boundary value)", "singular") from None

    def _solve_constant(self, matrix, right, start):
        """Solve with a matrix that does not depend on the cells: factor it once."""
        if not self._factors_constant(len(right)):
            return self._solve(matrix, right, start)
        factors = self._constant_factors(matrix)
        self.statistics["backend"] = "direct"
        return np.maximum(factors.solve(right), 0.0)

    def _solve(self, matrix, right, start):
        if self._backend == "direct" and not self._separable:
            self.statistics["backend"] = "direct"
            values = self._factor(matrix).solve(right)  # (spsolve warns of a singular matrix, this raises)
        else:
            values = self._iterate(matrix, right, start, self.options["rtol"])
        # the exact solution is non-negative; rounding may leave tiny negative values where c is nearly zero
        return np.maximum(values, 0.0)

    def _iterate(self, matrix, right, start, rtol):
        """Solve with the iterative backend to the relative tolerance rtol (signed values): conjugate
        gradients (BiCGSTAB with advection) preconditioned by multigrid, or else by Jacobi.

        An implicit step solves for the change from ``start``, and rtol is relative to that change. Relative
        to ``right``, which the old field dominates, a change of less than rtol times the norm of the field
        over the lattice (slow uptake, few cells, many substeps) would be within the tolerance at every step
        and never happen. The change is judged by the residual at ``start``, which for a rough field and fast
        diffusion (a release at one node) is about dt D Δc, much larger than the field; the slow modes, among
        them the total, would take up a residual of that size undamped. So the tolerance is never looser than
        rtol relative to ``right``.

        Where every node has an equation of its own, the solution is exact: a tolerance relative to the largest
        values would leave small ones wrong, down to 0, from where a reaction may not bring them back.

        A strong rate at a few nodes, e.g. of a reaction that holds the field at a value there, makes ``right``
        so large at them that a residual of rtol relative to it says nothing about the other nodes. These nodes
        have almost an equation of their own: a steady solve then starts from ``right / diagonal``, and rtol is
        relative to what that leaves."""
        if self._separable:
            return self._divide(matrix.diagonal(), right, start)
        if self.solver == "steady":
            diagonal = matrix.diagonal()
            if np.all(diagonal):  # (else see _iterate_from)
                own = right / diagonal
                rest = right - matrix @ own
                if _norm(rest) < _HELD * _norm(right):
                    return own + self._iterate_from(matrix, rest, start - own, rtol)
        if self.solver == "implicit":
            residual = right - matrix @ start
            size = _norm(residual)
            if np.isfinite(size):  # (else the solution is not finite either, which the callers report)
                bound = _norm(right)
                if size <= 1e-14 * bound:  # rounding
                    return start
                if size > bound:  # (not below rounding: Newton's right side may cancel, also to 0)
                    rtol = max(rtol * bound / size, min(rtol, 1e-14))
                return start + self._iterate_from(matrix, residual, np.zeros_like(start), rtol)
        return self._iterate_from(matrix, right, start, rtol)

    def _divide(self, diagonal, right, start):
        """Solve with a diagonal matrix. A node that nothing produces at and nothing removes from keeps its start."""
        self.statistics["backend"] = "direct"
        free = diagonal == 0
        if free.any():
            if np.any(right[free]):
                raise self._no_unique_solution()
            return np.where(free, start, right / np.where(free, 1.0, diagonal))
        return right / diagonal

    def _iterate_from(self, matrix, right, start, rtol):
        """Solve with the iterative backend from ``start`` to the tolerance rtol relative to ``right``."""
        self.statistics["backend"] = self._backend
        diagonal = matrix.diagonal()
        if not np.all(diagonal):  # nothing leaves this node, e.g. where a flow without diffusion meets a wall
            raise self._no_unique_solution()
        if self._backend == "amg":
            return self._solve_amg(matrix, right, start, rtol)
        values, _ = self._cg(matrix, right, start, sp.diags(1.0 / diagonal), rtol=rtol)
        return values

    def _solve_amg(self, matrix, right, start, rtol=None):
        """CG (BiCGSTAB with advection) preconditioned by a multigrid hierarchy of an earlier matrix.

        The hierarchy is rebuilt when a solve needs twice the iterations of the first solve after the
        last rebuild, or fails to converge; the cells change the matrix only a little per step. Newton's
        method also solves to other tolerances than the operator's ``rtol``: the number of iterations
        that a solve needs, and that the first solve sets, scales with ``log(rtol)``.
        """
        outer = self.options["rtol"]
        rtol = outer if rtol is None else rtol
        factor = (min(max(np.log(rtol) / np.log(outer), 0.05), 4.0)
                  if rtol != outer and 0 < rtol < 1 and 0 < outer < 1 else 1.0)
        if self._amg is None or self._amg_stale:
            copied = self._amg_matrix if self._amg is None else None  # of the hierarchy that a copy left out
            source = (matrix if copied is None else copied).tocsr()
            # with advection the matrix is not symmetric: approximate ideal restriction (AIR), made for
            # upwinded advection, needed 2-4 iterations where smoothed aggregation needed up to 945
            pyamg = _pyamg()
            with _AMG_LOCK:  # pyamg draws from NumPy's global generator: seed it, so that runs repeat
                state = np.random.get_state()
                np.random.seed(0)
                try:
                    self._amg = (pyamg.smoothed_aggregation_solver(source) if self._symmetric
                                 else pyamg.air_solver(source))
                finally:
                    np.random.set_state(state)
            self._amg_matrix = None
            if copied is None:
                self._amg_reference, self._amg_stale = None, False
                self.statistics["amg_setups"] = self.statistics.get("amg_setups", 0) + 1
        # an old hierarchy gets a few times its first number of iterations before it is rebuilt
        expected = None if self._amg_reference is None else max(1, int(np.ceil(self._amg_reference * factor)))
        limit = None if expected is None else 4 * expected + 10
        values, iterations = self._cg(matrix, right, start, self._amg.aspreconditioner(cycle="V"),
                                      maxiter=limit, rtol=rtol)
        if values is None:  # an old hierarchy that no longer converges: rebuild and solve again
            self._amg_stale = True
            return self._solve_amg(matrix, right, start, rtol)
        if self._amg_reference is None:
            self._amg_reference = max(int(np.ceil(iterations / factor)), 1)
        elif iterations > 2 * expected:
            self._amg_stale = True
        return values

    def _cg(self, matrix, right, start, preconditioner, maxiter=None, rtol=None):
        """Values and number of iterations; values None if a given ``maxiter`` was reached. The relative
        tolerance is the operator's ``rtol`` unless given.

        BiCGSTAB updates its residual rather than computing it. Where advection dominates and nothing but the
        boundary removes the field, or where the field spreads very fast, the two part (by orders of magnitude,
        without a sign), its iterates move away from the solution, or it breaks down: it starts again from its
        best iterate until the residual itself is small."""
        rtol = self.options["rtol"] if rtol is None else rtol
        count, best = [0], [np.inf, None]  # BiCGSTAB's smallest residual so far and its iterate

        def counted(iterate):
            count[0] += 1
            if restarts and count[0] % 50 == 0:
                residual = _norm(scaled - matrix @ iterate)
                if residual < best[0]:
                    best[:] = residual, iterate.copy()
                elif residual > 1e3 * best[0]:
                    raise _Diverges

        method, restarts = (self.conjugate_gradients, 0) if self._symmetric else (spla.bicgstab, _BICGSTAB_RESTARTS)
        # SciPy's BiCGSTAB takes scalar products below eps² for a breakdown, whatever the unit of the field:
        # solve for a right side of norm near 1 (a power of 2 as the scale leaves the iterates as they are)
        size = _norm(right)
        unit = 2.0 ** np.clip(np.frexp(size)[1], -1000, 1000) if 0 < size < np.inf else 1.0
        scaled, values = right / unit, start / unit
        for attempt in range(restarts + 1):
            try:
                values, info = method(matrix, scaled, x0=values, rtol=rtol, atol=0.0, M=preconditioner,
                                      callback=counted, maxiter=maxiter or 10 * len(right))
            except _Diverges:
                info = -1
            if restarts == 0:
                break
            residual = _norm(scaled - matrix @ values)
            if best[1] is not None and not residual <= best[0]:
                residual, values = best
            if residual <= 10 * rtol * _norm(scaled) + 1e-13 * _norm(matrix.diagonal() * values):  # or rounding
                info = 0  # whatever its own residual says, which rounding can keep above the tolerance
                break
            if info > 0 or not np.isfinite(residual):
                break
            info = info or -1
        values = values * unit
        stats = self.statistics
        stats["max_linear_iterations"] = max(stats.get("max_linear_iterations", 0), count[0])
        if info != 0:
            if maxiter is not None:
                return None, count[0]
            raise FieldSolverError(f"pde {self.field!r}: the iterative solver did not converge "
                                   f"({method.__name__} returned {info}); try solver_options "
                                   "{'backend': 'direct'}", "linear")
        return values, count[0]

    # ------------------------------------------------------------- boundaries

    def _pad(self, values):
        """The interior values with ghost nodes filled according to the boundary condition."""
        return _pad_by_sides(values, self._sides, int(self._interior[0].start))


def _attach_together(operators, lgca, step: int = 0) -> None:
    """Attach the fields of ``pde`` operators that update them simultaneously: the steady ones are solved from
    the fields as they were before any of them, as at every step."""
    for operator in operators:
        operator.attach_field(lgca, solve=False)
    steady = [operator for operator in operators if operator.solver == "steady"]
    solutions = [operator._new_values(lgca, step) for operator in steady]
    for operator, values in zip(steady, solutions):
        operator._store(lgca, values)


class _Reaction:
    """One entry of ``pde.reactions``: a registered reaction and its parameters."""

    def __init__(self, name, function, parameters, path):
        self.name, self.function, self.parameters, self.path = name, function, parameters, path

    @classmethod
    def parse(cls, entry, index):
        path = f"pde.reactions[{index}]"
        if not isinstance(entry, Mapping) or not isinstance(entry.get("name"), str):
            raise TypeError(f"{path} must be a mapping with the name of a reaction, e.g. {{'name': 'activation', "
                            "'rate': 2.0}")
        name = entry["name"]
        if name not in _REACTIONS:
            from .plugins import register_shipped

            register_shipped(name)  # a reaction of an example or zoo entry registers on import
        if name not in _REACTIONS:
            raise ValueError(f"{path}: no reaction {name!r} is registered (registered: "
                             f"{', '.join(list_reactions()) or 'none'}); register it with lgca.fields.reaction "
                             "before the model is built")
        function = _REACTIONS[name]
        parameters = {key: value for key, value in entry.items() if key != "name"}
        signature = inspect.signature(function)
        try:
            signature.bind(None, None, **parameters)
        except TypeError as exc:
            accepted = list(signature.parameters)[2:]
            raise ValueError(f"{path}: the reaction {name!r} takes the parameters {accepted}; {exc}") from None
        return cls(name, function, {**array_defaults(function), **parameters}, path)

    def evaluate(self, state, dims, c):
        """Production and loss rate per node, flattened, at the field values c."""
        values = c.reshape(dims).view()
        values.flags.writeable = False
        result = self.function(state, values, **read_only(self.parameters))
        if not isinstance(result, tuple) or len(result) != 2:
            raise TypeError(f"the reaction {self.name!r} must return (production, loss_rate), got "
                            f"{type(result).__name__}")
        terms = []
        for label, value in zip(("production", "loss rate"), result):
            try:
                value = np.broadcast_to(np.asarray(value, dtype=float), dims)
            except ValueError:
                raise ValueError(f"the {label} of the reaction {self.name!r} must be a number or one value per "
                                 f"node, shape {dims}; got shape {np.shape(value)}") from None
            if not np.all(np.isfinite(value)) or value.min(initial=0.0) < 0:
                raise ValueError(f"the {label} of the reaction {self.name!r} must be finite and non-negative; "
                                 f"its smallest value is {np.min(value):.3g}. Write a loss as a loss rate "
                                 "times c")
            terms.append(value.ravel())
        return terms[0], terms[1]


class _CellTerm:
    """One entry of ``pde.cells``: secretion or uptake by cells."""

    def __init__(self, kind, rate, saturation, n, species, channels, path):
        self.kind, self.rate, self.saturation, self.n = kind, rate, saturation, n
        self.species, self.channels, self.path = species, channels, path

    @classmethod
    def parse(cls, term, index):
        path = f"pde.cells[{index}]"
        if not isinstance(term, Mapping):
            raise TypeError(f"{path} must be a mapping such as {{'uptake': 0.1}}")
        unknown = sorted(set(term) - _CELL_TERM_KEYS)
        if unknown:
            raise ValueError(f"{path} has unknown keys {unknown}; allowed: {sorted(_CELL_TERM_KEYS)}")
        kinds = [kind for kind in ("production", "uptake") if kind in term]
        if len(kinds) != 1:
            raise ValueError(f"{path} needs exactly one of 'production' and 'uptake'")
        kind = kinds[0]
        rate = term[kind]
        if not isinstance(rate, str):
            rate = _non_negative(rate, f"{path}.{kind}")
        saturation = term.get("saturation")
        n = term.get("n", 1)
        if kind == "production" and ("saturation" in term or "n" in term):
            raise ValueError(f"{path}: 'saturation' and 'n' belong to uptake terms")
        if "n" in term and saturation is None:
            raise ValueError(f"{path}: 'n' needs a 'saturation' constant")
        if saturation is not None:
            saturation = _non_negative(saturation, f"{path}.saturation")
            if saturation == 0:
                raise ValueError(f"{path}.saturation must be positive")
            n = _non_negative(n, f"{path}.n")
            if n < 1:
                raise ValueError(f"{path}.n must be at least 1")
        return cls(kind, rate, saturation, n, term.get("species"), term.get("channels", "all"), path)

    def setup(self, lgca, state_spec):
        velocity = int(lgca.velocitychannels)
        n_species = 1 if state_spec.identity_based else int(state_spec.n_species)
        self._species = (np.arange(n_species) if self.species is None
                         else _species_indices(self.species, n_species))
        K = int(lgca.K)
        self._mask = channel_mask(self.channels, K, velocity)
        if isinstance(self.rate, str):
            if not state_spec.identity_based:
                raise ValueError(f"{self.path}: the rate {self.rate!r} names a cell trait, which needs an "
                                 "identity-based model; give a number")
            if self.rate not in lgca.props:
                known = ", ".join(sorted(lgca.props)) or "none"
                raise ValueError(f"{self.path}: the cells have no trait {self.rate!r} (traits: {known}); "
                                 "set it in StateSpec.traits")
        self._n_nodes = prod(int(size) for size in lgca.dims)

    def weights(self, state):
        """Sum of the rates of the selected cells per node, flattened."""
        if state.identity_based:
            cells = state.cells
            selected = self._mask[cells.channel]
            index = cells.index[selected]
            if isinstance(self.rate, str):
                rates = np.asarray(cells[self.rate], dtype=float)[selected]
                if rates.size and (not np.all(np.isfinite(rates)) or rates.min() < 0):
                    raise ValueError(f"{self.path}: the trait {self.rate!r} must be finite and non-negative; "
                                     f"its smallest value is {rates.min():.3g}")
                return np.bincount(index, weights=rates, minlength=self._n_nodes)
            return self.rate * np.bincount(index, minlength=self._n_nodes).astype(float)
        counts = state.counts[..., self._species, :][..., self._mask]
        return self.rate * counts.sum(axis=(-2, -1), dtype=np.int64).ravel().astype(float)


# ------------------------------------------------------------------- helpers

class _HillUptake:
    """Saturating uptake by the cells, ``w cⁿ / (Kⁿ + cⁿ)`` per node with ``w`` the sum of their rates: a
    term that depends on the field, called with its values for (production, loss rate)."""

    monotone = True  # the uptake rises with c: Newton's method applies, and a balance of totals is unique

    def __init__(self, weights, K, n):
        self.weights, self.K, self.n = weights, K, n
        self._cells = np.flatnonzero(weights)  # the nodes with cells

    def __call__(self, c):
        return 0.0, self.weights * _hill_rate(c, self.K, self.n)

    def derivative(self, c, rate=None):
        """d/dc of the uptake, ``w h'(c)``; ``rate`` is its loss rate at c, if known. Evaluated only where
        there are cells, as it takes logarithms."""
        cells, derivative = self._cells, np.zeros(len(self.weights))
        if rate is None:
            derivative[cells] = self.weights[cells] * _hill_derivative(c[cells], self.K, self.n)
        else:
            derivative[cells] = _hill_derivative(c[cells], self.K, self.n, rate[cells])
        return derivative

    @property
    def maximum(self):
        """The uptake per step at saturation, in total."""
        return float(np.sum(self.weights))


class _Evaluation(NamedTuple):
    """The equation of :class:`_FieldEquation` at some c."""

    residual: np.ndarray  # F(c)
    lost: np.ndarray  # the total loss rate
    source: np.ndarray  # right + scale × the production of the reactions
    outputs: list  # per term, (production, loss rate)
    transport: np.ndarray  # base c


class _FieldEquation:
    """``F(c) = base c + scale (L + Σ_k r_k(c)) c - right - scale Σ_k p_k(c)``: the equation of an implicit
    step or of a steady state for :meth:`PDEOperator._newton`, with the terms that depend on the field,
    each called with c for its production ``p_k`` and loss rate ``r_k``: saturating uptake (``monotone``,
    with a ``derivative``) and reactions (anything else)."""

    def __init__(self, base, scale, right, loss, terms, symmetric):
        self.base, self.scale, self.right, self.loss, self.terms = base, scale, right, loss, terms
        self.symmetric = symmetric
        self.degenerate = False  # Newton's matrix is singular at c = 0
        self.diagonal = base.diagonal()
        self.monotone = [getattr(term, "monotone", False) for term in terms]
        self.uptake = [term for term, monotone in zip(terms, self.monotone) if monotone]
        self.reactions = [term for term, monotone in zip(terms, self.monotone) if not monotone]

    def loss_rate(self, c):
        lost = self.loss.copy()
        for term in self.terms:
            lost += term(c)[1]
        return lost

    def evaluate(self, c):
        """F(c) with the terms that make it, as an :class:`_Evaluation`."""
        finite = None
        if self.reactions and not np.all(np.isfinite(c)):  # reactions get numbers; F is not one there
            finite = np.isfinite(c)
            c = np.where(finite, c, 0.0)
        outputs = [term(c) for term in self.terms]
        lost = self.loss.copy()
        made = np.zeros_like(c) if self.reactions else None
        for production, rate in outputs:  # summed in the order of Picard iteration (_evaluate)
            if made is not None:
                made += production
            lost += rate
        source = self.right if made is None else self.right + self.scale * made
        transport = self.base @ c
        residual = transport + self.scale * lost * c - source
        if finite is not None:
            residual[~finite] = np.nan
        return _Evaluation(residual, lost, source, outputs, transport)

    def derivative(self, c, evaluation):
        """The diagonal ``d`` of Newton's matrix ``base + scale diag(d)`` at c: the derivative of the loss
        ``L c + Σ_k (r_k c - p_k)`` per node, with a floor for reactions. Also returns None where the floor
        is nowhere active, else the nodes at which it is and F falls as c rises.

        Saturating uptake has its derivative, which is non-negative. A reaction's is a forward difference
        with the step h relative to c, of its loss, ``r + c Δr / h``, less that of its production, ``Δp / h``;
        exactly r where the reaction does not depend on c, it assumes that a node's terms depend on the
        field at that node only.

        The floor. Where the production of the reactions rises with c, or their loss falls, the equation may
        have several equilibria: logistic growth has 0, unstable, and its capacity; autocatalysis and
        switches have stable equilibria separated by unstable ones. Newton's step from there may converge
        to an unstable equilibrium, or jump past the stable one that the field's dynamics reach from c into
        the basin of another; Picard iteration, whose matrix holds the loss rate r of the reactions instead
        of their derivative, approaches that stable one. There the reactions enter with the larger of
        their derivative and their loss rate, so that no step is longer than Picard iteration's, and
        Newton's method converges at Picard's rate until the derivative is the larger. (Tried on random
        multistable reactions, every rule that allowed longer steps there, Newton's derivative wherever
        it is non-negative or the loss rate less a fraction of the diagonal dominance of base, ended in the
        basin of another equilibrium in 0.4 to 2 % of 1300 to 1900 cases; this one in none of 5100, Picard
        iteration in 7.) Elsewhere, where the loss rises and the production does not, the derivative is at
        least 0 and Newton's method keeps its speed. The floor keeps the matrix an M-matrix.
        """
        d = self.loss.copy()
        for term, (_, rate), monotone in zip(self.terms, evaluation.outputs, self.monotone):
            if monotone:
                d += term.derivative(c, rate)
        if not self.reactions:
            return d, None
        typical = float(np.max(c, initial=0.0))
        step = _DIFFERENCE_STEP * np.maximum(c, 1e-3 * typical if typical > 0 else 1.0)
        shifted = c + step
        made_slope, lost_slope, rates, independent = np.zeros_like(c), np.zeros_like(c), np.zeros_like(c), True
        for term, (made, lost), monotone in zip(self.terms, evaluation.outputs, self.monotone):
            if not monotone:
                made_up, lost_up = term(shifted)
                independent = independent and np.array_equal(made_up, made) and np.array_equal(lost_up, lost)
                made_slope += (made_up - made) / step
                lost_slope += lost + c * ((lost_up - lost) / step)
                rates += lost
        if independent and not self.uptake:  # linear at c: Newton's matrix is Picard's, also to rounding
            return evaluation.lost.copy(), None
        slope = lost_slope - made_slope
        floored = ((made_slope > 0) | (lost_slope < 0)) & (slope < rates)
        if not floored.any():
            return d + slope, None
        anti = floored & (self.margin + d + slope <= 0)
        return d + np.where(floored, rates, slope), anti

    @functools.cached_property
    def margin(self):
        """Per node, the diagonal dominance of base, ``base_ii - Σ_{j≠i} |base_ij|``, over its row or, where
        base is not symmetric, over its column (upwinded advection is dominant over columns), divided by
        scale: in the units of the derivative. F falls as c rises at a node where ``margin + d ≤ 0``."""
        off = np.asarray(abs(self.base).sum(axis=1 if self.symmetric else 0)).ravel() - np.abs(self.diagonal)
        return np.maximum(self.diagonal - off, 0.0) / self.scale

    def unchanged(self, old, new):
        """Whether the terms are the same in two evaluations."""
        return all(np.array_equal(a, b) for before, after in zip(old.outputs, new.outputs)
                   for a, b in zip(before, after))

    def size(self, c, evaluation):
        """Per node, the size of the terms that make F: ``|base| c + scale (L + Σ_k r_k) c + |source|``; base
        has no positive entries off its diagonal, so ``|base| c = 2 diag(base) c - base c`` for c ≥ 0."""
        return (np.abs(2 * self.diagonal * c - evaluation.transport) + self.scale * evaluation.lost * c
                + np.abs(evaluation.source))

    def at_rounding(self, c, evaluation):
        """Whether F is as small as rounding makes it, so that no iteration can reduce it."""
        return bool(np.all(np.abs(evaluation.residual) <= _ROUNDING * self.size(c, evaluation)))


def _norm(x):
    """The 2-norm, also of vectors whose squares overflow; not finite if an entry is not."""
    value = float(np.linalg.norm(x))
    if np.isfinite(value):
        return value
    scale = float(np.max(np.abs(x), initial=0.0))
    if scale == 0.0 or not np.isfinite(scale):
        return scale
    return scale * float(np.linalg.norm(x / scale))


def _evaluate(nonlinear, c, loss):
    """Production and total loss rate of the terms that depend on the field, at the values c."""
    made, lost = np.zeros_like(c), loss.copy()
    for term in nonlinear:
        production, rate = term(c)
        made += production
        lost += rate
    return made, lost


def _hill_rate(c, K, n):
    """The Hill uptake as a loss rate: c^(n-1) / (K^n + c^n), finite at c = 0."""
    if np.ndim(c) == 0:
        return _hill_rate(np.array([c], dtype=float), K, n)[0]
    c = np.maximum(c, 0.0)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
        K_n = np.float64(K) ** n
        power = c ** (n - 1)
        c_n = power * c
        rate = power / (K_n + c_n)
    if not (np.isfinite(K_n) and K_n >= _TINY):
        return _hill_rate_log(c, K, n)
    # where a power over- or underflows, evaluate in log space; at c = 0 the rate is exact
    suspect = ~(np.isfinite(rate) & np.isfinite(c_n) & (((rate >= _TINY) & (power >= _TINY)) | (c == 0)))
    if suspect.any():
        rate[suspect] = _hill_rate_log(c[suspect], K, n)
    return rate


def _hill_rate_log(c, K, n):
    """:func:`_hill_rate` in log space, for c >= 0 where c**n or K**n over- or underflow."""
    # Evaluate each side of K in log space: c**n and K**n can overflow at finite concentrations.
    with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
        log_c, log_K = np.log(c), np.log(K)
        ratio = log_c - log_K
        log_rate = np.where(ratio <= 0,
                            (n - 1) * ratio - log_K - np.logaddexp(0, n * ratio),
                            -log_c - np.logaddexp(0, -n * ratio))
        rate = np.exp(log_rate)
    return np.where(c == 0, 1 / K if n == 1 else 0.0, rate)


def _hill_derivative(c, K, n, rate=None):
    """d/dc of the Hill uptake h = c^n / (K^n + c^n): n r (1 - h), with the loss rate r = h / c; with a
    given ``rate``, a multiple of r (e.g. by the number of cells), the same multiple of h'."""
    c = np.maximum(c, 0.0)
    if rate is None:
        rate = _hill_rate(c, K, n)
    with np.errstate(divide="ignore", over="ignore", under="ignore", invalid="ignore"):
        log_complement = -np.logaddexp(0.0, n * (np.log(c) - np.log(K)))  # 1 - h = 1 / (1 + (c/K)^n)
        complement = np.exp(log_complement)
        # where 1 - h underflows, the product may not: take it in log space
        return n * np.where(complement >= _TINY, rate * complement, np.exp(np.log(rate) + log_complement))


_TINY = np.finfo(float).tiny  # the smallest normal number




_BLAS_LOCK = threading.Lock()
_BLAS_USERS = [0, None]  # the threads in _single_threaded_blas, and the limit that the first of them set


@contextlib.contextmanager
def _single_threaded_blas():
    """Limit NumPy's and SciPy's BLAS to one thread while a field is updated.

    The solvers spend their time in vector operations (dot products, norms) of lattice size, for
    which waking the BLAS threads costs more than the arithmetic: with 16 threads, a steady solve
    at 200² took 75 ms instead of 21 ms, an implicit step 18 ms instead of 3.6 ms.

    The limit holds for the process: of runs in several threads (a sweep with ``backend="threads"``) the first
    sets it and the last restores it, else one would restore the limit of another for good.
    """
    controller = _blas_controller()
    with _BLAS_LOCK:
        if _BLAS_USERS[0] == 0:
            _BLAS_USERS[1] = controller.limit(limits=1, user_api="blas")
        _BLAS_USERS[0] += 1
    try:
        yield
    finally:
        with _BLAS_LOCK:
            _BLAS_USERS[0] -= 1
            if _BLAS_USERS[0] == 0:
                _BLAS_USERS[1].restore_original_limits()
                _BLAS_USERS[1] = None


@functools.cache
def _blas_controller():
    from threadpoolctl import ThreadpoolController

    _pyamg()  # load every BLAS library the solvers use before the controller looks for them
    return ThreadpoolController()


@functools.cache
def _pyamg():
    """The pyamg module, or None where it is not installed (Python 3.14 until it has wheels)."""
    try:
        import pyamg
    except ImportError:
        return None
    return pyamg


def _non_negative(value, path):
    if isinstance(value, bool) or np.ndim(value) != 0:
        raise ValueError(f"{path} must be a non-negative number")
    try:
        value = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{path} must be a non-negative number") from None
    if not np.isfinite(value) or value < 0:
        raise ValueError(f"{path} must be a non-negative number, got {value}")
    return value


def _advection(value):
    """None, the name of a velocity field, or a vector of finite numbers."""
    if value is None or (isinstance(value, str) and value):
        return value
    if isinstance(value, (str, bytes, Mapping)) or not isinstance(value, (Sequence, np.ndarray)):
        raise TypeError(f"pde.advection must be a velocity vector, e.g. [0.5, 0.0], or the name of a field "
                        f"of velocities; got {value!r}")
    vector = []
    for component in value:
        if isinstance(component, (bool, str)) or np.ndim(component) != 0:
            raise ValueError(f"pde.advection must be a vector of numbers, got {value!r}")
        component = float(component)
        if not np.isfinite(component):
            raise ValueError(f"pde.advection must be finite, got {value!r}")
        vector.append(component)
    return tuple(vector)


def _solver_options(solver, options):
    if not isinstance(options, Mapping):
        raise TypeError("pde.solver_options must be a mapping")
    defaults = _SOLVER_OPTIONS[solver]
    unknown = sorted(set(options) - set(defaults))
    if unknown:
        raise ValueError(f"pde.solver_options {unknown} do not apply to solver {solver!r}; "
                         f"its options are {sorted(defaults)}")
    merged = {**defaults, **options}
    if solver == "explicit":
        if merged["method"] == "LSODA":
            raise ValueError("pde.solver_options method 'LSODA' is not supported: SciPy gives it no sparse "
                             "Jacobian, and its dense one of a whole lattice exhausts memory; use 'BDF' or "
                             "solver='implicit'")
        if merged["method"] not in _EXPLICIT_METHODS:
            raise ValueError(f"pde.solver_options method must be one of {', '.join(_EXPLICIT_METHODS)}")
        for name in ("rtol", "atol") if "atol" in options else ("rtol",):
            merged[name] = _non_negative(merged[name], f"pde.solver_options {name}")
            if merged[name] == 0:
                raise ValueError(f"pde.solver_options {name} must be positive")
        merged["warn_evaluations"] = _positive_integer(merged["warn_evaluations"],
                                                       "pde.solver_options warn_evaluations")
    else:
        if solver == "implicit":
            merged["substeps"] = _positive_integer(merged["substeps"], "pde.solver_options substeps")
        if merged["backend"] not in _BACKENDS:
            raise ValueError(f"pde.solver_options backend must be one of {', '.join(_BACKENDS)}")
        if not isinstance(merged["nonlinear"], str) or merged["nonlinear"] not in _NONLINEAR:
            raise ValueError(f"pde.solver_options nonlinear must be one of {', '.join(_NONLINEAR)}, got "
                             f"{merged['nonlinear']!r}")
        merged["max_iterations"] = _positive_integer(
            options.get("max_iterations", _MAX_ITERATIONS[merged["nonlinear"]]), "pde.solver_options max_iterations")
        merged["rtol"] = _non_negative(merged["rtol"], "pde.solver_options rtol")
        if merged["rtol"] == 0:
            raise ValueError("pde.solver_options rtol must be positive")
    return merged


def _positive_integer(value, path):
    """A whole number of at least 1 (also 2.0) as an int."""
    if (isinstance(value, bool) or not isinstance(value, Real)
            or not (isinstance(value, Integral) or isfinite(value)) or value != int(value) or value < 1):
        raise ValueError(f"{path} must be a positive integer, got {value!r}")
    return int(value)


def _wrapped_axes(lgca) -> tuple[int, ...]:
    """Axes along which the lattice wraps around (as in LatticeState._pad)."""
    ndim = len(lgca.dims)
    return tuple({"periodic": range(ndim), "inflow": range(1, ndim)}.get(lgca.bc, ()))


def _parse_boundary(boundary, lgca):
    """Per axis a pair (lower side, upper side): "periodic", None (no flux) or a fixed value."""
    ndim = len(lgca.dims)
    wrapped = _wrapped_axes(lgca)
    periodic_lattice = len(wrapped) == ndim
    if boundary is None:
        boundary = "periodic" if periodic_lattice else "no_flux"
    if isinstance(boundary, str) and boundary == "periodic":
        if not periodic_lattice:
            raise ValueError(f"pde.boundary 'periodic' needs a periodic lattice; this one has boundary "
                             f"{lgca.bc!r}. Use 'no_flux' or a fixed value, {{'value': ...}}")
    elif periodic_lattice:
        raise ValueError(f"pde.boundary {boundary!r}: the lattice is periodic, so the field must be periodic "
                         "too; leave out boundary or set it to 'periodic'")
    if isinstance(boundary, str) and boundary == "periodic":
        return [("periodic", "periodic")] * ndim
    if isinstance(boundary, Mapping) and set(boundary) != {"value"}:
        allowed = set(_SIDES[:2 * ndim]) | {"default"}
        unknown = sorted(set(boundary) - allowed)
        if unknown:
            raise ValueError(f"pde.boundary has unknown keys {unknown}; per side, use {sorted(allowed)}, "
                             "or {'value': c} for all sides")
        if lgca.geometry not in _PER_SIDE_GEOMETRIES:
            raise ValueError(f"pde.boundary per side is available on 1D, square and cubic lattices, not on "
                             f"{lgca.geometry!r}; give one condition for all sides")
        default = _condition(boundary.get("default", "no_flux"), "pde.boundary.default")
        sides = []
        for axis in range(ndim):
            pair = []
            for side in _SIDES[2 * axis:2 * axis + 2]:
                if axis in wrapped:
                    if side in boundary:
                        raise ValueError(f"pde.boundary.{side}: the lattice wraps around along this axis")
                    pair.append("periodic")
                else:
                    pair.append(_condition(boundary[side], f"pde.boundary.{side}") if side in boundary
                                else default)
            sides.append(tuple(pair))
        return sides
    condition = _condition(boundary, "pde.boundary")
    return [("periodic", "periodic") if axis in wrapped else (condition, condition) for axis in range(ndim)]


def _condition(value, path):
    """None for no flux, a float for a fixed value."""
    if isinstance(value, str) and value == "no_flux":
        return None
    if isinstance(value, Mapping) and set(value) == {"value"}:
        return _non_negative(value["value"], f"{path}.value")
    raise ValueError(f"{path} must be 'no_flux' or {{'value': c}}, got {value!r}")


def _neighbours(lgca, sides):
    """The neighbour of every node through every velocity channel, and the value beyond each edge.

    Returns ``(rows, columns, fixed)``, flattened over nodes and channels (channel ``i`` of node ``x``
    at ``x * b + i``, pairing with ``lgca.c[:, i]``): the node, its neighbour (negative beyond the
    edge) and, for neighbours beyond the edge, the fixed value there (NaN for no flux).
    """
    dims = tuple(int(size) for size in lgca.dims)
    n = prod(dims)
    width = int(lgca.r_int)
    # interior nodes are numbered; ghost nodes hold their node (wrapped) or -1 - (2 axis + side)
    codes = np.arange(n, dtype=float).reshape(dims)
    for axis, (lower, _) in enumerate(sides):
        pad = [(0, 0)] * len(dims)
        pad[axis] = (width, width)
        if lower == "periodic":
            codes = np.pad(codes, pad, mode="wrap")
        else:
            codes = np.pad(codes, pad, mode="constant", constant_values=(-1 - 2 * axis, -2 - 2 * axis))
    interior = tuple(slice(width, width + size) for size in dims)
    neighbours = np.rint(lgca.channel_weight(codes)[interior]).astype(np.int64).reshape(n, -1)
    rows = np.repeat(np.arange(n), neighbours.shape[1])
    columns = neighbours.ravel()
    values = np.array([np.nan if condition is None else condition
                       for pair in sides for condition in (pair if pair[0] != "periodic" else (None, None))])
    fixed = np.full(len(columns), np.nan)
    fixed[columns < 0] = values[-1 - columns[columns < 0]]
    return rows, columns, fixed


def _channel_vectors(lgca):
    """The velocity channels as columns, shape ``(d, b)``, and the weight ``w = 2d / Σ|c_i|²``."""
    d = len(lgca.dims)
    c = np.asarray(lgca.c, dtype=float).reshape(d, -1)
    return c, 2 * d / float(np.sum(c**2))


def _wall_links(lgca, sides, columns):
    """The links along no-flux walls that stand for the diagonal links that end beyond them.

    A diagonal link carries a field along a wall as well as across it. It is reflected: the part ``t`` of its
    vector along the wall connects the node with the next one beside the wall. That is the node at ``t`` on
    the Moore lattice. On the hexagonal lattice it is the neighbour in the same row at the walls in y, for
    which ``t`` is half a link, and the node at the mirrored vector at the walls in x, where the rows end at
    different heights. Every reflected link adds half of ``w (|t| / |distance along the wall|)²`` to the
    conductance between the two nodes, so the matrix stays symmetric, the total is conserved, and a field
    that varies along a wall spreads there as fast as elsewhere.

    Returns ``(a, b, conductance, vector)``: every link from node ``a`` to node ``b`` in both directions, and
    its vector along the wall, shape ``(links, d)``.
    """
    c, w = _channel_vectors(lgca)
    d, b = c.shape
    walls = [axis for axis, pair in enumerate(sides) if None in pair]
    empty = np.zeros(0, dtype=np.int64)
    if not walls or np.count_nonzero(np.abs(c) > 1e-9, axis=0).max(initial=0) < 2:  # no diagonal links
        return empty, empty, np.zeros(0), np.zeros((0, d))
    # which walls a link crosses: bit ``axis`` is set in the ghost nodes beyond the walls of that axis
    width = int(lgca.r_int)
    crossed = np.zeros(tuple(int(size) for size in lgca.dims))
    interior = tuple(slice(width, width + size) for size in crossed.shape)
    for axis, pair in enumerate(sides):
        pad = [(width, width) if other == axis else (0, 0) for other in range(d)]
        crossed = np.pad(crossed, pad, mode="wrap" if pair[0] == "periodic" else "edge")
        if axis in walls:
            for ghosts in (slice(None, width), slice(-width, None)):
                crossed[(slice(None),) * axis + (ghosts,)] += 2**axis
    crossed = np.rint(lgca.channel_weight(crossed)[interior]).astype(np.int64).ravel()
    beyond = np.flatnonzero(crossed)
    crossed = crossed[beyond]
    links = [(empty, empty, np.zeros(0), np.zeros((0, d)))]
    for bits in np.unique(crossed):
        along = np.array([not bits >> axis & 1 for axis in range(d)])
        here = beyond[crossed == bits]
        for channel in range(b):
            t = np.where(along, c[:, channel], 0.0)
            if not np.any(np.abs(t) > 1e-9):
                continue
            partner = _channel_along(c, channel, along, t)
            a = here[here % b == channel] // b
            to = columns[a * b + partner]
            a, to = a[to >= 0], to[to >= 0]
            vector = np.where(along, c[:, partner], 0.0)
            half = np.full(len(a), w * np.sum(t**2) / np.sum(vector**2) / 2)
            links.append((np.minimum(a, to), np.maximum(a, to), half,
                          np.where(a < to, 1.0, -1.0)[:, None] * vector))
    a, to, half, vector = (np.concatenate(parts) for parts in zip(*links))
    # add up the halves of every link once, so that both directions get the same number, also in the last bit
    n = len(columns) // b
    _, first, link = np.unique(a * n + to, return_index=True, return_inverse=True)
    a, to, vector = a[first], to[first], vector[first]
    conductance = np.bincount(link, weights=half, minlength=len(first))
    return (np.concatenate((a, to)), np.concatenate((to, a)), np.concatenate((conductance, conductance)),
            np.concatenate((vector, -vector)))


def _channel_along(c, channel, along, t):
    """The channel to the next node along a wall in the direction ``t``; the mirrored one if none is parallel."""
    parallel = np.flatnonzero(np.all(np.abs(c[~along]) < 1e-9, axis=0)
                              & (t @ c > (1 - 1e-9) * np.linalg.norm(t) * np.linalg.norm(c, axis=0))
                              & np.any(c != 0, axis=0))
    if len(parallel):
        return int(parallel[0])
    mirrored = np.where(along, c[:, channel], -c[:, channel])
    return int(np.argmin(np.sum((c - mirrored[:, None])**2, axis=0)))


def _assemble_laplacian(lgca, sides):
    """Sparse Laplacian over the velocity channels, and the source of fixed values beyond the edge."""
    n = prod(int(size) for size in lgca.dims)
    _, w = _channel_vectors(lgca)
    rows, columns, fixed = _neighbours(lgca, sides)
    inside = columns >= 0
    held = ~inside & ~np.isnan(fixed)  # a fixed value beyond the edge
    a, b, along_wall, _ = _wall_links(lgca, sides, columns)  # no flux reflects the link
    diagonal = -w * np.bincount(rows[inside | held], minlength=n).astype(float)
    diagonal -= np.bincount(a, weights=along_wall, minlength=n)
    source = w * np.bincount(rows[held], weights=fixed[held], minlength=n)
    matrix = sp.coo_matrix((np.concatenate((np.full(inside.sum(), w), along_wall)),
                            (np.concatenate((rows[inside], a)), np.concatenate((columns[inside], b)))), shape=(n, n))
    return (matrix + sp.diags(diagonal)).tocsr(), source


def _assemble_advection(lgca, sides, velocity):
    """``-∇·(v c) ≈ M c + s`` by first-order upwinding over the velocity channels.

    The flux through the face between ``x`` and its neighbour ``x + c_i`` is ``w (v·c_i) c`` with
    ``c`` taken at the upwind node and ``v`` averaged over the two nodes (``velocity`` has shape
    ``(n, d)``). Each face is shared by its two nodes, so the total is conserved; the off-diagonal
    entries are non-negative, so the implicit and steady solutions stay non-negative. No flux reflects
    the faces beyond the edge, as for the diffusion (:func:`_wall_links`); beyond a fixed value, inflow
    brings that value and outflow leaves.
    """
    n = prod(int(size) for size in lgca.dims)
    c, w = _channel_vectors(lgca)
    rows, columns, fixed = _neighbours(lgca, sides)
    along = velocity @ c  # v·c_i at every node, shape (n, b)
    flow = w * along.ravel()  # outward flow through each face
    inside = np.flatnonzero(columns >= 0)
    flow[inside] = w * (along.ravel()[inside] + along[columns[inside], inside % c.shape[1]]) / 2
    inside = columns >= 0
    beyond = ~inside & ~np.isnan(fixed)
    open_face = inside | beyond
    outflow = open_face & (flow > 0)
    inflow = flow < 0
    # (an empty bincount is of integers, even with weights)
    diagonal = -np.bincount(rows[outflow], weights=flow[outflow], minlength=n).astype(float)
    source = np.bincount(rows[inflow & beyond], weights=-flow[inflow & beyond] * fixed[inflow & beyond],
                         minlength=n).astype(float)
    taken = inflow & inside
    a, b, conductance, vector = _wall_links(lgca, sides, columns)
    along_wall = conductance * np.sum((velocity[a] + velocity[b]) / 2 * vector, axis=1)
    diagonal -= np.bincount(a, weights=np.maximum(along_wall, 0.0), minlength=n)
    back = along_wall < 0
    matrix = sp.coo_matrix((np.concatenate((-flow[taken], -along_wall[back])),
                            (np.concatenate((rows[taken], a[back])), np.concatenate((columns[taken], b[back])))),
                           shape=(n, n))
    return (matrix + sp.diags(diagonal)).tocsr(), source


# ---------------------------------------------------------------- registration

_FAMILIES = ("classical", "nove", "ib", "nove_ib")

PDE_INFO = PluginInfo(
    name="pde",
    operator_kind="field",
    backend_families=_FAMILIES,
    parameters={
        "field": ParameterSpec(required=True, type_label="string",
                               description="Name of the field in StateSpec.fields that the equation updates."),
        "diffusion": ParameterSpec(default=0.0, type_label="finite scalar",
                                   description="Diffusion coefficient D in nodes² per time step."),
        "decay": ParameterSpec(default=0.0, type_label="finite scalar",
                               description="Loss rate per time step everywhere."),
        "production": ParameterSpec(default=0.0,
                                    description="Production per node and time step independent of the "
                                                "cells: a number or the name of a field."),
        "cells": ParameterSpec(default=[],
                               description="Secretion and uptake by cells: a list of mappings such as "
                                           "{'production': r}, {'uptake': r} or {'uptake': r, "
                                           "'saturation': K, 'n': 1}, optionally with 'species' and "
                                           "'channels'. In identity-based models r may name a cell trait."),
        "reactions": ParameterSpec(default=[],
                                   description="Reactions registered with lgca.fields.reaction: a list of "
                                               "mappings {'name': ..., parameter: value, ...}."),
        "advection": ParameterSpec(default=None,
                                   description="Velocity v of the advection term -div(v c) in nodes per "
                                               "time step: a vector with one component per dimension, or "
                                               "the name of a field of velocities, shape dims + (d,)."),
        "boundary": ParameterSpec(default=None,
                                  description="'periodic' (periodic lattices), 'no_flux' (default "
                                              "otherwise), {'value': c} or, on 1D, square and cubic "
                                              "lattices, one condition per side ('x-', 'x+', ...)."),
        "solver": ParameterSpec(default="implicit", allowed_values=SOLVERS,
                                description="'implicit' (backward Euler, stable, keeps c >= 0), "
                                            "'explicit' (scipy.integrate.solve_ivp with error control) or "
                                            "'steady' (the field at equilibrium with the cells at every "
                                            "step, for fields much faster than the cells)."),
        "solver_options": ParameterSpec(default={},
                                        description="Implicit and steady: backend ('auto', 'direct', "
                                                    "'cg', 'amg'), rtol, max_iterations, nonlinear "
                                                    "('newton' or 'picard'); implicit also substeps. "
                                                    "Explicit: method, rtol, atol, warn_evaluations."),
    },
    conservation_law=_law_for_kind("field"),
    port_status="native",
    test_status="unit_tested",
    description="Updates a field by one time step of a reaction-advection-diffusion equation, "
                "dc/dt = D Laplace(c) - div(v c) + P - L c, with secretion and uptake by the cells "
                "and reactions of your own.",
)


def _pde_factory(parameters: Mapping[str, Any] | None = None) -> PDEOperator:
    return PDEOperator(PDE_INFO, parameters)


register_plugin(PDE_INFO, _pde_factory)
