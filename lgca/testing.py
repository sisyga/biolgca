"""Check a new interaction on every lattice and model family it claims to support.

:func:`check_interaction` runs an interaction on small seeded models of every
declared geometry and family, with one and two species and with periodic and
reflecting boundaries, and checks the properties every interaction must have.
It is meant as a one-line test::

    def test_crowding_death():
        check_interaction(crowding_death, parameters={"r_d": 0.2})
"""

from __future__ import annotations

import contextlib
import copy
import numbers
import os
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ._warnings import is_user_code
from .lattice_state import ContractWarning

__all__ = ["ContractWarning", "InteractionCheckError", "InteractionReport", "check_interaction",
           "strict_contracts"]

_DIMS = {"lin": (16,), "square": (8, 6), "hex": (8, 6), "cubic": (4, 4, 3), "moore": (4, 3, 3)}
_LARGE_DIMS = {"lin": (4000,), "square": (60, 60), "hex": (60, 60), "cubic": (16, 16, 16), "moore": (12, 12, 12)}
_VELOCITIES = {"lin": 2, "square": 4, "hex": 6, "cubic": 6, "moore": 26}
_BOUNDARIES = ("periodic", "reflecting")
_IDENTITY = ("ib", "nove_ib")
_STEPS = 3


class InteractionCheckError(AssertionError):
    """Raised by :func:`check_interaction` when a check fails; the message is the report.

    If the rule raised, the first of its errors is the ``__cause__``, with the traceback that leads to
    the line of the rule.
    """


@contextlib.contextmanager
def strict_contracts():
    """Turn :class:`~lgca.lattice_state.ContractWarning` into an error, e.g. in tests of rules.

    A rule that does what its kind does not allow then raises before the
    operation changes anything, instead of warning once and going on as the
    wider kind, also in a model that has warned before. Equivalent to
    ``warnings.simplefilter("error", ContractWarning)`` within the block; a
    test suite can also set it for every test, e.g. with
    ``filterwarnings = ["error::lgca.ContractWarning"]`` in pytest's
    configuration. The worker processes of :func:`lgca.study.sweep` take the
    setting over.

    Examples
    --------
    >>> from lgca.testing import strict_contracts
    >>> with strict_contracts():                 # doctest: +SKIP
    ...     model.step()
    """
    with warnings.catch_warnings():
        warnings.simplefilter("error", ContractWarning)
        yield


@dataclass
class InteractionReport:
    """Outcome of :func:`check_interaction`, one row per model checked."""

    name: str
    rows: list[tuple[str, list[str]]] = field(default_factory=list)
    growth: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.failures

    @property
    def failures(self) -> list[str]:
        failed = [f"{case}: {problem}" for case, problems in self.rows for problem in problems]
        return failed + self.growth

    def __str__(self) -> str:
        checked = len(self.rows)
        outcome = "all passed" if self.passed else f"{len(self.failures)} problems"
        lines = [f"check_interaction({self.name!r}): {checked} models checked, {outcome}"]
        lines += [f"  - {failure}" for failure in self.failures]
        return "\n".join(lines)


def check_interaction(
    rule,
    parameters: Mapping[str, Any] | None = None,
    *,
    geometries: Sequence[str] | None = None,
    families: Sequence[str] | None = None,
    n_species: Sequence[int] | None = None,
    density: float | None = None,
    seed: int = 0,
    expected_growth=None,
    prepare=None,
    traits: Mapping[str, Any] | None = None,
    fields: Mapping[str, Any] | None = None,
    raise_on_failure: bool = True,
) -> InteractionReport:
    """Run an interaction on small models and check what every interaction must do.

    For every geometry, family and number of species the rule supports, and
    for periodic and reflecting boundaries, the rule is applied for a few
    steps to a random seeded state. The checks are:

    - the state keeps its shape and type, and changes to ghost nodes do not
      reach the lattice through the boundary conditions;
    - channels hold non-negative whole numbers of cells, at most one per
      channel and species with volume exclusion;
    - the rule uses only operations its kind allows, under
      :func:`strict_contracts`, and the conservation law of the kind holds
      at every node (a reorientation keeps the cells of each species, a
      phenotype switch the cells), and so does momentum if the rule
      declares it;
    - the same seed gives the same result.

    A reorientation term (:func:`lgca.reorientation_term <lgca.rules.reorientation_term>`) is
    checked as the one term of a :class:`~lgca.pipeline.ReorientationSpec`, with ``beta`` and its
    parameters from ``parameters``: as a reorientation, which must give the same result for the same
    seed.

    Parameters
    ----------
    rule : Interaction, ReorientationCue or str
        A rule made with :func:`lgca.interaction <lgca.rules.interaction>`, a reorientation term, or
        the name of a registered interaction.
    parameters : mapping, optional
        Parameters of the rule.
    geometries, families : str or sequence of str, optional
        Restrict the models checked. Default: what the rule declares. An
        unknown name raises ``ValueError``.
    n_species : int or sequence of int, optional
        Numbers of species of the models checked. Default: what the rule
        declares, or one and two species (two and three for a classical
        phenotype switch; identity-based models have one). Other numbers than
        one leave out the identity-based families, unless ``families`` names
        them, which is an error. Raises ``ValueError`` if no model is left to
        check.
    density : float, optional
        Mean number of cells per node of the random initial states. Default:
        40% of the channels of all species.
    seed : int, default=0
        Seed of the models.
    expected_growth : float or sequence of float, optional
        Expected relative change of the number of cells (of each species) in
        one step at the given density, e.g. ``-0.2`` for a death probability
        of 0.2. It is compared with one step on a large lattice, within four
        standard errors, once the other checks have passed. One value per
        species is compared with the models of that many species.
    prepare : callable, optional
        ``prepare(state)`` arranges each random initial state before the
        rule runs, for rules that expect a layout, e.g. resting cells only
        in rest channels. It receives a
        :class:`~lgca.lattice_state.LatticeState` and assigns
        ``state.counts``.
    traits : mapping, optional
        Initial cell traits of identity-based models, as in
        ``StateSpec(traits=...)``, for rules that read traits.
    fields : mapping, optional
        Fields of the models, as in ``StateSpec(fields=...)``, for rules
        that read fields with ``state.field``: a number (the same value at
        every node), or a function of the lattice shape ``dims`` that returns
        the array, e.g. ``{"oxygen": lambda dims: np.linspace(0, 1, dims[0])}``
        for a gradient along the first axis (it broadcasts). An array of shape
        ``dims + (d,)`` is a vector field, e.g. ``{"flow": lambda dims:
        np.ones(dims + (len(dims),))}``.
    raise_on_failure : bool, default=True
        Raise :class:`InteractionCheckError` if a check fails.

    Returns
    -------
    InteractionReport
    """
    from .pipeline import _REORIENTATION_TERMS, _TERM_ALIASES, ReorientationSpec
    from .plugins import default_registry, describe_plugin
    from .rules import FAMILIES, GEOMETRIES, Interaction, ReorientationCue, _names

    if geometries is not None:
        geometries = _names("geometries", geometries, GEOMETRIES, allow_empty=True)
    if families is not None:
        families = _names("families", families, tuple(FAMILIES), allow_empty=True,
                          hint="n_species=(2,) checks models with two species")
    if isinstance(n_species, numbers.Integral):
        n_species = (n_species,)
    if isinstance(rule, str):  # the rule registered under the name, with what it declares
        name = describe_plugin(rule).name
        rule = getattr(default_registry.resolve(name), "rule", name)
    entry = None
    if isinstance(rule, ReorientationCue):  # a term runs as the one term of a reorientation
        info = rule.info
        if _REORIENTATION_TERMS.get(_TERM_ALIASES.get(rule.name, rule.name)) is not rule:
            raise ValueError(f"check_interaction: models find a reorientation term by its name, and {rule.name!r} "
                             "is not registered or names another term; register this one under a name of its own")
        declared_geometries = tuple(_DIMS)
        declared = [(family, count) for family in info.backend_families for count in (1, 2)
                    if family not in _IDENTITY or count == 1]
        entry = ReorientationSpec(terms=[rule(**dict(parameters or {}))])
        kind, momentum = "reorientation", False
    elif isinstance(rule, Interaction):
        info = rule.info
        declared_geometries = rule.geometries
        supported = getattr(rule, "species_numbers", None)  # of the stack of a legacy name
        # identity-based models have one species; a classical phenotype is a species, so it needs two
        declared = [(family, count) for family in rule.families
                    for count in (supported if supported is not None
                                  else (rule.n_species,) if rule.n_species is not None
                                  else (1,) if family in _IDENTITY
                                  else (2, 3) if rule.kind == "phenotype_switch" else (1, 2))
                    if family not in _IDENTITY or count == 1]
        if not _is_registered(rule):  # its name stands for another rule, or for none: run this very rule
            entry = rule._factory(dict(parameters or {}))
    else:
        if isinstance(rule, Mapping):
            raise TypeError("check_interaction takes the rule and its parameters separately, e.g. "
                            f"check_interaction({rule.get('name', 'rule')!r}, {rule.get('parameters', {})!r}), "
                            "got an operator entry")
        # built-in plugins name their families: "multispecies" means classical with several species
        # operator classes name their families: "multispecies" means that they work with several species
        info = describe_plugin(str(rule))
        declared_geometries = tuple(_DIMS)
        backends = info.backend_families
        counts = (1,)
        if "multispecies" in backends:
            counts = (2, 3) if info.operator_kind == "phenotype_switch" else (1, 2)
        declared = [(family, count) for family in backends if family in FAMILIES
                    for count in ((1,) if family in _IDENTITY else counts)]
        if "multispecies" in backends and not {"classical", "nove"} & set(backends):
            declared.append(("classical", 2))
    if not isinstance(rule, ReorientationCue):
        kind = info.operator_kind
        momentum = info.conservation_law.conserves_momentum is True
    if entry is None:
        entry = {"name": info.name, "parameters": dict(parameters or {})}
    geometries = tuple(declared_geometries if geometries is None else geometries)
    models = list(dict.fromkeys(declared))
    if families is not None or n_species is not None:
        # an identity-based family with two species is an error if both are given, else it is left out
        explicit = families is not None and n_species is not None
        families = dict.fromkeys(family for family, _ in declared) if families is None else families
        n_species = dict.fromkeys(count for _, count in declared) if n_species is None else n_species
        models = [(family, count) for family in families for count in n_species
                  if explicit or family not in _IDENTITY or count == 1]
    if not geometries or not models:  # an empty report would pass without checking anything
        raise ValueError(f"check_interaction({info.name!r}): no model to check; the rule declares the "
                         f"families {', '.join(dict.fromkeys(f for f, _ in declared)) or 'none'} with "
                         f"{', '.join(map(str, dict.fromkeys(c for _, c in declared))) or 'no'} species, "
                         f"and the geometries {', '.join(declared_geometries) or 'none'}; choose "
                         "families, n_species and geometries among them")
    if expected_growth is not None:
        expected_growth = np.atleast_1d(np.asarray(expected_growth, dtype=float))
        # one value per species is compared with the models of that many species
        growing = [(family, count) for family, count in models if len(expected_growth) in (1, count)]
        if not growing:
            raise ValueError(f"expected_growth has {len(expected_growth)} values, one per species, but no model "
                             f"checked has {len(expected_growth)} species; give one value, or models of that many "
                             "species with n_species")

    report = InteractionReport(info.name)
    errors = []  # the exceptions the rule raised: the first becomes the cause of InteractionCheckError
    with _every_warning_once():
        for geometry in geometries:
            for family, species in models:
                for boundary in _BOUNDARIES:
                    case = f"{geometry}, {family}, {species} species, {boundary}"
                    setup = _Setup(geometry, family, species, boundary, density, seed, traits=traits, fields=fields)
                    report.rows.append((case, _check_case(entry, setup, kind, momentum, prepare, errors)))
        if expected_growth is not None and report.passed:
            report.growth = _check_growth(entry, geometries[0], growing, density, seed, expected_growth,
                                          prepare, traits, fields, errors)
    if raise_on_failure and not report.passed:
        raise InteractionCheckError(str(report)) from (errors[0] if errors else None)
    return report


@contextlib.contextmanager
def _every_warning_once():
    """Show a warning that several of the checked models give, e.g. of a misspelt state.count, only once."""
    shown = []
    try:
        with warnings.catch_warnings(record=True) as shown:
            yield
    finally:
        for warning in {(str(w.message), w.filename, w.lineno): w for w in shown}.values():
            warnings.warn_explicit(warning.message, warning.category, warning.filename, warning.lineno)


def _is_registered(rule) -> bool:
    """Whether models that name ``rule`` run this very rule."""
    from .operator_registry import UnknownPluginError
    from .plugins import default_registry

    try:
        return getattr(default_registry.resolve(rule.name), "rule", None) is rule
    except UnknownPluginError:
        return False


@dataclass(frozen=True)
class _Setup:
    geometry: str
    family: str
    n_species: int
    boundary: str
    density: float | None
    seed: int
    large: bool = False
    traits: Any = None
    fields: Any = None

    def spec(self, entry):
        from .model import Description, ModelSpec, SpaceSpec, StateSpec, TimeSpec
        from .pipeline import InteractionPipelineSpec

        channels = _VELOCITIES[self.geometry] + 1
        density = 0.4 * channels * self.n_species if self.density is None else self.density
        dims = (_LARGE_DIMS if self.large else _DIMS)[self.geometry]
        fields = {name: value(dims) if callable(value) else value for name, value in (self.fields or {}).items()}
        fields = {name: _field_on(name, value, dims) for name, value in fields.items()}
        return ModelSpec(
            description=Description(title="check_interaction"),
            space=SpaceSpec(geometry=self.geometry, dims=dims, boundary=self.boundary),
            state=StateSpec(density=density, restchannels=1, volume_exclusion=self.family in ("classical", "ib"),
                            identity_based=self.family in _IDENTITY, n_species=self.n_species,
                            traits=dict(self.traits or {}) if self.family in _IDENTITY else {}, fields=fields),
            time=TimeSpec(steps=_STEPS, seed=self.seed),
            dynamics=InteractionPipelineSpec(operators=[entry], propagation=False),
        )


def _build(entry, setup, prepare=None):
    from .lattice_state import LatticeState
    from .model import build_model

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        warnings.simplefilter("error", ContractWarning)  # e.g. a stack narrower than its operators
        compiled = build_model(setup.spec(entry))
    if prepare is not None:
        state = LatticeState(compiled.lgca)
        prepare(state)
        state.commit()
    return compiled


def _check_case(entry, setup, kind, momentum, prepare, errors=None) -> list[str]:
    try:
        with strict_contracts():
            first = _run(entry, setup, kind, momentum, prepare)
            second = _run(entry, setup, kind, momentum, prepare)
    except _Problems as problems:
        return problems.messages
    except Exception as exc:  # noqa: BLE001 - any error of the rule is reported, and kept (see errors)
        return [_error_message(exc, errors)]
    different = [name for name, values in first.items() if not _equal(values, second[name])]
    if different:
        return [(f"the same seed gave different results ({', '.join(different)}); "
                 "draw random numbers only from state.rng")]
    return []


def _error_message(exc, errors) -> str:
    """An error of the rule as a line of the report; the error itself is kept in ``errors``."""
    from .cells import UnknownTraitError
    from .lattice_state import UnknownFieldError

    if errors is not None:
        errors.append(exc)
    # the models are check_interaction's: what they lack is given to it, not to a StateSpec
    hint = ("; give it with check_interaction(..., fields={...})" if isinstance(exc, UnknownFieldError)
            else "; give it with check_interaction(..., traits={...})" if isinstance(exc, UnknownTraitError)
            else "")
    return f"{type(exc).__name__}: {exc}{_where(exc)}{hint}"


def _equal(a, b) -> bool:
    return np.array_equal(a, b, equal_nan=a.dtype.kind == "f" and b.dtype.kind == "f")


def _field_on(name, value, dims):
    """A field value on the lattice: a number, an array of shape ``dims`` or ``dims + (...)`` (a vector per
    node), or a 1-D profile along axis 0."""
    shape = np.shape(value)
    if shape == () or shape[:len(dims)] == tuple(dims):
        return value
    if len(shape) == 1:  # the docstring's gradient: it runs along the first axis
        value = np.reshape(value, (-1,) + (1,) * (len(dims) - 1))
    try:
        return np.broadcast_to(value, dims)
    except ValueError:
        raise ValueError(f"fields[{name!r}] has shape {shape}, which does not fit the lattice of shape {dims}; "
                         "give a number or a function of dims that returns an array of shape dims, or dims + (d,) "
                         "for a vector field") from None


def _where(exc) -> str:
    """`` (file:line)`` of the innermost frame of ``exc`` outside lgca, e.g. the line of the rule."""
    found, tb = None, exc.__traceback__
    while tb is not None:
        if is_user_code(tb.tb_frame.f_code.co_filename):
            found = tb
        tb = tb.tb_next
    if found is None and exc.__cause__ is not None:  # the pipeline put the name of the operator in front
        return _where(exc.__cause__)
    return "" if found is None else f" ({os.path.basename(found.tb_frame.f_code.co_filename)}:{found.tb_lineno})"


class _Problems(Exception):
    def __init__(self, messages):
        super().__init__("; ".join(messages))
        self.messages = messages


def _run(entry, setup, kind, momentum, prepare):
    compiled = _build(entry, setup, prepare)
    lgca, operator = compiled.lgca, compiled.pipeline.operators[0]
    spatial = len(lgca.dims)
    ghosts = np.ones(lgca.nodes.shape[:spatial], dtype=bool)
    ghosts[lgca.nonborder] = False
    for step in range(1, _STEPS + 1):
        lgca.apply_boundaries()
        lgca.update_dynamic_fields()
        before = copy.deepcopy(lgca.nodes)  # with the label lists, which an operator may change in place
        operator.apply(compiled.context, step)
        problems = _compare(lgca, before, kind, momentum)
        if not problems:
            problems = _ghost_leaks(lgca, before, ghosts)
        if problems:
            raise _Problems([f"step {step}: {problem}" for problem in problems])
        lgca.propagation()
    result = {"cells": lgca.nodes.copy()}
    if _is_identity(lgca):
        result.update({f"trait {name!r}": np.array(values) for name, values in lgca.props.items()})
    result.update({f"field {name!r}": np.array(getattr(lgca, name)) for name in setup.fields or {}})
    return result


def _ghost_leaks(lgca, before, ghosts) -> list[str]:
    """Apply the boundary conditions with and without the rule's changes to ghost nodes.

    Ghost nodes are overwritten by periodic boundaries but are added to the
    lattice by reflecting ones, so changing them can create or remove cells.
    """
    after = lgca.nodes.copy()
    restored = after.copy()
    restored[ghosts] = before[ghosts]
    lgca.nodes = restored
    lgca.apply_boundaries()
    expected = lgca.nodes.copy()
    lgca.nodes = after
    lgca.apply_boundaries()
    if not np.array_equal(lgca.nodes[lgca.nonborder], expected[lgca.nonborder]):
        return [("changes to ghost nodes reach the lattice through the boundary conditions; "
                 "change only the interior (state.commit() does this)")]
    return []


def _compare(lgca, before, kind, momentum) -> list[str]:
    nodes = lgca.nodes
    if nodes.shape != before.shape:
        return [f"the state changed shape from {before.shape} to {nodes.shape}"]
    if nodes.dtype != before.dtype:
        return [f"the state changed type from {before.dtype} to {nodes.dtype}"]
    problems = []
    old, new = before[lgca.nonborder], nodes[lgca.nonborder]
    if kind == "field" and not np.array_equal(old, new):
        problems.append("a field rule changes fields only, but it changed cells")
    if _is_identity(lgca):
        problems += _label_problems(old, new, kind)
        old, new = lgca._channel_counts(old), lgca._channel_counts(new)
    elif nodes.dtype != bool and np.any(nodes < 0):
        problems.append("a channel holds a negative number of cells")
    if new.ndim == len(lgca.dims) + 1:
        old, new = old[..., None, :], new[..., None, :]
    old, new = old.astype(np.int64), new.astype(np.int64)
    law = {"reorientation": ((-1,), "the number of cells of each species"),
           "phenotype_switch": ((-2, -1), "the number of cells")}.get(kind)
    if law is not None:
        axes, what = law
        changed = np.any(np.atleast_1d(old.sum(axis=axes) != new.sum(axis=axes)).reshape(lgca.dims + (-1,)),
                         axis=-1)
        if np.any(changed):
            problems.append(f"a {kind} must keep {what} at every node; it changed at {int(changed.sum())} nodes")
    if momentum:
        velocity = lgca.velocitychannels
        c = np.asarray(lgca.c, dtype=float)
        change = (new - old)[..., :velocity].sum(axis=-2) @ c.T
        changed = np.any(np.abs(change) > 1e-6, axis=-1)
        if np.any(changed):
            problems.append(f"momentum is declared conserved but changed at {int(changed.sum())} nodes")
    return problems


def _is_identity(lgca):
    from .ib_base import IBLGCA_base

    return isinstance(lgca, IBLGCA_base)


def _labels_per_node(nodes):
    """Sorted labels of every node of an interior array of labels or label lists."""
    flat = nodes.reshape(-1, nodes.shape[-1])
    if flat.dtype == object:
        return [sorted(label for channel in node for label in channel) for node in flat]
    return [sorted(node[node > 0].tolist()) for node in flat]


def _label_problems(old, new, kind) -> list[str]:
    """Labels must stay unique; a reorientation or phenotype switch keeps each node's cells."""
    before, after = _labels_per_node(old), _labels_per_node(new)
    labels = [label for node in after for label in node]
    problems = [] if len(labels) == len(set(labels)) else ["two cells carry the same label"]
    if kind in ("reorientation", "phenotype_switch") and before != after:
        moved = sum(a != b for a, b in zip(before, after))
        problems.append(f"a {kind} must keep the cells (labels) of every node; they changed at {moved} nodes")
    return problems


def _cells_per_species(lgca, n_species):
    """Cells of each species at every interior node, shape ``(nodes, n_species)``."""
    interior = lgca.nodes[lgca.nonborder]
    if _is_identity(lgca):
        interior = lgca._channel_counts(interior)
    interior = np.asarray(interior, dtype=np.int64)
    return interior.reshape(-1, n_species, lgca.K).sum(axis=2)


def _check_growth(entry, geometry, models, density, seed, expected, prepare, traits=None, fields=None,
                  errors=None) -> list[str]:
    problems = []
    for family, species in models:
        setup = _Setup(geometry, family, species, "periodic", density, seed, large=True, traits=traits,
                       fields=fields)
        try:
            with strict_contracts():
                compiled = _build(entry, setup, prepare)
                lgca = compiled.lgca
                lgca.apply_boundaries()
                lgca.update_dynamic_fields()
                cells = _cells_per_species(lgca, species)
                compiled.pipeline.operators[0].apply(compiled.context, 1)
                change = _cells_per_species(lgca, species) - cells
        except Exception as exc:  # noqa: BLE001 - reported like the errors of the other checks
            problems.append(f"growth ({geometry}, {family}, {species} species): {_error_message(exc, errors)}")
            continue
        start = cells.sum(axis=0)
        measured = change.sum(axis=0) / np.maximum(start, 1)
        target = np.broadcast_to(expected, measured.shape)
        # the standard error from the scatter between the nodes: births and deaths that cancel in the mean do
        # not cancel in it; at least that of rare independent events, for rules whose few events miss the sample
        scatter = np.sqrt(((change - measured * cells) ** 2).sum(axis=0)) / np.maximum(start, 1)
        tolerance = 4 * np.maximum(np.sqrt(np.maximum(np.abs(target), 1e-3) / np.maximum(start, 1)), scatter)
        for index in np.flatnonzero(np.abs(measured - target) > tolerance):
            problems.append(
                f"growth ({geometry}, {family}, {species} species, species {index}): measured "
                f"{measured[index]:+.4f} per step, expected {target[index]:+.4f} "
                f"(tolerance {tolerance[index]:.4f}, {start[index]} cells)")
    return problems
