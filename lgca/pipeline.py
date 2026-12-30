"""Composable interaction pipeline for LGCA models."""

from __future__ import annotations

import copy
import difflib
import functools
import itertools
import sys
import time
import types
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from math import comb
from typing import Any

import numpy as np

from ._warnings import warn_user
from .lattice_state import channel_mask, occupations
from .operator_base import _COPYING_TEMPLATES, array_defaults, read_only
from .operator_registry import UnknownPluginError
from .plugins import (
    ConservationLaw,
    InteractionOperator,
    PluginInfo,
    ReorientationOperator,
    create_plugin,
    describe_plugin,
    list_plugins,
    register_shipped,
)


@dataclass(frozen=True)
class BirthDeathSpec:
    """A registered interaction that creates or removes cells.

    Equivalent to ``{"name": name, "parameters": parameters}`` in
    :attr:`InteractionPipelineSpec.operators`.

    Attributes
    ----------
    name : str
        Registered name, e.g. ``"birth_death"`` or ``"go_or_grow.growth"``;
        see :func:`lgca.plugins.list_plugins`.
    parameters : mapping, default={}
        Interaction parameters; omitted ones take their documented defaults.
    """

    name: str
    parameters: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PhenotypeSwitchSpec:
    """A registered interaction in the phenotype-switching phase of a time step.

    ``PhenotypeSwitchSpec(name="phenotype_switch", parameters={"rates": R})``
    lets cells of a multispecies LGCA change their species: each cell of
    species ``a`` becomes species ``b`` with probability ``R[a][b]`` per time
    step (the diagonal is ignored); the rates may respond to cues of the
    surroundings (:mod:`lgca.switching`). The number of cells at a node is
    conserved; a switching cell goes to a random channel of its new species
    and, with volume exclusion, fails if that channel is occupied. A
    phenotype switch needs several species (identity-based models change
    traits with ``trait_switch``); moving cells between velocity and rest
    channels of one species, as ``go_or_rest`` does, is a reorientation.

    Attributes
    ----------
    name : str
        Registered name, e.g. ``"phenotype_switch"``.
    parameters : mapping, default={}
        Interaction parameters.
    """

    name: str
    parameters: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ReorientationTermSpec:
    """One directional cue in a :class:`ReorientationSpec`.

    Each term scores every candidate channel state ``s'`` of a node. The
    sampler adds the scores weighted by ``beta``; see :class:`ReorientationSpec`.
    ``J(s')`` is the flux of the candidate state (the sum of the velocity
    vectors of its occupied channels) and gradients are in lattice units.

    ``"random_walk"`` (alias ``"uniform"``)
        Score 0: all states are equally likely.
    ``"persistent_walk"`` (alias ``"persistent_motion"``)
        ``J(s) · J(s')``: cells keep the direction they had at this node.
    ``"polar_alignment"``
        ``J_nb · J(s')``, with ``J_nb`` the flux of the neighbouring nodes:
        cells move in the direction of their neighbours. Parameters
        ``include_center`` and ``normalize`` (divide by the number of cells).
    ``"nematic_alignment"`` (alias ``"nematic"``)
        Rewards sharing an axis with neighbouring cells; opposite directions
        count the same.
    ``"aggregation"``
        ``∇ρ · J(s')``: cells move up the gradient of the cell density ``ρ``.
    ``"chemotaxis"``
        ``∇f · J(s')`` for the scalar field named by ``parameters["field"]``
        in :attr:`StateSpec.fields <lgca.model.StateSpec.fields>`.
    ``"contact_guidance"``
        ``Σ ((n · c_i)² - |c_i|² / dim)`` over occupied velocity channels ``i``,
        with ``n`` the unit director and ``dim`` the spatial dimension: cells move
        along the axis of the director field named by ``parameters["field"]``
        (default ``"director"``). Only its direction matters.
    ``"resting_bias"``
        Number of cells in rest channels: cells prefer to rest.
    ``"resting"``
        A cell alone at its node rests with the switching probability
        ``parameters["probability"]`` (:mod:`lgca.switching`; default the
        go-or-grow switch of the density): go-or-rest as a term.

    New terms are written with :func:`lgca.reorientation_term <lgca.rules.reorientation_term>`; the built-in
    terms above are defined the same way in :mod:`lgca.builtin_rules`, and
    each of them is also an operator of its own (one cue), e.g.
    ``{"name": "chemotaxis", "parameters": {"beta": 2.0, "field": "signal"}}``.

    Attributes
    ----------
    name : str
        One of the names above or of a term defined with
        :func:`lgca.reorientation_term <lgca.rules.reorientation_term>`; :func:`list_reorientation_terms`
        lists them.
    beta : float, default=1.0
        Weight (sensitivity) of the term; 0 switches it off, negative values
        reverse the preference.
    parameters : mapping, default={}
        ``{"field": name}`` for ``chemotaxis`` and ``contact_guidance``.
    species : int, optional
        Apply the term only to cells of this species (zero-based index).
    sensed_species : int or list of int, optional
        The species whose cells the term senses, for terms computed from the
        cells, e.g. ``polar_alignment`` with ``sensed_species=1``: align with
        the cells of species 1 only. Default: all cells.
    trait : str, optional
        Identity-based models: the name of a cell trait that scales the term
        for every cell, e.g. an alignment strength per cell. A cell's score
        in channel ``i`` is then ``beta * trait * w_i``.
    """

    name: str
    beta: float = 1.0
    parameters: Mapping[str, Any] = field(default_factory=dict)
    species: int | None = None
    trait: str | None = None
    sensed_species: int | Sequence[int] | None = None


@dataclass(frozen=True)
class ReorientationSpec:
    """Stochastic reorientation that combines several directional cues.

    At every node, the cells choose a new channel state ``s'`` among all states
    with the same number of cells, with probability
    ``P(s') ∝ exp(Σ_k beta_k · G_k(s'))``, where ``G_k`` are the scores of the
    terms. All terms thus act in one decision instead of one after another.
    The number of cells of each species is conserved.

    This is the rule with volume exclusion. Without it, every cell chooses
    its channel ``i`` independently with ``P(i) ∝ exp(Σ_k beta_k · w_ki)``,
    where ``w_ki`` is the score of one cell in channel ``i``. Identity-based
    models update their cell numbers in the same way and then place the
    node's cells on the occupied channels at random. Supported for every
    model family, with one or several species.

    Terms with a ``trait`` give every cell of an identity-based model its own
    weight, so the cells of a node are no longer interchangeable. Without
    volume exclusion each cell still chooses its channel on its own, exactly.
    With volume exclusion, the labelled state of a node is drawn as a whole.
    The draw is exact if up to 8 channels take part. With more channels, a
    Markov chain starts from a random arrangement of the node's cells, and
    in each of its ``sweeps`` every pair of channels swaps its contents once
    with the heat-bath probability. With a single cue, the default of ten
    sweeps reached the Boltzmann distribution within sampling noise at all
    cell numbers tested. Where strong cues rank the channels differently for
    the cells of a node (a cue with a ``trait`` next to another cue, or
    :class:`~lgca.rules.CellWeights`), the chain can be caught in a state
    that no single swap improves. For two cues of strength ``beta = 5`` on a
    hexagonal lattice with 9 channels, ten sweeps are nearly exact; for
    ``beta = 8``, 100 sweeps are needed; for ``beta = 15``, 100 sweeps can
    give the same wrong distribution as ten. With cues that strong, use at
    most 8 channels.

    Attributes
    ----------
    terms : sequence of ReorientationTermSpec, default=()
        The cues. Without terms, the reorientation is a random walk.
    sampler : str, default="boltzmann"
        The sampling rule; only ``"boltzmann"`` is available.
    parameters : mapping, default={}
        ``{"species": [0]}``: only the cells of these species move; the
        others keep their channels. ``{"channels": "velocity"}``: only the
        cells in these channels move, and only among them.
        ``{"sweeps": 10}``: length of the Markov chain for terms with a
        ``trait`` in identity-based models with volume exclusion, used if
        more than 8 channels take part.

    Examples
    --------
    >>> ReorientationSpec(terms=[
    ...     ReorientationTermSpec(name="polar_alignment", beta=1.5),
    ...     ReorientationTermSpec(name="chemotaxis", beta=5, parameters={"field": "signal"}),
    ... ])  # doctest: +SKIP
    """

    terms: Sequence[ReorientationTermSpec] = field(default_factory=tuple)
    sampler: str = "boltzmann"
    parameters: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class InteractionPipelineSpec:
    """The interactions of one time step, followed by propagation.

    Every time step applies the operators in the order they are listed and
    then moves the cells along their velocity channels (propagation). The
    order is part of the model: birth before reorientation is a different
    model from reorientation before birth. Two reorientation operators in a
    row are two independent random decisions; directional cues that should
    compete in one decision belong as terms of one :class:`ReorientationSpec`.

    Attributes
    ----------
    operators : sequence, default=()
        Each entry is one of

        - a mapping ``{"name": ..., "parameters": {...}}`` naming a registered
          interaction (see :func:`lgca.plugins.list_plugins`);
        - a :class:`ReorientationSpec` combining directional cues;
        - a :class:`BirthDeathSpec` or :class:`PhenotypeSwitchSpec`;
        - an :class:`~lgca.operator_base.InteractionOperator` instance of a
          class-based operator, which is Python only. The object is a
          template: every model built from the spec runs its own copy,
          ``model.pipeline.operators[i]``, so models built from one spec do
          not affect each other, and what an operator stores while it runs
          is found on that copy, not on the object.

        An operator object of a registered interaction, e.g. from
        :func:`lgca.plugins.create_plugin`, counts as its mapping: the spec
        holds ``{"name": ..., "parameters": ...}``, which
        :func:`lgca.study.vary` can change and a model file saves. It stays
        an object if it holds more than its name and parameters give
        (attributes set on it, or what it stored while it ran in a model),
        if another operator object of the list refers to it, so that the
        two still run as a pair, or if its name is deprecated. A
        :class:`ReorientationTermSpec` belongs in a :class:`ReorientationSpec`.
    propagation : bool or str, default="default"
        ``"default"`` or ``True`` moves the cells after the interactions;
        ``False``, ``None``, ``"none"`` or ``"disabled"`` keeps them in place,
        e.g. to test an interaction on its own.
    field_updates : {"simultaneous", "sequential"}, default="simultaneous"
        How ``pde`` operators that follow each other in the list (or in a
        stack) read each other's fields. ``"simultaneous"``: each reads them
        as they were before the first of these operators, like the equations
        of a Morpheus ``System``, so their order does not matter; steady
        fields among them are also solved this way when the model is built.
        A ``pde`` operator of a field that one of them already updates starts
        a new such group. ``"sequential"``: each reads the fields as the
        operators before it left them, as earlier versions did. Both are
        first order in time.
    allow_custom_order : None
        Deprecated and ignored: operators always run in the listed order.
    """

    operators: Sequence[Any] = field(default_factory=tuple)
    propagation: str | bool = "default"
    allow_custom_order: bool | None = None
    field_updates: str = "simultaneous"

    def __post_init__(self):
        if self.allow_custom_order is not None:
            warn_user("allow_custom_order is deprecated and ignored: operators always run "
                      "in the order they are listed", DeprecationWarning)
        object.__setattr__(self, "operators", _registered_as_mappings(self.operators))


@dataclass
class CompiledPipeline:
    """Executable interaction pipeline."""

    operators: list[InteractionOperator]
    propagation: str | bool = "default"
    field_updates: str = "simultaneous"

    @property
    def operator_names(self) -> list[str]:
        return [operator.name for operator in self.operators]

    @property
    def reorientation_term_names(self) -> list[str]:
        names = []
        for operator in self.operators:
            names.extend(getattr(operator, "term_names", []))
        return names

    def setup(self, context) -> None:
        from .rules import StackOperator

        # first the operators of every stack and the traits they give the cells: an operator may read a trait
        # of a stack that is listed after it
        traits = {}
        for index, operator in enumerate(self.operators):
            try:
                operator.validate_parameter_contracts(context)
                if isinstance(operator, StackOperator):
                    operator.expand(context, traits)
            except ValueError as exc:
                raise _located(f"dynamics.operators[{index}]", exc) from exc
        for index, operator in enumerate(self.operators):
            try:
                operator.validate(context)
                operator.setup(context)
            except ValueError as exc:
                raise _located(f"dynamics.operators[{index}]", exc) from exc

    def describe_schedule(self) -> str:
        """The operators in the order they run, ``->`` between them; fields updated together are joined
        by ``&``."""
        parts = []
        for group in _field_groups(self.operators, self.field_updates):
            described = []
            for operator in group:
                law = operator.conservation_law.describe()
                suffix = f" ({operator.operator_kind}"
                if law:
                    suffix += f"; {law}"
                suffix += f"; backend={','.join(operator.info.backend_families)}"
                deps = ",".join(sorted(operator.dependencies())) or "-"
                outputs = ",".join(sorted(operator.outputs())) or "-"
                suffix += f"; inputs={deps}; outputs={outputs}"
                suffix += ")"
                described.append(f"{operator.name}{suffix}")
            parts.append(" & ".join(described))
        if self.propagation not in (False, None, "none", "disabled"):
            parts.append("Propagation (deterministic)")
        return " -> ".join(parts)

    def execute_step(
        self,
        context,
        step: int,
        timing: dict[tuple[str, str], dict[str, Any]] | None = None,
        timing_trace: list[dict[str, Any]] | None = None,
        timing_trace_limit: int = 0,
    ) -> None:
        lgca = context.lgca
        lgca._validate_evolution()

        def record(operator, elapsed):
            if timing is not None:
                _record_timing(timing, operator.name, operator.operator_kind, elapsed)
            if timing_trace is not None and len(timing_trace) < timing_trace_limit:
                timing_trace.append(
                    {"step": step, "name": operator.name,
                     "kind": operator.operator_kind, "elapsed_seconds": elapsed}
                )

        _apply_operators(self.operators, context, step, self.field_updates, record)
        lgca.apply_boundaries()
        if self.propagation not in (False, None, "none", "disabled") and getattr(lgca, "enable_propagation", True):
            start = time.perf_counter()
            lgca.propagation()
            elapsed = time.perf_counter() - start
            if timing is not None:
                _record_timing(timing, "Propagation", "propagation", elapsed)
            if timing_trace is not None and len(timing_trace) < timing_trace_limit:
                timing_trace.append(
                    {"step": step, "name": "Propagation", "kind": "propagation",
                     "elapsed_seconds": elapsed}
                )
            lgca.apply_boundaries()
        lgca.update_dynamic_fields()


def _record_timing(timing, name: str, kind: str, elapsed: float) -> None:
    """Update a constant-space timing summary for one pipeline phase."""
    key = (name, kind)
    aggregate = timing.get(key)
    if aggregate is None:
        timing[key] = {
            "name": name,
            "kind": kind,
            "count": 1,
            "total_seconds": elapsed,
            "min_seconds": elapsed,
            "max_seconds": elapsed,
        }
        return
    aggregate["count"] += 1
    aggregate["total_seconds"] += elapsed
    aggregate["min_seconds"] = min(aggregate["min_seconds"], elapsed)
    aggregate["max_seconds"] = max(aggregate["max_seconds"], elapsed)


_FIELD_UPDATES = ("simultaneous", "sequential")


def _field_updates(context) -> str:
    """``field_updates`` of the model's pipeline spec."""
    dynamics = getattr(getattr(context, "spec", None), "dynamics", None)
    return getattr(dynamics, "field_updates", "simultaneous")


def _field_groups(operators, field_updates) -> list[list[InteractionOperator]]:
    """``operators`` in the groups that run together: with ``field_updates="simultaneous"`` consecutive ``pde``
    operators of different fields, every other operator alone."""
    from .fields import PDEOperator

    groups = []
    for operator in operators:
        group = groups[-1] if groups else []
        if (field_updates == "simultaneous" and isinstance(operator, PDEOperator) and group
                and all(isinstance(other, PDEOperator) and other.field != operator.field for other in group)):
            group.append(operator)
        else:
            groups.append([operator])
    return groups


def _apply_operators(operators, context, step: int, field_updates: str, record=None) -> None:
    """Apply ``operators`` in order (the pipeline's, or a stack's); ``record(operator, elapsed)`` after each.

    The ``pde`` operators of a group (:func:`_field_groups`) all solve from the fields as they were before the
    first of them, then store their new values.
    """
    lgca = context.lgca
    for group in _field_groups(operators, field_updates):
        if len(group) > 1:
            solutions = []
            for operator in group:
                start = time.perf_counter()
                solutions.append(operator.solve(context, step))
                if record is not None:
                    record(operator, time.perf_counter() - start)
            for operator, values in zip(group, solutions):
                operator.store(context, values)
            continue
        operator = group[0]
        if "boundary_nodes" in operator.dependencies():
            lgca.apply_boundaries()
            lgca.update_dynamic_fields()
        start = time.perf_counter()
        operator.apply(context, step)
        if "nodes" in operator.outputs():
            lgca.update_dynamic_fields()
        if record is not None:
            record(operator, time.perf_counter() - start)


def _attach_fields(operators, lgca, field_updates: str, step: int = 0) -> None:
    """Let the field operators of ``operators`` own their fields, and solve the steady ones, by group, for the
    ``step`` that the model has reached."""
    from .fields import PDEOperator, _attach_together
    from .rules import StackOperator

    for group in _field_groups(operators, field_updates):
        if len(group) > 1:
            _attach_together(group, lgca, step)
            continue
        attach = getattr(group[0], "attach_field", None)
        if attach is not None:  # (an operator class of the user's own may take the lattice only)
            attach(lgca, **({"step": step} if isinstance(group[0], (PDEOperator, StackOperator)) else {}))


def _zoo_hint(name) -> str:
    """How to register a rule of a zoo entry, whose names start with the entry's, e.g. ``jamming.influx``."""
    from .zoo import ENTRIES

    entry = str(name).partition(".")[0]
    if entry not in ENTRIES or f"lgca.zoo.{entry}" in sys.modules:  # imported: the name is a typo
        return ""
    return (f" (a rule of the zoo entry {entry!r}: import lgca.zoo.{entry} before loading the model; "
            f"on the command line --plugins lgca.zoo.{entry})")


def _unknown_operator_hint(name) -> str:
    """What to do about an operator name that nothing registered: import its module, or fix a typo."""
    hint = _zoo_hint(name)
    if hint:
        return hint
    name = str(name)
    if name == "reorientation.boltzmann":  # the name model metadata gives a ReorientationSpec
        return " (reorientation is written as ReorientationSpec(terms=[...]), not by its operator name)"
    registered = [info.name for info in list_plugins()]
    matches = [other for other in registered if other.startswith(name + ".") or other.endswith("." + name)]
    matches = matches or difflib.get_close_matches(name, registered, n=1)
    if matches:
        return f" (did you mean {' or '.join(map(repr, matches))}?)"
    module = name.rpartition(".")[0]
    if module:  # rules are named after their module, e.g. 'hypoxia_rules.switch'
        return (f" (if it is a rule of the module {module!r}: import {module} before loading the model; "
                f"on the command line --plugins {module})")
    return ""


def _located(where: str, exc) -> ValueError:
    """The error ``exc`` with the operator it is about in front; its message may go on with a path in the operator,
    e.g. ``.parameters.sweeps``."""
    message = str(exc)
    return ValueError(f"{where}{'' if message.startswith('.') else ' '}{message}")


def compile_pipeline(spec: InteractionPipelineSpec | None, context) -> CompiledPipeline:
    """Compile a pipeline spec into executable operators."""

    spec = spec or InteractionPipelineSpec()
    if not (spec.propagation is None or isinstance(spec.propagation, bool)
            or isinstance(spec.propagation, str) and spec.propagation in {"default", "none", "disabled"}):
        raise ValueError("dynamics.propagation must be a boolean, null, 'default', 'none', or 'disabled'")
    if spec.field_updates not in _FIELD_UPDATES:
        raise ValueError(f"dynamics.field_updates must be 'simultaneous' or 'sequential', got {spec.field_updates!r}")
    if isinstance(spec.operators, (str, bytes, Mapping)):  # iterable, but not as operators
        raise TypeError("dynamics.operators must be a list of operators, got "
                        f"{spec.operators!r}; write operators=[{_as_entry(spec.operators)}]")
    operators = []
    memo = _template_memo(context)  # one for all entries: operator objects that refer to each other still do
    for index, operator_spec in enumerate(spec.operators):
        try:
            operators.append(_compile_operator(operator_spec, memo))
        except UnknownPluginError as exc:  # a KeyError of a registered operator's own code is not this
            name = _operator_name(operator_spec)
            raise ValueError(f"dynamics.operators[{index}] unknown operator {name!r}"
                             f"{_unknown_operator_hint(name)}") from exc
        except ValueError as exc:
            raise _located(f"dynamics.operators[{index}]", exc) from exc
    _reject_single_species_phenotype_switch(operators, context)
    pipeline = CompiledPipeline(operators=operators, propagation=spec.propagation, field_updates=spec.field_updates)
    pipeline.setup(context)
    return pipeline


def _compile_operator(spec, memo=None) -> InteractionOperator:
    """The operator of one entry; ``memo`` of the copies of operator objects (see :func:`_template_copy`)."""
    if isinstance(spec, InteractionOperator):
        return _template_copy(spec, memo)
    if isinstance(spec, ReorientationSpec):
        return BoltzmannReorientationOperator(spec)
    if isinstance(spec, ReorientationTermSpec):  # compiled by name, it would lose beta, species and trait
        message = f"is a reorientation term ({spec.name!r}); put it in ReorientationSpec(terms=[...])"
        try:  # the built-in cues are also operators of their own; a term of the user's is not
            describe_plugin(spec.name)
        except UnknownPluginError:
            raise ValueError(f"{message}, e.g. ReorientationSpec(terms=[{spec.name}(beta=2.0)])") from None
        raise ValueError(f"{message}, or give one cue by name, "  # noqa: TRY004
                         f"e.g. {{'name': {spec.name!r}, 'parameters': {{'beta': 2.0}}}}")
    if isinstance(spec, (BirthDeathSpec, PhenotypeSwitchSpec)):
        return create_plugin(spec.name, spec.parameters)
    if isinstance(spec, Mapping):
        if "name" not in spec:
            raise ValueError(f"requires a 'name', got {dict(spec)!r}")
        _reject_unknown_keys(spec)
        return create_plugin(spec["name"], spec.get("parameters"))
    _reject_uncalled(spec)
    name = getattr(spec, "name", None)
    parameters = getattr(spec, "parameters", None)
    if name is None:
        raise ValueError(f"requires a 'name': write {_as_entry(spec)}, got {spec!r}")
    return create_plugin(name, parameters)


def _reject_unknown_keys(entry: Mapping) -> None:
    """Refuse keys of an operator entry other than 'name' and 'parameters': they would have no effect."""
    unknown = sorted((key for key in entry if key not in ("name", "parameters")), key=str)
    if not unknown:
        return
    accepted = describe_plugin(entry["name"]).parameter_specs
    misplaced = [key for key in unknown if key in accepted]
    if misplaced:
        values = ", ".join(f"{key!r}: ..." for key in misplaced)
        hint = f"parameters go into 'parameters': {{'name': {entry['name']!r}, 'parameters': {{{values}}}}}"
    elif difflib.get_close_matches(str(unknown[0]).lower(), ["parameters"], n=1):
        hint = "did you mean 'parameters'?"
    else:
        hint = "an entry has a 'name' and 'parameters'"
    raise ValueError(f"({entry['name']!r}) has unknown keys {unknown}; {hint}")


def _reject_uncalled(spec) -> None:
    """Refuse a rule, term or description of a rule given in place of an entry.

    They have a name and parameters too, but these describe the parameters and are not their values.
    """
    from .rules import Interaction, ReorientationCue

    if isinstance(spec, Interaction):
        raise ValueError(f"is the rule {spec.name!r} itself; call it to get an entry: "  # noqa: TRY004
                         f"{spec.__name__}()")
    if isinstance(spec, ReorientationCue):
        raise ValueError(f"is the reorientation term {spec.name!r} itself; call it and put it in "  # noqa: TRY004
                         f"ReorientationSpec(terms=[{spec.__name__}(beta=2.0)])")
    if isinstance(spec, PluginInfo):
        raise ValueError(f"is the description of the rule {spec.name!r}; give the rule as "  # noqa: TRY004
                         f"{{'name': {spec.name!r}, 'parameters': {{...}}}}")


def _as_entry(value) -> str:
    """How an operator is written in ``operators``, for a value given in its place."""
    if isinstance(value, str):  # the name alone
        return repr({"name": value})
    if isinstance(value, Mapping) and "name" in value:  # one entry in place of the list
        return repr(dict(value))
    return "{'name': 'random_walk', 'parameters': {...}}"


def _template_copy(operator: InteractionOperator, memo=None) -> InteractionOperator:
    """The model's own copy of an operator object given in a spec; the object is a template.

    ``validate`` and ``setup`` store what an operator learns about its model on it (the capacity, the
    operators of a stack, the matrices of a field), so every model runs a copy and the object in the spec
    never runs. Everything the operator holds is copied with it, except the observers of the model (in
    ``memo``, see :func:`_template_memo`) and rules, term definitions and their
    :class:`~lgca.operator_base.PluginInfo`, descriptions that the copies share (they copy as themselves).
    The operator objects of one list are copied with one ``memo``: an object that refers to another of
    the list refers to its copy.
    """
    try:
        return _copy_templates(operator, {} if memo is None else memo)
    except Exception as exc:  # noqa: BLE001 - any failure, e.g. of a lock, or a RecursionError of __getattr__
        raise ValueError(
            f"({operator.name!r}) cannot be copied ({_copy_failure(exc)}); every model runs its own copy of an "
            f"operator object given in its spec. Give {type(operator).__name__} a __deepcopy__ method that "
            "leaves out what cannot be copied, or register the rule and give it by name, "
            "{'name': ..., 'parameters': {...}}") from None


def _copy_templates(value, memo):
    """``copy.deepcopy(value, memo)``, in which operator objects leave out what their ``setup`` computes again."""
    token = _COPYING_TEMPLATES.set(True)
    try:
        return copy.deepcopy(value, memo)
    finally:
        _COPYING_TEMPLATES.reset(token)


def _template_memo(context) -> dict:
    """The memo for copying operator objects: the observers of the model are shared, not copied.

    An operator may refer to an observer of ``spec.analysis`` (e.g. to log events); its copy then refers to
    the same observer, which records the run for the caller. In the trial step of a changed model it refers
    to the copy of the observer.
    """
    copies = getattr(context, "_copies", None)
    if copies is not None:
        return dict(copies)
    analysis = getattr(getattr(context, "spec", None), "analysis", None)
    observers = () if analysis is None else analysis.observers
    return {id(observer): observer for observer in observers}


def _copy_failure(exc: BaseException) -> str:
    """Why a copy failed, for an error message."""
    if isinstance(exc, RecursionError):
        return ("RecursionError: maximum recursion depth exceeded, e.g. by a __getattr__ that reads an "
                "attribute the copy does not have yet")
    if isinstance(exc, (TypeError, copy.Error)):
        return str(exc)
    return f"{type(exc).__name__}: {exc}"


def _operator_name(spec) -> str:
    if isinstance(spec, Mapping):
        return str(spec.get("name", "<missing>"))
    return str(getattr(spec, "name", "<missing>"))


def _registered_as_mappings(operators):
    """``operators`` with every operator object of a registered interaction as its mapping, so registered
    operators have one form.

    An object stays one if it holds more than its name and parameters give, or if another operator object of
    the list refers to it: as a mapping it would lose what it holds, or the other would drive an operator that
    does not run.
    """
    if isinstance(operators, (str, bytes)) or not isinstance(operators, Sequence):
        return operators  # the build explains what operators must be
    objects = [entry for entry in operators if isinstance(entry, InteractionOperator)]
    mappings = {id(entry): mapping for entry in objects if (mapping := _as_mapping(entry)) is not None}
    if not mappings:
        return operators
    kept = [entry for entry in objects if id(entry) not in mappings]
    for identity in set(_reachable(kept)) & set(mappings):
        del mappings[identity]
    if not mappings:
        return operators
    entries = [mappings.get(id(entry), entry) if isinstance(entry, InteractionOperator) else entry
               for entry in operators]
    return tuple(entries) if isinstance(operators, tuple) else entries


def _as_mapping(operator: InteractionOperator) -> dict[str, Any] | None:
    """``{"name": ..., "parameters": ...}`` of an operator object of a registered interaction that holds what a
    new one made from them holds, and nothing that refers to other operators; otherwise None."""
    from .plugins import default_registry

    try:
        info = default_registry.describe(operator.name)
        fresh = default_registry.resolve(operator.name)(operator.parameters)
    except Exception:  # noqa: BLE001 - not registered, or its parameters no longer make one: it stays an object
        return None
    if info.deprecated or type(fresh) is not type(operator):  # a deprecated name, e.g. of get_lgca, would warn
        return None
    try:
        if not _same(vars(operator), vars(fresh)):
            return None
    except (RecursionError, ValueError):  # ValueError: a function whose closure is not filled yet
        return None
    if any(isinstance(value, InteractionOperator) for value in _reachable([operator.parameters]).values()):
        return None
    return {"name": operator.name, "parameters": dict(operator.parameters)}


def _same(a, b, comparing=frozenset()) -> bool:
    """Whether ``a`` and ``b`` hold the same values; containers, arrays and objects without ``__eq__`` are
    compared by their contents, functions by their code and the values it uses. ``comparing`` holds the pairs of
    functions under comparison: a rule refers to its factory, whose closure refers to the rule."""
    if a is b or (id(a), id(b)) in comparing:
        return True
    if type(a) is not type(b):
        return False
    if isinstance(a, types.FunctionType):
        used = [(function.__defaults__, function.__kwdefaults__, vars(function),
                 [cell.cell_contents for cell in function.__closure__ or ()]) for function in (a, b)]
        return (a.__code__ == b.__code__ and a.__globals__ is b.__globals__
                and _same(*used, comparing | {(id(a), id(b))}))
    if isinstance(a, np.ndarray):
        return a.shape == b.shape and a.dtype == b.dtype and bool(np.array_equal(a, b))
    if isinstance(a, Mapping):
        return a.keys() == b.keys() and all(_same(a[key], b[key], comparing) for key in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y, comparing) for x, y in zip(a, b))
    if type(a).__eq__ is object.__eq__ and hasattr(a, "__dict__"):
        return _same(vars(a), vars(b), comparing)
    try:
        return bool(a == b)
    except Exception:  # noqa: BLE001 - not comparable: not known to be the same
        return False


_ATOMIC = (str, bytes, int, float, complex, type(None), type, types.ModuleType, types.FunctionType,
           types.BuiltinFunctionType)


def _reachable(roots) -> dict[int, Any]:
    """The objects that ``roots`` refer to, by id: through containers, attributes (their ``__getstate__``),
    bound methods and partial functions, which a deep copy copies with them; functions and classes copy as
    themselves."""
    reached = {}
    pending = list(roots)
    while pending:
        value = pending.pop()
        if id(value) in reached or isinstance(value, _ATOMIC):
            continue
        reached[id(value)] = value
        if isinstance(value, Mapping):
            pending.extend(value.keys())
            pending.extend(value.values())
        elif isinstance(value, (list, tuple, set, frozenset)):
            pending.extend(value)
        elif isinstance(value, np.ndarray):
            if value.dtype == object:
                pending.extend(value.ravel().tolist())
        elif isinstance(value, types.MethodType):
            pending.append(value.__self__)
        elif isinstance(value, functools.partial):
            pending.extend((value.args, value.keywords))
        else:
            try:
                state = value.__getstate__()
            except Exception:  # noqa: BLE001 - e.g. an object that cannot be pickled
                state = getattr(value, "__dict__", None)
            if state is not None:
                pending.append(state)
    return reached


def _reject_single_species_phenotype_switch(operators: Sequence[InteractionOperator], context) -> None:
    """A classical phenotype is a species, so one species has nothing to switch to."""
    state = context.spec.state
    if state.identity_based or state.n_species != 1:
        return
    for index, operator in enumerate(operators):
        if operator.operator_kind == "phenotype_switch":
            raise ValueError(
                f"dynamics.operators[{index}] {operator.name!r} is a phenotype switch, which "
                "moves cells between species; this model has one species. Set "
                "state.n_species to the number of phenotypes, or use an identity-based model "
                "to change individual cell parameters."
            )


def _softmax_last_axis(scores: np.ndarray) -> np.ndarray:
    scores = scores - scores.max(axis=-1, keepdims=True)
    weights = np.exp(scores)
    return weights / weights.sum(axis=-1, keepdims=True)


_MAX_CANDIDATE_BATCH_BYTES = 32 * 1024 ** 2


def _candidate_batches(mask, candidates):
    """Bound score/softmax/cumulative temporaries conservatively to 32 MiB."""
    bytes_per_site = int(candidates) * np.dtype(float).itemsize * 6
    batch_size = max(1, _MAX_CANDIDATE_BATCH_BYTES // bytes_per_site)
    sites = np.flatnonzero(mask)
    for start in range(0, len(sites), batch_size):
        yield np.unravel_index(sites[start:start + batch_size], mask.shape)


class _ReorientationTerm:
    def __init__(self, spec: ReorientationTermSpec):
        self.name = spec.name
        if isinstance(spec.beta, (bool, str)) or np.asarray(spec.beta).ndim != 0 or not np.isfinite(spec.beta):
            raise ValueError("beta must be a finite numeric scalar")
        self.beta = float(spec.beta)
        self.parameters = dict(spec.parameters)
        self.species = spec.species
        if self.species is not None and (isinstance(self.species, bool)
                or not isinstance(self.species, (int, np.integer)) or self.species < 0):
            raise ValueError("species must be a nonnegative integer index")
        self.trait = spec.trait
        if self.trait is not None and (not isinstance(self.trait, str) or not self.trait):
            raise ValueError("trait must be the name of a cell trait")
        self.sensed_species = spec.sensed_species

    def validate(self, context) -> None:
        from .lattice_state import _species_indices

        if self.species is not None and self.species >= context.spec.state.n_species:
            raise ValueError(f"species index {self.species} exceeds state.n_species")
        if self.sensed_species is not None:
            _species_indices(self.sensed_species, context.spec.state.n_species)
        if self.trait is not None:
            if not context.spec.state.identity_based:
                raise ValueError(f"trait={self.trait!r} needs an identity-based model, whose cells "
                                 "have traits")
            if self.trait not in context.lgca.props:
                raise ValueError(f"the cells have no trait {self.trait!r}; declare it with "
                                 f"StateSpec(traits={{{self.trait!r}: ...}})")

    def score(self, candidates, node, lgca, coord):
        """Scores of ``candidates`` (channel states) at the padded coordinate ``coord``."""
        spatial = tuple(index - lgca.r_int for index in coord)
        return np.asarray(candidates, dtype=float) @ self.weights[spatial]

    def prepare(self, lgca):
        """Compute the channel weights once per step from the state before the reorientation."""

    def dependencies(self) -> set[str]:
        return set()


_COUPLINGS = ("flux", "nematic", "rest", "channels")


class _FieldTerm(_ReorientationTerm):
    """A term whose score couples a field of the lattice state to the candidate state.

    The field comes from ``definition.function(state, **parameters)`` with a
    :class:`~lgca.lattice_state.LatticeState` of the state before the
    reorientation, and is recomputed once per time step. Every coupling scores
    a channel state linearly, ``G(s) = Σ_i s_i w_i``; :attr:`weights` holds the
    weights ``w_i``, shape ``dims + (K,)``.
    """

    def __init__(self, spec: ReorientationTermSpec, definition):
        super().__init__(spec)
        from .plugins import validate_plugin_parameters

        try:
            validate_plugin_parameters(definition.info, self.parameters)
        except ValueError as exc:
            raise ValueError(f"parameters: {exc}") from exc
        self.definition = definition
        self._array_defaults = array_defaults(definition.function)
        self.coupling = definition.coupling
        self.field = None
        self.weights = None
        self.cell_weights = None  # (labels, values of shape (cells, K)) for terms with a weight per cell
        self.step = 1
        self.taking_part = None  # mask of the channels the cells move among, None for all
        self.fields_read: set[str] = set()

    def validate(self, context) -> None:
        super().validate(context)
        self.step = getattr(context, "first_step", 1)  # the trial passes a step that the term will see
        from .model import _small_enough

        lgca = _small_enough(context.lgca, self.parameters)
        rng = lgca.rng  # a term that draws random numbers must not move the model's stream at build
        state = rng.bit_generator.state
        try:
            self.prepare(lgca)
        finally:
            rng.bit_generator.state = state
            if lgca is not context.lgca:
                self.field = self.weights = self.cell_weights = None

    def prepare(self, lgca):
        from .lattice_state import LatticeState, UnknownFieldError, add_advice
        from .rules import CellWeights

        state = LatticeState(lgca, step=self.step)
        state._read_only = True  # a term scores the channels; the reorientation moves the cells
        state._taking_part = self.taking_part
        if self.sensed_species is not None:
            state = state.sensing(self.sensed_species)
        try:
            field = self.definition.function(state, **read_only({**self._array_defaults, **self.parameters}))
        except UnknownFieldError as exc:  # a KeyError of the term's own code stays one, with its traceback
            raise ValueError(f"{self.name}: {exc.args[0] if exc.args else exc}") from exc
        except ValueError as exc:
            add_advice(exc)
            raise
        self.fields_read |= state.fields_read
        dims, velocity, d = state.dims, state.velocitychannels, state.c.shape[0]
        if isinstance(field, CellWeights):
            self._prepare_cells(field, state)
            return
        self.cell_weights = None
        if field is None:
            raise ValueError(f"{self.name} returned nothing; is a return missing?")
        field = np.asarray(field, dtype=float)
        shapes = {"flux": [dims + (d,)], "nematic": [dims + (d, d)], "rest": [dims],
                  "channels": [dims + (velocity,), dims + (state.K,)]}[self.coupling]
        for shape in shapes:
            try:
                field = np.broadcast_to(field, shape)
                break
            except ValueError:
                continue
        else:
            raise ValueError(f"{self.name} must return an array that broadcasts to "
                             f"{' or '.join(map(str, shapes))} for coupling {self.coupling!r}, "
                             f"got shape {field.shape}")
        if not np.all(np.isfinite(field)):
            raise ValueError(f"{self.name} returned values that are not finite")
        self.field = field
        weights = np.zeros(dims + (state.K,))
        if self.coupling == "flux":  # g · c_i
            weights[..., :velocity] = field @ state.c
        elif self.coupling == "nematic":  # c_i · Q c_i
            weights[..., :velocity] = np.einsum("...ab,ai,bi->...i", field, state.c, state.c)
        elif self.coupling == "rest":
            weights[..., velocity:] = field[..., None]
        else:
            weights[..., :field.shape[-1]] = field
        self.weights = weights

    def _prepare_cells(self, field, state):
        if not state.identity_based:
            raise ValueError(f"{self.name} returned CellWeights, which need an identity-based model")
        if self.coupling not in ("rest", "channels"):
            raise ValueError(f"{self.name} returned CellWeights; only terms with coupling 'rest' or "
                             f"'channels' can have a weight per cell")
        values, velocity, K = field.values, state.velocitychannels, state.K
        weights = np.zeros((len(values), K))
        if self.coupling == "rest" and values.shape == (len(values),):
            weights[:, velocity:] = values[:, None]
        elif self.coupling == "channels" and values.ndim == 2 and values.shape[1] in (velocity, K):
            weights[:, :values.shape[1]] = values
        else:
            expected = "(cells,)" if self.coupling == "rest" else f"(cells, {velocity}) or (cells, {K})"
            raise ValueError(f"{self.name} returned CellWeights of shape {values.shape}; coupling "
                             f"{self.coupling!r} needs {expected}")
        if not np.all(np.isfinite(weights)):
            raise ValueError(f"{self.name} returned values that are not finite")
        self.field = None
        self.weights = None
        self.cell_weights = (field.labels, weights)

    def dependencies(self) -> set[str]:
        return set(self.fields_read)


def _match_cells(term, cells):
    """The per-cell weights of ``term`` in the order of ``cells``, matched by label."""
    labels, weights = term.cell_weights
    if len(labels) == len(cells) and np.array_equal(labels, cells.label):
        return weights
    order = np.argsort(labels, kind="stable")
    position = np.searchsorted(labels[order], cells.label)
    position = np.minimum(position, len(labels) - 1)
    if len(labels) == 0 or np.any(labels[order][position] != cells.label):
        raise ValueError(f"{term.name} returned CellWeights that do not name every cell")
    return weights[order[position]]


# name -> term definition (see lgca.rules.reorientation_term); filled by lgca.builtin_rules
_REORIENTATION_TERMS: dict[str, Any] = {}
_TERM_ALIASES: dict[str, str] = {}


def register_reorientation_term(definition, replace: bool = False) -> None:
    """Register a term definition under its name and aliases.

    Registering a name again from the module that registered it replaces the
    entry and its aliases (re-running a notebook cell); other modules need
    ``replace=True``. A name or alias that is an alias of another term also
    needs ``replace=True``, which takes it from that term. An alias cannot be
    the name of another term. A rejected registration changes nothing.
    """
    name, aliases = definition.name, tuple(definition.aliases)
    previous = _REORIENTATION_TERMS.get(name)
    if previous is not None and not replace and previous.module != definition.module:
        raise ValueError(f"Reorientation term {name!r} is already registered by module "
                         f"{previous.module!r}. Choose another name or pass replace=True.")
    for taken in (name, *aliases):
        owner = _TERM_ALIASES.get(taken, name)
        if owner != name and not replace:
            raise ValueError(f"Reorientation term {taken!r} is already registered by module "
                             f"{_REORIENTATION_TERMS[owner].module!r}, as an alias of {owner!r}. "
                             "Choose another name or pass replace=True.")
        if taken != name and taken in _REORIENTATION_TERMS:
            raise ValueError(f"The alias {taken!r} of the reorientation term {name!r} is already registered "
                             "as the name of another term. Choose another alias.")
    for alias in [alias for alias, owner in _TERM_ALIASES.items() if owner == name]:
        del _TERM_ALIASES[alias]
    _TERM_ALIASES.pop(name, None)  # lookups try aliases first: they would find the term it was an alias of
    _REORIENTATION_TERMS[name] = definition
    for alias in aliases:
        _TERM_ALIASES[alias] = name
    definition.registered = True


def _term_definition(name):
    """The definition registered under a term's name or alias, or None.

    A term of an example or zoo entry is registered on demand.
    """
    definition = _REORIENTATION_TERMS.get(_TERM_ALIASES.get(name, name))
    if definition is None and register_shipped(name):
        definition = _REORIENTATION_TERMS.get(_TERM_ALIASES.get(name, name))
    return definition


def list_reorientation_terms() -> tuple[str, ...]:
    """Return the supported reorientation-term names and aliases in deterministic order."""

    return tuple(sorted(set(_REORIENTATION_TERMS) | set(_TERM_ALIASES)))


def _enumerates(channels, cells):
    """Whether the table of all states of ``cells`` cells in ``channels`` channels fits the budget."""
    return comb(channels, cells) * channels * np.dtype(float).itemsize <= _MAX_CANDIDATE_BATCH_BYTES


def _candidate_matrix(candidates):
    """Candidate channel states as floats, for one matrix product with the channel weights."""
    return candidates.astype(float)


_CHANNELS_PER_DRAW = 32


def _draw_occupations(weights, cells, draws, rng):
    """A state of ``cells`` occupied channels per row of ``weights``, ``P(s) ∝ exp(Σ_i s_i w_i)``.

    Exact, without enumerating the states. ``log_sums[i, m]`` is the log of the
    summed Boltzmann weights of all ways to put ``m`` cells into the channels
    from ``i`` on (an elementary symmetric polynomial of ``exp(w)``). Channel
    by channel, channel ``i`` then takes one of the ``left`` cells with
    probability ``exp(w_i + log_sums[i + 1, left - 1] - log_sums[i, left])``.

    ``draws`` holds a uniform random number per row, rescaled after every
    decision. Occupied comes before empty, so it chooses the state it would
    choose from the table of :func:`~lgca.lattice_state.occupations`, up to
    rounding. A double has 53 random bits: after 32 channels a row
    gets a new number.
    """
    rows, channels = weights.shape
    log_sums = np.full((channels + 1, cells + 1, rows), -np.inf)
    log_sums[:, 0] = 0
    for i in reversed(range(channels)):
        log_sums[i, 1:] = np.logaddexp(log_sums[i + 1, 1:], weights[:, i] + log_sums[i + 1, :-1])
    new_draws = rng.random((rows, (channels - 1) // _CHANNELS_PER_DRAW))
    states = np.zeros((rows, channels), dtype=bool)
    left, row = np.full(rows, cells), np.arange(rows)
    for i in range(channels):
        if i and i % _CHANNELS_PER_DRAW == 0:
            draws = new_draws[:, i // _CHANNELS_PER_DRAW - 1]
        p = np.exp(np.where(left > 0, weights[:, i] + log_sums[i + 1, left - 1, row] - log_sums[i, left, row],
                            -np.inf))
        states[:, i] = occupied = draws < p  # p is exactly 1 if the cells left need all channels left
        left -= occupied
        draws = (draws - np.where(occupied, 0, p)) / np.where(occupied, p, 1 - p)
        draws = np.minimum(draws, 1 - 2.0 ** -53)  # rounding can give 1
    return states


_EXACT_CHANNELS = 8  # with 9, the exact draw of the labelled state takes up to twice as long as ten sweeps
_ARRANGEMENT_TABLE = 2 ** 17  # numbers per batch of the exact draw, so that its table stays in the processor's cache


@functools.lru_cache
def _channel_sets(K):
    """For ``m = 1..K``, all sets of ``m`` of ``K`` channels, as bit masks.

    Per ``m``: the ``sets``, and with shape ``(m, sets)`` each ``member`` of
    each set and the set ``without`` this member.
    """
    tables = []
    for m in range(1, K + 1):
        member = np.array(list(itertools.combinations(range(K), m))).T
        sets = (1 << member).sum(axis=0)
        tables.append((sets, sets - (1 << member), member))
    return tables


def _draw_arrangements(scores, draws):
    """Channels of the labelled cells of every node, all different, with ``P(σ) ∝ exp(Σ_a scores[a, σ(a)])``.

    ``scores`` has the shape ``(cells, K, nodes)`` and ``draws``, uniform
    random numbers, ``(cells, nodes)``. A row of zeros stands for an empty
    channel. Exact, without enumerating the arrangements: the first cells and
    the channels without a cell fill a set ``S`` of channels in many ways,
    with the best score ``best[S]`` and the summed Boltzmann weight
    ``ways[S] * exp(best[S])``, which cannot overflow or vanish. From the last
    cell on, each cell then takes channel ``i`` of the set ``S`` that is left
    with a probability proportional to ``exp(score_i)`` times the summed
    weight of ``S`` without ``i``.
    """
    cells, K, nodes = scores.shape
    best, ways = np.zeros((1 << K, nodes)), np.ones((1 << K, nodes))
    for own, (sets, without, member) in zip(scores, _channel_sets(K)[K - cells:]):
        total = best[without] + own[member]
        best[sets] = top = total.max(axis=0)
        ways[sets] = (ways[without] * np.exp(total - top)).sum(axis=0)
    free = np.full(nodes, (1 << K) - 1)
    bits = 1 << np.arange(K)[:, None]
    channels = np.empty((cells, nodes), dtype=np.int64)
    for a in reversed(range(cells)):
        without = free & ~bits, np.arange(nodes)
        total = np.where(free & bits, best[without] + scores[a], -np.inf)
        cumulative = np.cumsum(ways[without] * np.exp(total - total.max(axis=0)), axis=0)
        # 1 - draws is above 0 and at most 1: never a channel with probability 0, never past the last one
        channels[a] = (cumulative < (1 - draws[a]) * cumulative[-1]).sum(axis=0)
        free ^= 1 << channels[a]
    return channels


_NODES_PER_CHAIN_BATCH = 1024  # few enough that the scores of their cells stay in the processor's cache


def _channel_pairs(K):
    """Rounds of disjoint channel pairs that hold every pair once: in round ``r``, ``(a + b) % K == r``."""
    channels = np.arange(K)
    rounds = []
    for r in range(K):
        partner = (r - channels) % K
        a = np.flatnonzero(channels < partner)
        rounds.append((a, partner[a]))
    return rounds


_BOLTZMANN_INFO = PluginInfo(  # also the defaults of ReorientationSpec.parameters (lgca.study)
    name="reorientation.boltzmann",
    operator_kind="reorientation",
    backend_families=("classical", "multispecies", "nove", "ib", "nove_ib"),
    conservation_law=ConservationLaw(True, True, False, ("channel occupancy",)),
    parameters={
        "sweeps": {"default": 10, "description": (
            "Length of the Markov chain for terms with a trait in identity-based models with volume "
            "exclusion: how often every pair of a node's channels may swap its cells. Up to 8 channels, "
            "the draw is exact and needs no chain.")},
        "channels": {"default": "all", "description": (
            "The channels that take part: 'all', 'velocity', 'rest' or channel indices. Only cells "
            "in these channels move, and only among them.")},
        "species": {"default": None, "description": (
            "The species whose cells move, an index or a list; the others keep their channels. "
            "Default: all.")}},
    port_status="native",
    description="Boltzmann sampler over channel configurations.",
)


class BoltzmannReorientationOperator(ReorientationOperator):
    """Reorientation that combines the scores of several terms in one decision.

    Every term gives a weight ``w_i`` per channel, and the weights of all terms
    add up, ``w_i = Σ_k beta_k w_ik``. With volume exclusion, a node's cells
    of each species move to the channel state ``s'`` with
    ``P(s') ∝ exp(Σ_i s'_i w_i)``, among the states with as many cells.
    Without volume exclusion, every cell moves to channel ``i`` independently
    with ``P(i) ∝ exp(w_i)``, a multinomial draw per node and species. In
    identity-based models, the cell numbers are updated this way and the
    node's cells are then assigned to the occupied channels at random.
    """

    def __init__(self, spec: ReorientationSpec):
        super().__init__(info=_BOLTZMANN_INFO, parameters=spec.parameters)
        self.sampler = spec.sampler
        self.terms = self._compile_terms(spec.terms)
        self.sweeps = self.parameters.get("sweeps", 10)
        if isinstance(self.sweeps, bool) or not isinstance(self.sweeps, (int, np.integer)) or self.sweeps < 1:
            raise ValueError(".parameters.sweeps must be a positive integer")
        self.channels = self.parameters.get("channels", "all")
        self.species = self.parameters.get("species")

    @property
    def term_names(self) -> list[str]:
        return [term.name for term in self.terms]

    def validate(self, context) -> None:
        from .lattice_state import _species_indices

        if self.sampler != "boltzmann":
            raise ValueError(f"unsupported reorientation sampler {self.sampler!r}")
        if self.species is not None:
            try:
                _species_indices(self.species, context.spec.state.n_species)
            except ValueError as exc:
                raise ValueError(f".parameters.{exc}") from exc
        try:
            channel_mask(self.channels, context.lgca.K, context.lgca.velocitychannels)
        except ValueError as exc:
            raise ValueError(f".parameters.channels: {exc}") from exc
        for index, term in enumerate(self.terms):
            try:
                term.validate(context)
            except ValueError as exc:
                raise ValueError(f".terms[{index}] {exc}") from exc

    def setup(self, context) -> None:
        lgca = context.lgca
        if (context.spec.state.volume_exclusion and not hasattr(lgca, "permutations")
                and not hasattr(lgca, "_permutation_cache")):
            lgca.calc_permutations()

    def apply(self, context, step: int) -> None:
        from .ib_base import IBLGCA_base
        from .nove_ib_base import NoVE_IBLGCA_base

        lgca = context.lgca
        mask = channel_mask(self.channels, lgca.K, lgca.velocitychannels)
        mask = None if mask.all() else mask
        for term in self.terms:
            term.step = step
            term.taking_part = mask
            term.prepare(lgca)
        # only these species move; with one species (identity-based models) that is all cells
        still = self._still_species(getattr(lgca, "n_species", 1))
        if any((term.trait is not None or term.cell_weights is not None) and term.beta != 0
               for term in self.terms):
            self._apply_traits(lgca, step, not isinstance(lgca, NoVE_IBLGCA_base), mask)
            return
        weights = self._channel_weights(lgca)
        if isinstance(lgca, NoVE_IBLGCA_base):
            self._apply_nove_identity(lgca, weights, mask)
        elif isinstance(lgca, IBLGCA_base):
            self._apply_identity(lgca, weights, mask)
        elif lgca.nodes.dtype == bool:
            lgca._reorientation_source_nodes = lgca.nodes.copy()
            try:
                if still is None and mask is None:
                    self._sample_batches(lgca, weights)
                else:
                    source = lgca._reorientation_source_nodes[lgca.nonborder]
                    nodes = source
                    if still is not None:  # species that stay have no cells to move: no draws for them
                        nodes = source.copy()
                        nodes[..., still, :] = False
                    sampled = self._sample_batches(lgca, weights, nodes=nodes, mask=mask, write=still is None)
                    if still is not None:  # one write: an interrupt cannot leave out the species that stay
                        sampled[..., still, :] = source[..., still, :]
                        lgca.nodes[lgca.nonborder] = sampled
            finally:
                del lgca._reorientation_source_nodes
        else:
            interior = lgca.nodes[lgca.nonborder]
            counts = interior if interior.ndim == weights.ndim else interior[..., None, :]
            moving = counts
            if still is not None:
                moving = counts.copy()
                moving[..., still, :] = 0
            if mask is None:
                sampled = self._sample_independent(lgca, moving.sum(axis=-1), weights)
            else:
                sampled = moving.copy()
                sampled[..., mask] = self._sample_independent(lgca, moving[..., mask].sum(axis=-1),
                                                              weights[..., mask])
            if still is not None:
                sampled[..., still, :] = counts[..., still, :]
            lgca.nodes[lgca.nonborder] = sampled.reshape(interior.shape).astype(lgca.nodes.dtype)

    def _still_species(self, n_species):
        """The species whose cells keep their channels, or None if all move."""
        if self.species is None:
            return None
        from .lattice_state import _species_indices

        still = np.setdiff1d(np.arange(n_species), _species_indices(self.species, n_species))
        return still if len(still) else None

    def dependencies(self) -> set[str]:
        deps = set()
        for term in self.terms:
            deps.update(term.dependencies())
        return deps

    @staticmethod
    def _compile_terms(term_specs: Sequence[ReorientationTermSpec]) -> list[_ReorientationTerm]:
        from .rules import ReorientationCue

        example = "ReorientationTermSpec('polar_alignment', beta=2.0)"
        if isinstance(term_specs, (str, bytes, Mapping)) or not isinstance(term_specs, Iterable):
            raise ValueError(f".terms must be a list of terms, e.g. [{example}], "  # noqa: TRY004
                             f"got {term_specs!r}")
        terms = []
        for index, term_spec in enumerate(term_specs):
            if isinstance(term_spec, ReorientationCue):
                raise ValueError(f".terms[{index}] is the term {term_spec.name!r} itself; call it to "  # noqa: TRY004
                                 f"get an entry: {term_spec.__name__}(beta=2.0)")
            if not isinstance(term_spec, ReorientationTermSpec):
                raise ValueError(f".terms[{index}] must be a term, e.g. {example}, "  # noqa: TRY004
                                 f"got {term_spec!r}")
            if term_spec.name == "alignment" and _TERM_ALIASES.get("alignment") == "nematic_alignment":
                warn_user("The composed 'alignment' alias means nematic_alignment; "
                          "use 'nematic_alignment' or 'polar_alignment' explicitly", DeprecationWarning)
            definition = _term_definition(term_spec.name)
            if definition is None:
                matches = difflib.get_close_matches(term_spec.name, list_reorientation_terms(), n=1)
                hint = _zoo_hint(term_spec.name) or (f" (did you mean {matches[0]!r}?)" if matches else "")
                raise ValueError(f".terms[{index}] unknown reorientation term {term_spec.name!r}{hint}")
            try:
                terms.append(_FieldTerm(term_spec, definition))
            except (TypeError, ValueError) as exc:
                raise ValueError(f".terms[{index}] {exc}") from exc
        if not terms:
            terms.append(_FieldTerm(ReorientationTermSpec(name="random_walk"),
                                    _REORIENTATION_TERMS["random_walk"]))
        return terms

    def _channel_weights(self, lgca):
        """Summed channel weights of all terms, shape ``dims + (n_species, K)``."""
        n_species = getattr(lgca, "n_species", 1)
        weights = np.zeros(tuple(lgca.dims) + (n_species, lgca.K))
        for term in self.terms:
            if term.beta == 0:
                continue
            if term.species is None:
                weights += term.beta * term.weights[..., None, :]
            else:
                weights[..., term.species, :] += term.beta * term.weights
        return weights

    @staticmethod
    def _sample_independent(lgca, number, weights):
        """Every cell picks channel ``i`` with ``P(i) ∝ exp(w_i)``: a multinomial per node and species."""
        return lgca.rng.multinomial(np.asarray(number, dtype=np.int64), _softmax_last_axis(weights))

    def _sample_batches(self, lgca, weights, nodes=None, mask=None, write=True):
        """Sample new channel states with volume exclusion and write them to the interior (unless not ``write``).

        With a channel ``mask``, only the cells in these channels move, among them.
        """
        if nodes is None:
            nodes = lgca._reorientation_source_nodes[lgca.nonborder]
        if mask is not None:
            sampled = nodes.copy()
            sampled[..., mask] = self._sample_states(lgca, weights[..., mask], nodes[..., mask], subset=True)
            if write:
                lgca.nodes[lgca.nonborder] = sampled
            return sampled
        return self._sample_states(lgca, weights, nodes, write=write)

    def _sample_states(self, lgca, weights, nodes, subset=False, write=True):
        """New channel states of ``nodes`` (all their channels, or a subset of the model's)."""
        counts = nodes.sum(axis=-1)
        sampled = np.zeros_like(nodes)
        # Preserve the former spatial-then-species categorical draw order,
        # including full sites, while grouping computation by occupancy.
        draws = np.zeros(counts.shape)
        draws[counts > 0] = lgca.rng.random(np.count_nonzero(counts))
        ndim = len(lgca.dims)
        multispecies = counts.ndim > ndim
        channels = nodes.shape[-1]
        for count in np.unique(counts[counts > 0]).tolist():
            enumerates = _enumerates(channels, count)
            if enumerates:
                candidates = occupations(channels, count)
                matrix, table_size = _candidate_matrix(candidates), len(candidates)
            else:  # the table of _draw_occupations
                table_size = (channels + 1) * (count + 1)
            for indices in _candidate_batches(counts == count, table_size):
                species = indices[-1] if multispecies else np.zeros(len(indices[0]), dtype=int)
                site_weights = weights[indices[:ndim] + (species,)]
                if not enumerates:
                    sampled[indices] = _draw_occupations(site_weights, count, draws[indices], lgca.rng)
                    continue
                scores = site_weights @ matrix.T
                probabilities = _softmax_last_axis(scores)
                cumulative = np.cumsum(probabilities, axis=-1)
                cumulative /= cumulative[:, -1:]
                choices = (cumulative <= draws[indices][:, None]).sum(axis=-1)
                sampled[indices] = candidates[choices]
        if write and not subset:
            lgca.nodes[lgca.nonborder] = sampled
        return sampled

    def _apply_identity(self, lgca, weights, mask=None):
        """Sample the occupied channels, then place the node's labelled cells on them at random."""
        from .lattice_state import place_labels

        labels = lgca.nodes[lgca.nonborder]
        # sampled without writing: the labels are placed in one write, so an interrupt cannot erase them
        occupied = self._sample_batches(lgca, weights, nodes=labels > 0, mask=mask, write=False)
        channels = np.ones(lgca.K, dtype=bool) if mask is None else mask
        lgca.nodes[lgca.nonborder] = place_labels(labels, occupied, channels, lgca.rng)

    def _cell_scores(self, lgca, cells):
        """The score of every cell in every channel, shape ``(cells, K)``.

        A cell's score in channel ``i`` is ``Σ_k beta_k strength_k w_ki``, with
        ``w_ki`` the weights of term ``k`` at the cell's node (or of the cell,
        for terms with :class:`~lgca.rules.CellWeights`) and ``strength_k`` the
        cell's trait that scales the term (1 without one).
        """
        from .cells import trait_array

        scores = np.zeros((len(cells), lgca.K))
        for term in self.terms:
            if term.beta == 0:
                continue
            if term.cell_weights is None:
                weights = term.weights.reshape(-1, lgca.K)[cells.index]
            else:
                weights = _match_cells(term, cells)
            strength = term.beta
            if term.trait is not None:
                values = trait_array(lgca, term.trait).values[cells.label].astype(float)
                if not np.all(np.isfinite(values)):
                    raise ValueError(f"the trait {term.trait!r}, which scales the term {term.name!r}, "
                                     "must be finite for every cell")
                strength = strength * values[:, None]
            scores += strength * weights
        if not np.all(np.abs(scores) < 1e300):  # also NaN; sums over the cells of a node must stay finite
            raise ValueError("the scores of the cells in the channels are too large (1e300 or more, or not a "
                             "number): choose smaller beta or smaller traits for the terms")
        return scores

    def _apply_traits(self, lgca, step, volume_exclusion, mask=None):
        """Reorientation with a weight per cell; with volume exclusion, the cells of a node draw together.

        With a channel ``mask``, only the cells in these channels move, among them.
        """
        from .lattice_state import LatticeState

        state = LatticeState(lgca, step=step, kind="reorientation")
        cells = state.cells
        channels = np.arange(lgca.K) if mask is None else np.flatnonzero(mask)
        moving = np.ones(len(cells), dtype=bool) if mask is None else mask[cells.channel]
        scores = self._cell_scores(lgca, cells)[moving][:, channels]
        if volume_exclusion:
            new = self._arrange(cells.index[moving], scores, len(channels), lgca.rng)
        else:  # every cell draws its channel from its own weights
            cumulative = np.cumsum(_softmax_last_axis(scores), axis=-1)
            draws = lgca.rng.random(len(scores)) * cumulative[:, -1]
            new = np.minimum((cumulative <= draws[:, None]).sum(axis=-1), len(channels) - 1)
        channel = cells.channel.copy()
        channel[moving] = channels[new]
        cells._set(channel=channel)
        state._cells_changed()
        state.commit()

    def _arrange(self, index, scores, K, rng):
        """New channels of the cells, all nodes at once: an exact draw, or a Markov chain for many channels.

        Up to ``_EXACT_CHANNELS`` channels, :func:`_draw_arrangements` draws
        the labelled state of every node. Its cost doubles with every channel,
        so nodes with more channels get a Markov chain.

        The chain starts from a random arrangement of each node's cells. In
        every sweep each pair of channels swaps its contents (cells or
        nothing) once with the heat-bath probability ``1 / (1 + exp(-delta))``,
        with ``delta`` the change of the score. The pairs of a round
        (:func:`_channel_pairs`) are disjoint and the score is a sum over
        cells, so they swap independently. The number of swaps a cell is
        offered does not depend on how many cells share its node. Every sweep
        takes the rounds in a new random order: in the order of ``r``, two
        rounds in a row move a cell by one channel, and channels with equal
        scores mix slowly. Swaps of two channels leave some states only
        through worse ones: with strong scores that rank the channels
        differently for every cell, the chain needs more sweeps or stays
        where the random start led it.
        """
        n = len(index)
        if n == 0 or K == 1:
            return np.zeros(n, dtype=np.int64)
        nodes, row = np.unique(index, return_inverse=True)
        per_row = np.bincount(row)
        # position of each cell among the cells of its node
        order = np.argsort(row, kind="stable")
        starts = np.r_[0, np.cumsum(per_row)[:-1]]
        rank = np.empty(n, dtype=np.int64)
        rank[order] = np.arange(n) - np.repeat(starts, per_row)
        if K <= _EXACT_CHANNELS:
            table = np.full((len(nodes), per_row.max()), n, dtype=np.int64)  # the node's cells, then n
            table[row, rank] = np.arange(n)
            padded = np.concatenate([scores, np.zeros((1, K))])
            channel = np.empty(n + 1, dtype=np.int64)
            size = max(_ARRANGEMENT_TABLE >> K, 1)
            by_number = np.argsort(per_row, kind="stable")  # nodes with few cells need less work
            for first in range(0, len(nodes), size):
                batch = by_number[first:first + size]
                cells = table[batch, :per_row[batch[-1]]].T
                channel[cells] = _draw_arrangements(padded[cells].transpose(0, 2, 1), rng.random(cells.shape))
            return channel[:-1]
        # random start: the node's cells on the first channels of a random permutation
        permutation = np.argsort(rng.random((len(nodes), K)), axis=-1)
        occupant = np.full((len(nodes), K), n, dtype=np.int64)
        occupant[row, permutation[row, rank]] = np.arange(n)
        # the score of a cell in a channel; row n: an empty channel, score 0
        padded = np.concatenate([scores, np.zeros((1, K))]).ravel()
        rounds = [(a, b, a[:, None], b[:, None]) for a, b in _channel_pairs(K)]
        for first in range(0, len(nodes), _NODES_PER_CHAIN_BATCH):
            batch = slice(first, first + _NODES_PER_CHAIN_BATCH)
            content = np.ascontiguousarray(occupant[batch].T) * K  # where the occupant's scores start
            for _ in range(int(self.sweeps)):
                for r in rng.permutation(K):
                    a, b, to_a, to_b = rounds[r]
                    in_a, in_b = content[a], content[b]
                    loss = (padded[in_a + to_a] + padded[in_b + to_b]) - (padded[in_a + to_b] + padded[in_b + to_a])
                    swap = rng.random(loss.shape) * (1 + np.exp(np.minimum(loss, 700))) < 1
                    content[a] = np.where(swap, in_b, in_a)
                    content[b] = np.where(swap, in_a, in_b)
            occupant[batch] = content.T // K
        channel = np.empty(n, dtype=np.int64)
        held = np.nonzero(occupant < n)
        channel[occupant[held]] = held[1]
        return channel

    def _apply_nove_identity(self, lgca, weights, mask=None):
        """Sample cell numbers per channel, then place the node's cells on them in random order."""
        from .lattice_state import LatticeState

        state = LatticeState(lgca, kind="reorientation")
        before = state.counts[..., 0, :]
        if mask is None:
            after = self._sample_independent(lgca, before.sum(axis=-1)[..., None], weights)[..., 0, :]
            mask = np.ones(lgca.K, dtype=bool)
        else:
            after = before.copy()
            after[..., mask] = self._sample_independent(lgca, before[..., mask].sum(axis=-1),
                                                        weights[..., 0, :][..., mask])
        state._place_cells(after, mask)
        state._counts = after[..., None, :]
        state.commit()
