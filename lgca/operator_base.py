"""Stable public contracts for interaction operators.

This module contains only extension-facing data and lifecycle types.  Numerical
implementations and the global registry live in separate modules so third-party
operators do not need to import the built-in plugin catalogue.
"""

from __future__ import annotations

import inspect
import textwrap
from collections.abc import Mapping
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

import numpy as np

__all__ = [
    "BirthDeathOperator",
    "ConservationLaw",
    "FieldOperator",
    "InteractionOperator",
    "ParameterSpec",
    "PhenotypeSwitchOperator",
    "PluginInfo",
    "ReorientationOperator",
    "ReorientationTerm",
]


# True while operator objects are copied as templates for a new model (lgca.pipeline._copy_templates); the
# copies may then leave out what the operator's ``setup`` computes again, such as the matrices of a field
_COPYING_TEMPLATES: ContextVar[bool] = ContextVar("lgca_copying_templates", default=False)


def _own_parameters(function) -> Mapping[str, inspect.Parameter]:
    """The parameters that a user's function takes itself.

    ``inspect.signature`` gives a function wrapped with ``functools.wraps`` the parameters of the function inside,
    which a wrapper such as ``wrapper(state)`` does not take.
    """
    try:
        return inspect.signature(function, follow_wrapped=False).parameters
    except (TypeError, ValueError):  # e.g. a compiled function without a signature
        return {}


def array_defaults(function) -> dict[str, np.ndarray]:
    """The parameters of a user's function whose default is an array (see :func:`read_only`).

    Not those of a function inside a wrapper, which may set them itself.
    """
    return {name: parameter.default for name, parameter in _own_parameters(function).items()
            if isinstance(parameter.default, np.ndarray)}


def accepted_defaults(function) -> dict[str, Any]:
    """The defaults of a stack's function that a call can name: with ``**kwargs``, a wrapper hands on those of the
    function inside."""
    parameters = _own_parameters(function)
    defaults = {name: parameter.default for name, parameter in parameters.items()
                if parameter.default is not parameter.empty}
    if hasattr(function, "__wrapped__") and any(parameter.kind is parameter.VAR_KEYWORD
                                                for parameter in parameters.values()):
        inside = accepted_defaults(function.__wrapped__)
        defaults.update({name: value for name, value in inside.items() if name not in parameters})
    return defaults


def read_only(parameters: Mapping[str, Any]) -> dict[str, Any]:
    """``parameters`` for a call of a user's function, with arrays as read-only views.

    The arrays belong to the model's spec, or are the function's defaults, which all models share: an edit in
    place, e.g. ``rates *= 0.5``, would last for the rest of the run or reach later models, so it raises.
    """
    arguments = dict(parameters)
    for name, value in arguments.items():
        if isinstance(value, np.ndarray):
            arguments[name] = value.view()
            arguments[name].flags.writeable = False
    return arguments


# fields of ParameterSpec that nothing in lgca sets; they are deprecated
_UNUSED_PARAMETER_FIELDS = {"shape": None, "dependencies": (), "validator": None}


@dataclass(frozen=True)
class ParameterSpec:
    """Machine-readable contract for a plugin parameter.

    Attributes
    ----------
    default : Any
        Value used when the parameter is not given.
    required : bool, default=False
        Whether the parameter must be given.
    type_label : str, optional
        A type that :func:`lgca.plugins.validate_plugin_parameters` checks:
        ``"probability"`` (values in [0, 1]), ``"finite scalar"``,
        ``"positive integer"``, ``"non-negative integer"``, ``"string"`` or
        ``"boolean"``. Other labels are descriptions only.
    allowed_values : tuple, optional
        The values the parameter may take.
    description : str
        Plain-language meaning, shown by :func:`lgca.plugins.describe_plugin`.
    shape, dependencies, validator
        Deprecated: nothing in lgca sets them, and ``validator`` and
        ``dependencies`` are not checked. Check values in the operator's
        ``validate`` method instead.
    """

    default: Any = None
    required: bool = False
    type_label: str | None = None
    shape: Any = None
    allowed_values: tuple[Any, ...] | None = None
    dependencies: tuple[str, ...] = ()
    validator: str | None = None
    description: str = ""

    def __post_init__(self):
        given = [name for name, unset in _UNUSED_PARAMETER_FIELDS.items() if getattr(self, name) != unset]
        if given:
            from ._warnings import warn_user

            warn_user(f"ParameterSpec.{', '.join(given)} is deprecated and will be removed; check the "
                      "parameter in the operator's validate method instead", DeprecationWarning)

    @classmethod
    def from_metadata(cls, metadata: Any) -> ParameterSpec:
        if isinstance(metadata, cls):
            return metadata
        if isinstance(metadata, Mapping):
            validator = metadata.get("validator")
            return cls(
                default=metadata.get("default"),
                required=bool(metadata.get("required", "default" not in metadata)),
                type_label=metadata.get("type_label"),
                shape=metadata.get("shape"),
                allowed_values=_tuple_or_none(metadata.get("allowed_values")),
                dependencies=tuple(metadata.get("dependencies", ())),
                validator=validator,
                description=metadata.get("description", ""),
            )
        return cls(default=metadata, required=False)

    def to_dict(self) -> dict[str, Any]:
        data = {
            "default": self.default,
            "required": self.required,
            "type_label": self.type_label,
            "shape": self.shape,
            "allowed_values": self.allowed_values,
            "dependencies": self.dependencies,
            "validator": self.validator,
            "description": self.description,
        }
        return {key: value for key, value in data.items() if value not in (None, "", ())}

    def __getitem__(self, key: str) -> Any:
        return self.to_dict()[key]


def _tuple_or_none(value):
    if value is None:
        return None
    return tuple(value)


@dataclass(frozen=True)
class ConservationLaw:
    """Conservation contract advertised by an interaction plugin."""

    conserves_total_particles: bool | None
    conserves_phenotype_particles: bool | None
    conserves_momentum: bool | None
    changes: tuple[str, ...] = ()

    def describe(self) -> str:
        parts = []
        if self.conserves_total_particles is True:
            parts.append("total mass")
        elif self.conserves_total_particles is False:
            parts.append("changes total mass")
        if self.conserves_phenotype_particles is True:
            parts.append("phenotype mass")
        elif self.conserves_phenotype_particles is False:
            parts.append("changes phenotype mass")
        if self.conserves_momentum is True:
            parts.append("momentum")
        elif self.conserves_momentum is False:
            parts.append("changes momentum")
        parts.extend(self.changes)
        return ", ".join(parts)


@dataclass(frozen=True)
class PluginInfo:
    """Public metadata for a registered plugin.

    ``legacy_source``, ``port_status`` and ``test_status`` are internal
    bookkeeping of the port from the legacy interaction functions and will be
    removed with them; new plugins leave them out.
    """

    name: str
    operator_kind: str
    backend_families: tuple[str, ...]
    legacy_source: str | None = None
    aliases: tuple[str, ...] = ()
    parameters: Mapping[str, Any] = field(default_factory=dict)
    conservation_law: ConservationLaw = field(
        default_factory=lambda: ConservationLaw(None, None, None)
    )
    port_status: str = "legacy_wrapper"
    test_status: str = "unverified"
    mutates_families: bool = False
    description: str = ""
    deprecated: str = ""  # the warning of a deprecated name, e.g. a legacy name with a family prefix

    @property
    def parameter_specs(self) -> dict[str, ParameterSpec]:
        """Return parameters normalized to :class:`ParameterSpec` objects."""

        return {
            name: ParameterSpec.from_metadata(metadata)
            for name, metadata in self.parameters.items()
        }

    def __str__(self) -> str:
        """Readable summary: purpose, pipeline phase, model families and parameters."""
        lines = [self.name]
        lines.extend(textwrap.wrap(self.description, width=90, initial_indent="  ", subsequent_indent="  "))
        lines.append(f"  Phase: {self.operator_kind}. Model families: {', '.join(self.backend_families)}.")
        if self.aliases:
            lines.append(f"  Also available as: {', '.join(self.aliases)}.")
        law = self.conservation_law
        quantities = {"number of cells": law.conserves_total_particles,
                      "cells per species or phenotype": law.conserves_phenotype_particles,
                      "momentum": law.conserves_momentum}
        conserved = [name for name, kept in quantities.items() if kept is True]
        changed = [name for name, kept in quantities.items() if kept is False]
        changed += [change for change in law.changes if change not in ("particle number",)]
        if conserved:
            lines.append(f"  Conserves: {', '.join(conserved)}.")
        if changed:
            lines.append(f"  Changes: {', '.join(changed)}.")
        specs = self.parameter_specs
        if specs:
            lines.append("  Parameters:")
            for name, spec in specs.items():
                default = "required" if spec.required else f"default {spec.default!r}"
                lines.append(f"    {name} ({default})")
                if spec.description:
                    lines.extend(textwrap.wrap(spec.description, width=88, initial_indent="        ",
                                               subsequent_indent="        "))
        return "\n".join(line for line in lines if line is not None)

    def _repr_pretty_(self, printer, cycle) -> None:
        printer.text(str(self))

    def __deepcopy__(self, memo) -> PluginInfo:
        # a registered description: the copies of an operator (one per model) share it
        return self


def _named_fields(parameters: Mapping[str, Any], info: PluginInfo | None) -> set[str]:
    """The fields that ``parameters`` of the rule or term ``info`` name: ``field``, or its default, and the
    cues nested in them."""
    field = parameters.get("field")
    if field is None and info is not None and "field" in info.parameter_specs:
        field = info.parameter_specs["field"].default
    fields = {field} if isinstance(field, str) else set()
    _add_cue_fields(parameters, fields)
    return fields


def _add_cue_fields(value, fields: set[str]) -> None:
    """Add the fields read by the cues (``{"name": "field", "field": ...}``) nested in ``value``."""
    if isinstance(value, Mapping):
        if value.get("name") in ("field", "gradient") and isinstance(value.get("field"), str):
            fields.add(value["field"])
        for item in value.values():
            _add_cue_fields(item, fields)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _add_cue_fields(item, fields)


class InteractionOperator:
    """Base class for an explicitly registered interaction-phase operator."""

    def __init__(self, info: PluginInfo, parameters: Mapping[str, Any] | None = None):
        self.info = info
        self.parameters = dict(parameters or {})

    @property
    def name(self) -> str:
        return self.info.name

    @property
    def operator_kind(self) -> str:
        return self.info.operator_kind

    @property
    def conservation_law(self) -> ConservationLaw:
        return self.info.conservation_law

    def validate(self, context) -> None:
        """Validate the operator against a model context."""

    def validate_parameter_contracts(self, context) -> None:
        """Validate user-supplied parameters against plugin metadata."""

        from .plugins import validate_plugin_parameters

        validate_plugin_parameters(self.info, self.parameters, context=context)

    def setup(self, context) -> None:
        """Prepare cached state before the first timestep."""

    def apply(self, context, step: int) -> None:
        """Apply the stochastic interaction sub-step."""

        raise NotImplementedError

    def dependencies(self) -> set[str]:
        """Return fields read by this operator."""

        return set()

    def outputs(self) -> set[str]:
        """Return fields written by this operator."""

        return {"nodes"}


class BirthDeathOperator(InteractionOperator):
    """Marker base for particle-number changing operators."""


class PhenotypeSwitchOperator(InteractionOperator):
    """Marker base for phenotype/species-changing operators."""


class ReorientationOperator(InteractionOperator):
    """Marker base for mass-preserving reorientation operators."""


class ReorientationTerm(InteractionOperator):
    """Marker base for terms combined by a reorientation sampler."""


class FieldOperator(InteractionOperator):
    """Marker base for operators that update a field and leave the cells unchanged."""
