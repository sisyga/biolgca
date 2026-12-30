"""Declarative model specifications and execution helpers."""

from __future__ import annotations

import contextvars
import functools
import importlib.metadata
import importlib.resources
import importlib.util
import difflib
import json
import math
import re
import signal
import sys
import threading
import time
from ._warnings import warn_user
from copy import deepcopy
from dataclasses import MISSING as dataclass_missing
from dataclasses import dataclass, field, fields as dataclass_fields, is_dataclass, replace
from pathlib import Path, PurePath
from typing import Any, Collection, Mapping, Sequence

import numpy as np

from . import get_lgca
from .base import normalize_dims
from .lattice_state import _pad_field
from .operator_base import InteractionOperator, _named_fields
from .operator_registry import UnknownPluginError
from .pipeline import (
    BirthDeathSpec,
    InteractionPipelineSpec,
    PhenotypeSwitchSpec,
    ReorientationSpec,
    ReorientationTermSpec,
    compile_pipeline,
)
from .regular import LARGE, piece
from .rules import StackOperator
from .simulation import DEFAULT_RECORDING_LIMIT_BYTES, RunData, SimulationRunner


MODEL_SPEC_SCHEMA_VERSION = 1
ARRAY_FILE_SUFFIX = ".arrays.npz"
MODEL_FILE_SUFFIXES = frozenset({".json", ".yaml", ".yml"})
DEFAULT_MAX_INLINE_ARRAY = 100  # arrays with more elements go to the array file of save_model_spec
MODEL_SPEC_INITIALIZER_NAMES = frozenset({"region", "from_npz"})
BACKENDS = ("numpy", "fast", "gpu", "auto")  # what runs the time steps, see _resolve_backend
_AT_ONCE_SECONDS = 0.1  # the compiled core answers Ctrl-C and moves the progress bar about this often

__all__ = [
    "AnalysisSpec",
    "CompiledModel",
    "Description",
    "MODEL_SPEC_SCHEMA_VERSION",
    "ModelContext",
    "ModelRunResult",
    "ModelSpec",
    "SpaceSpec",
    "StateSpec",
    "TimeSpec",
    "UncheckedChangeWarning",
    "build_model",
    "describe_model_graph",
    "load_model_spec",
    "load_model_spec_schema",
    "migrate_model_spec_dict",
    "model_spec_from_dict",
    "model_spec_from_json",
    "model_spec_from_yaml",
    "model_spec_to_dict",
    "model_spec_to_json",
    "model_spec_to_yaml",
    "run_model",
    "save_model_spec",
]


@dataclass(frozen=True)
class Description:
    """Human-readable description of a model, stored with its files and results.

    Attributes
    ----------
    title : str
        Short name of the model.
    details : str, default=""
        Free text: the question, assumptions or references.
    tags : tuple of str, default=()
        Keywords for finding the model later.
    """

    title: str
    details: str = ""
    tags: tuple[str, ...] = ()

    @property
    def summary(self) -> str:
        return self.details


@dataclass(frozen=True)
class SpaceSpec:
    """Lattice geometry, size and boundary condition.

    Attributes
    ----------
    geometry : str, default="hex"
        ``"lin"`` (1D, 2 velocity channels), ``"square"`` (4), ``"hex"``
        (hexagonal, 6), ``"cubic"`` (3D, 6) or ``"moore"`` (3D Moore
        neighbourhood, 26). Aliases such as ``"1d"`` or ``"hexagonal"`` are
        accepted and normalized.
    dims : int or tuple of int, optional
        Number of nodes along each axis, e.g. ``(50, 50)``. Defaults to 100
        nodes in 1D, 50 x 50 in 2D and 10 x 10 x 10 in 3D. Hexagonal lattices
        with periodic or inflow boundaries need an even number of rows.
    boundary : str, default="periodic"
        ``"periodic"`` (opposite edges connected), ``"reflecting"`` (no-flux
        walls; cells bounce back) or ``"absorbing"`` (cells leaving the domain
        are lost). ``"inflow"`` (cells enter at the left edge) exists on square
        and hexagonal lattices, in models without identities. Aliases such as
        ``"pbc"`` or ``"refl"`` are accepted.
    """

    geometry: str = "hex"
    dims: Any = None
    boundary: str = "periodic"


@dataclass(frozen=True)
class StateSpec:
    """Model family, channels and initial state.

    ``volume_exclusion``, ``identity_based`` and ``n_species`` select the
    model family. At most one of ``density``, ``nodes`` and ``initializer``
    may be given; without any of them, cells are placed at random with a mean
    of 0.1 cells per node.

    Attributes
    ----------
    density : float, optional
        Mean number of cells per node, of all species together, not the
        fraction of occupied channels. With volume exclusion, each channel is
        occupied independently with probability ``density / (n_species * K)``,
        where ``K`` is the number of channels per node and species (velocity
        plus rest channels), so ``density <= n_species * K``. Without volume
        exclusion, channel populations are Poisson distributed.
    nodes : array_like, optional
        Explicit initial channel state of shape ``dims + (K,)``, or
        ``dims + (n_species, K)`` for several species. Values are occupation
        (0/1) with volume exclusion and cell counts without. In identity-based
        models with volume exclusion they are cell labels (0 for empty);
        without it, cell counts, whose cells get the labels 0, 1, ..., or an
        object array with a list of labels per channel.
    restchannels : int, default=0
        Number of rest channels per node, in addition to the velocity channels
        of the geometry. Resting cells do not move; several growth and
        switching interactions need at least one rest channel. Identity-based
        models without volume exclusion always use one rest channel.
    volume_exclusion : bool, default=True
        With volume exclusion, each channel holds at most one cell. Without
        it, channels hold any number of cells, up to ``capacity`` per node for
        the interactions that use one.
    identity_based : bool, default=False
        Track individual cells with labels and heritable properties (e.g. a
        birth rate that mutates), as needed for evolutionary models.
    n_species : int, default=1
        Number of cell species (models without identities only).
    capacity : int, optional
        Crowding scale: the number of cells per node at which crowding-dependent
        rates, such as the division probability ``birth_rate * (1 - n / capacity)``
        of ``birth_death``, reach zero. It is not a hard limit (only volume
        exclusion is, one cell per channel), except for ``birth_death`` with
        ``crowding=False``. Models without volume exclusion always have one;
        with volume exclusion it is optional. In models without volume
        exclusion and without identities that have rest channels, a capacity
        above ``K`` also changes a random start (``density`` or a region): a
        share ``1 - velocity channels / capacity`` of the cells is then at rest,
        most of them in the last rest channel, instead of all channels being
        alike. Give ``nodes`` for another start.
    initializer : mapping, optional
        A named initial condition, e.g. a region in the centre with 4 cells
        per node (on a square lattice without rest channels, every channel):
        ``{"name": "region", "parameters": {"extent": 5, "density": 4}}``, or
        ``{"name": "from_npz", "parameters": {"path": "state.npz"}}``.
    parameters : mapping, default={}
        Further keyword arguments for the LGCA constructor, such as
        ``r_int``, the number of layers of ghost nodes around the lattice. The
        built-in rules use the nearest neighbours whatever its value; more
        layers are for functions ``f(lgca)`` of your own that look further.
    fields : mapping, default={}
        Named arrays that interactions can use, e.g. a scalar signal of shape
        ``dims`` for ``chemotaxis`` or a director field of shape
        ``dims + (d,)`` for ``contact_guidance``; a number is the same value
        at every node. Each field becomes an attribute of the LGCA object. A
        field that a ``pde`` operator updates (:class:`lgca.fields.PDESpec`)
        changes during the run; the others stay as given.
    traits : mapping, default={}
        Initial traits of the cells of an identity-based model, e.g.
        ``{"kappa": 4.0, "theta": 0.6}``. A value is either one number for all
        initial cells or a sequence with one number per initial cell, in the
        order of their labels (cells are labelled along the lattice, node by
        node and channel by channel). Daughters inherit the traits of their
        mother; rules read them with ``state.cells["kappa"]``.
    """

    density: float | None = None
    nodes: Any = None
    restchannels: int = 0
    volume_exclusion: bool = True
    identity_based: bool = False
    n_species: int = 1
    capacity: int | None = None
    initializer: Mapping[str, Any] | None = None
    parameters: Mapping[str, Any] = field(default_factory=dict)
    fields: Mapping[str, Any] = field(default_factory=dict)
    traits: Mapping[str, Any] = field(default_factory=dict)

    def __repr__(self) -> str:
        # arrays (an initial state, fields, traits per cell) by shape: their values would fill a notebook
        given = [f"{item.name}={_compact_repr(getattr(self, item.name))}" for item in dataclass_fields(self)
                 if not _is_default(getattr(self, item.name), item)]
        return f"StateSpec({', '.join(given)})"


def _is_default(value, item) -> bool:
    """Whether ``value`` is the default of the dataclass field ``item``."""
    if isinstance(value, np.ndarray):
        return False
    default = item.default_factory() if item.default_factory is not dataclass_missing else item.default
    return type(value) is type(default) and value == default


def _compact_repr(value) -> str:
    """``repr(value)``, with arrays and long sequences shown by their shape and type."""
    if isinstance(value, Mapping):
        return "{" + ", ".join(f"{key!r}: {_compact_repr(item)}" for key, item in value.items()) + "}"
    if isinstance(value, np.ndarray) and value.size > 1:
        return f"<array of shape {value.shape}, {value.dtype}>"
    if isinstance(value, (list, tuple)) and len(value) > 8:
        return f"<{type(value).__name__} of {len(value)} values>"
    return repr(value)


@dataclass(frozen=True)
class TimeSpec:
    """Number of time steps and random seed.

    Attributes
    ----------
    steps : int, default=100
        Number of time steps to simulate. Each step applies the interactions
        and then moves the cells (propagation).
    seed : int, optional
        Seed of the random number generator, a non-negative integer. The
        same seed and model give the same trajectory. Without a seed, every
        run draws a new one and records it in ``result.spec.time.seed`` and
        ``result.metadata["seed"]`` (and in ``model.resolved.json`` for
        command-line runs), so any run can be repeated.
        If you draw starting cells or traits yourself, use another generator,
        e.g. ``np.random.default_rng([seed, 1])``: ``np.random.default_rng(seed)``
        gives the very numbers from which the model then draws its first events.
    timing_trace : int, default=0
        Number of per-operator timing records to keep in the run metadata,
        for profiling.
    """

    steps: int = 100
    seed: int | None = None
    timing_trace: int = 0


@dataclass(frozen=True)
class AnalysisSpec:
    """What to record during a run.

    Attributes
    ----------
    observers : sequence of observers, default=()
        Recorders and plotting observers from :mod:`lgca.simulation` and
        :mod:`lgca.plotting`, e.g. ``[DensityRecorder(), PopulationRecorder()]``.
        Recorded data is stored on ``result.lgca`` (``dens_t``, ``n_t``, ...)
        and, for command-line runs, in ``measurements.npz``. Without observers
        only the final state is available.
    """

    observers: Sequence[Any] = field(default_factory=tuple)


@dataclass(frozen=True)
class ModelSpec:
    """Complete, shareable description of a simulation.

    A model specification holds data only. Run it with :func:`run_model`, save
    it with :func:`save_model_spec` and load it with :func:`load_model_spec`.
    A model built from a spec keeps its own copy of it: changing the spec
    afterwards, or building further models from it, does not change a model
    already built. Operator objects in ``dynamics`` are templates, of which
    every model runs its own copy (``model.pipeline.operators[i]``);
    observers are shared (they record the run for the caller).

    Attributes
    ----------
    description : Description
        Title, details and tags.
    space : SpaceSpec
        Lattice geometry, size and boundary condition.
    state : StateSpec
        Model family, channels and initial state.
    time : TimeSpec
        Number of steps and random seed.
    dynamics : InteractionPipelineSpec
        The interactions applied in every time step, before propagation.
    analysis : AnalysisSpec or None
        What to record during the run.

    Examples
    --------
    >>> from lgca.model import ModelSpec, SpaceSpec, StateSpec, TimeSpec, run_model
    >>> from lgca.pipeline import InteractionPipelineSpec
    >>> spec = ModelSpec(
    ...     space=SpaceSpec(geometry="square", dims=(20, 20)),
    ...     state=StateSpec(density=0.5),
    ...     time=TimeSpec(steps=50, seed=1),
    ...     dynamics=InteractionPipelineSpec(operators=[{"name": "random_walk"}]),
    ... )
    >>> result = run_model(spec, showprogress=False)
    """

    description: Description = field(default_factory=lambda: Description(title="LGCA model"))
    space: SpaceSpec = field(default_factory=SpaceSpec)
    state: StateSpec = field(default_factory=StateSpec)
    time: TimeSpec = field(default_factory=TimeSpec)
    dynamics: InteractionPipelineSpec = field(default_factory=InteractionPipelineSpec)
    analysis: AnalysisSpec | None = field(default_factory=AnalysisSpec)


def model_spec_to_dict(spec: ModelSpec) -> dict[str, Any]:
    """Convert a :class:`ModelSpec` to a JSON-compatible dictionary."""

    _validate_sections(spec)
    _validate_description(spec.description)
    return {
        "schema_version": MODEL_SPEC_SCHEMA_VERSION,
        "model": {
            "description": {
                "title": _to_jsonable(spec.description.title, "model.description.title"),
                "details": _to_jsonable(spec.description.details, "model.description.details"),
                "tags": _to_jsonable(list(spec.description.tags), "model.description.tags"),
            },
            "space": {
                "geometry": _to_jsonable(spec.space.geometry, "model.space.geometry"),
                "dims": _to_jsonable(spec.space.dims, "model.space.dims"),
                "boundary": _to_jsonable(spec.space.boundary, "model.space.boundary"),
            },
            "state": {
                "density": _to_jsonable(spec.state.density, "model.state.density"),
                "nodes": _to_jsonable(spec.state.nodes, "model.state.nodes"),
                "restchannels": _to_jsonable(spec.state.restchannels, "model.state.restchannels"),
                "volume_exclusion": _to_jsonable(spec.state.volume_exclusion, "model.state.volume_exclusion"),
                "identity_based": _to_jsonable(spec.state.identity_based, "model.state.identity_based"),
                "n_species": _to_jsonable(spec.state.n_species, "model.state.n_species"),
                "capacity": _to_jsonable(spec.state.capacity, "model.state.capacity"),
                "initializer": _to_jsonable(spec.state.initializer, "model.state.initializer"),
                "parameters": _to_jsonable(dict(spec.state.parameters), "model.state.parameters"),
                "fields": _to_jsonable(dict(spec.state.fields), "model.state.fields"),
                "traits": _to_jsonable(dict(spec.state.traits), "model.state.traits"),
            },
            "time": {
                "steps": _to_jsonable(spec.time.steps, "model.time.steps"),
                "seed": _to_jsonable(spec.time.seed, "model.time.seed"),
                "timing_trace": _to_jsonable(spec.time.timing_trace, "model.time.timing_trace"),
            },
            "dynamics": {
                "operators": [_operator_to_dict(operator, f"model.dynamics.operators[{index}]")
                              for index, operator in enumerate(spec.dynamics.operators)],
                "propagation": _to_jsonable(spec.dynamics.propagation, "model.dynamics.propagation"),
                "field_updates": _to_jsonable(spec.dynamics.field_updates, "model.dynamics.field_updates"),
            },
            "analysis": None if spec.analysis is None else {
                "observers": [_observer_to_dict(observer) for observer in spec.analysis.observers],
            },
        },
    }


def model_spec_from_dict(data: Mapping[str, Any]) -> ModelSpec:
    """Build a :class:`ModelSpec` from :func:`model_spec_to_dict` output."""

    if not isinstance(data, Mapping):
        raise TypeError("model spec must be a mapping")
    data = migrate_model_spec_dict(dict(data))
    _validate_serialized_model(data)
    model = data["model"]
    description = model.get("description", {})
    space = model.get("space", {})
    state = model.get("state", {})
    time_spec = model.get("time", {})
    dynamics = model.get("dynamics", {})
    analysis = model.get("analysis")
    return ModelSpec(
        description=Description(
            title=description.get("title", "LGCA model"),
            details=description.get("details", ""),
            tags=tuple(description.get("tags", ())),
        ),
        space=SpaceSpec(
            geometry=space.get("geometry", "hex"),
            dims=_dims_from_json(_from_jsonable(space.get("dims"))),
            boundary=space.get("boundary", "periodic"),
        ),
        state=StateSpec(
            density=_from_jsonable(state.get("density")),
            nodes=_from_jsonable(state.get("nodes")),
            restchannels=state.get("restchannels", 0),
            volume_exclusion=state.get("volume_exclusion", True),
            identity_based=state.get("identity_based", False),
            n_species=state.get("n_species", 1),
            capacity=state.get("capacity"),
            initializer=_from_jsonable(state.get("initializer")),
            parameters=_from_jsonable(state.get("parameters", {})),
            fields=_from_jsonable(state.get("fields", {})),
            traits=_from_jsonable(state.get("traits", {})),
        ),
        time=TimeSpec(
            steps=time_spec.get("steps", 100),
            seed=time_spec.get("seed"),
            timing_trace=time_spec.get("timing_trace", 0),
        ),
        dynamics=InteractionPipelineSpec(
            operators=tuple(_operator_from_dict(operator) for operator in dynamics.get("operators", ())),
            propagation=dynamics.get("propagation", "default"),
            # Files written before the order became free always carry the old default False.
            allow_custom_order=dynamics.get("allow_custom_order") or None,
            field_updates=dynamics.get("field_updates", "simultaneous"),
        ),
        analysis=None if analysis is None else AnalysisSpec(
            observers=tuple(_observer_from_dict(observer) for observer in analysis.get("observers", ())),
        ),
    )


def model_spec_to_json(spec: ModelSpec, path: str | Path | None = None) -> str:
    """Serialize a :class:`ModelSpec` to JSON text or a file path."""

    text = json.dumps(model_spec_to_dict(spec), indent=2)
    if path is not None:
        Path(path).write_text(text, encoding="utf-8")
    return text


def model_spec_from_json(source: str | Path) -> ModelSpec:
    """Read a :class:`ModelSpec` from JSON text or a JSON file path."""

    with _array_files(source):
        return model_spec_from_dict(json.loads(_read_text_source(source)))


def model_spec_to_yaml(spec: ModelSpec, path: str | Path | None = None) -> str:
    """Serialize a :class:`ModelSpec` to YAML text.

    Without PyYAML, an optional dependency, the text is indented JSON, which
    :func:`model_spec_from_yaml` reads with and without PyYAML.
    """

    data = model_spec_to_dict(spec)
    try:
        import yaml
    except ImportError:
        text = json.dumps(data, indent=2)
    else:
        class Dumper(yaml.SafeDumper):
            """Quotes the text "1e5", which :func:`_parse_yaml` would read as a number."""

        Dumper.add_implicit_resolver("tag:yaml.org,2002:float", _YAML_EXPONENT, _YAML_EXPONENT_STARTS)
        text = yaml.dump(data, Dumper=Dumper, sort_keys=False)
    if path is not None:
        Path(path).write_text(text, encoding="utf-8")
    return text


def model_spec_from_yaml(source: str | Path) -> ModelSpec:
    """Read a :class:`ModelSpec` from YAML text or a YAML file path."""

    data = _parse_yaml(_read_text_source(source))
    with _array_files(source):
        return model_spec_from_dict(data)


# Numbers with an exponent as JSON and YAML 1.2 write them, e.g. 1e-05. PyYAML follows YAML 1.1, where a number
# needs a decimal point and a signed exponent, and takes the others for text.
_YAML_EXPONENT = re.compile(r"[-+]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)[eE][-+]?[0-9]+$")
_YAML_EXPONENT_STARTS = list("-+.0123456789")


def _parse_yaml(text: str):
    """The data of YAML text, or of JSON text (also without PyYAML); ``ValueError`` if it is neither."""
    try:
        return json.loads(text)  # as written without PyYAML; YAML would take its NaN and Infinity for text
    except json.JSONDecodeError as exc:
        broken = exc
    try:
        import yaml
    except ImportError:
        raise RuntimeError(
            "Reading YAML model specs requires PyYAML. Install biolgca[yaml] "
            "or use a .json model spec."
        ) from broken

    class Loader(yaml.SafeLoader):  # a class of its own: the resolvers of SafeLoader hold for the whole process
        """The safe loader, with the numbers of YAML 1.2."""

    Loader.add_implicit_resolver("tag:yaml.org,2002:float", _YAML_EXPONENT, _YAML_EXPONENT_STARTS)
    try:
        return yaml.load(text, Loader=Loader)  # a SafeLoader
    except yaml.YAMLError as exc:  # not a ValueError, and a text of several lines
        mark = getattr(exc, "problem_mark", None)
        where = "" if mark is None else f", line {mark.line + 1} column {mark.column + 1}"
        problem = getattr(exc, "problem", None) or str(exc).splitlines()[0]
        raise ValueError(f"not valid YAML: {problem}{where}") from exc


def save_model_spec(
    spec: ModelSpec,
    path: str | Path,
    file_format: str | None = None,
    *,
    max_inline_array: int | None = DEFAULT_MAX_INLINE_ARRAY,
) -> Path:
    """Save a model specification to ``.json``, ``.yaml`` or ``.yml``.

    This is the beginner-facing persistence helper. It chooses the format from
    the file suffix unless ``file_format`` is provided.

    Arrays with more than ``max_inline_array`` elements, e.g. initial nodes or
    fields, go to an array file next to the model file, ``<name>.arrays.npz``
    (``model.json`` -> ``model.arrays.npz``); the model file refers to them by
    name and with a hash of each array, and :func:`load_model_spec` reads them
    from there and warns if an array changed since. Keep the two files
    together. ``max_inline_array=None`` writes every array into the model file.
    Arrays of Python objects (lists of labels) always stay in the model file.
    A model file that is saved again without large arrays removes its old array
    file, unless another model file of the folder refers to it.
    """

    target = Path(path)
    selected = _resolve_model_spec_format(target, file_format)
    if selected not in ("json", "yaml"):
        raise ValueError("Use a .json, .yaml, or .yml file for model specs.")
    array_file = target.with_name(target.stem + ARRAY_FILE_SUFFIX)
    owned = array_file.exists() and _refers_to_array_file(target, array_file.name, unknown=False)
    arrays: dict[str, np.ndarray] = {}
    token = _ARRAY_SINK.set((array_file.name, max_inline_array, arrays))
    try:
        if selected == "json":
            model_spec_to_json(spec, target)
        else:
            model_spec_to_yaml(spec, target)
    finally:
        _ARRAY_SINK.reset(token)
    if arrays:
        np.savez_compressed(array_file, **arrays)
    elif owned and not any(_refers_to_array_file(path, array_file.name, unknown=True)
                           for path in _model_files_beside(target)):
        array_file.unlink()  # left from an earlier save of this model, and no other model file needs it
    return target


def _model_files_beside(target: Path) -> list[Path]:
    """The files in the folder of ``target`` that may be model files, also ``model`` beside ``model.json``."""
    return [path for path in target.parent.iterdir() if path.is_file()
            and (path.suffix.lower() in MODEL_FILE_SUFFIXES or path.name == target.stem)]


def _refers_to_array_file(path: Path, name: str, *, unknown: bool) -> bool:
    """Whether the model file ``path`` refers to the array file ``name``; ``unknown`` if it cannot be read."""
    try:
        text = path.read_text(encoding="utf-8")
        data = _parse_yaml(text) if "__ndarray_file__" in text else None
    except FileNotFoundError:
        return False
    except (OSError, ValueError, RuntimeError):
        return unknown
    pending = [data]
    while pending:
        value = pending.pop()
        if isinstance(value, Mapping):
            # without regard to case, as the file systems of Windows and macOS find files
            if str(value.get("__ndarray_file__")).casefold() == name.casefold():
                return True
            pending.extend(value.values())
        elif isinstance(value, list):
            pending.extend(value)
    return False


def load_model_spec(
    source: str | Path,
    file_format: str | None = None,
) -> ModelSpec:
    """Load a model specification from a path or JSON/YAML text.

    A string is a path if it ends in ``.json``, ``.yaml`` or ``.yml`` or names an
    existing file, and text otherwise.
    """

    path = _source_path(source)
    if path is not None:
        if not path.exists():
            raise FileNotFoundError(f"Could not find model spec file: {path}")
        if isinstance(source, Path) or file_format is not None or path.suffix.lower() in MODEL_FILE_SUFFIXES:
            selected = _resolve_model_spec_format(path, file_format)
        else:  # a string that names a file without a known suffix: YAML, which reads JSON text too
            selected = "yaml"
        return model_spec_from_json(path) if selected == "json" else model_spec_from_yaml(path)

    selected = _normalize_model_spec_format(file_format)
    text = str(source)
    if selected == "json" or (selected is None and text.lstrip().startswith(("{", "["))):
        return model_spec_from_json(text)
    if selected in (None, "yaml"):
        return model_spec_from_yaml(text)
    raise ValueError("file_format must be 'json' or 'yaml'.")


def migrate_model_spec_dict(data: dict[str, Any]) -> dict[str, Any]:
    """Migrate serialized model spec data to the current schema version."""

    version = data.get("schema_version", MODEL_SPEC_SCHEMA_VERSION)
    if version == MODEL_SPEC_SCHEMA_VERSION:
        if "schema_version" not in data:
            data = dict(data)
            data["schema_version"] = MODEL_SPEC_SCHEMA_VERSION
        return data
    raise ValueError(f"Unsupported ModelSpec schema_version {version!r}.")


def load_model_spec_schema() -> dict[str, Any]:
    """Load the packaged JSON Schema for the stable ModelSpec v1 wire format."""

    resource = importlib.resources.files("lgca.schemas").joinpath(
        "model-spec-v1.schema.json"
    )
    return json.loads(resource.read_text(encoding="utf-8"))


def _validate_serialized_model(data: Mapping[str, Any]) -> None:
    _reject_unknown_keys(data, {"schema_version", "model"}, "")
    model = _mapping_at(data.get("model"), "model")
    _reject_unknown_keys(
        model,
        {"description", "space", "state", "time", "dynamics", "analysis"},
        "model",
    )
    description = _mapping_at(model.get("description", {}), "model.description")
    space = _mapping_at(model.get("space", {}), "model.space")
    state = _mapping_at(model.get("state", {}), "model.state")
    time_spec = _mapping_at(model.get("time", {}), "model.time")
    dynamics = _mapping_at(model.get("dynamics", {}), "model.dynamics")
    analysis = model.get("analysis")
    if analysis is not None:
        analysis = _mapping_at(analysis, "model.analysis")

    _reject_unknown_keys(description, {"title", "details", "tags"}, "model.description")
    _reject_unknown_keys(space, {"geometry", "dims", "boundary"}, "model.space")
    _reject_unknown_keys(
        state,
        {
            "density", "nodes", "restchannels", "volume_exclusion", "identity_based",
            "n_species", "capacity", "initializer", "parameters", "fields", "traits",
        },
        "model.state",
    )
    _reject_unknown_keys(time_spec, {"steps", "seed", "timing_trace"}, "model.time")
    _reject_unknown_keys(
        dynamics, {"operators", "propagation", "allow_custom_order", "field_updates"}, "model.dynamics"
    )
    if analysis is not None:
        _reject_unknown_keys(analysis, {"observers"}, "model.analysis")

    for key in ("title", "details"):
        if key in description and not isinstance(description[key], str):
            raise TypeError(f"model.description.{key} must be a string")
    tags = description.get("tags", ())
    if isinstance(tags, (str, bytes)) or not isinstance(tags, Sequence):
        raise TypeError("model.description.tags must be a sequence of strings")
    if not all(isinstance(tag, str) for tag in tags):
        raise TypeError("model.description.tags must be a sequence of strings")
    for key in ("volume_exclusion", "identity_based"):
        if key in state and not isinstance(state[key], bool):
            raise TypeError(f"model.state.{key} must be a boolean")
    for key in ("parameters", "fields", "traits"):
        if key in state and not isinstance(state[key], Mapping):
            raise TypeError(f"model.state.{key} must be a mapping")
    initializer = state.get("initializer")
    if initializer is not None:
        initializer = _mapping_at(initializer, "model.state.initializer")
        _reject_unknown_keys(
            initializer, {"name", "parameters"}, "model.state.initializer"
        )
        if not isinstance(initializer.get("name"), str):
            raise TypeError("model.state.initializer.name must be a string")
        if initializer["name"] not in MODEL_SPEC_INITIALIZER_NAMES:
            valid = ", ".join(sorted(MODEL_SPEC_INITIALIZER_NAMES))
            raise ValueError(
                f"model.state.initializer.name must be one of: {valid}"
            )
        if not isinstance(initializer.get("parameters", {}), Mapping):
            raise TypeError("model.state.initializer.parameters must be a mapping")
    for key in ("restchannels", "n_species", "capacity"):
        value = state.get(key)
        if value is not None and not _is_whole_number(value):
            raise TypeError(f"model.state.{key} must be an integer, got {value!r}")
    for key in ("steps", "timing_trace"):
        value = time_spec.get(key)
        if value is not None and not _is_whole_number(value):
            raise TypeError(f"model.time.{key} must be an integer, got {value!r}")
    _validate_seed(time_spec.get("seed"))
    operators = dynamics.get("operators", ())
    if isinstance(operators, (str, bytes)) or not isinstance(operators, Sequence):
        raise TypeError("model.dynamics.operators must be a sequence")
    for index, operator in enumerate(dynamics.get("operators", ())):
        _validate_serialized_operator(operator, index)
    if dynamics.get("allow_custom_order") is not None and not isinstance(
        dynamics["allow_custom_order"], bool
    ):
        raise TypeError("model.dynamics.allow_custom_order must be a boolean")
    if dynamics.get("field_updates", "simultaneous") not in ("simultaneous", "sequential"):
        raise ValueError("model.dynamics.field_updates must be 'simultaneous' or 'sequential'")
    if analysis is not None:
        observers = analysis.get("observers", ())
        if isinstance(observers, (str, bytes)) or not isinstance(observers, Sequence):
            raise TypeError("model.analysis.observers must be a sequence")
        for index, observer in enumerate(observers):
            _validate_serialized_observer(observer, index)


def _validate_serialized_operator(operator, index: int) -> None:
    path = f"model.dynamics.operators[{index}]"
    operator = _mapping_at(operator, path)
    if "type" in operator:
        _reject_unknown_keys(
            operator, {"type", "sampler", "parameters", "terms"}, path
        )
        if operator.get("type") != "reorientation":
            raise ValueError(f"{path}.type must be 'reorientation'")
        terms = operator.get("terms", ())
        if isinstance(terms, (str, bytes)) or not isinstance(terms, Sequence):
            raise TypeError(f"{path}.terms must be a sequence")
        for term_index, term in enumerate(terms):
            term_path = f"{path}.terms[{term_index}]"
            term = _mapping_at(term, term_path)
            _reject_unknown_keys(
                term, {"name", "beta", "parameters", "species", "trait", "sensed_species"}, term_path
            )
            if not isinstance(term.get("name"), str):
                raise TypeError(f"{term_path}.name must be a string")
            if not isinstance(term.get("parameters", {}), Mapping):
                raise TypeError(f"{term_path}.parameters must be a mapping")
        if not isinstance(operator.get("parameters", {}), Mapping):
            raise TypeError(f"{path}.parameters must be a mapping")
        return
    _reject_unknown_keys(operator, {"name", "parameters"}, path)
    if not isinstance(operator.get("name"), str):
        raise TypeError(f"{path}.name must be a string")
    if not isinstance(operator.get("parameters", {}), Mapping):
        raise TypeError(f"{path}.parameters must be a mapping")


def _validate_serialized_observer(observer, index: int) -> None:
    path = f"model.analysis.observers[{index}]"
    observer = _mapping_at(observer, path)
    observer_type = observer.get("type")
    simple = {
        "NodeRecorder", "PopulationRecorder", "ChannelDensityRecorder",
        "PerTypeRecorder", "OrderParameterRecorder", "FamilyPopulationRecorder",
    }
    if observer_type in simple:
        allowed = {"type", "schedule"}
    elif observer_type == "DensityRecorder":
        allowed = {"type", "schedule", "dtype"}
    elif observer_type == "CSVSnapshotObserver":
        allowed = {"type", "schedule", "kind", "output_dir", "filename"}
    elif observer_type == "ScalarTimeSeriesRecorder":
        allowed = {"type", "schedule", "output_path"}
    elif observer_type == "FieldRecorder":
        allowed = {"type", "schedule", "fields"}
        fields = observer.get("fields")
        if (isinstance(fields, (str, bytes)) or not isinstance(fields, Sequence) or not fields
                or not all(isinstance(name, str) for name in fields)):
            raise TypeError(f"{path}.fields must be a list of field names")
    else:
        raise ValueError(f"{path}.type unknown observer {observer_type!r}")
    _reject_unknown_keys(observer, allowed, path)
    schedule = observer.get("schedule")
    if schedule is not None:
        schedule = _mapping_at(schedule, f"{path}.schedule")
        _reject_unknown_keys(schedule, {"every", "steps"}, f"{path}.schedule")


def _mapping_at(value, path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{path} must be a mapping")
    return value


def _reject_unknown_keys(mapping, allowed, path: str) -> None:
    for key in sorted(set(mapping) - set(allowed), key=str):
        full_path = f"{path}.{key}" if path else str(key)
        matches = difflib.get_close_matches(str(key), sorted(allowed), n=1)
        suggestion = f"; did you mean {matches[0]!r}?" if matches else ""
        raise ValueError(f"unknown configuration key {full_path}{suggestion}")


def describe_model_graph(spec: ModelSpec) -> dict[str, Any]:
    """Return a lightweight dependency graph for a model specification.

    It shows the fields that the parameters of the operators name, also in the
    cues of their probabilities, and not those that a rule, term or reaction
    reads or writes in its code.
    """

    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, str]] = []

    def add_node(node_id: str, kind: str, label: str | None = None) -> None:
        if not any(node["id"] == node_id for node in nodes):
            nodes.append({"id": node_id, "kind": kind, "label": label or node_id})

    add_node("state:nodes", "state", "nodes")
    for field_name in spec.state.fields:
        add_node(f"field:{field_name}", "field", field_name)

    for index, operator in enumerate(spec.dynamics.operators):
        name, dependencies = _operator_graph_info(operator)
        operator_id = f"operator:{index}:{name}"
        add_node(operator_id, "operator", name)
        for dependency in sorted(dependencies):
            add_node(f"field:{dependency}", "field", dependency)
            edges.append({"source": f"field:{dependency}", "target": operator_id})
        if name == "pde":  # a field operator writes its field, not the cells
            output = _operator_parameters(operator).get("field")
            add_node(f"field:{output}", "field", output)
            edges.append({"source": operator_id, "target": f"field:{output}"})
            continue
        info = getattr(operator, "info", None) or _registered_info(name)
        if getattr(info, "operator_kind", None) == "field":  # its code says which fields it writes; not the cells
            continue
        add_node("output:nodes", "output", "nodes")
        edges.append({"source": operator_id, "target": "output:nodes"})

    if spec.analysis is not None:
        for index, observer in enumerate(spec.analysis.observers):
            name = observer.__class__.__name__
            observer_id = f"observer:{index}:{name}"
            output = _observer_output_name(observer)
            add_node(observer_id, "observer", name)
            add_node(f"output:{output}", "output", output)
            edges.append({"source": observer_id, "target": f"output:{output}"})

    return {"schema_version": 1, "nodes": nodes, "edges": edges}


# While save_model_spec writes: (name of the array file, largest inline array, arrays for the file)
_ARRAY_SINK: contextvars.ContextVar = contextvars.ContextVar("lgca_array_sink", default=None)
# While a model file is read: its directory and the array files read from it
_ARRAY_SOURCE: contextvars.ContextVar = contextvars.ContextVar("lgca_array_source", default=None)


def _to_jsonable(value, path):
    """``value`` as JSON and YAML can hold it; ``path`` names it in the error for one that they cannot."""
    if isinstance(value, np.generic) or (
            isinstance(value, np.ndarray) and value.ndim == 0 and value.dtype != object):
        # a 0-dimensional array, e.g. from np.squeeze or an NPZ file, is the number it holds
        value = float(value) if value.dtype.kind == "f" else value.item()
    if isinstance(value, np.ndarray):
        sink = _ARRAY_SINK.get()
        if sink is not None and value.dtype != object and sink[1] is not None and value.size > sink[1]:
            from .provenance import array_hash

            filename, _, arrays = sink
            name = f"array_{len(arrays)}"
            arrays[name] = value
            # the hash tells, when the model file is read, whether another model saved next to it (e.g. a
            # .yaml beside the .json) has since written its own arrays to the shared file
            return {"__ndarray_file__": filename, "name": name, "dtype": str(value.dtype),
                    "shape": list(value.shape), "sha256": array_hash(value)}
        return {
            "__ndarray__": value.tolist() if value.dtype.kind in "biufU" else _to_jsonable(value.tolist(), path),
            "dtype": str(value.dtype),
            "shape": list(value.shape),
        }
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, str):
        return str.__str__(value)  # the text itself also of a subclass, which YAML refuses
    for number in (int, float):
        if isinstance(value, number):
            return number(value)
    if isinstance(value, (tuple, list, range)):  # tuples become lists
        return [_to_jsonable(item, path) for item in value]
    if isinstance(value, Mapping):
        return {str(key): _to_jsonable(item, f"{path}.{key}") for key, item in value.items()}
    if isinstance(value, PurePath):
        return value.as_posix()  # forward slashes name the same folder on every system
    if hasattr(value, "__array__") and not isinstance(value, np.generic):  # e.g. a pandas object
        return _to_jsonable(np.asarray(value), path)
    raise TypeError(f"ModelSpec is not portable: {path} holds {_article(type(value).__name__)} "
                    f"{type(value).__name__}, got {_compact_repr(value)}; a model file holds numbers, text, "
                    "lists, mappings and arrays")


def _from_jsonable(value):
    if isinstance(value, Mapping):
        if "__ndarray__" in value:
            dtype = np.dtype(value.get("dtype")) if value.get("dtype") is not None else None
            shape = value.get("shape")
            if dtype == np.dtype(object) and shape is not None:
                # A channel's list of cell labels is one object, even when every
                # channel has the same number of labels (including zero).
                array = np.empty(shape, dtype=object)

                def restore(items, index=()):
                    if len(index) == array.ndim:
                        array[index] = _from_jsonable(items)
                    else:
                        if len(items) != array.shape[len(index)]:
                            raise ValueError("inline array data does not match its shape")
                        for position, item in enumerate(items):
                            restore(item, index + (position,))

                restore(value["__ndarray__"])
                return array
            array = np.asarray(value["__ndarray__"], dtype=dtype)
            return array if shape is None else array.reshape(shape)
        if "__ndarray_file__" in value:
            return _array_from_file(value)
        if "__tuple__" in value:  # files written before tuples became lists
            return tuple(_from_jsonable(item) for item in value["__tuple__"])
        return {key: _from_jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_from_jsonable(item) for item in value]
    return value


def _dims_from_json(dims):
    return tuple(dims) if isinstance(dims, list) else dims


class _array_files:
    """Read the array files of the model file ``source`` (if it is a path) while building its spec."""

    def __init__(self, source):
        path = _source_path(source) if not isinstance(source, Path) else source
        self.base = None if path is None else path.resolve().parent

    def __enter__(self):
        self.token = _ARRAY_SOURCE.set((self.base, {}))

    def __exit__(self, *exc):
        _, opened = _ARRAY_SOURCE.get()
        for archive in opened.values():
            archive.close()
        _ARRAY_SOURCE.reset(self.token)


def _array_from_file(reference):
    from .initializers import _npz_errors

    filename, name = reference.get("__ndarray_file__"), reference.get("name")
    if (not isinstance(filename, str) or not isinstance(name, str) or Path(filename).name != filename
            or "\\" in filename or not filename.endswith(".npz")):
        raise ValueError(f"an array file must be a .npz file next to the model file, got {filename!r}")
    source = _ARRAY_SOURCE.get()
    if source is None or source[0] is None:
        raise ValueError(f"the model refers to arrays in {filename}; load it from its file with "
                         f"load_model_spec(path), with {filename} next to it")
    base, opened = source
    if filename not in opened:
        path = base / filename
        if not path.exists():
            raise FileNotFoundError(f"the model refers to arrays in {filename}, which is missing next to "
                                    f"the model file ({path}); keep the two files together")
        with _npz_errors(path):
            opened[filename] = np.load(path, allow_pickle=False)
    archive = opened[filename]
    if name not in archive.files:
        raise ValueError(f"{filename} has no array {name!r}")
    with _npz_errors(base / filename):
        array = archive[name]
    if list(array.shape) != list(reference.get("shape", array.shape)) or (
            "dtype" in reference and str(array.dtype) != reference["dtype"]):
        raise ValueError(f"the array {name!r} in {filename} does not match the model file "
                         f"(shape {list(array.shape)}, dtype {array.dtype})")
    expected = reference.get("sha256")  # written since 2026-10; older model files have none
    if isinstance(expected, str):
        from .provenance import array_hash

        found = array_hash(array)
        if found != expected:
            warn_user(f"the array {name!r} in {filename} changed after the model file was saved (sha256 "
                      f"{found[:16]}..., the model file expects {expected[:16]}...): another model saved with "
                      f"the same name, e.g. a .yaml next to a .json, may have overwritten it")
    return array


def _operator_to_dict(operator, path: str) -> dict[str, Any]:
    if isinstance(operator, (BirthDeathSpec, PhenotypeSwitchSpec)):
        return _registered_operator_to_dict(operator.name, operator.parameters, path)
    if isinstance(operator, ReorientationSpec):
        return {
            "type": "reorientation",
            "sampler": _to_jsonable(operator.sampler, f"{path}.sampler"),
            "parameters": _to_jsonable(dict(operator.parameters), f"{path}.parameters"),
            "terms": [_reorientation_term_to_dict(term, f"{path}.terms[{index}]")
                      for index, term in enumerate(operator.terms)],
        }
    if isinstance(operator, Mapping):
        if "name" not in operator:
            raise TypeError(
                "ModelSpec is not portable: operator mappings require a registered plugin name."
            )
        unexpected = set(operator) - {"name", "parameters"}
        if unexpected:
            raise TypeError(
                "ModelSpec is not portable: registered operator mappings support only "
                f"'name' and 'parameters', got {sorted(unexpected)}."
            )
        return _registered_operator_to_dict(operator["name"], operator.get("parameters", {}), path)
    if isinstance(operator, ReorientationTermSpec):  # saved by name, it would lose beta, species and trait
        raise TypeError(
            f"ModelSpec is not portable: the reorientation term {operator.name!r} is given as an operator; "
            "put it in ReorientationSpec(terms=[...]), or give one cue by name and parameters."
        )
    name = getattr(operator, "name", None)
    parameters = getattr(operator, "parameters", {})
    if name is not None:
        data = _registered_operator_to_dict(name, parameters, path)
        _warn_of_lost_attributes(operator, path)
        return data
    raise TypeError(
        "ModelSpec is not portable: operators must reference a registered plugin by name."
    )


def _warn_of_lost_attributes(operator, path: str) -> None:
    """Warn if the operator object holds more than its name and parameters, all that a model file keeps of it.

    ``InteractionPipelineSpec`` keeps such an object as it is (``pipeline._as_mapping``). An object that ran in a
    model holds what it computed there, which cannot be told from attributes that were set on it.
    """
    from .operator_base import InteractionOperator
    from .pipeline import _same
    from .plugins import default_registry

    if not isinstance(operator, InteractionOperator) or default_registry.describe(operator.name).deprecated:
        return
    try:
        fresh = default_registry.resolve(operator.name)(operator.parameters)
    except Exception:  # noqa: BLE001 - its parameters no longer make one: loading the file explains why
        return
    if type(fresh) is not type(operator):
        lost = f"it is a {type(operator).__name__}, not the registered {type(fresh).__name__}"
    else:
        held, new = vars(operator), vars(fresh)
        names = []
        for name in sorted(held):
            try:
                same = name in new and _same(held[name], new[name])
            except RecursionError:
                same = False
            if not same:
                names.append(name)
        if not names:
            return
        lost = f"its attributes {', '.join(names)} differ from those of a new one"
    warn_user(f"{path}: a model file keeps only the name and the parameters of the operator object "
              f"{operator.name!r}, but {lost}: the model of the file may run differently. Give the rule by name "
              "and parameters, {'name': ..., 'parameters': {...}}; an object that only ran in a model loses "
              "nothing")


def _registered_operator_to_dict(name, parameters, path: str) -> dict[str, Any]:
    from .plugins import describe_plugin

    try:
        info = describe_plugin(str(name))
    except UnknownPluginError as exc:
        raise TypeError(
            f"ModelSpec is not portable: operator {name!r} is not a registered plugin. "
            "Import and register it in a trusted Python launcher before saving."
        ) from exc
    return {
        "name": info.name,
        "parameters": _to_jsonable(dict(parameters or {}), f"{path}.parameters"),
    }


def _operator_from_dict(data: Mapping[str, Any]):
    operator_type = data.get("type")
    if operator_type == "reorientation":
        return ReorientationSpec(
            terms=tuple(_reorientation_term_from_dict(term) for term in data.get("terms", ())),
            sampler=data.get("sampler", "boltzmann"),
            parameters=_from_jsonable(data.get("parameters", {})),
        )
    return {
        "name": data["name"],
        "parameters": _from_jsonable(data.get("parameters", {})),
    }


def _reorientation_term_to_dict(term: ReorientationTermSpec, path: str) -> dict[str, Any]:
    return {
        "name": _to_jsonable(term.name, f"{path}.name"),
        "beta": _to_jsonable(term.beta, f"{path}.beta"),
        "parameters": _to_jsonable(dict(term.parameters), f"{path}.parameters"),
        "species": _to_jsonable(term.species, f"{path}.species"),
        "trait": _to_jsonable(term.trait, f"{path}.trait"),
        "sensed_species": np.asarray(term.sensed_species).tolist(),
    }


def _reorientation_term_from_dict(data: Mapping[str, Any]) -> ReorientationTermSpec:
    return ReorientationTermSpec(
        name=data["name"],
        beta=data.get("beta", 1.0),
        parameters=_from_jsonable(data.get("parameters", {})),
        species=data.get("species"),
        trait=data.get("trait"),
        sensed_species=_from_jsonable(data.get("sensed_species")),
    )


def _observer_to_dict(observer) -> dict[str, Any]:
    supported = {
        "NodeRecorder", "PopulationRecorder", "DensityRecorder",
        "ChannelDensityRecorder", "PerTypeRecorder", "OrderParameterRecorder",
        "FamilyPopulationRecorder", "CSVSnapshotObserver", "ScalarTimeSeriesRecorder", "FieldRecorder",
    }
    observer_type = observer.__class__.__name__
    if observer_type not in supported:
        raise TypeError(
            f"ModelSpec is not portable: {observer_type} is not a built-in observer. "
            "Custom observers must be attached by a trusted Python launcher."
        )
    data = {
        "type": observer_type,
        "schedule": _schedule_to_dict(getattr(observer, "schedule", None)),
    }
    if observer.__class__.__name__ == "DensityRecorder":
        dtype = getattr(observer, "dtype", None)
        data["dtype"] = None if dtype is None else np.dtype(dtype).name
    elif observer.__class__.__name__ == "CSVSnapshotObserver":
        data.update(
            {
                "kind": _to_jsonable(observer.kind, "CSVSnapshotObserver.kind"),
                "output_dir": observer.output_dir.as_posix(),  # the same folder on every system
                "filename": _to_jsonable(observer.filename, "CSVSnapshotObserver.filename"),
            }
        )
    elif observer.__class__.__name__ == "ScalarTimeSeriesRecorder":
        from .simulation import _total_population

        if set(observer.metrics) != {"population"} or observer.metrics["population"] is not _total_population:
            raise TypeError("ScalarTimeSeriesRecorder serialization only supports the default population metric; "
                            "attach recorders of your own metrics in Python, after loading the model")
        if observer.output_path is not None:
            data["output_path"] = observer.output_path.as_posix()
    elif observer_type == "FieldRecorder":
        data["fields"] = _to_jsonable(list(observer.fields), "FieldRecorder.fields")
    return data


def _observer_from_dict(data: Mapping[str, Any]):
    from .simulation import (
        CSVSnapshotObserver,
        ChannelDensityRecorder,
        DensityRecorder,
        FamilyPopulationRecorder,
        FieldRecorder,
        NodeRecorder,
        OrderParameterRecorder,
        PerTypeRecorder,
        PopulationRecorder,
        ScalarTimeSeriesRecorder,
    )

    observer_type = data["type"]
    schedule = _schedule_from_dict(data.get("schedule"))
    if observer_type == "NodeRecorder":
        return NodeRecorder(schedule=schedule)
    if observer_type == "PopulationRecorder":
        return PopulationRecorder(schedule=schedule)
    if observer_type == "DensityRecorder":
        dtype = data.get("dtype")
        return DensityRecorder(schedule=schedule, dtype=None if dtype is None else np.dtype(dtype).type)
    if observer_type == "ChannelDensityRecorder":
        return ChannelDensityRecorder(schedule=schedule)
    if observer_type == "PerTypeRecorder":
        return PerTypeRecorder(schedule=schedule)
    if observer_type == "OrderParameterRecorder":
        return OrderParameterRecorder(schedule=schedule)
    if observer_type == "FamilyPopulationRecorder":
        return FamilyPopulationRecorder(schedule=schedule)
    if observer_type == "CSVSnapshotObserver":
        return CSVSnapshotObserver(
            kind=data.get("kind", "density"),
            schedule=schedule,
            output_dir=data.get("output_dir"),
            filename=data.get("filename", "{kind}_{step:05d}.csv"),
        )
    if observer_type == "ScalarTimeSeriesRecorder":
        return ScalarTimeSeriesRecorder(schedule=schedule, output_path=data.get("output_path"))
    if observer_type == "FieldRecorder":
        return FieldRecorder(data["fields"], schedule=schedule)
    raise ValueError(f"Unknown observer type {observer_type!r}.")


def _schedule_to_dict(schedule) -> dict[str, Any] | None:
    if schedule is None:
        return None
    return {
        "every": schedule.every,
        "steps": None if schedule.steps is None else sorted(schedule.steps),
    }


def _schedule_from_dict(data):
    if data is None:
        return None
    from .simulation import Schedule

    return Schedule(every=data.get("every", 1), steps=data.get("steps"))


def _read_text_source(source: str | Path) -> str:
    path = _source_path(source)
    if path is None:
        return str(source)
    if not path.exists():
        raise FileNotFoundError(f"Could not find model spec file: {path}")
    return path.read_text(encoding="utf-8")


def _source_path(source: str | Path) -> Path | None:
    """The path that ``source`` gives, or None if it is JSON or YAML text.

    One line of text is a path if it has the suffix of a model file or names an existing file.
    """
    if isinstance(source, Path):
        return source
    text = str(source)
    if text.lstrip().startswith(("{", "[")) or "\n" in text or "\r" in text:
        return None
    path = Path(text)
    if path.suffix.lower() in MODEL_FILE_SUFFIXES:
        return path
    try:
        return path if path.exists() else None
    except (OSError, ValueError):  # no file name, e.g. longer than one can be
        return None


def _resolve_model_spec_format(path: Path, file_format: str | None) -> str:
    selected = _normalize_model_spec_format(file_format)
    if selected is not None:
        return selected
    suffix = path.suffix.lower()
    if suffix == ".json":
        return "json"
    if suffix in {".yaml", ".yml"}:
        return "yaml"
    raise ValueError("Use a .json, .yaml, or .yml file for model specs.")


def _normalize_model_spec_format(file_format: str | None) -> str | None:
    if file_format is None:
        return None
    selected = file_format.lower().lstrip(".")
    if selected == "yml":
        selected = "yaml"
    if selected not in {"json", "yaml"}:
        raise ValueError("file_format must be 'json' or 'yaml'.")
    return selected


def _operator_graph_info(operator) -> tuple[str, set[str]]:
    """The name of ``operator`` and the fields that it reads according to its parameters."""
    if isinstance(operator, ReorientationSpec):
        fields = (_named_fields(term.parameters, _registered_info(term.name)) | _block_fields(term.name, term.parameters)
                  for term in operator.terms)
        return "reorientation.boltzmann", set().union(*fields)
    if isinstance(operator, Mapping):
        name = str(operator.get("name", "<missing>"))
    else:
        name = str(getattr(operator, "name", "<missing>"))
    parameters = _operator_parameters(operator)
    if name == "pde":  # "field" is the one it writes
        named = (parameters.get("production"), parameters.get("advection"))
        return name, {field for field in named if isinstance(field, str)}
    return name, _named_fields(parameters, _registered_info(name)) | _block_fields(name, parameters)


def _block_fields(name, parameters) -> set[str]:
    """The fields that a rule or cue made of blocks uses."""
    if not str(name).startswith("blocks."):
        return set()
    from .blocks import fields_read

    return fields_read(parameters.get("program"))


def _registered_info(name):
    """The ``PluginInfo`` of ``name``, or None: the graph also shows a model that cannot be built."""
    from .plugins import describe_plugin

    try:
        return describe_plugin(str(name))
    except UnknownPluginError:
        return None


def _operator_parameters(operator) -> Mapping[str, Any]:
    parameters = operator.get("parameters") if isinstance(operator, Mapping) else getattr(operator, "parameters", {})
    return parameters if isinstance(parameters, Mapping) else {}


def _observer_output_name(observer) -> str:
    output_by_name = {
        "NodeRecorder": "nodes_t",
        "PopulationRecorder": "n_t",
        "DensityRecorder": "dens_t",
        "ChannelDensityRecorder": "channel_pop_t",
        "PerTypeRecorder": "velcells_t",
        "OrderParameterRecorder": "order_parameters",
        "FamilyPopulationRecorder": "fam_pop_t",
        "CSVSnapshotObserver": "csv_snapshots",
        "ScalarTimeSeriesRecorder": "scalar_time_series",
        "FieldRecorder": "fields",
    }
    return output_by_name.get(observer.__class__.__name__, observer.__class__.__name__)


@dataclass
class ModelContext:
    """Runtime context passed to plugins."""

    lgca: Any
    spec: ModelSpec
    fields: dict[str, Any]
    metadata: dict[str, Any]
    first_step: int = 1  # the first step that the operators compiled with this context run
    # in a trial step: the memo with the copies of the lattice and the observers, for operators that refer to them
    _copies: dict | None = field(default=None, repr=False, compare=False)


def _resolve_backend(name: str) -> str:
    """What the argument ``backend`` of a run stands for on this computer: ``"numpy"``, ``"fast"`` or ``"gpu"``.

    ``"numpy"`` runs the time steps with NumPy, ``"fast"`` with the compiled core (:mod:`lgca.fast`; an
    :class:`ImportError` says how to install it), ``"gpu"`` on the graphics card (:mod:`lgca.gpu`), and ``"auto"`` with the compiled core if it is installed, else
    with NumPy.
    """
    if name not in BACKENDS:
        raise ValueError(f"backend must be 'numpy', 'fast', 'gpu' or 'auto', got {name!r}")
    if name == "numpy":
        return name
    from .fast import available

    if name == "gpu" and sys.platform != "emscripten" and importlib.util.find_spec("wgpu") is None:
        raise ImportError("backend='gpu' needs the package wgpu: install it with pip install \"biolgca[gpu]\"")
    if available():
        return "gpu" if name == "gpu" else "fast"
    if name == "auto":
        return "numpy"
    raise ImportError(f"backend={name!r} needs the compiled core, the package biolgca-core: install it with "
                      "pip install \"biolgca[fast]\", or use backend='auto', which runs with NumPy where it is "
                      "missing")


def _checked_threads(threads: int | None) -> int | None:
    if threads is not None and (not _is_whole_number(threads) or threads < 1):
        raise ValueError(f"threads must be a positive integer or None, got {threads!r}")
    return threads if threads is None else int(threads)


class _InterruptLater:
    """While this lasts, Ctrl-C waits for the end; a second one does not."""

    def __enter__(self):
        self.waiting = []
        self.before = signal.getsignal(signal.SIGINT)
        # only the main thread gets signals, and None is a handler that Python did not set
        self.active = self.before is not None and threading.current_thread() is threading.main_thread()
        if self.active:
            signal.signal(signal.SIGINT, self._interrupted)
        return self

    def _interrupted(self, number, frame):
        if self.waiting:
            signal.signal(signal.SIGINT, self.before)
            self.active = False
            self._pass_on(number, frame)
        else:
            self.waiting.append((number, frame))

    def __exit__(self, *failure):
        if self.active:
            signal.signal(signal.SIGINT, self.before)
            if self.waiting:
                self._pass_on(*self.waiting[0])

    def _pass_on(self, number, frame):
        if callable(self.before):
            self.before(number, frame)
        else:  # the system's own handling, or none
            signal.raise_signal(number)


@dataclass
class CompiledModel:
    """Built LGCA model plus compiled interaction pipeline.

    ``spec`` is the model's own copy of the specification it runs (see
    :func:`build_model`), and ``pipeline.operators`` are the operators that
    run, also the model's own copies of operator objects in the spec.
    :meth:`reconfigure` changes the dynamics of the running model;
    :attr:`initial_spec` is then the spec it was built from.
    """

    lgca: Any
    spec: ModelSpec
    context: ModelContext
    pipeline: Any
    metadata: dict[str, Any]
    _step: int = 0
    rollback: bool = True
    _failed: str | None = field(default=None, repr=False)
    _transaction: Any = field(default=None, repr=False, compare=False)
    _initial_spec: ModelSpec | None = field(default=None, repr=False, compare=False)
    backend: Any = field(default=None, repr=False, compare=False)  # lgca.fast.FastBackend, or None for NumPy
    _at_once: int = field(default=1, repr=False, compare=False)  # steps of the compiled core that take about 0.1 s

    def use_backend(self, name: str, threads: int | None = None) -> None:
        """Run the next steps with NumPy (``"numpy"``), with the compiled core (``"fast"``, see :mod:`lgca.fast`), on the
        graphics card (``"gpu"``, see :mod:`lgca.gpu`), or with the compiled core if it is installed (``"auto"``).

        The compiled core draws other random numbers than NumPy: the same seed then gives another run of the
        same model, with the same statistics. Rules that it cannot run, and models it does not support, run
        with NumPy; ``model.backend.report()`` names them after the first step. A model that the graphics card cannot run
        goes to the compiled core as a whole; ``model.backend.refusal`` then says why.

        ``threads`` is the number of processor cores that may share a step in the compiled core. The result does not
        depend on it. Default: all cores, up to 8, or the environment variable ``OMP_NUM_THREADS``; one in a process
        that Python started for parallel work. Lattices with fewer than 4096 nodes per thread use fewer.

        ``metadata["provenance"]["backend"]`` says what runs the model. A change after the first step is also
        recorded in ``metadata["reconfigurations"]``, under ``"backend"``.
        """
        name = _resolve_backend(name)
        threads = _checked_threads(threads)
        old = "numpy" if self.backend is None else self.backend.name
        if name == old:
            if self.backend is not None:
                self.backend.threads = threads
            return
        if self.backend is not None:
            self.backend.release()
            self.backend = None
        if name == "fast":
            from .fast import FastBackend

            self.backend = FastBackend(threads)
        elif name == "gpu":
            from .gpu import GpuBackend

            self.backend = GpuBackend(threads)
        self._record_backend()
        if self._step:
            self.metadata["reconfigurations"] = [*self.metadata.get("reconfigurations", []), {
                "from_step": self._step + 1, "changes": {"backend": {"old": old, "new": name}}}]

    def _record_backend(self) -> None:
        """Note in the metadata what runs the steps, and which rules the compiled core runs."""
        from .provenance import backend_record

        self.metadata.setdefault("provenance", {})["backend"] = backend_record(self.backend)

    def __getstate__(self):  # of a copy: with the cells that the compiled core still has for itself
        if self.backend is not None:
            self.backend.export()
        return self.__dict__

    @property
    def initial_spec(self) -> ModelSpec:
        """The spec the model was built from; :attr:`spec` until :meth:`reconfigure` changes it."""
        return self.spec if self._initial_spec is None else self._initial_spec

    def reconfigure(self, changes: Mapping[str, Any]) -> None:
        """Change the dynamics of the running model from its next step on, e.g. a rate.

        The cells and fields stay as they are; the operators are compiled
        anew from the changed spec, as :func:`build_model` does (a steady
        field is solved again). The change is tried first: the new pipeline
        runs one step on a copy of the model, or of a part of a large one
        (more than 250,000 nodes). If that fails, the error is
        raised and the model is unchanged.

        Some stacks have parameters that give the first cells a trait, e.g.
        ``r_b`` of ``evo_steric``. The living cells keep their traits, so a
        new value has no effect on them, and a warning says so; set their
        trait with ``model.lgca.props["r_b"][:] = value``.

        Parameters
        ----------
        changes : mapping
            Path -> new value, as for :func:`lgca.study.vary`, e.g.
            ``{"birth_rate": 0.3}`` or
            ``{"dynamics.operators[0].parameters.birth_rate": 0.3}``. Only
            the dynamics can change; space, state and time are set when the
            model is built.

        Notes
        -----
        ``metadata["reconfigurations"]`` records every change, as
        ``{"from_step": n, "changes": {path: {"old": ..., "new": ...}}}``,
        and the metadata describe the new operators; results of earlier runs
        keep theirs. Building :attr:`initial_spec`, running ``n - 1`` steps
        and reconfiguring with the new values repeats the run.

        Examples
        --------
        >>> model = build_model(spec)                                  # doctest: +SKIP
        >>> first = model.run(showprogress=False)                      # doctest: +SKIP
        >>> model.reconfigure({"birth_rate": 0.3})                     # doctest: +SKIP
        >>> second = model.run(showprogress=False)                     # doctest: +SKIP
        """
        from .study import _get, _tokens, resolve_path, vary

        if not isinstance(changes, Mapping) or not changes:
            raise ValueError("changes must map paths to new values, e.g. {'birth_rate': 0.3}")
        paths = {resolve_path(self.spec, path): value for path, value in changes.items()}
        for path in paths:
            if not path.startswith("dynamics."):
                raise ValueError(f"{path!r} is not part of the dynamics: space, state and time are set when "
                                 "the model is built; build a new model, e.g. from "
                                 "vary(model.initial_spec, changes)")
        if self.backend is not None and math.prod(self.lgca.dims) <= LARGE:  # the change is tried on the present cells
            self.backend.export()
        paths = {path: deepcopy(value) for path, value in paths.items()}  # the model's own, like its spec
        old = {path: deepcopy(_get(self.spec, _tokens(path))) for path in paths}
        spec = _normalize_and_validate_spec(vary(self.spec, paths))
        trial = _try_step(self, spec)
        if self.backend is not None and (trial is None or any(map(_has_fields, (self.pipeline, trial)))):
            self.backend.export()  # the operators of fields read them when they are made
        if trial is not None:
            _warn_kept_traits(self.pipeline, trial)
        metadata = deepcopy(self.metadata)
        metadata["reconfigurations"] = [*metadata.get("reconfigurations", []), {
            "from_step": self._step + 1,
            "changes": {path: {"old": old[path], "new": deepcopy(value)} for path, value in paths.items()}}]
        # earlier results keep their context
        context = replace(self.context, spec=spec, metadata=metadata, first_step=self._step + 1)
        pipeline = _compile_running(context, self._step)
        _pipeline_metadata(metadata, spec, pipeline, self.lgca)
        if self._initial_spec is None:
            self._initial_spec = self.spec
        self.context, self.pipeline, self.spec, self.metadata = context, pipeline, spec, metadata
        self.lgca.enable_propagation = spec.dynamics.propagation not in (False, None, "none", "disabled")

    def step(self, *, export: bool = True, **timing):
        """Advance the compiled dynamics once, retaining RNG and model time.

        With ``export=False``, a model that runs with the compiled core (:meth:`use_backend`) leaves ``lgca`` as it
        was until ``model.backend.export()``: faster, where only some steps are looked at. :meth:`advance` runs
        several steps at once. ``timing`` (the times of the operators) is measured only by NumPy.

        A step is applied as a whole or not at all: if it raises (also when
        interrupted), the model is put back in the state before the step,
        with the same random numbers to come, and the exception says so in
        a note. The model can then step again, e.g. after a parameter was
        corrected. For this the model keeps a checkpoint, one copy of its
        ``nodes`` and fields; ``model.rollback = False`` saves the memory.
        A step that fails then may have been applied in part, and the model
        refuses further steps until it is rebuilt, e.g. with
        ``build_model(model.spec)``.

        Not rolled back: what operators keep themselves, e.g. the statistics
        and multigrid hierarchies of field solvers, and writes through
        ``TraitArray.values``.
        """
        self._refuse_after_failure()
        if self.backend is not None and not self.backend.unsupported:
            self._in_core(1, export)
        else:
            self._numpy_step(**timing)

    def advance(self, steps: int) -> None:
        """Run ``steps`` time steps; ``lgca`` then holds the state after the last one.

        The same as calling :meth:`step` as often, and faster with the compiled core (:meth:`use_backend`), which
        hands its cells over only once. If a step fails or is interrupted, the model is in the state before it,
        and the steps before it count.

        Examples
        --------
        >>> model = build_model(spec, backend="auto")                  # doctest: +SKIP
        >>> model.advance(100)                                         # doctest: +SKIP
        >>> model.lgca.cell_density                                    # doctest: +SKIP
        """
        if not _is_whole_number(steps) or steps < 0:
            raise ValueError(f"steps must be a non-negative integer, got {steps!r}")
        end = self._step + int(steps)
        try:
            while self._step < end:
                if self.backend is not None and not self.backend.unsupported:
                    self._advance_a_while(end - self._step)
                else:
                    self.step()
        finally:
            if self.backend is not None:
                self.backend.export()

    def _advance_a_while(self, most: int) -> None:
        """At most ``most`` steps in the compiled core, as many as take about 0.1 s; ``lgca`` stays behind."""
        self._refuse_after_failure()
        count, start = min(most, self._at_once), time.perf_counter()
        self._in_core(count, False)
        elapsed = max(time.perf_counter() - start, 1e-6)
        if count == self._at_once or elapsed > _AT_ONCE_SECONDS:
            self._at_once = max(1, min(int(count * _AT_ONCE_SECONDS / elapsed), 8 * count))

    def _in_core(self, steps, export):
        """Steps with the compiled core. An interrupt waits until they are done: raised in between, it would leave
        the core ahead of the number of steps."""
        try:
            with _InterruptLater():
                self.backend.advance(self, steps, sync=export)
        except BaseException as exc:
            if type(exc).__module__ == "pyo3_runtime":  # the core itself broke off, somewhere in a step
                self._failed = f"{type(exc).__name__}: {exc}"
            raise

    def _refuse_after_failure(self):
        if self._failed is not None:
            raise RuntimeError(f"step {self._step + 1} of this model failed ({self._failed}) and may have "
                               "been applied in part; rebuild the model to go on, e.g. with "
                               "build_model(model.spec) (Reset in lgca.explore)")

    def _numpy_step(self, **timing):
        before = self._step
        transaction = self._begin() if self.rollback else None
        try:
            self.pipeline.execute_step(self.context, before + 1, **timing)
            self._step = before + 1
        except BaseException as exc:
            self._step = before
            self._undo(exc, transaction)
            raise
        if transaction is not None:  # an interrupt from here on finds the step applied and counted
            transaction.commit()

    def _begin(self):
        from .transaction import StepTransaction

        transaction = self._transaction
        if transaction is None or transaction.lgca is not self.lgca:
            transaction = self._transaction = StepTransaction(self.lgca, fields=self.context.fields)
        transaction.begin()
        return transaction

    def _undo(self, exc, transaction):
        """Roll the failed step back, or refuse further steps if it cannot be."""
        if transaction is None or not transaction.undo(exc, f"step {self._step + 1}"):
            self._failed = f"{type(exc).__name__}: {exc}"

    def run(self, showprogress: bool = True, *, max_recording_bytes=DEFAULT_RECORDING_LIMIT_BYTES):
        """Run with an explicit fixed-buffer recording budget (None disables it)."""
        return _run_compiled_model(self, showprogress=showprogress,
                                   max_recording_bytes=max_recording_bytes)


@dataclass
class ModelRunResult:
    """Result returned by :func:`run_model`.

    Attributes
    ----------
    lgca : LGCA object
        The model in its final state.
    spec : ModelSpec
        The specification that ran, with the seed that was used: the model's
        own copy (see :func:`build_model`), whose operator objects are
        templates that did not run.
    context : ModelContext
        The lattice, specification, fields and metadata the operators saw.
    pipeline : CompiledPipeline
        The operators that ran, ``pipeline.operators[i]``: for an operator
        object in the spec, the model's own copy, which holds what the
        operator stored while it ran.
    data : RunData
        The recorded data by name, e.g. ``result.data["density"]``, with
        ``result.data.steps("density")`` (see :class:`~lgca.simulation.RunData`).
    metadata : dict
        Versions, seed, schedule, timings and output paths of the run.
    """

    lgca: Any
    spec: ModelSpec
    context: ModelContext
    pipeline: Any
    metadata: dict[str, Any]
    data: Any = field(default_factory=lambda: RunData())

    def __repr__(self) -> str:
        # not the dataclass repr, which shows the initial state and the metadata twice (in the context)
        title = self.spec.description.title if self.spec.description is not None else None
        return (f"<ModelRunResult{f' {title!r}' if title else ''}: {self.metadata.get('steps')} steps, "
                f"seed {self.spec.time.seed}, {self.lgca!r}, {self.data!r}>")


def build_model(
    spec: ModelSpec,
    *,
    resource_base: str | Path | None = None,
    trusted_paths: bool = False,
    backend: str = "numpy",
    threads: int | None = None,
) -> CompiledModel:
    """Build an LGCA instance and compile its interaction pipeline.

    The model is built from its own copy of ``spec``, which it keeps as
    ``model.spec``: later changes to the dicts, lists and arrays of ``spec``
    (operator parameters, initial nodes, traits, the operator list) reach
    neither the model nor ``model.spec``, and the model does not change
    ``model.spec`` as it runs. This copy stays in memory as long as the model:
    initial nodes, traits and fields given as arrays are held twice, by
    ``model.spec`` and by the lattice.

    Operator objects in ``spec.dynamics.operators`` are templates: the model
    runs its own copy of each, ``model.pipeline.operators[i]``, so several
    models built from one spec do not affect each other. Everything an operator
    object holds is copied with it, e.g. a list it records into or the object
    of a bound method; operator objects that refer to each other refer to each
    other's copies. Not copied are the observers in ``spec.analysis``, which
    record the run for the caller (an operator may refer to them), and rules
    and functions.

    Without ``spec.time.seed``, a seed is drawn from the operating system's
    entropy and stored in the returned model's ``spec`` and ``metadata``, so the
    run can be repeated.

    Files that the model reads, e.g. the state of a ``from_npz`` initializer,
    are found as :func:`numpy.load` finds them: relative to the working
    directory, or absolute. For a model file, pass its directory as
    ``resource_base``, as the ``biolgca`` command does: relative paths are then
    found from there and must stay inside it, so that a model file from
    someone else reads no other files, unless ``trusted_paths=True``.

    ``backend`` selects what runs the time steps: ``"numpy"``; ``"fast"``, the compiled core, which is faster and
    draws other random numbers; ``"gpu"``, the graphics card, for large lattices; or ``"auto"``, the compiled core if it is installed, else NumPy (see
    :meth:`CompiledModel.use_backend`). It is not part of ``spec``: a model file describes the model, and
    ``metadata["provenance"]["backend"]`` records what ran it. ``threads`` is the number of processor cores that may
    share a step in the compiled core, by default all, up to 8; the result does not depend on it.
    """

    threads = _checked_threads(threads)
    backend = _resolve_backend(backend)  # a wrong name or a missing core shows before the model is built
    model = _build_owned_model(_owned_spec(_normalize_and_validate_spec(spec)), resource_base=resource_base,
                               trusted_paths=trusted_paths)
    model.use_backend(backend, threads)
    return model


def _build_owned_model(spec: ModelSpec, *, resource_base=None, trusted_paths=False) -> CompiledModel:
    """:func:`build_model` from a normalized spec that the model may keep as it is, e.g. one that
    :func:`_owned_spec` made (the Explorer's own spec): it is not copied again."""
    seed_drawn = spec.time.seed is None
    if seed_drawn:
        spec = replace(spec, time=replace(spec.time, seed=_draw_seed()))
    from .provenance import backend_record, environment

    lgca = _build_lgca(spec)
    inputs = {}  # file as given -> hash of what was read
    if spec.state.initializer is not None:
        from .initializers import apply_initializer

        inputs = apply_initializer(
            lgca,
            spec.state.initializer,
            resource_base=resource_base,
            trusted_paths=trusted_paths,
        )
    _validate_field_names(lgca, spec.state.fields)
    metadata = _metadata_from_spec(spec, lgca=lgca)
    metadata["seed_drawn"] = seed_drawn
    metadata["provenance"] = {**environment(), "backend": backend_record(None), "inputs": inputs}
    context = ModelContext(
        lgca=lgca,
        spec=spec,
        fields=dict(spec.state.fields),
        metadata=metadata,
    )
    _attach_fields(lgca, context.fields)
    traits = _attach_traits(lgca, spec.state.traits)
    pipeline = compile_pipeline(spec.dynamics, context)
    _attach_fields(lgca, context.fields)
    _attach_field_operators(lgca, pipeline)
    for name, values in traits.items():
        if lgca.props.get(name) is not values:
            warn_user(f"an interaction set the cell trait {name!r} when the model was built, so the "
                      f"values from state.traits are not used; set it in one place only")
    _pipeline_metadata(metadata, spec, pipeline, lgca)
    compiled = CompiledModel(
        lgca=lgca,
        spec=spec,
        context=context,
        pipeline=pipeline,
        metadata=metadata,
    )
    lgca._compiled_model = compiled
    lgca.enable_propagation = spec.dynamics.propagation not in (False, None, "none", "disabled")
    return compiled


def _pipeline_metadata(metadata, spec, pipeline, lgca) -> None:
    """Describe the operators of ``pipeline`` in ``metadata`` (at build, and when the model is reconfigured)."""
    metadata["operator_names"] = pipeline.operator_names
    metadata["reorientation_term_names"] = pipeline.reorientation_term_names
    metadata["observer_names"] = _observer_names(spec.analysis)
    metadata["schedule"] = pipeline.describe_schedule()
    metadata["propagation"] = spec.dynamics.propagation
    metadata["field_updates"] = spec.dynamics.field_updates
    metadata["channel_capacity"] = lgca.K
    growth_capacities = [
        {"operator_index": index, "name": operator.name, "capacity": operator.capacity}
        for index, operator in enumerate(pipeline.operators)
        if operator.name == "birth_death"
    ]
    metadata["growth_capacities"] = growth_capacities
    metadata["capacity"] = _metadata_from_spec(spec, lgca)["capacity"]
    if len(growth_capacities) == 1:
        metadata["capacity"] = growth_capacities[0]["capacity"]
    from .provenance import pipeline_record

    # the operators with their parameters, defaults included, and the source hashes of their rules
    metadata.setdefault("provenance", {}).update(pipeline_record(pipeline))


def _compile_running(context, step):
    """The pipeline of ``context.spec`` for a lattice that has run ``step`` steps; a steady field is solved again."""
    pipeline = compile_pipeline(context.spec.dynamics, context)
    _attach_field_operators(context.lgca, pipeline, step)
    return pipeline


def _attach_field_operators(lgca, pipeline, step=0):
    """Let the field operators (``pde``) own their fields: their boundary conditions fill the ghost nodes,
    also where rules write the fields; a field without one takes the lattice's."""
    from .pipeline import _attach_fields

    owned = getattr(lgca, "_field_sides", {})
    lgca._field_sides = {}
    _attach_fields(pipeline.operators, lgca, pipeline.field_updates, step)
    for name in set(owned) - set(lgca._field_sides):  # no longer owned: padded by the lattice
        values = np.asarray(getattr(lgca, name))
        interior = values[lgca.nonborder] if values.shape[:len(lgca.dims)] != tuple(lgca.dims) else values
        setattr(lgca, name, _pad_field(lgca, name, interior))


class UncheckedChangeWarning(UserWarning):
    """:meth:`CompiledModel.reconfigure` applied a change without trying it on a copy of the model first.

    The model could not be copied (e.g. an operator holds a lock), so an error in the new parameters
    shows only at the next step, which is then rolled back.
    """


def _try_step(compiled, spec):
    """Run one step of a copy of the model with ``spec``, so that errors show before a change is made.

    Some values are checked only when the model steps, e.g. a rate that must be a probability.
    Of a large lattice, the copy is a piece, unless the rules have parameters with one value per node.
    Returns the pipeline of the trial, or None if the model could not be copied.
    """
    from .pipeline import _copy_failure

    if (small := _small_enough(compiled.lgca, spec.dynamics.operators)) is not compiled.lgca:
        context = ModelContext(lgca=small, spec=spec, fields={name: getattr(small, name) for name in compiled.context.fields},
                               metadata=deepcopy(compiled.metadata), first_step=compiled._step + 1, _copies={id(compiled): None})
        pipeline = _compile_running(context, compiled._step)
        pipeline.execute_step(context, context.first_step)
        return pipeline

    # the copy leaves out the running model, whose solvers may not be copied; the list of all nodes never changes,
    # and copying its thousands of tuples takes longer than a step
    lasting = [vars(compiled.lgca)[name] for name in ("coord_pairs", "nonborder") if name in vars(compiled.lgca)]
    copies = {id(compiled): None, **{id(value): value for value in lasting}}
    try:
        lattice = deepcopy(compiled.lgca, copies)
        metadata = deepcopy(compiled.metadata)
        if spec.analysis is not None and any(isinstance(operator, InteractionOperator)
                                             for operator in spec.dynamics.operators):
            # operator objects may refer to observers of the spec: the trial must not write into those
            deepcopy(spec.analysis.observers, copies)
    except Exception as exc:  # noqa: BLE001 - whatever the user's objects raise when they are copied
        warn_user(f"the change could not be tried on a copy of the model ({_copy_failure(exc)}); it is applied "
                  "unchecked", UncheckedChangeWarning)
        return None
    context = ModelContext(lgca=lattice, spec=spec, fields=dict(compiled.context.fields), metadata=metadata,
                           first_step=compiled._step + 1, _copies=copies)
    pipeline = _compile_running(context, compiled._step)
    pipeline.execute_step(context, context.first_step)
    return pipeline


def _small_enough(lgca, parameters):
    """The lattice, or a piece of a large one with its cells and fields; ``parameters`` may hold arrays for its nodes."""
    if math.prod(lgca.dims) <= LARGE or _mentions(parameters, lgca):
        return lgca
    try:
        small = piece(lgca)
        small.rng = deepcopy(lgca.rng)
        return small
    except Exception:  # noqa: BLE001 - lattices of others, whose methods may expect anything
        return lgca


def _mentions(value, lgca) -> bool:
    """Whether some parameters hold an array as large as a side of the lattice, or objects that nobody can look into."""
    if isinstance(value, np.ndarray):
        return bool(set(value.shape) & set(lgca.dims))
    if isinstance(value, Mapping):
        return any(_mentions(own, lgca) for own in value.values())
    if is_dataclass(value) and not isinstance(value, type):
        return any(_mentions(getattr(value, item.name), lgca) for item in dataclass_fields(value))
    if isinstance(value, (list, tuple)):
        return len(value) in lgca.dims or any(_mentions(own, lgca) for own in value)
    return not (value is None or isinstance(value, (bool, int, float, str, np.generic)))


def _has_fields(pipeline) -> bool:
    return any(operator.operator_kind == "field" or _has_fields(operator) for operator in getattr(pipeline, "operators", ()))


def _initial_traits(pipeline) -> dict[str, list]:
    """Trait -> the values that parameters of the stacks of ``pipeline`` give the first cells."""
    traits = {}
    for operator in pipeline.operators:
        if isinstance(operator, StackOperator):
            for name, value in operator.initial_traits().items():
                traits.setdefault(name, []).append(value)
    return traits


def _warn_kept_traits(old, new) -> None:
    """Warn if ``new`` changes a parameter that gives cells their initial trait: the living cells keep theirs."""
    before = _initial_traits(old)
    for name, values in _initial_traits(new).items():
        if name in before and not (len(values) == len(before[name])
                                   and all(map(np.array_equal, values, before[name]))):
            warn_user(f"the changed parameter gives cells their initial trait {name!r}; the living cells keep "
                      f"their values, and only what the rule computes from the parameter itself follows it (e.g. "
                      f"a default death rate). To change the living cells, set lgca.props[{name!r}][:] = value; "
                      "for a run with the new initial value, build a new model")


def _draw_seed() -> int:
    """Draw a fresh seed for a run whose specification sets none."""
    return int(np.random.SeedSequence().generate_state(1, np.uint32)[0])


def run_model(
    spec: ModelSpec,
    showprogress: bool = True,
    *,
    resource_base: str | Path | None = None,
    trusted_paths: bool = False,
    backend: str = "numpy",
    threads: int | None = None,
) -> ModelRunResult:
    """Build and run a declarative LGCA model.

    The model runs its own copy of ``spec`` (see :func:`build_model`, also for the arguments); the
    result's ``spec`` and ``pipeline`` are that copy and the operators that ran. ``backend="fast"`` or ``"auto"``
    runs the time steps with the compiled core, on ``threads`` processor cores (default: all, up to 8);
    ``result.metadata["provenance"]["backend"]`` says which rules it ran.
    """

    compiled = build_model(
        spec, resource_base=resource_base, trusted_paths=trusted_paths, backend=backend, threads=threads
    )
    return compiled.run(showprogress=showprogress)


def _validate_description(description: Description) -> None:
    for name in ("title", "details"):
        value = getattr(description, name)
        if not isinstance(value, str):
            raise TypeError(f"model.description.{name} must be a string, got {value!r}")
    tags = description.tags
    if (isinstance(tags, (str, bytes)) or not isinstance(tags, Collection)
            or not all(isinstance(tag, str) for tag in tags)):
        raise TypeError(f"model.description.tags must be a sequence of strings, such as ('growth',), got {tags!r}")


def _validate_spec(spec: ModelSpec) -> None:
    _validate_description(spec.description)
    _validate_non_negative_integer("model.time.steps", spec.time.steps)
    _validate_seed(spec.time.seed)
    _validate_non_negative_integer("model.time.timing_trace", spec.time.timing_trace)
    initial_states = [
        spec.state.nodes is not None,
        spec.state.density is not None,
        spec.state.initializer is not None,
    ]
    if sum(initial_states) > 1:
        raise ValueError(
            "model.state.nodes, model.state.density, and model.state.initializer "
            "are mutually exclusive"
        )
    _validate_non_negative_integer("model.state.restchannels", spec.state.restchannels)
    _validate_positive_integer("model.state.n_species", spec.state.n_species)
    if spec.state.capacity is not None:
        _validate_positive_integer("model.state.capacity", spec.state.capacity)
    if not isinstance(spec.state.volume_exclusion, bool):
        raise ValueError("model.state.volume_exclusion must be a boolean")
    if not isinstance(spec.state.identity_based, bool):
        raise ValueError("model.state.identity_based must be a boolean")
    if spec.space.boundary == "inflow" and spec.state.identity_based:
        raise NotImplementedError(
            "model.space.boundary 'inflow' is not implemented for identity-based models: the cells that enter "
            "would need labels, traits and families of their own; use 'periodic', 'reflecting' or 'absorbing', "
            "or a model without identities")
    if spec.state.density is not None:
        density = np.asarray(spec.state.density)
        if (
            isinstance(spec.state.density, bool)
            or density.ndim != 0
            or density.dtype.kind not in "iuf"
            or not np.isfinite(float(density))
            or float(density) < 0
        ):
            raise ValueError("model.state.density must be a finite non-negative scalar, "
                             f"got {spec.state.density!r}")
    if not isinstance(spec.state.parameters, Mapping):
        raise ValueError("model.state.parameters must be a mapping")
    if not isinstance(spec.state.fields, Mapping):
        raise ValueError("model.state.fields must be a mapping")
    if not isinstance(spec.state.traits, Mapping):
        raise ValueError("model.state.traits must be a mapping")
    if spec.state.traits and not spec.state.identity_based:
        raise ValueError("model.state.traits needs an identity-based model (state.identity_based=True); "
                         "cells without identities have no individual traits")
    for name in spec.state.traits:
        if not isinstance(name, str) or not name:
            raise ValueError("model.state.traits keys must be non-empty strings")


_GEOMETRY_ALIASES = {
    "1d": "lin", "lin": "lin", "linear": "lin",
    "square": "square", "sq": "square", "rect": "square", "rectangular": "square",
    "hex": "hex", "hx": "hex", "hexagonal": "hex",
    "cubic": "cubic", "cb": "cubic",
    "moore": "moore", "moore3d": "moore",
}
_BOUNDARY_ALIASES = {
    "absorbing": "absorbing", "absorb": "absorbing", "abs": "absorbing",
    "abc": "absorbing", "fixed": "absorbing",
    "reflecting": "reflecting", "reflect": "reflecting", "refl": "reflecting",
    "rbc": "reflecting", "no_flux": "reflecting", "noflux": "reflecting",
    "periodic": "periodic", "pbc": "periodic", "inflow": "inflow",
}
_RESERVED_STATE_PARAMETERS = {
    "bc", "density", "dims", "geometry", "ib", "identity_based", "interaction",
    "n_species", "nodes", "propagation", "restchannels", "seed", "ve",
    "volume_exclusion",
}


def _validate_sections(spec: ModelSpec) -> None:
    """Every section of a model specification is an object of its class; say how to write the ones that are not."""
    sections = {"description": (Description, "Description(title=...)"),
                "space": (SpaceSpec, "SpaceSpec(geometry=..., dims=...)"),
                "state": (StateSpec, "StateSpec(density=...)"),
                "time": (TimeSpec, "TimeSpec(steps=...)"),
                "dynamics": (InteractionPipelineSpec, "InteractionPipelineSpec(operators=[...])"),
                "analysis": (AnalysisSpec, "AnalysisSpec(observers=[...])")}
    for name, (kind, example) in sections.items():
        value = getattr(spec, name)
        if isinstance(value, kind) or (name == "analysis" and value is None):
            continue
        how = f"write {name}={example}"
        if isinstance(value, Mapping):
            how += ", or read the whole specification from a mapping with model_spec_from_dict"
        got = "None" if value is None else f"{_article(type(value).__name__)} {type(value).__name__}"
        raise TypeError(f"model.{name} must be {_article(kind.__name__)} {kind.__name__}, got {got}; {how}")
    observers = () if spec.analysis is None else spec.analysis.observers
    if isinstance(observers, (str, bytes, Mapping)) or not isinstance(observers, Sequence):
        raise TypeError("model.analysis.observers must be a sequence of observers, such as "
                        f"[DensityRecorder()], got {observers!r}")
    from .simulation import check_observer_objects

    check_observer_objects(observers, "model.analysis.observers")


def _article(word: str) -> str:
    return "an" if word[:1].lower() in "aeiou" else "a"


def _normalize_and_validate_spec(spec: ModelSpec) -> ModelSpec:
    if not isinstance(spec, ModelSpec):
        raise TypeError("spec must be a ModelSpec")
    _validate_sections(spec)
    geometry = spec.space.geometry
    if not isinstance(geometry, str) or geometry.lower() not in _GEOMETRY_ALIASES:
        raise ValueError("model.space.geometry must name a supported geometry")
    boundary = spec.space.boundary
    if not isinstance(boundary, str) or boundary.lower() not in _BOUNDARY_ALIASES:
        raise ValueError("model.space.boundary must name a supported boundary condition")
    _validate_dims(spec.space.dims)
    dimension = {"lin": 1, "square": 2, "hex": 2, "cubic": 3, "moore": 3}[_GEOMETRY_ALIASES[geometry.lower()]]
    dims = spec.space.dims
    if dims is not None and np.asarray(dims).ndim != 0 and len(tuple(dims)) != dimension:
        raise ValueError(f"model.space.dims must contain {dimension} dimensions for {geometry}")
    if dims is not None:  # Python integers, also from NumPy integers and whole floats
        sizes = normalize_dims(dims, dimension)
        dims = sizes if np.asarray(dims).ndim else sizes[0]

    parameters = dict(spec.state.parameters)
    for name in sorted(set(parameters) & _RESERVED_STATE_PARAMETERS):
        raise ValueError(
            f"model.state.parameters.{name} is reserved by the canonical model configuration"
        )
    capacity = spec.state.capacity
    if "capacity" in parameters:
        legacy_capacity = parameters.pop("capacity")
        if capacity is not None and legacy_capacity != capacity:
            raise ValueError(
                "model.state.parameters.capacity conflicts with model.state.capacity"
            )
        capacity = legacy_capacity if capacity is None else capacity
        warn_user("model.state.parameters.capacity is deprecated; use model.state.capacity", DeprecationWarning)

    normalized = replace(
        spec,
        space=replace(
            spec.space,
            geometry=_GEOMETRY_ALIASES[geometry.lower()],
            dims=dims,
            boundary=_BOUNDARY_ALIASES[boundary.lower()],
        ),
        state=replace(spec.state, parameters=parameters, capacity=capacity),
    )
    _validate_spec(normalized)
    return normalized


def _owned_spec(spec: ModelSpec) -> ModelSpec:
    """A copy of ``spec`` that belongs to the model built from it.

    Later changes the caller makes to the dicts, lists and arrays of ``spec`` reach neither the model
    nor ``model.spec``. Operator objects are copied as templates (the pipeline copies them again for
    the model to run); observers stay the caller's objects, which record the run for the caller. The
    spec is copied as a whole, so objects it holds twice (e.g. an operator object that refers to another
    one of the list) are one object in the copy too.
    """
    from .pipeline import _copy_templates

    shared = _shared_objects(spec)
    memo = dict(shared)
    nodes = spec.state.nodes
    if isinstance(nodes, np.ndarray) and nodes.dtype == object:  # lists of labels
        copied = _copied_object_array(nodes)
        if copied is not None:
            memo[id(nodes)] = copied
    try:
        return _copy_templates(spec, memo)
    except Exception as exc:  # noqa: BLE001 - any failure of the copy, e.g. a lock or a generator: named
        raise _copy_error(spec, "model", shared, exc) from None


def _shared_objects(spec: ModelSpec) -> dict[int, Any]:
    """The objects of ``spec`` that its copies share (a ``deepcopy`` memo): the observers."""
    observers = () if spec.analysis is None else spec.analysis.observers
    return {id(observer): observer for observer in observers}


_COPY_LISTS = np.frompyfunc(list.copy, 1, 1)


def _copied_object_array(values: np.ndarray):
    """A copy of an object array of lists of labels with lists of its own, 3 times faster than pickling and
    unpickling it; None if the array holds anything but lists (``deepcopy`` then copies it).

    The labels are numbers, which need no copy: an identity-based lattice takes only lists of integers.
    """
    copied = np.empty(values.shape, dtype=object)
    try:
        _COPY_LISTS(values, out=copied)
    except TypeError:  # "descriptor 'copy' for 'list' objects doesn't apply to a 'tuple' object"
        return None
    return copied


def _copy_error(value, path: str, memo, exc: BaseException) -> ValueError:
    """The error for ``value`` that cannot be copied; it names the innermost part that cannot, e.g.
    ``model.state.parameters.lock``, or the operator object."""
    from .operator_base import InteractionOperator
    from .pipeline import _copy_failure, _template_copy

    where, part = _uncopyable_part(value, path, memo)
    if isinstance(part, InteractionOperator):
        try:
            _template_copy(part, dict(memo))
        except ValueError as error:
            return ValueError(f"{where} {error}")
    return ValueError(f"{where} cannot be copied ({_copy_failure(exc)}); every model keeps its own copy of its "
                      "specification. Give numbers, strings, lists, dicts and arrays, or objects that can be "
                      "copied")


def _uncopyable_part(value, path: str, memo) -> tuple[str, Any]:
    """The path and the innermost part of ``value`` that cannot be copied, e.g. ``model.state.parameters.lock``;
    an operator object counts as one part."""
    from .operator_base import InteractionOperator

    if isinstance(value, InteractionOperator):
        return path, value
    if is_dataclass(value) and not isinstance(value, type):
        parts = [(f"{path}.{item.name}", getattr(value, item.name)) for item in dataclass_fields(value)]
    elif isinstance(value, Mapping):
        parts = [(f"{path}.{key}", item) for key, item in value.items()]
    elif isinstance(value, (list, tuple)):
        parts = [(f"{path}[{index}]", item) for index, item in enumerate(value)]
    else:
        return path, value
    for part_path, part in parts:
        try:
            deepcopy(part, dict(memo))
        except Exception:  # noqa: BLE001 - any failure of the copy
            return _uncopyable_part(part, part_path, memo)
    return path, value


def _validate_dims(dims) -> None:
    if dims is None:
        return
    values = (dims,) if np.asarray(dims).ndim == 0 else tuple(dims)
    if not values:
        raise ValueError("model.space.dims must not be empty")
    for value in values:
        _validate_positive_integer("model.space.dims", value)


def _is_whole_number(value) -> bool:
    """Whether ``value`` is an integer of any numeric type (2, 2.0, ``np.int64(2)``), not a truth value or text."""
    if isinstance(value, (bool, np.bool_, str, bytes)):
        return False
    try:
        return int(value) == value
    except (TypeError, ValueError, OverflowError):  # None and other objects, nan, inf
        return False


def _validate_positive_integer(path, value) -> None:
    if not _is_whole_number(value) or value < 1:
        raise ValueError(f"{path} must be a positive integer, got {value!r}")


def _validate_non_negative_integer(path, value) -> None:
    if not _is_whole_number(value) or value < 0:
        raise ValueError(f"{path} must be a non-negative integer, got {value!r}")


def _validate_seed(seed) -> None:
    # NumPy takes only integers as seeds: 2.0 is rejected here, not when the run starts
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0):
        raise ValueError(f"model.time.seed must be a non-negative integer or null, got {seed!r}")


def _validate_field_names(lgca, fields: Mapping[str, Any]) -> None:
    for name in fields:
        if not isinstance(name, str) or not name:
            raise ValueError("model.state.fields keys must be non-empty strings")
        if hasattr(lgca, name):
            raise ValueError(
                f"model.state.fields.{name} collides with simulator state or methods"
            )


def _build_lgca(spec: ModelSpec):
    kwargs = {
        "bc": spec.space.boundary,
        "restchannels": spec.state.restchannels,
        "interaction": "only_propagation",
    }
    if spec.space.dims is not None:
        kwargs["dims"] = spec.space.dims
    if spec.time.seed is not None:
        kwargs["seed"] = spec.time.seed
    if spec.state.nodes is not None:
        try:
            nodes = np.asarray(spec.state.nodes)
        except (TypeError, ValueError) as exc:
            raise ValueError("model.state.nodes must be a rectangular state array") from exc
        if nodes.dtype == object:  # lists of labels: the lattice's own, so that editing them leaves model.spec
            copied = _copied_object_array(nodes)
            nodes = nodes if copied is None else copied
        kwargs["nodes"] = nodes
    elif spec.state.density is not None:
        kwargs["density"] = spec.state.density
    elif spec.state.initializer is not None:
        kwargs["density"] = 0.0
    if spec.state.capacity is not None and not spec.state.volume_exclusion:
        kwargs["capacity"] = spec.state.capacity
    kwargs.update(dict(spec.state.parameters))
    lgca = get_lgca(
        geometry=spec.space.geometry,
        ib=spec.state.identity_based,
        ve=spec.state.volume_exclusion,
        n_species=spec.state.n_species,
        **kwargs,
    )
    # every LatticeState of the model reads it, e.g. of rules, reorientation terms and field reactions;
    # lgca.capacity of volume-exclusion models stays the channel count (the colour scale of plots)
    lgca._state_capacity = spec.state.capacity
    return lgca


def _metadata_from_spec(spec: ModelSpec, lgca=None) -> dict[str, Any]:
    geometry = getattr(lgca, "geometry", spec.space.geometry)
    boundary = getattr(lgca, "bc", spec.space.boundary)
    dims = tuple(getattr(lgca, "dims", spec.space.dims or ()))
    restchannels = getattr(lgca, "restchannels", spec.state.restchannels)
    capacity = spec.state.capacity  # the crowding scale of all rules (see LatticeState)
    if capacity is None and lgca is not None:
        capacity = lgca.capacity
    return {
        "title": spec.description.title,
        "biolgca_version": _package_version(),
        "model_spec_schema_version": MODEL_SPEC_SCHEMA_VERSION,
        "geometry": geometry,
        "dims": dims,
        "boundary": boundary,
        "restchannels": restchannels,
        "capacity": capacity,
        "steps": spec.time.steps,
        "seed": spec.time.seed,
        "volume_exclusion": spec.state.volume_exclusion,
        "identity_based": spec.state.identity_based,
        "n_species": spec.state.n_species,
        "propagation": spec.dynamics.propagation,
        "field_updates": spec.dynamics.field_updates,
        "operator_names": [],
        "reorientation_term_names": [],
        "observer_names": _observer_names(spec.analysis),
        "output_paths": [],
        "runtime": {
            "elapsed_seconds": 0.0,
            "operator_timings": [],
            "timing_trace": [],
        },
    }


def _attach_traits(lgca, traits: Mapping[str, Any]) -> dict[str, Any]:
    """Give the initial cells their traits, one value per label (``lgca.props``)."""
    from .cells import TraitArray

    if not traits:
        return {}
    if vars(lgca).get("_store") is not None:  # no need for lists of labels
        labels = lgca._labels()
    else:
        interior = lgca.nodes[lgca.nonborder]
        if interior.dtype == object:
            labels = np.fromiter((label for channel in interior.flat for label in channel), dtype=np.int64)
        else:
            labels = interior[interior > 0].astype(np.int64)
    labels = np.sort(labels)
    rows = int(lgca.maxlabel) + 1
    attached = {}
    for name, value in traits.items():
        values = np.asarray(value)
        if values.dtype == object or not np.issubdtype(values.dtype, np.number) and values.dtype != bool:
            raise ValueError(f"model.state.traits.{name} must contain numbers")
        if values.ndim == 0:
            column = np.full(rows, values)
        elif values.ndim == 1:
            if len(values) != len(labels):
                raise ValueError(f"model.state.traits.{name} has {len(values)} values, but there are "
                                 f"{len(labels)} initial cells; give one value per cell or one for all")
            # rows of labels without a cell (e.g. label 0 with volume exclusion) are never read
            column = np.full(rows, values[0] if len(values) else 0, dtype=values.dtype)
            column[labels] = values
        else:
            raise ValueError(f"model.state.traits.{name} must be a number or a sequence of numbers")
        if not np.all(np.isfinite(column.astype(float))):
            raise ValueError(f"model.state.traits.{name} must contain finite numbers")
        lgca.props[name] = attached[name] = TraitArray(column)
    return attached


def _attach_fields(lgca, fields: Mapping[str, Any]) -> None:
    for name, value in fields.items():
        array = np.array(value)  # a copy, also in the padded shape: the caller's later writes do not reach it
        if array.ndim == 0:  # a number: the same value at every node
            array = np.full(tuple(lgca.dims), float(array))
        spatial_ndim = len(lgca.dims)
        spatial_shape = tuple(lgca.dims)
        target_shape = lgca.nodes.shape[:spatial_ndim]
        if array.shape[:spatial_ndim] == spatial_shape and target_shape != spatial_shape:
            array = _pad_field(lgca, name, array)  # a pde that owns the field pads it again by its condition
        setattr(lgca, name, array)


def _observer_names(analysis: AnalysisSpec | None) -> list[str]:
    if analysis is None:
        return []
    return [observer.__class__.__name__ for observer in analysis.observers]


def _run_compiled_model(compiled: CompiledModel, showprogress: bool = True,
                        *, max_recording_bytes=DEFAULT_RECORDING_LIMIT_BYTES) -> ModelRunResult:
    lgca = compiled.lgca
    observers = list(compiled.spec.analysis.observers if compiled.spec.analysis is not None else [])
    operator_timings: dict[tuple[str, str], dict[str, Any]] = {}
    timing_trace: list[dict[str, Any]] = []
    timing_trace_limit = int(compiled.spec.time.timing_trace)
    in_core = compiled.backend is not None
    if in_core:
        compiled.backend.prepare(compiled)  # a rule that cannot be recorded shows now
        in_core = not compiled.backend.unsupported
    if in_core and timing_trace_limit:
        warn_user("time.timing_trace measures the operators only with backend='numpy': the compiled core runs them "
                  "as one program")

    def execute_pipeline_step(_lgca, step, _runner):
        compiled.step(
            timing=operator_timings,
            timing_trace=timing_trace,
            timing_trace_limit=timing_trace_limit,
        )

    runner = SimulationRunner(
        lgca,
        timesteps=int(compiled.spec.time.steps),
        observers=observers,
        showprogress=showprogress,
        step_function=None if in_core else execute_pipeline_step,
        context=compiled,
        max_recording_bytes=max_recording_bytes,
    )
    def record_runtime():
        compiled.metadata["runtime"] = {
            "start_step": runner.start_step,
            "end_step": runner.end_step,
            "sample_time_origin": "local",
            "estimated_recording_bytes": runner.estimated_recording_bytes,
            "elapsed_seconds": runner.elapsed_seconds,
            "operator_timings": list(operator_timings.values()),
            "timing_trace": timing_trace,
        }
        compiled.metadata["output_paths"] = _collect_output_paths(observers)
        compiled._record_backend()  # which rules turned out to need NumPy

    try:
        runner.run()
    except BaseException:
        if getattr(runner, "failed_step", None) is not None:  # it failed in a step, not before the first
            record_runtime()
            runtime = compiled.metadata["runtime"]
            runtime["failed_step"] = runner.start_step + runner.failed_step
            runtime["end_step"] = runner.start_step + max(runner.completed_step or 0, 0)
        raise
    record_runtime()
    return ModelRunResult(
        lgca=lgca,
        spec=compiled.spec,
        context=compiled.context,
        pipeline=compiled.pipeline,
        metadata=deepcopy(compiled.metadata),
        data=RunData.from_run(lgca, observers),
    )


@functools.cache
def _package_version() -> str:
    try:
        return importlib.metadata.version("biolgca")
    except importlib.metadata.PackageNotFoundError:  # a source checkout that is not installed
        return "unknown"  # provenance records the commit (vcs_commit); a release number would be made up


def _collect_output_paths(observers) -> list[str]:
    paths: list[str] = []
    for observer in observers:
        paths.extend(str(path) for path in getattr(observer, "paths", None) or [])
        for attr in ("output_path", "save_path"):
            path = getattr(observer, attr, None)
            if path is not None:
                paths.append(str(path))
    return paths
