"""Where a result came from: versions, code, parameters and inputs.

``build_model`` records a provenance block in ``model.metadata["provenance"]``:
the versions of Python, the package and its main dependencies, the platform,
a SHA-256 hash of the source of every rule the model runs (rules change more
often than versions; taken when the rule is defined, so that it is the code
that runs also if the file is edited later), the parameters of every operator with their defaults,
what ran the time steps (NumPy or the compiled core, which draw other random numbers: a seed repeats a run
only with the same one), and the hashes of the files the model read. ``lgca.study.sweep`` and the
``biolgca`` command add theirs to the table and to the files they write. A
person who compares two runs compares these blocks; the library itself
compares only hashes it wrote (array files of model files, the archive of a
command-line run) and the rules of a sweep's worker processes with those of
the session, and warns when they differ.
"""

from __future__ import annotations

import contextlib
import hashlib
import inspect
import platform
import subprocess
import sys
import tokenize
import weakref
from collections.abc import Iterator, Mapping
from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np

__all__ = ["backend_record", "environment", "pipeline_record", "sha256"]


def sha256(data: bytes) -> str:
    """The SHA-256 hash of ``data``, as hexadecimal text."""
    return hashlib.sha256(data).hexdigest()


def array_hash(array: np.ndarray) -> str:
    """A hash of an array's values, dtype and shape (not of the file that stores it)."""
    array = np.ascontiguousarray(array)
    header = f"{array.dtype.str}{list(array.shape)}".encode()
    return sha256(header + array.tobytes())


def environment() -> dict[str, Any]:
    """Versions of Python, biolgca and its main dependencies, and the platform."""
    import scipy

    from .model import _package_version

    versions = {"biolgca": _package_version(), "python": platform.python_version(), "numpy": np.__version__,
                "scipy": scipy.__version__}
    pandas = sys.modules.get("pandas")  # not imported only for this
    if pandas is not None:
        versions["pandas"] = pandas.__version__
    return {"versions": versions, "platform": platform.platform()}


def backend_record(backend) -> dict[str, Any]:
    """What runs the time steps of a model: ``{"name": "numpy"}``, or for the compiled core (``model.backend``) its
    version and, once it knows the rules, for each whether the core runs it (``compiled``), and if not, why."""
    if backend is None:
        return {"name": "numpy"}
    import lgca_core

    return {"name": backend.name, "lgca_core": lgca_core.__version__, **backend.details(), "rules": backend.report()}


def vcs_commit() -> dict[str, Any] | None:
    """The git commit of the biolgca source, if it runs from a git checkout, and whether files changed."""
    package = Path(__file__).resolve().parent

    def git(*arguments):
        return subprocess.run(["git", "-C", str(package), *arguments], capture_output=True, text=True,
                              timeout=10, check=True).stdout.strip()

    try:
        commit = git("rev-parse", "HEAD")
        changed = bool(git("status", "--porcelain", "--untracked-files=no", "--", "."))
    except (OSError, subprocess.SubprocessError):
        return None
    return {"commit": commit, "changed": changed}


def pipeline_record(pipeline) -> dict[str, Any]:
    """The operators of a pipeline with their parameters (defaults included), and the source hashes of
    the rules, terms and reactions they run, by name; those of switch cues, mutation effects and other
    functions among the parameters under ``switch_cue.<name>``, ``mutation_effect.<name>`` and
    ``<module>.<function>``."""
    sources: dict[str, dict[str, Any]] = {}
    operators = [_operator_record(operator, sources) for operator in pipeline.operators]
    return {"operators": operators, "rules": sources}


def session_hashes(values) -> dict[str, set[str | None]]:
    """The source hashes of the code that this session has under the names of :func:`pipeline_record`.

    That is the code of the operator objects and functions in ``values`` (specs, parameters) and of all
    that is registered. A name can stand for several things, e.g. a rule and a reaction, and has the hash of
    each. An operator class that a factory of its own registered is left out: only a model that is built
    tells which class it is.
    """
    from .fields import _REACTIONS
    from .mutations import _EFFECTS
    from .pipeline import _REORIENTATION_TERMS
    from .plugins import default_registry
    from .switching import _CUES

    held: dict[str, set[str | None]] = {}
    for name, code in _held_code(values):
        held.setdefault(name, set()).add(source_hash(code))
    rules = {info.name: getattr(default_registry.resolve(info.name), "rule", None) for info in default_registry.list()}
    registered: dict[str, set[str | None]] = {}
    for name, code in (*((name, rule.function) for name, rule in rules.items() if rule is not None),
                       *((name, term.function) for name, term in _REORIENTATION_TERMS.items()),
                       *_REACTIONS.items(),
                       *((f"switch_cue.{name}", cue) for name, cue in _CUES.items()),
                       *((f"mutation_effect.{name}", effect) for name, effect in _EFFECTS.items())):
        registered.setdefault(name, set()).add(source_hash(code))
    return {**registered, **held}  # an operator object keeps its rule if the name is registered again


def _held_code(value) -> Iterator[tuple[str, Any]]:
    """The names and the code of the operator objects and functions in a spec or a parameter value."""
    from .operator_base import InteractionOperator

    if isinstance(value, InteractionOperator):
        yield _operator_code(value)
        yield from _held_code(value.parameters)
    elif inspect.isfunction(value):
        yield describe(value), value
    elif is_dataclass(value) and not isinstance(value, type):
        for field in fields(value):
            yield from _held_code(getattr(value, field.name))
    elif isinstance(value, Mapping):
        yield from _held_code(list(value.values()))
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _held_code(item)


def _operator_code(operator) -> tuple[str, Any]:
    """The name under which an operator's code is recorded, and the function or class."""
    from .pipeline import BoltzmannReorientationOperator

    # an operator of one cue has the name of the cue, whose function is recorded with the terms
    name = "reorientation.boltzmann" if isinstance(operator, BoltzmannReorientationOperator) else operator.name
    return name, getattr(getattr(operator, "rule", None), "function", None) or type(operator)


def _operator_record(operator, sources) -> dict[str, Any]:
    parameters = _with_defaults(operator.info, getattr(operator, "parameters", None))
    record = {"name": operator.name, "kind": operator.operator_kind,
              "parameters": {str(name): describe(value) for name, value in parameters.items()}}
    _add_source(sources, *_operator_code(operator))
    _add_parameter_sources(sources, parameters)
    stacked = getattr(operator, "operators", None)
    if stacked:
        record["operators"] = [_operator_record(entry, sources) for entry in stacked]
    terms = getattr(operator, "terms", None)
    if terms:
        record["terms"] = []
        for term in terms:
            definition = getattr(term, "definition", None)
            values = _with_defaults(getattr(definition, "info", None), term.parameters)
            record["terms"].append({
                "name": term.name, "beta": term.beta,
                "parameters": {str(name): describe(value) for name, value in values.items()},
                **{key: describe(getattr(term, key, None)) for key in ("species", "sensed_species", "trait")}})
            _add_source(sources, term.name, getattr(definition, "function", None))
            _add_parameter_sources(sources, values)
    for reaction in getattr(operator, "reactions", None) or ():
        _add_source(sources, reaction.name, getattr(reaction, "function", None))
    return record


def _with_defaults(info, parameters) -> dict[str, Any]:
    defaults = {name: spec.default for name, spec in getattr(info, "parameter_specs", {}).items()
                if not spec.required}
    return {**defaults, **(parameters or {})}


def _add_parameter_sources(sources, value) -> None:
    """The sources of the switch cues, mutation effects and other functions that parameters name or hold."""
    from .mutations import _EFFECTS
    from .switching import _CUES

    if isinstance(value, dict):
        for cue in (*_entries(value.get("cues")), *_entries(value.get("hill"))):
            name = cue.get("name")
            if isinstance(name, str):
                _add_source(sources, f"switch_cue.{name}", _CUES.get(name))
        effect = value.get("function")
        if isinstance(effect, str):
            _add_source(sources, f"mutation_effect.{effect}", _EFFECTS.get(effect))
        value = list(value.values())
    if isinstance(value, (list, tuple)):
        for item in value:
            _add_parameter_sources(sources, item)
    elif inspect.isfunction(value):
        _add_source(sources, describe(value), value)


def _entries(value) -> list[dict]:
    return [entry for entry in value if isinstance(entry, dict)] if isinstance(value, (list, tuple)) else []


def _add_source(sources, name, code) -> None:
    if code is None or name in sources:
        return
    sources[name] = {"module": _module(code), "sha256": source_hash(code)}


def _module(code) -> str | None:
    """The module of a function or class; worker processes import the main script as ``__mp_main__``."""
    module = getattr(code, "__module__", None)
    return "__main__" if module == "__mp_main__" else module


_SOURCE_HASHES: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()  # function or class -> hash


def source_hash(code) -> str | None:
    """The hash of the source of a function or class, or None if there is no source file.

    It is taken once, at the first call: the decorators of rules, terms, reactions, switch cues and
    mutation effects ask when the function is defined, while its file still holds the code that runs
    (a rule defined again is a new object).
    """
    with contextlib.suppress(KeyError, TypeError):  # TypeError: a callable object that cannot be a weak key
        return _SOURCE_HASHES[code]
    try:
        digest = sha256(inspect.getsource(code).encode("utf-8"))
    # defined in an interactive session, or in a file that is not Python (Python 3.12 cannot tokenize
    # the text of a README around a rule defined in it)
    except (OSError, TypeError, SyntaxError, tokenize.TokenError):
        digest = None
    with contextlib.suppress(TypeError):
        _SOURCE_HASHES[code] = digest
    return digest


def describe(value) -> Any:
    """A JSON-friendly description of a parameter value: arrays by shape, dtype and hash, functions by
    name, other objects by type."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        if value.size <= 16 and value.dtype != object:
            return value.tolist()
        return {"array": list(value.shape), "dtype": str(value.dtype),
                "sha256": None if value.dtype == object else array_hash(value)}
    if isinstance(value, dict):
        return {str(key): describe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [describe(item) for item in value]
    if callable(value):
        return f"{_module(value) or '?'}.{getattr(value, '__qualname__', type(value).__name__)}"
    return f"<{type(value).__module__}.{type(value).__qualname__}>"
