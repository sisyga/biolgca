"""Files that take a model out of the interface: a model file, a project and a Python script.

The script gives the same run as the interface, also where the rules were changed on the way
(:mod:`lgca.studio.replay`). It shows the patterns of cells and fields as the lines of NumPy that filled the lattice
(:mod:`lgca.studio.patterns`) and rules made of blocks as the functions that ran (:func:`lgca.blocks.to_python`), so
that a student can go on from there.

All three say what ran the model: ``run`` is what :meth:`Session.what_ran <lgca.studio.session.Session.what_ran>`
tells, or None where the document does not run.
"""

from __future__ import annotations

import ast
import base64
import builtins
import io
import json
import keyword
import re
import textwrap
import tokenize
import zlib
from collections.abc import Mapping
from typing import NamedTuple

import numpy as np

from ..fields import _REACTIONS
from ..model import AnalysisSpec, _package_version, model_spec_to_dict
from ..pipeline import _REORIENTATION_TERMS, _TERM_ALIASES
from ..plugins import default_registry
from ..rules import Interaction
from . import documents, python_rules
from .patterns import (
    cell_lines,
    coordinates,
    equivalent_density,
    field_lines,
    lattice_of,
)
from .replay import core_version, engine

__all__ = ["model_file", "project_file", "python_script", "write"]

WIDTH = 110  # characters of a line of the script
INLINE = 60  # values of an array that are written as a list
FRAMES = 200  # recorded densities of a run
COLOURS = ("#2a9d5c", "#d1495b", "#3a7bd5", "#e0a100", "#9b59d0", "#1597a5")


def write(kind: str, body: Mapping, assets, session=None) -> tuple[str, bytes]:
    """The name and the content of the file that the page asks for with ``{document, repeat}``: "model", "project" or
    "python"; ``session`` is the one that shows the document. ``repeat`` false: the script runs the model from its
    start, instead of the run in the window with what was changed on the way."""
    document = body.get("document", body)
    documents.checked(document)
    run = None if session is None else session.what_ran(document)
    if kind == "python":
        return python_script(document, assets, run, repeat=bool(body.get("repeat", True)))
    return {"model": model_file, "project": project_file}[kind](document, assets, run)


def model_file(document: Mapping, assets, run: Mapping | None = None) -> tuple[str, bytes]:
    """The model as a model file that ``biolgca run`` takes: patterns are filled in, muted rules are left out.

    A model file has no place for what ran it, so that it is the last line of the details.
    """
    from dataclasses import replace

    from ..simulation import DensityRecorder, PopulationRecorder

    spec, _ = documents.spec_from_document(document, assets)
    spec = replace(spec, analysis=AnalysisSpec(observers=[PopulationRecorder(), DensityRecorder()]))
    if run is not None:
        details = documents.without_engine(spec.description.details or "")[0]
        line = documents.engine_line(engine(run["backend_now"], run["core"]), run["seed"])
        spec = replace(spec, description=replace(spec.description, details=f"{details}\n\n{line}".strip()))
    return f"{_stem(document)}.json", (_json(_short_arrays(model_spec_to_dict(spec))) + "\n").encode(
        errors="backslashreplace")  # half of a surrogate pair, which UTF-8 has no code for, becomes \ud83d as JSON writes it


def _short_arrays(value):
    """Occupied channels as 0 and 1 instead of false and true; the ``dtype`` next to them says what they are."""
    if isinstance(value, dict):
        if value.get("dtype") == "bool" and "__ndarray__" in value:
            return {**value, "__ndarray__": np.asarray(value["__ndarray__"]).astype(int).tolist()}
        return {key: _short_arrays(item) for key, item in value.items()}
    return [_short_arrays(item) for item in value] if isinstance(value, list) else value


def project_file(document: Mapping, assets, run: Mapping | None = None) -> tuple[str, bytes]:
    """The document with its arrays: opened again, it is the same. ``studio.ran`` tells what ran it."""
    documents.checked(document)
    packed = documents.pack_arrays(document, assets)
    studio = {key: value for key, value in (document.get("studio") or {}).items() if key != "ran"}
    if run is not None:
        studio |= {"backend": run["wanted"], "ran": {
            "backend": run["backend"], **({"lgca_core": run["core"]} if run["backend"] == "fast" else {"numpy": np.__version__} if run["backend"] == "numpy" else {}),
            "biolgca": _package_version(), "seed": run["seed"], "steps": run["step"],
            "changes": [f"step {step}: {text}" for step, text in run["changes"]]}}
    content = {**{key: value for key, value in document.items() if key != "arrays"}, "studio": studio, "arrays": packed}
    return f"{_stem(document)}.biolgca.json", (_json(content) + "\n").encode(errors="backslashreplace")


def _title(document) -> str:
    description = (document.get("model") or {}).get("description") or {}
    return _comment(description.get("title") or "") or "Untitled model"


def _stem(document) -> str:
    """The title as the name of a file that every system accepts."""
    return re.sub(r"[^a-z0-9]+", "_", _title(document).lower()).strip("_")[:60].strip("_") or "model"


def _json(value, indent: int = 0) -> str:
    """JSON with short lists and objects on one line, so that a model file can be read."""
    flat = json.dumps(value, ensure_ascii=False)
    if len(flat) + indent <= 110 or not isinstance(value, (dict, list)) or not value:
        return flat
    if isinstance(value, list) and not any(isinstance(item, (dict, list, str)) for item in value):
        return flat  # numbers: a row of an array
    pad = " " * (indent + 1)
    items = ([f"{pad}{json.dumps(str(key), ensure_ascii=False)}: {_json(item, indent + 1)}"
              for key, item in value.items()] if isinstance(value, dict)
             else [pad + _json(item, indent + 1) for item in value])
    start, end = "{}" if isinstance(value, dict) else "[]"
    return f"{start}\n" + ",\n".join(items) + f"\n{' ' * indent}{end}"


# ------------------------------------------------------------------ Python as text

class _Code(NamedTuple):
    """An expression that is written as it is."""

    text: str


class _Call(NamedTuple):
    """``name(key=value, ...)``"""

    name: str
    arguments: dict


def _write(value, indent: int = 0, used: int = 0) -> str:
    """A value as Python, on one line where it fits; ``used`` is what stands before and after it on its line."""
    flat = _flat(value)
    if isinstance(value, _Code) and flat.startswith("np.array(") and len(flat) + indent + used > WIDTH:
        return f"\n{' ' * (indent + 4)}".join(textwrap.wrap(flat, WIDTH - indent - 6, break_long_words=False))
    if len(flat) + indent + used <= WIDTH or isinstance(value, _Code) or not isinstance(value, (_Call, Mapping, list, tuple)) or not value:
        return flat
    pad = " " * (indent + 4)
    if isinstance(value, _Call):
        keys, items = [f"{key}=" for key in value.arguments], list(value.arguments.values())
        start, end = f"{value.name}(", ")"
    elif isinstance(value, Mapping):
        keys, items = [f"{_flat(key)}: " for key in value], list(value.values())
        start, end = "{", "}"
    else:
        keys, items = [""] * len(value), list(value)
        start, end = "[", "]"
    first = start + "".join(f"{key}{_flat(item)}, " for key, item in zip(keys[:-1], items[:-1])) + keys[-1]
    if (isinstance(items[-1], (_Call, Mapping, list, tuple)) and not isinstance(items[-1], _Code)
            and not any(isinstance(item, (Mapping, list, tuple)) for item in items[:-1])
            and indent + used + len(first) + 20 <= WIDTH):
        return first + _write(items[-1], indent, used + len(first)) + end  # only the last entry needs more lines
    texts = [key + _write(item, indent + 4, len(key) + 1) for key, item in zip(keys, items)]
    lines = []
    for text in texts:  # short entries share a line, except the parts of the model
        if (lines and not isinstance(value, _Call) and "\n" not in lines[-1] + text
                and len(lines[-1]) + len(text) + 2 <= WIDTH):
            lines[-1] += f" {text},"
        else:
            lines.append(f"{pad}{text},")
    return f"{start}\n" + "\n".join(lines) + f"\n{' ' * indent}{end}"


def _flat(value) -> str:
    if isinstance(value, _Code):
        return value.text
    if isinstance(value, _Call):
        return f"{value.name}({', '.join(f'{key}={_flat(item)}' for key, item in value.arguments.items())})"
    if isinstance(value, Mapping):
        return "{" + ", ".join(f"{_flat(key)}: {_flat(item)}" for key, item in value.items()) + "}"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(map(_flat, value)) + "]"
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return f'float("{value}")'
    return repr(value)


# ------------------------------------------------------------------ the script

RESERVED = {"seed", "rng", "np", "plt", "nodes", "spec", "result", "x", "y", "z", "X", "Y", "Z", "dx", "dy", "dz",
            "inside", "distance", "channel", "interaction", "reorientation_term", "replay", "build_spec", "unpack",
            "ARRAYS", "base64", "zlib", "density", "cells", "steps", "axes", "fig", "panel", "names", "colours", "number",
            "name", "colour", "picture", "middle", "Schedule", "changes", *dir(builtins)}
# names at the top of the script, which the code of a rule written in Python must leave alone
GLOBALS = {"np", "plt", "build_spec", "changes", "replay", "unpack", "ARRAYS", "base64", "zlib"}


class _Script:
    """Collects the parts of the script; the arrays without a pattern go to its end.

    With ``repeat``, the script repeats ``run`` up to the step it has reached; else it runs the model of the
    document from the start, for as many steps as that says.
    """

    def __init__(self, document, assets, run=None, repeat=True):
        self.now, self.run = run, run if repeat and run is not None and run["step"] else None
        run = self.run
        if run is not None:  # its start; names and texts as they are now
            now, start = document["model"], run["document"]
            document = {**start, "model": {**start["model"], "description": now.get("description") or {},
                                           "time": {**now["time"], "seed": run["seed"], "steps": run["step"]}}}
        self.spec, _ = documents.spec_from_document(document, assets)
        self.document, self.model, self.assets = document, document["model"], assets
        self.studio = document.get("studio") or {}
        self.lattice = lattice_of(self.model, self.studio)
        self.names = set(RESERVED)  # variables and functions of the script
        self.imports: dict[str, set[str]] = {"lgca.model": {"AnalysisSpec", "Description", "ModelSpec", "SpaceSpec",
                                                            "StateSpec", "TimeSpec"},
                                             "lgca.studio.replay": {"replay"}, "lgca.pipeline": {"InteractionPipelineSpec"},
                                             "lgca.simulation": {"DensityRecorder"}}
        self.functions: list[str] = []
        self.written: dict[tuple, str] = {}  # rules made of blocks and sources in Python -> the names of their functions
        self.globals = set(GLOBALS)
        self.own: dict[str, str | None] = {}  # rules of the user that the model names -> their modules
        self.arrays: dict[str, np.ndarray] = {}

    # ............................................................ names and arrays

    def variable(self, name, end) -> str:
        """A free name for a variable or function, made from ``name``."""
        name = re.sub(r"\W+", "_", str(name), flags=re.ASCII).strip("_") or "value"
        if name[0].isdigit() or keyword.iskeyword(name) or name in self.names:
            name = f"{name}_{end}" if not name[0].isdigit() else f"{end}_{name}"
        found, number = name, 2
        while found in self.names:
            found, number = f"{name}_{number}", number + 1
        self.names.add(found)
        return found

    def array(self, value, name) -> _Code:
        """An expression for an array: a list if it is short, else an entry of ARRAYS at the end of the script."""
        value = np.asarray(value)
        if value.ndim == 0:
            return _Code(_flat(value.item()))
        if value.size <= INLINE:
            return _Code(f"np.array({_flat(value.tolist())}, dtype={_flat(str(value.dtype))})")
        name = next((known for known, array in self.arrays.items() if array is value), name)
        while name in self.arrays and self.arrays[name] is not value:
            name += "_"
        self.arrays[name] = value
        return _Code(f"unpack({_flat(name)})")

    def value(self, value, name="values"):
        """A parameter of a rule, with its arrays."""
        if isinstance(value, np.ndarray):
            return self.array(value, name)
        if isinstance(value, Mapping):
            return {key: self.value(item, f"{name}.{key}") for key, item in value.items()}
        return [self.value(item, name) for item in value] if isinstance(value, (list, tuple)) else value

    # ............................................................ the parts of the model

    def note_own(self, name, function) -> None:
        """Remember a rule, cue or reaction that is not of the library: the script has to import its module."""
        module = getattr(function, "module", None) or getattr(function, "__module__", None) or ""
        if function is not None and module.partition(".")[0] != "lgca":
            known = module != "__main__" and all(part.isidentifier() for part in module.split("."))
            self.own[str(name)] = module if known else None

    def rule(self, operator, name):
        """The entry of a rule in the list of operators."""
        if operator.get("type") == "reorientation" or "terms" in operator:
            self.imports["lgca.pipeline"] |= {"ReorientationSpec", "ReorientationTermSpec"}
            arguments = {"terms": [self.term(term, name) for term in operator.get("terms") or ()]}
            if operator.get("parameters"):
                arguments["parameters"] = self.value(operator["parameters"], name)
            return _Call("ReorientationSpec", arguments)
        parameters = operator.get("parameters") or {}
        if str(operator["name"]).startswith("blocks."):
            return _Call(self.blocks(parameters, "rule"), self.value(parameters.get("values") or {}))
        if operator["name"] == python_rules.NAME:
            return _Call(self.python(parameters), self.value(parameters.get("values") or {}))
        registered = default_registry._plugins.get(default_registry._aliases.get(operator["name"], operator["name"]))
        self.note_own(operator["name"], registered and registered[1])
        for reaction in parameters.get("reactions") or () if operator["name"] == "pde" else ():
            self.note_own(reaction["name"], _REACTIONS.get(reaction["name"]))
        entry = {"name": operator["name"]}
        return {**entry, "parameters": self.value(parameters, name)} if parameters else entry

    def term(self, term, name):
        parameters = term.get("parameters") or {}
        extra = {key: term[key] for key in ("species", "trait", "sensed_species") if term.get(key) is not None}
        if str(term["name"]).startswith("blocks."):
            return _Call(self.blocks(parameters, "cue"), {"beta": term.get("beta", 1.0), **extra,
                                                          **self.value(parameters.get("values") or {})})
        self.note_own(term["name"], _REORIENTATION_TERMS.get(_TERM_ALIASES.get(term["name"], term["name"])))
        arguments = {"name": term["name"], "beta": term.get("beta", 1.0)}
        if parameters:
            arguments["parameters"] = self.value(parameters, name)
        return _Call("ReorientationTermSpec", {**arguments, **extra})

    def blocks(self, parameters, kind) -> str:
        """Adds the function of a rule made of blocks; its name."""
        from .. import blocks

        key = (kind, json.dumps([parameters.get("program"), parameters.get("title"), sorted(parameters.get("values") or {})]))
        if key in self.written:  # the same rule with other values, which are given where it is used
            return self.written[key]
        source = blocks.to_python(parameters.get("program") or [], parameters.get("values") or {},
                                  title=str(parameters.get("title") or ""), kind=kind,
                                  context=blocks.model_context(self.model, studio=self.studio))
        tree = ast.parse(source)
        definition = next(node for node in tree.body if isinstance(node, ast.FunctionDef))
        for node in tree.body:
            if isinstance(node, ast.ImportFrom):
                self.imports.setdefault(node.module, set()).update(alias.name for alias in node.names)
        lines = source.splitlines()[definition.decorator_list[0].lineno - 1:definition.end_lineno]
        name = self.variable(definition.name, "rule")
        if name != definition.name:
            at = definition.lineno - definition.decorator_list[0].lineno
            lines[at] = lines[at].replace(f"def {definition.name}(", f"def {name}(", 1)
        self.functions.append("\n".join(lines))
        self.globals.add(name)
        self.written[key] = name
        return name

    def python(self, parameters) -> str:
        """Adds the code of a rule written in Python; the name of its function."""
        source = str(parameters.get("source") or "").strip()
        if ("python", source) in self.written:  # two cards may hold the same code
            return self.written["python", source]
        rule = python_rules.load(str(parameters.get("source") or ""))
        decorator = "interaction" if isinstance(rule, Interaction) else "reorientation_term"
        self.imports.setdefault("lgca", set()).add(decorator)
        # two versions of a rule, or two cards from one template, define the same names
        others = {name: self.variable(name, "rule") for name in sorted(_defined(source) & self.globals)}
        self.functions.append(_renamed(source, others))
        name = rule.function.__name__
        self.written["python", source] = name = others.get(name, name)
        self.globals |= {others.get(one, one) for one in _defined(source)}
        self.names |= self.globals
        return name

    # ............................................................ what was changed on the way

    def plain(self, operator):
        return documents.without_marks(documents.resolved(operator, self.assets))

    def changes(self) -> list[str]:
        """The function that lists what was changed while the model ran."""
        if self.run is None or not self.run["log"]:
            return []
        now, lines = self.model["dynamics"], []
        for step, kind, value in self.run["log"]:
            if kind == "rules":
                before, now = now, value["model"]["dynamics"]
                change = self.changed_rules(before, now, step)
                if not change:  # changed and changed back at the same step
                    continue
            elif kind == "paint":
                change = {"paint": {name: self.array(np.asarray(item), f"{name}_{step}") if isinstance(item, list)
                                    and len(item) > INLINE else item for name, item in value.items() if item is not None
                                    or name == "species"}}
            else:
                change = {kind: value}
            lines.append(f"        ({step}, {_write(change, 8, len(str(step)) + 5)}),")
        if not lines:
            return []
        return ["\n".join(["def changes():", '    """What was changed while the model ran: after which step, and what."""',
                           "    return [", *lines, "    ]"])]

    def changed_rules(self, before, now, step) -> dict:
        """Paths of the dynamics and their new values, as short as possible."""
        change = {f"dynamics.{key}": now.get(key) or usual for key, usual in (
            ("propagation", "default"), ("field_updates", "simultaneous")) if (now.get(key) or usual) != (before.get(key) or usual)}
        old, new = (_running(dynamics) for dynamics in (before, now))
        if len(old) != len(new):
            return {**change, "dynamics.operators": [self.rule(self.plain(rule), f"rule_{step}") for rule in new]}
        for index, (one, other) in enumerate(zip(old, new)):
            path = f"dynamics.operators[{index}]"
            if documents.without_marks(one) != documents.without_marks(other):
                change.update(self.changed_values(one, other, path) or {path: self.rule(self.plain(other), f"rule_{step}")})
        return change

    def changed_values(self, one, other, path) -> dict | None:
        """The new values of a rule or cue whose parameters alone have changed; None if it has to be written anew."""
        one, other = documents.without_marks(one), documents.without_marks(other)
        name = str(other.get("name"))
        if name.startswith("blocks.") or name == python_rules.NAME:
            return None  # a function of the script, called with its values
        found = {}
        for key in dict.fromkeys([*one, *other]):
            old, new = one.get(key), other.get(key)
            if old == new:
                continue
            if key == "beta" and new is not None:
                found[f"{path}.beta"] = new
            elif key == "parameters" and isinstance(old or {}, Mapping) and isinstance(new, Mapping) and not set(old or {}) - set(new):
                if not all(str(name).isidentifier() for name in new):
                    return None
                found |= {f"{path}.parameters.{name}": self.value(documents.resolved(value, self.assets), name)
                          for name, value in new.items() if name not in (old or {}) or old[name] != value}
            elif key == "terms" and old and new and len(old) == len(new):
                for index, (term, changed) in enumerate(zip(old, new)):
                    if term != changed:
                        here = f"{path}.terms[{index}]"
                        found |= self.changed_values(term, changed, here) or {here: self.term(self.plain(changed), f"cue_{index}")}
            else:
                return None
        return found or None

    def cells(self) -> tuple[dict, list[str]]:
        """The arguments of StateSpec for the initial cells, and the lines before it."""
        state, nodes = self.spec.state, self.model["state"].get("nodes")
        if state.nodes is None:
            found = {"density": state.density} if state.density is not None else {}
            return ({**found, "initializer": self.value(state.initializer)} if state.initializer else found), []
        if isinstance(nodes, Mapping) and "$pattern" in nodes and equivalent_density(nodes, self.lattice) is None:
            return {"nodes": _Code("nodes")}, cell_lines(nodes, self.lattice, "nodes")
        return {"nodes": self.array(state.nodes, "nodes")}, []

    def fields(self) -> tuple[dict, list[str]]:
        entries, lines = {}, []
        for name, value in self.spec.state.fields.items():
            given = self.model["state"]["fields"][name]
            if np.ndim(value) == 0:
                entries[name] = float(value)
            elif isinstance(given, Mapping) and "$pattern" in given:
                target = self.variable(name, "field")
                lines += [f"# the field {_comment(name)}",
                          *field_lines(given, self.lattice, name, target, f"state.fields.{name}")]
                entries[name] = _Code(target)
            else:
                entries[name] = self.array(value, name)
        return entries, lines

    def state(self) -> tuple[_Call, list[str]]:
        state = self.spec.state
        arguments, cells = self.cells()
        for key, usual in (("restchannels", 0), ("volume_exclusion", True), ("identity_based", False), ("n_species", 1),
                           ("capacity", None)):
            if getattr(state, key) != usual:
                arguments[key] = getattr(state, key)
        fields, field_code = self.fields()
        if fields:
            arguments["fields"] = fields
        if state.traits:
            arguments["traits"] = {name: self.value(value, name) for name, value in state.traits.items()}
        if state.parameters:
            arguments["parameters"] = self.value(dict(state.parameters))
        lines = [*cells, *([""] if cells and field_code else []), *field_code]
        text = "\n".join(lines)
        where = coordinates(self.lattice)
        needed = [where[0]] if re.search(r"\b[xyz]\b", text) else []
        if re.search(r"\b[XYZ]\b", text):
            needed = where
        return _Call("StateSpec", arguments), [*needed, *lines]

    # ............................................................ the text

    def text(self) -> str:
        entries = []
        for number, operator in enumerate(_running(self.model["dynamics"])):  # first, because the functions take their names
            entries.append((_comment(operator.get("_label") or ""), self.rule(self.plain(operator), f"rule_{number + 1}")))
        state, lines = self.state()
        changes = self.changes()
        spec, steps = self.spec, int(self.spec.time.steps)
        every = max(1, -(-steps // FRAMES))
        if every > 1:
            self.imports["lgca.simulation"].add("Schedule")
        recorder = f"DensityRecorder(Schedule(every={every}))" if every > 1 else "DensityRecorder()"
        dynamics = {"operators": _Code(_operators(entries))}
        if spec.dynamics.propagation != "default":
            dynamics["propagation"] = spec.dynamics.propagation
        if spec.dynamics.field_updates != "simultaneous":
            dynamics["field_updates"] = spec.dynamics.field_updates
        seed = int(spec.time.seed or 0)
        space = {"geometry": self.lattice.geometry, "dims": _Code(repr(self.lattice.dims)),
                 "boundary": spec.space.boundary}
        model = ["return ModelSpec(",
                 f"    description=Description(title={_flat(_title(self.document))}),",
                 f"    space={_flat(_Call('SpaceSpec', space))},",
                 f"    state={_write(state, 8, 7)},",
                 f"    time=TimeSpec(steps={steps}, seed=seed),",
                 f"    dynamics=InteractionPipelineSpec({', '.join(f'{k}={_flat(v)}' for k, v in dynamics.items())}),",
                 f"    analysis=AnalysisSpec(observers=[{recorder}]),  # what to record during the run",
                 ")"]
        arrays, helper = self.stored()
        body = [f"def build_spec(seed={seed}):", '    """The model; another seed gives another random run."""',
                *(f"    {line}" if line else "" for line in lines), *([""] if lines else []),
                *(f"    {line}" for line in model)]
        parts = [self.docstring(), self.import_lines(bool(arrays)), *self.functions, *helper, "\n".join(body), *changes,
                 *arrays, self.main(bool(changes))]
        return "\n\n\n".join([f"{parts[0]}\n\n{parts[1]}", *parts[2:]]) + "\n"

    def docstring(self) -> str:
        details = documents.without_engine(str((self.model.get("description") or {}).get("details") or ""))[0]
        ran = f"{engine(*self.engine())}, with biolgca {_package_version()}"
        paragraphs = [_title(self.document), *details.split("\n"),
                      f"Written by biolgca Studio. The script repeats the run in its window up to step {self.run['step']}, cell by "
                      f"cell. It was run by {ran}." if self.run is not None else
                      f"Written by biolgca Studio, which runs the model by {ran}. The same seed gives the same run."]
        text = "\n\n".join(textwrap.fill(_comment(part), WIDTH) for part in paragraphs if _comment(part))
        text = text.replace("\\", "\\\\").replace('"', "'") if '"""' in text or "\\" in text or text.endswith('"') else text
        return f'"""{text}\n"""'

    def engine(self) -> tuple[str, str | None]:
        """What runs the model, and the version of the compiled core."""
        if self.now is not None:
            return self.now["backend" if self.run else "backend_now"], self.now["core"]
        core = core_version()
        wanted = self.studio.get("backend")
        return "numpy" if core is None or wanted == "numpy" else "gpu" if wanted == "gpu" else "fast", core

    def import_lines(self, stored) -> str:
        first = ["import base64", "import zlib", ""] if stored else []
        top = ["import matplotlib.pyplot as plt", "import numpy as np", ""]
        ours = []
        for module in sorted(self.imports):
            names = sorted(self.imports[module])
            start = f"from {module} import "
            line = start + ", ".join(names)
            ours.append(line if len(line) <= WIDTH else textwrap.fill(
                f"{start}({', '.join(names)})", WIDTH, subsequent_indent=" " * (len(start) + 1)))
        modules = sorted({module for module in self.own.values() if module})
        own = ["", "# these modules define rules that the model uses", *(f"import {module}" for module in modules)] if modules else []
        for name in (name for name, module in self.own.items() if module is None):
            own += ["", f"# The rule {_comment(name)} was defined in a notebook or a script: copy its code to this place."]
        return "\n".join([*first, *top, *ours, *own])

    def stored(self) -> tuple[list[str], list[str]]:
        """The dictionary of arrays, as compressed text, and the function that reads it."""
        if not self.arrays:
            return [], []
        entries = []
        for name, array in self.arrays.items():
            small = array
            if array.dtype.kind in "iu" and array.size:
                small = array.astype(np.min_scalar_type(int(array.max())) if array.min() >= 0 else array.dtype)
            data = small.astype(small.dtype.newbyteorder("<"), copy=False).tobytes()
            coded = base64.b85encode(zlib.compress(data, 9)).decode("ascii")
            rows = [coded[start:start + WIDTH - 12] for start in range(0, len(coded), WIDTH - 12)] or [""]
            entries.append(f"    {_flat(name)}: ({_flat(str(small.dtype))}, {_flat(str(array.dtype))}, {array.shape}, (\n"
                           + "\n".join(f'        r"{row}"' if '"' not in row else f"        {row!r}" for row in rows)
                           + "\n    )),")
        table = ("# Arrays that no simple pattern describes, such as cells painted by hand: compressed, as text\n"
                 "ARRAYS = {\n" + "\n".join(entries) + "\n}")
        helper = ('def unpack(name):\n    """An array of the dictionary ARRAYS below."""\n'
                  "    stored, dtype, shape, text = ARRAYS[name]\n"
                  "    data = zlib.decompress(base64.b85decode(text))\n"
                  "    return np.frombuffer(data, dtype=stored).reshape(shape).astype(dtype)")
        return [table], [helper]

    def main(self, changed) -> str:
        """Runs the model and plots what came out."""
        n = self.lattice.n_species
        names = [(self.lattice.species[i] if i < len(self.lattice.species) else "") or (
            f"type {i + 1}" if n > 1 else "cells") for i in range(n)]
        species = self.studio.get("species") or []
        colours = [str(species[i].get("color") or "") if i < len(species) else "" for i in range(n)]
        colours = [colour if re.fullmatch(r"#[0-9a-fA-F]{6}", colour) else COLOURS[i % len(COLOURS)]
                   for i, colour in enumerate(colours)]
        backend, core = self.engine()
        how = {"backend": backend, **({"core": core} if backend == "fast" else {})} if backend != "numpy" else {}
        how |= {"changes": _Code("changes()")} if changed else {}
        lines = [f"result = {_flat(_Call('replay', {'spec': _Code('build_spec()'), **how})).replace('spec=', '', 1)}", "",
                 'steps = result.data.steps("density")', 'density = result.data["density"]  # one value per '
                 + ("time step, node and cell type" if n > 1 else "time step and node"),
                 f"cells = density.reshape(len(steps), -1, {n}).sum(axis=1)", "",
                 "fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))",
                 f"for number, name, colour in zip(cells.T, {_flat(names)}, {_flat(colours)}):",
                 "    axes[0].plot(steps, number, color=colour, label=name)",
                 'axes[0].set(xlabel="time step", ylabel="number of cells", ylim=(0, None))', "axes[0].legend()"]
        if len(self.lattice.dims) == 3:
            total = "density[-1].sum(axis=-1)" if n > 1 else "density[-1]"
            lines += [f"middle = {total}[:, :, {self.lattice.dims[2] // 2}]  # a slice through the lattice",
                      'picture = axes[1].imshow(middle.T, origin="lower")',
                      'fig.colorbar(picture, ax=axes[1], label="cells per node")',
                      'axes[1].set(title="the end of the run, a slice", xlabel="x", ylabel="y")']
        elif len(self.lattice.dims) == 2:
            lines += ['result.lgca.plot_density(ax=axes[1], cbarlabel="cells per node")',
                      'axes[1].set_title("the end of the run")']
        else:
            total = "density.sum(axis=-1)" if n > 1 else "density"
            lines += [f'picture = axes[1].pcolormesh(np.arange({self.lattice.dims[0]}), steps, {total}, shading="nearest")',
                      'fig.colorbar(picture, ax=axes[1], label="cells per node")', "axes[1].invert_yaxis()",
                      'axes[1].set(xlabel="position", ylabel="time step")']
        lines += ["fig.tight_layout()", "plt.show()"]
        return "\n".join(['if __name__ == "__main__":', *(f"    {line}" if line else "" for line in lines)])


def _running(dynamics) -> list:
    return [operator for operator in dynamics.get("operators") or () if not operator.get("_muted")]


def _defined(source) -> set[str]:
    """The names that code in Python defines at its top, imports aside."""
    names = set()
    for node in ast.parse(source).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif not isinstance(node, (ast.Import, ast.ImportFrom)):
            names |= {part.id for part in ast.walk(node) if isinstance(part, ast.Name) and isinstance(part.ctx, ast.Store)}
    return names


def _renamed(source, names: Mapping[str, str]) -> str:
    """Code with other names for what it defines at its top; its layout and its comments stay."""
    if not names:
        return source
    arguments = {part.arg for part in ast.walk(ast.parse(source)) if isinstance(part, ast.arg)}
    lines, depth, places = source.splitlines(keepends=True), 0, []
    tokens = [token for token in tokenize.generate_tokens(io.StringIO(source).readline) if token.type != tokenize.COMMENT]
    for before, token, after in zip([None, *tokens], tokens, tokens[1:]):
        depth += (token.string in ("(", "[", "{")) - (token.string in (")", "]", "}")) if token.type == tokenize.OP else 0
        if (token.type == tokenize.NAME and token.string in names and token.string not in arguments
                and not (before and before.string == ".") and not (depth and after.string == "=")):
            places.append((*token.start, token.string))
    for row, column, name in reversed(places):
        line = lines[row - 1]
        lines[row - 1] = line[:column] + names[name] + line[column + len(name):]
    return "".join(lines)


def _operators(entries) -> str:
    """The list of rules, one per line, with the names that the user gave them."""
    if not entries:
        return "[]"
    lines = ["["]
    for label, entry in entries:
        if label:
            lines.append(f"            # {label}")
        lines.append(f"            {_write(entry, 12, 1)},")
    return "\n".join([*lines, "        ]"])


def _comment(text) -> str:
    """User text for a comment: one line, without control characters (Python reads no file that holds a NUL)."""
    return " ".join("".join(char if char.isprintable() else " " for char in str(text)).split())


def python_script(document: Mapping, assets, run: Mapping | None = None, repeat: bool = True) -> tuple[str, bytes]:
    """A script that builds, runs and plots the model; with ``repeat``, as it ran in the window (``run``)."""
    documents.checked(document)
    if run is not None and repeat and run["log"] is None:
        raise documents.DocumentError("Too much was changed in this run for a script. Restart the model, or save the script "
                                      "of the model.")
    return f"{_stem(document)}.py", _Script(document, assets, run, repeat).text().encode(errors="backslashreplace")
