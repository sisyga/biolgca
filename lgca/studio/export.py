"""Files that take a model out of the interface: a model file, a project and a Python script.

The script gives the same run as the interface with the same seed. It shows the patterns of cells and fields as
the lines of NumPy that filled the lattice (:mod:`lgca.studio.patterns`) and rules made of blocks as the
functions that ran (:func:`lgca.blocks.to_python`), so that a student can go on from there.
"""

from __future__ import annotations

import ast
import base64
import builtins
import json
import keyword
import re
import textwrap
import zlib
from collections.abc import Mapping
from typing import NamedTuple

import numpy as np

from ..fields import _REACTIONS
from ..model import AnalysisSpec, model_spec_to_dict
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

__all__ = ["model_file", "project_file", "python_script"]

WIDTH = 110  # characters of a line of the script
INLINE = 60  # values of an array that are written as a list
FRAMES = 200  # recorded densities of a run
COLOURS = ("#2a9d5c", "#d1495b", "#3a7bd5", "#e0a100", "#9b59d0", "#1597a5")


def model_file(document: Mapping, assets) -> tuple[str, bytes]:
    """The model as a model file that ``biolgca run`` takes: patterns are filled in, muted rules are left out."""
    from dataclasses import replace

    from ..simulation import DensityRecorder, PopulationRecorder

    spec, _ = documents.spec_from_document(document, assets)
    spec = replace(spec, analysis=AnalysisSpec(observers=[PopulationRecorder(), DensityRecorder()]))
    return f"{_stem(document)}.json", (_json(_short_arrays(model_spec_to_dict(spec))) + "\n").encode(
        errors="backslashreplace")  # half of a surrogate pair, which UTF-8 has no code for, becomes \ud83d as JSON writes it


def _short_arrays(value):
    """Occupied channels as 0 and 1 instead of false and true; the ``dtype`` next to them says what they are."""
    if isinstance(value, dict):
        if value.get("dtype") == "bool" and "__ndarray__" in value:
            return {**value, "__ndarray__": np.asarray(value["__ndarray__"]).astype(int).tolist()}
        return {key: _short_arrays(item) for key, item in value.items()}
    return [_short_arrays(item) for item in value] if isinstance(value, list) else value


def project_file(document: Mapping, assets) -> tuple[str, bytes]:
    """The document with its arrays: opened again, it is the same."""
    documents.checked(document)
    packed = documents.pack_arrays(document, assets)
    content = {**{key: value for key, value in document.items() if key != "arrays"}, "arrays": packed}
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
            "inside", "distance", "channel", "interaction", "reorientation_term", "run_model", "build_spec", "unpack",
            "ARRAYS", "base64", "zlib", "density", "cells", "steps", "axes", "fig", "panel", "names", "colours", "number",
            "name", "colour", "picture", "middle", "Schedule", *dir(builtins)}


class _Script:
    """Collects the parts of the script; the arrays without a pattern go to its end."""

    def __init__(self, document, assets):
        self.spec, _ = documents.spec_from_document(document, assets)
        self.document, self.model, self.assets = document, document["model"], assets
        self.studio = document.get("studio") or {}
        self.lattice = lattice_of(self.model, self.studio)
        self.names = set(RESERVED)  # variables and functions of the script
        self.imports: dict[str, set[str]] = {"lgca.model": {"AnalysisSpec", "Description", "ModelSpec", "SpaceSpec",
                                                            "StateSpec", "TimeSpec", "run_model"},
                                             "lgca.pipeline": {"InteractionPipelineSpec"},
                                             "lgca.simulation": {"DensityRecorder"}}
        self.functions: list[str] = []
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
        return name

    def python(self, parameters) -> str:
        """Adds the code of a rule written in Python; the name of its function."""
        source = str(parameters.get("source") or "").strip()
        rule = python_rules.load(str(parameters.get("source") or ""))
        name = rule.function.__name__
        decorator = "interaction" if isinstance(rule, Interaction) else "reorientation_term"
        self.imports.setdefault("lgca", set()).add(decorator)
        if source not in self.functions:  # two cards may hold the same code
            self.functions.append(source)
        self.names.add(name)
        return name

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
        operators = [operator for operator in self.model["dynamics"].get("operators") or ()
                     if not operator.get("_muted")]
        entries = []
        for number, operator in enumerate(operators):  # first, because the functions take their names
            label = _comment(operator.get("_label") or "")
            plain = documents.without_marks(documents.resolved(operator, self.assets))
            entries.append((label, self.rule(plain, f"rule_{number + 1}")))
        state, lines = self.state()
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
        seed = 0 if spec.time.seed is None else int(spec.time.seed)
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
        parts = [self.docstring(), self.import_lines(bool(arrays)), *self.functions, *helper, "\n".join(body), *arrays,
                 self.main()]
        return "\n\n\n".join([f"{parts[0]}\n\n{parts[1]}", *parts[2:]]) + "\n"

    def docstring(self) -> str:
        details = str((self.model.get("description") or {}).get("details") or "")
        paragraphs = [_title(self.document), *details.split("\n"),
                      "Written by biolgca Studio. Run it with Python; it gives the same run as Studio with the same seed."]
        text = "\n\n".join(textwrap.fill(_comment(part), WIDTH) for part in paragraphs if _comment(part))
        text = text.replace("\\", "\\\\").replace('"', "'") if '"""' in text or "\\" in text or text.endswith('"') else text
        return f'"""{text}\n"""'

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

    def main(self) -> str:
        """Runs the model and plots what came out."""
        n = self.lattice.n_species
        names = [(self.lattice.species[i] if i < len(self.lattice.species) else "") or (
            f"type {i + 1}" if n > 1 else "cells") for i in range(n)]
        species = self.studio.get("species") or []
        colours = [str(species[i].get("color") or "") if i < len(species) else "" for i in range(n)]
        colours = [colour if re.fullmatch(r"#[0-9a-fA-F]{6}", colour) else COLOURS[i % len(COLOURS)]
                   for i, colour in enumerate(colours)]
        lines = ["result = run_model(build_spec())", "",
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


def python_script(document: Mapping, assets) -> tuple[str, bytes]:
    """A script that builds, runs and plots the model."""
    documents.checked(document)
    return f"{_stem(document)}.py", _Script(document, assets).text().encode(errors="backslashreplace")
