"""Documents of the interface, and how they become a :class:`~lgca.model.ModelSpec` (docs/development/studio.md).

A document is the ``model`` section of a model file in which arrays are references to an :class:`AssetStore`
or patterns (:mod:`lgca.studio.patterns`), and rules carry an ``_id``. Opening a file never runs code: a model
file is data, and rules are found by their names.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import io
import json
import math
import re
import tempfile
import threading
import warnings
import zipfile
import zlib
from collections.abc import Mapping
from pathlib import Path, PurePosixPath

import numpy as np

from ..model import ModelSpec, load_model_spec, model_spec_from_dict, model_spec_to_dict
from .patterns import (
    DocumentError,
    equivalent_density,
    fill,
    lattice_of,
    pattern_of_cells,
    pattern_of_field,
    similar_cells,
    similar_field,
)

__all__ = ["AssetStore", "DocumentError", "document_from_spec", "open_file", "pack_arrays", "spec_from_document"]

FORMAT, VERSION = "biolgca-studio", 1
MAX_UNPACKED = 1024 ** 3  # bytes that a zip file or a project may hold
MAX_DEPTH = 200  # levels of lists and objects in a file; the deepest block programs need a few dozen


class AssetStore:
    """Arrays that documents refer to, by their hash."""

    def __init__(self):
        self._arrays: dict[str, np.ndarray] = {}
        self._lock = threading.Lock()

    def put(self, array) -> dict:
        """Keep a copy of ``array``; the reference to it that goes into a document."""
        array = np.array(array, order="C")
        if array.dtype.kind not in "biuf":
            raise DocumentError(f"Only arrays of numbers can be part of a model, not of {array.dtype}.")
        array = array.astype(array.dtype.newbyteorder("="), copy=False)
        key = hashlib.sha256(f"{array.dtype}{array.shape}".encode() + array.tobytes()).hexdigest()[:24]
        array.flags.writeable = False
        with self._lock:
            self._arrays.setdefault(key, array)
        return {"$array": key, "shape": list(array.shape), "dtype": str(array.dtype)}

    def get(self, reference) -> np.ndarray:
        """The array of a reference; it is read-only."""
        try:
            return self._arrays[reference["$array"]]
        except (KeyError, TypeError):
            raise DocumentError("The document refers to an array that this server does not have. Open its file "
                                "again.") from None


# ------------------------------------------------------------------ what ran a model

_ENGINE = re.compile(r"\s*Run in biolgca Studio by ([^\n]*), seed \d+\.$")


def engine_line(engine: str, seed: int) -> str:
    """What a model file tells about the run in Studio."""
    return f"Run in biolgca Studio by {engine}, seed {seed}."


def without_engine(details: str) -> tuple[str, bool]:
    """The details of a model without that line, and whether it names NumPy."""
    found = _ENGINE.search(details)
    return (details, False) if found is None else (details[:found.start()], found[1].startswith("NumPy"))


# ------------------------------------------------------------------ from a ModelSpec

def document_from_spec(spec: ModelSpec, assets: AssetStore, studio: Mapping | None = None) -> dict:
    """The document of a model; observers are left out, the interface measures for itself."""
    model = _references(model_spec_to_dict(_with_counts(spec))["model"], assets)
    model.pop("analysis", None)
    model["time"].pop("timing_trace", None)
    _canonical(model)
    _use_patterns(model, assets)
    description, studio = model.get("description") or {}, dict(studio or {})
    if description.get("details"):
        description["details"], numpy = without_engine(description["details"])
        if numpy and not model["state"].get("identity_based"):  # these run with NumPy anyway
            studio["backend"] = "numpy"
    for index, operator in enumerate(model["dynamics"]["operators"]):
        operator["_id"] = f"r{index}"
    return {"format": FORMAT, "version": VERSION, "model": model, "studio": studio}


def _references(value, assets):
    """``value`` with inline arrays (``__ndarray__``) replaced by references."""
    if isinstance(value, Mapping):
        if "__ndarray__" in value:
            return assets.put(np.asarray(value["__ndarray__"], dtype=value["dtype"]).reshape(value["shape"]))
        return {key: _references(item, assets) for key, item in value.items()}
    return [_references(item, assets) for item in value] if isinstance(value, list) else value


def _canonical(model) -> None:
    """Names, sizes and initial states as the interface expects them: no aliases, one size per axis."""
    from ..model import _BOUNDARY_ALIASES, _GEOMETRY_ALIASES

    space, state = model["space"], model["state"]
    space["geometry"] = _GEOMETRY_ALIASES.get(str(space.get("geometry", "hex")).lower(), space.get("geometry"))
    space["boundary"] = _BOUNDARY_ALIASES.get(str(space.get("boundary", "periodic")).lower(), space.get("boundary"))
    lattice = lattice_of({**model, "time": {"seed": 0}})
    space["dims"] = list(lattice.dims)
    if state.get("identity_based") and not state.get("volume_exclusion", True):
        state["restchannels"] = 1  # these models always have one
    parameters = state.setdefault("parameters", {})
    if state.get("capacity") is None and "capacity" in parameters:
        state["capacity"] = parameters.pop("capacity")
    initializer = state.get("initializer")
    if initializer and initializer.get("name") == "region":
        state["initializer"], state["nodes"] = None, _region_pattern(initializer.get("parameters") or {}, lattice)
    if all(state.get(key) is None for key in ("density", "nodes", "initializer")):
        state["density"] = 0.1  # what the library takes


def _use_patterns(model, assets) -> None:
    """Replace arrays by the patterns that give exactly the same values: those can be changed in the interface."""
    state, lattice = model["state"], lattice_of({**model, "time": {"seed": 0}})
    nodes = state.get("nodes")
    if isinstance(nodes, Mapping) and "$array" in nodes:
        state["nodes"] = pattern_of_cells(assets.get(nodes), lattice) or with_like(nodes, assets, lattice)
    for name, value in state.get("fields", {}).items():
        if isinstance(value, Mapping) and "$array" in value:
            state["fields"][name] = (pattern_of_field(assets.get(value), lattice)
                                     or with_like(value, assets, lattice, cells=False))


def with_like(reference, assets, lattice, cells=True) -> dict:
    """The reference with ``like``, the pattern that takes the place of the array on another lattice (js/setup/carry.js)."""
    values = assets.get(reference)
    if np.shape(values)[:len(lattice.dims)] != lattice.dims or cells and np.shape(values)[-1] != lattice.K:
        return reference
    like = similar_cells(values, lattice) if cells else similar_field(values, lattice)
    return {**reference, "like": like} if like else reference


def _region_pattern(parameters, lattice) -> dict:
    """The initializer ``region`` as a pattern: the same nodes, with the same distribution of cells."""
    extent = parameters.get("extent", 1)
    extent = list(extent) if isinstance(extent, (list, tuple)) else [extent] * len(lattice.dims)
    starts = [(size - width) // 2 for size, width in zip(lattice.dims, extent)]
    placement = parameters.get("placement", "center")
    if placement in ("left", "corner"):
        starts = [0, *starts[1:]] if placement == "left" else [0] * len(starts)
    density = float(parameters.get("density", 1.0)) / lattice.n_species
    corners = {"from": [start / size for start, size in zip(starts, lattice.dims)],
               "to": [(start + width) / size for start, width, size in zip(starts, extent, lattice.dims)]}
    return {"$pattern": "cells", "regions": [{"shape": "rectangle", "species": species, "density": density,
                                              "channels": "all", **corners} for species in range(lattice.n_species)]}


def _with_counts(spec: ModelSpec) -> ModelSpec:
    """Lists of cell labels as numbers of cells per channel, which stand for the same model: labels are only names.

    Traits with a value per cell follow the order of the labels, so they are sorted along.
    """
    from dataclasses import replace

    nodes = spec.state.nodes
    if nodes is None:
        return spec
    nodes = np.asarray(nodes)
    if nodes.dtype != object:
        return spec
    counts = np.fromiter((len(channel) for channel in nodes.flat), dtype=np.int64, count=nodes.size).reshape(nodes.shape)
    labels = np.array([label for channel in nodes.flat for label in channel], dtype=np.int64)
    order = np.argsort(np.argsort(labels))
    traits = {name: np.asarray(value)[order] if np.ndim(value) else value for name, value in spec.state.traits.items()}
    return replace(spec, state=replace(spec.state, nodes=counts, traits=traits))


# ------------------------------------------------------------------ to a ModelSpec

def spec_from_document(document: Mapping, assets: AssetStore, *, seed: int | None = None) -> tuple[ModelSpec, list[str]]:
    """The model of a document, and the ids of its rules in the order they run (muted ones left out).

    ``seed`` replaces the seed of the document, also for the patterns, whose random cells follow from it.
    """
    model = checked(document)
    model = {"description": {"title": "Untitled model"}, "space": {}, "state": {}, "time": {}, "dynamics": {}, **model}
    model.pop("analysis", None)
    if seed is not None:
        model["time"] = {**model["time"], "seed": int(seed)}
    operators = [operator for operator in model["dynamics"].get("operators") or () if not operator.get("_muted")]
    ids = [operator.get("_id") for operator in operators]
    model["dynamics"] = {**model["dynamics"], "operators": [resolved(without_marks(operator), assets)
                                                            for operator in operators]}
    model["state"] = _filled_state(model, document.get("studio"), assets)
    try:
        return model_spec_from_dict({"schema_version": 1, "model": model}), ids
    except TypeError as error:  # a value of the wrong type is a mistake in the document, not in the program
        raise DocumentError(str(error)) from error


def checked(document) -> Mapping:
    """The ``model`` section, if its parts are what they should be: a file may hold anything."""
    model = document.get("model") if isinstance(document, Mapping) else None
    if not isinstance(model, Mapping):
        raise DocumentError("This is no model: the section “model” is missing.")
    for name in ("description", "space", "state", "time", "dynamics"):
        if not isinstance(model.get(name, {}), Mapping):
            raise DocumentError(f"The section “{name}” of the model is damaged. Open the file again or start from an "
                                "example.", name)
    operators = model.get("dynamics", {}).get("operators") or []
    if not isinstance(operators, (list, tuple)) or not all(isinstance(operator, Mapping) for operator in operators):
        raise DocumentError("The list of rules is damaged. Open the file again or start from an example.",
                            "dynamics.operators")
    from .python_rules import refuse_if_disabled

    refuse_if_disabled(operators)
    for name in ("fields", "traits", "parameters", "initializer"):
        if not isinstance(model.get("state", {}).get(name) or {}, Mapping):
            raise DocumentError(f"The {name} of the model are damaged. Open the file again or start from an example.",
                                f"state.{name}")
    return model


def without_marks(value):
    """Without the keys that belong to the interface: they start with ``_``."""
    if isinstance(value, Mapping):
        return {key: without_marks(item) for key, item in value.items() if not str(key).startswith("_")}
    return [without_marks(item) for item in value] if isinstance(value, list) else value


def resolved(value, assets):
    """``value`` with references replaced by their arrays."""
    if isinstance(value, Mapping):
        return np.array(assets.get(value)) if "$array" in value else {key: resolved(item, assets)
                                                                      for key, item in value.items()}
    return [resolved(item, assets) for item in value] if isinstance(value, list) else value


def _filled_state(model, studio, assets) -> dict:
    """The ``state`` section with its arrays, and patterns filled in for the lattice."""
    state = dict(model["state"])
    lattice = lattice_of(model, studio)
    nodes = state.get("nodes")
    if nodes is not None:
        state["density"] = state["initializer"] = None  # the cells are given: nothing else places any
    if isinstance(nodes, Mapping) and "$pattern" in nodes:
        density = equivalent_density(nodes, lattice)
        state["nodes"] = None if density is not None else fill(nodes, lattice, "cells", "state.nodes")
        state["density"] = density
    elif nodes is not None:
        state["nodes"] = _array_for(nodes, assets, lattice)
    fields = {}
    for name, value in (state.get("fields") or {}).items():
        path = f"state.fields.{name}"
        if isinstance(value, Mapping) and "$pattern" in value:
            fields[name] = fill(value, lattice, name, path)
            continue
        fields[name] = values = resolved(value, assets)
        if np.ndim(values) and np.shape(values)[:len(lattice.dims)] != lattice.dims:
            raise DocumentError(f"The field “{name}” was made for a lattice of {_size(np.shape(values)[:len(lattice.dims)])} "
                                f"nodes, but this one has {_size(lattice.dims)}. Choose a pattern for the field, or set the "
                                "old size again.", path)
    state["fields"] = fields
    traits = {}
    for name, value in (state.get("traits") or {}).items():
        if isinstance(value, Mapping) and "$pattern" in value:
            if value["$pattern"] != "constant":
                raise DocumentError(f"The trait “{name}” starts with one number for all cells; {value['$pattern']!r} is "
                                    "a pattern for fields.", f"state.traits.{name}")
            value = fill(value, lattice, name, f"state.traits.{name}")
        traits[name] = resolved(value, assets)
    state["traits"] = traits
    initializer = state.get("initializer")
    if initializer and initializer.get("name") == "from_npz":
        path = (initializer.get("parameters") or {}).get("path")
        raise DocumentError(f"The initial cells are in the file {path}, which is not part of this document. Put the model "
                            "file and that file into one zip file and open it.", "state.initializer")
    return state


def _array_for(reference, assets, lattice):
    """The initial cells given as an array, if they were made for this lattice."""
    nodes = resolved(reference, assets)
    shape = np.shape(nodes)
    wanted = lattice.dims + ((lattice.n_species, lattice.K) if lattice.n_species > 1 else (lattice.K,))
    if shape != wanted:
        d = len(lattice.dims)
        if shape[:d] != lattice.dims:
            what = f"a lattice of {_size(shape[:d])} nodes, but this one has {_size(lattice.dims)}"
        elif len(shape) != len(wanted) or shape[d:-1] != wanted[d:-1]:
            what = "another number of cell types"
        else:
            what = f"{shape[-1]} channels per node, but this lattice has {lattice.K}"
        raise DocumentError(f"The initial cells were made for {what}. Place the cells anew, or undo the change.",
                            "state.nodes")
    return nodes


def _size(shape) -> str:
    return " × ".join(str(int(size)) for size in shape)


# ------------------------------------------------------------------ files

def references(value) -> dict[str, Mapping]:
    """Every reference to an array in ``value``, by its key."""
    if isinstance(value, Mapping):
        if "$array" in value:
            return {value["$array"]: value}
        value = value.values()
    elif not isinstance(value, (list, tuple)):
        return {}
    found = {}
    for item in value:
        found.update(references(item))
    return found


def pack_arrays(document: Mapping, assets: AssetStore) -> dict:
    """The arrays of a document for a project file: compressed bytes as text."""
    packed = {}
    for key, reference in references(document).items():
        array = assets.get(reference)
        data = array.astype(array.dtype.newbyteorder("<"), copy=False).tobytes()
        packed[key] = {"dtype": str(array.dtype), "shape": list(array.shape),
                       "zlib": base64.b64encode(zlib.compress(data, 6)).decode("ascii")}
    return packed


def _unpack_arrays(packed: Mapping, assets: AssetStore) -> None:
    total = 0
    for key, entry in packed.items():
        try:
            dtype, shape = np.dtype(str(entry["dtype"])), tuple(int(size) for size in entry["shape"])
            size = math.prod(shape) * dtype.itemsize
            total += size
            if dtype.kind not in "biuf" or min(shape, default=0) < 0 or total > MAX_UNPACKED:
                raise ValueError("unsupported array")
            unpacker = zlib.decompressobj()
            data = unpacker.decompress(base64.b64decode(entry["zlib"], validate=True), size + 1)
            array = np.frombuffer(data, dtype=dtype.newbyteorder("<")).reshape(shape)
        except (KeyError, TypeError, ValueError, OverflowError, zlib.error, binascii.Error) as exc:
            raise DocumentError(f"This project file is damaged: one of its arrays cannot be read ({exc}).") from exc
        if assets.put(array)["$array"] != key:
            raise DocumentError("This project file is damaged: one of its arrays has changed since it was saved.")


def open_file(name: str, data: bytes, assets: AssetStore) -> dict:
    """The document in a file: a project, a model file (JSON or YAML), or a zip of a model file and its arrays.

    The file is read as data; it cannot run code. Rules that it names must be registered.
    """
    suffix = PurePosixPath(str(name).replace("\\", "/")).suffix.lower()
    if suffix in (".npz", ".npy"):
        raise DocumentError("This file holds only the arrays of a model. Open the model file (.json or .yaml) that "
                            "belongs to it; if it refers to these arrays, put both into one zip file and open that.")
    if suffix == ".py":
        raise DocumentError("Python scripts cannot be opened, because that would run them. Open the model file or the "
                            "project instead; “Export” writes both.")
    if data[:4] in (b"PK\x03\x04", b"PK\x05\x06"):  # the second: a zip file without entries
        return _open_zip(data, assets)
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise DocumentError(f"“{name}” is no text file. Open a project (.biolgca.json) or a model file (.json, .yaml).") \
            from None
    return _open_text(name, text, assets)


def _parse(name, text):
    """The content of a JSON or YAML file, as plain data of a sensible depth and size."""
    try:
        content = _read_text(name, text)
        # Aliases of YAML can stand for exponentially more than they take, or contain themselves.
        _check_extent(content, 10 * len(text) + 10_000)
    except RecursionError:
        raise DocumentError(f"“{name}” is nested too deeply to be a model.") from None
    except DocumentError:
        raise
    except ValueError as error:  # e.g. a number of thousands of digits
        raise DocumentError(f"“{name}” cannot be read: {error}") from None
    return content


_NUMBERS = re.compile(r"[<>=|]?(bool|int|uint|float|[biuf?])\d*|object|\|?O")  # object: lists of cell labels


def _check_extent(value, most) -> None:
    """Refuse data with more than ``most`` entries or ``MAX_DEPTH`` levels (raises RecursionError)."""
    levels, count = [iter((value,))], 0
    while levels:
        item = next(levels[-1], levels)
        if item is levels:
            levels.pop()
            continue
        count += 1
        if isinstance(item, Mapping) and "__ndarray__" in item and not _NUMBERS.fullmatch(str(item.get("dtype"))):
            raise DocumentError(f"Only arrays of numbers can be part of a model, not of {str(item.get('dtype'))[:40]}.")
        if isinstance(item, (Mapping, list, tuple)):
            levels.append(iter(item.values() if isinstance(item, Mapping) else item))
        if len(levels) > MAX_DEPTH or count > most:
            raise RecursionError


def _read_text(name, text):
    try:
        return json.loads(text)
    except json.JSONDecodeError as error:
        if text.lstrip().startswith(("{", "[")):
            raise DocumentError(f"“{name}” is damaged or incomplete (line {error.lineno}).") from None
    try:
        import yaml
    except ImportError:
        raise DocumentError("Reading YAML needs the package PyYAML: install biolgca[yaml], or save the model as "
                            "JSON.") from None
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError as error:
        raise DocumentError(f"“{name}” is neither JSON nor YAML: {error}".splitlines()[0]) from None


def _open_text(name, text, assets) -> dict:
    content = _parse(name, text)
    if not isinstance(content, Mapping):
        raise DocumentError(f"“{name}” holds no biolgca model.")
    if content.get("format") == FORMAT:
        return _open_project(content, assets)
    if "model" not in content:
        raise DocumentError(f"“{name}” holds no biolgca model: the section “model” is missing.")
    if _names_array_file(content):
        raise DocumentError(f"“{name}” keeps its arrays in a separate file, {_names_array_file(content)}. Put both files into "
                            "one zip file and open that, or save the model again with save_model_spec(spec, path, "
                            "max_inline_array=None).")
    return _document_of_model(name, lambda: model_spec_from_dict(content), assets)


def _document_of_model(name, load, assets) -> dict:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            return document_from_spec(load(), assets)
    except DocumentError:
        raise
    except MemoryError:
        raise DocumentError(f"“{name}” cannot be opened: its arrays do not fit into the memory.") from None
    except (KeyError, TypeError, ValueError, AttributeError, OSError, LookupError, zipfile.BadZipFile) as error:
        unknown = _unknown_rule(error)
        if unknown:
            raise DocumentError(f"“{name}” uses the rule “{unknown}”, which this installation does not have. If it is a rule "
                                "of your own, import the module that defines it in Python and start Studio from "
                                "there.") from error
        message = error.args[0] if error.args else error
        if "allow_pickle" in str(message):
            message = ("its array file holds Python objects, which are never opened because they can run code. Save the "
                       "arrays as numbers.")
        raise DocumentError(f"“{name}” cannot be opened: {message}") from error


def _unknown_rule(error) -> str | None:
    """The name of the rule that was not found, if that is what went wrong."""
    from ..plugins import UnknownPluginError

    while error is not None and not isinstance(error, UnknownPluginError):
        error = error.__cause__
    named = re.search(r"'([^']+)'", str(error)) if error is not None else None
    return named.group(1) if named else None


def _open_project(content, assets) -> dict:
    version = content.get("version", 1)
    if not isinstance(version, int) or version > VERSION:
        raise DocumentError("This project was saved by a newer version of biolgca Studio. Update biolgca to open it.")
    arrays = content.get("arrays") or {}
    if not isinstance(arrays, Mapping) or not isinstance(content.get("model"), Mapping):
        raise DocumentError("This project file is damaged: its model or its arrays are missing.")
    model = {"description": {}, "space": {}, "state": {}, "time": {}, "dynamics": {}, **checked(content)}
    model["dynamics"] = {**model["dynamics"], "operators": list(model["dynamics"].get("operators") or [])}
    studio = content.get("studio")
    lattice_of(model, studio)  # sizes that are none are told now
    _unpack_arrays(arrays, assets)
    for reference in references(model).values():
        assets.get(reference)  # every array is there
    return {**{key: value for key, value in content.items() if key != "arrays"}, "model": model,
            "studio": studio if isinstance(studio, Mapping) else {}}


def _names_array_file(value) -> str | None:
    if isinstance(value, Mapping):
        if "__ndarray_file__" in value:
            return str(value["__ndarray_file__"])
        value = value.values()
    elif not isinstance(value, list):
        return None
    return next((found for found in map(_names_array_file, value) if found), None)


def _open_zip(data, assets) -> dict:
    """A model file together with its ``.npz`` files."""
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            entries = [entry for entry in archive.infolist()
                       if not entry.is_dir() and not entry.filename.startswith("__MACOSX/")]
            if sum(entry.file_size for entry in entries) > MAX_UNPACKED:
                raise DocumentError("This zip file is too large.")
            members = {PurePosixPath(entry.filename.replace("\\", "/")).name: entry for entry in entries}
            models = [name for name in members if name.lower().endswith((".json", ".yaml", ".yml"))]
            if len(models) != 1:
                raise DocumentError(f"The zip file must hold one model file (.json or .yaml) with its arrays (.npz); this one "
                                    f"holds {len(models)} model files.")
            contents = {name: archive.read(entry) for name, entry in members.items()
                        if name == models[0] or name.lower().endswith(".npz")}
        unpacked = 0
        for name, blob in contents.items():
            if name != models[0]:  # an .npz is a zip of its own, whose arrays may be compressed a thousandfold
                with zipfile.ZipFile(io.BytesIO(blob)) as arrays:
                    unpacked += sum(entry.file_size for entry in arrays.infolist())
        if unpacked > MAX_UNPACKED:
            raise DocumentError("The arrays in this zip file are too large.")
    except (zipfile.BadZipFile, NotImplementedError, RuntimeError, zlib.error) as error:
        raise DocumentError(f"The zip file cannot be read: {error}") from None
    model_name = models[0]
    content = _parse(model_name, contents[model_name].decode("utf-8-sig", errors="replace"))
    if isinstance(content, Mapping) and content.get("format") == FORMAT:
        return _open_project(content, assets)

    def load():
        with tempfile.TemporaryDirectory(prefix="biolgca-studio-") as folder:
            for name, blob in contents.items():
                (Path(folder) / name).write_bytes(blob)  # plain names: the folders of the zip are gone
            return _with_npz_cells(load_model_spec(Path(folder) / model_name), folder)

    return _document_of_model(model_name, load, assets)


def _with_npz_cells(spec: ModelSpec, folder) -> ModelSpec:
    """Initial cells of the initializer ``from_npz`` as an array: the document has no files next to it."""
    from dataclasses import replace

    initializer = spec.state.initializer
    if not initializer or initializer.get("name") != "from_npz":
        return spec
    parameters = dict(initializer.get("parameters") or {})
    name = PurePosixPath(str(parameters.get("path", "")).replace("\\", "/")).name
    path = Path(folder) / name
    if not name or not path.is_file():
        raise DocumentError(f"The model reads its initial cells from {name or 'a file'}, which is not in the zip file.")
    with np.load(path, allow_pickle=False) as archive:
        nodes = archive[parameters.get("key", "nodes")]
    return replace(spec, state=replace(spec.state, initializer=None, nodes=nodes))
