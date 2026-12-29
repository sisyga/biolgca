"""Named, pure-data initial-condition presets for ModelSpec runs."""

from __future__ import annotations

import contextvars
import io
import zipfile
import zlib
from contextlib import contextmanager
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Mapping

import numpy as np
from .base import _validate_count_nodes


__all__ = ["apply_initializer", "list_initializers", "resolve_resource_path"]

# files that a sweep read once before its runs, by resolved path: every run starts from the same input even
# if a file changes during the sweep (lgca.study.sweep sets it around each run)
_PRELOADED: contextvars.ContextVar = contextvars.ContextVar("lgca_preloaded_inputs", default=None)


def list_initializers() -> tuple[str, ...]:
    """Return the initializer names available to portable model files."""

    return tuple(sorted(_INITIALIZERS))


def apply_initializer(
    lgca,
    declaration: Mapping[str, Any],
    *,
    resource_base: str | Path | None = None,
    trusted_paths: bool = False,
) -> dict[str, str]:
    """Apply one validated initializer declaration to an LGCA instance.

    Returns the files it read, as given, with the SHA-256 hash of what was read.
    """

    if not isinstance(declaration, Mapping):
        raise ValueError("model.state.initializer must be a mapping")
    name = declaration.get("name")
    try:
        initializer = _INITIALIZERS[name]
    except (KeyError, TypeError) as exc:
        valid = ", ".join(list_initializers())
        raise ValueError(
            f"model.state.initializer.name must be one of: {valid}"
        ) from exc
    unknown = sorted((key for key in declaration if key not in ("name", "parameters")), key=str)
    if unknown:
        raise ValueError(f"model.state.initializer has unknown keys {unknown}; it has a 'name' and "
                         f"'parameters', and the parameters of {name!r} go into 'parameters'")
    parameters = declaration.get("parameters", {})
    if not isinstance(parameters, Mapping):
        raise ValueError("model.state.initializer.parameters must be a mapping")
    return initializer(
        lgca,
        dict(parameters),
        resource_base=resource_base,
        trusted_paths=trusted_paths,
    ) or {}


def resolve_resource_path(
    path: str | Path,
    *,
    resource_base: str | Path | None,
    trusted_paths: bool = False,
) -> Path:
    """The file of an initializer, e.g. ``from_npz``.

    Without ``resource_base`` (a model made in Python), the path is found as
    :func:`numpy.load` finds it: relative to the working directory, or
    absolute. With ``resource_base`` (the directory of a model file, as
    ``biolgca`` passes it), it must be relative and stay inside that
    directory, so that a model file from elsewhere reads no other files,
    unless ``trusted_paths=True``.
    """

    raw = Path(path)
    portable_paths = (PurePosixPath(path), PureWindowsPath(path))
    if resource_base is None:
        return raw.resolve()
    base = Path(resource_base).resolve()
    if not trusted_paths and any(
        candidate.anchor or ".." in candidate.parts for candidate in portable_paths
    ):
        raise ValueError(
            "Initializer resource paths must be relative and may not contain '..'; "
            "use trusted_paths=True (CLI: --trusted-paths) only for trusted local models."
        )
    resolved = raw.resolve() if raw.is_absolute() else (base / raw).resolve()
    if not trusted_paths and not resolved.is_relative_to(base):
        raise ValueError(
            "Initializer resource path escapes the model directory; use "
            "trusted_paths=True (CLI: --trusted-paths) only for trusted local models."
        )
    return resolved


def _region_initializer(lgca, parameters, **_) -> None:
    allowed = {"placement", "extent", "density"}
    _reject_unknown(parameters, allowed, "region")
    placement = parameters.get("placement", "center")
    if placement not in {"center", "left", "corner"}:
        raise ValueError("region placement must be 'center', 'left', or 'corner'")
    if "extent" not in parameters:
        raise ValueError("region extent is required")
    extent = _normalize_extent(parameters["extent"], tuple(lgca.dims))
    density = parameters.get("density", 1.0)
    if (
        isinstance(density, bool)
        or np.asarray(density).ndim != 0
        or not np.isfinite(float(density))
        or float(density) < 0
    ):
        raise ValueError("region density must be a finite non-negative scalar")

    starts = [(dim - width) // 2 for dim, width in zip(lgca.dims, extent)]
    if placement in {"left", "corner"}:
        starts[0] = 0
    if placement == "corner":
        starts = [0] * len(extent)
    region = tuple(slice(start, start + width) for start, width in zip(starts, extent))
    mask = np.zeros(tuple(lgca.dims), dtype=bool)
    mask[region] = True

    lgca.random_reset(float(density))
    outside = tuple(axis[~mask] for axis in lgca.nonborder)
    if lgca.nodes.dtype == object:
        for coord in np.argwhere(~mask):
            logical_coord = tuple(coord)
            array_coord = tuple(axis[logical_coord] for axis in lgca.nonborder)
            node = lgca.nodes[array_coord]
            for channel in range(node.shape[-1]):
                node[channel] = []
    else:
        lgca.nodes[outside] = 0
    if not hasattr(lgca, "props"):
        lgca.apply_boundaries()
        lgca.update_dynamic_fields()
        return
    # identity-based: the cells of the region get the first labels, along the lattice, and their own traits
    interior = lgca.nodes[lgca.nonborder]
    if interior.dtype == object:
        interior = lgca.convert_int_to_ib(lgca.length_checker(interior).astype(int))
    else:
        interior = lgca.convert_bool_to_ib(interior > 0)
    lgca.nodes[lgca.nonborder] = interior
    lgca.apply_boundaries()  # before the labels are counted: the ghost nodes hold cells of the full lattice
    lgca.calc_max_label()
    lgca._cells_replaced()


@contextmanager
def _npz_errors(path):
    """Name the file if numpy cannot read it as NPZ, e.g. because it is damaged; numpy names only the problem.

    numpy reads the arrays of the file when they are used: put that inside as well.
    """
    try:
        yield
    except (zipfile.BadZipFile, zlib.error, EOFError, ValueError) as exc:
        raise ValueError(f"cannot read {path} as an NPZ file (is it damaged or incomplete?): {exc}") from exc


def _from_npz_initializer(
    lgca,
    parameters,
    *,
    resource_base,
    trusted_paths,
) -> None:
    allowed = {"path", "key"}
    _reject_unknown(parameters, allowed, "from_npz")
    if "path" not in parameters:
        raise ValueError("from_npz path is required")
    if hasattr(lgca, "props"):
        raise ValueError(
            "from_npz does not yet support identity-based states because particle "
            "properties must be restored together with labels"
        )
    path = resolve_resource_path(
        parameters["path"],
        resource_base=resource_base,
        trusted_paths=trusted_paths,
    )
    key = parameters.get("key", "nodes")
    if not isinstance(key, str):
        raise ValueError("from_npz key must be a string")
    preloaded = _PRELOADED.get()
    data = None if preloaded is None else preloaded.get(str(path))
    if data is None:
        if not path.is_file():
            where = ("relative paths are found from the working directory, as with np.load; for a model "
                     "file, pass resource_base=its directory" if resource_base is None
                     else f"relative paths are found from {Path(resource_base).resolve()}")
            raise FileNotFoundError(f"Initializer NPZ file not found: {path} ({where})")
        data = path.read_bytes()  # read once: the hash describes what the model starts from
    with _npz_errors(path):
        archive = np.load(io.BytesIO(data), allow_pickle=False)
    with archive:
        if key not in {*archive.files, *archive.zip.namelist()}:  # `key in archive` reads the array in NumPy 1.24
            raise ValueError(f"Initializer NPZ file has no array {key!r}")
        with _npz_errors(path):
            nodes = np.asarray(archive[key])
    expected = lgca.nodes[lgca.nonborder].shape
    if nodes.shape != expected:
        raise ValueError(
            f"Initializer nodes have shape {nodes.shape}, expected {expected}"
        )
    _validate_node_values(nodes, lgca.nodes.dtype)
    lgca.nodes[lgca.nonborder] = nodes.astype(lgca.nodes.dtype, copy=False)
    lgca.apply_boundaries()
    lgca.update_dynamic_fields()
    from .provenance import sha256

    return {str(parameters["path"]): sha256(data)}


def _normalize_extent(value, dims: tuple[int, ...]) -> tuple[int, ...]:
    if isinstance(value, bool):
        raise ValueError("region extent must contain positive integers")
    if np.asarray(value).ndim == 0:
        values = (value,) * len(dims)
    else:
        values = tuple(value)
    if len(values) != len(dims):
        raise ValueError(f"region extent must have {len(dims)} values")
    if any(
        isinstance(width, bool) or int(width) != width or not 0 < int(width) <= dim
        for width, dim in zip(values, dims)
    ):
        raise ValueError(f"region extent must contain positive integers within {dims}")
    return tuple(int(width) for width in values)


def _validate_node_values(nodes: np.ndarray, target_dtype) -> None:
    if np.dtype(target_dtype) == np.dtype(bool):
        if not np.all((nodes == 0) | (nodes == 1)):
            raise ValueError("Volume-exclusion NPZ nodes must contain only 0 or 1")
        return
    _validate_count_nodes(nodes)


def _reject_unknown(parameters, allowed, name: str) -> None:
    unknown = sorted(set(parameters) - set(allowed))
    if unknown:
        raise ValueError(f"{name} initializer has unknown parameters: {unknown}; it takes: {', '.join(sorted(allowed))}")


_INITIALIZERS = {
    "region": _region_initializer,
    "from_npz": _from_npz_initializer,
}
