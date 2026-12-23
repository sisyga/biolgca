"""What a browser gets to see of a running model: binary frames and measurements per step."""

from __future__ import annotations

import json
import struct

import numpy as np


def channel_counts(lgca) -> np.ndarray:
    """Cells per channel of the interior, always with a species axis: ``dims + (n_species, K)``."""
    from ..explorer import _channel_counts

    counts = np.asarray(_channel_counts(lgca))
    return counts[..., None, :] if counts.ndim == len(lgca.dims) + 1 else counts


def _smallest(counts) -> np.ndarray:
    top = int(counts.max(initial=0))
    return counts.astype(np.uint8 if top < 256 else np.uint16 if top < 65536 else np.uint32, copy=False)


def pack(header: dict, arrays: dict[str, np.ndarray]) -> bytes:
    """A frame: header length, JSON header, arrays aligned to 8 bytes (docs/development/studio.md)."""
    described, chunks, offset = {}, [], 0
    for name, values in arrays.items():
        values = np.ascontiguousarray(values)
        entry = {"dtype": values.dtype.kind + str(values.dtype.itemsize), "shape": list(values.shape), "offset": offset}
        if values.dtype.kind == "f":
            finite = values[np.isfinite(values)]
            entry["min"], entry["max"] = (float(finite.min()), float(finite.max())) if finite.size else (0.0, 1.0)
        described[name] = entry
        data = values.astype(values.dtype.newbyteorder("<"), copy=False).tobytes()
        data += b"\0" * (-len(data) % 8)
        chunks.append(data)
        offset += len(data)
    text = json.dumps({**header, "arrays": described}, allow_nan=False).encode()
    text += b" " * (-(4 + len(text)) % 8)
    return b"".join([struct.pack("<I", len(text)), text, *chunks])


def frame_arrays(lgca, fields=(), traits=(), trait_values=None) -> dict[str, np.ndarray]:
    from ..lattice_state import LatticeState
    from ..plot_data import mean_trait

    arrays = {"counts": _smallest(channel_counts(lgca))}
    dims = tuple(lgca.dims)
    for name in fields:
        values = np.asarray(getattr(lgca, name), dtype=np.float32)
        arrays[f"field:{name}"] = values if values.shape[:len(dims)] == dims else values[lgca.nonborder]
    for name in traits:
        arrays[f"trait:{name}"] = np.asarray(mean_trait(lgca, name), dtype=np.float32)
    if trait_values is not None:
        arrays[f"trait_values:{trait_values}"] = np.asarray(LatticeState(lgca).cells[trait_values], dtype=np.float32)
    return arrays


def measure(lgca) -> dict[str, float]:
    """The measurements of one step, plotted over time."""
    counts = channel_counts(lgca)
    values = {"cells": int(counts.sum())}
    if counts.shape[-2] > 1:
        per_species = counts.sum(axis=tuple(range(counts.ndim - 2)) + (-1,))
        values.update({f"cells:{index}": int(number) for index, number in enumerate(per_species)})
    return values
