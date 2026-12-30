"""Initial cells and fields described in words: a disc of cells, a gradient, a vortex (docs/development/studio.md).

A pattern becomes a few lines of NumPy; those lines run to fill the lattice, and the Python script that the
interface exports shows the same ones, so both give the same arrays. The lines hold numbers only: every
value of a pattern passes through ``float`` or ``int`` before it is written into them.

Positions are fractions of the lattice from 0 to 1, lengths fractions of its shorter side. They are measured
in the plane, so a disc is round on hexagonal lattices, and across the edges of a periodic lattice.
"""

from __future__ import annotations

import math
import zlib
from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

VELOCITY_CHANNELS = {"lin": 2, "square": 4, "hex": 6, "cubic": 6, "moore": 26}
DEFAULT_DIMS = {"lin": (100,), "square": (50, 50), "hex": (50, 50), "cubic": (10, 10, 10), "moore": (10, 10, 10)}
SCALAR = ("constant", "gradient", "spot", "area", "noise", "stripes")
VECTOR = ("direction", "radial", "vortex")
MAX_NODES = 2 ** 24 - 1     # their numbers are exact in the single precision of a graphics card
MAX_CHANNELS = 600_000_000  # nodes x cell types x channels: beyond it one state alone fills most of a page's memory


class DocumentError(ValueError):
    """Something in a document that the user can put right; ``path`` says where, e.g. ``state.nodes.regions[1]``."""

    def __init__(self, message, path=None):
        super().__init__(message)
        self.path = path


@dataclass
class Lattice:
    """What the patterns need to know about the model."""

    geometry: str
    dims: tuple[int, ...]
    periodic: bool = True
    restchannels: int = 0
    volume_exclusion: bool = True
    n_species: int = 1
    capacity: int | None = None
    seed: int = 0
    species: list[str] = field(default_factory=list)

    @property
    def velocitychannels(self) -> int:
        return VELOCITY_CHANNELS[self.geometry]

    @property
    def K(self) -> int:
        return self.velocitychannels + self.restchannels

    @property
    def spacing(self) -> tuple[float, ...]:
        """Distance of the nodes along every axis: the rows of a hexagonal lattice are closer."""
        return (1.0, math.sqrt(3) / 2) if self.geometry == "hex" else (1.0,) * len(self.dims)

    @property
    def lengths(self) -> tuple[float, ...]:
        return tuple(size * step for size, step in zip(self.dims, self.spacing))


def lattice_of(model: Mapping, studio: Mapping | None = None, seed=None) -> Lattice:
    """The :class:`Lattice` of the ``model`` section of a document."""
    space, state = model.get("space"), model.get("state")
    for name, part in (("space", space), ("state", state)):
        if not isinstance(part, Mapping):
            raise DocumentError(f"The section “{name}” of the model is damaged. Open the file again or start from an example.",
                                name)
    geometry = str(space.get("geometry", "hex"))
    if geometry not in VELOCITY_CHANNELS:
        raise DocumentError(f"There is no lattice {geometry!r}; choose one of {', '.join(VELOCITY_CHANNELS)}.",
                            "space.geometry")
    dims = space.get("dims")
    if dims is None:
        dims = DEFAULT_DIMS[geometry]
    elif not isinstance(dims, (list, tuple)):
        dims = (dims,) * len(DEFAULT_DIMS[geometry])
    if len(dims) != len(DEFAULT_DIMS[geometry]):
        raise DocumentError(f"This lattice has {len(DEFAULT_DIMS[geometry])} axes, but {len(dims)} sizes are given.",
                            "space.dims")
    dims = tuple(_whole(size, "The size of the lattice", 1, "space.dims") for size in dims)
    identity, exclusion = bool(state.get("identity_based")), bool(state.get("volume_exclusion", True))
    # identity-based models without volume exclusion always have one rest channel
    rest = 1 if identity and not exclusion else _whole(state.get("restchannels") or 0, "The number of rest channels", 0,
                                                       "state.restchannels")
    n_species = 1 if identity else _whole(state.get("n_species") or 1, "The number of cell types", 1, "state.n_species")
    channels = VELOCITY_CHANNELS[geometry] + rest
    most = min(MAX_NODES, MAX_CHANNELS // (n_species * channels))
    if math.prod(dims) > most:  # told before any array is made
        if most < 100:
            raise DocumentError(f"{n_species:,} cell types and {rest:,} rest channels are too many. Lower these numbers.",
                                "state.restchannels" if rest > n_species else "state.n_species")
        raise DocumentError(f"This lattice is too large to watch: it has {math.prod(dims):,} nodes, and at most {most:,} are "
                            "possible here. Choose a smaller lattice, and run the large one with “biolgca run”.", "space.dims")
    if seed is None:
        seed = (model.get("time") or {}).get("seed")
    return Lattice(geometry, dims, space.get("boundary", "periodic") == "periodic", rest,
                   exclusion, n_species, None if identity else state.get("capacity"),
                   _whole(seed or 0, "The seed", 0, "time.seed"), _species_names(studio))


def _species_names(studio) -> list[str]:
    entries = studio.get("species") if isinstance(studio, Mapping) else None
    entries = entries if isinstance(entries, (list, tuple)) else ()
    return [str(entry.get("name") or "") if isinstance(entry, Mapping) else "" for entry in entries]


def _whole(value, what, least, path) -> int:
    """A whole number of the document, or an error that says what it must be."""
    try:
        number = int(value)
        if number != float(value) or number < least or isinstance(value, (bool, str)):
            raise ValueError
    except (TypeError, ValueError, OverflowError):
        raise DocumentError(f"{what} must be a whole number of at least {least}, not {str(value)[:40]}.", path) from None
    return number


# ------------------------------------------------------------------ from patterns to arrays

def fill(pattern: Mapping, lattice: Lattice, name: str, path: str):
    """The array (or, for ``constant``, the number) of a pattern. ``name`` is ``"cells"`` or that of the field."""
    if pattern.get("$pattern") == "constant":
        return _value(pattern, "value", 1.0, path)
    lines = coordinates(lattice) + (cell_lines(pattern, lattice, "result", path) if name == "cells"
                                    else field_lines(pattern, lattice, name, "result", path))
    return _run(lines, lattice)["result"]


def _run(lines, lattice) -> dict:
    namespace = {"np": np, "seed": lattice.seed}
    exec("\n".join(lines), namespace)  # noqa: S102 - lines of this module, with numbers of the document
    return namespace


_AXES = ("x", "y", "z")


def coordinates(lattice: Lattice) -> list[str]:
    """Lines that define ``x, y, z``, the node numbers, and ``X, Y, Z``, the positions in the plane or space."""
    d = len(lattice.dims)
    if d == 1:
        return [f"x = np.arange({lattice.dims[0]})", "X = x + 0.5  # position of the nodes"]
    names = ", ".join(_AXES[:d])
    lines = [f"{names} = np.indices({lattice.dims})"]
    if lattice.geometry == "hex":
        return [*lines, "X = x + 0.25 + 0.5 * (y % 2 == 0)  # every other row is shifted by half a node",
                "Y = (y + 0.5) * np.sqrt(3) / 2"]
    return [*lines, f"{names.upper()} = " + ", ".join(f"{axis} + 0.5" for axis in _AXES[:d]) + "  # position of the nodes"]


def _offsets(lattice, center) -> list[str]:
    """Lines for ``dx, dy, dz``, the way from a centre to every node."""
    lines = []
    for axis, length, fraction in zip(_AXES, lattice.lengths, center):
        middle = _round(fraction * length)
        if lattice.periodic:  # the shorter way around
            half = _round(length / 2)
            lines.append(f"d{axis} = (({axis.upper()} - {middle!r} + {half!r}) % {_round(length)!r}) - {half!r}")
        else:
            lines.append(f"d{axis} = {axis.upper()} - {middle!r}")
    return lines


def _squares(lattice) -> str:
    return " + ".join(f"d{axis}**2" for axis in _AXES[:len(lattice.dims)])


# ------------------------------------------------------------------ cells

def cell_lines(pattern: Mapping, lattice: Lattice, target: str = "nodes", path: str = "state.nodes") -> list[str]:
    """Lines that define ``target``, the initial state, after those of :func:`coordinates`."""
    kind = pattern.get("$pattern")
    if kind != "cells":
        raise DocumentError(f"{kind!r} is no pattern for cells; use 'cells'.", path)
    shape = lattice.dims + ((lattice.n_species, lattice.K) if lattice.n_species > 1 else (lattice.K,))
    seed = "0" if pattern.get("seedless") else "seed"
    lines = [f"rng = np.random.default_rng([{seed}, 1])",
             f"{target} = np.zeros({shape}, dtype={'bool' if lattice.volume_exclusion else 'int'})"]
    for index, region in enumerate(pattern.get("regions") or ()):
        lines += _region_lines(region, lattice, target, f"{path}.regions[{index}]")
    return lines


def _region_lines(region, lattice, target, path) -> list[str]:
    species = region.get("species") or 0
    if not 0 <= int(species) < lattice.n_species:
        raise DocumentError(f"A region of the starting cells holds cell type {int(species) + 1}, but the model has only "
                            f"{lattice.n_species}. Choose another type for it or remove it.", f"{path}.species")
    species = int(species)
    name = lattice.species[species] if species < len(lattice.species) and lattice.species[species] else "cells"
    density = _value(region, "density", 0.0, path)
    if density < 0:
        raise DocumentError("The number of cells per node cannot be negative.", f"{path}.density")
    selection, number = _channels(region.get("channels", "all"), lattice, path)
    if lattice.volume_exclusion and density > number * (1 + 1e-9):
        where = "" if region.get("channels", "all") == "all" else f" of the {_CHANNEL_WORDS.get(region['channels'], 'chosen')}"
        raise DocumentError(
            f"{density:g} {name} per node do not fit: with volume exclusion every channel holds one cell, and there "
            f"{'is' if number == 1 else 'are'} {number}{where} channel{'' if number == 1 else 's'}. Lower the number of "
            "cells, add rest channels, or allow any number of cells per channel.", f"{path}.density")
    if density == 0:
        return []
    shape, inside = _shape_lines(region, lattice, path)
    label = " ".join("".join(char if char.isprintable() else " " for char in name).split()) or "cells"  # a comment: one line
    lines = [f"# {label}: {density:g} per node{_SHAPE_WORDS[region.get('shape', 'everywhere')]}", *inside]
    index = f"{shape}, {f'{species}, ' if lattice.n_species > 1 else ''}{selection}"
    count = "inside.sum()" if shape == "inside" else math.prod(lattice.dims)
    size = f"({count}, {number})" if shape == "inside" else f"{(*lattice.dims, number)}"
    if region.get("exact") and density == int(density) and not (lattice.volume_exclusion and density >= number):
        return lines + _exact_lines(int(density), shape, index, count, selection, number, lattice, target)
    scattered = selection.startswith("[")  # NumPy would pair a list of channels with the nodes, so take them in turn
    if scattered:
        lines.append(f"for channel in {selection}:")
        index = index.replace(selection, "channel")
        size = f"{count}" if shape == "inside" else f"{lattice.dims}"
    start = "    " if scattered else ""
    if lattice.volume_exclusion:
        lines.append(f"{start}{target}[{index}] |= rng.random({size}) < {_round(min(density / number, 1.0))!r}")
        return lines
    capacity = int(lattice.capacity or lattice.K)
    if region.get("channels", "all") == "all" and lattice.restchannels and capacity > lattice.K:
        # as StateSpec.density does: the last rest channel gets the share of the capacity beyond the channels
        each = _round(density / capacity)
        mean = f"[{each!r}] * {number - 1} + [{_round(density / capacity * (capacity - lattice.K + 1))!r}]"
    else:
        mean = repr(_round(density / number))
    lines.append(f"{start}{target}[{index}] += rng.poisson({mean}, {size})")
    return lines


def _exact_lines(cells, shape, index, count, selection, number, lattice, target) -> list[str]:
    """Lines that put the same number of cells on every node, in channels drawn at random."""
    if lattice.volume_exclusion:
        size = f"({count}, {number})" if shape == "inside" else f"{(*lattice.dims, number)}"
        draw, add = f"rng.random({size}).argsort(axis=-1).argsort(axis=-1) < {cells}", "|="
    elif number == 1:
        return [f"{target}[{index}] += {cells}"]
    else:
        size = count if shape == "inside" else f"{lattice.dims}"
        draw, add = f"rng.multinomial({cells}, [1 / {number}] * {number}, size={size})", "+="
    if not selection.startswith("["):
        return [f"{target}[{index}] {add} {draw}"]
    return [f"drawn = {draw}", f"for place, channel in enumerate({selection}):",
            f"    {target}[{index.replace(selection, 'channel')}] {add} drawn[..., place]"]


_CHANNEL_WORDS = {"rest": "rest", "velocity": "velocity"}
_SHAPE_WORDS = {"everywhere": "", "disc": " in a disc", "rectangle": " in a rectangle"}


def _channels(channels, lattice, path) -> tuple[str, int]:
    """The channels as an index in Python, and how many they are."""
    v, K = lattice.velocitychannels, lattice.K
    if channels in ("all", None):
        return ":", K
    if channels == "velocity":
        return f":{v}", v
    if channels == "rest":
        if not lattice.restchannels:
            raise DocumentError("Some starting cells rest, but the lattice has no rest channels. Add a rest channel, or let "
                                "these cells move.", f"{path}.channels")
        return f"{v}:", K - v
    if isinstance(channels, (list, tuple)) and channels:
        indices = sorted({int(channel) for channel in channels})
        if 0 <= indices[0] and indices[-1] < K:
            if indices[-1] - indices[0] + 1 == len(indices):
                return f"{indices[0]}:{indices[-1] + 1}", len(indices)
            return repr(indices), len(indices)  # scattered channels: see _region_lines
    raise DocumentError(f"Channels are 'all', 'velocity', 'rest' or a list of numbers below {K}, not {channels!r}.",
                        f"{path}.channels")


def _shape_lines(region, lattice, path) -> tuple[str, list[str]]:
    """How to select the nodes of a region: an index, and the lines that define it."""
    shape = region.get("shape", "everywhere")
    if shape == "everywhere":
        return "...", []
    if shape == "disc":
        center = _position(region.get("center"), lattice, 0.5, f"{path}.center")
        radius = _value(region, "radius", 0.1, path) * min(lattice.lengths)
        lines = [*_offsets(lattice, center), f"inside = {_squares(lattice)} <= {_round(max(radius, 0.0))!r}**2"]
        found = _run([*coordinates(lattice), *lines, f"distance = {_squares(lattice)}"], lattice)
        if found["inside"].any():
            return "inside", lines
        nearest = np.unravel_index(int(np.argmin(found["distance"])), lattice.dims)  # smaller than a node: one node
        return "inside", [f"inside = np.zeros({lattice.dims}, dtype=bool)",
                          f"inside[{', '.join(str(int(i)) for i in nearest)}] = True"]
    if shape == "rectangle":
        low = _position(region.get("from"), lattice, 0.0, f"{path}.from")
        high = _position(region.get("to"), lattice, 1.0, f"{path}.to")
        inside = _box_lines(low, high, lattice.dims)
        return ("inside", [f"inside = {inside}"]) if inside else ("...", [])
    raise DocumentError(f"Unknown shape {shape!r} of an area of cells; use everywhere, disc or rectangle.", f"{path}.shape")


def _box_lines(low, high, dims) -> str:
    """The condition for the nodes between two corners; empty if that is every node."""
    parts = []
    for axis, size, a, b in zip(_AXES, dims, low, high):
        first, last = _range(min(a, b), max(a, b), size)
        if (first, last) != (0, size):
            parts.append(f"({first} <= {axis}) & ({axis} < {last})")
    return " & ".join(parts)


def _range(low, high, size) -> tuple[int, int]:
    """The nodes whose centres lie between two fractions of an axis; at least one."""
    first = min(max(math.ceil(low * size - 0.5 - 1e-9), 0), size - 1)
    return first, max(min(math.ceil(high * size - 0.5 - 1e-9), size), first + 1)


def equivalent_density(pattern: Mapping, lattice: Lattice, path: str = "state.nodes") -> float | None:
    """The ``StateSpec.density`` that describes the same initial state, or None if there is none."""
    regions = pattern.get("regions") or ()
    if pattern.get("seedless") or len(regions) != lattice.n_species or sorted(
            int(region.get("species") or 0) for region in regions) != list(range(lattice.n_species)):
        return None
    if any(region.get("shape", "everywhere") != "everywhere" or region.get("channels", "all") != "all" or region.get("exact")
           for region in regions):
        return None
    densities = {_value(region, "density", 0.0, path) for region in regions}
    if len(densities) != 1:
        return None
    density = densities.pop()
    fits = density >= 0 and (not lattice.volume_exclusion or density <= lattice.K)
    return density * lattice.n_species if fits else None  # what does not fit gets the message of cell_lines


# ------------------------------------------------------------------ fields

def field_lines(pattern: Mapping, lattice: Lattice, name: str, target: str, path: str) -> list[str]:
    """Lines that define ``target``, the values of a field, after those of :func:`coordinates`."""
    kind, dims, d = pattern.get("$pattern"), lattice.dims, len(lattice.dims)
    if kind == "constant":
        return [f"{target} = {_value(pattern, 'value', 1.0, path)!r}"]
    if kind == "gradient":
        axis = _axis(pattern, lattice, path)
        a, b = _value(pattern, "from", 0.0, path), _value(pattern, "to", 1.0, path)
        index = "" if d == 1 else "[" + ", ".join(":" if i == axis else "None" for i in range(d)) + "]"
        return [f"{target} = np.linspace({a!r}, {b!r}, {dims[axis]}){index} * np.ones({dims})"]
    if kind == "stripes":
        axis = _axis(pattern, lattice, path)
        period = _round(max(_value(pattern, "period", 0.25, path) * dims[axis], 1e-6))
        low, high = _value(pattern, "low", 0.0, path), _value(pattern, "high", 1.0, path)
        return [f"{target} = np.where(({_AXES[axis]} + 0.5) % {period!r} < {_round(period / 2)!r}, {high!r}, {low!r})"]
    if kind == "noise":
        mean, sd = _value(pattern, "mean", 1.0, path), max(_value(pattern, "sd", 0.1, path), 0.0)
        seed = "0" if pattern.get("seedless") else "seed"
        draw = f"np.random.default_rng([{seed}, {zlib.crc32(name.encode())}]).normal({mean!r}, {sd!r}, {dims})"
        return [f"{target} = np.clip({draw}, 0, None)" if mean >= 0 else f"{target} = {draw}"]
    if kind == "spot":
        center = _position(pattern.get("center"), lattice, 0.5, f"{path}.center")
        width = _round(max(_value(pattern, "width", 0.1, path) * min(lattice.lengths), 1e-3))
        height, base = _value(pattern, "height", 1.0, path), _value(pattern, "base", 0.0, path)
        start = f"{base!r} + " if base else ""
        return [*_offsets(lattice, center),
                f"{target} = {start}{height!r} * np.exp(-({_squares(lattice)}) / (2 * {width!r}**2))"]
    if kind == "area":
        center = _position(pattern.get("center"), lattice, 0.5, f"{path}.center")
        size = _position(pattern.get("size"), lattice, 1.0, f"{path}.size")
        inside = _box_lines([a - b / 2 for a, b in zip(center, size)], [a + b / 2 for a, b in zip(center, size)], dims)
        value, base = _value(pattern, "value", 1.0, path), _value(pattern, "base", 0.0, path)
        return [f"{target} = np.where({inside}, {value!r}, {base!r})" if inside else f"{target} = np.full({dims}, {value!r})"]
    if kind not in VECTOR:
        raise DocumentError(f"There is no pattern {kind!r} for fields; use {', '.join((*SCALAR, *VECTOR))}.", path)
    strength = _value(pattern, "strength", 1.0, path)
    if kind == "direction":
        angle = math.radians(_value(pattern, "angle", 0.0, path))
        vector = [round(strength * math.cos(angle), 12), round(strength * math.sin(angle), 12), 0.0][:d]
        return [f"{target} = np.full({(*dims, d)}, {[value + 0.0 for value in vector]})"]
    center = _position(pattern.get("center"), lattice, 0.5, f"{path}.center")
    if kind == "radial":
        parts = [f"d{axis}" for axis in _AXES[:d]]
    else:  # around the centre; in three dimensions around the vertical axis through it
        parts = ["-dy", "dx", "0 * dx"][:d] if d > 1 else ["0 * dx"]
    return [*_offsets(lattice, center), f"distance = np.maximum(np.sqrt({_squares(lattice)}), 1e-9)",
            f"{target} = {strength!r} * np.stack([{', '.join(parts)}], axis=-1) / distance[..., None]"]


def is_vector(pattern: Mapping) -> bool:
    return pattern.get("$pattern") in VECTOR


# ------------------------------------------------------------------ from arrays to patterns

def pattern_of_cells(nodes, lattice: Lattice) -> dict | None:
    """The pattern that gives exactly ``nodes`` for every seed, or None if there is none.

    With volume exclusion these are full channels in rectangles; without it, channels that hold the same number
    of cells at every node of a rectangle or disc.
    """
    nodes = np.asarray(nodes)
    v, K = lattice.velocitychannels, lattice.K
    if nodes.dtype.kind != ("b" if lattice.volume_exclusion else nodes.dtype.kind) or nodes.dtype.kind not in "biu" \
            or nodes.shape[-1] != K:
        return None
    counts = nodes if lattice.n_species > 1 else nodes[..., None, :]
    names = {tuple(range(K)): "all", tuple(range(v)): "velocity", tuple(range(v, K)): "rest"}
    regions = []
    for species in range(lattice.n_species):
        together: dict[tuple, list[int]] = {}  # the channels that are full in the same rectangle
        for channel in range(K):
            cells = counts[..., species, channel]
            if not cells.any():
                continue
            number, corners = int(cells.max()), _rectangle(cells > 0)
            if np.any(cells[cells > 0] != number):
                return None
            if lattice.volume_exclusion:
                if corners is None:
                    return None
                together.setdefault(corners, []).append(channel)
                continue
            shape = _box(*corners, lattice.dims) if corners else _disc(cells > 0, lattice)[0]
            regions.append({**shape, "species": species, "density": number, "exact": True,
                            "channels": names.get((channel,), [channel])})
        for (low, high), channels in together.items():
            regions.append({**_box(low, high, lattice.dims), "species": species, "density": len(channels),
                            "channels": names.get(tuple(channels), channels)})
    pattern = {"$pattern": "cells", "regions": regions}
    return pattern if 0 < len(regions) <= 6 and np.array_equal(fill(pattern, lattice, "cells", ""), nodes) else None


def _box(low, high, dims) -> dict:
    return {"shape": "rectangle", "from": [_round(a / size) for a, size in zip(low, dims)],
            "to": [_round(b / size) for b, size in zip(high, dims)]}


def _disc(occupied, lattice) -> tuple[dict, float]:
    """The disc that comes closest to these nodes, and the nodes that both have as a fraction of those that either has."""
    positions = _run(coordinates(lattice), lattice)
    positions = [positions[axis.upper()] for axis in _AXES[:len(lattice.dims)]]
    center = [float((axis[occupied].min() + axis[occupied].max()) / 2) for axis in positions]
    distance = np.sqrt(sum((axis - middle)**2 for axis, middle in zip(positions, center)))
    order = np.sort(distance, axis=None)
    number = int(occupied.sum())  # as many nodes as there are
    radius = (order[number - 1] + order[min(number, order.size - 1)]) / 2
    inside = distance <= radius
    return ({"shape": "disc", "center": [_round(a / length) for a, length in zip(center, lattice.lengths)],
             "radius": _round(radius / min(lattice.lengths))}, float((inside & occupied).sum() / (inside | occupied).sum()))


def similar_cells(nodes, lattice: Lattice) -> dict:
    """The pattern that comes close to given cells: a rectangle or disc for every group of occupied nodes.

    It takes their place on another lattice, for which the array does not fit. Cells that are scattered become one
    rectangle with their mean density.
    """
    nodes, v = np.asarray(nodes), lattice.velocitychannels
    counts = nodes if lattice.n_species > 1 else nodes[..., None, :]
    regions = []
    for species in range(lattice.n_species):
        cells = counts[..., species, :].astype(np.int64)
        total = cells.sum(-1)
        if not total.any():
            continue
        groups, number = ndimage.label(total > 0, structure=np.ones((3,) * len(lattice.dims)))
        for group in range(1, number + 1) if number <= 6 else (None,):
            occupied = total > 0 if group is None else groups == group
            corners = [(int(axis.min()), int(axis.max()) + 1) for axis in np.nonzero(occupied)]
            shape, size = _box(*zip(*corners), lattice.dims), math.prod(b - a for a, b in corners)
            if group is not None and occupied.sum() < 0.95 * size:
                disc, overlap = _disc(occupied, lattice)
                if overlap > occupied.sum() / size:
                    shape, size = disc, int(occupied.sum())
            used, here = cells[occupied], total[occupied]
            channels = "rest" if not used[:, :v].any() else "velocity" if not used[:, v:].any() else "all"
            region = {**shape, "species": species, "density": float(f"{here.sum() / size:.3g}"), "channels": channels}
            if group is not None and np.all(here == here[0]):
                region.update(density=int(here[0]), exact=True)
            regions.append(region)
    return {"$pattern": "cells", "regions": regions}


def similar_field(values, lattice: Lattice) -> dict | None:
    """The pattern that takes the place of given values on another lattice: an area of another value, or the mean."""
    values, d = np.asarray(values), len(lattice.dims)
    if values.dtype.kind not in "biuf" or not values.size or not np.all(np.isfinite(values)):
        return None
    if values.ndim > d:
        mean = [float(part) for part in values.reshape(-1, values.shape[-1]).mean(0)][:2] + [0.0]
        return {"$pattern": "direction", "angle": _round(math.degrees(math.atan2(mean[1], mean[0]))),
                "strength": _round(math.hypot(*mean[:2]))}
    low, high = float(values.min()), float(values.max())
    if low < high and np.all((values == low) | (values == high)):
        for value, base in ((high, low), (low, high)):
            corners = [(int(axis.min()), int(axis.max()) + 1) for axis in np.nonzero(values == value)]
            if np.sum(values == value) >= 0.7 * math.prod(b - a for a, b in corners) and any(
                    b - a < size for (a, b), size in zip(corners, lattice.dims)):
                return _area(corners, lattice.dims, value, base)
    return {"$pattern": "constant", "value": float(f"{values.mean():.4g}")}


def _area(corners, dims, value, base) -> dict:
    return {"$pattern": "area", "center": [_round((a + b) / 2 / size) for (a, b), size in zip(corners, dims)],
            "size": [_round((b - a) / size) for (a, b), size in zip(corners, dims)], "value": value, "base": base}


def _rectangle(occupied):
    """The corners of the rectangle that these nodes fill, () if there are none, None if they are no rectangle."""
    if not occupied.any():
        return ()
    where = np.nonzero(occupied)
    low, high = tuple(int(axis.min()) for axis in where), tuple(int(axis.max()) + 1 for axis in where)
    return (low, high) if occupied.sum() == math.prod(b - a for a, b in zip(low, high)) else None


def pattern_of_field(values, lattice: Lattice) -> dict | None:
    """The pattern ``constant``, ``gradient``, ``area`` or ``direction`` that gives exactly these values, or None."""
    values, dims = np.asarray(values), lattice.dims
    if values.dtype.kind not in "biuf" or not values.size:
        return None
    first, last = values[(0,) * len(dims)], values[(-1,) * len(dims)]
    if values.shape == dims:
        candidates = [{"$pattern": "constant", "value": float(first)}] if np.all(values == first) else [
            {"$pattern": "gradient", "axis": axis, "from": float(first), "to": float(last)} for axis in range(len(dims))]
        similar = similar_field(values, lattice)
        candidates += [similar] if similar and similar["$pattern"] == "area" else []
    elif values.shape == (*dims, len(dims)) and len(dims) == 2 and np.all(values == first):
        candidates = [{"$pattern": "direction", "angle": _round(math.degrees(math.atan2(first[1], first[0]))),
                       "strength": _round(math.hypot(*first))}]
    else:
        return None
    for pattern in candidates:
        if np.array_equal(np.broadcast_to(fill(pattern, lattice, "field", ""), values.shape), values):
            return pattern
    return None


# ------------------------------------------------------------------ values

def _round(value: float) -> float:
    """Lengths with the digits that matter, so that the lines stay readable."""
    return float(f"{float(value):.10g}")


def _value(mapping, key, default, path) -> float:
    value = mapping.get(key, default)
    try:
        value = float(default if value is None else value)
    except (TypeError, ValueError):
        raise DocumentError(f"“{key}” must be a number, not {value!r}.", f"{path}.{key}") from None
    if not math.isfinite(value):
        raise DocumentError(f"“{key}” must be a finite number.", f"{path}.{key}")
    return value


def _position(value, lattice, default, path) -> list[float]:
    """One fraction per axis; a number counts for all, and what is missing after a change of the lattice is filled in."""
    d = len(lattice.dims)
    values = [default] * d if value is None else [value] * d if isinstance(value, (int, float)) else list(value)
    values = (values + [default] * d)[:d]
    return [_value({"position": entry}, "position", default, path) for entry in values]


def _axis(pattern, lattice, path) -> int:
    axis = int(_value(pattern, "axis", 0, path))
    return axis if 0 <= axis < len(lattice.dims) else 0  # e.g. a gradient along y after a change to one dimension
