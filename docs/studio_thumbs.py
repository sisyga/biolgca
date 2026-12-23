"""Draw the pictures of the examples in the gallery of biolgca Studio (``lgca/studio/static/thumbs``).

Run it after an example was added or changed::

    uv run python docs/studio_thumbs.py                    # all examples
    uv run python docs/studio_thumbs.py example:alignment  # some of them
    uv run python docs/studio_thumbs.py --missing          # those without a picture

Every example runs for a while in the same :class:`~lgca.studio.session.Session` that the interface uses.
Cells are drawn as light on a dark field, a line of nodes (1D) as its history from top to bottom, and 3D
lattices as seen through. The pictures are small WebP files, so that the gallery works offline and at once.
"""

from __future__ import annotations

import json
import re
import struct
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

THUMBS = Path(__file__).resolve().parents[1] / "lgca" / "studio" / "static" / "thumbs"
WIDTH, HEIGHT, OVER = 480, 300, 2  # pixels of the picture; drawn larger by OVER
LIMIT = 12_000  # bytes
BACKGROUND = np.array([0x0A, 0x11, 0x16]) / 255
COLOURS = ["#3ddc84", "#ff5d73", "#5aa2ff", "#ffc845", "#d07bff", "#35d6e6", "#ff9a4d", "#b6e34b"]
# directions, anticlockwise from the right: the map "compass" of lgca/studio/static/js/view/colormaps.js
COMPASS = ["#f98f87", "#f69370", "#f0995b", "#e5a14b", "#d7aa42", "#c4b345", "#afbb52", "#96c166", "#79c77c", "#5aca94",
           "#37ccac", "#0dcbc3", "#00c8d8", "#2bc4ea", "#4ebdf7", "#6db6ff", "#88afff", "#a1a7ff", "#b7a0fb", "#ca99ef",
           "#db93de", "#e88fcb", "#f18db5", "#f78c9e"]
STEPS = {"example:contact_guidance": 30, "zoo:mutational_meltdown": 900}  # id: number of steps, where 100 (300 in 1D) do not show it
PATIENCE = 20  # seconds for one example: large models are drawn as far as they have come
FEW = 12  # so few cells are drawn with their tracks


def unpack(frame: bytes) -> tuple[int, np.ndarray]:
    """The number and the channel counts (``dims + (n_species, K)``) of a binary frame."""
    length, = struct.unpack_from("<I", frame)
    header = json.loads(frame[4:4 + length])
    entry = header["arrays"]["counts"]
    size = int(np.prod(entry["shape"]))
    counts = np.frombuffer(frame, dtype="<" + entry["dtype"], count=size, offset=4 + length + entry["offset"])
    return header["frame"], counts.reshape(entry["shape"])


def play(document: dict, assets, steps: int) -> tuple[dict, list[np.ndarray]]:
    """Run a document in a session; ``info`` and the counts at the start and after every step."""
    from lgca.studio.session import Session

    frames: list[np.ndarray] = []

    def receive(message):
        if isinstance(message, bytes):
            number, counts = unpack(message)
            frames.append(counts)
            session.handle({"type": "ack", "frame": number})

    session = Session(assets, receive)
    try:
        info = session.handle({"type": "sync", "document": document, "restart": True})["info"]
        chunk = 1 if is_line(info["dims"]) or frames[-1].sum() <= FEW else 10
        start = time.monotonic()
        for _ in range(0, steps, chunk):
            session.handle({"type": "step", "n": chunk})
            if time.monotonic() - start > PATIENCE:
                break
    finally:
        session.close()
    return info, frames


def is_line(dims) -> bool:
    """A line of nodes, or a strip that is hardly more: drawn over time."""
    return len(dims) == 1 or (len(dims) == 2 and dims[0] > 5 * dims[1])


def rgb(colour: str) -> np.ndarray:
    return np.array([int(colour[i:i + 2], 16) for i in (1, 3, 5)]) / 255


def positions(info: dict, counts: np.ndarray, history: list[np.ndarray]):
    """Place and number of the cells in every occupied channel: ``x, y (up), species, number``, and the size."""
    dims, directions = info["dims"], np.asarray(info["c"], dtype=float)
    if is_line(dims):  # time runs downwards
        across = tuple(range(1, len(dims))) + (-1,)
        counts = np.stack([frame.sum(axis=across) for frame in history])[:, :, :, None]
        moment, x, species, _ = np.nonzero(counts)
        return x + 0.5, len(history) - moment - 0.5, species, counts[moment, x, species, 0], (dims[0], len(history))
    if history[-1].sum() <= FEW:  # the tracks, brighter towards the present
        fade = np.linspace(0.15, 1, len(history)) ** 2
        counts = np.max([frame.sum(axis=-1, keepdims=True) * weight for frame, weight in zip(history, fade)], axis=0)
        directions = directions[:0]
    index = np.nonzero(counts)
    node, species, channel = index[:len(dims)], index[-2], index[-1]
    offset = np.zeros((counts.shape[-1], 3))
    offset[:len(directions), :len(dims)] = 0.27 * directions
    number = counts[index]
    x, y = node[0] + offset[channel, 0], node[1] + offset[channel, 1]
    if info["geometry"] == "hex":
        return (x + 0.5 * (node[1] % 2 == 0) + 0.25, (node[1] + 0.5) * np.sqrt(3) / 2 + offset[channel, 1], species, number,
                (dims[0] + 0.5, dims[1] * np.sqrt(3) / 2))
    if len(dims) == 3:  # seen a little from the side and from above
        a, e = 0.5, 0.36
        x, y, z = (axis - size / 2 + 0.5 for axis, size in zip((x, y, node[2] + offset[channel, 2]), dims))
        depth = -x * np.sin(a) + y * np.cos(a)
        wide, high = 1.5 * dims[0], 1.45 * dims[2]
        return (x * np.cos(a) + y * np.sin(a) + wide / 2, z * np.cos(e) + depth * np.sin(e) + high / 2, species,
                number * np.exp(-0.9 * (depth / dims[1] + 0.5)), (wide, high))
    return x + 0.5, y + 0.5, species, number, (dims[0], dims[1])


def frame_of(x, y, wide, high, flat):
    """The part of the lattice to show: where the cells are, with a margin, but not less than a few nodes."""
    ratio = WIDTH / HEIGHT
    if x.size == 0:
        return 0, wide, 0, high
    (left, right), (low, top) = np.percentile(x, [0.5, 99.5]), np.percentile(y, [0.5, 99.5])
    middle, across = (left + right) / 2, max(1.3 * (right - left) + 2, 16)
    if flat:
        across = min(across, wide)
        left = np.clip(middle - across / 2, 0, wide - across)
        return left, left + across, 0, high
    across = min(max(across, ratio * (1.3 * (top - low) + 2)), wide, ratio * high)
    left = np.clip(middle - across / 2, 0, wide - across)
    low = np.clip((low + top) / 2 - across / ratio / 2, 0, high - across / ratio)
    return left, left + across, low, low + across / ratio


def draw(info: dict, history: list[np.ndarray], colours: list[str], directed=False) -> Image.Image:
    """The picture; ``directed``: with colours for the direction of the flux, as the view shows it."""
    x, y, species, number, (wide, high) = positions(info, history[-1], history)
    layers, colours = history[-1].shape[-2], list(colours)
    if directed and len(info["dims"]) == 2 and not is_line(info["dims"]):
        counts, velocities = history[-1], np.asarray(info["c"], dtype=float)
        flux = counts.sum(axis=-2)[..., :len(velocities)] @ velocities
        node = np.nonzero(counts)[:2]
        layers = len(COMPASS)
        species = np.round(np.arctan2(flux[node][:, 1], flux[node][:, 0]) / (2 * np.pi) * layers).astype(int) % layers
        colours = COMPASS
    flat, solid = is_line(info["dims"]), len(info["dims"]) == 3
    left, right, low, top = frame_of(x, y, wide, high, flat)
    if solid:  # a volume is shown whole
        across = max(wide, high * WIDTH / HEIGHT)
        left, right = (wide - across) / 2, (wide + across) / 2
        low, top = (high - across * HEIGHT / WIDTH) / 2, (high + across * HEIGHT / WIDTH) / 2
    shape = (HEIGHT * OVER, WIDTH * OVER)
    scale_x, scale_y = shape[1] / (right - left), shape[0] / (top - low)
    column = np.round((x - left) * scale_x - 0.5).astype(int)
    row = np.round((top - y) * scale_y - 0.5).astype(int)
    seen = (column >= 0) & (column < shape[1]) & (row >= 0) & (row < shape[0])
    if number.size:  # expose for the crowded places
        number = number / max(1, np.percentile(number, 97))
    dim = 1.3 if flat else 0.8 if x.size > 0.6 * (right - left) * (top - low) else 0.6  # crowded lattices glow less
    light = np.zeros(shape + (3,))
    white = np.zeros(shape)
    size = (0.6 * scale_y, 0.42 * scale_x) if flat else (min(0.17 * scale_y, 9.0),) * 2
    size = tuple(max(1.3, axis) for axis in size)
    for index in range(layers):
        mine = seen & (species == index)
        cells = np.zeros(shape)
        np.add.at(cells, (row[mine], column[mine]), number[mine] ** (1.6 if flat else 0.7))
        area = 2 * np.pi * size[0] * size[1]
        core = gaussian_filter(cells, size) * area
        glow = gaussian_filter(cells, tuple(3.5 * axis for axis in size)) * area
        colour = rgb(colours[index % len(colours)])
        light += (1.15 * (1 - np.exp(-core * 1.6 / dim)) + 0.22 * (1 - np.exp(-0.3 * glow)))[..., None] * colour ** 1.25
        white += np.clip(core - 1.1, 0, 1.5) * 0.1  # crowded places turn white
    picture = np.clip(BACKGROUND + light + white[..., None], 0, 1)
    image = Image.fromarray((picture * 255).astype(np.uint8))
    return image.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)


def save(image: Image.Image, path: Path) -> int:
    """Save below the limit of bytes: less quality first, then fewer pixels."""
    for width in (WIDTH, 400, 320, 280, 240):
        smaller = image if width == WIDTH else image.resize((width, width * HEIGHT // WIDTH), Image.Resampling.LANCZOS)
        for quality in (80, 65, 50, 36, 24, 15):
            smaller.save(path, "WEBP", quality=quality, method=6)
            if path.stat().st_size <= LIMIT:
                return path.stat().st_size
    return path.stat().st_size


def main(arguments: list[str]) -> None:
    from lgca.studio.documents import AssetStore
    from lgca.studio.gallery import document as example
    from lgca.studio.gallery import gallery

    THUMBS.mkdir(exist_ok=True)
    chosen = [argument for argument in arguments if not argument.startswith("-")]
    for entry in gallery():
        identifier = entry["id"]
        path = THUMBS / (re.sub(r"[^\w.-]+", "-", identifier) + ".webp")
        if (chosen and identifier not in chosen) or ("--missing" in arguments and path.exists()):
            continue
        try:
            assets = AssetStore()
            document = example(identifier, assets)
            line = is_line(np.atleast_1d(document["model"]["space"]["dims"]))
            info, history = play(document, assets, STEPS.get(identifier, 300 if line else 100))
            species = document.get("studio", {}).get("species") or []
            colours = [entry.get("color", COLOURS[index]) for index, entry in enumerate(species)] or COLOURS
            directed = document.get("studio", {}).get("view", {}).get("mode") == "flux"
            size = save(draw(info, history, colours, directed), path)
            print(f"{identifier}: {info['geometry']} {info['dims']}, {int(history[-1].sum())} cells, {size} bytes")
        except Exception as error:  # noqa: BLE001 - one example that fails must not keep the others from their pictures
            print(f"{identifier}: no picture ({type(error).__name__}: {error})", file=sys.stderr)


if __name__ == "__main__":
    main(sys.argv[1:])
