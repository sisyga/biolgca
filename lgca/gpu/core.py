"""The cells and fields of a lattice on the graphics card, with the methods of ``lgca_core.Core`` that the engine uses."""

from __future__ import annotations

import time

import numpy as np

from .card import card
from .translate import (
    LARGEST_NODES,
    NOWHERE,
    PARAMETERS,
    Layout,
    Memory,
    UnsupportedError,
    classes,
    groups_of,
    translate,
)

__all__ = ["MOST", "TOO_MANY", "GpuCore"]

MOST = 2.0 ** 16  # cells that a channel may hold, so that sums over a node and its neighbours stay exact
TOO_MANY = 2 ** 31 - 1  # as in the compiled core
_RUNNING = 0xffffffff
_BATCH = 0.05  # seconds of steps that the card gets at once


class GpuCore:
    """See ``rust/src/lib.rs``. Arrays are kept here until a program runs, then they are on the card."""

    def __init__(self, nodes, channels, exclusion, identity=False):
        if identity:
            raise UnsupportedError("cells with labels and traits")
        if nodes >= LARGEST_NODES:
            raise UnsupportedError("a lattice of more than 16 million nodes")
        self.card = card()
        self.nodes, self.channels, self.exclusion = nodes, channels, exclusion
        self.tables, self.sizes, self.moves, self.programs = [], [], None, []
        self.memory = Memory()
        words = -(-channels // 32) if exclusion else channels
        self.words = words
        self.place_cells, self.place_next = self.memory.take(words * nodes), self.memory.take(words * nodes)
        self.scratch = self.memory.take(nodes // 128 + 256)
        self.places = []  # of the globals
        self.waiting = {}  # place -> words that the card does not have yet
        self.buffer, self.built = None, {}  # text of a shader -> pipeline
        self.per_step = 1e-3  # seconds, measured while it runs

    # ------------------------------------------------------------------------------------- arrays

    def _put(self, place, words):
        self.waiting[place] = np.ascontiguousarray(words)

    def _upload(self):
        """The buffer in its present size, with everything that is waiting."""
        size = 4 * self.memory.size
        if self.buffer is None or self.buffer.size < size:
            if size > self.card.largest:
                raise UnsupportedError("the lattice needs more memory in one piece than the graphics card gives")
            old, self.buffer, self.bound = self.buffer, self.card.buffer(size), None
            if old is not None:
                self.card.copy(old, self.buffer, old.size)
            else:
                self.clock, self.failed, self.params = self.card.buffer(8), self.card.buffer(4), None
        for place, words in self.waiting.items():
            self.card.write(self.buffer, 4 * place, words)
        self.waiting.clear()

    def _read(self, place, words, dtype):
        own = self.waiting.get(place)
        if own is not None:
            return own.view(dtype)[:words]
        if self.buffer is None:
            return np.zeros(words, dtype=dtype)
        return self.card.read(self.buffer, 4 * place, 4 * words).view(dtype)

    def set_flags(self, cells):
        cells = cells.reshape(self.channels, self.nodes)
        words = np.zeros((self.words, self.nodes), dtype=np.uint32)
        for channel in range(self.channels):
            words[channel // 32] |= cells[channel].astype(np.uint32) << np.uint32(channel % 32)
        self._put(self.place_cells, words.ravel())

    def set_cells(self, cells):
        if self.exclusion:
            return self.set_flags(np.asarray(cells))
        return self._put(self.place_cells, np.asarray(cells).astype(np.uint32))

    def cells(self):
        words = self._read(self.place_cells, self.words * self.nodes, np.uint32)
        if not self.exclusion:
            return words.astype(np.int32)
        words = words.reshape(self.words, self.nodes)
        return np.concatenate([(words[k // 32] >> np.uint32(k % 32) & np.uint32(1)).astype(np.uint8) for k in range(self.channels)])

    def measure(self):
        cells = self.cells().reshape(self.channels, self.nodes)
        return cells.sum(axis=1).astype(float), int(np.count_nonzero(cells.any(axis=0)))

    def add_global(self, size):
        if size == 0:
            raise UnsupportedError("cells with labels and traits")
        self.sizes.append(size)
        self.places.append(self.memory.take(size))
        return len(self.sizes) - 1

    def set_global(self, index, values):
        self._put(self.places[index], np.asarray(values).astype(np.float32))

    def global_values(self, index):
        return self._read(self.places[index], self.sizes[index], np.float32).astype(float)

    # ------------------------------------------------------------------------------------- the lattice

    def _classes(self, rows):
        table, number = classes(rows)
        place, class_at = self.memory.take(table.size), self.memory.take(self.nodes)
        self._put(place, np.ascontiguousarray(table.T).ravel().astype(np.uint32))
        self._put(class_at, number.astype(np.uint32))
        return place, class_at, len(rows)

    def add_table(self, directions, runs):
        rows = np.full((directions, self.nodes), NOWHERE, dtype=np.int64)
        for direction, to, start, length in runs:
            rows[direction, to:to + length] = (start - to) % 2 ** 32
        self.tables.append(self._classes(rows))
        return len(self.tables) - 1

    def set_moves(self, runs):
        """An entry is the channel of origin (127: none) and, 7 bits further, how far away its node is."""
        many = 1
        filled = np.zeros((self.channels, self.nodes), dtype=np.int8)
        rows = np.full((2, self.channels, self.nodes), 127, dtype=np.int64)
        for channel, to, origin, start, length in runs:
            part = slice(to, to + length)
            nth = int(filled[channel, part].max(initial=0))
            many = max(many, nth + 1)
            rows[nth, channel, part] = origin + (start - to) * 128
            filled[channel, part] += 1
        if self.channels >= 127:
            raise UnsupportedError("more than 126 channels")
        rows = rows[:many].transpose(1, 0, 2).reshape(self.channels * many, self.nodes) % 2 ** 32
        self.moves = (*self._classes(rows)[:2], many)

    # ------------------------------------------------------------------------------------- programs

    def add_program(self, stages, constants, registers, commits, sums, instead_of=None, finish=None):
        """Only notes the program: the propagation, which its shaders contain, is known when it runs."""
        program = {"stages": stages, "constants": constants, "commits": commits, "sums": sums, "shaders": {}}
        if instead_of is not None:
            self.programs[instead_of] = program
            return instead_of
        self.programs.append(program)
        self._shaders(program, False)  # raises UnsupportedError now rather than in a step
        return len(self.programs) - 1

    def _shaders(self, program, propagate):
        found = program["shaders"].get(propagate)
        if found is None:
            layout = Layout(self.nodes, self.channels, self.exclusion, self.place_cells, self.place_next, self.places, self.sizes,
                            MOST, TOO_MANY)
            found = program["shaders"][propagate] = translate(
                layout, self.tables, self.moves, self.scratch, program["stages"], program["constants"], program["commits"],
                program["sums"], propagate)
        return found

    def _pipelines(self, shaders):
        for own in shaders:
            if own.code not in self.built:
                self.built[own.code] = self.card.pipeline(own.code)
        return [(self.built[own.code], *groups_of(own.entries)) for own in shaders]

    def _parameters(self, seed, first, constants):
        words = np.empty(PARAMETERS + len(constants), dtype=np.uint32)
        words[:PARAMETERS] = 0x7f800000, seed & 0xffffffff, seed >> 32, first & 0xffffffff
        words[PARAMETERS:] = np.array(constants, dtype=np.float32).view(np.uint32)
        if self.params is None or self.params.size < words.nbytes:
            self.params, self.bound = self.card.buffer(max(words.nbytes, 256)), None
        self.card.write(self.params, 0, words)
        self.card.write(self.clock, 0, np.array([_RUNNING, 0], dtype=np.uint32))
        self.card.write(self.failed, 0, np.array([_RUNNING], dtype=np.uint32))
        if self.bound is None:
            self.bound = self.card.bind(self.buffer, self.clock, self.params, self.failed)

    def run_program(self, index, seed, first, steps, propagate, threads=1):
        """Up to ``steps`` time steps: how many were made, and the guard that stopped the run or -1."""
        program = self.programs[index]
        shaders = self._shaders(program, propagate)
        self._upload()
        pipelines = self._pipelines(shaders)
        self._parameters(int(seed), int(first), program["constants"])
        steps = min(steps, max(1, int(_BATCH / self.per_step)))
        started = time.perf_counter()
        self.card.run(pipelines, self.bound, steps)
        guard, done = self.card.read(self.clock, 0, 8).tolist()
        self.per_step = min(4 * self.per_step, max((time.perf_counter() - started) / steps, self.per_step / 4, 1e-6))
        return done, -1 if guard == _RUNNING else guard


class Snapshot:
    """A copy of the cells and of some globals, in the memory of the computer."""

    def take(self, core, places):
        size = core.words * core.nodes
        self.kept = [(core.place_cells, core._read(core.place_cells, size, np.uint32).copy())]
        self.kept += [(core.places[k], core._read(core.places[k], core.sizes[k], np.uint32).copy()) for k in places]

    def restore(self, core):
        for place, words in self.kept:
            core._put(place, words)
