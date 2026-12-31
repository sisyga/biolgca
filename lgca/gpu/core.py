"""The cells and fields of a lattice on the graphics card, with the methods of ``lgca_core.Core`` that the engine uses."""

from __future__ import annotations

import contextlib
import math
import time
from dataclasses import dataclass

import numpy as np

from .card import card
from .cells import FULL, LOG_FULL, CellList
from .translate import (
    LARGEST_NODES,
    PARAMETERS,
    Layout,
    Memory,
    UnsupportedError,
    check,
    classes,
    commits_of,
    groups_of,
    keep,
    stages_of,
)
from .views import ROWS, Tally, picture

__all__ = ["MOST", "TOO_MANY", "GpuCore", "Part", "Snapshot"]

MOST = 2.0 ** 16  # cells that a channel may hold, so that sums over a node and its neighbours stay exact
TOO_MANY = 2 ** 31 - 1  # as in the compiled core
_RUNNING = 0xffffffff
_BATCH = 0.05  # seconds of steps that the card gets at once


@dataclass
class Part:
    """What a step does, one after the other: a recorded program, or the solver of equations."""

    program: int = -1
    seed: int = 0
    propagate: bool = False
    solver: object = None


class GpuCore:
    """See ``rust/src/lib.rs``. Arrays are kept here until a program runs, then they are on the card."""

    def __init__(self, nodes, channels, exclusion, identity=False):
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
        self.held, self.holding = {}, False  # see hold
        self.steps, self.copies = {}, {}  # shaders of a step; place -> place of its copy
        self.buffer, self.built = None, {}  # text of a shader -> pipeline
        self.patience = math.inf  # seconds that the driver may take for new shaders
        self.doubt = None  # called before new shaders are translated; it may raise an exception instead
        self.per_step = max(1e-3, 2e-8 * nodes)  # seconds, measured while it runs; too few would keep the card busy for so
        # long at first that the system takes it for broken
        self.tally, self.rows = None, []  # sums after every step, see watch
        self.pictures, self.size = {}, 8  # shaders of pictures; bits of a number in the last one
        self.most, self.columns, self.lossy, self.nothing = MOST, {}, False, None
        self.list = CellList(self) if identity else None  # individual cells

    # ------------------------------------------------------------------------------------- arrays

    def _put(self, place, words):
        self.waiting[place] = np.ascontiguousarray(words)

    def __del__(self):
        own = [getattr(self, name, None) for name in ("buffer", "clock", "failed", "params", "nothing")]
        for own in (*own, getattr(getattr(self, "list", None), "buffer", None)):
            if own is not None:
                own.destroy()  # the memory of the card, without waiting until JavaScript or wgpu clean up

    def _upload(self):
        """The buffer in its present size, with everything that is waiting."""
        size = 4 * self.memory.size
        if self.buffer is None or self.buffer.size < size:
            if size > self.card.largest:
                raise UnsupportedError(f"a model that needs {size / 1e9:.1f} GB in one piece; it gives {self.card.largest / 1e9:.1f} GB")
            old, self.buffer, self.bound = self.buffer, self.card.buffer(size), None
            if old is not None:
                self.card.copy(old, self.buffer, (0, 0, old.size))
                old.destroy()
            else:
                self.clock, self.failed, self.params = self.card.buffer(12), self.card.buffer(4), None
        for place, words in self.waiting.items():
            self.card.write(self.buffer, 4 * place, words)
        self.waiting.clear()
        if self.list is not None:
            self.list.upload()

    def _bind(self):
        if self.bound is None:
            if self.list is None and self.nothing is None:
                self.nothing = self.card.buffer(4)
            own = self.nothing if self.list is None else self.list.buffer
            self.bound = self.card.bind(self.buffer, self.clock, self.params, self.failed, own)

    def _read(self, place, words, dtype):
        own = self.waiting.get(place)
        if own is not None:
            return own.view(dtype)[:words]
        if self.buffer is None:
            return np.zeros(words, dtype=dtype)
        return self.ask(self.buffer, 4 * place, 4 * words).view(dtype)

    def ask(self, buffer, at, size):
        """What the card has there; if :meth:`hold` has asked for it before, without the card."""
        key = id(buffer), at, size
        words = self.held.pop(key, None)
        if words is None:
            words = self.card.read(buffer, at, size)
            if self.holding:
                self.held[key] = words
        return words

    @contextlib.contextmanager
    def hold(self, indices):
        """With all cells and these globals here already: if the card breaks off, it does so before anything uses them."""
        self.holding = True
        try:
            if self.list is None:
                self._read(self.place_cells, self.words * self.nodes, np.uint32)
            else:
                self.list.ask_for_all()
            for index in indices:
                self._read(self.places[index], self.sizes[index], np.float32)
            self.holding = False
            yield
        finally:
            self.holding, self.held = False, {}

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
        self.sizes.append(size)
        self.places.append(self.memory.take(size) if size else None)
        if size == 0:
            self.columns[len(self.sizes) - 1] = self.list.column()
        return len(self.sizes) - 1

    def set_global(self, index, values):
        self._put(self.places[index], np.asarray(values).astype(np.float32))

    def global_values(self, index):
        return self._read(self.places[index], self.sizes[index], np.float32).astype(float)

    # ------------------------------------------------------------------------------------- the lattice

    # Every node has a class, and a table says for the classes where their cells and neighbours are. ``rows`` are the
    # columns of this table for the nodes of a small lattice; ``number`` says which of them stands for a node.

    def _classes(self, rows, number):
        table, kind = classes(rows.astype(np.uint32))
        place, class_at = self.memory.take(table.size), self.memory.take(self.nodes)
        self._put(place, np.ascontiguousarray(table.T).ravel())
        self._put(class_at, kind.astype(np.uint32)[number])
        return place, class_at

    def add_table(self, away, number):
        """The distances to the neighbours, one row per direction; ``NOWHERE``: none."""
        self.tables.append((*self._classes(away % 2 ** 32, number), len(away)))
        return len(self.tables) - 1

    def set_moves(self, origin, away, number):
        """The channels of origin, -1 for none, and how far away their nodes are: ``(ways per channel, channels, nodes)``."""
        if self.channels >= 127:
            raise UnsupportedError("more than 126 channels")
        # an entry is the channel of origin (127: none) and, 7 bits further, how far away its node is
        rows = np.where(origin >= 0, (origin + away * 128) % 2 ** 32, 127).swapaxes(0, 1).reshape(-1, origin.shape[-1])
        self.moves = (*self._classes(rows, number), len(origin))

    # ------------------------------------------------------------------------------------- programs

    def add_program(self, stages, constants, registers, commits, sums, instead_of=None, finish=None):
        """Only notes the program: its shaders depend on where it runs."""
        program = {"stages": stages, "constants": constants, "commits": commits, "sums": sums, "finish": finish}
        if instead_of is not None:
            self.programs[instead_of] = program
            self.steps = {key: own for key, own in self.steps.items() if all(part[0] != instead_of for part in key)}
            return instead_of
        self.programs.append(program)
        return len(self.programs) - 1

    def _step(self, parts):
        """The shaders of a step of these parts, and the places of the copy that it keeps of the state."""
        layout = Layout(self.nodes, self.channels, self.exclusion, self.place_cells, self.place_next, self.places, self.sizes,
                        MOST, TOO_MANY, self.columns, self.list)
        passes, block, whole = [], 0, []
        for number, part in enumerate(parts):
            if part.solver is not None:
                (own, after), constants = part.solver.passes(layout, self.scratch, block), ()
                changed = part.solver.changed
            else:
                program = self.programs[part.program]
                constants, stages, commits = program["constants"], program["stages"], program["commits"]
                own = stages_of(layout, self.tables, self.scratch, stages, constants, program["sums"], block)
                finish = program["finish"]
                if finish is not None:
                    own += self.list.leave(layout, finish)
                after = commits_of(layout, self.moves, stages, commits, part.propagate, finish)
                changed = [to for at, to in commits if at != to and self.sizes[to] > 1]
            noted = check(own, number, number == len(parts) - 1)
            passes += [*own, *([noted] if noted else ()), *after]
            block += PARAMETERS + len(constants)
            whole += changed
        copies = []
        if len(parts) > 1:  # a later part may fail after an earlier one has changed the state
            places = [self.place_cells + word * self.nodes for word in range(self.words)]
            places += [self.places[index] for index in dict.fromkeys(whole)]
            for place in places:
                if place not in self.copies:
                    self.copies[place] = self.memory.take(self.nodes)
            copies = [(place, self.copies[place]) for place in places]
            passes.insert(0, keep(layout, copies))
            if self.list is not None:
                passes[1:1] = self.list.keep()
        if self.tally is not None:
            passes += self.tally.passes(layout)
        return passes, copies

    # ------------------------------------------------------------------------------------- to look at

    def watch(self, fields, traits=None):
        """From now on, keep the sums over the lattice after every step in ``rows``, also of these globals and traits of the
        cells (name -> index); None: no more."""
        if self.list is not None and traits and "family" in traits and self.list.unseen():
            self.steps = {}
        now = None if self.tally is None else (self.tally.names, self.tally.traits)
        if (None if fields is None else (tuple(fields), dict(traits or {}))) != now:
            self.tally, self.steps = None if fields is None else Tally(self, fields, traits), {}

    def picture(self, dims, fields=(), traits=()):
        """The cells, some globals and means of traits of the present state, node after node in the order of NumPy, as in
        :func:`lgca.gpu.views.picture`: the cells, whether a number holds all channels of a node, and the fields."""
        whole = self.exclusion and self.channels <= 32
        layout, places = self._nodes_only(self.place_cells), tuple(self.places[index] for index in fields)
        many = len(places) + len(traits)
        while True:
            size = min(size for size in (8, 16, 32) if size >= self.channels) if whole else self.size
            key = size, places, tuple(traits)
            if key not in self.pictures:
                most = self.nodes * (1 + many) if whole else -(-self.nodes * self.channels * size // 32) + self.nodes * many
                to = self.memory.take(most)
                self.pictures[key] = (to, *picture(layout, dims, to, size, places, traits, self.list))
            to, passes, words = self.pictures[key]
            self._upload()
            if self.params is None:
                self.params = self.card.buffer(256)
            self._start_clock()
            self._bind()
            self.card.run(self._pipelines(passes), self.bound, 1)
            if whole or self.exclusion or size == 32:
                own = self.card.read(self.buffer, 4 * to, 4 * words)
            else:
                own, failed = self.card.read_all((self.buffer, 4 * to, 4 * words), (self.failed, 0, 4))
                if failed[0] != _RUNNING:
                    self.size *= 2
                    continue
            count = self.nodes if whole else self.nodes * self.channels
            cells = own[:words - many * self.nodes].view(f"u{size // 8}")[:count]
            values = own[words - many * self.nodes:].view(np.float32).reshape(many, self.nodes)
            return cells, whole, values

    # ------------------------------------------------------------------------------------- steps

    def _pipelines(self, shaders):
        new = list(dict.fromkeys(own.code for own in shaders if own.code not in self.built))
        if new:
            if self.doubt is not None:
                doubt, self.doubt = self.doubt, None
                doubt()
            self.built.update(zip(new, self.card.pipelines(new, self.patience)))
        return [(self.built[own.code], *groups_of(-(-self.list.length // own.entries[1]) if isinstance(own.entries, tuple) else own.entries))
                for own in shaders]

    def _parameters(self, parts, first):
        blocks = []
        for part in parts:
            seed = int(part.seed)
            blocks.append(np.array([0x7f800000, seed & 0xffffffff, seed >> 32, first & 0xffffffff], dtype=np.uint32))
            if part.solver is None:
                blocks.append(np.array(self.programs[part.program]["constants"], dtype=np.float32).view(np.uint32))
        words = np.concatenate(blocks)
        if self.params is None or self.params.size < words.nbytes:
            self.params, self.bound = self.card.buffer(max(words.nbytes, 256)), None
        self.card.write(self.params, 0, words)
        self._start_clock()
        self._bind()

    def _start_clock(self):
        self.card.write(self.clock, 0, np.array([_RUNNING, 0, 0], dtype=np.uint32))
        self.card.write(self.failed, 0, np.array([_RUNNING], dtype=np.uint32))

    def run(self, parts, first, steps):
        """Up to ``steps`` time steps: how many were made, and the part and guard that stopped the run, or -1, -1."""
        key = tuple((part.program, part.propagate, id(part.solver)) for part in parts)
        if key not in self.steps:
            self.steps[key] = self._step(parts)
        passes, copies = self.steps[key]
        self._upload()
        if self.list is not None:
            self.list.begin()
        pipelines = self._pipelines(passes)
        self._parameters(parts, int(first))
        steps = min(steps, max(1, int(_BATCH / self.per_step)), ROWS if self.tally is not None else steps)
        started = time.perf_counter()
        self.card.run(pipelines, self.bound, steps)
        if self.tally is None:
            clock = self.card.read(self.clock, 0, 12)
        else:
            clock, rows = self.card.read_all((self.clock, 0, 12), (self.buffer, 4 * self.tally.at, 4 * steps * self.tally.width))
            self.rows.append((int(first), self.tally.names, self.tally.read(rows[:int(clock[1]) * self.tally.width], self.channels)))
        guard, done, part = clock.tolist()
        if self.list is not None:
            self.list.fresh, self.list.labels = False, None
        self.per_step = min(4 * self.per_step, max((time.perf_counter() - started) / steps, self.per_step / 4, 1e-6))
        if guard == _RUNNING:
            return done, -1, -1
        if copies:
            self._start_clock()
            back = [] if self.list is None else self.list.keep(back=True)
            self.card.run(self._pipelines([keep(self._nodes_only(), copies, back=True), *back]), self.bound, 1)
        if guard == FULL:
            self.list.grow()
        elif guard == LOG_FULL:
            self.ancestors.append(self.list.new_ancestors())
        if guard in (FULL, LOG_FULL):  # the step begins again
            return done, -1, -1
        return done, part, guard

    def _nodes_only(self, cells=0):
        return Layout(self.nodes, self.channels, self.exclusion, cells, 0, [], [], MOST, TOO_MANY)

    def run_program(self, index, seed, first, steps, propagate, threads=1):
        """As in the compiled core: how many steps were made, and the guard that stopped the run or -1."""
        done, _, guard = self.run([Part(index, seed, propagate)], first, steps)
        return done, guard


    # ------------------------------------------------------------------------------------- individual cells

    def set_destinations(self, channel, node, away, number):
        """The channel (-1: beyond the lattice) and node to which cells of every channel and node of a small lattice move,
        and how far away that is."""
        self.lossy, ways = bool((channel < 0).any()), []
        for k in range(self.channels):  # who arrives in this channel
            origin, of = np.nonzero(channel == k)
            to = node[origin, of]
            order = np.argsort(to, kind="stable")
            origin, of, to = origin[order], of[order], to[order]
            nth = np.arange(len(to)) - np.searchsorted(to, to)
            own = np.full((2, int(nth.max(initial=0)) + 1, channel.shape[1]), -1, dtype=np.int64)  # int has 32 bits in the browser
            own[:, nth, to] = origin, -away[origin, of]
            ways.append(own)
        found = np.full((2, max(own.shape[1] for own in ways), *channel.shape), -1, dtype=np.int64)
        for k, own in enumerate(ways):
            found[:, :own.shape[1], k] = own
        self.set_moves(*found, number)
        self.ancestors = []

    def set_table(self, slots, labels, count, families):
        self.list.set_table(slots, labels, count, families)
        self.ancestors = []

    def table(self):
        return self.list.table()

    def add_trait(self):
        self.steps = {}  # the end of a step takes all traits along
        return self.list.add_trait()

    def set_trait(self, index, values):
        self.list.set_trait(index, values)

    def new_ancestors(self):
        found, self.ancestors = [*self.ancestors, self.list.new_ancestors()], []
        return np.concatenate(found)

    def counters(self):
        head = self.list.read_head()
        return int(head[2]), int(head[3])


class Snapshot:
    """A copy of the cells and of some globals, in the memory of the computer."""

    def take(self, core, places):
        size = core.words * core.nodes
        self.kept = [(core.place_cells, core._read(core.place_cells, size, np.uint32).copy())]
        self.kept += [(core.places[k], core._read(core.places[k], core.sizes[k], np.uint32).copy()) for k in places]

    def restore(self, core):
        for place, words in self.kept:
            core._put(place, words)
