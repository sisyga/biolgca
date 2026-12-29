"""The cells and fields of a lattice on the graphics card, with the methods of ``lgca_core.Core`` that the engine uses."""

from __future__ import annotations

import time

import numpy as np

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

__all__ = ["MOST", "TOO_MANY", "GpuCore", "device"]

MOST = 2.0 ** 16  # cells that a channel may hold, so that sums over a node and its neighbours stay exact
TOO_MANY = 2 ** 31 - 1  # as in the compiled core
_RUNNING = 0xffffffff
_BATCH = 0.05  # seconds of steps that the card gets at once
_DEVICE = []


def device():
    """The graphics card, the same one for all models; raises ``UnsupportedError`` without one."""
    if not _DEVICE:
        try:
            import wgpu
        except ImportError:
            raise UnsupportedError("the package wgpu is not installed") from None
        try:
            adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
        except Exception as error:  # noqa: BLE001 - whatever a driver raises
            raise UnsupportedError(f"no graphics card was found ({error})") from None
        if adapter is None:
            raise UnsupportedError("no graphics card was found")
        limits = {name: adapter.limits[name] for name in ("max-buffer-size", "max-storage-buffer-binding-size")}
        _DEVICE.append(adapter.request_device_sync(required_limits=limits))
    return _DEVICE[0]


class _Program:
    """The pipelines of a program and its constants."""

    def __init__(self, passes, constants):
        self.passes, self.constants = passes, np.array(constants, dtype=np.float32)
        self.pipelines = None


class GpuCore:
    """See ``rust/src/lib.rs``. Arrays are kept here until a program runs, then they are on the card."""

    def __init__(self, nodes, channels, exclusion, identity=False):
        if identity:
            raise UnsupportedError("cells with labels and traits")
        if nodes >= LARGEST_NODES:
            raise UnsupportedError("a lattice of more than 16 million nodes")
        self.device = device()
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
        import wgpu

        usage = wgpu.BufferUsage
        if self.buffer is None or self.buffer.size < 4 * self.memory.size:
            size = 4 * self.memory.size
            if size > min(self.device.limits["max-storage-buffer-binding-size"], self.device.limits["max-buffer-size"]):
                raise UnsupportedError("the lattice needs more memory in one piece than the graphics card gives")
            old, self.buffer = self.buffer, self.device.create_buffer(size=size, usage=usage.STORAGE | usage.COPY_SRC | usage.COPY_DST)
            if old is not None:
                encoder = self.device.create_command_encoder()
                encoder.copy_buffer_to_buffer(old, 0, self.buffer, 0, old.size)
                self.device.queue.submit([encoder.finish()])
            else:
                self.flags = self.device.create_buffer(size=16, usage=usage.STORAGE | usage.COPY_SRC | usage.COPY_DST)
                stage, kind = wgpu.ShaderStage.COMPUTE, wgpu.BufferBindingType
                self.layout = self.device.create_bind_group_layout(entries=[
                    {"binding": k, "visibility": stage, "buffer": {"type": own}}
                    for k, own in enumerate((kind.storage, kind.storage, kind.read_only_storage))])
                self.pipeline_layout = self.device.create_pipeline_layout(bind_group_layouts=[self.layout])
                self.params = None
            self.bound = None
        for place, words in self.waiting.items():
            self.device.queue.write_buffer(self.buffer, 4 * place, words)
        self.waiting.clear()

    def _read(self, place, words, dtype):
        own = self.waiting.get(place)
        if own is not None:
            return own.view(dtype)[:words]
        if self.buffer is None:
            return np.zeros(words, dtype=dtype)
        return np.frombuffer(self.device.queue.read_buffer(self.buffer, 4 * place, 4 * words), dtype=dtype)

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

    def _pipeline(self, code):
        if code not in self.built:
            module = self.device.create_shader_module(code=code)
            self.built[code] = self.device.create_compute_pipeline(
                layout=self.pipeline_layout, compute={"module": module, "entry_point": "main"})
        return self.built[code]

    def _parameters(self, seed, first, constants):
        import wgpu

        words = np.empty(PARAMETERS + len(constants), dtype=np.uint32)
        words[:PARAMETERS] = 0x7f800000, seed & 0xffffffff, seed >> 32, first & 0xffffffff
        words[PARAMETERS:] = np.array(constants, dtype=np.float32).view(np.uint32)
        if self.params is None or self.params.size < words.nbytes:
            self.params = self.device.create_buffer(size=max(words.nbytes, 256), usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST)
            self.bound = None
        self.device.queue.write_buffer(self.params, 0, words)
        self.device.queue.write_buffer(self.flags, 0, np.array([_RUNNING, 0, 0, 0], dtype=np.uint32))
        if self.bound is None:
            self.bound = self.device.create_bind_group(layout=self.layout, entries=[
                {"binding": k, "resource": {"buffer": own}} for k, own in enumerate((self.buffer, self.flags, self.params))])

    def run_program(self, index, seed, first, steps, propagate, threads=1):
        """Up to ``steps`` time steps: how many were made, and the guard that stopped the run or -1."""
        program = self.programs[index]
        shaders = self._shaders(program, propagate)
        self._upload()
        pipelines = [(self._pipeline(own.code), groups_of(own.entries)) for own in shaders]
        self._parameters(int(seed), int(first), program["constants"])
        steps = min(steps, max(1, int(_BATCH / self.per_step)))
        started = time.perf_counter()
        encoder = self.device.create_command_encoder()
        work = encoder.begin_compute_pass()
        work.set_bind_group(0, self.bound)
        for _ in range(steps):
            for pipeline, groups in pipelines:
                work.set_pipeline(pipeline)
                work.dispatch_workgroups(*groups)
        work.end()
        self.device.queue.submit([encoder.finish()])
        guard, done = np.frombuffer(self.device.queue.read_buffer(self.flags, 0, 8), dtype=np.uint32).tolist()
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
