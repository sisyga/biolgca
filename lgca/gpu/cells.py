"""The cells of identity-based models on the graphics card: a list with one row per cell, and the shaders that change it.

As in the compiled core (``rust/src/population.rs``), the rows are sorted by node, daughters go to the end of the list, and
every division makes another *version* of it, up to its new end. The rows stay where they are until the step is over. Then
the cells that are left get new places, sorted by their new nodes.

The card goes through the cells rather than the nodes wherever a rule asks for a value per cell, so that crowded nodes hold
nobody up. Only what needs all cells of a node at once goes through the nodes: ``starts`` says where the rows of a node
begin. The daughters of a version are sorted by node, too, if their mothers are, so a version consists of a few sorted
*pieces*, each with starts of its own.

New rows, labels and families are numbered with sums over all cells before a cell, and nothing depends on the order in
which the card works, so that a seed repeats a run.

The list is a buffer of its own, ``table``: a head, and columns of the same length, ``C``, which grows with the cells and
is therefore read from the head. Of the columns that make up the state there are two, for the present state and the next;
``side`` tells which one is which.
"""

from __future__ import annotations

import numpy as np

from .translate import GROUP, Pass, UnsupportedError, _Stage, shader

__all__ = ["CellList"]

HEAD = 64  # words
_LENGTH, _SIDE, _LABELS, _FAMILIES, _FOUNDED, _LOGGED, _ROWS = 0, 1, 2, 3, 4, 5, 8  # places in the head
FULL, LOG_FULL = 2 ** 31 - 3, 2 ** 31 - 2  # guards: more rows than the list has, more new families than the log holds
_LOG = 2 ** 20  # families founded until the computer has to fetch their ancestors
_MOST_VERSIONS = 5
_MOST_CHANNELS = 24  # as bits of a number in single precision
_EXACT = 8  # channels up to which arrangements are drawn from the sums over all of them
_FEWEST = 2 ** 14


def _column(k) -> str:
    return f"({HEAD}u + {k}u * C)"


def _state(k, other=False) -> str:
    return f"({HEAD}u + ({k}u + {'1u - ' if other else ''}side) * C)"


def _rows(version) -> str:
    return f"table[{_ROWS + version - 1}u]"


class CellList:
    """The list of cells of a :class:`~lgca.gpu.core.GpuCore`, and what changes it in a step."""

    def __init__(self, core):
        if core.exclusion and core.channels > _MOST_CHANNELS:
            raise UnsupportedError(f"individual cells with volume exclusion on more than {_MOST_CHANNELS} channels")
        self.core, self.nodes, self.channels = core, core.nodes, core.channels
        self.columns = 0
        self.node, self.channel, self.label = (self._pair() for _ in range(3))
        self.mother, self.before, self.scratch = (self.column() for _ in range(3))
        self.traits = []  # columns, see _pair
        take, n = core.memory.take, self.nodes
        self.stride = n + 64
        self.first = take(2 * self.stride)  # starts of the nodes, for both sides
        self.starts = {}  # (version, piece) -> starts of the nodes there
        self.goal = take(n * self.channels)  # where the cells of a channel go
        self.log, self.seen = None, None
        self.length, self.buffer = 0, None
        self.head = np.zeros(HEAD, dtype=np.uint32)
        self.fresh = False  # whether ``head`` is that of the card
        self.waiting = {}  # column -> its words
        self.kept = {}  # column -> its copy, see keep
        self.labels = None  # of the rows, if known here

    def column(self) -> int:
        self.columns += 1
        return self.columns - 1

    def _pair(self) -> int:
        self.columns += 2
        return self.columns - 2

    def log_families(self):
        if self.log is None:
            self.log = self.core.memory.take(_LOG)

    # ------------------------------------------------------------------------------------- from and to the computer

    def upload(self):
        """The buffer in the size that is needed now, with everything that is waiting."""
        card = self.core.card
        rows = int(self.head[_ROWS]) if self.fresh or self.buffer is None else 0
        # some room, so that a population can grow for a while; the scratch column also holds sums over the nodes
        needed = max(self.length, _FEWEST, self.nodes // 128 + 1024, *(rows + rows // 4 + GROUP for _ in range(rows > self.length)))
        needed += -needed % GROUP
        size = 4 * (HEAD + self.columns * needed)
        if self.buffer is None or needed > self.length or self.buffer.size < size:
            self._resize(needed, size)
        for column, words in self.waiting.items():
            card.write(self.buffer, 4 * (HEAD + column * self.length), words)
        self.waiting.clear()

    def _resize(self, length, size):
        card = self.core.card
        if size > card.largest or length > 2 ** 24:
            raise UnsupportedError("the cells need more memory in one piece than the graphics card gives")
        old, before = self.buffer, self.length
        self.buffer, self.length, self.core.bound = card.buffer(size), length, None
        if old is not None:
            pieces = [(4 * (HEAD + k * before), 4 * (HEAD + k * length), 4 * before) for k in range((old.size // 4 - HEAD) // before)]
            card.copy(old, self.buffer, (0, 0, 4 * HEAD), *pieces)
            old.destroy()
        self.write_head(_LENGTH, length)

    def write_head(self, place, value):
        self.head[place] = value
        self.core.card.write(self.buffer, 4 * place, np.array([value], dtype=np.uint32))

    def begin(self):
        """Before steps: the head of the list, if it was made here, and nothing left of a step that was not finished."""
        self.head[[_LENGTH, _FOUNDED]] = self.length, 0
        if self.fresh:
            self.core.card.write(self.buffer, 0, self.head)
        else:
            self.write_head(_FOUNDED, 0)

    def grow(self, rows=0):
        """Twice as many rows."""
        length = max(2 * self.length, rows)
        self._resize(length, 4 * (HEAD + self.columns * length))

    def read_head(self):
        if not self.fresh:
            self.head = self.core.card.read(self.buffer, 0, 4 * HEAD).copy()
            self.fresh = True
        return self.head

    def read(self, pair, dtype=np.uint32):
        """The rows of a column of the state."""
        rows = int(self.read_head()[_ROWS])
        own = self.waiting.get(pair + int(self.head[_SIDE]))
        if own is not None:
            return own.view(dtype)[:rows]
        if self.buffer is None or rows == 0:
            return np.zeros(rows, dtype=dtype)
        return self.core.card.read(self.buffer, 4 * (HEAD + (pair + int(self.head[_SIDE])) * self.length), 4 * rows).view(dtype)

    def _put(self, pair, words):
        self.waiting[pair + int(self.read_head()[_SIDE])] = np.ascontiguousarray(words)

    def set_table(self, slots, labels, count, families):
        order = np.argsort(slots, kind="stable")
        slots, labels, n = slots[order], labels[order], self.nodes
        head = np.zeros(HEAD, dtype=np.uint32)
        head[[_LENGTH, _LABELS, _FAMILIES, _ROWS]] = self.length, count, families, len(slots)
        self.head, self.fresh, self.labels = head, True, labels
        self.waiting.clear()
        node, channel = slots // self.channels, slots % self.channels
        self._put(self.node, node.astype(np.uint32))
        self._put(self.channel, channel.astype(np.uint32))
        self._put(self.label, labels.astype(np.uint32))
        core = self.core
        core._put(self.first, np.concatenate(([0], np.cumsum(np.bincount(node, minlength=n)))).astype(np.uint32))
        cells = np.bincount(channel * n + node, minlength=n * self.channels)
        if not core.exclusion and cells.max(initial=0) > core.most:
            raise UnsupportedError("too many cells in a channel")
        core.set_cells(cells)

    def set_labels(self, labels, count):
        """Other labels for the same rows, and how many have been given."""
        self._put(self.label, labels.astype(np.uint32))
        self.labels, self.head[_LABELS] = labels, count  # see begin

    def table(self):
        """Slots, ``node * channels + channel``, and labels of the rows."""
        slots = self.read(self.node).astype(np.int64) * self.channels + self.read(self.channel)
        return slots, self.known_labels()

    def known_labels(self):
        if self.labels is None:
            self.labels = self.read(self.label).astype(np.int64)
        return self.labels

    def add_trait(self) -> int:
        self.traits.append(self._pair())
        return len(self.traits) - 1

    def set_trait(self, index, values):
        """The values of a trait by label."""
        self._put(self.traits[index], np.asarray(values)[self.known_labels()].astype(np.float32))

    def trait(self, index):
        """The values of a trait for the rows."""
        return self.read(self.traits[index], np.float32)

    def new_ancestors(self):
        """The families that new ones descend from, of those founded since the last call."""
        count = int(self.read_head()[_LOGGED])
        if not count:
            return np.zeros(0, dtype=np.int64)
        self.write_head(_LOGGED, 0)
        return self.core.card.read(self.core.buffer, 4 * self.log, 4 * count).view(np.float32).astype(np.int64)

    # ------------------------------------------------------------------------------------- shaders of a step

    def shader(self, lines, entries, block=0, before="", library=False, label="") -> Pass:
        """A shader that uses the list; ``entries``: a number, or ``("rows", k)`` for one per ``k`` rows."""
        body = ["let C = table[0];", "let side = table[1];", *lines]
        return Pass(shader("  " + "\n  ".join("\n".join(body).split("\n")) + "\n", entries, before, library, block), entries, label)

    def cells(self, body, version, block=0, before="", label="") -> Pass:
        """A shader that goes through the rows of a version."""
        return self.shader([f"if (i >= {_rows(version)}) {{ return; }}", body], ("rows", 1), block, before, True, label)

    def _nodes(self, body, block=0, before="", library=False, label=""):
        return self.shader(body, self.nodes, block, before, library, label)

    def _starts(self, version, piece) -> str:
        """Where the starts of the nodes lie, of one of the pieces of a version."""
        if piece == 0:
            return f"({self.first}u + side * {self.stride}u)"
        if (version, piece) not in self.starts:  # the same for all later versions
            made = next(v for v in range(1, version + 1) if piece < 2 ** (v - 1))
            if (made, piece) not in self.starts:
                self.starts[made, piece] = self.core.memory.take(self.nodes + 1)
            self.starts[version, piece] = self.starts[made, piece]
        return f"{self.starts[version, piece]}u"

    def _each(self, version, body) -> list[str]:
        """The lines ``body`` for all rows ``r`` at the node ``i``."""
        lines = []
        for piece in range(2 ** (version - 1)):
            at = self._starts(version, piece)
            lines += [f"for (var r = data[{at} + i]; r < data[{at} + i + 1u]; r++) {{", *body, "}"]
        return lines

    def _value(self, layout, index, row="r") -> str:
        """The value of a global with one value per cell."""
        return f"bitcast<f32>(table[{_column(layout.columns[index])} + {row}])"

    def _put_value(self, layout, index, value, row="r") -> str:
        return f"table[{_column(layout.columns[index])} + {row}] = bitcast<u32>({value});"

    # -------- sums over all rows before a row

    def _scan(self, start, total, entries=("rows",)) -> list[Pass]:
        """Sums over blocks of 256 numbers, and then the sum over all blocks before each of them, in ``scratch``.

        ``start``: the lines that add the numbers of the block ``i`` to ``own``. ``total``: lines with ``all_``, the sum of all.
        """
        scratch = _column(self.scratch)
        sums = f"({scratch} + C / {GROUP}u + 2u)" if entries[0] == "rows" else f"({scratch} + {self.nodes // GROUP + 2}u)"
        blocks = ("rows", GROUP) if entries[0] == "rows" else self.nodes // GROUP + 1
        above = ("rows", GROUP ** 2) if entries[0] == "rows" else self.nodes // GROUP ** 2 + 1
        many = f"C / {GROUP}u" if entries[0] == "rows" else f"{self.nodes // GROUP + 1}u"
        first = self.shader(["var own = 0u;", *start, f"table[{scratch} + i] = own;"], blocks, label="sums of blocks")
        second = self.shader([f"let many = {many}; var own = 0u;",
                              f"for (var k = i * {GROUP}u; k < min(many, (i + 1u) * {GROUP}u); k++) {{ let here = table[{scratch} + k]; table[{scratch} + k] = own; own += here; }}",
                              f"table[{sums} + i] = own;"], above, label="sums of sums")
        third = self.shader([f"let many = ({many} + {GROUP - 1}u) / {GROUP}u; var all_ = 0u;",
                             f"for (var k = 0u; k < many; k++) {{ let here = table[{sums} + k]; table[{sums} + k] = all_; all_ += here; }}",
                             *total], 1, label="sum of all")
        return [first, second, third]

    def _before_block(self, entries="rows") -> str:
        """The sum over all blocks before the block ``i``."""
        scratch = _column(self.scratch)
        sums = f"({scratch} + C / {GROUP}u + 2u)" if entries == "rows" else f"({scratch} + {self.nodes // GROUP + 2}u)"
        return f"table[{scratch} + i] + table[{sums} + i / {GROUP}u]"

    def _number(self, layout, version, flag, total, body) -> list[Pass]:
        """Numbers the rows of a version whose ``flag`` is not 0: for each row ``r``, the lines ``body`` with ``own``, how
        many came before it, and ``here``, whether it is one of them."""
        loop = f"for (var r = i * {GROUP}u; r < min({{}}, (i + 1u) * {GROUP}u); r++) {{{{"
        value = self._value(layout, flag)
        return [*self._scan([loop.format(_rows(version)), f"own += select(0u, 1u, {value} != 0.0);", "}"], total),
                self.shader([f"var own = {self._before_block()};", f"let rows = {_rows(version)};",
                             loop.format("rows + 1u"), f"let here = r < rows && {value} != 0.0;", *body,
                             "if (here) { own++; }", "}"], ("rows", GROUP), label="numbers of cells")]

    # -------- between the stages

    def between(self, layout, work, block, number) -> list[Pass]:
        """What happens to the list, or to sums of it, before a stage; ``work`` as in ``Program.stages``."""
        passes, k = [], 0
        while k < len(work):
            code, version, sources, targets, weights = work[k]
            if version >= _MOST_VERSIONS:
                raise UnsupportedError("so many divisions in one step")
            start, k = 1000 * (k + 1) + number, k + 1
            if code in (1, 2, 3, 5):  # several of these at once
                also = [(sources[0], targets[0])]
                while k < len(work) and work[k][:2] == (code, version) and len(also) < 6:
                    also.append((work[k][2][0], work[k][3][0]))
                    k += 1
                passes += self._tally(layout, version, also) if code == 5 else self._sums(code, version, [
                    (self._value(layout, source), f"{layout.globals[to]}u") for source, to in also])
            elif code == 4:
                passes.append(self._count(layout, version, sources, targets))
            elif code == 6:
                passes.append(self._choose(layout, version, sources, targets[0], block, start))
            elif code == 7:
                passes.append(self._place(layout, version, sources, targets, block, start))
            elif code == 8:
                passes.append(self._arrange(layout, version, sources, int(weights[0]), targets[0], block, start))
            elif code == 9:
                passes += self._divide(layout, version, sources[0])
            else:
                passes += self._found(layout, version, sources, targets[0])
        return passes

    def _sums(self, code, version, also, before=()):
        """Sums, or the largest or smallest values, over all rows; ``also``: values of a row ``r``, and their places."""
        begin, combine = {1: ("0.0", "{0} + {1}"), 2: ("-3.4028234e38", "max({0}, {1})"), 3: ("3.4028234e38", "min({0}, {1})")}[code]
        many, scratch = len(also), _column(self.scratch)
        kept = range(many)
        start = [f"var a{k} = {begin};" for k in kept]
        above = f"({scratch} + (C / {GROUP}u + 1u) * {many}u)"

        def again(source, blocks):
            return [*start, f"for (var r = i * {GROUP}u; r < min({blocks}, (i + 1u) * {GROUP}u); r++) {{",
                    *(f"a{k} = {combine.format(f'a{k}', f'bitcast<f32>(table[{source} + r * {many}u + {k}u])')};" for k in kept), "}"]

        first = [*before, *start, f"let end = min({_rows(version)}, (i + 1u) * {GROUP}u);",
                 f"for (var n = i * {GROUP}u; n < end; n += 16u) {{", *(f"var p{k} = {begin};" for k in kept),  # sums of sums lose fewer digits
                 "for (var r = n; r < min(n + 16u, end); r++) {",
                 *(f"p{k} = {combine.format(f'p{k}', value)};" for k, (value, _) in enumerate(also)),
                 "}", *(f"a{k} = {combine.format(f'a{k}', f'p{k}')};" for k in kept), "}",
                 *(f"table[{scratch} + i * {many}u + {k}u] = bitcast<u32>(a{k});" for k in kept)]
        second = [*again(scratch, f"({_rows(version)} + {GROUP - 1}u) / {GROUP}u"),
                  *(f"table[{above} + i * {many}u + {k}u] = bitcast<u32>(a{k});" for k in kept)]
        third = [*again(above, f"(C + {GROUP ** 2 - 1}u) / {GROUP ** 2}u"),
                 *(f"data[{to}] = bitcast<u32>(a{k});" for k, (_, to) in enumerate(also))]
        return [self.shader(lines, entries, label="sums over the cells")
                for lines, entries in ((first, ("rows", GROUP)), (second, ("rows", GROUP ** 2)), (third, 1))]

    def _tally(self, layout, version, also):
        lines = [f"var a{k} = 0.0;" for k in range(len(also))]
        lines += self._each(version, [f"a{k} += {self._value(layout, source)};" for k, (source, _) in enumerate(also)])
        return [self._nodes([*lines, *(f"data[{layout.globals[to]}u + i] = bitcast<u32>(a{k});" for k, (_, to) in enumerate(also))],
                            label="sums over nodes")]

    def _count(self, layout, version, sources, targets):
        alive, channel = sources
        lines = [f"var a: array<f32, {self.channels}>;", *self._each(version, [
            f"a[u32({self._value(layout, channel)})] += {self._value(layout, alive)};"])]
        lines += [f"data[{layout.globals[to]}u + i] = bitcast<u32>(a[{k}]);" for k, to in enumerate(targets) if to is not None]
        return self._nodes(lines, label="cells per channel")

    def _some_of(self, layout, version, selected, most) -> list[str]:
        """How many rows are selected, ``left``, and how many of them may be taken, ``need``."""
        return ["var left = 0u;", *self._each(version, [f"left += select(0u, 1u, {self._value(layout, selected)} != 0.0);"]),
                f"var need = min(left, u32(max({most}, 0.0)));"]

    def _choose(self, layout, version, sources, target, block, start):
        selected, number = sources
        lines = [f"start_rng(i, {start}u, params[P + 3u] + clock[1]);",
                 *self._some_of(layout, version, selected, f"number({layout.globals[number]}u + i)")]
        lines += self._each(version, [f"let here = {self._value(layout, selected)} != 0.0;", "var take = false;",
                                      "if (here) { take = need > 0u && (need == left || uniform_() * f32(left) < f32(need)); left--; }",
                                      "if (take) { need--; }", self._put_value(layout, target, "flag(take)")])
        return self._nodes(lines, block, library=True, label="choice of cells")

    def _place(self, layout, version, sources, targets, block, start):
        """Random free channels for the selected cells, one for each as long as there are any."""
        selected, free = sources
        won, channel = targets
        lines = [f"start_rng(i, {start}u, params[P + 3u] + clock[1]);", f"var free = u32(number({layout.globals[free]}u + i));",
                 "var open_ = countOneBits(free);", *self._some_of(layout, version, selected, "f32(open_)")]
        body = [f"let here = {self._value(layout, selected)} != 0.0;", "var take = false; var to = 0u;",
                "if (here) { take = need > 0u && (need == left || uniform_() * f32(left) < f32(need)); left--; }",
                "if (take) {", "need--; var skip = below(open_); var rest = free;",
                "while (skip > 0u) { rest &= rest - 1u; skip--; }", "to = countTrailingZeros(rest); free ^= 1u << to; open_--;", "}"]
        body += [self._put_value(layout, target, value) for target, value in ((won, "flag(take)"), (channel, "f32(to)")) if target is not None]
        return self._nodes([*lines, *self._each(version, body)], block, library=True, label="places for cells")

    def _arrange(self, layout, version, sources, sweeps, target, block, start):
        """The selected cells of every node on different channels, ``P ~ exp(sum of the scores)``."""
        selected, *scores = sources
        many = len(scores)
        lines = [f"start_rng(i, {start}u, params[P + 3u] + clock[1]);", "var count = 0u;"]
        lines += self._each(version, [
            self._put_value(layout, target, "0.0"),
            f"if ({self._value(layout, selected)} != 0.0 && count < {many}u) {{", "own[count] = r;",
            *(f"score[count * {many}u + {k}u] = {self._value(layout, source)};" for k, source in enumerate(scores)), "count++;", "}"])
        lines += ["if (count == 0u) { return; }", f"arrange{many}(count);",
                  "for (var c = 0u; c < count; c++) {", "let r = own[c];", self._put_value(layout, target, "f32(place[c])"), "}"]
        return self._nodes(lines, block, _arrangement(many, max(sweeps, 30)), True, "arrangement of cells")

    def _divide(self, layout, version, selected):
        """The selected cells divide: another version of the list."""
        total = [f"table[{_ROWS + version}u] = min({_rows(version)} + all_, C);",
                 f"if ({_rows(version)} + all_ > C) {{ stop({FULL}u); }}"]
        node, mother = _state(self.node), _column(self.mother)
        passes = self._number(layout, version, selected, total, [
            f"if (r < C) {{ table[{_column(self.before)} + r] = own; }}",
            f"if (here && rows + own < C) {{ table[{mother} + rows + own] = r; table[{node} + rows + own] = table[{node} + r]; }}"])
        lines, pieces = [f"let rows = {_rows(version)}; let all_ = {_rows(version + 1)} - rows;"], 2 ** (version - 1)
        for piece in range(pieces):
            lines.append(f"{{ let at = data[{self._starts(version, piece)} + i];")
            lines.append(f"var own = all_; if (at < rows) {{ own = min(all_, table[{_column(self.before)} + at]); }}")
            lines.append(f"data[{self._starts(version + 1, pieces + piece)} + i] = rows + own; }}")
        return [*passes, self.shader(lines, self.nodes + 1, label="starts of the daughters")]

    def _found(self, layout, version, sources, target):
        """The selected cells found families of their own."""
        self.log_families()
        selected, family = sources
        total = [f"table[{_FOUNDED + 32}u] = table[{_FOUNDED}u]; table[{_FOUNDED}u] += all_;",
                 f"if (table[{_LOGGED}u] + table[{_FOUNDED}u] > {_LOG}u) {{ stop({LOG_FULL}u); }}"]
        old = self._value(layout, family)
        return self._number(layout, version, selected, total, [
            "if (r < rows) {", f"let mine = table[{_FOUNDED + 32}u] + own;",
            f"if (here && table[{_LOGGED}u] + mine < {_LOG}u) {{ data[{self.log}u + table[{_LOGGED}u] + mine] = bitcast<u32>({old}); }}",
            self._put_value(layout, target, f"select({old}, f32(table[{_FAMILIES}u] + mine + 1u), here)"), "}"])

    # -------- the end of a step

    def _channel_of(self, layout, channel) -> str:
        return f"table[{_state(self.channel)} + r]" if channel is None else f"u32({self._value(layout, channel)})"

    def leave(self, layout, finish) -> list[Pass]:
        """How many cells of every node go on in which channel, in ``next``."""
        version, alive, channel, _ = finish
        there = "true" if alive is None else f"{self._value(layout, alive)} != 0.0"
        k = self._channel_of(layout, channel)
        if layout.exclusion:
            lines = ["var a = 0u;", *self._each(version, [f"if ({there}) {{ a |= 1u << {k}; }}"]), f"data[{layout.next}u + i] = a;"]
        else:
            lines = [f"var a: array<u32, {self.channels}>;", *self._each(version, [f"if ({there}) {{ a[{k}]++; }}"]),
                     f"for (var k = 0u; k < {self.channels}u; k++) {{",
                     f"if (a[k] > {int(layout.most)}u) {{ stop({layout.too_many}u); }}", f"data[{layout.next}u + k * {self.nodes}u + i] = a[k];", "}"]
        return [self._nodes(lines, label="cells that stay")]

    def commit(self, layout, moves, finish, propagate) -> list[Pass]:
        """The cells go to their new places. ``layout.cells`` has the numbers of cells there already."""
        version, alive, channel, traits = finish
        n, channels = self.nodes, self.channels
        first, other = f"({self.first}u + side * {self.stride}u)", f"({self.first}u + (1u - side) * {self.stride}u)"
        if layout.exclusion:
            here = f"countOneBits(data[{layout.cells}u + m])"
        else:
            here = " + ".join(f"data[{layout.cells + k * n}u + m]" for k in range(channels))
        loop = f"for (var m = i * {GROUP}u; m < min({{}}u, (i + 1u) * {GROUP}u); m++) {{{{"
        passes = self._scan([loop.format(n), f"own += {here};", "}"], ["table[40u] = all_;"], ("nodes",))
        passes.append(self.shader([f"var own = {self._before_block('nodes')};", loop.format(n + 1), f"data[{other} + m] = own;",
                                   f"if (m < {n}u) {{ own += {here}; }}", "}"], n // GROUP + 1, label="starts of the nodes"))
        # where the cells of every channel go
        lines = [f"var at = data[{other} + i];"]
        node, own = _state(self.node, True), _state(self.channel, True)
        if propagate:
            place, class_at, many = moves
            lines.append(f"let row = {place}u + data[{class_at}u + i] * {channels * many}u;")
        else:
            many = 1
        for k in range(channels):
            for source in range(many):
                if propagate:
                    lines += [f"{{ let e = data[row + {k * many + source}u]; let from_ = e & 127u;",
                              "if (from_ != 127u) { let j = i + bitcast<u32>(bitcast<i32>(e) >> 7u);"]
                else:
                    lines += [f"{{ {{ let from_ = {k}u; let j = i;"]
                count = f"(data[{layout.next}u + j] >> from_) & 1u" if layout.exclusion else f"data[{layout.next}u + from_ * {n}u + j]"
                lines += [f"let end = at + ({count});", f"data[{self.goal}u + from_ * {n}u + j] = at;", f"for (; at < end; at++) {{ table[{node} + at] = i; table[{own} + at] = {k}u; }}", "} }"]
        passes.append(self._nodes(lines, label="where the cells go"))
        # all cells of a channel go to the same node; those that find no place are gone
        there = "true" if alive is None else f"{self._value(layout, alive)} != 0.0"
        lines = [f"var used: array<u32, {channels}>; let known = {_rows(1)}; let labels = table[{_LABELS}u];",
                 *(f"used[{k}] = data[{self.goal + k * n}u + i];" for k in range(channels))]
        body = [f"if ({there}) {{ let k = {self._channel_of(layout, channel)}; let to = used[k]; used[k]++;",
                f"if (to != {0xffffffff}u) {{" if self._lossy(moves, propagate) else "{",
                f"var o = r; while (o >= known) {{ o = table[{_column(self.mother)} + o]; }}" if version > 1 else "let o = r;",
                f"table[{_state(self.label, True)} + to] = " + (f"select(labels + r - known, table[{_state(self.label)} + r], r < known);"
                                                               if version > 1 else f"table[{_state(self.label)} + r];")]
        changed = dict(traits)
        for index, pair in enumerate(self.traits):
            value = f"table[{_column(layout.columns[changed[index]])} + r]" if index in changed else f"table[{_state(pair)} + o]"
            body.append(f"table[{_state(pair, True)} + to] = {value};")
        body.append("} }")
        if self._lossy(moves, propagate):
            body[0] = body[0].replace("used[k]++;", f"if (to != {0xffffffff}u) {{ used[k]++; }}")
        passes.append(self._nodes([*lines, *self._each(version, body)], label="cells move"))
        end = [f"table[{_LABELS}u] += {_rows(version)} - {_rows(1)};", f"{_rows(1)} = table[40u]; table[{_SIDE}u] = 1u - side;",
               f"table[{_FAMILIES}u] += table[{_FOUNDED}u]; table[{_LOGGED}u] += table[{_FOUNDED}u]; table[{_FOUNDED}u] = 0u;"]
        passes.append(self.shader(end, 1, label="the next side"))
        if self._lossy(moves, propagate):  # before the passes above know the goals
            passes.insert(0, self._nodes([f"data[{self.goal + k * n}u + i] = {0xffffffff}u;" for k in range(channels)], label="no goals"))
        return passes

    def _lossy(self, moves, propagate):
        return propagate and self.core.lossy

    # -------- to look at

    def watch(self, traits, families, at) -> list[Pass]:
        """After a step: for every trait a value, and the sum and the sum of the squares of the differences to it, which
        keep their digits in single precision; and how many families there are. ``at``: where they go."""
        passes, also, before = [], [], []
        if traits:
            place = [f"data[{at} + {3 * k}u] = table[{_state(self.traits[index])}];" for k, index in enumerate(traits)]
            passes.append(self.shader(place, 1, label="traits"))
        for k, index in enumerate(traits):
            column = _state(self.traits[index])
            before.append(f"let o{k} = bitcast<f32>(table[{column}]);")
            value = f"(bitcast<f32>(table[{column} + r]) - o{k})"
            also += [(value, f"{at} + {3 * k + 1}u"), (f"{value} * {value}", f"{at} + {3 * k + 2}u")]
        if families is not None:  # one cell of every family counts: the last one that has written its number
            self.unseen()
            seen, size = self.seen
            family = f"u32(bitcast<f32>(table[{_state(self.traits[families])} + {{}}]))"
            passes.append(self.cells(f"data[{seen}u + min({family.format('i')}, {size - 1}u)] = i;", 1, label="families"))
            also.append((f"select(0.0, 1.0, data[{seen}u + min({family.format('r')}, {size - 1}u)] == r)", f"{at} + {3 * len(traits)}u"))
        return [*passes, *(self._sums(1, 1, also, before) if also else ())]

    def unseen(self) -> bool:
        """Makes room for the numbers of all families that there can be before the computer fetches their ancestors."""
        needed = int(self.head[_FAMILIES]) + 2 * _LOG + 2
        if self.seen is not None and self.seen[1] >= needed:
            return False
        size = 2 ** int(np.ceil(np.log2(needed)))
        self.seen = self.core.memory.take(size), size
        return True

    def mean(self, index, to, order) -> Pass:
        """The mean of a trait at every node, node after node in the order of NumPy; NaN without cells."""
        starts, column = f"({self.first}u + side * {self.stride}u + node)", _state(self.traits[index])
        return self.shader(["let node = node_of(i); var a = 0.0;", f"let from_ = data[{starts}]; let end = data[{starts} + 1u];",
                            f"for (var r = from_; r < end; r++) {{ a += bitcast<f32>(table[{column} + r]); }}",
                            f"data[{to}u + i] = select(0x7fc00000u, bitcast<u32>(a / f32(end - from_)), end > from_);"],
                           self.nodes, before=order, label="mean of a trait")

    # -------- a copy of the state, for steps of several parts

    def keep(self, back=False) -> list[Pass]:
        """Copies the state to columns of their own at the start of a step, or back."""
        pairs = [self.node, self.channel, self.label, *self.traits]
        for pair in pairs:
            self.kept.setdefault(pair, self.column())
        if "first" not in self.kept:
            self.kept["first"] = self.core.memory.take(self.nodes + 1)
        lines, starts, copy = [], f"({self.first}u + side * {self.stride}u)", self.kept["first"]
        for pair in pairs:
            own, other = _state(pair), _column(self.kept[pair])
            lines.append(f"table[{own} + i] = table[{other} + i];" if back else f"table[{other} + i] = table[{own} + i];")
        rows = self.cells("\n".join(lines), 1, label="copy of the cells")
        head = [f"for (var k = {_LABELS}u; k <= {_ROWS}u; k++) {{ {'table[k] = table[k + 40u];' if back else 'table[k + 40u] = table[k];'} }}"]
        nodes = f"data[{starts} + i] = data[{copy}u + i];" if back else f"data[{copy}u + i] = data[{starts} + i];"
        head, nodes = self.shader(head, 1, label="copy of the cells"), self.shader([nodes], self.nodes + 1, label="copy of the cells")
        return [head, rows, nodes]

    def stage(self, layout, constants, number, tables, sums, version):
        return _CellStage(self, layout, constants, number, tables, sums, version)


class _CellStage(_Stage):
    """Writes the shader of a stage that goes through the cells of a version of the list."""

    def __init__(self, cells, layout, constants, number, tables, sums, version):
        super().__init__(layout, constants, number, tables, sums)
        self.cells, self.version = cells, version

    def operation(self, operation, out, given):
        cells, layout, version = self.cells, self.layout, self.version
        if operation == 1 and layout.sizes[given[0]] == 0:
            self.new(out[0], cells._value(layout, given[0], "i"))
        elif operation == 1 and layout.sizes[given[0]] != 1:
            raise UnsupportedError("a value of the nodes among those of the cells")
        elif operation == 2:
            self.lines.append(cells._put_value(layout, given[0], self.value(given[1]), "i"))
        elif operation == 6:
            if given[0] == 1:
                raise UnsupportedError("a rule that uses the labels of the cells")
            self.new(out[0], {0: f"f32(table[{_state(cells.channel)} + i])", 2: f"f32(table[{_state(cells.node)} + i])",
                              3: f"flag(i >= {_rows(version - 1)})" if version > 1 else "0.0"}[given[0]])
        elif operation == 7:
            self.new(out[0], f"bitcast<f32>(table[{_state(cells.traits[given[0]])} + i])")
        elif operation == 8:
            self.new(out[0], f"number({layout.globals[given[0]]}u + table[{_state(cells.node)} + i])")
        elif operation == 9:
            origin = f"select(i, table[{_column(cells.mother)} + i], i >= {_rows(version - 1)})" if version > 1 else "i"
            self.new(out[0], cells._value(layout, given[0], f"({origin})"))
        else:
            super().operation(operation, out, given)


def _arrangement(size, sweeps) -> str:
    """``arrange(count)`` puts ``count`` cells on different ones of ``size`` channels: ``place`` from ``score``.

    First each cell draws a channel for itself; if they are all different, that is a draw from the distribution. Else, for
    few channels, from the sums of the weights of all arrangements; for many, with a Markov chain that swaps the contents of
    two channels, as ``BoltzmannReorientationOperator`` does.
    """
    text = f"""
var<private> own: array<u32, {size}>;
var<private> place: array<u32, {size}>;
var<private> score: array<f32, {size * size}>;
fn alone{size}(count: u32) -> bool {{
  var bounds: array<f32, {size * size}>;
  for (var c = 0u; c < count; c++) {{
    var top = -3.4e38; var total = 0.0;
    for (var k = 0u; k < {size}u; k++) {{ top = max(top, score[c * {size}u + k]); }}
    for (var k = 0u; k < {size}u; k++) {{ total += exp(score[c * {size}u + k] - top); bounds[c * {size}u + k] = total; }}
  }}
  for (var tries = 0; tries < {4 if size <= _EXACT else 50}; tries++) {{
    var taken = 0u;
    for (var c = 0u; c < count; c++) {{
      let u = uniform_() * bounds[c * {size}u + {size - 1}u]; var k = 0u;
      while (k < {size - 1}u && bounds[c * {size}u + k] <= u) {{ k++; }}
      place[c] = k; taken |= 1u << k;
    }}
    if (countOneBits(taken) == count) {{ return true; }}
  }}
  return false;
}}
"""
    if size <= _EXACT:
        return text + f"""
var<private> ways: array<f32, {2 ** size}>;   // logarithm of the weight of all ways to put the first cells on a set
fn arrange{size}(count: u32) {{
  if (alone{size}(count)) {{ return; }}
  for (var c = 0u; c < count; c++) {{
    var top = -3.4e38;
    for (var k = 0u; k < {size}u; k++) {{ top = max(top, score[c * {size}u + k]); }}
    for (var k = 0u; k < {size}u; k++) {{ score[c * {size}u + k] = max(score[c * {size}u + k] - top, -1e30); }}
  }}
  ways[0] = 0.0;
  for (var held = 1u; held < {2 ** size}u; held++) {{
    let c = countOneBits(held); if (c > count) {{ continue; }}
    var top = -3.4e38;
    for (var k = 0u; k < {size}u; k++) {{ if (((held >> k) & 1u) == 1u) {{ top = max(top, ways[held ^ (1u << k)] + score[(c - 1u) * {size}u + k]); }} }}
    var sum = 0.0;
    for (var k = 0u; k < {size}u; k++) {{ if (((held >> k) & 1u) == 1u) {{ sum += exp(ways[held ^ (1u << k)] + score[(c - 1u) * {size}u + k] - top); }} }}
    ways[held] = top + log(sum);
  }}
  var top = -3.4e38; var sum = 0.0; var taken = 0u;
  for (var held = 1u; held < {2 ** size}u; held++) {{ if (countOneBits(held) == count) {{ top = max(top, ways[held]); }} }}
  for (var held = 1u; held < {2 ** size}u; held++) {{ if (countOneBits(held) == count) {{
    let here = exp(ways[held] - top); sum += here;
    if (uniform_() * sum < here) {{ taken = held; }}
  }} }}
  for (var c = count; c > 0u; c--) {{
    var best = -3.4e38; var chosen = countTrailingZeros(taken); sum = 0.0;
    for (var k = 0u; k < {size}u; k++) {{ if (((taken >> k) & 1u) == 1u) {{ best = max(best, ways[taken ^ (1u << k)] + score[(c - 1u) * {size}u + k]); }} }}
    for (var k = 0u; k < {size}u; k++) {{ if (((taken >> k) & 1u) == 1u) {{
      let here = exp(ways[taken ^ (1u << k)] + score[(c - 1u) * {size}u + k] - best); sum += here;
      if (uniform_() * sum < here) {{ chosen = k; }}
    }} }}
    place[c - 1u] = chosen; taken ^= 1u << chosen;
  }}
}}
"""
    return text + f"""
fn score_of(cell: u32, channel: u32, count: u32) -> f32 {{ if (cell < count) {{ return score[cell * {size}u + channel]; }} return 0.0; }}
fn arrange{size}(count: u32) {{
  if (alone{size}(count)) {{ return; }}
  var content: array<u32, {size}>; var rounds: array<u32, {size}>;
  for (var k = 0u; k < {size}u; k++) {{ content[k] = k; rounds[k] = k; }}
  for (var k = {size - 1}u; k > 0u; k--) {{ let m = below(k + 1u); let here = content[k]; content[k] = content[m]; content[m] = here; }}
  for (var sweep = 0; sweep < {sweeps}; sweep++) {{
    for (var k = {size - 1}u; k > 0u; k--) {{ let m = below(k + 1u); let here = rounds[k]; rounds[k] = rounds[m]; rounds[m] = here; }}
    for (var n = 0u; n < {size}u; n++) {{
      for (var a = 0u; a < {size}u; a++) {{
        let b = (rounds[n] + {size}u - a) % {size}u; let x = content[a]; let y = content[b];
        if (a >= b || (x >= count && y >= count)) {{ continue; }}
        let loss = score_of(x, a, count) + score_of(y, b, count) - score_of(x, b, count) - score_of(y, a, count);
        if (uniform_() * (1.0 + exp(min(loss, 80.0))) < 1.0) {{ content[a] = y; content[b] = x; }}
      }}
    }}
  }}
  for (var k = 0u; k < {size}u; k++) {{ if (content[k] < count) {{ place[content[k]] = k; }} }}
}}
"""
