"""What somebody who watches a model gets to see of it, computed on the graphics card: sums over the lattice after every
step, and the cells and fields of the present state packed for a picture (:mod:`lgca.studio.frames`)."""

from __future__ import annotations

import numpy as np

from .translate import GROUP, Pass, shader

__all__ = ["ROWS", "Tally", "picture"]

ROWS = 1024  # steps whose sums wait on the card


class Tally:
    """Sums over the lattice after every step: cells per channel, nodes with cells, and some fields (name -> index of
    the global).

    A row holds them for one step, in this order, and at its end the sum of all cells in single precision, which shows
    where the whole numbers have run over.
    """

    def __init__(self, core, fields):
        self.names, self.fields = tuple(fields), tuple(core.places[index] for index in fields.values())
        self.width = core.channels + 1 + len(self.fields) + 1
        self.at = core.memory.take(ROWS * self.width)
        blocks, room = core.nodes, 0
        while blocks > 1:
            blocks = -(-blocks // GROUP)
            room += blocks
        self.scratch = core.memory.take(max(room, 1) * self.width)

    def passes(self, layout) -> list[Pass]:
        channels, whole = layout.channels, layout.channels + 1
        reals = range(whole, self.width)
        passes, source, to, entries = [], None, self.scratch, layout.nodes
        while True:
            rows, entries = entries, -(-entries // GROUP)
            lines = [f"var s{k} = 0u;" for k in range(whole)] + [f"var s{k} = 0.0;" for k in reals]
            lines.append(f"for (var n = i * {GROUP}u; n < min((i + 1u) * {GROUP}u, {rows}u); n += 16u) {{")
            lines += [f"var p{k} = 0.0;" for k in reals]  # sums of sums lose fewer digits
            lines.append(f"for (var m = n; m < min(n + 16u, {rows}u); m++) {{")
            if source is None:
                lines += [f"let w{word} = data[{layout.cells + word * layout.nodes}u + m];" for word in range(layout.words)]
                for k in range(channels):
                    lines.append(f"s{k} += (w{k // 32} >> {k % 32}u) & 1u;" if layout.exclusion else f"s{k} += w{k};")
                lines.append(f"s{channels} += u32(({' | '.join(f'w{word}' for word in range(layout.words))}) != 0u);")
                lines += [f"p{whole + k} += number({at}u + m);" for k, at in enumerate(self.fields)]
                if not layout.exclusion:
                    lines.append(f"p{self.width - 1} += {' + '.join(f'f32(w{word})' for word in range(layout.words))};")
            else:
                lines.append(f"let row = {source}u + m * {self.width}u;")
                lines += [f"s{k} += data[row + {k}u];" for k in range(whole)] + [f"p{k} += number(row + {k}u);" for k in reals]
            lines += ["}", *(f"s{k} += p{k};" for k in reals), "}"]
            last = entries == 1
            lines.append(f"let out = {self.at}u + (clock[1] - 1u) * {self.width}u;" if last else
                         f"let out = {to}u + i * {self.width}u;")
            lines += [f"data[out + {k}u] = s{k};" for k in range(whole)] + [f"data[out + {k}u] = bitcast<u32>(s{k});" for k in reals]
            passes.append(Pass(shader("  " + "\n  ".join(lines) + "\n", entries, library_=False), entries, "sums"))
            if last:
                return passes
            source, to = to, to + entries * self.width

    def read(self, words, channels):
        """From the words of some rows: cells per channel, nodes with cells, sums of the fields; the cells are None where
        there are too many for the card to count."""
        rows = words.reshape(-1, self.width)
        reals = rows[:, channels + 1:].view(np.float32).astype(float)
        cells = rows[:, :channels].astype(np.int64)
        return None if reals[:, -1].max(initial=0) > 2 ** 31 else (cells, rows[:, channels].astype(np.int64), reals[:, :-1])


def picture(layout, dims, to, size, fields) -> tuple[list[Pass], int]:
    """The shaders that write a picture to the place ``to``, node after node in the order of NumPy, and its words.

    First the cells: with volume exclusion and at most 32 channels the bits of a node as a number of ``size`` bits;
    otherwise every channel as one, and the guard fails if one does not fit. Then the values of each of the ``fields``
    (places) in single precision.
    """
    lx, ly, lz = (*dims, 1, 1)[:3]
    order = f"""fn node_of(n: u32) -> u32 {{   // the place in the core of a node of NumPy
  let rest = n % {ly * lz}u;
  return n / {ly * lz}u + {lx}u * (rest / {lz}u + {ly}u * (rest % {lz}u));
}}
"""
    each, whole = 32 // size, layout.exclusion and layout.channels <= 32
    count = layout.nodes if whole else layout.nodes * layout.channels
    words = -(-count // each)
    lines = ["var word = 0u;", f"for (var k = 0u; k < {each}u; k++) {{", f"let n = i * {each}u + k;", f"if (n >= {count}u) {{ break; }}"]
    if whole:
        lines.append(f"word |= data[{layout.cells}u + node_of(n)] << (k * {size}u);" if size < 32 else
                     f"word = data[{layout.cells}u + node_of(n)];")
    else:
        lines += [f"let node = node_of(n / {layout.channels}u); let channel = n % {layout.channels}u;"]
        if layout.exclusion:
            lines.append(f"let value = (data[{layout.cells}u + (channel >> 5u) * {layout.nodes}u + node] >> (channel & 31u)) & 1u;")
        else:
            lines.append(f"let value = data[{layout.cells}u + channel * {layout.nodes}u + node];")
            if size < 32:
                lines.append(f"if (value > {2 ** size - 1}u) {{ stop(0u); }}")
        lines.append(f"word |= value << (k * {size}u);" if size < 32 else "word = value;")
    lines += ["}", f"data[{to}u + i] = word;"]
    passes = [Pass(shader("  " + "\n  ".join(lines) + "\n", words, order, False), words, "picture")]
    for k, field in enumerate(fields):
        line = f"  data[{to + words + k * layout.nodes}u + i] = data[{field}u + node_of(i)];\n"
        passes.append(Pass(shader(line, layout.nodes, order, False), layout.nodes, "picture of a field"))
    return passes, words + len(fields) * layout.nodes
