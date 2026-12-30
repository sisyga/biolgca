"""Writes recorded programs (:mod:`lgca.fast.program`) as shaders in WGSL, the language of WebGPU.

A program is a list of stages. The compiled core runs a stage operation by operation on blocks of nodes; here a stage
becomes one shader, which a graphics card runs for all nodes at once. Sums over the lattice and the propagation become
shaders of their own.

All arrays lie in one buffer, ``data``, at places that :class:`Memory` gives out: the cells, with volume exclusion as one
bit per channel, and the globals as numbers in single precision. A guard that fails writes its number into ``failed``.
A shader between the stages and those that change the state notes it in ``clock``; the shaders after it do nothing any
more, so that the state stays that of the last whole step. Only the guards use atomic operations: they are slow.

A step may consist of several parts, e.g. rules, the equation of a field and more rules. Every part has its own seed and
constants in ``params``, from ``P`` on. The first shader of such a step keeps a copy of the state.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from importlib import resources
from itertools import groupby

import numpy as np

__all__ = ["Memory", "Pass", "UnsupportedError", "check", "classes", "commits_of", "keep", "stages_of"]

GROUP = 256  # nodes per workgroup
NOWHERE = 0x7fffffff
LARGEST_NODES = 2 ** 24  # their numbers stay exact in single precision
_HEADER = """
@group(0) @binding(0) var<storage, read_write> data: array<u32>;
@group(0) @binding(1) var<storage, read_write> clock: array<u32, 3>;   // guard that failed, steps done, part that failed
@group(0) @binding(2) var<storage, read> params: array<u32>;   // of a part: infinity, seed (2), first step (1), constants
@group(0) @binding(4) var<storage, read_write> table: array<u32>;   // individual cells, see cells.py
const RUNNING = 0xffffffffu;
fn number(at: u32) -> f32 { return bitcast<f32>(data[at]); }
"""
_GUARDS = """
@group(0) @binding(3) var<storage, read_write> failed: atomic<u32>;
fn stop(guard: u32) { atomicMin(&failed, guard); }
"""
PARAMETERS = 4  # words in front of the constants


class UnsupportedError(NotImplementedError):
    """Something that has no shader yet; the text says what."""


@dataclass
class Pass:
    """A shader and the number of entries (nodes, or parts of a sum) that it runs for."""

    code: str
    entries: int | tuple  # ("rows", k): one per k rows of the list of cells
    label: str = ""


class Memory:
    """Places in the buffer ``data``, in words of 32 bits."""

    def __init__(self):
        self.size = 0

    def take(self, words):
        at = self.size
        self.size += int(words) + (-int(words) % 64)
        return at


def library() -> str:
    return resources.files(__package__).joinpath("library.wgsl").read_text(encoding="utf-8")


def shader(body, entries, before="", library_=True, block=0, whole=False) -> str:
    """A whole shader: ``body`` runs for ``i`` from 0 to ``entries - 1``. ``whole``: as many as a workgroup has take part
    in the last one, too, and after a guard that failed, because the ``l``-th of a group waits for the others."""
    if isinstance(entries, tuple):  # the list grows, and the shader stays
        wide, end = "groups.x", ""
    else:
        wide, end = f"{min(-(-entries // GROUP), 65535)}u", f"i >= {entries}u || "
    return (_HEADER + f"const P = {block}u;\n" + (_GUARDS if "stop(" in body else "") + (library() if library_ else "") + before + f"""
@compute @workgroup_size({GROUP}) fn main(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) groups: vec3u, @builtin(local_invocation_index) l: u32) {{
  let i = id.x + id.y * {wide} * {GROUP}u;
  {'' if whole else f"if ({end}clock[0] != RUNNING) {{ return; }}"}
{body}}}
""")


_COMBINE = {1: ("0.0", "{0} + {1}"), 2: ("-3.4028234e38", "max({0}, {1})"), 3: ("3.4028234e38", "min({0}, {1})"), 0: ("0u", "{0} + {1}")}


def together(values, codes, inside, before, after, entries, scan=False, library_=False, block=0, functions="") -> str:
    """A shader in which every workgroup takes its values ``values`` together, in the fast memory that it shares.

    ``codes``: 0 sums of whole numbers, 1 sums, 2 the largest, 3 the smallest. ``inside``: which entries count. ``before``:
    lines in front of the values. ``after``: lines with the results ``a0``, ``a1``, ... for the first of the group; with
    ``scan``, for all of them, each with ``a0``, the sum of the values before its own, ``v0``, and ``all_``, the sum of all.
    """
    kinds = ["u32" if code == 0 else "f32" for code in codes]
    text = functions + "".join(f"var<workgroup> w{k}: array<{kind}, {GROUP}>;\n" for k, kind in enumerate(kinds))
    lines = [*before, f"let inside = {inside};"]
    lines += [f"let v{k} = select({_COMBINE[code][0]}, {value}, inside); w{k}[l] = v{k};" for k, (value, code) in enumerate(zip(values, codes))]
    if scan:
        lines += [f"for (var s = 1u; s < {GROUP}u; s <<= 1u) {{", "workgroupBarrier();",
                  "if ((l & s) != 0u) { w0[l] += w0[(l & ~(s - 1u)) - 1u]; }", "}", "workgroupBarrier();",
                  f"let a0 = w0[l] - v0; let all_ = w0[{GROUP - 1}];", *after]
    else:
        lines += [f"for (var s = {GROUP // 2}u; s > 0u; s >>= 1u) {{", "workgroupBarrier();", "if (l < s) {",
                  *(f"w{k}[l] = {_COMBINE[code][1].format(f'w{k}[l]', f'w{k}[l + s]')};" for k, code in enumerate(codes)), "} }",
                  "if (l == 0u) {", *(f"let a{k} = w{k}[0];" for k in range(len(values))), *after, "}"]
    return shader("  " + "\n  ".join("\n".join(lines).split("\n")) + "\n", entries, text, library_, block, True)


def groups_of(entries) -> tuple[int, int]:
    groups = -(-entries // GROUP)
    wide = min(groups, 65535)
    return wide, -(-groups // wide)


def classes(rows) -> tuple[np.ndarray, np.ndarray]:
    """The different columns of ``rows`` (an array ``(entries, nodes)``) and which of them every node has.

    Nodes in the interior have their neighbours at the same distances, so there are few classes.
    """
    rng = np.random.default_rng(0)
    mark = np.zeros(rows.shape[1], dtype=np.uint64)
    for row in rows:
        mark = mark * np.uint64(0x9E3779B97F4A7C15) + row.astype(np.uint64) * np.uint64(int(rng.integers(1, 2 ** 62)) | 1)
    _, first, number = np.unique(mark, return_index=True, return_inverse=True)
    table = rows[:, first]
    if not all(np.array_equal(own[number], row) for own, row in zip(table, rows)):  # pragma: no cover - two marks alike
        return rows, np.arange(rows.shape[1])
    return table, number


# ------------------------------------------------------------------------------------------ operations

_ONE = {10: "-{0}", 11: "exp_({0})", 12: "ln({0})", 13: "ln_1p({0})", 14: "exp_m1({0})", 15: "tanh_({0})", 16: "sqrt({0})",
        17: "abs({0})", 18: "floor({0})", 19: "ceil({0})", 20: "round({0})", 21: "sine({0})", 22: "cosine({0})",
        23: "flag({0} == 0.0)", 24: "flag(is_finite({0}))", 25: "flag(is_nan({0}))", 26: "sign_({0})", 27: "trunc({0})",
        28: "flag({0} != 0.0)"}
_TWO = {40: "{0} + {1}", 41: "{0} - {1}", 42: "{0} * {1}", 43: "{0} / {1}", 44: "min({0}, {1})", 45: "max({0}, {1})",
        46: "power({0}, {1})", 47: "flag({0} < {1})", 48: "flag({0} <= {1})", 49: "flag({0} == {1})",
        50: "flag({0} != {1})", 51: "{0} * {1}", 52: "max({0}, {1})", 53: "floor_divide({0}, {1})",
        54: "remainder({0}, {1})", 55: "log_add({0}, {1})", 56: "atan2({0}, {1})"}
_NAMES = {93: "categorical", 87: "multinomial", 88: "boltzmann", 89: "softmax", 86: "spread"}


def _instructions(code):
    at = 0
    while at < len(code):
        operation, outs, ins = (int(v) for v in code[at:at + 3])
        yield at, operation, [int(v) for v in code[at + 3:at + 3 + outs]], [int(v) for v in code[at + 3 + outs:at + 3 + outs + ins]]
        at += 3 + outs + ins


@dataclass
class Layout:
    """Where the cells and globals of a lattice lie."""

    nodes: int
    channels: int
    exclusion: bool
    cells: int  # places in ``data``
    next: int
    globals: list  # place of every global
    sizes: list  # 1 or ``nodes``
    most: float  # cells that a channel may hold
    too_many: int
    columns: dict = field(default_factory=dict)  # of the list of cells: number of a global with a value per cell -> column
    list: object = None  # the list of cells, of identity-based models
    words: int = field(init=False)

    def __post_init__(self):
        self.words = -(-self.channels // 32) if self.exclusion else self.channels


class _Stage:
    """Writes the shader of one stage. Registers are used again and again; every value gets a name of its own."""

    def __init__(self, layout, constants, number, tables, sums):
        self.layout, self.constants, self.number, self.tables, self.sums = layout, constants, number, tables, sums
        self.around = {}  # tables of neighbours that the stage uses -> directions
        self.lines, self.functions, self.names, self.count = [], {}, {}, 0
        self.words, self.puts, self.random, self.loop = set(), {}, False, None

    def value(self, register) -> str:
        if register in self.names:
            return self.names[register]
        value = self.constants[register]
        if abs(value) <= 2 ** 20 and value == int(value):
            return f"{int(value)}.0" if value >= 0 else f"({int(value)}.0)"
        return f"c{register}"

    def new(self, register, text) -> None:
        name = f"v{self.count}"
        self.count += 1
        if self.loop is None:
            self.lines.append(f"let {name} = {text};")
        else:  # may be read behind the loop
            self.lines.insert(self.loop, f"var {name}: f32;")
            self.loop += 1
            self.lines.append(f"{name} = {text};")
        self.names[register] = name

    def write(self, code) -> str:
        for _, operation, out, given in _instructions(code):
            self.operation(operation, out, given)
        lines, own = [], self.layout
        used = sorted({k for k in range(len(self.constants)) if any(f"c{k}" in line for line in self.lines)})
        text = "\n".join(self.lines)
        for k in used:
            lines.append(f"let c{k} = bitcast<f32>(params[P + {PARAMETERS + k}u]);")
        for word in sorted(self.words):
            lines.append(f"let w{word} = data[{own.cells + word * own.nodes}u + i];")
        if self.random:
            lines.append(f"start_rng(i, {self.number}u, params[P + 3u] + clock[1]);")
        for table, directions in self.around.items():
            place, class_at, many = self.tables[table]
            lines.append(f"let row{table} = {place}u + data[{class_at}u + i] * {many}u;")
            for k in sorted(directions):
                lines += [f"let e{table}_{k} = data[row{table} + {k}u];", f"let h{table}_{k} = e{table}_{k} != {NOWHERE}u;",
                          f"let j{table}_{k} = i + select(0u, e{table}_{k}, h{table}_{k});"]
        lines.append(text)
        if self.puts:
            if own.exclusion:
                for word in range(own.words):
                    bits = [f"(u32({value}) << {channel % 32}u)" for channel, value in self.puts.items() if channel // 32 == word]
                    lines.append(f"data[{own.next + word * own.nodes}u + i] = {' | '.join(bits) or '0u'};")
            else:
                for channel, value in self.puts.items():
                    lines.append(f"if ({value} > {own.most}) {{ stop({own.too_many}u); }}")
                    lines.append(f"data[{own.next + channel * own.nodes}u + i] = u32({value});")
        return "\n".join("  " + line for line in "\n".join(lines).split("\n")) + "\n"

    # ------------------------------------------------------------------------------ single operations

    def operation(self, operation, out, given):
        own, value = self.layout, self.value
        if operation == 0:
            channel = given[0]
            word = channel // 32 if own.exclusion else channel
            self.words.add(word)
            self.new(out[0], f"f32((w{word} >> {channel % 32}u) & 1u)" if own.exclusion else f"f32(w{word})")
        elif operation == 1:
            at = own.globals[given[0]]
            self.new(out[0], f"number({at}u)" if own.sizes[given[0]] == 1 else f"number({at}u + i)")
        elif operation == 2:
            self.lines.append(f"data[{own.globals[given[0]]}u + i] = bitcast<u32>({value(given[1])});")
        elif operation == 3:
            self.puts[given[0]] = value(given[1])
        elif operation == 4:
            self.lines.append(f"if ({value(given[1])} != 0.0) {{ stop({given[0]}u); }}")
        elif operation == 5:
            self.new(out[0], "f32(params[P + 3u] + clock[1])")
        elif operation in _ONE:
            self.new(out[0], _ONE[operation].format(value(given[0])))
        elif operation in _TWO:
            self.new(out[0], _TWO[operation].format(value(given[0]), value(given[1])))
        elif operation == 60:
            self.new(out[0], f"select({value(given[2])}, {value(given[1])}, {value(given[0])} != 0.0)")
        elif operation == 61:
            self.new(out[0], " + ".join(value(k) for k in given))
        elif operation == 62:
            table = f"t{self.count}"
            self.lines.append(f"var {table} = array<f32, {len(given) - 1}>({', '.join(value(k) for k in given[1:])});")
            self.new(out[0], f"{table}[u32(clamp({value(given[0])}, 0.0, {len(given) - 2}.0))]")
        elif operation == 91:
            self.start_loop(out, given)
        elif operation == 92:
            self.end_loop(given)
        elif operation == 96:
            table, weights = self.sums[given[1]]
            at, terms = own.globals[given[0]], []
            for k, weight in enumerate(weights):
                if weight:
                    self.around.setdefault(table, set()).add(k)
                    term = f"select(0.0, number({at}u + j{table}_{k}), h{table}_{k})"
                    terms.append(term if weight == 1 else f"({float(weight)!r}) * {term}")
            self.new(out[0], " + ".join(terms) or "0.0")
        elif operation >= 80:
            self.random = True
            self.draw(operation, out, [value(k) for k in given])
        else:
            raise UnsupportedError(f"operation {operation}")

    def start_loop(self, out, given):
        """Draws again until a value lies between two others; at most 100 times."""
        self.loop = len(self.lines)
        result, pending = f"v{self.count}", f"v{self.count + 1}"
        self.count += 2
        self.lines += [f"var {result} = inf() - inf();", f"var {pending} = {self.value(given[0])};",
                       "for (var tries = 0; tries < 100; tries++) {"]
        self.names[out[0]], self.names[out[1]] = result, pending

    def end_loop(self, given):
        result, pending, new, low, high = (self.value(k) for k in given[1:6])
        self.lines += [f"if ({pending} != 0.0 && {new} >= {low} && {new} <= {high}) {{ {result} = {new}; {pending} = 0.0; }}",
                       f"if ({pending} == 0.0) {{ break; }}", "}"]
        self.loop = None

    def flags_of(self, out, mask):
        """One result per channel from the bits of a number."""
        name = f"m{self.count}"
        self.lines.append(f"{'let' if self.loop is None else 'let'} {name} = {mask};")
        for k, register in enumerate(out):
            self.new(register, f"f32(({name} >> {k}u) & 1u)")

    def draw(self, operation, out, given):
        size = len(out)
        if operation == 80:
            self.new(out[0], "uniform_()")
        elif operation in (81, 94):
            call = "normal()" if operation == 81 else "exponential()"
            self.new(out[0], call) if not given else self.where(out[0], given[0], call)
        elif operation == 95:
            call = f"gamma({given[0]})"
            self.new(out[0], call) if len(given) == 1 else self.where(out[0], given[1], call)
        elif operation == 82:
            self.new(out[0], f"binomial({given[0]}, {given[1]})")
        elif operation == 83:
            self.new(out[0], f"poisson({given[0]})")
        elif operation == 90:
            self.new(out[0], f"hypergeometric({given[0]}, {given[1]}, {given[2]})")
        elif operation in (84, 85):
            if size > 32:
                raise UnsupportedError("a draw among more than 32 channels")
            every = f"{2 ** size - 1}u"
            if operation == 85:
                every = " | ".join(f"(u32({value}) << {k}u)" for k, value in enumerate(given[1:]))
            self.flags_of(out, f"choose({given[0]}, {every})")
        elif operation == 88:
            if size > 32:
                raise UnsupportedError("a draw among more than 32 channels")
            self.functions["boltzmann", size] = _boltzmann(size)
            self.flags_of(out, f"boltzmann{size}({given[0]}, array<f32, {size}>({', '.join(given[1:])}))")
        elif operation == 93:
            many = len(given) - 1
            self.functions["categorical", many] = _categorical(many)
            self.where(out[0], given[0], f"categorical{many}(array<f32, {many}>({', '.join(given[1:])}))")
        elif operation in (86, 87, 89):
            name = f"m{self.count}"
            if operation == 86:
                weights = ", ".join([f"{1 / size!r}"] * size)
            else:
                weights = ", ".join(given[1:])
            self.functions["multinomial", size] = _multinomial(size)
            kind = "softmax" if operation == 89 else "multinomial"
            self.lines.append(f"var {name} = {kind}{size}({given[0]}, array<f32, {size}>({weights}));")
            for k, register in enumerate(out):
                self.new(register, f"{name}[{k}]")
        else:
            raise UnsupportedError(f"operation {operation}")

    def where(self, register, mask, call):
        """A draw only where the mask is not 0."""
        name = f"d{self.count}"
        self.lines += [f"var {name} = 0.0;", f"if ({mask} != 0.0) {{ {name} = {call}; }}"]
        self.new(register, name)


def _categorical(size) -> str:
    return f"""
fn categorical{size}(scores: array<f32, {size}>) -> f32 {{
  var s = scores; var top = s[0]; var total = 0.0;
  for (var k = 1; k < {size}; k++) {{ top = max(top, s[k]); }}
  for (var k = 0; k < {size}; k++) {{ total += exp(s[k] - top); s[k] = total; }}
  let u = uniform_() * total; var found = 0;
  while (found < {size - 1} && s[found] <= u) {{ found++; }}
  return f32(found);
}}
"""


def _multinomial(size) -> str:
    return f"""
fn multinomial{size}(n: f32, weights: array<f32, {size}>) -> array<f32, {size}> {{
  var p = weights; var out: array<f32, {size}>; var rest = 0.0; var last = 0;
  for (var k = 0; k < {size}; k++) {{ rest += p[k]; if (p[k] > 0.0) {{ last = k; }} }}
  if (n <= {2 * size}.0) {{
    for (var c = 0.0; c < n; c += 1.0) {{
      var u = uniform_() * rest; var k = 0;
      while (k < last && u >= p[k]) {{ u -= p[k]; k++; }}
      out[k] += 1.0;
    }}
    return out;
  }}
  var left = n;
  for (var k = 0; k < last && left > 0.0; k++) {{
    let here = binomial(left, clamp(p[k] / rest, 0.0, 1.0));
    out[k] = here; left -= here; rest -= p[k];
  }}
  out[last] += left;
  return out;
}}
fn softmax{size}(n: f32, scores: array<f32, {size}>) -> array<f32, {size}> {{
  var s = scores; var top = s[0];
  for (var k = 1; k < {size}; k++) {{ top = max(top, s[k]); }}
  for (var k = 0; k < {size}; k++) {{ s[k] = exp(s[k] - top); }}
  return multinomial{size}(n, s);
}}
"""


def _boltzmann(size) -> str:
    """`n` occupied channels with ``P(s) ~ exp(sum of the scores of the occupied channels)``.

    As in the compiled core, from the sums of the weights of all ways to fill the channels from ``k`` on. If more than half
    of the channels are full, the empty ones are drawn. Scores that lie far apart are summed as logarithms.
    """
    if size == 1:
        return "\nfn boltzmann1(n: f32, scores: array<f32, 1>) -> u32 { return u32(n > 0.0); }\n"
    row = size // 2 + 1
    return f"""
var<private> table{size}: array<f32, {(size + 1) * row}>;
fn boltzmann{size}(n: f32, scores: array<f32, {size}>) -> u32 {{
  let every = {2 ** size - 1}u;
  if (n <= 0.0) {{ return 0u; }}
  if (n >= {size}.0) {{ return every; }}
  let holes = n > {size // 2}.0;
  var left = u32(select(n, {size}.0 - n, holes));
  var s = scores; var top = -3.4e38; var low = 3.4e38;
  for (var k = 0; k < {size}; k++) {{ s[k] = select(s[k], -s[k], holes); top = max(top, s[k]); low = min(low, s[k]); }}
  let far = (top - low) * f32(left) > 75.0;
  for (var m = 0u; m <= left; m++) {{ table{size}[{size * row}u + m] = select(select(0.0, 1.0, m == 0u), select(-3e38, 0.0, m == 0u), far); }}
  for (var k = {size - 1}u; k < {size}u; k--) {{
    let here = k * {row}u; let after = here + {row}u;
    if (far) {{
      s[k] -= top; table{size}[here] = 0.0;
      for (var m = 1u; m <= left; m++) {{
        let a = table{size}[after + m]; let b = max(s[k] + table{size}[after + m - 1u], -3e38);
        table{size}[here + m] = max(a, b) + ln_1p(exp(max(min(a, b) - max(a, b), -80.0)));
      }}
    }} else {{
      s[k] = exp(s[k] - top); table{size}[here] = 1.0;
      for (var m = 1u; m <= left; m++) {{ table{size}[here + m] = table{size}[after + m] + s[k] * table{size}[after + m - 1u]; }}
    }}
  }}
  var taken = 0u;
  for (var k = 0u; k < {size}u && left > 0u; k++) {{
    let all_ = table{size}[k * {row}u + left]; let with_ = table{size}[(k + 1u) * {row}u + left - 1u];
    var take = left == {size}u - k;
    if (!take) {{
      if (far) {{ take = uniform_() < exp(s[k] + with_ - all_); }} else {{ take = uniform_() * all_ < s[k] * with_; }}
    }}
    if (take) {{ taken |= 1u << k; left--; }}
  }}
  return select(taken, every ^ taken, holes);
}}
"""


# ---------------------------------------------------------------------------------- between the stages

def _reduction(layout, scratch, code, source, target):
    """The sum, maximum or minimum over all nodes, in rounds of 256 values each."""
    passes, many, at = [], layout.sizes[source], layout.globals[source]
    if many == 1:
        raise UnsupportedError("a sum over the lattice of one number")
    while many > 1:
        to = layout.globals[target] if many <= GROUP else scratch
        passes.append(Pass(together([f"number({at}u + i)"], [code], f"i < {many}u", (), [f"data[{to}u + i / {GROUP}u] = bitcast<u32>(a0);"], many),
                           many, "over the lattice"))
        many, at = -(-many // GROUP), scratch
        scratch += many
    return passes


def _between(layout, scratch, before):
    passes = []
    for code, _, sources, targets, _ in before:
        passes += _reduction(layout, scratch, code, sources[0], targets[0])
    return passes


# ------------------------------------------------------------------------------------- whole programs

def _propagation(layout, moves):
    """The cells of the next step from ``next``. ``moves``: place of the table, of the classes, sources per channel."""
    place, class_at, many = moves
    n, lines = layout.nodes, []
    lines.append(f"let row = {place}u + data[{class_at}u + i] * {layout.channels * many}u;")
    if layout.exclusion:
        lines += [f"var o{word} = 0u;" for word in range(layout.words)]
    for channel in range(layout.channels):
        if not layout.exclusion:
            lines.append(f"var o{channel} = 0u;")
        for source in range(many):
            lines.append(f"{{ let e = data[row + {channel * many + source}u]; let from_ = e & 127u;")
            at = "i + bitcast<u32>(bitcast<i32>(e) >> 7u)"
            if layout.exclusion:
                word = "" if layout.words == 1 else f"(from_ >> 5u) * {n}u + "
                lines.append(f"if (from_ != 127u) {{ o{channel // 32} |= ((data[{layout.next}u + {word}{at}] >> (from_ & 31u)) & 1u) << {channel % 32}u; }} }}")
            else:
                lines.append(f"if (from_ != 127u) {{ o{channel} += data[{layout.next}u + from_ * {n}u + {at}]; }} }}")
    lines += [f"data[{layout.cells + word * n}u + i] = o{word};" for word in range(layout.words)]
    return Pass(shader("\n".join(lines) + "\n", n, library_=False), n, "propagation")


def _copy(layout, pairs, label):
    lines = [f"data[{to}u + i] = data[{at}u + i];" for at, to in pairs]
    return Pass(shader("\n".join(lines) + "\n", layout.nodes, library_=False), layout.nodes, label)


def writes_cells(stages) -> bool:
    return any(operation == 3 for _, code, _ in stages for _, operation, _, _ in _instructions(code))


def check(passes, number, last) -> Pass:
    """Notes a guard of the part ``number`` that failed; the last part counts the step."""
    code = "  clock[1] += 1u;\n" if last else ""
    if any("failed" in own.code for own in passes):
        code = (f"  let own = atomicLoad(&failed);\n  if (own != RUNNING) {{ clock[0] = own; clock[2] = {number}u; return; }}\n{code}")
        return Pass(shader(code, 1, _GUARDS, False), 1, "clock")
    return Pass(shader(code, 1, library_=False), 1, "clock") if code else None


def keep(layout, places, back=False) -> Pass:
    """Copies the words at ``places``, pairs (state, copy), at the start of a step, or back."""
    return _copy(layout, [pair[::-1] if back else pair for pair in places], "copy of the state")


def stages_of(layout, tables, scratch, stages, constants, sums, block) -> list[Pass]:
    """The shaders that calculate, without those that change the state."""
    if layout.nodes >= LARGEST_NODES:
        raise UnsupportedError("a lattice of more than 16 million nodes")
    passes = []
    for number, (before, code, over) in enumerate(stages):
        for of_cells, some in groupby(before, key=lambda work: work[1] > 0 or work[0] > 3):
            passes += layout.list.between(layout, list(some), block, number) if of_cells else _between(layout, scratch, some)
        if len(code) and over:
            stage = layout.list.stage(layout, constants, number, tables, sums, over)
            passes.append(layout.list.cells(stage.write(code), over, block, "".join(stage.functions.values()), f"stage {number}"))
        elif len(code):
            stage = _Stage(layout, constants, number, tables, sums)
            body = stage.write(code)
            passes.append(Pass(shader(body, layout.nodes, "".join(stage.functions.values()), block=block), layout.nodes, f"stage {number}"))
    return passes


def commits_of(layout, moves, stages, commits, propagate, finish=None) -> list[Pass]:
    """The shaders that change the state. ``finish``: what a program leaves in the list of cells."""
    passes = []
    pairs = [(layout.globals[at], layout.globals[to]) for at, to in commits if at != to]
    if pairs:
        passes.append(_copy(layout, pairs, "fields"))
    if finish is not None:
        if propagate:
            passes.append(_propagation(layout, moves))
        else:
            passes.append(_copy(layout, [(layout.next + k * layout.nodes, layout.cells + k * layout.nodes) for k in range(layout.words)], "cells"))
        passes += layout.list.commit(layout, moves, finish, propagate)
    elif writes_cells(stages) or propagate:
        whole = [(layout.cells + word * layout.nodes, layout.next + word * layout.nodes) for word in range(layout.words)]
        if not writes_cells(stages):
            passes.append(_copy(layout, whole, "cells"))
        passes.append(_propagation(layout, moves) if propagate else _copy(layout, [(b, a) for a, b in whole], "cells"))
    return passes
