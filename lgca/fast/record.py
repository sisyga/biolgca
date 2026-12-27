"""Records what a rule computes, as a list of scalar operations at one node.

A rule is run once on arrays that hold no numbers: a :class:`Traced` array of shape ``dims + (...)`` keeps, for
every entry of its trailing axes, the index of the value that the rule computed there, the same for all nodes.
NumPy hands its functions on such arrays to this module, which notes the operation and returns the index of its
result. The rule's code is not analysed, so everything that Python can express works as long as it treats all
nodes alike; what does not (loops over nodes, lists of occupied nodes, ...) raises :class:`TraceError`, and the
rule then runs with NumPy as before.

A rule may branch on the state, ``if np.any(density > 8): ...``. One branch is recorded, with a *guard*: a check
in the program that the state is one for which this branch is right. If it is not, the program changes nothing,
and the rule is recorded again for the other branch (:mod:`lgca.fast.engine`).
"""

from __future__ import annotations

import math

import numpy as np

__all__ = ["OPS", "Recorder", "TraceError", "Traced"]


class TraceError(Exception):
    """The rule does something that cannot be recorded; it runs with NumPy."""


# the codes of rust/src/machine.rs
OPS = {"cell": 0, "global": 1, "store": 2, "put": 3, "guard": 4, "step": 5,
       "neg": 10, "exp": 11, "log": 12, "log1p": 13, "expm1": 14, "tanh": 15, "sqrt": 16, "abs": 17, "floor": 18,
       "ceil": 19, "rint": 20, "sin": 21, "cos": 22, "not": 23, "isfinite": 24, "isnan": 25, "sign": 26, "trunc": 27,
       "bool": 28, "add": 40, "sub": 41, "mul": 42, "div": 43, "min": 44, "max": 45, "pow": 46, "lt": 47, "le": 48,
       "eq": 49, "ne": 50, "and": 51, "or": 52, "floordiv": 53, "mod": 54, "logaddexp": 55, "atan2": 56,
       "where": 60, "sum": 61, "uniform": 80, "normal": 81, "binomial": 82, "poisson": 83, "occupy": 84, "pick": 85,
       "spread": 86, "multinomial": 87, "boltzmann": 88, "softmax": 89, "hypergeometric": 90}
DRAWS = {name for name, code in OPS.items() if 80 <= code <= 90}
LATTICE = {"neighbours", "lattice_sum", "lattice_max", "lattice_min"}  # need the values of other nodes
MOST = float((2 ** 31 - 1) // 256)  # cells per channel that the machine accepts
_LIMIT = 200_000  # operations; more would be slower than NumPy to record

_EVALUATE = {
    "neg": np.negative, "exp": np.exp, "log": np.log, "log1p": np.log1p, "expm1": np.expm1, "tanh": np.tanh,
    "sqrt": np.sqrt, "abs": np.abs, "floor": np.floor, "ceil": np.ceil, "rint": np.rint, "sin": np.sin, "cos": np.cos,
    "not": lambda a: a == 0, "isfinite": np.isfinite, "isnan": np.isnan, "sign": np.sign, "trunc": np.trunc,
    "bool": lambda a: a != 0, "add": np.add, "sub": np.subtract, "mul": np.multiply, "div": np.divide,
    "min": np.minimum, "max": np.maximum, "pow": np.power, "lt": np.less, "le": np.less_equal, "eq": np.equal,
    "ne": np.not_equal, "and": np.logical_and, "or": np.logical_or, "floordiv": np.floor_divide,
    "mod": np.remainder, "logaddexp": np.logaddexp, "atan2": np.arctan2, "where": lambda c, a, b: a if c else b}
_FLAGS = {"not", "isfinite", "isnan", "bool", "lt", "le", "eq", "ne", "and", "or"}  # results are 0 or 1
_COMMUTE = {"add", "mul", "eq", "ne", "and", "or"}
_WHOLE = {"floor", "ceil", "rint", "trunc", "sign", "floordiv", "binomial", "poisson", "spread", "multinomial",
          "softmax", "hypergeometric"}
_KEEP_WHOLE = {"add", "sub", "mul", "min", "max", "neg", "abs", "sum", "mod"}


class Recorder:
    """The operations of a rule in the order they were made; values are numbered.

    ``choices`` are the branches to take, in order, where the rule asks a question about the whole lattice; further
    questions get the likely answer.
    """

    def __init__(self, dims, choices=()):
        self.dims = tuple(dims)
        self.choices = list(choices)
        self.instructions = []  # (name, results, operands, extra)
        self.made_by = {}  # value -> its instruction
        self.constants = {}  # value -> number
        self.bounds = {}  # value -> finite bounds, where they are known: the value is then a number too
        self.flags = set()  # values that are 0 or 1
        self.whole = set()  # values that are integers
        self.guards = []  # value that must be 0, number of the choice
        self.data = []  # values per node that the rule brings along, one flat array each
        self._known = {}
        self._data_index = {}
        self.count = 0

    # ------------------------------------------------------------- values

    def constant(self, number) -> int:
        number = float(number)
        key = ("constant", number if number == number else "nan", math.copysign(1, number))
        value = self._known.get(key)
        if value is None:
            value = self._known[key] = self._new()
            self.constants[value] = number
            if math.isfinite(number):
                self.bounds[value] = (number, number)
                if number == int(number):
                    self.whole.add(value)
                if number in (0.0, 1.0):
                    self.flags.add(value)
        return value

    def _new(self):
        self.count += 1
        if self.count > _LIMIT:
            raise TraceError("the rule is too long to be recorded")
        return self.count - 1

    def source(self, name, extra=None, bounds=None, whole=False, flag=False):
        """A value that is read: ``"cell"`` (extra: channel), ``"global"`` (extra: key) or ``"step"``."""
        key = (name, extra)
        value = self._known.get(key)
        if value is None:
            value = self._known[key] = self._append(name, (), extra)
            if bounds is not None:
                self.bounds[value] = bounds
            if whole:
                self.whole.add(value)
            if flag:
                self.flags.add(value)
        return value

    def _append(self, name, operands, extra=None, results=1):
        made = tuple(self._new() for _ in range(results))
        instruction = (name, made, tuple(operands), extra)
        self.instructions.append(instruction)
        for value in made:
            self.made_by[value] = instruction
        return made[0] if results == 1 else made

    def per_node(self, values) -> int:
        """One value per node from an array of shape ``dims``."""
        values = np.asarray(values, dtype=float)
        first = values.flat[0]
        if np.all(values == first):
            return self.constant(first)
        flat = values.ravel(order="F")
        key = flat.tobytes()
        index = self._data_index.get(key)
        if index is None:
            index = self._data_index[key] = len(self.data)
            self.data.append(flat)
        low, high = float(flat.min()), float(flat.max())
        return self.source("global", ("data", index), (low, high) if math.isfinite(low) and math.isfinite(high) else None,
                           whole=bool(np.all(np.isfinite(flat)) and np.all(flat == np.floor(flat))),
                           flag=bool(np.all((flat == 0) | (flat == 1))))

    # --------------------------------------------------------- operations

    def do(self, name, *operands) -> int:
        """The value of an operation: one that is known already, or a new one."""
        constants = self.constants
        if all(a in constants for a in operands):
            with np.errstate(all="ignore"):
                return self.constant(_EVALUATE[name](*(np.float64(constants[a]) for a in operands)))
        if name in ("and", "or", "not"):  # the machine takes 0 and 1 only
            operands = tuple(self.do("bool", a) for a in operands)
        simple = self._simplify(name, operands)
        if simple is not None:
            return simple
        if name in _COMMUTE:
            operands = tuple(sorted(operands))
        key = (name, operands)
        value = self._known.get(key)
        if value is None:
            value = self._known[key] = self._append(name, operands)
            self._describe(value, name, operands)
        return value

    def _simplify(self, name, operands):
        constants, bounds, flags = self.constants, self.bounds, self.flags
        a = operands[0]
        if len(operands) == 1:
            if name == "bool" and a in flags or name in ("rint", "floor", "ceil", "trunc") and a in self.whole:
                return a
            if name == "isfinite" and a in bounds:
                return self.constant(1)
            if name == "isnan" and a in bounds:
                return self.constant(0)
            if name == "abs" and a in bounds and bounds[a][0] >= 0:
                return a
            if name == "not" and self.made_by[a][0] == "not" and self.made_by[a][2][0] in flags:
                return self.made_by[a][2][0]
            return None
        b = operands[1]
        x, y = constants.get(a), constants.get(b)
        if name == "where":
            c, a, b = operands
            if c in constants:
                return a if constants[c] else b
            if a == b:
                return a
            if c in flags and constants.get(a) == 1 and constants.get(b) == 0:
                return c
            if c in flags and constants.get(a) == 0 and constants.get(b) == 1:
                return self.do("not", c)
            return None
        if name == "add":
            return b if x == 0 else a if y == 0 else None
        if name == "sub":
            return a if y == 0 else self.constant(0) if a == b and a in bounds else None
        if name == "mul":
            if x == 1:
                return b
            if y == 1:
                return a
            if x == 0 and b in bounds or y == 0 and a in bounds:
                return self.constant(0)
            return a if a == b and a in flags else None
        if name == "div":
            return a if y == 1 else None
        if name == "pow":
            return a if y == 1 else self.do("mul", a, a) if y == 2 else self.constant(1) if y == 0 else None
        if name == "and":
            if x is not None or y is not None:
                number, other = (x, b) if x is not None else (y, a)
                return self.do("bool", other) if number else self.constant(0)
            return self.do("bool", a) if a == b else None
        if name == "or":
            if x is not None or y is not None:
                number, other = (x, b) if x is not None else (y, a)
                return self.constant(1) if number else self.do("bool", other)
            return self.do("bool", a) if a == b else None
        if a not in bounds or b not in bounds:
            return None
        (low, high), (low2, high2) = bounds[a], bounds[b]
        if name == "min":
            return a if high <= low2 or a == b else b if high2 <= low else None
        if name == "max":
            return a if low >= high2 or a == b else b if low2 >= high else None
        if name == "lt":
            if high < low2:
                return self.constant(1)
            if low >= high2 or a == b:
                return self.constant(0)
            if x == 0 and b in flags:  # 0 < b
                return b
            if y == 1 and a in flags:  # a < 1
                return self.do("not", a)
        if name == "le":
            if high <= low2 or a == b:
                return self.constant(1)
            if low > high2:
                return self.constant(0)
            if x == 1 and b in flags:
                return b
            if y == 0 and a in flags:
                return self.do("not", a)
        if name in ("eq", "ne"):
            if high < low2 or high2 < low:
                return self.constant(name == "ne")
            if a == b:
                return self.constant(name == "eq")
            for number, other in ((x, b), (y, a)):
                if number in (0, 1) and other in flags:
                    return other if (number == 1) == (name == "eq") else self.do("not", other)
        return None

    def _describe(self, value, name, operands):
        """What is known about a new value: bounds, whole numbers, flags."""
        if name in _FLAGS:
            self.bounds[value] = (0.0, 1.0)
            self.flags.add(value)
            self.whole.add(value)
            return
        if name in _WHOLE or name in _KEEP_WHOLE and all(a in self.whole for a in operands):
            self.whole.add(value)
        if name == "where":
            _, a, b = operands
            if a in self.flags and b in self.flags:
                self.flags.add(value)
            if a in self.whole and b in self.whole:
                self.whole.add(value)
            if a in self.bounds and b in self.bounds:
                self.bounds[value] = (min(self.bounds[a][0], self.bounds[b][0]), max(self.bounds[a][1], self.bounds[b][1]))
            return
        if name in ("mul", "min", "max") and all(a in self.flags for a in operands):
            self.flags.add(value)
        if not all(a in self.bounds for a in operands):
            return
        with np.errstate(all="ignore"):
            found = _bounds(name, [self.bounds[a] for a in operands])
        if found is not None and all(map(math.isfinite, found)):
            self.bounds[value] = (float(found[0]), float(found[1]))

    def add_up(self, values) -> int:
        """The sum of several values."""
        constant = math.fsum(self.constants[v] for v in values if v in self.constants)
        rest = [v for v in values if v not in self.constants]
        if constant:
            rest.append(self.constant(constant))
        if not rest:
            return self.constant(0)
        if len(rest) == 1:
            return rest[0]
        if len(rest) == 2:
            return self.do("add", *rest)
        key = ("sum", tuple(sorted(rest)))
        value = self._known.get(key)
        if value is None:
            value = self._known[key] = self._append("sum", key[1])
            if all(v in self.whole for v in rest):
                self.whole.add(value)
            if all(v in self.bounds for v in rest):
                self.bounds[value] = (sum(self.bounds[v][0] for v in rest), sum(self.bounds[v][1] for v in rest))
        return value

    def draw(self, name, operands=(), results=1):
        """Random numbers: never the same as those of another draw."""
        if name == "binomial":
            number, p = operands
            if self.constants.get(p) == 0 or self.constants.get(number) == 0:
                return self.constant(0)
            if self.constants.get(p) == 1:
                return number
            if number in self.flags:  # at most one cell: a number for all nodes is faster than a choice
                return self.do("and", number, self.do("lt", self.draw("uniform"), p))
        if results == 1 and name in ("occupy", "pick", "spread", "multinomial", "boltzmann", "softmax"):
            if name in ("spread", "multinomial", "softmax"):
                return (operands[0],)
            if name == "pick":
                return (self.do("and", self.do("bool", operands[0]), operands[1]),)
            return (self.do("bool", operands[0]),)
        made = self._append(name, operands, results=results)
        many = made if results > 1 else (made,)
        for value in many:
            if name in ("occupy", "pick", "boltzmann"):
                self.flags.add(value)
                self.bounds[value] = (0.0, 1.0)
                self.whole.add(value)
            elif name in ("binomial", "spread", "multinomial", "softmax", "hypergeometric"):
                self.whole.add(value)
                if operands[0] in self.bounds:
                    self.bounds[value] = (0.0, max(self.bounds[operands[0]][1], 0.0))
            elif name == "uniform":
                self.bounds[value] = (0.0, 1.0)
            elif name == "normal":
                self.bounds[value] = (-40.0, 40.0)
            elif name == "poisson":
                self.whole.add(value)
                self.bounds[value] = (0.0, 1e18)
        return made

    def neighbours(self, value, table, weights) -> int:
        """``Σ weights[i] · value`` at the neighbours that the ``table`` of the engine gives."""
        if self.constants.get(value) == 0 or not any(weights):
            return self.constant(0)
        value = self._node_value(value)
        key = ("neighbours", value, table, tuple(weights))
        made = self._known.get(key)
        if made is None:
            made = self._known[key] = self._append("neighbours", (value,), (table, tuple(weights)))
            if value in self.bounds:
                low, high = self.bounds[value]
                ends = [sorted((w * min(low, 0.0), w * max(high, 0.0))) for w in weights]
                self.bounds[made] = (sum(e[0] for e in ends), sum(e[1] for e in ends))
            if value in self.whole and all(w == int(w) for w in weights):
                self.whole.add(made)
        return made

    def over_lattice(self, name, value) -> int:
        """``"lattice_sum"``, ``"lattice_max"`` or ``"lattice_min"`` of a value over all nodes."""
        if value in self.constants:
            nodes = math.prod(self.dims)
            return self.constant(self.constants[value] * nodes) if name == "lattice_sum" else value
        key = (name, value)
        made = self._known.get(key)
        if made is None:
            made = self._known[key] = self._append(name, (self._node_value(value),))
            if value in self.whole:
                self.whole.add(made)
            if name != "lattice_sum":
                if value in self.flags:
                    self.flags.add(made)
                if value in self.bounds:
                    self.bounds[made] = self.bounds[value]
            elif value in self.bounds:
                nodes = math.prod(self.dims)
                self.bounds[made] = (nodes * self.bounds[value][0], nodes * self.bounds[value][1])
        return made

    def _node_value(self, value):
        """A constant as a value that can be stored for every node."""
        if value not in self.constants:
            return value
        key = ("everywhere", value)
        if key not in self._known:
            made = self._known[key] = self._append("sum", (value,))
            if value in self.bounds:
                self.bounds[made] = self.bounds[value]
            for known in (self.whole, self.flags):
                if value in known:
                    known.add(made)
        return self._known[key]

    # ------------------------------------------------------------ branches

    def decide(self, value) -> bool:
        """The answer to ``bool(value)`` for a value of the whole lattice, with a guard that it holds."""
        if value in self.constants:
            return bool(self.constants[value])
        number = len(self.guards)
        answer = self.choices[number] if number < len(self.choices) else self._likely(value)
        if number >= len(self.choices):
            self.choices.append(answer)
        self.guards.append((self._violated(value, answer), number))
        return answer

    def _likely(self, value):
        """Questions in rules are mostly checks: nothing is negative anywhere, all is finite."""
        name, _, operands, _ = self.made_by[value]
        if name == "not":
            return not self._likely(operands[0])
        return name == "lattice_min"

    def _violated(self, value, answer):
        """The values (0: fine) that show that ``bool(value)`` is not ``answer``, at the node where it is seen."""
        name, _, operands, _ = self.made_by[value]
        if name == "not":
            return self._violated(operands[0], not answer)
        if name == "bool":
            return self._violated(operands[0], answer)
        if name == "lattice_max" and operands[0] in self.flags and not answer:
            return (operands[0],)  # any(...) is false if it is false at every node: no need for two passes
        if name == "lattice_min" and operands[0] in self.flags and answer:
            return (self.do("not", operands[0]),)
        if name == "or" and not answer or name == "and" and answer:
            return self._violated(operands[0], answer) + self._violated(operands[1], answer)
        return (self.do("not", value) if answer else value,)


def _bounds(name, given):
    if name in ("add", "sub", "mul"):
        (a, b), (c, d) = given
        if name == "add":
            return a + c, b + d
        if name == "sub":
            return a - d, b - c
        ends = (a * c, a * d, b * c, b * d)
        return min(ends), max(ends)
    if name == "div":
        (a, b), (c, d) = given
        if c > 0 or d < 0:
            ends = (a / c, a / d, b / c, b / d)
            return min(ends), max(ends)
        return None
    if name in ("min", "max"):
        pick = min if name == "min" else max
        return pick(given[0][0], given[1][0]), pick(given[0][1], given[1][1])
    if name == "logaddexp":
        return tuple(np.logaddexp(given[0][k], given[1][k]) for k in (0, 1))
    a, b = given[0]
    if name == "neg":
        return -b, -a
    if name == "abs":
        return (0.0 if a <= 0 <= b else min(abs(a), abs(b))), max(abs(a), abs(b))
    if name in ("sin", "cos", "sign"):
        return -1.0, 1.0
    if name == "atan2":
        return -math.pi, math.pi
    if name in ("log", "sqrt") and a <= (0 if name == "log" else -1e-300) or name == "log1p" and a <= -1:
        return None
    if name in ("exp", "log", "log1p", "expm1", "tanh", "sqrt", "floor", "ceil", "rint", "trunc"):
        return _EVALUATE[name](a), _EVALUATE[name](b)
    return None


class Traced:
    """An array of a rule that is being recorded: ``ids`` numbers the values of its trailing axes.

    ``leads`` tells whether the lattice axes stand in front (one value per node), else the array has the same
    values at all nodes, e.g. ``np.max(density)``. ``kind`` is ``"b"``, ``"i"`` or ``"f"``.
    """

    __array_priority__ = 1000
    __hash__ = None

    def __init__(self, recorder, ids, kind, leads=True, writeable=True):
        self.recorder, self.kind, self.leads, self.writeable = recorder, kind, leads, writeable
        self.ids = np.asarray(ids, dtype=np.int64)

    @property
    def __class__(self):  # rules ask isinstance(values, np.ndarray)
        return np.ndarray

    def __repr__(self):
        return f"<recorded array, shape {self.shape}, {self.dtype}>"

    # ---------------------------------------------------------- as an array

    @property
    def shape(self):
        return (self.recorder.dims if self.leads else ()) + self.ids.shape

    @property
    def ndim(self):
        return len(self.shape)

    @property
    def size(self):
        return math.prod(self.shape)

    @property
    def dtype(self):
        return _DTYPES[self.kind]

    @property
    def flags(self):
        return _Flags(self)

    @property
    def T(self):
        if self.ndim < 2:
            return self
        raise TraceError("arrays of the lattice cannot be transposed as a whole")

    @property
    def real(self):
        return self

    def __len__(self):
        if not self.shape:
            raise TypeError("len() of unsized object")
        return self.shape[0]

    def __iter__(self):
        if self.leads or not self.ids.ndim:
            raise TraceError("a loop over the nodes")
        return iter([self[index] for index in range(len(self.ids))])

    def __bool__(self):
        if self.leads or self.ids.size != 1:
            raise TraceError("a question about single nodes (if ... of an array); use np.where")
        return self.recorder.decide(int(self.ids.reshape(-1)[0]))

    def _no_number(self, *args, **kwargs):
        raise TraceError("a number that the rule reads from the state, e.g. float(...), int(...) or an index")

    __float__ = __int__ = __index__ = __complex__ = item = tolist = __array__ = tobytes = _no_number
    __array_interface__ = property(_no_number)

    def _like(self, ids, kind=None, leads=None):
        return Traced(self.recorder, ids, self.kind if kind is None else kind, self.leads if leads is None else leads)

    # ------------------------------------------------------------- indexing

    def _trailing(self, index):
        """The part of an index that belongs to the trailing axes; the lattice axes must be taken whole."""
        index = index if isinstance(index, tuple) else (index,)
        if any(isinstance(item, Traced) for item in index):
            raise TraceError("a selection of nodes or cells by the state (values[mask]); use np.where")
        if not self.leads:
            return index
        used = sum(np.ndim(item) if _is_mask(item) else 1 for item in index if item is not None and item is not Ellipsis)
        dims = len(self.recorder.dims)
        whole = [isinstance(item, slice) and item == slice(None) for item in index]
        places = [place for place, item in enumerate(index) if item is Ellipsis]
        if places:
            if used <= self.ids.ndim and places[0] == 0:
                return index
            index = (index[:places[0]] + (slice(None),) * (self.ndim - used) + index[places[0] + 1:])
            whole = [isinstance(item, slice) and item == slice(None) for item in index]
        if len(index) < dims:
            index, whole = index + (slice(None),) * (dims - len(index)), whole + [True] * (dims - len(index))
        if not all(whole[:dims]):
            raise TraceError("single nodes or rows of the lattice")
        return index[dims:] + ((Ellipsis,) if len(index) == dims else ())

    def __getitem__(self, index):
        if isinstance(index, Traced):
            return _Selected(self, index)
        index = self._trailing(index)
        arrays = [place for place, item in enumerate(index) if isinstance(item, (list, np.ndarray))]
        if self.leads and arrays and arrays[-1] - arrays[0] >= len(arrays):
            raise TraceError("index arrays with a slice between them")
        ids = self.ids[index]
        return Traced(self.recorder, ids, self.kind, self.leads, self.writeable)

    def __setitem__(self, index, value):
        if not self.writeable:
            raise ValueError("assignment destination is read-only")
        rec = self.recorder
        if isinstance(index, tuple) and len(index) == 2 and index[0] is Ellipsis and isinstance(index[1], Traced):
            index = index[1]
        if isinstance(index, Traced):  # values[mask] = value
            if index.kind != "b" or index.leads != self.leads or index.ids.ndim > self.ids.ndim:
                raise TraceError("assignment to entries chosen by the state")
            if isinstance(value, _Selected):
                if value.mask.ids.shape != index.ids.shape or not np.array_equal(value.mask.ids, index.ids):
                    raise TraceError("assignment between different selections")
                value = value.values
            elif np.ndim(value) > self.ids.ndim - index.ids.ndim:
                raise TraceError("assignment of an array to entries chosen by the state")
            mask = index.ids.reshape(index.ids.shape + (1,) * (self.ids.ndim - index.ids.ndim))
            new, kind = _values(rec, self._assigned(value, self.ids.ndim), self.leads)
            self.ids[...] = _each(rec, "where", mask, _cast(rec, new, kind, self.kind), self.ids)
            return
        index = self._trailing(index)
        new, kind = _values(rec, self._assigned(value, self.ids[index].ndim), self.leads)
        self.ids[index] = _cast(rec, new, kind, self.kind)

    def _assigned(self, value, trailing):
        """A plain array that is assigned to entries with ``trailing`` axes, with the lattice axes written out."""
        return _on_lattice(self.recorder, value, trailing) if self.leads and not isinstance(value, Traced) else value

    # ------------------------------------------------------------ operators

    def __array_ufunc__(self, ufunc, method, *inputs, out=None, where=True, **options):
        if method == "at" or options.pop("casting", None) not in (None, "unsafe", "same_kind"):
            raise TraceError(f"np.{ufunc.__name__}.{method}")
        dtype = options.pop("dtype", None)
        if method == "reduce":
            result = _reduce_ufunc(ufunc, inputs[0], options)
        elif method == "__call__" and not options:
            function = _UFUNCS.get(ufunc.__name__)
            if function is None:
                raise TraceError(f"np.{ufunc.__name__}")
            result = function(self.recorder, *inputs)
        else:
            raise TraceError(f"np.{ufunc.__name__}.{method}")
        if dtype is not None:
            result = result.astype(dtype)
        if out is None:
            if where is not True:
                raise TraceError("where= without out=")
            return result
        target = out[0]
        if not isinstance(target, Traced):
            raise TraceError("values of the state written into an array of numbers")
        if _ORDER[result.kind] > _ORDER[target.kind] and dtype is None:
            raise TypeError(f"Cannot cast ufunc {ufunc.__name__!r} output from {result.dtype} to {target.dtype}")
        if where is True:
            target[...] = result
        else:
            target[...] = where_(self.recorder, where, result, target)
        return target

    def __array_function__(self, function, types, args, kwargs):
        handler = _FUNCTIONS.get(function)
        if handler is None:
            raise TraceError(f"np.{getattr(function, '__name__', function)}")
        return handler(*args, **kwargs)

    # -------------------------------------------------------------- methods

    def copy(self, order="C"):
        return self._like(self.ids.copy())

    __copy__ = copy

    def __deepcopy__(self, memo):
        return self.copy()

    def astype(self, dtype, copy=True, **_):
        kind = _kind(dtype)
        return self._like(_cast(self.recorder, self.ids, self.kind, kind).copy(), kind)

    def view(self, dtype=None):
        if dtype is None:
            return Traced(self.recorder, self.ids, self.kind, self.leads, self.writeable)
        kind = _kind(dtype)
        if kind != self.kind and not (self.kind == "b" and kind == "i"):
            raise TraceError("a view as another type")
        return Traced(self.recorder, self.ids, kind, self.leads, self.writeable)

    def reshape(self, *shape, order="C"):
        shape = shape[0] if len(shape) == 1 and not isinstance(shape[0], (int, np.integer)) else shape
        dims = self.recorder.dims if self.leads else ()
        if tuple(shape[:len(dims)]) != dims:
            raise TraceError("another shape of the lattice")
        return Traced(self.recorder, self.ids.reshape(tuple(shape[len(dims):])), self.kind, self.leads, self.writeable)

    def _shaped(self, function):
        return self._like(function(self.ids))

    def _axis(self, axis):
        """An axis as one of the trailing axes, or None for a lattice axis."""
        axis = int(axis)
        axis += self.ndim if axis < 0 else 0
        first = len(self.recorder.dims) if self.leads else 0
        if not 0 <= axis < self.ndim:
            raise ValueError(f"axis {axis} is out of bounds for an array of dimension {self.ndim}")
        return axis - first if axis >= first else None

    def _trailing_axis(self, axis):
        found = self._axis(axis)
        if found is None:
            raise TraceError("an operation along a lattice axis")
        return found

    def swapaxes(self, a, b):
        return Traced(self.recorder, self.ids.swapaxes(self._trailing_axis(a), self._trailing_axis(b)), self.kind,
                      self.leads, self.writeable)

    def transpose(self, *axes):
        axes = axes[0] if len(axes) == 1 and isinstance(axes[0], (tuple, list)) else axes
        dims = len(self.recorder.dims) if self.leads else 0
        if len(axes) != self.ndim or [a % self.ndim for a in axes[:dims]] != list(range(dims)):
            raise TraceError("arrays of the lattice cannot be transposed as a whole")
        return self._shaped(lambda ids: ids.transpose([self._trailing_axis(a) for a in axes[dims:]]))

    def squeeze(self, axis=None):
        if axis is None:
            return self._shaped(np.squeeze)
        return self._shaped(lambda ids: ids.squeeze(self._trailing_axis(axis)))

    def ravel(self, order="C"):
        if self.leads:
            raise TraceError("the nodes in one row")
        return self._shaped(np.ravel)

    flatten = ravel

    def fill(self, value):
        self[...] = value

    def nonzero(self):
        raise TraceError("a list of nodes")

    def _reduced(self, name, axis=None, keepdims=False, dtype=None):
        """Reduce the array with ``"sum"``, ``"max"``, ``"min"``, ``"or"``, ``"and"`` or ``"mul"``."""
        rec, dims = self.recorder, len(self.recorder.dims) if self.leads else 0
        axes = tuple(range(self.ndim)) if axis is None else tuple(axis) if isinstance(axis, (tuple, list)) else (axis,)
        trailing = [self._axis(a) for a in axes]
        lattice = trailing.count(None)
        if lattice not in (0, dims):
            raise TraceError("an operation along a lattice axis")
        if keepdims and lattice:
            raise TraceError("keepdims over the lattice")
        trailing = sorted(a for a in trailing if a is not None)
        ids = np.moveaxis(self.ids, trailing, range(-len(trailing), 0)) if trailing else self.ids[..., None]
        kept = ids.shape[:ids.ndim - max(len(trailing), 1)]
        rows = ids.reshape((-1, math.prod(ids.shape[len(kept):]))) if ids.size else np.zeros((math.prod(kept), 0), int)
        if name in ("or", "and"):
            rows, kind = _cast(rec, rows, self.kind, "b"), "b"
        else:
            kind = "i" if self.kind == "b" and name in ("sum", "mul") else self.kind
        if not rows.shape[1] and name in ("max", "min"):
            raise ValueError("zero-size array to reduction operation which has no identity")
        over = {"sum": "lattice_sum", "max": "lattice_max", "or": "lattice_max", "min": "lattice_min",
                "and": "lattice_min"}.get(name)
        if lattice and over is None:
            raise TraceError("a product over the lattice")
        result = np.empty(len(rows), dtype=np.int64)
        for index, row in enumerate(rows.tolist()):
            if name == "sum":
                value = rec.add_up(row)
            elif not row:
                value = rec.constant(name in ("and", "mul"))
            else:
                value = row[0]
                for other in row[1:]:
                    value = rec.do(name, value, other)
            result[index] = rec.over_lattice(over, value) if lattice else value
        result = result.reshape(kept)
        if keepdims:
            result = np.expand_dims(result, tuple(trailing))
        made = self._like(result, kind, self.leads and not lattice)
        return made if dtype is None else made.astype(dtype)

    def sum(self, axis=None, dtype=None, out=None, keepdims=False, **more):
        _plain(out, more)
        return self._reduced("sum", axis, keepdims, dtype)

    def prod(self, axis=None, dtype=None, out=None, keepdims=False, **more):
        _plain(out, more)
        return self._reduced("mul", axis, keepdims, dtype)

    def any(self, axis=None, out=None, keepdims=False, **more):
        _plain(out, more)
        return self._reduced("or", axis, keepdims)

    def all(self, axis=None, out=None, keepdims=False, **more):
        _plain(out, more)
        return self._reduced("and", axis, keepdims)

    def max(self, axis=None, out=None, keepdims=False, **more):
        _plain(out, more)
        return self._reduced("max", axis, keepdims)

    def min(self, axis=None, out=None, keepdims=False, **more):
        _plain(out, more)
        return self._reduced("min", axis, keepdims)

    def mean(self, axis=None, dtype=None, out=None, keepdims=False, **more):
        _plain(out, more)
        total = self._reduced("sum", axis, keepdims)
        return total / (self.size / max(total.size, 1))

    def var(self, axis=None, dtype=None, out=None, ddof=0, keepdims=False, **more):
        _plain(out, more)
        if axis is None or self._axis(axis) is None:
            raise TraceError("a variance over the lattice")
        length = self.shape[axis]
        difference = self - self.mean(axis, keepdims=True)
        return (difference * difference).sum(axis, keepdims=keepdims) / (length - ddof)

    def std(self, axis=None, dtype=None, out=None, ddof=0, keepdims=False, **more):
        return np.sqrt(self.var(axis, dtype, out, ddof, keepdims, **more))

    def cumsum(self, axis=None, dtype=None, out=None):
        _plain(out, {})
        if axis is None:
            raise TraceError("a running sum over the lattice")
        axis = self._trailing_axis(axis)
        ids = np.moveaxis(self.ids, axis, -1).copy()
        for index in range(1, ids.shape[-1]):
            ids[..., index] = _each(self.recorder, "add", ids[..., index - 1], ids[..., index])
        return self._like(np.moveaxis(ids, -1, axis), "i" if self.kind == "b" else self.kind)

    def _extreme(self, axis, compare):
        """argmax and argmin along a trailing axis: the first of equal values."""
        if axis is None:
            raise TraceError("the place of the largest value of the lattice")
        rec, ids = self.recorder, np.moveaxis(self.ids, self._trailing_axis(axis), -1)
        best, place = ids[..., 0], np.full(ids.shape[:-1], rec.constant(0))
        for index in range(1, ids.shape[-1]):
            pair = (best, ids[..., index]) if compare == "max" else (ids[..., index], best)
            better = _each(rec, "lt", *pair)
            best = _each(rec, "where", better, ids[..., index], best)
            place = _each(rec, "where", better, rec.constant(index), place)
        return self._like(place, "i")

    def argmax(self, axis=None, **_):
        return self._extreme(axis, "max")

    def argmin(self, axis=None, **_):
        return self._extreme(axis, "min")

    def clip(self, min=None, max=None, **_):  # noqa: A002 - NumPy's names
        return _clip(self, min, max)

    def round(self, decimals=0, **_):
        return _round(self, decimals)

    def dot(self, other):
        return self @ other

    def take(self, indices, axis=None, **_):
        return _take(self, indices, axis)

    def repeat(self, repeats, axis=None):
        return _shaped_by(np.repeat)(self, repeats, axis=axis)


def _operator(name, swapped=False):
    ufunc = getattr(np, name)

    def method(self, other):
        if isinstance(other, _Selected):
            return NotImplemented
        return ufunc(other, self) if swapped else ufunc(self, other)

    return method


def _in_place(name):
    ufunc = getattr(np, name)

    def method(self, other):
        return ufunc(self, other, out=(self,))

    return method


for _symbol, _name in {"add": "add", "sub": "subtract", "mul": "multiply", "truediv": "true_divide",
                       "floordiv": "floor_divide", "mod": "remainder", "pow": "power", "and": "bitwise_and",
                       "or": "bitwise_or", "xor": "bitwise_xor", "matmul": "matmul"}.items():
    setattr(Traced, f"__{_symbol}__", _operator(_name))
    setattr(Traced, f"__r{_symbol}__", _operator(_name, swapped=True))
    setattr(Traced, f"__i{_symbol}__", _in_place(_name))
for _symbol, _name in {"lt": "less", "le": "less_equal", "gt": "greater", "ge": "greater_equal", "eq": "equal",
                       "ne": "not_equal"}.items():
    setattr(Traced, f"__{_symbol}__", _operator(_name))
for _symbol, _name in {"neg": "negative", "pos": "positive", "abs": "absolute", "invert": "invert"}.items():
    setattr(Traced, f"__{_symbol}__", lambda self, ufunc=getattr(np, _name): ufunc(self))


class _Flags:
    def __init__(self, array):
        object.__setattr__(self, "_array", array)

    def __setattr__(self, name, value):
        if name != "writeable":
            raise TraceError("flags of an array")
        self._array.writeable = bool(value)

    @property
    def writeable(self):
        return self._array.writeable


class _Selected:
    """``values[mask]`` with a mask of the state: it can only be assigned to the same selection."""

    __array_ufunc__ = None

    def __init__(self, values, mask):
        self.values, self.mask = values, mask

    def __getattr__(self, name):
        raise TraceError("a selection of nodes or cells by the state (values[mask]); use np.where")


# -------------------------------------------------------------------- helpers

_DTYPES = {"b": np.dtype(bool), "i": np.dtype(np.int64), "f": np.dtype(float)}
_ORDER = {"b": 0, "i": 1, "f": 2}


def _plain(out, more):
    if out is not None or any(value is not np._NoValue for value in more.values()):
        raise TraceError("an option of a NumPy function: " + ", ".join(more) + (" out" if out is not None else ""))


def _is_mask(item):
    return isinstance(item, np.ndarray) and item.dtype == bool


def _kind(dtype):
    kind = np.dtype(dtype).kind
    if kind not in "biuf":
        raise TraceError(f"values of type {np.dtype(dtype)}")
    return "i" if kind == "u" else kind


def _cast(rec, ids, kind, to):
    if kind == to or to == "f" or kind == "b":
        return np.asarray(ids)
    return _each(rec, "bool" if to == "b" else "trunc", ids)


def _each(rec, name, *arrays):
    """An operation on arrays of value numbers, which broadcast."""
    arrays = np.broadcast_arrays(*arrays)
    shape = arrays[0].shape
    if not shape:
        return np.asarray(rec.do(name, *(int(a) for a in arrays)), dtype=np.int64)
    result = [rec.do(name, *operands) for operands in zip(*(a.ravel().tolist() for a in arrays))]
    return np.array(result, dtype=np.int64).reshape(shape)


def _values(rec, value, leads=True):
    """Value numbers for the trailing axes of anything that a rule combines with an array of the state."""
    if isinstance(value, Traced):
        if value.leads and not leads:
            raise TraceError("one value per node where one for all is needed")
        return value.ids, value.kind
    if isinstance(value, _Selected):
        raise TraceError("a selection of nodes or cells by the state (values[mask]); use np.where")
    array = np.asarray(value)
    kind = _kind(array.dtype) if array.dtype != object else _refuse_objects()
    dims = rec.dims
    if array.ndim >= len(dims) and array.shape[:len(dims)] == dims and leads:
        rows = array.reshape((-1,) + array.shape[len(dims):])
        ids = np.empty(array.shape[len(dims):], dtype=np.int64)
        for index in np.ndindex(ids.shape):
            ids[index] = rec.per_node(rows[(slice(None),) + index].reshape(dims))
        return ids, kind
    if array.size > 100_000:
        raise TraceError("a large array of numbers")
    ids = np.array([rec.constant(number) for number in array.ravel().tolist()], dtype=np.int64)
    return ids.reshape(array.shape), kind


def _refuse_objects():
    raise TraceError("a list that mixes arrays of the state")


def _on_lattice(rec, value, trailing):
    """A plain array that broadcasts to ``dims`` and ``trailing`` more axes, e.g. one value per row, with these axes."""
    if isinstance(value, _Selected):
        return value
    array, dims = np.asarray(value), len(rec.dims)
    if array.ndim <= trailing:
        return array
    missing = dims + trailing - array.ndim
    if missing < 0:
        raise TraceError("arrays whose axes do not match the lattice")
    array = array.reshape((1,) * missing + array.shape)
    return np.broadcast_to(array, rec.dims + array.shape[dims:])


def _together(rec, values):
    """Value numbers of several operands with the trailing shapes that NumPy would broadcast."""
    leads = any(isinstance(value, Traced) and value.leads for value in values)
    trailing = max((value.ids.ndim for value in values if isinstance(value, Traced) and value.leads), default=None)
    ids, kinds = [], []
    for value in values:
        if leads and not isinstance(value, Traced):
            value = _on_lattice(rec, value, trailing)
        own, kind = _values(rec, value, leads)
        if leads and isinstance(value, Traced) and value.leads and own.ndim != trailing:
            raise TraceError("arrays whose axes do not match the lattice")
        ids.append(own)
        kinds.append(kind)
    return ids, kinds, leads


def _elementwise(name, kind=None, needs=None):
    """A ufunc that is one operation; ``kind`` of the result, None for that of the operands."""

    def function(rec, *values):
        ids, kinds, leads = _together(rec, values)
        if needs == "f" and max(kinds, key=_ORDER.get) == "b" and name in ("sub", "neg"):
            raise TypeError("numpy boolean subtract, the `-` operator, is not supported")
        return Traced(rec, _each(rec, name, *ids), kind or max(kinds, key=_ORDER.get), leads)

    return function


def _of_kinds(for_flags, for_numbers):
    """``for_flags`` for boolean operands, else ``for_numbers`` (None: cannot be recorded)."""

    def function(rec, *values):
        _, kinds, _ = _together(rec, values)
        chosen = for_flags if all(kind == "b" for kind in kinds) else for_numbers
        if chosen is None:
            raise TraceError("an operation on the bits of whole numbers")
        return chosen(rec, *values)

    return function


def _swapped(function):
    return lambda rec, a, b: function(rec, b, a)


def _whole_division(name):
    def function(rec, a, b):
        ids, kinds, leads = _together(rec, (a, b))
        kind = max(kinds, key=_ORDER.get)
        if kind == "b":
            kind = "i"
        result = _each(rec, name, *ids)
        if kind == "i":  # NumPy: 0 for a division by 0
            result = _each(rec, "where", _each(rec, "eq", ids[1], rec.constant(0)), rec.constant(0), result)
        return Traced(rec, result, kind, leads)

    return function


def _power(rec, a, b):
    result = _elementwise("pow")(rec, a, b)
    if result.kind == "b":
        result = result.view(int)
    if result.kind == "i" and (isinstance(b, Traced) or np.any(np.asarray(b) < 0)):
        raise TraceError("whole numbers to a power of the state")
    return result


def _matmul(rec, a, b):
    (left, right), kinds, leads = _together_matmul(rec, a, b)
    kind = max(kinds, key=_ORDER.get)
    row, column = left.ndim == 1, right.ndim == 1
    left, right = left[None, :] if row else left, right[:, None] if column else right
    if left.shape[-1] != right.shape[-2]:
        raise ValueError("matmul: Input operand 1 has a mismatch in its core dimension")
    products = _each(rec, "mul", left[..., :, None, :], np.moveaxis(right, -1, -2)[..., None, :, :])
    flat = products.reshape(-1, products.shape[-1])
    ids = np.array([rec.add_up(line) for line in flat.tolist()], dtype=np.int64).reshape(products.shape[:-1])
    ids = ids[..., 0] if column else ids
    if row:
        ids = ids[..., 0] if column else ids[..., 0, :]
    return Traced(rec, ids, "i" if kind == "b" else kind, leads)


def _together_matmul(rec, a, b):
    leads = any(isinstance(value, Traced) and value.leads for value in (a, b))
    pairs = []
    for value in (a, b):
        ids, kind = _values(rec, value, leads)
        if isinstance(value, Traced) and value.leads and ids.ndim < (1 if value is a else 2):
            raise TraceError("a matrix product along the lattice")
        pairs.append((ids, kind))
    return [ids for ids, _ in pairs], [kind for _, kind in pairs], leads


def _compose(function):
    """A ufunc written with others."""
    return lambda rec, *values: function(*values)


_LESS, _LESS_EQUAL = _elementwise("lt", "b"), _elementwise("le", "b")
_AND = lambda rec, a, b: _elementwise("and", "b")(rec, a, b)  # noqa: E731
_UFUNCS = {
    "add": _of_kinds(_elementwise("or", "b"), _elementwise("add")),
    "subtract": _elementwise("sub", needs="f"), "negative": _elementwise("neg", needs="f"),
    "multiply": _of_kinds(_elementwise("and", "b"), _elementwise("mul")),
    "divide": _elementwise("div", "f"), "true_divide": _elementwise("div", "f"),
    "floor_divide": _whole_division("floordiv"), "remainder": _whole_division("mod"), "power": _power,
    "float_power": _elementwise("pow", "f"), "positive": _compose(lambda a: a.copy()),
    "absolute": _elementwise("abs"), "fabs": _elementwise("abs", "f"), "sign": _elementwise("sign"),
    "square": _compose(lambda a: a * a), "reciprocal": _compose(lambda a: 1.0 / a),
    "rint": _elementwise("rint", "f"), "logaddexp": _elementwise("logaddexp", "f"),
    "arctan2": _elementwise("atan2", "f"), "arctan": _compose(lambda a: np.arctan2(a, 1.0)),
    "hypot": _compose(lambda a, b: np.sqrt(a * a + b * b)),
    "tan": _compose(lambda a: np.sin(a) / np.cos(a)), "sinh": _compose(lambda a: (np.exp(a) - np.exp(-a)) / 2),
    "cosh": _compose(lambda a: (np.exp(a) + np.exp(-a)) / 2),
    "log2": _compose(lambda a: np.log(a) / math.log(2)), "log10": _compose(lambda a: np.log(a) / math.log(10)),
    "exp2": _compose(lambda a: np.exp(a * math.log(2))),
    "deg2rad": _compose(lambda a: a * (math.pi / 180)), "radians": _compose(lambda a: a * (math.pi / 180)),
    "rad2deg": _compose(lambda a: a * (180 / math.pi)), "degrees": _compose(lambda a: a * (180 / math.pi)),
    "heaviside": _compose(lambda a, b: np.where(a == 0, b, np.where(a > 0, 1.0, 0.0))),
    "isfinite": _elementwise("isfinite", "b"), "isnan": _elementwise("isnan", "b"),
    "isinf": _compose(lambda a: ~(np.isfinite(a) | np.isnan(a))),
    "less": _LESS, "less_equal": _LESS_EQUAL, "greater": _swapped(_LESS), "greater_equal": _swapped(_LESS_EQUAL),
    "equal": _elementwise("eq", "b"), "not_equal": _elementwise("ne", "b"),
    "logical_and": _elementwise("and", "b"), "logical_or": _elementwise("or", "b"),
    "logical_not": _elementwise("not", "b"), "logical_xor": _compose(lambda a, b: (a != 0) != (b != 0)),
    "bitwise_and": _of_kinds(_elementwise("and", "b"), None), "bitwise_or": _of_kinds(_elementwise("or", "b"), None),
    "bitwise_xor": _of_kinds(_elementwise("ne", "b"), None),
    "invert": _of_kinds(_elementwise("not", "b"), _compose(lambda a: -a - 1)),
    "minimum": _elementwise("min"), "maximum": _elementwise("max"),
    "clip": _compose(lambda a, low, high: _clip(a, low, high)), "matmul": _matmul,
}
for _name in ("exp", "log", "log1p", "expm1", "tanh", "sqrt", "sin", "cos"):
    _UFUNCS[_name] = _elementwise(_name, "f")
for _name in ("floor", "ceil", "trunc"):
    _UFUNCS[_name] = _elementwise(_name)


def _reduce_ufunc(ufunc, array, options):
    name = {"add": "sum", "multiply": "prod", "maximum": "max", "minimum": "min", "logical_or": "any",
            "logical_and": "all", "bitwise_or": "any", "bitwise_and": "all"}.get(ufunc.__name__)
    options = {key: value for key, value in options.items() if value is not np._NoValue}
    if name is None or set(options) - {"axis", "keepdims"}:
        raise TraceError(f"np.{ufunc.__name__}.reduce")
    return getattr(array, name)(axis=options.get("axis", 0), keepdims=options.get("keepdims", False))


# ------------------------------------------------------ functions of NumPy

def _recorder_of(*values):
    for value in values:
        if isinstance(value, Traced):
            return value.recorder
        if isinstance(value, (list, tuple)):
            found = _recorder_of(*value)
            if found is not None:
                return found
    return None


def where_(rec, condition, a, b):
    ids, kinds, leads = _together(rec, (condition, a, b))
    kind = max(kinds[1:], key=_ORDER.get)
    return Traced(rec, _each(rec, "where", *ids), kind, leads)


def _where(condition, *values):
    if len(values) != 2:
        raise TraceError("a list of nodes")
    return where_(_recorder_of(condition, *values), condition, *values)


def _clip(a, a_min=None, a_max=None, out=None, *, min=None, max=None, **_):  # noqa: A002 - NumPy's names
    _plain(out, {})
    low, high = a_min if min is None else min, a_max if max is None else max
    if low is not None:
        a = np.maximum(a, low)
    return a if high is None else np.minimum(a, high)


def _round(a, decimals=0, out=None):
    _plain(out, {})
    if decimals:
        return np.rint(a * 10.0 ** decimals) / 10.0 ** decimals
    return a.copy() if a.kind != "f" else np.rint(a)


def _shaped_by(function):
    """A function that only moves values, along trailing axes."""

    def apply(array, *args, axis=None, **kwargs):
        if axis is None:
            raise TraceError(f"np.{function.__name__} over the lattice")
        axes = tuple(array._trailing_axis(a) for a in axis) if isinstance(axis, tuple) else array._trailing_axis(axis)
        return array._like(function(array.ids, *args, axis=axes, **kwargs))

    return apply


def _take(array, indices, axis=None, out=None, mode="raise"):
    if isinstance(indices, Traced):
        raise TraceError("an index that depends on the state")
    return _shaped_by(np.take)(array, np.asarray(indices), axis=axis)


def _joined(arrays, axis, new_axis):
    rec = _recorder_of(arrays)
    leads = any(isinstance(a, Traced) and a.leads for a in arrays)
    first = len(rec.dims) if leads else 0
    pairs = []
    for array in arrays:
        if leads and not isinstance(array, Traced) and np.shape(array)[:first] != rec.dims:
            raise TraceError("arrays whose axes do not match the lattice")
        pairs.append(_values(rec, array, leads) if not (isinstance(array, Traced) and not array.leads and leads)
                     else (_refuse_objects(), ""))
    dimension = first + pairs[0][0].ndim + (1 if new_axis else 0)
    axis = axis + dimension if axis < 0 else axis
    if axis < first:
        raise TraceError("arrays joined along a lattice axis")
    kind = max((kind for _, kind in pairs), key=_ORDER.get)
    ids = [ids for ids, _ in pairs]
    if new_axis:
        ids = np.stack(np.broadcast_arrays(*ids) if len({i.shape for i in ids}) == 1 else ids, axis - first)
    else:
        ids = np.concatenate(ids, axis - first)
    return Traced(rec, ids, kind, leads)


def broadcast_to(array, shape, subok=False):
    if not isinstance(array, Traced):
        return np.broadcast_to(array, shape, subok)
    shape, rec = (shape,) if isinstance(shape, (int, np.integer)) else tuple(shape), array.recorder
    dims = len(rec.dims)
    onto_lattice = shape[:dims] == rec.dims and (array.leads or len(shape) >= dims + array.ids.ndim)
    if array.leads and (not onto_lattice or len(shape) != dims + array.ids.ndim):
        raise ValueError(f"operands could not be broadcast together with remapped shapes: {array.shape} and {shape}")
    return Traced(rec, np.broadcast_to(array.ids, shape[dims:] if onto_lattice else shape), array.kind, onto_lattice,
                  writeable=False)


def _broadcast_arrays(*arrays, subok=False):
    rec = _recorder_of(*arrays)
    ids, kinds, leads = _together(rec, arrays)
    return tuple(Traced(rec, own, kind, leads) for own, kind in zip(np.broadcast_arrays(*ids), kinds))


def _einsum(subscripts, *operands, **options):
    """Sums over trailing axes, e.g. ``"...ab,ai,bi->...i"``, term by term."""
    if options.pop("optimize", None) not in (None, True, False) or options or "->" not in subscripts:
        raise TraceError("np.einsum with options")
    rec = _recorder_of(*operands)
    inputs, output = subscripts.replace(" ", "").split("->")
    inputs = inputs.split(",")
    leads = any(isinstance(value, Traced) and value.leads for value in operands)
    arrays, kinds, sizes = [], [], {}
    for labels, value in zip(inputs, operands):
        ids, kind = _values(rec, value, leads)
        labels = labels.replace("...", "")
        if len(labels) != ids.ndim:
            raise TraceError("np.einsum over the lattice")
        sizes.update(zip(labels, ids.shape))
        arrays.append((labels, ids))
        kinds.append(kind)
    output = output.replace("...", "")
    summed = [label for label in sizes if label not in output]
    result = np.empty([sizes[label] for label in output], dtype=np.int64)
    for place in np.ndindex(result.shape):
        at, terms = dict(zip(output, place)), []
        for rest in np.ndindex(*(sizes[label] for label in summed)):
            at.update(zip(summed, rest))
            term = None
            for labels, ids in arrays:
                factor = int(ids[tuple(at[label] for label in labels)])
                term = factor if term is None else rec.do("mul", term, factor)
            terms.append(term)
        result[place] = rec.add_up(terms)
    kind = max(kinds, key=_ORDER.get)
    return Traced(rec, result, "i" if kind == "b" else kind, leads)


def _norm(x, ord=None, axis=None, keepdims=False):  # noqa: A002 - NumPy's names
    if axis is None or isinstance(axis, tuple) and len(axis) > 1 or ord not in (None, 2, 1, np.inf):
        raise TraceError("np.linalg.norm over the lattice")
    if ord in (1, np.inf):
        size = np.abs(x)
        return size.sum(axis=axis, keepdims=keepdims) if ord == 1 else size.max(axis=axis, keepdims=keepdims)
    return np.sqrt((x * x).sum(axis=axis, keepdims=keepdims))


def _filled_like(number):
    def function(array, dtype=None, order="K", subok=True, shape=None, **_):
        if shape is not None:
            raise TraceError("another shape")
        kind = array.kind if dtype is None else _kind(dtype)
        return array._like(np.full(array.ids.shape, array.recorder.constant(number)), kind)

    return function


def _full_like(array, fill_value, dtype=None, **_):
    made = _filled_like(0)(array, dtype)
    made[...] = fill_value
    return made


def _array_equal(a, b, equal_nan=False):
    if np.shape(a) != np.shape(b):
        return False
    return np.all(np.equal(a, b))


def _allclose(a, b, rtol=1e-05, atol=1e-08, equal_nan=False):
    return np.all(np.abs(a - b) <= atol + rtol * np.abs(b))


def _isclose(a, b, rtol=1e-05, atol=1e-08, equal_nan=False):
    return np.abs(a - b) <= atol + rtol * np.abs(b)


def _average(a, axis=None, weights=None, returned=False, **_):
    if weights is None or returned:
        raise TraceError("np.average")
    if np.ndim(weights) != np.ndim(a):
        weights = np.asarray(weights)
        a = np.moveaxis(a, axis, -1)
        axis = -1
    return (a * weights).sum(axis=axis) / np.sum(np.broadcast_to(weights, a.shape[-np.ndim(weights):]), axis=axis)


def _select(conditions, choices, default=0):
    result = default
    for condition, choice in zip(reversed(conditions), reversed(choices)):
        result = np.where(condition, choice, result)
    return result


def _nan_to_num(x, copy=True, nan=0.0, posinf=None, neginf=None):
    largest = np.finfo(float).max
    x = np.where(np.isnan(x), nan, x)
    return np.clip(x, -largest if neginf is None else neginf, largest if posinf is None else posinf)


def _moved(function):
    def apply(array, source, destination=None):
        ids = function(array.ids, array._trailing_axis(source), array._trailing_axis(destination))
        return array._like(ids)

    return apply


def _expand_dims(array, axis):
    axes = axis if isinstance(axis, tuple) else (axis,)
    first, new = len(array.recorder.dims) if array.leads else 0, array.ndim + len(axes)
    axes = [a + new if a < 0 else a for a in axes]
    if min(axes) < first:
        raise TraceError("a new axis in front of the lattice")
    return array._like(np.expand_dims(array.ids, tuple(a - first for a in axes)))


def _method(name):
    def function(a, *args, **kwargs):
        if not isinstance(a, Traced):
            raise TraceError(f"np.{name} of a list of arrays")
        return getattr(a, name)(*args, **{key: value for key, value in kwargs.items() if value is not np._NoValue})

    return function


_FUNCTIONS = {
    np.where: _where, np.clip: _clip, np.round: _round, np.around: _round, np.take: _take, np.einsum: _einsum,
    np.concatenate: lambda arrays, axis=0, **more: _joined(arrays, _some(axis), False),
    np.stack: lambda arrays, axis=0, **more: _joined(arrays, axis, True),
    np.broadcast_to: broadcast_to, np.broadcast_arrays: _broadcast_arrays, np.linalg.norm: _norm,
    np.zeros_like: _filled_like(0), np.empty_like: _filled_like(0), np.ones_like: _filled_like(1),
    np.full_like: _full_like, np.array_equal: _array_equal, np.allclose: _allclose, np.isclose: _isclose,
    np.average: _average, np.select: _select, np.nan_to_num: _nan_to_num,
    np.swapaxes: _moved(np.swapaxes), np.moveaxis: _moved(np.moveaxis), np.expand_dims: _expand_dims,
    np.copyto: lambda target, source, casting=None, where=True: (
        target.__setitem__(..., source) if where is True else target.__setitem__(..., np.where(where, source, target))),
    np.amax: _method("max"), np.amin: _method("min"), np.dot: lambda a, b, out=None: a @ b,
    np.count_nonzero: lambda a, axis=None, *, keepdims=False: (a != 0).sum(axis=axis, keepdims=keepdims),
    np.roll: lambda a, shift, axis=None: _shaped_by(np.roll)(a, shift, axis=axis),
    np.flip: lambda a, axis=None: _shaped_by(np.flip)(a, axis=axis),
    np.repeat: lambda a, repeats, axis=None: _shaped_by(np.repeat)(a, repeats, axis=axis),
    np.ndim: lambda a: a.ndim, np.shape: lambda a: a.shape,
    np.size: lambda a, axis=None: a.size if axis is None else a.shape[axis],
    np.diff: lambda a, n=1, axis=-1, **_: _diff(a, n, axis), np.real: lambda a: a,
}
for _name in ("sum", "prod", "any", "all", "max", "min", "mean", "var", "std", "cumsum", "argmax", "argmin", "squeeze",
              "transpose", "copy", "reshape", "ravel", "nonzero"):
    _FUNCTIONS[getattr(np, _name)] = _method(_name)


def _some(axis):
    if axis is None:
        raise TraceError("arrays joined to one row")
    return axis


def _diff(array, n, axis):
    for _ in range(n):
        last = array.shape[axis]
        array = np.take(array, range(1, last), axis=axis) - np.take(array, range(last - 1), axis=axis)
    return array
