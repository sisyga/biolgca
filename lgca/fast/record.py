"""Records what a rule computes, as a list of scalar operations at one node, or for one cell.

A rule is run once on arrays that hold no numbers: a :class:`Traced` array of shape ``dims + (...)`` keeps, for
every entry of its trailing axes, the index of the value that the rule computed there, the same for all nodes.
In identity-based models, arrays with one entry per cell (:class:`Axis`) are recorded alike. A selection of nodes or
cells, ``values[mask]``, is computed for all of them and remembers the mask, so that no lists have to be made.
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
import threading

import numpy as np

__all__ = ["OPS", "Axis", "Positions", "Recorder", "Size", "TraceError", "Traced"]


class TraceError(Exception):
    """The rule does something that cannot be recorded; it runs with NumPy.

    The last one is kept, because a rule may catch it, e.g. with ``except Exception``, and go on to do something else than
    it would with numbers.
    """

    def __init__(self, *args):
        super().__init__(*args)
        _LAST.error = self

    @staticmethod
    def last(forget=False) -> TraceError | None:
        """The last one raised in this thread since it was forgotten."""
        error = getattr(_LAST, "error", None)
        if forget:
            _LAST.error = None
        return error


_LAST = threading.local()


# the codes of rust/src/machine.rs
OPS = {"cell": 0, "global": 1, "store": 2, "put": 3, "guard": 4, "step": 5, "table": 6, "trait": 7, "gather": 8,
       "carry": 9,
       "neg": 10, "exp": 11, "log": 12, "log1p": 13, "expm1": 14, "tanh": 15, "sqrt": 16, "abs": 17, "floor": 18,
       "ceil": 19, "rint": 20, "sin": 21, "cos": 22, "not": 23, "isfinite": 24, "isnan": 25, "sign": 26, "trunc": 27,
       "bool": 28, "add": 40, "sub": 41, "mul": 42, "div": 43, "min": 44, "max": 45, "pow": 46, "lt": 47, "le": 48,
       "eq": 49, "ne": 50, "and": 51, "or": 52, "floordiv": 53, "mod": 54, "logaddexp": 55, "atan2": 56,
       "where": 60, "sum": 61, "lookup": 62,
       "uniform": 80, "normal": 81, "binomial": 82, "poisson": 83, "occupy": 84, "pick": 85,
       "spread": 86, "multinomial": 87, "boltzmann": 88, "softmax": 89, "hypergeometric": 90, "repeat": 91, "until": 92,
       "categorical": 93, "exponential": 94, "gamma": 95}
DRAWS = {name for name, code in OPS.items() if 80 <= code} - {"repeat", "until"} | {"redraw"}
# need the values of other nodes or cells, or change the table of cells: done between two passes over the lattice
LATTICE = {"neighbours", "lattice_sum", "lattice_max", "lattice_min", "count", "tally", "choose", "place", "arrange",
           "divide", "found"}
MOST = float((2 ** 31 - 1) // 256)  # cells per channel that the machine accepts
_ENTRIES = 64  # of a table that is read at an index that depends on the state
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
        self.domain = {}  # value -> 0: one per node; 1, 2, ...: one per cell (see Axis); None: the same everywhere
        self.population = None  # the cells of an identity-based model (cells.py)
        self._known = {}
        self._data_index = {}
        self.count = 0

    # ------------------------------------------------------------- values

    def constant(self, number) -> int:
        number = float(number)
        key = ("constant", "nan" if math.isnan(number) else number, math.copysign(1, number))
        value = self._known.get(key)
        if value is None:
            value = self._known[key] = self._new()
            self.constants[value] = number
            self.domain[value] = None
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

    def source(self, name, extra=None, bounds=None, whole=False, flag=False, domain=0, after=()):
        """A value that is read: ``"cell"`` (extra: channel), ``"global"`` (extra: key) or ``"step"``; of cells
        ``"table"`` (extra: 0 channel, 1 label, 2 node) and ``"trait"`` (extra: name). ``after``: what has to be
        there before."""
        key = (name, extra, domain)
        value = self._known.get(key)
        if value is None:
            value = self._known[key] = self._append(name, after, extra, domain=None if name == "step" else domain)
            if bounds is not None:
                self.bounds[value] = bounds
            if whole:
                self.whole.add(value)
            if flag:
                self.flags.add(value)
        return value

    def _append(self, name, operands, extra=None, results=1, domain="as the operands"):
        made = tuple(self._new() for _ in range(results))
        instruction = (name, made, tuple(operands), extra)
        self.instructions.append(instruction)
        if domain == "as the operands":
            domain = self._common(operands)
        for value in made:
            self.made_by[value] = instruction
            self.domain[value] = domain
        return made[0] if results == 1 else made

    def _common(self, values):
        domains = {self.domain[value] for value in values} - {None}
        if len(domains) > 1:
            raise TraceError("arrays of nodes combined with arrays of cells")
        return domains.pop() if domains else None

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
            if name in ("rint", "floor", "ceil", "trunc", "bool") and self.made_by[a][0] == "where" and a not in flags:
                _, x, y = self.made_by[a][2]
                if x in constants and y in constants:
                    return self.do("where", self.made_by[a][2][0], self.do(name, x), self.do(name, y))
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
            if c in flags and (a == c or constants.get(a) == 1) and b in flags:
                return self.do("or", c, b)
            if c in flags and constants.get(b) == 0 and a in flags:
                return self.do("and", c, a)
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
        if name in ("min", "max"):
            most = math.inf if name == "min" else -math.inf
            if x == most or y == most:
                return b if x == most else a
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
        if self.population is not None:
            rest = self._cells_at_nodes(rest)
            if len(rest) < 3:
                return self.add_up(rest)
        key = ("sum", tuple(sorted(rest)))
        value = self._known.get(key)
        if value is None:
            value = self._known[key] = self._append("sum", key[1])
            if all(v in self.whole for v in rest):
                self.whole.add(value)
            if all(v in self.bounds for v in rest):
                self.bounds[value] = (sum(self.bounds[v][0] for v in rest), sum(self.bounds[v][1] for v in rest))
        return value

    def _cells_at_nodes(self, values):
        """The values, with the numbers of cells in all channels of a node replaced by the number at the node."""
        for value in values:
            name, results, operands, _ = self.made_by[value] if value not in self.constants else ("", (), (), None)
            if name == "count" and all(values.count(result) == 1 for result in results):
                rest = [other for other in values if other not in results]
                return self._cells_at_nodes([*rest, self.tally(operands[0], self.domain[operands[1]])])
        return values

    def draw(self, name, operands=(), results=1, domain=None, mask=None):
        """Random numbers: never the same as those of another draw. ``domain``: as in :attr:`domain`; that of the
        operands if it is not given, else one draw per node. ``mask``: the entries that are needed."""
        if domain is None:
            domain = self._common(operands) or 0
        if name == "categorical":
            operands = (self.constant(1) if mask is None else mask, *operands)
        elif mask is not None and self.constants.get(mask) != 1:
            if name in ("normal", "exponential", "gamma"):  # not drawn elsewhere
                operands = (*operands, mask)
            elif name in ("binomial", "poisson"):
                operands = (self.do("where", mask, operands[0], self.constant(0)), *operands[1:])
        if name == "binomial":
            number, p = operands
            if self.constants.get(p) == 0 or self.constants.get(number) == 0:
                return self.constant(0)
            if self.constants.get(p) == 1:
                return number
            if number in self.flags:  # at most one cell: a number for all nodes is faster than a choice
                return self.do("and", number, self.do("lt", self.draw("uniform", domain=domain), p))
        if results == 1 and name in ("occupy", "pick", "spread", "multinomial", "boltzmann", "softmax"):
            if name in ("spread", "multinomial", "softmax"):
                return (operands[0],)
            if name == "pick":
                return (self.do("and", self.do("bool", operands[0]), operands[1]),)
            return (self.do("bool", operands[0]),)
        made = self._append(name, operands, results=results, domain=domain)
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
            elif name == "exponential":
                self.bounds[value] = (0.0, 40.0)
            elif name == "categorical":
                self.whole.add(value)
                self.bounds[value] = (0.0, len(operands) - 2.0)
            elif name == "poisson":
                self.whole.add(value)
                self.bounds[value] = (0.0, 1e18)
        return made

    def neighbours(self, value, table, weights) -> int:
        """``Σ weights[i] · value`` at the neighbours that the ``table`` of the engine gives."""
        if self.constants.get(value) == 0 or not any(weights):
            return self.constant(0)
        value = self.everywhere(value)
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

    def over(self, name, value, axis=None) -> int:
        """``"lattice_sum"``, ``"lattice_max"`` or ``"lattice_min"`` of a value over all nodes, or over an ``axis``."""
        domain, one = (0, None) if axis is None else (axis.domain, axis.mask)
        everywhere = one is None or self.constants.get(one) == 1
        if value in self.constants and domain == 0 and everywhere:
            nodes = math.prod(self.dims)
            return self.constant(self.constants[value] * nodes) if name == "lattice_sum" else value
        if value in self.constants and name != "lattice_sum":
            return value
        if not everywhere:
            if value in self.flags and name != "lattice_min":
                value = self.do("and", one, value)
            elif value in self.flags:
                value = self.do("or", self.do("not", one), value)
            else:
                value = self.do("where", one, value, self.constant(
                    {"lattice_sum": 0, "lattice_max": -math.inf, "lattice_min": math.inf}[name]))
        value = self.everywhere(value, domain)
        key = (name, value)
        made = self._known.get(key)
        if made is None:
            made = self._known[key] = self._append(name, (value,), domain=None)
            if value in self.whole:
                self.whole.add(made)
            if name != "lattice_sum":
                if value in self.flags:
                    self.flags.add(made)
                if value in self.bounds:
                    self.bounds[made] = self.bounds[value]
            elif value in self.bounds and domain == 0:
                nodes = math.prod(self.dims)
                self.bounds[made] = (nodes * self.bounds[value][0], nodes * self.bounds[value][1])
        return made

    def everywhere(self, value, domain=0):
        """A value that is the same everywhere as one that can be stored for every node, or every cell."""
        if self.domain[value] is not None:
            return value
        key = ("everywhere", value, domain)
        if key not in self._known:
            self._known[key] = self._like(self._append("sum", (value,), domain=domain), value)
        return self._known[key]

    def _like(self, made, value):
        """``made`` has the values of ``value``, perhaps at other places."""
        if value in self.bounds:
            self.bounds[made] = self.bounds[value]
        for known in (self.whole, self.flags):
            if value in known:
                known.add(made)
        return made

    # --------------------------------------------------------------- cells

    def after(self, domain):
        """What must have happened before cells of this version of the table exist."""
        return (self.population.divided[domain],) if domain > 1 else ()

    def gather(self, value, domain) -> int:
        """The value of the node of every cell."""
        return self._moved("gather", value, domain, self.after(domain))

    def carry(self, value, domain) -> int:
        """The value of every cell of a version of the table, for daughters that of their mother; ``value``: one per
        cell of the version before, or of the same."""
        return self._moved("carry", value, domain, self.after(domain))

    def _moved(self, name, value, domain, after):
        if self.domain[value] is None:
            return value
        key = (name, value, domain)
        if key not in self._known:
            self._known[key] = self._like(self._append(name, (value, *after), domain=domain), value)
        return self._known[key]

    def lookup(self, index, values) -> int:
        """``values[index]`` for the value ``index``, a whole number from 0 to ``len(values) - 1``."""
        low, high = self.bounds.get(index, (-1, math.inf))
        if index not in self.whole or low < 0 or high > len(values) - 1 or len(values) > _ENTRIES:
            raise TraceError("an index that depends on the state")
        if index in self.constants:
            return values[int(self.constants[index])]
        if all(value == values[0] for value in values):
            return values[0]
        changes = [k for k in range(1, len(values)) if values[k] != values[k - 1]]
        if len(changes) == 1:
            return self.do("where", self.do("lt", index, self.constant(changes[0])), values[0], values[-1])
        if len(changes) == 2 and values[0] == values[-1]:
            inside = self.do("and", self.do("le", self.constant(changes[0]), index),
                             self.do("lt", index, self.constant(changes[1])))
            return self.do("where", inside, values[changes[0]], values[0])
        key = ("lookup", index, tuple(values))
        made = self._known.get(key)
        if made is None:
            made = self._known[key] = self._append("lookup", (index, *values))
            for known in (self.whole, self.flags):
                if all(value in known for value in values):
                    known.add(made)
            if all(value in self.bounds for value in values):
                self.bounds[made] = (min(self.bounds[v][0] for v in values), max(self.bounds[v][1] for v in values))
        return made

    def tally(self, value, domain=None) -> int:
        """The sum of a value over the cells of every node."""
        domain = self.domain[value] if domain is None else domain
        if self.constants.get(value) == 0:
            return value
        most = self.population.most
        flag = value in self.flags
        value = self.everywhere(value, domain)
        key = ("tally", value)
        made = self._known.get(key)
        if made is None:
            made = self._known[key] = self._append("tally", (value,), domain=0)
            if value in self.whole:
                self.whole.add(made)
            if flag:
                self.bounds[made] = (0.0, most)
        return made

    def cells_per_channel(self, alive, channel, channels, exclusion):
        """The numbers of cells in every channel of every node."""
        domain = self.population.version
        key = ("count", self.everywhere(alive, domain), self.everywhere(channel, domain))
        made = self._known.get(key)
        if made is None:
            made = self._append("count", key[1:], results=channels, domain=0)
            made = self._known[key] = made if channels > 1 else (made,)
            for value in made:
                self.whole.add(value)
                self.bounds[value] = (0.0, 1.0 if exclusion else self.population.most)
                if exclusion:
                    self.flags.add(value)
        return made

    def of_cells(self, name, operands, extra=None, results=1, domain=None):
        """An operation on the cells of every node together, whose results are values of cells of one version."""
        return self._append(name, operands, extra, results, domain)

    def drawn_until(self, draw, low, high, mask):
        """``draw()`` gives a new value that has to lie between ``low`` and ``high``: it is drawn until it does, at
        most a hundred times; then it is not a number. ``mask``: the entries that are needed."""
        start, guards = len(self.instructions), len(self.guards)
        value = draw()
        body = self.instructions[start:]
        own = {result for name, results, _, _ in body if name in DRAWS for result in results}
        for _, results, operands, _ in body:
            if not own.isdisjoint(operands):
                own.update(results)
        if value not in own:
            return value
        body = [instruction for instruction in body if not own.isdisjoint(instruction[1])]
        if any(name in LATTICE or name in ("gather", "carry", "redraw") for name, *_ in body):
            raise TraceError("a random effect between bounds that depends on more than the cell")
        del self.guards[guards:]  # a value that is not finite is drawn again, and at last refused
        self.instructions = [instruction for instruction in self.instructions[:start]
                             ] + [i for i in self.instructions[start:] if own.isdisjoint(i[1])]
        self._known = {key: known for key, known in self._known.items()
                       if (known if isinstance(known, int) else known[0]) not in own}
        inputs = tuple(dict.fromkeys(a for _, _, operands, _ in body for a in operands if a not in own))
        made = self._append("redraw", (mask, self.constant(low), self.constant(high), *inputs), (tuple(body), value),
                            domain=self.domain[value])
        if value in self.whole:
            self.whole.add(made)
        return made

    # ------------------------------------------------------------ branches

    def decide(self, value, likely=None) -> bool:
        """The answer to ``bool(value)`` for a value of the whole lattice, with a guard that it holds."""
        if value in self.constants:
            return bool(self.constants[value])
        number = len(self.guards)
        likely = self._likely(value) if likely is None else likely
        answer = self.choices[number] if number < len(self.choices) else likely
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


class Axis:
    """The first axis of an array with one entry per cell, or of a selection of nodes or cells.

    ``domain`` is 0 for nodes and 1, 2, ... for cells: with every division the table of cells gets another version, in
    which the daughters stand behind the cells that were there. ``mask`` numbers the value that tells which nodes or
    cells have an entry. Arrays keep a value for all of them. ``key`` is the same for axes that are known to have the
    same number of entries, such as mothers and their daughters.
    """

    __slots__ = ("domain", "key", "mask", "recorder")

    def __init__(self, recorder, domain, mask=None, key=None):
        self.recorder, self.domain = recorder, domain
        self.mask = recorder.constant(1) if mask is None else mask
        self.key = (domain, self.mask) if key is None else key

    def __eq__(self, other):
        return isinstance(other, Axis) and (self.domain, self.mask) == (other.domain, other.mask)

    __hash__ = None

    def __repr__(self):
        return f"<axis of {'cells' if self.domain else 'nodes'}, version {self.domain}, mask {self.mask}>"

    @property
    def whole(self):
        """Whether every node, or every cell of the table, has an entry."""
        return self.recorder.constants.get(self.mask) == 1

    @property
    def size(self):
        return math.prod(self.recorder.dims) if self.whole and not self.domain else Size(self)

    def within(self, mask):
        """The entries for which the value ``mask`` is true."""
        return Axis(self.recorder, self.domain, self.recorder.do("and", self.mask, mask))


class Size:
    """The number of entries of an :class:`Axis`, which is not known while a rule is recorded."""

    __hash__ = None

    def __init__(self, axis):
        self.axis = axis

    def value(self):
        rec, axis = self.axis.recorder, self.axis
        return Traced(rec, rec.over("lattice_sum", rec.constant(1), axis), "i", False)

    def _no_number(self, *args):
        raise TraceError("the number of cells as a number, e.g. range(len(cells))")

    __index__ = __int__ = __float__ = _no_number

    def __bool__(self):
        rec = self.axis.recorder
        return rec.decide(rec.do("lt", rec.constant(0), int(self.value().ids)), likely=True)

    def __eq__(self, other):
        if isinstance(other, Size):
            rec = self.axis.recorder
            return self.axis.key == other.axis.key or rec.decide(
                rec.do("eq", int(self.value().ids), int(other.value().ids)), likely=True)
        return NotImplemented if isinstance(other, (tuple, list, str)) or other is None else self.value() == other

    def __ne__(self, other):
        return not self == other

    def __repr__(self):
        return "<number of cells>"


for _symbol in ("lt", "le", "gt", "ge", "add", "radd", "sub", "rsub", "mul", "rmul", "truediv", "rtruediv", "floordiv",
                "mod"):
    def _method_of_size(self, other, name=f"__{_symbol}__"):
        return getattr(self.value(), name)(other.value() if isinstance(other, Size) else other)

    setattr(Size, f"__{_symbol}__", _method_of_size)


class _Recorded:
    """What stands for an array while a rule is recorded."""

    __array_priority__ = 1000
    __hash__ = None

    @property
    def __class__(self):  # rules ask isinstance(values, np.ndarray)
        return np.ndarray


class Positions(_Recorded):
    """The positions of selected cells in an array of cells, e.g. ``np.flatnonzero(mask)``: they can only select."""

    def __init__(self, recorder, parent, axis):
        self.recorder, self.parent, self.axis = recorder, parent, axis

    shape = property(lambda self: (self.axis.size,))
    size = property(lambda self: self.axis.size)
    ndim, dtype, kind = 1, np.dtype(np.int64), "i"

    def __getitem__(self, index):
        if type(index) is Positions and index.parent == self.axis:
            return Positions(self.recorder, self.parent, index.axis)
        if type(index) is Traced and index.kind == "b" and index.leads == self.axis and not index.ids.ndim:
            return Positions(self.recorder, self.parent, self.axis.within(int(index.ids)))
        raise TraceError("single cells of a list")

    def astype(self, dtype, copy=True, **_):
        if _kind(dtype) != "i":
            raise TraceError("the positions of cells as numbers")
        return self

    def copy(self, order="C"):
        return self

    def _no_number(self, *args, **kwargs):
        raise TraceError("the positions of cells as numbers, or a loop over cells")

    __iter__ = __bool__ = __float__ = __int__ = __index__ = __array__ = tolist = item = sum = _no_number

    def __array_ufunc__(self, ufunc, method, *inputs, **options):
        self._no_number()

    def __array_function__(self, function, types, args, kwargs):
        handler = {np.shape: lambda a: a.shape, np.ndim: lambda a: 1, np.size: lambda a: a.size,
                   np.concatenate: _joined_positions}.get(function)
        if handler is None:
            raise TraceError(f"np.{function.__name__} of the positions of cells")
        return handler(*args, **kwargs)

    def __len__(self):
        raise TraceError("the number of cells in a function that is not recorded")


class Traced(_Recorded):
    """An array of a rule that is being recorded: ``ids`` numbers the values of its trailing axes.

    ``leads`` tells which axes stand in front: True for those of the lattice (one value per node), an :class:`Axis`
    for one entry per cell or per selected node, and False for an array with the same values at all nodes, e.g.
    ``np.max(density)``. ``kind`` is ``"b"``, ``"i"`` or ``"f"``. ``role`` marks arrays that say where cells are:
    ``("node",)`` for the flat index of their nodes and ``("coordinate", axis)`` for one coordinate.
    """

    def __init__(self, recorder, ids, kind, leads=True, writeable=True, role=None):
        self.recorder, self.kind, self.leads, self.writeable, self.role = recorder, kind, leads, writeable, role
        self.ids = np.asarray(ids, dtype=np.int64)

    def __repr__(self):
        return f"<recorded array, shape {self.shape}, {self.dtype}>"

    # ---------------------------------------------------------- as an array

    @property
    def _front(self):
        """The sizes of the axes in front."""
        return self.recorder.dims if self.leads is True else (self.leads.size,) if self.leads else ()

    @property
    def shape(self):
        return self._front + self.ids.shape

    @property
    def ndim(self):
        return len(self.shape)

    @property
    def size(self):
        if isinstance(self.leads, Axis) and self.ids.size == 1:
            return self.leads.size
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
        if not self.leads:
            return self._shaped(np.transpose)
        raise TraceError("arrays of the lattice cannot be transposed as a whole")

    @property
    def real(self):
        return self

    def __len__(self):
        if not self.shape:
            raise TypeError("len() of unsized object")
        if isinstance(self.shape[0], Size):
            raise TraceError("the number of cells in a function that is not recorded")
        return self.shape[0]

    def __iter__(self):
        if self.leads or not self.ids.ndim:
            raise TraceError("a loop over the cells" if isinstance(self.leads, Axis) and self.leads.domain else
                             "a loop over the nodes")
        return iter([self[index] for index in range(len(self.ids))])

    def __bool__(self):
        if self.leads or self.ids.size != 1:
            raise TraceError("a question about single nodes or cells (if ... of an array); use np.where")
        return self.recorder.decide(int(self.ids.reshape(-1)[0]))

    def numbers(self):
        """The array as numbers, if they are known; None if they depend on the state."""
        constants = self.recorder.constants
        if self.leads or not all(value in constants for value in self.ids.ravel().tolist()):
            return None
        values = np.array([constants[value] for value in self.ids.ravel().tolist()], dtype=self.dtype)
        return values.reshape(self.ids.shape)

    def _as_number(name):
        def method(self, *args, **kwargs):
            values = self.numbers()
            if values is None:
                raise TraceError("a number that the rule reads from the state, e.g. float(...), int(...) or an index")
            return getattr(values, name)(*args, **kwargs)

        return method

    __float__, __int__, __index__, item, tolist, __array__ = map(_as_number, (
        "__float__", "__int__", "__index__", "item", "tolist", "__array__"))
    del _as_number

    def _no_number(self, *args, **kwargs):
        raise TraceError("the bytes of an array of the state")

    __complex__ = tobytes = _no_number

    def _like(self, ids, kind=None, leads=None):
        return Traced(self.recorder, ids, self.kind if kind is None else kind, self.leads if leads is None else leads)

    # ------------------------------------------------------------- indexing

    def _trailing(self, index):
        """The part of an index that belongs to the trailing axes; the axes in front must be taken whole."""
        index = index if isinstance(index, tuple) else (index,)
        if any(isinstance(item, _Recorded) for item in index):
            raise TraceError("a selection of nodes or cells by the state in this form (values[..., mask] or the like)")
        if not self.leads:
            return index
        used = sum(np.ndim(item) if _is_mask(item) else 1 for item in index if item is not None and item is not Ellipsis)
        dims = len(self._front)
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
            raise TraceError("single cells" if isinstance(self.leads, Axis) and self.leads.domain else
                             "single nodes or rows of the lattice")
        return index[dims:] + ((Ellipsis,) if len(index) == dims else ())

    def _chosen(self, index):
        """An index that names entries by the state: the :class:`Axis` of these entries and the rest of the index."""
        rec, first = self.recorder, index[0]
        if first is Ellipsis and len(index) == 2 and isinstance(index[1], Traced) and self.leads:
            first, index = index[1], index[1:]  # values[..., mask]
        whole = self.leads is True or isinstance(self.leads, Axis) and self.leads.whole and not self.leads.domain
        if type(first) is Traced and first.kind == "b" and first.leads and not first.ids.ndim:
            if first.leads is not self.leads and first.leads != self.leads:
                raise TraceError("a mask of other nodes or cells")
            own = Axis(rec, 0) if self.leads is True else self.leads
            return own.within(int(first.ids)), index[1:]
        if type(first) is Traced and whole and first.role is not None and first.leads is not True:
            if first.role == ("node",) and (self.leads is not True or len(rec.dims) == 1):
                return first.leads, index[1:]
            dims = len(rec.dims)
            places = index[:dims]
            if self.leads is True and len(places) == dims and all(
                    type(place) is Traced and place.role == ("coordinate", axis) and place.leads == first.leads
                    for axis, place in enumerate(places)):
                return first.leads, index[dims:]
        if type(first) is Positions and isinstance(self.leads, Axis):
            if first.parent == self.leads:
                return first.axis, index[1:]
            if rec.population is not None and self.leads.domain:
                return rec.population.now(first, self.leads), index[1:]
        raise TraceError("an index that depends on the state")

    def __getitem__(self, index):
        index = _with_numbers(index)
        parts = index if isinstance(index, tuple) else (index,)
        if any(isinstance(item, _Recorded) for item in parts):
            if not self.leads:
                return _looked_up(self, parts)
            if type(parts[0]) is Traced and parts[0].kind == "b" and parts[0].ids.ndim and len(parts) == 1:
                return _Selected(self, parts[0])
            axis, rest = self._chosen(parts)
            values = self._at(axis)
            if any(isinstance(item, _Recorded) for item in rest):
                return _looked_up(values, rest)
            return values[(slice(None), *rest)] if rest else values
        index = self._trailing(index)
        arrays = [place for place, item in enumerate(index) if isinstance(item, (list, np.ndarray))]
        if self.leads and arrays and arrays[-1] - arrays[0] >= len(arrays):
            raise TraceError("index arrays with a slice between them")
        ids = self.ids[index]
        return Traced(self.recorder, ids, self.kind, self.leads, self.writeable)

    def _at(self, axis):
        """The entries of an axis: some of the nodes or cells of this array, or for its nodes the cells there."""
        own = 0 if self.leads is True else self.leads.domain
        ids = self.ids.copy()
        if axis.domain != own:
            ids = np.array([self.recorder.gather(value, axis.domain) for value in ids.ravel().tolist()],
                           dtype=np.int64).reshape(ids.shape)
        return Traced(self.recorder, ids, self.kind, axis, role=self.role)

    def __setitem__(self, index, value):
        if not self.writeable:
            raise ValueError("assignment destination is read-only")
        rec, index = self.recorder, _with_numbers(index)
        parts = index if isinstance(index, tuple) else (index,)
        if any(isinstance(item, _Recorded) for item in parts):
            return self._assign_chosen(parts, value)
        index = self._trailing(index)
        new, kind = _values(rec, self._assigned(value, self.ids[index].ndim), self.leads)
        self.ids[index] = _cast(rec, new, kind, self.kind)

    def _assign_chosen(self, index, value):
        """``values[mask] = value``"""
        rec, last = self.recorder, index[-1]
        if len(index) <= 2 and type(last) is Traced and last.ids.ndim and (len(index) == 1 or index[0] is Ellipsis):
            if last.kind != "b" or not _same(last.leads, self.leads) or last.ids.ndim > self.ids.ndim:
                raise TraceError("assignment to entries chosen by the state")
            if isinstance(value, _Selected):
                if value.mask.ids.shape != last.ids.shape or not np.array_equal(value.mask.ids, last.ids):
                    raise TraceError("assignment between different selections")
                value = value.values
            elif np.ndim(value) > self.ids.ndim - last.ids.ndim:
                raise TraceError("assignment of an array to entries chosen by the state")
            mask = last.ids.reshape(last.ids.shape + (1,) * (self.ids.ndim - last.ids.ndim))
            new, kind = _values(rec, self._assigned(value, self.ids.ndim), self.leads)
            self.ids[...] = _each(rec, "where", mask, _cast(rec, new, kind, self.kind), self.ids)
            return
        if not self.leads:
            raise TraceError("assignment to entries chosen by the state")
        axis, rest = self._chosen(index)
        if axis.domain != (0 if self.leads is True else self.leads.domain):
            raise TraceError("assignment to the nodes of cells; use np.add.at or np.bincount for sums over cells")
        old = self.ids[rest] if rest else self.ids
        new, kind = _values(rec, value, axis)
        ids = _each(rec, "where", axis.mask, _cast(rec, new, kind, self.kind), np.asarray(old))
        self.ids[rest or ...] = ids

    def _assigned(self, value, trailing):
        """A plain array that is assigned to entries with ``trailing`` axes, with the axes in front written out."""
        if not self.leads or isinstance(value, Traced):
            return value
        return _on_lattice(self.recorder, value, trailing, self.leads)

    # ------------------------------------------------------------ operators

    def __array_ufunc__(self, ufunc, method, *inputs, out=None, where=True, **options):
        if method == "at" and ufunc is np.add and out is None:
            return _add_at(*inputs)
        if method == "at" or options.pop("casting", None) not in (None, "unsafe", "same_kind"):
            raise TraceError(f"np.{ufunc.__name__}.{method}")
        dtype = options.pop("dtype", None)
        if any(type(value) is Positions for value in inputs):
            raise TraceError("the positions of cells as numbers")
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
        known = _known_numbers((args, kwargs))
        if known is not None:  # arrays of numbers that do not depend on the state
            return function(*known[0], **known[1])
        handler = _FUNCTIONS.get(function)
        if handler is None:
            raise TraceError(f"np.{getattr(function, '__name__', function)}")
        return handler(*args, **kwargs)

    # -------------------------------------------------------------- methods

    def copy(self, order="C"):
        return Traced(self.recorder, self.ids.copy(), self.kind, self.leads, role=self.role)

    __copy__ = copy

    def __deepcopy__(self, memo):
        return self.copy()

    def astype(self, dtype, copy=True, **_):
        kind = _kind(dtype)
        made = self._like(_cast(self.recorder, self.ids, self.kind, kind).copy(), kind)
        made.role = self.role if kind == self.kind else None
        return made

    def view(self, dtype=None):
        if dtype is None:
            return Traced(self.recorder, self.ids, self.kind, self.leads, self.writeable, self.role)
        kind = _kind(dtype)
        if kind != self.kind and not (self.kind == "b" and kind == "i"):
            raise TraceError("a view as another type")
        return Traced(self.recorder, self.ids, kind, self.leads, self.writeable)

    def reshape(self, *shape, order="C"):
        shape = shape[0] if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else shape
        if order not in ("C", "A") and self.ndim > 1:
            raise TraceError("another order of the nodes")
        leads, rest = (False, tuple(shape)) if not self.leads else self._new_front(tuple(shape))
        if leads and -1 not in rest and self.ids.size != math.prod(rest):
            raise TraceError("the nodes and channels in one row")
        return Traced(self.recorder, self.ids.reshape(rest), self.kind, leads, self.writeable, self.role)

    def _new_front(self, shape):
        """What stands in front in an array of another shape, and the other axes."""
        rec, dims, first = self.recorder, len(self.recorder.dims), shape[0] if shape else None
        if self.leads is True or not self.leads.domain and self.leads.whole:
            if _is_lattice(rec, shape):
                return True, shape[dims:]
            if not isinstance(first, Size) and first in (-1, math.prod(rec.dims)):
                return _in_a_row(rec), shape[1:]
        elif isinstance(first, Size) and first.axis == self.leads or not isinstance(first, Size) and first == -1:
            return self.leads, shape[1:]
        raise TraceError("another shape of the lattice")

    def _shaped(self, function):
        return self._like(function(self.ids))

    def _axis(self, axis):
        """An axis as one of the trailing axes, or None for one of those in front."""
        axis = int(axis)
        axis += self.ndim if axis < 0 else 0
        first = len(self._front)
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
        dims = len(self._front)
        if not axes and not dims:
            return self.T
        if len(axes) != self.ndim or [a % self.ndim for a in axes[:dims]] != list(range(dims)):
            raise TraceError("arrays of the lattice cannot be transposed as a whole")
        return self._shaped(lambda ids: ids.transpose([self._trailing_axis(a) for a in axes[dims:]]))

    def squeeze(self, axis=None):
        if axis is None:
            return self._shaped(np.squeeze)
        return self._shaped(lambda ids: ids.squeeze(self._trailing_axis(axis)))

    def ravel(self, order="C"):
        if self.leads:
            if self.ids.ndim:
                raise TraceError("the nodes and channels in one row")
            return self.reshape(-1)
        return self._shaped(np.ravel)

    def flatten(self, order="C"):
        return self.ravel(order).copy()

    def fill(self, value):
        self[...] = value

    def nonzero(self):
        return _nonzero(self)

    def _reduced(self, name, axis=None, keepdims=False, dtype=None):
        """Reduce the array with ``"sum"``, ``"max"``, ``"min"``, ``"or"``, ``"and"`` or ``"mul"``."""
        rec, dims = self.recorder, len(self._front)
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
        nothing = not rows.shape[1] or lattice and isinstance(self.leads, Axis) and not self.leads.size
        if name in ("max", "min") and nothing:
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
            result[index] = rec.over(over, value, None if self.leads is True else self.leads) if lattice else value
        result = result.reshape(kept)
        if keepdims:
            result = np.expand_dims(result, tuple(trailing))
        made = self._like(result, kind, self.leads if not lattice else False)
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

    def _entries(self, axis):
        """The number of entries along the axes over which a mean is taken."""
        axes = range(self.ndim) if axis is None else axis if isinstance(axis, (tuple, list)) else (axis,)
        number = 1
        for size in (self.shape[a] for a in axes):
            number = size.value() * number if isinstance(size, Size) else number * size
        return number

    def mean(self, axis=None, dtype=None, out=None, keepdims=False, **more):
        _plain(out, more)
        return self._reduced("sum", axis, keepdims) / self._entries(axis)

    def var(self, axis=None, dtype=None, out=None, ddof=0, keepdims=False, **more):
        _plain(out, more)
        axes = range(self.ndim) if axis is None else axis if isinstance(axis, (tuple, list)) else (axis,)
        whole = None in [self._axis(a) for a in axes]
        if whole and self._reduced("sum", axis).ids.ndim:
            raise TraceError("a variance over the lattice for every channel")
        difference = self - self.mean(axis, keepdims=not whole)
        return (difference * difference).sum(axis, keepdims=keepdims) / (self._entries(axis) - ddof)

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

    def clip(self, min=None, max=None, **_):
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


def _unary(ufunc):
    return lambda self: ufunc(self)


for _symbol, _name in {"lt": "less", "le": "less_equal", "gt": "greater", "ge": "greater_equal", "eq": "equal",
                       "ne": "not_equal"}.items():
    setattr(Traced, f"__{_symbol}__", _operator(_name))
for _symbol, _name in {"neg": "negative", "pos": "positive", "abs": "absolute", "invert": "invert"}.items():
    setattr(Traced, f"__{_symbol}__", _unary(getattr(np, _name)))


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


def _is_lattice(rec, shape):
    """Whether a shape begins with that of the lattice. (Sizes are not compared: that would be a question.)"""
    return len(shape) >= len(rec.dims) and all(
        not isinstance(size, Size) and size == own for size, own in zip(shape, rec.dims))


def _in_a_row(rec):
    """What stands in front of an array with all nodes in one row."""
    return True if len(rec.dims) == 1 else Axis(rec, 0)


def _front_of(rec, shape):
    """What stands in front of an array of this shape: True, an :class:`Axis` or False; and the other axes."""
    if shape and isinstance(shape[0], Size):
        return shape[0].axis, tuple(shape[1:])
    return (True, tuple(shape[len(rec.dims):])) if _is_lattice(rec, shape) else (False, tuple(shape))


def _same(a, b):
    """Whether two arrays have the same nodes or cells in front."""
    return a is b or isinstance(a, Axis) and isinstance(b, Axis) and a == b


def _known_numbers(value):
    """Nested arguments with arrays of numbers in place of recorded ones; None if some depend on the state."""
    if isinstance(value, Traced):
        return value.numbers()
    if type(value) is Positions:
        return None
    if isinstance(value, (tuple, list)):
        known = [_known_numbers(item) for item in value]
        return None if any(a is None and b is not None for a, b in zip(known, value)) else type(value)(known)
    if isinstance(value, dict):
        known = _known_numbers(list(value.values()))
        return None if known is None else dict(zip(value, known))
    return value


def _values(rec, value, leads=True):
    """Value numbers for the trailing axes of anything that a rule combines with an array of the state."""
    if isinstance(value, Traced):
        if not value.leads or _same(value.leads, leads):
            return value.ids, value.kind
        if not (isinstance(value.leads, Axis) and isinstance(leads, Axis)):
            raise TraceError("one value per node where one for all is needed" if not leads else
                             "arrays of nodes combined with arrays of cells")
        return rec.population.aligned(value.ids, value.leads, leads), value.kind
    if isinstance(value, Size):
        return _values(rec, value.value(), leads)
    if isinstance(value, _Selected):
        raise TraceError("a selection of nodes or cells by the state (values[mask]); use np.where")
    if type(value) is Positions:
        raise TraceError("the positions of cells as numbers")
    array = np.asarray(value)
    kind = _kind(array.dtype) if array.dtype != object else _refuse_objects()
    dims = rec.dims
    if leads is True and array.ndim >= len(dims) and array.shape[:len(dims)] == dims:
        return _by_node(rec, array.reshape((-1,) + array.shape[len(dims):])), kind
    if array.size > 100_000:
        raise TraceError("a large array of numbers")
    ids = np.array([rec.constant(number) for number in array.ravel().tolist()], dtype=np.int64)
    return ids.reshape(array.shape), kind


def _by_node(rec, rows):
    """Value numbers for an array whose first axis goes over all nodes."""
    ids = np.empty(rows.shape[1:], dtype=np.int64)
    for index in np.ndindex(ids.shape):
        ids[index] = rec.per_node(rows[(slice(None),) + index].reshape(rec.dims))
    return ids


def _refuse_objects():
    raise TraceError("a list that mixes arrays of the state")


def _on_lattice(rec, value, trailing, leads=True):
    """A plain array that broadcasts to the axes in front and ``trailing`` more, e.g. one value per row, with these axes."""
    if isinstance(value, (_Selected, Size)) or type(value) is Positions:
        return value
    array, dims = np.asarray(value), rec.dims
    if array.ndim <= trailing:
        return array
    if leads is not True:
        rows = array.reshape(array.shape[1:]) if array.shape[0] == 1 and array.ndim == trailing + 1 else None
        if rows is None and not leads.domain and leads.whole and array.shape[0] == math.prod(dims):
            return Traced(rec, _by_node(rec, array), _kind(array.dtype), leads)
        if rows is None:
            raise TraceError("an array of numbers combined with one entry per cell")
        return rows
    missing = len(dims) + trailing - array.ndim
    if missing < 0:
        raise TraceError("arrays whose axes do not match the lattice")
    array = array.reshape((1,) * missing + array.shape)
    return np.broadcast_to(array, dims + array.shape[len(dims):])


def _common_front(values):
    """What stands in front of the result of an operation on these values."""
    leads = [value.leads for value in values if isinstance(value, Traced) and value.leads]
    if not leads or any(own is True for own in leads):
        if not all(own is True for own in leads):
            raise TraceError("arrays of nodes combined with arrays of cells")
        return bool(leads)
    return max(leads, key=lambda axis: axis.domain)  # of equal ones the first


def _together(rec, values):
    """Value numbers of several operands with the trailing shapes that NumPy would broadcast."""
    leads = _common_front(values)
    trailing = max((value.ids.ndim for value in values if isinstance(value, Traced) and value.leads), default=None)
    ids, kinds = [], []
    for value in values:
        if leads and not isinstance(value, Traced):
            value = _on_lattice(rec, value, trailing, leads)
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
    leads = _common_front((a, b))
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
_AND = lambda rec, a, b: _elementwise("and", "b")(rec, a, b)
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
        if isinstance(value, _Recorded):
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
    if not values:
        return _nonzero(condition)
    return where_(_recorder_of(condition, *values), condition, *values)


def _clip(a, a_min=None, a_max=None, out=None, *, min=None, max=None, **_):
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
    _plain(out, {})
    if isinstance(indices, _Recorded):
        rec = indices.recorder
        if not isinstance(array, Traced):
            array = np.asarray(array)
            if array.ndim == 1 and array.size == math.prod(rec.dims) and getattr(indices, "role", None) == ("node",):
                array = Traced(rec, _by_node(rec, array), _kind(array.dtype), _in_a_row(rec))
            else:
                array = Traced(rec, *_values(rec, array, False), False)
        if axis not in (0, None) or axis is None and array.ndim > 1:
            raise TraceError("np.take along another axis than the first")
        return array[indices]
    return _shaped_by(np.take)(array, np.asarray(indices), axis=axis)


def _looked_up(array, index):
    """``array[index, ...]`` for an index that depends on the state and an array of the same few entries for all."""
    index = tuple(index)
    index = index[1:] if index[0] is Ellipsis and len(index) == array.ids.ndim + 1 else index
    places = [place for place, item in enumerate(index) if isinstance(item, _Recorded)]
    if len(places) != 1 or type(index[places[0]]) is not Traced or any(
            item is None or item is Ellipsis for item in index[:places[0]]):
        raise TraceError("an index that depends on the state")
    place, chosen = places[0], index[places[0]]
    rec, leads = array.recorder, _common_front((array, chosen))
    if chosen.kind != "i" or place and chosen.ids.ndim:
        raise TraceError("an index that depends on the state")
    numbers = _values(rec, chosen, leads)[0]
    options = array.ids[(*index[:place], slice(None), *index[place + 1:])]
    axis = sum(not isinstance(item, (int, np.integer)) for item in index[:place])
    options = np.moveaxis(options, axis, 0)
    if any(isinstance(item, (list, np.ndarray)) for item in index if item is not chosen):
        raise TraceError("index arrays next to an index that depends on the state")
    ids = np.empty(numbers.shape + options.shape[1:], dtype=np.int64)
    for at in np.ndindex(numbers.shape):
        for rest in np.ndindex(options.shape[1:]):
            ids[at + rest] = rec.lookup(int(numbers[at]), [int(v) for v in options[(slice(None), *rest)]])
    return Traced(rec, ids, array.kind, leads)


def _with_numbers(index):
    """An index with numbers in place of recorded arrays that do not depend on the state."""
    if isinstance(index, tuple):
        return tuple(_with_numbers(item) for item in index)
    if type(index) is Traced:
        known = index.numbers()
        return index if known is None else known if known.ndim else known[()]
    return index


def _nonzero(array):
    """The places of the entries that are not 0, to select them."""
    if array.ids.ndim or not array.leads:
        raise TraceError("a list of places")
    rec, mask = array.recorder, int(_cast(array.recorder, array.ids, array.kind, "b"))
    if array.leads is not True:
        return (Positions(rec, array.leads, array.leads.within(mask)),)
    chosen = Axis(rec, 0).within(mask)
    return tuple(Traced(rec, rec.per_node(places), "i", chosen, role=("coordinate", axis))
                 for axis, places in enumerate(np.indices(rec.dims)))


def _flatnonzero(array):
    if array.leads is True:
        array = array.ravel()
        if array.leads is True:
            return _nonzero(array)[0]
    return _nonzero(array)[0]


def _tallied(values, axis, weights):
    """The sums of ``weights`` (value numbers) over the entries of an axis of cells, for every node."""
    rec = axis.recorder
    if not axis.domain:
        raise TraceError("sums over selected nodes")
    return np.array([rec.tally(rec.do("where", axis.mask, weight, rec.constant(0)) if weight not in rec.flags else
                               rec.do("and", axis.mask, weight), axis.domain)
                     for weight in np.ravel(weights).tolist()], dtype=np.int64).reshape(np.shape(weights))


def _bincount(x, weights=None, minlength=0):
    """``np.bincount(cells.index, ...)``: sums over the cells of every node, with the nodes in one row."""
    if type(x) is not Traced or x.role != ("node",) or minlength != math.prod(x.recorder.dims):
        raise TraceError("np.bincount of anything but cells.index, or without minlength")
    rec = x.recorder
    ids = np.asarray(rec.constant(1)) if weights is None else _values(rec, weights, x.leads)[0]
    return Traced(rec, _tallied(x, x.leads, ids), "i" if weights is None else "f", _in_a_row(rec))


def _add_at(target, index, values):
    """``np.add.at(total, cells.node, values)``"""
    if type(target) is not Traced or not target.writeable:
        raise TraceError("np.add.at with an array of numbers")
    rec, parts = target.recorder, index if isinstance(index, tuple) else (index,)
    first = parts[0]
    if type(first) is not Traced or first.role is None or not isinstance(first.leads, Axis):
        raise TraceError("np.add.at with anything but the nodes of cells")
    axis, rest = target._chosen(parts)
    if rest:
        raise TraceError("np.add.at with more than the nodes of cells")
    ids, kind = _values(rec, values, axis)
    if _ORDER[kind] > _ORDER[target.kind]:
        raise TypeError("Cannot cast ufunc 'add' output")
    ids = np.broadcast_to(ids, target.ids.shape)
    target.ids[...] = _each(rec, "add", target.ids, _tallied(first, axis, ids))


def _unravel_index(indices, shape, order="C"):
    rec = indices.recorder
    if indices.role != ("node",) or tuple(shape) != rec.dims or order != "C":
        raise TraceError("np.unravel_index of anything but cells.index")
    return tuple(Traced(rec, rec.gather(rec.per_node(places), indices.leads.domain), "i", indices.leads,
                        role=("coordinate", axis)) for axis, places in enumerate(np.indices(rec.dims)))


def _isin(element, others, assume_unique=False, invert=False, **_):
    from .cells import isin

    found = isin(element, others)
    return ~found if invert else found


def _joined_positions(arrays, axis=0, **_):
    raise TraceError("lists of cells joined to one; use masks")


def _joined(arrays, axis, new_axis):
    rec, arrays = _recorder_of(arrays), list(arrays)
    leads = [a.leads for a in arrays if isinstance(a, Traced) and a.leads]
    if axis == 0 and not new_axis and leads and all(isinstance(own, Axis) for own in leads):
        return _cells_joined(rec, arrays)
    leads = _common_front(arrays)
    first = 0 if not leads else len(rec.dims) if leads is True else 1
    pairs = []
    for array in arrays:
        if leads and not isinstance(array, Traced):
            if leads is not True or np.shape(array)[:first] != rec.dims:
                raise TraceError("arrays whose axes do not match the lattice")
        elif leads and not array.leads:
            _refuse_objects()
        pairs.append(_values(rec, array, leads))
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


def _cells_joined(rec, arrays):
    """Values of the cells that were there, followed by those of their daughters: one value per cell now."""
    if len(arrays) != 2 or not all(isinstance(a, Traced) and a.leads and a.ids.shape == arrays[0].ids.shape for a in arrays):
        raise TraceError("lists of cells joined to one")
    old, new = arrays
    axis = rec.population.extended(old.leads, new.leads)
    flag, ids = rec.population.new[axis.domain], np.empty(old.ids.shape, dtype=np.int64)
    for at in np.ndindex(ids.shape):
        ids[at] = rec.do("where", flag, int(new.ids[at]), rec.carry(int(old.ids[at]), axis.domain))
    return Traced(rec, ids, max((old.kind, new.kind), key=_ORDER.get), axis)


def broadcast_to(array, shape, subok=False):
    shape = tuple(shape) if isinstance(shape, (tuple, list)) else (shape,)
    if not isinstance(array, Traced):
        if not (shape and isinstance(shape[0], Size)):
            return np.broadcast_to(array, shape, subok)
        rec = shape[0].axis.recorder
        array = Traced(rec, *_values(rec, array, False), False)
    rec = array.recorder
    leads, rest = _front_of(rec, shape)
    if not array.leads:
        if leads and array.ids.ndim > len(rest):
            leads, rest = False, shape
    elif not _same(array.leads, leads) and not (
            isinstance(array.leads, Axis) and array.leads.whole and shape[0] == array.leads.size) or len(rest) != array.ids.ndim:
        raise ValueError(f"operands could not be broadcast together with remapped shapes: {array.shape} and {shape}")
    return Traced(rec, np.broadcast_to(array.ids, rest), array.kind, leads, writeable=False)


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
    leads = _common_front(operands)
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


def _norm(x, ord=None, axis=None, keepdims=False):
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
    if isinstance(a, Traced) and isinstance(b, Traced) and a.kind == b.kind and _same(a.leads, b.leads) and (
            np.array_equal(a.ids, b.ids)):
        return True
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
    first, new = len(array._front), array.ndim + len(axes)
    axes = [a + new if a < 0 else a for a in axes]
    if min(axes) < first:
        raise TraceError("a new axis in front of the lattice")
    return array._like(np.expand_dims(array.ids, tuple(a - first for a in axes)))


def _method(name):
    def function(a, *args, **kwargs):
        if type(a) is not Traced:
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
    np.flatnonzero: _flatnonzero, np.isin: lambda element, test_elements, **more: _isin(element, test_elements, **more), np.bincount: _bincount, np.unravel_index: _unravel_index,
    np.append: lambda a, values, axis=None: _joined((a, values), 0 if axis is None and np.ndim(a) == 1 else _some(axis), False),
    np.hstack: lambda arrays, **more: _joined(arrays, 0 if np.ndim(arrays[0]) == 1 else 1, False),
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
