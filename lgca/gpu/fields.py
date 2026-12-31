"""Fields with an equation (the ``pde`` operator) on the graphics card.

The sources are recorded as for the compiled core (:class:`~lgca.fast.fields.FieldGroup`), and the matrix is that of
``PDEOperator``. The equation ``M c + (L + sum r(c)) c = b`` of a step, or of the steady state, is solved with Jacobi's
method and momentum (the stationary iteration of second order; Golub and Varga 1961). One shader makes one iteration on
all nodes. It needs no sums over the lattice, and the diagonal of M says in advance how many iterations are enough, so
that whole steps run without a word from the computer. Where uptake saturates, that number is a guess: a shader checks
the result, and ``PDEOperator`` repeats a step that fails.

Differences to the neighbours are taken before they are weighted. They are exact in single precision, so that a smooth
field with fast diffusion does not drown in rounding.
"""

from __future__ import annotations

import math

import numpy as np

from ..fast.fields import FieldGroup, _identity, reason_against
from ..regular import Regular
from .core import Part
from .translate import Pass, UnsupportedError, _instructions, _reduction, _Stage, classes, shader

__all__ = ["GpuFieldGroup"]

_MOST = 3000  # iterations per step
_CALM = 40  # so many of them without momentum, where an equation is not linear
_SMOOTH = 8  # and so many at the end, because momentum also adds up what rounding leaves
_FEW = 64  # to begin with, where nobody knows how many are enough

# guards: numbers that are not usable; then for every equation that more iterations may help, or that it may have several
# solutions, among which PDEOperator chooses with care
_FAILED, _NOT_YET, _SEVERAL, _KINDS = 0, 0, 1, 2


class GpuFieldGroup(FieldGroup):
    """``pde`` operators whose equations the card solves."""

    @staticmethod
    def reason_against(operators, pipeline):
        reason = reason_against(operators, pipeline)
        if reason is None and any(operator.solver == "explicit" for operator in operators):
            reason = "a field with solver='explicit'"
        return reason

    def _core_of_a_reaction(self):
        return _Formulas()

    def _solver(self, operator):
        return _Equation(self.engine, operator)

    def parts(self):
        """What a step does for these fields."""
        return [*([Part(self.program)] if self.program is not None else ()), Part(solver=self)]

    def run(self, step) -> bool:
        """One step on its own, for models in which NumPy takes part."""
        if self.skip:
            self.skip = False
            return False
        done, _, guard = self.core.run(self.parts(), step, 1)
        while not done and self.harder(guard):
            done, _, guard = self.core.run(self.parts(), step, 1)
        self.given_up += not done
        if done:
            self.solved(1)
        return done

    def harder(self, guard) -> bool:
        """After a step that failed: whether it is worth to try it again, with more iterations."""
        number, kind = divmod(guard - 1, _KINDS)
        self.why = "a field that the card does not solve well enough in single precision"
        if guard > _FAILED and kind == _SEVERAL:
            self.why = "a reaction with which the equation of a field may have several solutions"
        if guard == _FAILED or number >= len(self.solvers) or kind != _NOT_YET or not self.solvers[number][1].harder():
            return False
        self.core.steps = {key: own for key, own in self.core.steps.items() if all(part[2] != id(self) for part in key)}
        return True

    def solved(self, steps):
        """After ``steps`` steps on the card."""
        self.engine.ahead = True
        for operator, solver, _ in self.solvers:
            statistics = operator.statistics
            statistics["calls"] += steps
            statistics["backend"] = "momentum"
            statistics["max_linear_iterations"] = max(statistics.get("max_linear_iterations", 0), solver.iterations)

    # ------------------------------------------------------------- the shaders

    @property
    def changed(self):
        """The globals that the solution changes."""
        return [field for _, _, (field, *_) in self.solvers]

    def passes(self, layout, scratch, block):
        """The shaders that solve the equations, and the one that stores the fields."""
        own = []
        for number, (_, solver, given) in enumerate(self.solvers):
            own += solver.passes(layout, scratch, block, given, 1 + _KINDS * number)
        lines = [f"data[{layout.globals[field]}u + i] = data[{layout.globals[out]}u + i];" for _, _, (field, out, *_) in self.solvers]
        return own, [Pass(shader("\n".join(lines) + "\n", layout.nodes, library_=False), layout.nodes, "solution")]


def iterations(rate, rtol) -> int:
    """How many iterations reduce every error by ``rtol``; ``rate``: a bound on the spectral radius of Jacobi's method."""
    if rate <= 0:
        return 1
    root = math.sqrt(1 - rate ** 2)
    slow, count = math.log((1 + root) / rate), 1
    while math.log1p(count * root) - count * slow > math.log(rtol):
        count += 1
    return count


def _rate_for(count, rtol) -> float:
    """The largest rate for which ``count`` iterations are enough."""
    low, high = 0.0, 1 - 1e-9
    for _ in range(50):
        middle = (low + high) / 2
        low, high = (middle, high) if iterations(middle, rtol) <= count else (low, middle)
    return low


class _Formulas:
    """Takes the program of a reaction, as a core would, and writes it as a function of the field."""

    def __init__(self):
        self.globals, self.stages, self.constants, self.commits = 0, None, (), {}

    def add_global(self, size):
        self.globals += 1
        return self.globals - 1

    def add_program(self, stages, constants, registers, commits, *_):
        if len(stages) != 1 or stages[0][0]:  # pragma: no cover - the recorder refuses what looks at other nodes
            raise UnsupportedError("a reaction that looks at the whole lattice")
        self.stages, self.constants, self.commits = stages, constants, {to: at for at, to in commits}
        return 0

    def function(self, layout, name, c, made, lost, parts) -> str:
        """``name(i, c)`` gives what the reactions make and the rate at which they remove, ``parts``: the global of the
        core for a number of a global here."""
        stage = _Formula(layout, self.constants, {c: "c", **{to: f"number({layout.globals[at]}u + i)" for at, to in parts}})
        for _, operation, out, given in _instructions(self.stages[0][1]):
            stage.operation(operation, out, given)
        text = "\n  ".join([*(f"let c{k} = {_literal(value)};" for k, value in enumerate(self.constants)
                              if any(f"c{k}" in line for line in stage.lines + list(stage.results.values()))), *stage.lines])
        made, lost = ({**stage.given, **stage.results}[self.commits.get(own, own)] for own in (made, lost))
        return f"\nfn {name}(i: u32, c: f32) -> vec2f {{\n  {text}\n  return vec2f({made}, {lost});\n}}\n"


class _Formula(_Stage):
    """Operations that read what is given and keep their results."""

    def __init__(self, layout, constants, given):
        super().__init__(layout, constants, 0, (), ())
        self.given, self.results = given, {}

    def operation(self, operation, out, given):
        if operation == 1:
            self.new(out[0], self.given[given[0]])
        elif operation == 2:
            self.results[given[0]] = self.value(given[1])
        else:
            super().operation(operation, out, given)


def _literal(value) -> str:
    with np.errstate(over="ignore"):
        value = float(np.float32(value))
    return repr(value) if math.isfinite(value) else "inf() - inf()" if value != value else "inf()" if value > 0 else "-inf()"


class _Equation:
    """The equation of one field: a table with its matrix, and the shaders that solve it.

    How many iterations are enough depends on what removes the field, in three ways. With its decay, or in a time step,
    the matrix says it. With terms that are not linear, this number is a guess. If only the cells, reactions or the edges
    remove a steady field, everything depends on how far away the next of them is; the card then finds a second field on
    the way, ``v`` with ``A v = D`` for the matrix ``A`` and its diagonal ``D``. An iteration that would still change the
    field by ``z`` leaves an error of at most ``max |z| max v``, because the inverse of ``A`` has no negative entries. If a
    check fails, :meth:`harder` makes more iterations.
    """

    def __init__(self, engine, operator):
        core, options, implicit = engine.core, operator.options, operator.solver == "implicit"
        self.implicit, self.substeps = implicit, options["substeps"] if implicit else 1
        self.scale = 1 / self.substeps
        regular = Regular(operator._outline, whole=True) if isinstance(operator.advection, str) else engine.regular
        matrix, source = (operator._A, operator._b) if regular.small == engine.dims else operator.linear_part(regular.lattice)
        nodes = regular.few
        order = np.arange(nodes).reshape(regular.small).ravel(order="F")  # node of the core -> of the lattice
        matrix = -matrix
        if implicit:
            matrix = _identity(nodes) + matrix / self.substeps
        matrix = matrix.tocsr()[order][:, order].tocoo()
        beside = matrix.row != matrix.col
        base = matrix.tocsr().diagonal()
        row, offset, weight = matrix.row[beside], regular.distance(matrix.row[beside], matrix.col[beside]), -matrix.data[beside]
        sorted_ = np.lexsort((offset, row))
        row, offset, weight = row[sorted_], offset[sorted_], weight[sorted_]
        many = np.bincount(row, minlength=nodes)
        nth = np.arange(len(row)) - (np.cumsum(many) - many)[row]
        self.neighbours = int(many.max(initial=0))
        offsets = np.zeros((self.neighbours, nodes), dtype=np.int64)
        weights = np.zeros((self.neighbours, nodes))
        offsets[nth, row], weights[nth, row] = offset.astype(np.int64) % 2 ** 32, weight
        excess = base - weights.sum(axis=0)
        excess[np.abs(excess) < 1e-12 * base] = 0
        source = np.asarray(source, dtype=float)[order]
        if not isinstance(operator.production, str):
            source = source + operator.production
        if not (base > 0).all():
            raise UnsupportedError(f"a steady field {operator.field!r} that nothing removes at some nodes")
        # bounds from the rows and from the columns; what a flow carries is conserved, which the columns show
        columns = np.bincount(matrix.col[beside], np.abs(matrix.data[beside]), nodes)
        rate = min(float((size / base).max(initial=0)) for size in (np.abs(weights).sum(axis=0), columns))
        smooth = operator._symmetric and (weights >= 0).all()
        self.rtol = rtol = max(options["rtol"], 1e-7)
        saturating = any(term.saturation is not None for term in operator.cell_terms or ())
        self.nonlinear = saturating or bool(operator.reactions)
        self.calm = _CALM if self.nonlinear else 1  # iterations without momentum, at the start
        # without symmetry, momentum may enlarge errors, and only Jacobi's method itself is sure to converge
        count = _MOST + 1
        if rate < 1 - 1e-7:
            count = iterations(rate, rtol) if smooth else max(1, math.ceil(math.log(rtol) / math.log(rate))) if rate else 1
        self.smooth, self.unknown = smooth, not implicit and smooth and count > _MOST
        if self.unknown:
            count, rate = _FEW, _rate_for(_FEW, rtol)
        elif self.nonlinear:
            self.calm = min(count, self.calm)
            count = 2 * count + 2 + _SMOOTH
        elif not implicit and rate > 1 - 1e-7:  # pragma: no cover - steady equations have no flow here
            raise UnsupportedError(f"a steady field {operator.field!r} that only the cells or the edges remove")
        elif rate > 1 - 1e-7:
            raise UnsupportedError(f"the flow (advection) of the field {operator.field!r}")
        self.rate, self.count = rate, count
        if self.iterations * self.substeps > _MOST:
            raise UnsupportedError(f"the equation of the field {operator.field!r}, which needs too many iterations")

        def words(values):
            return values.astype(np.float32).view(np.uint32).astype(np.int64)

        table, number = classes(np.vstack([offsets, *(words(own)[None] for own in (*weights, base, excess, source))]))
        self.width = len(table)
        self.table, self.class_at = core.memory.take(table.size), core.memory.take(engine.nodes)
        core._put(self.table, np.ascontiguousarray(table.T).ravel().astype(np.uint32))
        core._put(self.class_at, number.astype(np.uint32)[regular.number()])
        self.other, self.right, self.largest = (core.add_global(size) for size in (engine.nodes, engine.nodes, 1))
        if self.unknown:
            self.far, self.far_other, self.farthest = (core.add_global(size) for size in (engine.nodes, engine.nodes, 1))
            self.rest, self.slope = core.add_global(engine.nodes), core.add_global(engine.nodes)

    @property
    def iterations(self) -> int:
        """How many a step makes. An even number brings what it finds back to where it began."""
        if self.nonlinear or self.unknown:
            return self.calm + self.count + (self.calm + self.count) % 2
        return self.count

    @property
    def momentum(self) -> float:
        return 2 / (1 + math.sqrt(1 - self.rate ** 2)) if self.smooth else 1.0

    def harder(self) -> bool:
        """Twice as many iterations from now on, as long as that makes sense."""
        count = 2 * self.count
        if not (self.nonlinear or self.unknown) or (self.calm + count) * self.substeps > _MOST:
            return False
        self.count, self.rate = count, max(self.rate, _rate_for(count, self.rtol)) if self.smooth else self.rate
        return True

    def passes(self, layout, scratch, block, given, guard):
        field, out, production, loss, hills, reaction = given
        place, n = layout.globals, layout.nodes
        x, y, right = place[out], place[self.other], place[self.right]
        near, scale = self.neighbours, f"{self.scale!r}"
        row = f"let row = {self.table}u + data[{self.class_at}u + i] * {self.width}u;"
        largest = f"number({place[self.largest]}u)"
        formula = "" if reaction is None else reaction[0].function(layout, "reaction", *reaction[2:])
        not_yet, several = f"stop({guard + _NOT_YET}u);", f"stop({guard + _SEVERAL}u);"
        checked = bool(hills) or reaction is not None or self.unknown

        def one(lines, label):
            return Pass(shader("\n".join(lines) + "\n", n, formula, block=block), n, label)

        given_ = [index for index in (production, loss, *(own[0] for own in hills)) if index is not None]
        first, later = (x, y) if self.iterations % 2 == 0 else (y, x)  # so that the last iteration writes into x

        def begin(start, checks):
            lines = [row, f"let c = max(number({start}u + i), 0.0);"]
            if checks:
                for index in given_:
                    lines.append(f"{{ let own = number({place[index]}u + i); if (!(own >= 0.0) || !is_finite(own)) {{ stop({_FAILED}u); }} }}")
                lines.append(f"if (!is_finite(c)) {{ stop({_FAILED}u); }}")
            made = f"number(row + {2 * near + 2}u)" + (f" + number({place[production]}u + i)" if production is not None else "")
            lines += [f"data[{right}u + i] = bitcast<u32>({f'c + {scale} * ({made})' if self.implicit else made});",
                      f"data[{first}u + i] = bitcast<u32>(c);"]
            if self.unknown:  # v of the last step
                far = place[self.far]
                lines.append(f"{{ let own = number({far}u + i); if (!(own >= 1.0 && own < 1e8)) {{ data[{far}u + i] = bitcast<u32>(1.0); }} }}")
            return one(lines, "sources")

        def change(at, far=None, calm=False, look=False):
            """``z``, what an iteration of Jacobi's (with terms that are not linear: Newton's) method adds to ``x``; ``zv``,
            the same for ``v``. ``look``: also ``margin``, by how much the diagonal exceeds the rest of its row, and
            whether the equation can have several solutions."""
            lines = [row, f"let x = number({at}u + i);", f"let excess = number(row + {2 * near + 1}u);",
                     f"var r = number({right}u + i) - excess * x;", f"let base = number(row + {2 * near}u); var d = base;"]
            for k in range(near):
                lines.append(f"r += number(row + {near + k}u) * (number({at}u + i + data[row + {k}u]) - x);")
            if loss is not None:
                lines.append(f"{{ let own = {scale} * number({place[loss]}u + i); r -= own * x; d += own; }}")
            for weights, k, power in hills:
                lines.append(f"{{ let w = {scale} * number({place[weights]}u + i); let own = hill(max(x, 0.0), {k!r}, {float(power)!r}); "
                             f"let slope = {float(power)!r} * own.x * own.y; r -= w * own.x * x; "
                             f"d += w * {'max(slope, own.x)' if calm else 'slope'}; }}")
            if look:
                lines.append("var margin = excess + d - base;")
            if reaction is not None:
                # the slope of the reactions as in PDEOperator, not less than Picard's where they enhance themselves
                lines += [f"let at = max(x, 0.0); let h = 1e-3 * max(at, select(1.0, 1e-3 * {largest}, {largest} > 0.0));",
                          "let own = reaction(i, at); let up = reaction(i, at + h);",
                          "let more = (up.x - own.x) / h; let less = own.y + at * ((up.y - own.y) / h);",
                          "let slope = less - more; let floored = (more > 0.0 || less < 0.0) && slope < own.y;",
                          f"r += {scale} * (own.x - own.y * x); d += {scale} * select(slope, own.y, {'slope < own.y' if calm else 'floored'});"]
                if look:
                    lines += ["if (!(own.x >= 0.0) || !(own.y >= 0.0) || !is_finite(own.x) || !is_finite(own.y)) "
                              f"{{ stop({_FAILED}u); }}", f"margin += {scale} * slope;",
                              f"if (margin < 0.05) {{ {several} }}" if self.implicit else
                              f"if (more > 1e-3 * d || less < -1e-3 * d) {{ {several} }}"]
            if far is not None:
                lines += [f"let v = number({far}u + i); var s = d - (excess + d - base) * v;"]
                for k in range(near):
                    lines.append(f"s += number(row + {near + k}u) * (number({far}u + i + data[row + {k}u]) - v);")
                lines.append("let zv = s / d;")
            return [*lines, "let z = r / d;"]

        def step(at, to, far, calm, look, smooth):
            def new(own, z):
                return f"{own} + {z}" if calm or smooth or self.momentum == 1 else f"{own} + ({self.momentum - 1!r} * ({own} - {own}_before) + {self.momentum!r} * {z})"

            lines = change(at, far and far[0], calm, look)
            lines += [f"let x_before = number({to}u + i);", f"data[{to}u + i] = bitcast<u32>({new('x', 'z')});"]
            if far:
                lines += [f"let v_before = number({far[1]}u + i);", f"data[{far[1]}u + i] = bitcast<u32>({new('v', 'zv')});"]
            return one(lines, "iteration")

        def correct(e, other):
            """What rounding has left far away from everything that removes the field: ``A e = r`` with numbers as small as
            ``e``. A few percent of it are enough."""
            places, passes, count = (e, other), [], self.count // 2 // 2 * 2
            for k in range(count):
                at, to = places
                lines = [row, f"let e = number({at}u + i); let d = number({place[self.slope]}u + i);",
                         f"var r = number({place[self.rest]}u + i) - (number(row + {2 * near + 1}u) + d - number(row + {2 * near}u)) * e;"]
                lines += [f"r += number(row + {near + j}u) * (number({at}u + i + data[row + {j}u]) - e);" for j in range(near)]
                new = f"{self.momentum - 1!r} * (e - number({to}u + i)) + {self.momentum!r} * r / d" if k else "r / d"
                passes.append(one([*lines, f"data[{to}u + i] = bitcast<u32>(e + ({new}));"], "correction"))
                places = places[::-1]
            return [*passes, one([f"data[{x}u + i] = bitcast<u32>(number({x}u + i) + number({e}u + i));"], "correction")]

        found = []
        for part in range(self.substeps):
            found.append(begin(x if part else place[field], not part))
            if reaction is not None:
                found += _reduction(layout, scratch, 2, out if first == x else self.other, self.largest)
            places, far = (first, later), (place[self.far], place[self.far_other]) if self.unknown else None
            for k in range(self.iterations):
                found.append(step(*places, far, k < self.calm, not k and reaction is not None and self.implicit,
                                  checked and k >= self.iterations - _SMOOTH))
                places, far = places[::-1], far and far[::-1]
            if checked:
                found += _reduction(layout, scratch, 2, out, self.largest)
                lines = change(x, far and far[0], look=True)
                if self.unknown:  # zv is at most 1/2, so that A (2 v) is at least D
                    found += _reduction(layout, scratch, 2, self.far, self.farthest)
                    lines.append(f"if (!(zv <= 0.5) || !(v > 0.0)) {{ {not_yet} }}")
                    lines.append(f"let far = number({place[self.farthest]}u); if (far > {1.2 / (1 - self.rate)!r}) {{ {not_yet} }}")
                    limit = "0.5e-5 / far"  # more than 1e-5 is not what rounding leaves, which correct() removes
                else:
                    limit = "1e-5 * margin / d" if reaction is not None else f"{1e-5 * (1 - self.rate)!r}"
                lines.append(f"if (!(abs(z) <= max({limit}, {'1e-5' if self.unknown else '5e-7'}) * {largest})) {{ {not_yet} }}")
                if self.unknown:
                    lines += [f"data[{place[self.rest]}u + i] = bitcast<u32>(r);", f"data[{place[self.slope]}u + i] = bitcast<u32>(d);",
                              f"data[{place[self.far_other]}u + i] = 0u;"]
                found.append(one(lines, "check"))
            if self.unknown:
                found += correct(place[self.far_other], y)
        end = one([f"data[{x}u + i] = bitcast<u32>(max(number({x}u + i), 0.0));"], "solution")
        return [*found, end]
