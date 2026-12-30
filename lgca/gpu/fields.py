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
from .translate import Pass, UnsupportedError, _reduction, classes, shader

__all__ = ["GpuFieldGroup"]

_MOST = 3000  # iterations per step
_FAILED = 0  # guard: sources that are not usable, or an equation that is not solved


class GpuFieldGroup(FieldGroup):
    """``pde`` operators whose equations the card solves."""

    @staticmethod
    def reason_against(operators, pipeline):
        reason = reason_against(operators, pipeline)
        if reason is None and any(operator.solver == "explicit" for operator in operators):
            reason = "a field with solver='explicit'"
        return reason

    def _reaction(self, *arguments):
        raise UnsupportedError("a field with a reaction that depends on it")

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
        done = self.core.run(self.parts(), step, 1)[0] == 1
        self.given_up += not done
        if done:
            self.solved(1)
        return done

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
        for _, solver, given in self.solvers:
            own += solver.passes(layout, scratch, block, given)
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


class _Equation:
    """The equation of one field: a table with its matrix, and the shaders that solve it."""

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
        if rate > 1 - 1e-7:
            raise UnsupportedError(f"a steady field {operator.field!r} that only the cells or the edges remove" if not implicit else
                                   f"the flow (advection) of the field {operator.field!r}")
        rtol = max(options["rtol"], 1e-7)
        self.rate = rate
        # without symmetry, momentum may enlarge errors, and only Jacobi's method itself is sure to converge
        self.iterations = iterations(rate, rtol) if smooth else max(1, math.ceil(math.log(rtol) / math.log(rate))) if rate else 1
        self.calm = 1  # iterations without momentum, at the start
        self.momentum = 2 / (1 + math.sqrt(1 - rate ** 2)) if smooth else 1.0
        if operator.cell_terms and any(term.saturation is not None for term in operator.cell_terms):
            self.calm = min(self.iterations, 40)
            self.iterations = 2 * self.iterations + 10 + self.calm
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

    def passes(self, layout, scratch, block, given):
        field, out, production, loss, hills, _ = given
        place, n = layout.globals, layout.nodes
        x, y, right = place[out], place[self.other], place[self.right]
        near, scale = self.neighbours, f"{self.scale!r}"
        row = f"let row = {self.table}u + data[{self.class_at}u + i] * {self.width}u;"

        def one(lines, label):
            return Pass(shader("\n".join(lines) + "\n", n, block=block), n, label)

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
            return one(lines, "sources")

        def change(at, calm=False):
            """``z``, what an iteration of Jacobi's (with uptake that saturates: Newton's) method adds to ``x``."""
            lines = [row, f"let x = number({at}u + i);", f"var r = number({right}u + i) - number(row + {2 * near + 1}u) * x;",
                     f"var d = number(row + {2 * near}u);"]
            for k in range(near):
                lines.append(f"r += number(row + {near + k}u) * (number({at}u + i + data[row + {k}u]) - x);")
            if loss is not None:
                lines.append(f"{{ let own = {scale} * number({place[loss]}u + i); r -= own * x; d += own; }}")
            for weights, k, power in hills:
                lines.append(f"{{ let w = {scale} * number({place[weights]}u + i); let own = hill(max(x, 0.0), {k!r}, {float(power)!r}); "
                             f"let slope = {float(power)!r} * own.x * own.y; r -= w * own.x * x; "
                             f"d += w * {'max(slope, own.x)' if calm else 'slope'}; }}")
            return [*lines, "let z = r / d;"]

        def step(at, to, calm):
            new = "x + z" if calm or self.momentum == 1 else f"{self.momentum!r} * (x + z - before) + before"
            return one([*change(at, calm), f"let before = number({to}u + i);", f"data[{to}u + i] = bitcast<u32>({new});"], "iteration")

        found = []
        for part in range(self.substeps):
            found.append(begin(x if part else place[field], not part))
            places = first, later
            for k in range(self.iterations):
                found.append(step(*places, k < self.calm))
                places = places[::-1]
            if hills:
                found += _reduction(layout, scratch, 2, out, self.largest)
                limit = max(1e-5 * (1 - self.rate), 5e-7)
                found.append(one([*change(x), f"if (!(abs(z) <= {limit!r} * number({place[self.largest]}u))) {{ stop({_FAILED}u); }}"],
                                 "check"))
        end = one([f"data[{x}u + i] = bitcast<u32>(max(number({x}u + i), 0.0));"], "solution")
        return [*found, end]
