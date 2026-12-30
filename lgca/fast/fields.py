"""Fields with an equation (the ``pde`` operator) in the compiled core.

A :class:`FieldGroup` runs ``pde`` operators that follow each other. What the cells and maps add to a field and take
up is recorded like a rule and runs as a program of the core (*sources*). The equation is solved by
``lgca_core.FieldSolver`` (``rust/src/field.rs``) with the matrix that :class:`~lgca.fields.PDEOperator` assembled, so
that the discretization and the boundary conditions are defined in one place. A reaction that depends on its field is
recorded too: the part that does not change while the equation is solved becomes part of the sources, the rest a
program in a core of its own, which the solver runs for every value of the field that it tries.

The solver gives up where something is wrong or slow to converge. ``PDEOperator`` then repeats the step, and warns or
raises :class:`~lgca.fields.FieldSolverError` as with the NumPy backend.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from .. import switching
from ..operator_base import read_only
from .outside import Outside
from .program import assemble
from .record import (
    DRAWS,
    ELSEWHERE,
    LATTICE,
    Recorder,
    Traced,
    TraceError,
    _cast,
    _values,
)
from .state import recording

try:
    import lgca_core
except ImportError:
    lgca_core = None

__all__ = ["FieldGroup", "reason_against"]

_ITERATIONS = {"auto": "auto", "cg": "cg", "amg": "multigrid"}
_EXPLICIT = ("RK45", "RK23")


def reason_against(operators, pipeline) -> str | None:
    """Why the core cannot solve the equations of these operators, as far as their parameters tell."""
    for operator in operators:
        options = operator.options
        if operator.solver == "explicit" and options["method"] not in _EXPLICIT:
            return f"fields with solver='explicit' and method={options['method']!r} are integrated by SciPy"
        if operator.advection is not None and operator.solver == "steady":
            return "steady fields that are carried by a flow (advection) are solved by SciPy"
        if options.get("backend") == "direct":
            return "solver_options backend='direct' asks for SciPy's factorization"
        if options.get("nonlinear", "newton") != "newton":
            return "Picard iteration (solver_options nonlinear='picard') runs in NumPy"
        if any(other.field == operator.field and other._sides != operator._sides for other in pipeline):
            return "two equations of one field with different boundaries"
    return None


class FieldGroup:
    """``pde`` operators that read each other's fields as they were before the first of them.

    ``engine`` is the :class:`~lgca.fast.engine.FastBackend` that holds the cells and fields.
    """

    reason_against = staticmethod(reason_against)

    def __init__(self, engine, operators):
        self.engine, self.operators, self.core = engine, list(operators), engine.core
        self.given_up = 0  # steps that the solver left to PDEOperator
        self.skip = False  # leave the next one to PDEOperator
        self._ready = False

    # --------------------------------------------------------------- setup

    def prepare(self) -> None:
        """Record the sources and hand the matrices to the core; raises ``TraceError`` for what it cannot run."""
        engine = self.engine
        flows = [operator for operator in self.operators if isinstance(operator.advection, str)]
        if any(operator.advection in engine.written for operator in flows):
            raise TraceError("a flow (advection) that a rule changes")
        changed = [operator for operator in flows
                   if not np.array_equal(operator._read_velocity(engine.lgca), operator._velocity)]  # by Python
        for operator in changed:
            operator._assemble(engine.lgca)
        if self._ready:
            if changed:
                self.solvers = [(operator, self._solver(operator) if operator in changed else solver, sources)
                                for operator, solver, sources in self.solvers]
            return
        self.order = np.arange(engine.nodes).reshape(engine.dims).ravel(order="F")  # node of the core -> of lgca
        reactions = [entry for operator in self.operators for entry in operator.reactions]
        around = Outside([entry.function for entry in reactions], [entry.parameters for entry in reactions])
        around.check()
        try:
            recorder, outputs, reactions = self._recorded(around.functions)
        finally:
            name = around.changed()
            if name is not None:
                around.restore()
                raise TraceError(f"a reaction changes {name}, which is outside it")
        if TraceError.last() is not None:
            raise TraceError.last()
        engine.outside[id(self)] = around
        places = {}
        program = assemble(recorder, [], outputs)
        self.program = None
        if outputs:
            self.program = _load(self.core, program, lambda key: engine._place(key, recorder))
            places = {key: engine._places[key] for key in outputs}
        self.solvers = []
        for index, operator in enumerate(self.operators):
            field = engine._place(("field", operator.field, 0), recorder)
            engine.written.add(operator.field)
            if operator.field not in engine.fields:  # so that changes by Python are noticed
                engine.fields[operator.field] = engine._field(operator.field).copy()
            hills = [(places[index, "hill", k], term.saturation, term.n) for k, term in enumerate(operator.cell_terms)
                     if (index, "hill", k) in places]
            reaction = None
            if index in reactions:
                own, number, c, made, lost, parts = reactions[index]
                reaction = own, number, c, made, lost, [(places[key], to) for key, to in parts]
            out = engine._place(("solution", operator.field), recorder)
            self.solvers.append((operator, self._solver(operator), (
                field, out, places.get((index, "production")), places.get((index, "loss")), hills, reaction)))
        self._ready = True

    def _solver(self, operator):
        """The solver of an operator, with its matrix in the order of the nodes in the core."""
        engine, options, implicit = self.engine, operator.options, operator.solver == "implicit"
        matrix = -operator._A
        substeps = options["substeps"] if implicit else 1
        if implicit:
            matrix = _identity(engine.nodes) + matrix / substeps
        matrix = matrix.tocsr()[self.order][:, self.order].tocsr()
        matrix.sort_indices()
        source = operator._b[self.order]
        if not isinstance(operator.production, str):
            source = source + operator.production
        return lgca_core.FieldSolver(
            list(engine.dims[::-1]), matrix.indptr.astype(np.int32), matrix.indices.astype(np.int32), matrix.data,
            np.ascontiguousarray(source), implicit, substeps, operator._singular, options["rtol"],
            options.get("max_iterations", 0),
            _ITERATIONS[options.get("backend", "auto")] if operator._symmetric else "bicgstab")

    def _recorded(self, functions):
        """The sources of all operators: the recorder, the values to store, and the programs of the reactions."""
        engine = self.engine
        recorder = Recorder(engine.dims)
        cells = engine.cells_of(recorder)
        outputs, reactions = {}, {}
        TraceError.last(forget=True)
        with recording(recorder, [*switching._CUES.values(), *functions]):
            for index, operator in enumerate(self.operators):
                state = engine.state_of(recorder, cells, {}, kind=None)
                state._read_only = True
                production, loss = [], []
                if isinstance(operator.production, str):
                    production.append(_per_node(recorder, state.field(operator.production)))
                for number, term in enumerate(operator.cell_terms):
                    weights = _weights(recorder, state, term)
                    if term.kind == "production":
                        production.append(weights)
                    elif term.saturation is None:
                        loss.append(weights)
                    elif recorder.constants.get(weights) != 0:
                        outputs[index, "hill", number] = weights
                self._add_reactions(index, operator, recorder, state, production, loss, outputs, reactions)
                for name, values in (("production", production), ("loss", loss)):
                    value = recorder.add_up(values)
                    if recorder.constants.get(value) != 0:
                        outputs[index, name] = value
        return recorder, outputs, reactions

    def _add_reactions(self, index, operator, recorder, state, production, loss, outputs, reactions):
        """Record the reactions of an operator. What does not depend on the field joins ``production`` and ``loss``."""
        if not operator.reactions:
            return
        c = recorder.source("global", ("iterate", index))
        made, lost = [], []
        for entry in operator.reactions:
            result = entry.function(state, Traced(recorder, c, "f", writeable=False), **read_only(entry.parameters))
            if not isinstance(result, tuple) or len(result) != 2:
                raise TraceError(f"what the reaction {entry.name!r} returns")
            made.append(_per_node(recorder, result[0]))
            lost.append(_per_node(recorder, result[1]))
        moving = _depend(recorder, c)
        if recorder.guards:
            raise TraceError("a reaction that asks a question about the whole lattice")
        for values, fixed in ((made, production), (lost, loss)):
            fixed += [value for value in values if value not in moving]
            values[:] = [value for value in values if value in moving]
        if not made and not lost:
            return
        if operator.solver == "steady" and (operator._singular or operator._separable):
            raise TraceError("a steady field that only reactions balance is solved in NumPy")
        made, lost = recorder.add_up(made), recorder.add_up(lost)
        reactions[index] = self._reaction(index, recorder, _depend(recorder, c), c, made, lost, outputs)

    def _core_of_a_reaction(self):
        return lgca_core.Core(self.engine.nodes, 0, True)

    def _reaction(self, index, recorder, moving, c, made, lost, outputs):
        """The program that computes ``made`` and ``lost`` from the field ``c``; values that do not depend on c, and
        that it needs, are computed with the sources."""
        core = self._core_of_a_reaction()
        places, parts = {}, {}
        part = SimpleNamespace(instructions=[], made_by={}, constants=recorder.constants, guards=[], domain=recorder.domain,
                               population=None, whole=(), bounds={})

        def place(key):
            if key not in places:
                places[key] = core.add_global(self.engine.nodes)
            return places[key]

        def add(instruction):
            part.instructions.append(instruction)
            part.made_by.update(dict.fromkeys(instruction[1], instruction))

        needed, waiting = set(), [made, lost]
        while waiting:
            value = waiting.pop()
            if value not in needed and value not in recorder.constants:
                needed.add(value)
                waiting += recorder.made_by[value][2] if value in moving else ()
        for value in sorted(needed - moving):
            outputs[index, "part", value] = value
            parts[value] = index, "part", value
            add(("global", (value,), (), ("part", value)))
        for instruction in recorder.instructions:
            name, results, _, _ = instruction
            if needed.isdisjoint(results) or moving.isdisjoint(results):
                continue
            if name in LATTICE or name in ELSEWHERE or name in DRAWS:
                raise TraceError("a reaction in which the field acts on other nodes, or by chance")
            add(instruction)
        program = assemble(part, [], {("made",): made, ("lost",): lost})
        number = _load(core, program, place)
        return core, number, place(("iterate", index)), place(("made",)), place(("lost",)), [
            (key, place(("part", value))) for value, key in parts.items()]

    # ----------------------------------------------------------------- run

    def run(self, step) -> bool:
        """Solve for the fields after this step; false, and nothing has changed, if ``PDEOperator`` has to do it."""
        core = self.core
        if self.skip:
            self.skip = False
            return False
        if self.program is not None and not core.run_program(self.program, 0, step, 1, False)[0]:
            return False
        results = []
        for operator, solver, sources in self.solvers:
            if operator.solver == "explicit":
                options = operator.options
                most = 2 ** 31 - 1 if operator._warned else options["warn_evaluations"]
                result = solver.integrate_explicitly(core, sources, step, operator._stored_largest, options["method"] == "RK23",
                                                     options["atol"], operator._largest, most)
            else:
                result = solver.solve(core, sources, step, operator._stored_largest)
            if result is None:
                self.given_up += 1
                return False
            results.append(result)
        for (operator, _, (field, out, *_)), (largest, *result) in zip(self.solvers, results):
            lgca_core.exchange(core, field, out)
            operator._stored_largest = largest
            if operator.solver == "explicit":
                evaluations, operator._largest = result
                _count_evaluations(operator.statistics, operator.options["method"], evaluations)
            else:
                _count(operator.statistics, *result)
        self.engine.ahead = True
        return True


def _count(statistics, method, linear, newton, halvings, floored):
    """The statistics of :class:`~lgca.fields.PDEOperator` after a step."""
    statistics["calls"] += 1
    statistics["backend"] = method
    for name, count in (("max_linear_iterations", linear), ("max_iterations_used", newton)):
        if count:
            statistics[name] = max(statistics.get(name, 0), count)
    for name, count in (("backtracks", halvings), ("floored_iterations", floored)):
        if count:
            statistics[name] = statistics.get(name, 0) + count


def _count_evaluations(statistics, method, evaluations):
    """The statistics after a step of the explicit solver."""
    statistics["calls"] += 1
    statistics["method"] = method
    statistics["rhs_evaluations"] = statistics.get("rhs_evaluations", 0) + evaluations
    statistics["max_rhs_evaluations"] = max(statistics.get("max_rhs_evaluations", 0), evaluations)


def _identity(size):
    import scipy.sparse as sp

    return sp.identity(size, format="csr")


def _per_node(recorder, value) -> int:
    """The number of a value per node."""
    ids, kind = _values(recorder, value)
    if ids.shape:
        raise TraceError("a reaction or map with more than one value per node")
    return int(_cast(recorder, ids, kind, "f"))


def _weights(recorder, state, term) -> int:
    """The rates of the cells of a term, summed over every node (``_CellTerm.weights``)."""
    counts = state.counts[..., term._species, :][..., np.flatnonzero(term._mask)]
    number = recorder.add_up(counts.ids.ravel().tolist())
    return recorder.do("mul", recorder.constant(term.rate), number)


def _depend(recorder, source) -> set:
    """The values that depend on ``source``."""
    found = {source}
    for _, results, operands, _ in recorder.instructions:
        if not found.isdisjoint(operands):
            found.update(results)
    return found


def _load(core, program, place) -> int:
    """Give a program to a core; ``place`` finds the numbers of its globals."""
    arguments, finish = program.placed(place)
    return core.add_program(*arguments, None, finish)
