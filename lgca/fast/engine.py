"""Runs the steps of a model with the compiled core (see :mod:`lgca.fast`)."""

from __future__ import annotations

import copy
import multiprocessing
import os
import pickle
from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
from scipy.sparse.linalg import cg

from .. import mutations, switching
from .._warnings import silent, warn_user
from ..blocks.operators import BlocksOperator, _compile_for, _plain_values
from ..fields import PDEOperator
from ..lattice_state import UnknownFieldError, _pad_field, channel_mask
from ..operator_base import read_only
from ..pipeline import BoltzmannReorientationOperator, _apply_operators, _field_groups
from ..regular import Regular, bound_copy
from ..rules import CellWeights, FunctionInteractionOperator, StackOperator
from .cells import NeedsFamiliesError, Population
from .fields import FieldGroup
from .outside import Outside
from .program import EXACT, assemble
from .record import MOST, Recorder, Traced, TraceError
from .rules import recordable
from .state import RecordedCellState, RecordedState, _table, recording
from .table import CellTable

try:
    import lgca_core
except ImportError:  # the core is a package of its own, which not every platform has
    lgca_core = None

__all__ = ["FastBackend", "automatic_threads", "available"]

_FIRST_STEP = "NumPy makes the first step, in which the type of a field or trait changes"
_BRANCHES = 64  # recorded in a row before a step is left to NumPy
_OTHERS = 32  # recorded beforehand, to see whether NumPy has to run them
_FEWEST_NODES = 32  # smaller lattices gain nothing, and their shapes look like those of channels and species
_NODES_PER_THREAD = 4096  # with fewer, a thread takes longer to wake up than it saves
_MOST_THREADS = 8  # unless the user asks for more: it may be a computer that others use, too
INTERFACE = 4  # of the core that this module works with, ``INTERFACE`` in rust/src/lib.rs


def available() -> bool:
    """Whether the compiled core is installed, in a version that fits."""
    return _problem() is None


def automatic_threads() -> int:
    """How many threads a step may use if nobody says: one per processor core, up to 8, or ``OMP_NUM_THREADS``.

    One in a process that another Python process started: that one probably has as many of them as there are cores.
    """
    try:
        return max(1, int(os.environ.get("OMP_NUM_THREADS", "").split(",")[0]))
    except ValueError:
        pass
    if lgca_core is None or multiprocessing.parent_process() is not None:
        return 1
    return min(lgca_core.cores(), _MOST_THREADS)


def _problem() -> str | None:
    if lgca_core is None:
        return "the compiled core (lgca_core) is not installed"
    other = getattr(lgca_core, "INTERFACE", 1)
    if other != INTERFACE:
        from .. import __version__

        problem = (f"the installed compiled core, biolgca-core {getattr(lgca_core, '__version__', '?')}, does not fit "
                   f"biolgca {__version__} (interface {other} instead of {INTERFACE}); pip install --upgrade "
                   '"biolgca[fast]" gets one that does')
        if not _WARNED:
            _WARNED.append(problem)
            warn_user(problem, RuntimeWarning)
        return problem
    return None


_WARNED = []


def _conjugate_gradients(matrix, right, x0, rtol, atol, M, callback, maxiter):
    """``scipy.sparse.linalg.cg`` for a diagonal preconditioner, in the core; ``callback`` counts the iterations."""
    if not hasattr(M, "diagonal"):  # a multigrid cycle
        return cg(matrix, right, x0=x0, rtol=rtol, atol=atol, M=M, callback=callback, maxiter=maxiter)
    matrix = matrix.tocsr()
    values, count, converged = lgca_core.conjugate_gradients(
        matrix.indptr.astype(np.int32, copy=False), matrix.indices.astype(np.int32, copy=False), matrix.data,
        M.diagonal(), right, np.ascontiguousarray(x0, dtype=float), rtol, maxiter)
    for _ in range(count):
        callback(values)
    return values, 0 if converged else maxiter


class _RefusedError(Exception):
    """The rule ``index`` of a segment cannot be recorded."""

    def __init__(self, index, reason):
        super().__init__(reason)
        self.index, self.reason = index, reason


@dataclass
class _Segment:
    """Rules that run one after the other, recorded as one program, or a group left to NumPy."""

    operators: list
    compiled: bool
    fields: FieldGroup | None = None  # pde operators whose equations the core solves
    propagate: bool = False
    seed: int = 0
    choices: tuple = ()  # the branches that the last step took
    programs: dict = field(default_factory=dict)  # branches -> _Entry, or the reason why NumPy runs them
    possible: dict = field(default_factory=dict)  # first branches -> whether a step may take them, see _other_branches
    tried: int = 0  # recordings for that
    by_content: dict = field(default_factory=dict)


@dataclass
class _Entry:
    index: int
    choices: tuple
    step: int | None  # recorded for this step alone


class FastBackend:
    """The cells of a model in the compiled core, and the programs recorded from its rules.

    ``advance(model, steps)`` runs steps. The model's own arrays (``model.lgca.nodes``, fields, ``cell_density``) are
    brought up to date after every call, or, with ``sync=False``, by :meth:`export`. Changes that Python makes to
    them between two calls are noticed. ``threads``: how many may share the work of a step, None for
    :func:`automatic_threads`; small lattices use fewer. The result does not depend on it.
    """

    name, field_group = "fast", FieldGroup
    most, exact = MOST, EXACT  # cells per channel, and whole numbers, that the core holds exactly

    def __init__(self, threads=None):
        self.threads = threads
        self.lgca, self.unsupported = None, None
        self.ahead = False  # of the arrays of the model
        self.stale = False  # the traits of the cells have changed: record the rules again
        self.table = None  # the cells of an identity-based model
        self.outside = {}  # id of an operator -> what it uses besides its arguments
        self.written = set()  # fields that programs change
        self.refused = {}  # id of an operator -> why NumPy runs it

    def __reduce__(self):  # copies, too; they find their lattice when they run
        return FastBackend, (self.threads,)

    # --------------------------------------------------------------- running

    def advance(self, model, steps=1, sync=True) -> None:
        """Run ``steps`` time steps of ``model``."""
        self._bind(model)
        if self.unsupported:
            for _ in range(steps):
                model._numpy_step()
            return
        self._import()
        self.team = min(self.threads or automatic_threads(), max(1, self.nodes // _NODES_PER_THREAD))
        while steps > 0:
            if self.unsupported:  # since the last step, see _give_up
                self.export()
                self._without_core(model)
                steps -= 1
                continue
            if self.stale:
                self._plan_anew()
            if self._whole(self.plan):
                model.lgca._validate_evolution()
                done = self._together(model._step + 1, steps)
                model._step += done
                steps -= done
                if not steps:
                    break
                if self.unsupported or not self._whole(self.plan):
                    continue  # the model or a rule turned out to need NumPy
            if not (all(segment.compiled for segment in self.plan) and self._core_step(model)):
                self._mixed_step(model)
            steps -= 1
        if sync:
            self.export()

    def release(self) -> None:
        """Hand the model back to NumPy, with its arrays up to date."""
        self.export()
        for operator in _flat(self.pipeline.operators) if self.lgca is not None else ():
            if isinstance(operator, PDEOperator):
                operator.conjugate_gradients = cg

    def prepare(self, model) -> None:
        """Record the rules now rather than in the next step, so that :meth:`report` knows them all."""
        self._bind(model)
        plan = None
        while not self.unsupported and plan is not self.plan:
            plan = self.plan
            for segment in plan:
                if segment.fields is not None:
                    self._prepare_fields(segment)
                elif segment.compiled and not segment.programs:
                    self._record(segment, model._step + 1)
                if self.plan is not plan:  # a rule turned out to need NumPy
                    break

    @staticmethod
    def _whole(plan) -> bool:
        """Whether many steps can run at once."""
        return len(plan) == 1 and plan[0].compiled

    def _together(self, step, count) -> int:
        """Up to ``count`` steps at once; fewer if the next one needs NumPy."""
        return self._run(self.plan[0], step, count)

    def _core_step(self, model) -> bool:
        """One step in which everything runs in the core; false, and nothing has changed, if NumPy has to take part."""
        model.lgca._validate_evolution()
        ahead, step, known = self.ahead, model._step + 1, set(self._places)
        self.snapshot.take(self.core, [place for key, place in self._places.items() if key[0] == "field"])
        done = False
        try:
            stopped = next((segment for segment in self.plan if not self._run(segment, step, 1)), None)
            done = stopped is None
            if not done and stopped.fields is not None:
                stopped.fields.skip = True  # the step begins again: no second try
        except BaseException as exc:
            exc.add_note(f"step {step} was rolled back: the model is in the state before it")
            raise
        finally:
            if not done:
                self.snapshot.restore(self.core)
                for key in self._places.keys() - known:  # the core has not changed these before
                    if key[0] == "field":
                        self._send_field(key[1], key[2])
                self.ahead = ahead
        if done:
            model._step = step
        return done

    def _prepare_fields(self, segment) -> bool:
        """Get the solver of fields ready; false if NumPy has to solve them."""
        if any(self._field(operator.field).dtype != float for operator in segment.fields.operators):
            return False  # they hold floats after the first step
        try:
            segment.fields.prepare()
        except Exception as error:  # noqa: BLE001 - whatever a reaction raises while it is recorded
            reason = str(error) if isinstance(error, (TraceError, NotImplementedError)) else f"{type(error).__name__}: {error}"
            self.refused.update({id(operator): reason for operator in segment.fields.operators})
            self.plan = self._planned()
            return False
        return True

    def _mixed_step(self, model):
        """One step in which NumPy runs some of the rules; applied as a whole or not at all."""
        self.export()
        model.lgca._validate_evolution()
        transaction = model._begin()
        step, context = model._step + 1, model.context
        try:
            for segment in self.plan:
                if not segment.compiled or self._outside_changed(segment.operators) or not self._run(segment, step, 1):
                    self._run_numpy(segment, context, step)
            model._step = step
        except BaseException as exc:
            model._step = step - 1
            self.changed, self.ahead = True, False
            self.fields = dict.fromkeys(self.fields)  # the core may have those of the failed step
            model._undo(exc, transaction)
            raise
        transaction.commit()

    def _outside_changed(self, operators) -> bool:
        """Whether something that these recorded rules use besides their arguments has another value now."""
        for operator in _members(operators):
            own = self.outside.get(id(operator))
            name = None if own is None else own.changed()
            if name is not None:  # another rule does that, perhaps in every step
                self.refused[id(operator)] = f"another rule changes {name}, which this one uses"
                self.plan = self._planned()
                return True
        return False

    def _run_numpy(self, segment, context, step):
        self.export()
        lgca = context.lgca
        if self.table is not None and any(operator.operator_kind != "field" for operator in _members(segment.operators)):
            self.table.sort()
        for operator in segment.operators:
            if isinstance(operator, list):  # fields that are solved together
                _apply_operators(operator, context, step, "simultaneous")
            else:
                _apply_operators([operator], context, step, "sequential")
        if segment.propagate or any(operator.operator_kind != "field" for operator in _members(segment.operators)):
            if segment.propagate:
                lgca.apply_boundaries()
                lgca.propagation()
            lgca.apply_boundaries()
            lgca.update_dynamic_fields()
            self.changed = True
        self._import()

    def _run(self, segment, step, count) -> int:
        """Up to ``count`` steps of a segment; fewer if the next one needs NumPy."""
        if segment.fields is not None:
            return int(self._prepare_fields(segment) and segment.fields.run(step))
        total, attempts = 0, 0
        while total < count and attempts < _BRANCHES and not self.unsupported:
            entry = segment.programs.get(segment.choices)
            if isinstance(entry, str):
                break
            if entry is None or entry.step not in (None, step + total):
                entry = self._record(segment, step + total)
                if entry is None:
                    break
            segment.choices = entry.choices
            wanted = count - total if entry.step is None else 1
            done, guard = self.core.run_program(entry.index, segment.seed, step + total, wanted, segment.propagate, self.team)
            total += done
            self.ahead = self.ahead or done > 0
            if guard == lgca_core.TOO_MANY:
                self._give_up()
            elif guard >= 0:  # the other branch
                attempts = 0 if done else attempts + 1
                segment.choices = entry.choices[:guard] + (not entry.choices[guard],)
        return total

    def _without_core(self, model):
        """A step of a model that the core can no longer hold."""
        model._numpy_step()

    def _new_core(self, nodes, channels, exclusion, identity):
        """The core, and what takes and restores a copy of its cells and fields."""
        return lgca_core.Core(nodes, channels, exclusion, identity), lgca_core.Snapshot()

    def _new_table(self):
        """What brings individual cells into the core and back."""
        return CellTable(self)

    def _give_up(self):
        """From here on, NumPy runs the model: it has numbers that the core cannot hold."""
        self.unsupported = "more cells in a channel, more labels or larger integers than the core can count"

    # ------------------------------------------------------------- the model

    def _bind(self, model):
        lgca, pipeline = model.lgca, model.pipeline
        identity = hasattr(lgca, "props")
        if lgca is not self.lgca or identity and not self.ahead and self._reason_against(lgca) != self.reason:
            self.lgca, self.plan, self.pipeline = lgca, None, None
            self.unsupported = self.reason = self._reason_against(lgca)
            if not self.unsupported:
                self._take(lgca, model.spec.time.seed)
        if self.unsupported:
            self.pipeline = pipeline
            return
        marks = [_mark(operator) for operator in _flat(pipeline.operators)]
        propagate = pipeline.propagation not in (False, None, "none", "disabled") and getattr(
            lgca, "enable_propagation", True)
        if pipeline is not self.pipeline or (marks, propagate) != self.marks or any(
                own.changed() for own in self.outside.values()):
            self.outside = {}
            self.plan = None  # also the solvers of fields
            self.pipeline, self.marks, self.refused = pipeline, (marks, propagate), {}
            self._tables = {key: table for key, table in self._tables.items() if key[0] != "gradient"}
            self.plan = self._planned()
            if self.table is not None:
                self._start_families()

    def _plan_anew(self):
        """The traits have changed: what could not be recorded before may be recorded now."""
        self.stale, self.refused, self.kinds = False, {}, self.table.kinds()
        self.plan = self._planned()

    def _start_families(self):
        """Give the cells families if a rule founds new ones, as the rule would when it runs for the first time."""
        if "family" in self.lgca.props:
            return
        for segment in self.plan:
            if segment.compiled and segment.fields is None:
                try:
                    self._trace(segment.operators, (), None)
                except _RefusedError as refusal:
                    if isinstance(refusal.__cause__, NeedsFamiliesError):
                        self.export()
                        self.lgca.init_families(type="homogeneous", mutation=True)
                        self._import()
                        self._plan_anew()
                        return
                except (ValueError, ArithmeticError):
                    pass  # shows when the step runs

    @staticmethod
    def _reason_against(lgca):
        if _problem() is not None:
            return _problem()
        dims = tuple(lgca.dims)
        if hasattr(lgca, "props"):
            reason, channels = CellTable.reason_against(lgca), lgca.K
            if reason is not None:
                return reason
        else:
            nodes = lgca.nodes
            if nodes.dtype.kind not in "bi":
                return f"nodes of type {nodes.dtype}"
            channels = int(np.prod(nodes.shape[len(dims):]))
        if np.prod(dims) < _FEWEST_NODES or len(dims) == 1 and dims[0] <= 2 * channels:
            return "the lattice is too small for the core to pay off"
        return None

    def _take(self, lgca, seed):
        """Set up the core for the lattice of ``lgca``."""
        self.regular = Regular(lgca)
        self.dims = tuple(int(size) for size in lgca.dims)
        self.interior = tuple(slice(lgca.r_int, lgca.r_int + size) for size in self.dims)
        self.K, self.nodes = int(lgca.K), int(np.prod(self.dims))
        identity = hasattr(lgca, "props")
        if identity:
            self.exclusion, self.species_axis, self.n_species = not hasattr(lgca, "_cell_table"), False, 1
        else:
            self.exclusion = lgca.nodes.dtype == bool
            self.species_axis = lgca.nodes.ndim == len(self.dims) + 2
            self.n_species = lgca.nodes.shape[-2] if self.species_axis else 1
        self.core, self.snapshot = self._new_core(self.nodes, self.n_species * self.K, bool(self.exclusion), identity)
        # without a seed, the generator of the model gives one, which it does not notice
        self.seed = int(copy.deepcopy(lgca.rng).integers(2 ** 63)) if seed is None else int(seed)
        self.changed, self.ahead, self.last, self.fields, self._places = True, False, None, {}, {}
        self.written = set()
        self._tables = {}
        # the order in which neighbours are added: that of lgca.gradient of the hexagonal lattice, where equal ones cancel
        self.order = np.argsort(np.abs(np.asarray(lgca.c)[1:]).sum(axis=0) > 1e-9, kind="stable")
        self.table, self.stale = None, False
        if identity:
            try:
                self.table = self._new_table()
            except TraceError as error:
                self.unsupported = str(error)
                return
            self.kinds = self.table.kinds()
            return
        moves = self._moves()
        if moves is None:
            self.unsupported = ("new cells flow in at the edge (boundary 'inflow')" if lgca.bc == "inflow" else
                                "the propagation of this lattice")
        else:
            self._set_moves(*moves)

    def _planned(self):
        """The rules in segments: consecutive ones that can be recorded form one program."""
        plan = []
        for group in _groups(self.pipeline.operators, self.pipeline.field_updates):
            operator = group[0]
            reason, equations = self.refused.get(id(operator)), isinstance(operator, PDEOperator)
            if reason is None and equations:
                reason = self.field_group.reason_against(group, [other for other in _flat(self.pipeline.operators) if isinstance(other, PDEOperator)])
                if reason is not None:
                    self.refused.update({id(member): reason for member in group})
            elif reason is None and not isinstance(operator, (FunctionInteractionOperator, BlocksOperator,
                                                              BoltzmannReorientationOperator)):
                reason = self.refused[id(operator)] = "an operator written as a class"
            if equations:
                for member in group:
                    member.conjugate_gradients = _conjugate_gradients
            if reason is not None or equations:
                own = _Segment([group if len(group) > 1 else operator], reason is None)
                if own.compiled:
                    own.fields = self._field_group(group)
                plan.append(own)
            elif plan and plan[-1].compiled and plan[-1].fields is None:
                plan[-1].operators.append(operator)
            else:
                plan.append(_Segment([operator], True))
        if not plan or not plan[-1].compiled or plan[-1].fields is not None:
            plan.append(_Segment([], True))  # propagation alone
        plan[-1].propagate = self.marks[1]
        self._give_seeds(plan)
        return plan

    def _field_group(self, operators):
        """The solver of these ``pde`` operators, the same one after the rules are planned again."""
        own = next((segment.fields for segment in self.plan or () if segment.fields is not None
                    and segment.fields.operators == operators and segment.fields.core is self.core), None)
        return self.field_group(self, operators) if own is None else own

    def _give_seeds(self, plan):
        for index, segment in enumerate(plan):  # streams of random numbers of their own
            segment.seed = int(np.random.SeedSequence([abs(self.seed), index]).generate_state(1, np.uint64)[0])

    def details(self) -> dict:
        """What else the metadata of a run says about the backend."""
        return {}

    def report(self, operators=None) -> list[dict]:
        """For every rule of the pipeline, or of ``operators``, whether the core runs it, and if not, why."""
        if self.lgca is None:
            return []
        rows = []
        for operator in _flat(self.pipeline.operators if operators is None else operators):
            reason = self.unsupported or self.refused.get(id(operator))
            if reason is None:
                for segment in self.plan:
                    if operator in segment.operators:
                        reason = next((r for r in list(segment.programs.values()) if isinstance(r, str) and r != _FIRST_STEP), None)
            rows.append({"name": getattr(operator, "title", None) or operator.name, "compiled": reason is None,
                         "reason": reason or ""})
        return rows

    # ------------------------------------------------------------- recording

    def _record(self, segment, step) -> _Entry | None:
        """Record the rules of ``segment`` for the branches in ``segment.choices``."""
        asked = segment.choices
        try:
            entry = self._recorded(segment, step)
        except _RefusedError as refusal:
            if not segment.operators:
                raise
            self.refused[id(segment.operators[refusal.index])] = refusal.reason
            self.plan = self._planned()
            return None
        except (ValueError, ArithmeticError) as error:  # NumPy runs the step, and raises it if it is right
            segment.programs[asked] = f"{type(error).__name__}: {error}"
            return None
        if entry is None:
            segment.programs[asked] = _FIRST_STEP
            return None
        segment.programs[asked] = segment.programs[entry.choices] = entry
        return entry

    def _recorded(self, segment, step):
        traced, needed = self._traced(segment, step)
        recorder, cells, fields = traced
        if self._changes_types(traced):
            return None  # e.g. whole numbers to which the rules add others: they are floats from the next step on
        branches = self._other_branches(segment, recorder, step)
        if branches is None:
            return None
        arguments, finish = assemble(recorder, cells, fields, self.exact, branches).placed(lambda key: self._place(key, recorder))
        self.written |= {key[1] for key in fields}
        stages, constants, _, commits, sums = arguments
        content = (tuple(constants), tuple(commits), repr(finish), repr(sums),
                   tuple((repr(before), code.tobytes(), over) for before, code, over in stages))
        index = segment.by_content.get(content)
        if index is None:
            reuse = None
            if len(segment.by_content) >= 32:  # recorded again in every step: keep the last ones
                reuse = segment.by_content.pop(next(iter(segment.by_content)))
                segment.programs = {key: entry for key, entry in segment.programs.items()
                                    if isinstance(entry, str) or entry.index != reuse}
            index = self.core.add_program(*arguments, reuse, finish)
            segment.by_content[content] = index
        return _Entry(index, tuple(recorder.choices), needed)

    def _changes_types(self, traced):
        recorder, _, fields = traced
        kinds = {} if self.table is None else recorder.population.kinds
        return any(self._field(key[1]).dtype != float for key in fields) or any(kind != self.kinds[name] for name, kind in kinds.items())

    def _other_branches(self, segment, recorder, step) -> bool | None:
        """Whether the rules may take other branches by chance; None if the type of a field or trait changes there.

        A step in which they do is repeated with the program of the other branch, which draws the same random numbers.
        NumPy cannot do that. It would draw new ones, and the event that led to the branch would be lost: a rare one
        would come half as often as it should. So if a branch needs NumPy, it has to be known before the first step.
        """
        known, found = segment.possible, False
        waiting = [(tuple(recorder.choices), recorder.by_chance())]
        known.update((tuple(recorder.choices[:k]), True) for k in range(len(recorder.choices) + 1))
        while waiting:
            choices, by_chance = waiting.pop(0)
            for number in by_chance:
                other = choices[:number] + (not choices[number],)
                if other not in known and segment.tried < _OTHERS:
                    segment.tried += 1
                    try:
                        with silent():  # a warning would tell of something that has not happened
                            traced, _ = self._traced(segment, step, other)
                    except (ValueError, ArithmeticError):  # the choice is a check
                        known[other] = False
                        continue
                    except _RefusedError as refusal:
                        if not isinstance(refusal.__cause__, (RuntimeError, AssertionError, Warning)):
                            raise
                        known[other] = False
                        continue
                    if self._changes_types(traced):
                        return None
                    own = tuple(traced[0].choices)
                    known.update((own[:k], True) for k in range(number + 1, len(own) + 1))
                    waiting.append((own, [k for k in traced[0].by_chance() if k > number]))
                found = found or known.get(other, True)
        return found

    def _traced(self, segment, step, choices=None):
        """The recording of a segment, and the step for which alone it holds or None."""
        choices = segment.choices if choices is None else choices
        try:
            return self._trace(segment.operators, choices, None), None
        except _RefusedError:
            if not self.saw_step:
                raise
        traced = self._trace(segment.operators, choices, step)
        return traced, step if self.needs_step else None

    def _trace(self, operators, choices, step):
        recorder = Recorder(self.dims, choices)
        self.saw_step, self.needs_step = False, False
        functions, around = [*switching._CUES.values(), *mutations._EFFECTS.values()], []
        for index, operator in enumerate(operators):
            try:
                functions += self._functions(operator)
                around.append(Outside(self._written_by_users(operator), _parameters(operator)))
                around[-1].check()
            except TraceError as error:
                raise _RefusedError(index, str(error)) from None
            functions += around[-1].functions
        try:
            return self._record_all(recorder, operators, functions, around, step)
        finally:  # a rule that changes something outside it, e.g. a list, would do so in every step
            names = [own.changed() for own in around]
            for own, name in zip(around, names):
                if name is not None:
                    own.restore()
            index = next((index for index, name in enumerate(names) if name is not None), None)
            if index is not None:
                raise _RefusedError(index, f"the rule changes {names[index]}, which is outside it")

    def _record_all(self, recorder, operators, functions, around, step):
        cells, written, changed = self.cells_of(recorder), {}, set()
        with recording(recorder, functions):
            for index, operator in enumerate(operators):
                TraceError.last(forget=True)
                try:
                    state = self._apply(operator, recorder, cells, written, step)
                    if TraceError.last() is not None:
                        raise TraceError.last()
                except TraceError as error:
                    raise _RefusedError(index, str(error)) from error
                except (ValueError, ArithmeticError):
                    raise
                except Exception as error:
                    raise _RefusedError(index, f"{type(error).__name__}: {error}") from error
                finally:
                    self.saw_step = self.saw_step or ("step", None) in recorder._known
                cells, written = None if cells is None else state._counts, state._fields_written
                changed |= state._own_fields
        fields = {}
        for name in sorted(changed):
            values = written[name].ids
            fields.update({("field", name, k): int(value) for k, value in enumerate(values.ravel().tolist())})
        self.outside.update({id(operator): own for operator, own in zip(operators, around)})
        return recorder, None if cells is None else cells.ids.ravel().tolist(), fields

    def cells_of(self, recorder):
        """The cells at the start of a program: numbers per species and channel, or None and a table of cells."""
        if self.table is not None:
            recorder.population = Population(recorder, self.kinds, self.K, int(self.lgca.velocitychannels), self.exclusion,
                                             hasattr(self.lgca, "family_props"))
            return None
        ids = [recorder.source("cell", channel, (0.0, 1.0 if self.exclusion else self.most), True, bool(self.exclusion))
               for channel in range(self.n_species * self.K)]
        return Traced(recorder, np.reshape(ids, (self.n_species, self.K)), "i")

    def state_of(self, recorder, cells, written, **options):
        """The state that a rule gets while it is recorded."""
        kind = RecordedState if self.table is None else RecordedCellState
        return kind(self, recorder, cells, written, **options)

    def _functions(self, operator):
        """The functions of a rule that the user may have written."""
        if isinstance(operator, FunctionInteractionOperator):
            functions = [recordable(operator.rule.function)]
        elif isinstance(operator, BlocksOperator):
            functions = [operator.compiled.function]
        else:
            functions = [term.definition.function for term in operator.terms if term.beta]
            for term in operator.terms:
                if term.definition.name == "blocks.cue":
                    functions.append(self._cue(term).function)
        return functions

    def _written_by_users(self, operator):
        """All functions of a rule: its own, and effects of mutations and cues that its parameters name."""
        found, waiting = self._functions(operator), _parameters(operator)
        while waiting:
            value = waiting.pop()
            if isinstance(value, Mapping):
                waiting += value.values()
            elif isinstance(value, (list, tuple)):
                waiting += value
            elif isinstance(value, str):
                found += [own[value] for own in (switching._CUES, mutations._EFFECTS) if value in own]
            elif callable(value):
                found.append(value)
        return found

    def _cue(self, term):
        return _compile_for(self.lgca, dict(term.parameters), "cue", str(term.parameters.get("title") or "blocks.cue"))

    def _apply(self, operator, recorder, cells, written, step):
        """Record one rule; returns the state after it."""
        if isinstance(operator, BoltzmannReorientationOperator):
            return self._apply_reorientation(operator, recorder, cells, written, step)
        state = self.state_of(recorder, cells, written, kind=operator.operator_kind, capacity=operator._capacity, step=step)
        state._owner = operator
        if isinstance(operator, BlocksOperator):
            operator.compiled.function(state, **_tables(_plain_values(operator.parameters)))
        else:
            momentum = "momentum" in operator.rule.conserves
            before, mark = state._counts if momentum else None, state.mark()
            result = recordable(operator.rule.function)(
                state, **_tables(read_only({**operator._array_defaults, **operator.parameters})))
            if isinstance(result, Traced) and state.mark() == mark and not state.fields_written:
                raise TraceError("the rule returns an array and changes nothing")
            if momentum:
                change = (state._counts - before)[..., :state.velocitychannels].sum(axis=-2)
                if np.any(np.abs(change @ np.asarray(state.c).T) > 1e-6):
                    raise ValueError("the sum of the cell velocities changed")
        state.commit()
        return state

    def _apply_reorientation(self, operator, recorder, cells, written, step):
        """:class:`~lgca.pipeline.BoltzmannReorientationOperator`: the weights of all terms, then one draw."""
        after = self.state_of(recorder, cells, written, kind="reorientation", step=step)
        allowed = channel_mask(operator.channels, self.K, after.velocitychannels)
        weights = Traced(recorder, np.full((self.n_species, self.K), recorder.constant(0)), "f")
        scores = None  # of every cell in every channel, for terms that differ between the cells of a node
        for term in operator.terms:
            if term.beta == 0:
                continue
            state = self.state_of(recorder, cells, written, kind=None, step=step)
            state._read_only, state._taking_part = True, None if allowed.all() else allowed
            if term.sensed_species is not None:
                state = state.sensing(term.sensed_species)
            values = self._field_of(term, state)
            term.fields_read |= state.fields_read
            written.update({name: state._fields_written[name] for name in state.fields_read})
            if isinstance(values, CellWeights) or term.trait is not None:
                own = _cell_scores(values, term, state)
                scores = own if scores is None else scores + own
                continue
            own = _channel_weights(values, term.coupling, state, term.name)
            rows = slice(None) if term.species is None else slice(term.species, term.species + 1)
            weights[..., rows, :] += term.beta * own[..., None, :]
        moving = np.ones(self.n_species, dtype=bool)
        still = operator._still_species(self.n_species)
        if still is not None:
            moving[still] = False
        if scores is None:
            after._draw_channels(weights, allowed, moving)
            return after
        scores = scores + weights[..., 0, :][after.cells.node]
        if not np.all(np.abs(scores) < 1e300):
            raise ValueError("the scores of the cells in the channels are too large")
        after._draw_channels(scores, allowed, moving, sweeps=operator.sweeps)
        return after

    def _field_of(self, term, state):
        if term.definition.name == "blocks.cue":
            compiled = self._cue(term)
            state.fields_read |= compiled.analysis.fields_read
            return compiled.function(state, **_tables(_plain_values(term.parameters)))
        return term.definition.function(state, **_tables(read_only({**term._array_defaults, **term.parameters})))

    # ----------------------------------------------------- globals and fields

    def _place(self, key, recorder):
        """The number of a global in the core."""
        if key[0] == "data":
            values = recorder.data[key[1]]
            key = ("data", values.tobytes())
            if key not in self._places:
                self._places[key] = self.core.add_global(self.nodes)
                self.core.set_global(self._places[key], np.ascontiguousarray(values))
        elif key[0] == "trait":
            return self.table.number(key[1])
        elif key not in self._places:
            self._places[key] = self.core.add_global({"one": 1, "cells": 0}.get(key[0], self.nodes))
            if key[0] == "field":
                self._send_field(key[1], key[2])
        return self._places[key]

    def recorded_field(self, recorder, name):
        """The field ``name`` as a rule that is being recorded reads it."""
        values = self._field(name)
        trailing = values.shape[len(self.dims):]
        kind, bounds = values.dtype.kind, None
        if kind in "iu" and values.dtype.itemsize < 8:
            bounds = float(np.iinfo(values.dtype).min), float(np.iinfo(values.dtype).max)
        ids = [recorder.source("global", ("field", name, k), (0.0, 1.0) if kind == "b" else bounds, kind != "f", kind == "b")
               for k in range(int(np.prod(trailing, dtype=int)))]
        if name not in self.fields:  # the core gets these values, see _place
            self.fields[name] = values.copy()
        return Traced(recorder, np.reshape(np.array(ids, dtype=np.int64), trailing), values.dtype)

    def _field(self, name):
        """The field of the model, without ghost nodes."""
        if name in ("nodes", "cell_density") or not hasattr(self.lgca, name):
            raise UnknownFieldError(f"state.fields.{name} does not exist; declare the field in StateSpec.fields")
        values = np.asarray(getattr(self.lgca, name))
        dims = len(self.dims)
        if values.shape[:dims] != self.dims:
            values = values[self.interior]
        if values.shape[:dims] != self.dims or values.dtype.kind not in "biuf":
            raise TraceError(f"the field {name!r}")
        return values

    def _send_field(self, name, component=None):
        values = self._field(name).reshape((self.nodes, -1) if len(self.dims) == 1 else self.dims + (-1,))
        for k in range(values.shape[-1]) if component is None else (component,):
            place = self._places.get(("field", name, k))
            if place is not None:
                self.core.set_global(place, np.ascontiguousarray(values[..., k].ravel(order="F"), dtype=float))

    def _import(self):
        """Bring what Python changed since the last step into the core."""
        lgca = self.lgca
        if self.unsupported:
            return
        if self.table is not None:
            if not self.ahead:
                self.table.send(self.changed)
                kinds = self.table.kinds()
                if kinds != self.kinds:  # rules see other traits: they have to be recorded again
                    self.kinds, self.stale = kinds, True
                    for segment in self.plan or ():
                        segment.programs.clear()
                        segment.possible, segment.tried = {}, 0
        elif not self.ahead and (self.changed or self.last is None or not np.array_equal(lgca.nodes, self.last)):
            nodes = lgca.nodes
            cells = nodes[self.interior].reshape(self.dims + (self.n_species, self.K))
            cells = np.moveaxis(cells, (-2, -1), (0, 1))
            cells = cells.transpose((0, 1, *range(cells.ndim - 1, 1, -1)))
            if not self.exclusion and cells.max(initial=0) > self.most:
                return self._give_up()
            if self.exclusion:
                self.core.set_flags(np.ascontiguousarray(cells).view(np.uint8).ravel())
            else:
                self.core.set_cells(np.ascontiguousarray(cells, dtype=np.int64).ravel())
            self.last = nodes.copy()
        for name, last in self.fields.items():
            values = self._field(name)
            if last is not None and last.dtype != values.dtype:  # NumPy computes with another type
                for segment in self.plan or ():
                    segment.programs.clear()
                    segment.possible, segment.tried = {}, 0
            if last is None or last.shape != values.shape or not np.array_equal(values, last, equal_nan=True):
                self._send_field(name)
                self.fields[name] = values.copy()
        self.changed = False

    def cells(self):
        """The numbers of cells in the core, shape ``dims + (n_species, K)``."""
        if self.table is not None:
            return self.table.cells()
        cells = self.core.cells().reshape((self.n_species, self.K, *self.dims[::-1]))
        return cells.transpose((*range(cells.ndim - 1, 1, -1), 0, 1))

    def export(self) -> None:
        """Bring the arrays of the model up to date."""
        if not self.ahead:
            return
        lgca = self.lgca
        if self.table is not None:
            self.table.export()
        else:
            nodes = np.zeros_like(lgca.nodes)
            nodes[self.interior] = self.cells().reshape(nodes[self.interior].shape)
            lgca.nodes = nodes
            lgca.apply_boundaries()
            lgca.update_dynamic_fields()
            self.last = lgca.nodes.copy()
        self.ahead = False
        for name in self.written:
            old = np.asarray(getattr(lgca, name))
            shape = self._field(name).shape
            parts = [self.core.global_values(self._places["field", name, k])
                     for k in range(int(np.prod(shape[len(self.dims):], dtype=int)))]
            values = np.stack([part.reshape(self.dims, order="F") for part in parts], axis=-1).reshape(shape)
            self.fields[name] = values.copy()
            setattr(lgca, name, values if old.shape[:len(self.dims)] == self.dims else _pad_field(lgca, name, values))

    def look(self, read):
        """What ``read()`` finds in the core, between two calls of :meth:`advance`."""
        return read()

    def measure(self):
        """Cells per species and channel, and the number of occupied nodes, without :meth:`export`."""
        totals, occupied = self.core.measure()
        return totals.reshape(self.n_species, self.K), occupied

    # ----------------------------------------------- the lattice, found by trying it out

    def _moves(self):
        """Where the cells of every channel come from in the propagation, on the small lattice: the channels, -1 if none, and
        the nodes, both of shape ``(at most 2, channels, nodes)``; None if that is not a table."""
        if self.lgca.bc == "inflow":  # new cells at the edge, drawn at random
            return None
        few, dims = self.regular.few, self.regular.small
        shape = dims + (self.n_species, self.K)
        size, slots = int(np.prod(shape)), self.n_species * self.K
        sources = self._propagated(np.ones(shape, dtype=np.int64))
        numbers = np.arange(1, size + 1, dtype=np.int64).reshape(shape)
        first = self._propagated(numbers)  # the number of the channel that the cells come from, or the sum of two
        if sources.max() > 2:
            return None
        both = np.flatnonzero(sources == 2)
        other = np.zeros(size, dtype=np.int64)
        if len(both):  # x + y and x² + y² are known
            total = first.ravel()[both]
            squares = self._propagated(numbers ** 2).ravel()[both]
            large = np.rint((total + np.sqrt(np.maximum(2 * squares - total ** 2, 0).astype(float))) / 2).astype(np.int64)
            first.reshape(-1)[both], other[both] = large, total - large
        origins = np.stack([self._flat(own) for own in ((first, other.reshape(shape)) if len(both) else (first,))]) - 1
        node, slot = np.divmod(np.maximum(origins, 0), slots)
        slot = np.where(origins < 0, -1, slot)
        source = np.ravel_multi_index(np.unravel_index(node, dims), dims, order="F")
        rng = np.random.default_rng(0)
        for _ in range(2):  # does the table do what the model does?
            cells = rng.integers(0, 10, shape, dtype=np.uint8)
            cells = cells < 4 if self.exclusion else cells % 4
            wanted = self._flat(self._propagated(cells.astype(self.lgca.nodes.dtype)))
            if not np.array_equal(np.where(slot < 0, 0, self._flat(cells).astype(np.int32)[slot, source]).sum(axis=0), wanted):
                return None
        assert slot.shape[-1] == few
        return slot, source

    def _set_moves(self, slot, source) -> None:
        """Tell the core what :meth:`_moves` found, for the whole lattice."""
        number, rows = self.regular.number(), []
        for own, there in zip(slot, source):
            for channel in range(len(own)):
                if (own[channel] < 0).all():
                    continue
                to = np.flatnonzero((own[channel] >= 0)[number])
                kind = number[to]
                begins = own[channel][kind] * self.nodes + to + self.regular.distance(np.arange(self.regular.few), there[channel])[kind]
                rows += [(channel, start, begin // self.nodes, begin % self.nodes, length) for start, begin, length in _runs(to, begins, self.nodes)]
        self.core.set_moves(np.array(rows, dtype=np.int64).reshape(-1, 5))

    def _flat(self, values):
        """``dims + (n_species, K)`` as one row per channel, nodes in the order of the core."""
        values = np.moveaxis(values, (-2, -1), (0, 1))
        return values.transpose((0, 1, *range(values.ndim - 1, 1, -1))).reshape(self.n_species * self.K, -1)

    def _propagated(self, cells):
        probe, inside = bound_copy(self.regular.lattice), self.regular.interior
        padded = tuple(size + 2 * int(probe.r_int) for size in self.regular.small)
        probe.nodes = np.zeros(padded + self.lgca.nodes.shape[len(self.dims):], dtype=cells.dtype)
        probe.nodes[inside] = cells.reshape(probe.nodes[inside].shape)
        probe.apply_boundaries()
        probe.propagation()
        probe.apply_boundaries()
        return probe.nodes[inside].reshape(cells.shape)

    def _neighbours(self, key, pad):
        """The table of neighbours for values with the ghost nodes of ``pad``, and what the ghosts add."""
        found = self._tables.get(("table", key))
        if found is not None:
            return found
        dims, few = self.regular.small, self.regular.few
        weight = lambda values: self.regular.lattice.channel_weight(pad(values))[self.regular.interior]
        fixed = weight(np.zeros(dims))
        if not np.all(np.isin(weight(np.ones(dims)) - fixed, (0, 1))):
            raise TraceError("the neighbours of this lattice")
        origin = np.rint(weight(np.arange(1.0, few + 1).reshape(dims, order="F")) - fixed).astype(np.int64)
        directions = origin.shape[-1]
        trial = np.random.default_rng(1).random(dims)
        found, values = weight(trial), np.append(0.0, trial.ravel(order="F"))
        if not np.allclose(found, values[origin] + fixed, rtol=0, atol=1e-12):
            raise TraceError("the neighbours of this lattice")
        table = self._add_table(np.stack([origin[..., direction].ravel(order="F") - 1 for direction in self.order]))
        found = self._tables["table", key] = (table, directions, fixed if np.any(fixed) else None)
        return found

    def _add_table(self, sources) -> int:
        """Tell the core the neighbours in every direction, on the small lattice; -1: none."""
        number, rows, own = self.regular.number(), [], np.arange(self.regular.few)
        for place, source in enumerate(sources):
            to = np.flatnonzero((source >= 0)[number])
            there = to + self.regular.distance(own, np.maximum(source, 0))[number[to]]
            rows += [(place, start, begin, length) for start, begin, length in _runs(to, there, self.nodes)]
        return self.core.add_table(len(sources), np.array(rows, dtype=np.int64).reshape(-1, 4))

    def _pad(self, values):
        width = int(self.lgca.r_int)
        wrapped = {"periodic": range(len(self.dims)), "inflow": range(1, len(self.dims))}.get(self.lgca.bc, ())
        for axis in range(len(self.dims)):
            pad = [(0, 0)] * values.ndim
            pad[axis] = (width, width)
            values = np.pad(values, pad, mode="wrap" if axis in wrapped else "constant")
        return values

    def neighbour_table(self):
        return self._neighbours("lattice", self._pad)[:2]

    def neighbour_sum(self):
        table, directions = self.neighbour_table()
        if ("sum",) not in self._tables:
            lattice, inside = self.regular.lattice, self.regular.interior
            trial = self._pad(np.random.default_rng(2).random(self.regular.small))
            if not np.allclose(lattice.nb_sum(trial)[inside], lattice.channel_weight(trial)[inside].sum(axis=-1)):
                raise TraceError("the sum over the neighbours of this lattice")
            self._tables["sum",] = True
        return table, directions

    def gradient(self, name):
        """Table, weights per axis and direction, the part of fixed walls, and the divisor, for the gradient of a field."""
        key = ("gradient", name)
        if key not in self._tables:
            pad, where = self._pad, "lattice"
            if name is not None:
                where = repr(getattr(self.lgca, "_field_sides", {}).get(name))
                pad = lambda values: _pad_field(self.lgca, name, values)
            table, directions, fixed = self._neighbours(where, pad)
            lattice, inside, few = self.regular.lattice, self.regular.interior, self.regular.few
            trial = pad(np.random.default_rng(3).random(self.regular.small))
            gradient = lattice.gradient(trial)[inside].reshape(few, -1)
            around = lattice.channel_weight(trial)[inside].reshape(few, directions)
            velocities = np.asarray(self.lgca.c, dtype=float)
            straight = velocities * (np.abs(velocities).sum(axis=0) == 1)
            for weights, divisor in ((straight, 2.0), (velocities, directions / 2)):  # central differences; hexagonal lattice
                if np.allclose(around @ weights.T / divisor, gradient, rtol=0, atol=1e-10):
                    break
            else:
                raise TraceError("the gradient of this lattice")
            offsets = [None if fixed is None else self.regular.spread(fixed @ row) for row in weights]
            self._tables[key] = (table, weights, offsets, divisor)
        return self._tables[key]


# ------------------------------------------------------------------------------------- helpers

def _runs(to, source, nodes):
    """Pieces in which both the nodes and their sources follow each other: (first node, first source, length)."""
    if not len(to):
        return []
    # a run must not go over from one channel to the next
    breaks = np.flatnonzero((np.diff(to) != 1) | (np.diff(source) != 1) | (source[1:] % nodes == 0)) + 1
    starts = np.concatenate([[0], breaks])
    lengths = np.diff(np.concatenate([starts, [len(to)]]))
    return zip(to[starts].tolist(), source[starts].tolist(), lengths.tolist())


def _groups(operators, field_updates):
    """The groups that run together, those of stacks included."""
    for group in _field_groups(operators, field_updates):
        if isinstance(group[0], StackOperator):
            yield from _groups(group[0].operators, group[0].field_updates)
        else:
            yield group


def _flat(operators):
    for operator in operators:
        if isinstance(operator, StackOperator):
            yield from _flat(operator.operators)
        else:
            yield operator


def _members(operators):
    """The operators of a segment, in which fields that are solved together form a list."""
    for operator in operators:
        yield from operator if isinstance(operator, list) else (operator,)


def _parameters(operator) -> list:
    """The parameters of an operator, and those of its terms."""
    return [operator.parameters, *(term.parameters for term in getattr(operator, "terms", ()))]


def _mark(operator):
    """Changes when somebody changes the parameters of an operator in the running model."""
    try:
        terms = [(term.beta, term.species, term.parameters) for term in getattr(operator, "terms", ())]
        return id(operator), pickle.dumps((dict(operator.parameters), terms))
    except Exception:  # noqa: BLE001 - parameters that cannot be pickled
        return id(operator), None


def _channel_weights(values, coupling, state, name):
    """The weight of every channel from what a term returned, as in ``pipeline._FieldTerm.prepare``."""
    if values is None:
        raise ValueError(f"{name} returned nothing; is a return missing?")
    rec, dims = state.recorder, state.dims
    if not isinstance(values, Traced):
        values = np.asarray(values, dtype=float)
    velocity, d = state.velocitychannels, state.c.shape[0]
    shapes = {"flux": [(d,)], "nematic": [(d, d)], "rest": [()], "channels": [(velocity,), (state.K,)]}[coupling]
    zero = Traced(rec, rec.constant(0), "f")
    for shape in shapes:
        try:
            with TraceError.expected():
                own = np.broadcast_to(zero[(..., *(None,) * len(shape))], dims + shape) + values
        except (ValueError, TraceError):
            continue
        if own.shape == dims + shape:
            break
    else:
        raise TraceError(f"the shape of what {name} returned")
    if not np.all(np.isfinite(own)):
        raise ValueError(f"{name} returned values that are not finite")
    weights = Traced(rec, np.full(state.K, rec.constant(0)), "f")
    if coupling == "flux":
        weights[..., :velocity] = own @ state.c
    elif coupling == "nematic":
        weights[..., :velocity] = np.einsum("...ab,ai,bi->...i", own, state.c, state.c)
    elif coupling == "rest":
        weights[..., velocity:] = own[..., None]
    else:
        weights[..., :shape[0]] = own
    return weights


def _cell_scores(values, term, state):
    """What a term adds to the score of every cell in every channel, as in ``_cell_scores`` of the operator."""
    cells, velocity = state.cells, state.velocitychannels
    if isinstance(values, CellWeights):
        label, own = values.labels, values.values
        if not isinstance(label, Traced) or not label.tells("label") or label.leads != cells.label.leads or (
                not isinstance(own, Traced)):
            raise TraceError("CellWeights for anything but all cells")
        weights = Traced(state.recorder, np.full(state.K, state.recorder.constant(0)), "f", own.leads)
        if term.coupling == "rest" and own.ndim == 1:
            weights[:, velocity:] = own[:, None]
        elif term.coupling == "channels" and own.ndim == 2 and own.shape[1] in (velocity, state.K):
            weights[:, :own.shape[1]] = own
        else:
            raise ValueError(f"{term.name} returned CellWeights that do not fit the coupling {term.coupling!r}")
        if not np.all(np.isfinite(weights)):
            raise ValueError(f"{term.name} returned values that are not finite")
    else:
        weights = _channel_weights(values, term.coupling, state, term.name)[cells.node]
    if term.trait is None:
        return term.beta * weights
    strength = cells[term.trait].astype(float)
    if not np.all(np.isfinite(strength)):
        raise ValueError(f"the trait {term.trait!r} must be finite for every cell")
    return (term.beta * strength)[:, None] * weights


def _tables(parameters):
    """Parameters of a rule, with arrays that can be read at an index that depends on the state."""
    return {name: _table(value) if isinstance(value, np.ndarray) else value for name, value in parameters.items()}
