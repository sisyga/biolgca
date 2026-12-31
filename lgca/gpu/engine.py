"""Runs the steps of a model on the graphics card."""

from __future__ import annotations

import contextlib
import copy
import math
import warnings
import weakref

import numpy as np

from ..fast.engine import _BRANCHES, FastBackend, PDEOperator, _flat
from .card import CardLostError, card
from .core import MOST, TOO_MANY, GpuCore, Part, Snapshot
from .fields import GpuFieldGroup
from .table import GpuCellTable
from .translate import NOWHERE, UnsupportedError

__all__ = ["GpuBackend"]

_PATIENCE = 15  # seconds that Studio waits for the shaders of a model; then the compiled core runs it
_COPIED = 2 ** 23  # channels of a lattice that is copied to try a step


class _OtherBranchesError(Exception):
    """The rules take other branches than those that were recorded."""


class GpuBackend(FastBackend):
    """Records the rules as :class:`~lgca.fast.engine.FastBackend` does, and runs them on the graphics card.

    A model that it cannot run goes on with the compiled core as a whole; ``refusal`` says why.
    """

    name, field_group = "gpu", GpuFieldGroup
    most, exact = MOST, 2 ** 24  # single precision holds smaller integers without rounding

    def __init__(self, threads=None):
        super().__init__(threads)
        self.refusal = None
        self.lost = []  # steps whose equations the card did not solve
        self.kept, self.patient = 0, True  # the step whose state Python has too; False: Studio, see advance
        self.model, self.tried = None, None  # what runs, for _try_a_copy; the plan that was tried
        self.inside = False  # advance, which goes on by itself where the card breaks off
        self.watched = False  # whether sums are kept after every step, see watch
        self.past = []  # the sums of the steps before the compiled core took over

    def __reduce__(self):
        return GpuBackend, (self.threads,)

    def details(self):
        """The card, or why the model does not run there."""
        try:
            return {"refusal": self.refusal} if self.refusal else {"card": card().name}
        except UnsupportedError as error:  # there is none, or not any more
            return {"refusal": str(error)}

    def _new_core(self, *arguments):
        if self.refusal is None:
            try:
                return GpuCore(*arguments), Snapshot()
            except UnsupportedError as error:
                self.refusal = str(error)
        self.most, self.exact = FastBackend.most, FastBackend.exact
        return super()._new_core(*arguments)

    def _set_moves(self, slot, source):
        if not self.on_card:
            return super()._set_moves(slot, source)
        own = np.broadcast_to(np.arange(self.regular.few), source.shape)
        return self.core.set_moves(slot, self.regular.distance(own, source), self.regular.number())

    def _add_table(self, sources):
        if not self.on_card:
            return super()._add_table(sources)
        away = self.regular.distance(np.broadcast_to(np.arange(self.regular.few), sources.shape), np.maximum(sources, 0))
        return self.core.add_table(np.where(sources >= 0, away, NOWHERE), self.regular.number())

    def _new_table(self):
        return GpuCellTable(self) if self.on_card else super()._new_table()

    def advance(self, model, steps=1, sync=True):
        """As ``FastBackend.advance``; where the card has no shader for something, the compiled core takes over.

        If the card breaks off, its state is lost, and the compiled core repeats the steps since the last one that Python knows.
        Without ``patient``, ``CardLostError`` leaves that to the caller, see :meth:`abandon`, and the compiled core also takes
        over if the shaders are not ready in time."""
        self.model, self.inside = weakref.ref(model), True
        try:
            self._advance(model, steps, sync)
        finally:
            self.inside = False

    def _advance(self, model, steps, sync):
        before = model._step
        if not self.ahead:
            self.kept = before
        while True:
            try:
                return super().advance(model, steps - (model._step - before), sync)
            except UnsupportedError as error:
                reason = str(error)
            except CardLostError as error:
                if not self.patient:
                    raise
                self._repeat(model, error)
                continue
            try:
                self._fall_back(reason)
            except CardLostError as error:
                if not self.patient:
                    raise
                self._repeat(model, error)
            else:
                if self.watched:  # the compiled core keeps no sums: whoever wants them asks after every step
                    steps = min(steps, model._step - before + 1)

    def _repeat(self, model, error):
        warnings.warn(f"{error}; the compiled core goes on from step {self.kept}", RuntimeWarning, stacklevel=4)
        self.abandon(model, error)

    def export(self):
        """As ``FastBackend.export``, as a whole or not at all."""
        if self.running:
            self.look(self._export)
        else:
            super().export()

    def _export(self):
        if not self.on_card:
            super().export()
            return
        names = self._names()
        with self.core.hold([place for key, place in self._places.items() if key in names]):
            super().export()

    def look(self, read):
        """If the card breaks off, the compiled core repeats the steps up to this one, and ``read`` begins again."""
        try:
            return read()
        except CardLostError as error:
            if self.inside or not self.patient:  # advance or Studio go on from here
                raise
            model = self.model()
            end = model._step
            self._repeat(model, error)
            while model._step < end:
                model._advance_a_while(end - model._step)
            return read()

    def abandon(self, model, error):
        """After the card broke off: back to the last state that Python knows, with the compiled core."""
        model._step, self.ahead = self.kept, False
        self._fall_back(error.refusal)
        self.past = []

    def prepare(self, model):
        try:
            super().prepare(model)
        except UnsupportedError as error:
            self._fall_back(str(error))
            super().prepare(model)

    def _planned(self):
        plan = super()._planned()
        if self.on_card:
            for segment in plan:
                if not segment.compiled:
                    operator = segment.operators[0]
                    operator = operator[0] if isinstance(operator, list) else operator
                    raise UnsupportedError(self.refused.get(id(operator), "a rule that NumPy runs"))
        return plan

    def _whole(self, plan):
        return all(segment.compiled for segment in plan) if self.on_card else super()._whole(plan)

    def _together(self, step, count):
        """Up to ``count`` steps with the rules and the equations of all segments, without reading anything in between."""
        if not self.on_card:
            return super()._together(step, count)
        total, attempts = 0, 0
        while total < count and attempts < _BRANCHES and not self.unsupported:
            plan, parts, wanted = self.plan, [], count - total
            for segment in plan:
                if segment.fields is not None:
                    if not self._prepare_fields(segment):
                        return total
                    parts += [(segment, part) for part in segment.fields.parts()]
                    continue
                entry = segment.programs.get(segment.choices)
                if isinstance(entry, str):
                    return total
                if entry is None or entry.step not in (None, step + total):
                    entry = self._record(segment, step + total)
                    if entry is None:
                        return total
                segment.choices = entry.choices
                wanted = wanted if entry.step is None else 1
                parts.append((segment, Part(entry.index, segment.seed, segment.propagate)))
            if self.plan is not plan:
                continue
            self.core.patience = math.inf if self.patient else _PATIENCE
            self.core.watch({key: self._places[key] for key in self._names()} if self.watched else None, self._traits())
            asks = self.tried is not plan and not self.ahead and any(segment.choices for segment in plan)
            self.core.doubt = self._try_a_copy if asks and self.lgca.nodes.size <= _COPIED else None
            try:
                done, failed, guard = self.core.run([part for _, part in parts], step + total, wanted)
            except _OtherBranchesError:
                continue
            total += done
            if done:
                self.ahead, attempts = True, 0
                for segment in plan:
                    if segment.fields is not None:
                        segment.fields.solved(done)
            if failed < 0:
                continue
            segment, attempts = parts[failed][0], attempts + 1
            if segment.fields is not None:
                if segment.fields.harder(guard):
                    attempts -= 1
                    continue
                self._not_solved(segment.fields, step + total)
                return total
            if guard == TOO_MANY:
                self._give_up()
            else:  # the other branch
                segment.choices = segment.choices[:guard] + (not segment.choices[guard],)
        return total

    def _try_a_copy(self):
        """Let the compiled core run the next step of a copy of the model, which takes less time than long shaders that turn out
        to be useless: because a rule needs NumPy after all, or because it takes other branches than those recorded."""
        self.tried = self.plan
        try:
            model = copy.deepcopy(self.model())
            model.use_backend("fast", self.threads)
            model.advance(1)
            other = model.backend
        except Exception:  # noqa: BLE001 - the step itself will show what is wrong
            return
        for segment in other.plan or ():
            if not segment.compiled and not any(isinstance(own, PDEOperator) for own in _flat(segment.operators)):
                raise UnsupportedError(other.refused.get(id(segment.operators[0]), "a rule that NumPy runs"))
        changed = False
        if [len(own.operators) for own in other.plan or ()] == [len(own.operators) for own in self.plan]:
            for own, tried in zip(self.plan, other.plan):
                if own.fields is None and own.choices != tried.choices:
                    own.choices, changed = tried.choices, True
        if changed:
            raise _OtherBranchesError

    def _not_solved(self, fields, step):
        """``PDEOperator`` repeats the step; if this happens again and again, the compiled core takes over."""
        self.lost = [own for own in self.lost if own > step - 100] + [step]
        if len(self.lost) > 5:
            raise UnsupportedError(fields.why)
        fields.skip = True

    # ------------------------------------------------------------------------------------- to look at

    @property
    def running(self) -> bool:
        """Whether the card has the present state, which the model does not know yet."""
        return self.on_card and self.ahead

    def at_once(self, seconds) -> int:
        """About how many steps the card makes in this time."""
        return max(1, int(seconds / self.core.per_step)) if self.on_card else 1

    def watch(self, on=True):
        """Keep the sums over the lattice after every step for :meth:`sums`."""
        self.watched, self.past = on, []
        if self.on_card:
            self.core.rows.clear()

    def _names(self):
        """The fields that the rules change, component by component, as the core knows them."""
        return [key for key in self._places if key[0] == "field" and key[1] in self.written]

    def _traits(self):
        """The traits of individual cells and their numbers in the core."""
        return {} if self.table is None else {name: self.table.number(name) for name in self.lgca.props}

    def sums(self):
        """For the steps since the last call: ``(first step, cells per species and channel, nodes with cells, sums of the
        fields, traits)``, arrays with one row per step. Of a field with several components, only the first. The traits of
        individual cells: name -> mean and standard deviation, and for ``family`` the number of families."""
        if not self.on_card:
            past, self.past = self.past, []
            return past
        rows, self.core.rows = self.core.rows, []
        return [(first, own[0].reshape(-1, self.n_species, self.K), own[1],
                 {name: own[2][:, k] for k, (_, name, component) in enumerate(names) if component == 0}, own[3])
                for first, names, own in rows if own is not None]

    def picture(self, fields, traits=()):
        """The present state without :meth:`export`: the cells, whether a number holds all channels of a node, those of the
        ``fields`` that the rules change, and the means of the ``traits`` at the nodes."""
        keys, known = [key for key in self._names() if key[1] in fields], self._traits()
        cells, whole, values = self.core.picture(self.dims, [self._places[key] for key in keys], [known[name] for name in traits])
        shown = {name: [own for key, own in zip(keys, values) if key[1] == name] for name in dict.fromkeys(key[1] for key in keys)}
        shape = self.dims if whole else (*self.dims, self.n_species, self.K)
        return cells.reshape(shape), whole, {
            name: np.stack(own, axis=-1).reshape(self._field(name).shape) for name, own in shown.items()}, {
            name: own.reshape(self.dims) for name, own in zip(traits, values[len(keys):])}

    @contextlib.contextmanager
    def for_a_copy(self):
        """The arrays of the model up to date, only for a copy that is made now.

        A model keeps the traits of dead cells, and every :meth:`export` gives labels to the cells born since the last one.
        If there are many of them during a run, e.g. for the states that Studio keeps, the dead take ever more memory. So
        these labels are given back afterwards: the model counts as behind the card again."""
        again = self.on_card and self.ahead and self.table is not None
        known = int(self.lgca.maxlabel) if again else 0
        self.export()
        again = again and self.on_card  # else the compiled core has taken over
        try:
            yield again
        finally:
            if again:
                self.table.give_back(known)
                self.ahead = True

    def trait(self, name):
        """The present values of a trait for all cells, without :meth:`export`."""
        return self.core.list.trait(self.table.number(name))

    def _core_step(self, model):
        return False if self.on_card else super()._core_step(model)  # see _together

    @property
    def on_card(self) -> bool:
        """Whether the card runs the model, rather than the compiled core."""
        return isinstance(getattr(self, "core", None), GpuCore)

    def _without_core(self, model):
        if self.on_card:  # more cells or larger numbers than single precision holds
            raise UnsupportedError(self.unsupported)
        super()._without_core(model)

    def _fall_back(self, reason):
        self.past = self.sums()
        self.export()
        self.unsupported = None
        self.refusal, self.lgca, self.pipeline = reason, None, None  # bound again, with the compiled core
