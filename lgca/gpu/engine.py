"""Runs the steps of a model on the graphics card."""

from __future__ import annotations

import contextlib

import numpy as np

from ..fast.engine import _BRANCHES, FastBackend
from .card import card
from .core import MOST, TOO_MANY, GpuCore, Part, Snapshot
from .fields import GpuFieldGroup
from .table import GpuCellTable
from .translate import NOWHERE, UnsupportedError

__all__ = ["GpuBackend"]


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
        self.watched = False  # whether sums are kept after every step, see watch

    def __reduce__(self):
        return GpuBackend, (self.threads,)

    def details(self):
        """The card, or why the model does not run there."""
        return {"refusal": self.refusal} if self.refusal else {"card": card().name}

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
        """As ``FastBackend.advance``; where the card has no shader for something, the compiled core takes over."""
        before = model._step
        while True:
            try:
                return super().advance(model, steps - (model._step - before), sync)
            except UnsupportedError as error:
                self._fall_back(str(error))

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
            self.core.watch({key: self._places[key] for key in self._names()} if self.watched else None, self._traits())
            done, failed, guard = self.core.run([part for _, part in parts], step + total, wanted)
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
                self._not_solved(segment.fields, step + total)
                return total
            if guard == TOO_MANY:
                self._give_up()
            else:  # the other branch
                segment.choices = segment.choices[:guard] + (not segment.choices[guard],)
        return total

    def _not_solved(self, fields, step):
        """``PDEOperator`` repeats the step; if this happens again and again, the compiled core takes over."""
        self.lost = [own for own in self.lost if own > step - 100] + [step]
        if len(self.lost) > 5:
            raise UnsupportedError("a field that the card does not solve well enough in single precision")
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
        self.watched = on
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
            return []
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
        self.export()
        self.unsupported = None
        self.refusal, self.lgca, self.pipeline = reason, None, None  # bound again, with the compiled core
