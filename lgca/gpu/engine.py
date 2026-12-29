"""Runs the steps of a model on the graphics card."""

from __future__ import annotations

from ..fast.engine import _BRANCHES, FastBackend
from .card import card
from .core import MOST, TOO_MANY, GpuCore, Part, Snapshot
from .fields import GpuFieldGroup
from .translate import UnsupportedError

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
        if self._on_card():
            for segment in plan:
                if not segment.compiled:
                    operator = segment.operators[0]
                    operator = operator[0] if isinstance(operator, list) else operator
                    raise UnsupportedError(self.refused.get(id(operator), "a rule that NumPy runs"))
        return plan

    def _whole(self, plan):
        return all(segment.compiled for segment in plan) if self._on_card() else super()._whole(plan)

    def _together(self, step, count):
        """Up to ``count`` steps with the rules and the equations of all segments, without reading anything in between."""
        if not self._on_card():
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

    def _core_step(self, model):
        return False if self._on_card() else super()._core_step(model)  # see _together

    def _on_card(self):
        return isinstance(getattr(self, "core", None), GpuCore)

    def _without_core(self, model):
        if self._on_card():  # more cells or larger numbers than single precision holds
            raise UnsupportedError(self.unsupported)
        super()._without_core(model)

    def _fall_back(self, reason):
        self.export()
        self.unsupported = None
        self.refusal, self.lgca, self.pipeline = reason, None, None  # bound again, with the compiled core
