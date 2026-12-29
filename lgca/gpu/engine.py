"""Runs the steps of a model on the graphics card."""

from __future__ import annotations

from ..fast.engine import FastBackend
from .core import MOST, GpuCore, Snapshot, device
from .translate import UnsupportedError

__all__ = ["GpuBackend"]


class GpuBackend(FastBackend):
    """Records the rules as :class:`~lgca.fast.engine.FastBackend` does, and runs them on the graphics card.

    A model that it cannot run goes on with the compiled core as a whole; ``refusal`` says why.
    """

    name = "gpu"
    most, exact = MOST, 2 ** 24  # single precision holds smaller integers without rounding

    def __init__(self, threads=None):
        super().__init__(threads)
        self.refusal = None

    def __reduce__(self):
        return GpuBackend, (self.threads,)

    def details(self):
        """The card, or why the model does not run there."""
        return {"refusal": self.refusal} if self.refusal else {"card": device().adapter.info["device"]}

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
                if segment.fields is not None:
                    raise UnsupportedError("a field with an equation")
                if not segment.compiled:
                    operator = segment.operators[0]
                    operator = operator[0] if isinstance(operator, list) else operator
                    raise UnsupportedError(self.refused.get(id(operator), "a rule that NumPy runs"))
        return plan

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
