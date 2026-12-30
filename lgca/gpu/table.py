"""The cells of identity-based models on the graphics card and in the model: labels, places, traits and families."""

from __future__ import annotations

import numpy as np

from ..cells import trait_array
from ..fast.table import CellTable
from .translate import UnsupportedError

__all__ = ["GpuCellTable"]

_FEW = 4096  # different values of a trait that may be remembered exactly


class GpuCellTable(CellTable):
    """As :class:`~lgca.fast.table.CellTable`, for the list of cells of :class:`~lgca.gpu.cells.CellList`.

    Cells that are born on the card and die before the model asks for its cells never get a label in the model, so that
    long runs do not fill the memory with the traits of the dead.
    """

    def _set_destinations(self, channel, node):
        regular = self.engine.regular
        away = regular.distance(np.broadcast_to(np.arange(regular.few), node.shape), node)
        self.core.set_destinations(channel, node, away, regular.number())

    def send(self, force):
        for name in self.lgca.props:
            values = trait_array(self.lgca, name).values
            with np.errstate(over="ignore"):
                large = values.dtype.kind == "i" and values.size and np.abs(values).max() >= self.engine.exact or (
                    values.dtype.kind == "f" and np.any(np.isinf(values.astype(np.float32)) & np.isfinite(values)))
            if large:
                raise UnsupportedError(f"the trait {name!r}, whose values are too large for single precision")
        super().send(force)

    def export(self):
        lgca, core = self.lgca, self.core
        labels, _ = self.table()
        known = int(lgca.maxlabel)
        born = np.flatnonzero(labels > known)
        count = known + 1 + len(born)
        if core.counters()[0] != count or len(born):  # number them by their births
            labels = labels.copy()
            labels[born[np.argsort(labels[born])]] = np.arange(known + 1, count)
            core.list.set_labels(labels, count)
        old = np.flatnonzero(labels <= known)
        for name, index in self.traits.items():
            if name not in lgca.props:
                continue
            values, before = core.list.trait(index), trait_array(lgca, name)
            exact = _restored(values, labels, old, born, before.values)
            for trait in (before, self.sent[name]):
                trait._size = min(len(trait), known + 1)  # more if an attempt before this one ran out of memory
                own = exact.astype(trait.dtype, copy=False)
                changed = old[trait.values[labels[old]] != own[old]]
                if len(changed):
                    trait[labels[changed]] = own[changed]
                late = np.zeros(count - known - 1, dtype=trait.dtype)
                late[labels[born] - known - 1] = own[born]
                trait.extend(late)
        lgca.maxlabel = count - 1
        self._export_families()
        self._export_cells()
        self.counters = count - 1, int(getattr(lgca, "maxfamily", 0))
        if self.counters[1] != core.counters()[1] and hasattr(lgca, "family_props"):
            raise RuntimeError(f"the card has {core.counters()[1]} families, the model {self.counters[1]}")

    def give_back(self, known):
        """Labels above ``known`` are free again: the next :meth:`export` numbers the cells anew."""
        self.lgca.maxlabel = known
        for name, sent in self.sent.items():
            for trait in (sent, *([trait_array(self.lgca, name)] if name in self.lgca.props else ())):
                trait._data, trait._size = trait.values[:known + 1].copy(), known + 1
        self.counters = known, self.counters[1]


def _restored(values, labels, old, born, before):
    """Values from the card in the precision in which the model had them, wherever they are the same."""
    exact = values.astype(float)
    if before.dtype.kind != "f":
        return exact
    own = before[labels[old]]
    same = own.astype(np.float32) == values[old]
    exact[old[same]] = own[same]
    if len(born) and len(own):
        some = np.unique(before[::len(before) // 65536 + 1])
        if len(some) <= _FEW:  # inherited unchanged, not drawn anew
            short = some.astype(np.float32)
            at = np.minimum(np.searchsorted(short, values[born]), len(short) - 1)
            exact[born] = np.where(short[at] == values[born], some[at], exact[born])
    return exact
