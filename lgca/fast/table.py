"""The cells of identity-based models in the compiled core: labels, places, traits and families.

The core keeps a table of the cells and one array per trait with a value for every label (``rust/src/population.rs``).
:class:`CellTable` brings what Python changed into the core and what the core changed back into the model. Traits and
families only ever grow with the labels, so only the values from the first changed label on are handed over.
"""

from __future__ import annotations

import numpy as np

from ..cells import SlotMaps, TraitArray, _require_family_tree, trait_array
from .program import EXACT
from .record import TraceError

__all__ = ["CellTable"]

_MOST_CHANNELS = 52  # a number holds one bit per channel
_LABELS = 2 ** 32 - 1  # fewer than these; labels and slots are numbers of 32 bits


class CellTable:
    """The table of the cells of ``engine.lgca`` in ``engine.core``."""

    def __init__(self, engine):
        self.engine, self.lgca, self.core, self.K = engine, engine.lgca, engine.core, engine.K
        # nodes in the core have the first coordinate next to each other
        self.order = np.arange(engine.nodes).reshape(engine.dims).ravel(order="F")  # node of the core -> of lgca
        self.rank = np.empty_like(self.order)
        self.rank[self.order] = np.arange(engine.nodes)
        self.lists = hasattr(self.lgca, "_cell_table")  # without volume exclusion
        self.maps = self.lgca._slot_table() if self.lists else None
        self._set_destinations(*self._destinations())
        self.traits = {}  # name -> number of the trait in the core
        self.sent = {}  # name -> the values that the core had when model and core were the same
        self.last = self.counters = None

    def _destinations(self):
        """The channel (-1: beyond the lattice) and the node to which the cells of every channel and node move, on the small
        lattice (:class:`~lgca.regular.Regular`)."""
        regular = self.engine.regular
        maps, few = SlotMaps(regular.lattice), regular.few
        to = maps["propagation"][maps["padded"]]
        to = np.where(to >= 0, maps["boundary"][to], -1)
        inner = np.where(to >= 0, maps["interior"][to], -1)
        if np.any((to >= 0) & (inner < 0)):
            raise TraceError("cells that stay behind the boundary for more than one step")
        order = np.arange(few).reshape(regular.small).ravel(order="F")  # node of the core -> of the small lattice
        rank = np.empty_like(order)
        rank[order] = np.arange(few)
        inner = inner.reshape(few, self.K)[order].T
        return np.where(inner >= 0, inner % self.K, -1), rank[np.maximum(inner, 0) // self.K]

    def _set_destinations(self, channel, node) -> None:
        """Tell the core what :meth:`_destinations` found, for the whole lattice."""
        regular = self.engine.regular
        number, own = regular.number(), np.arange(regular.few)
        slots = np.empty((len(number), self.K), dtype=np.int64)
        for k in range(self.K):
            there = np.arange(len(number)) + regular.distance(own, node[k])[number]
            slots[:, k] = np.where(channel[k][number] >= 0, there * self.K + channel[k][number], -1)
        self.core.set_destinations(slots.ravel())

    @staticmethod
    def reason_against(lgca) -> str | None:
        """Why the core cannot hold the cells of a model."""
        from ..nove_ib_base import _STORE_BOUNDARIES, NoVE_IBLGCA_base

        if lgca.maxlabel + 1 >= _LABELS or np.prod(lgca.dims, dtype=float) * lgca.K >= _LABELS:
            return "more labels, or channels of the lattice, than the core can number"
        if isinstance(lgca, NoVE_IBLGCA_base):
            if lgca.bc not in _STORE_BOUNDARIES:
                return f"the boundary {lgca.bc!r} of this model"
            _, slots = lgca._cell_table()
            if np.any(lgca._slot_table()["interior"][slots] < 0):
                return "cells behind the boundary"
        elif lgca.K > _MOST_CHANNELS:
            return f"more than {_MOST_CHANNELS} channels with volume exclusion"
        for name in lgca.props:
            values = lgca.props[name]
            values = values.values if isinstance(values, TraitArray) else np.asarray(values)
            if values.dtype not in (bool, int, np.int64, float):  # int: of 32 bits in the browser
                return f"the trait {name!r}, whose values are of type {values.dtype}"
            if values.shape != (int(lgca.maxlabel) + 1,):
                return f"the trait {name!r}, which does not have one value per label"
            if values.dtype.kind == "i" and values.size and np.abs(values).max() >= EXACT:
                return f"the trait {name!r}, whose values are too large"
        return None

    def kinds(self) -> dict:
        """The kind of the values of every trait: ``"b"``, ``"i"`` or ``"f"``."""
        return {name: trait_array(self.lgca, name).dtype.kind for name in self.lgca.props}

    def number(self, name) -> int:
        """The number of a trait in the core."""
        if name not in self.traits:
            self.traits[name] = self.core.add_trait()
        return self.traits[name]

    # --------------------------------------------------------------- to the core

    def _to_core(self, slots):
        """Slots of the core, ``node * K + channel``, for slots of the model's interior; -1 stays."""
        return np.where(slots >= 0, self.rank[slots // self.K] * self.K + slots % self.K, -1)

    def _to_model(self, slots):
        return self.order[slots // self.K] * self.K + slots % self.K

    def _read(self):
        """Labels and slots of the cells of the model; the same object as last time if nothing changed."""
        if self.lists:
            table = self.lgca._cell_table()
            last = self.last
            if table is last or last is not None and all(np.array_equal(a, b) for a, b in zip(table, last)):
                return last
            return table
        nodes = self.lgca.nodes
        return self.last if self.last is not None and np.array_equal(nodes, self.last) else nodes.astype(np.uint32)

    def send(self, force: bool) -> None:
        """Bring what Python changed since the last step into the core; everything if ``force``."""
        lgca, core = self.lgca, self.core
        now = self._read()
        counters = int(lgca.maxlabel), int(getattr(lgca, "maxfamily", 0))
        if force or now is not self.last or counters != self.counters:
            if self.lists:
                labels, slots = now
                slots = self.maps["interior"][slots]
            else:
                labels = now[self.engine.interior].ravel()
                slots = np.flatnonzero(labels)
                labels = labels[slots]
            if np.any(slots < 0) or len(labels) and labels.max() > counters[0]:
                raise TraceError("cells behind the boundary, or labels above maxlabel")
            core.set_table(self._to_core(slots).astype(np.int64), labels.astype(np.int64), counters[0] + 1, counters[1])
            self.last, self.counters = now, counters
        for name in self.sent.keys() - lgca.props.keys():  # removed, but one of this name may come again
            del self.sent[name]
        for name in lgca.props:
            values = trait_array(lgca, name).values
            index, last = self.number(name), self.sent.get(name)
            if force or last is None or len(last) != len(values) or not np.array_equal(last.values, values, equal_nan=True):
                core.set_trait(index, values.astype(float))
                self.sent[name] = TraitArray(values.astype(float))

    def sort(self) -> None:
        """Give the cells of the model the order in which NumPy keeps them, by label: its rules may depend on it.

        Without volume exclusion a rule finds the oldest cells first, e.g. where it takes the first ones, or
        sorts by a trait that several cells share. The core has them node by node, and :meth:`export` keeps that.
        """
        if self.lists:
            labels, slots = self.lgca._cell_table()
            order = np.argsort(labels)
            self.lgca._set_cell_table(labels[order], slots[order])

    # ------------------------------------------------------------- from the core

    def table(self):
        """Labels and slots of the cells in the core; the slots are those of the model's interior."""
        slots, labels = self.core.table()
        return labels, self._to_model(slots)

    def cells(self):
        """Cells per channel, shape ``dims + (1, K)``."""
        _, slots = self.table()
        return np.bincount(slots, minlength=self.engine.nodes * self.K).reshape(self.engine.dims + (1, self.K))

    def labels(self):
        """With volume exclusion: the label of the cell in every channel, 0 if it is empty."""
        labels, slots = self.table()
        nodes = np.zeros(self.engine.nodes * self.K, dtype=self.lgca.nodes.dtype)
        nodes[slots] = labels
        return nodes.reshape(self.engine.dims + (self.K,))

    def living_traits(self) -> dict:
        """The traits of the cells that live now, one value per cell; the positions of the cells stay in the core."""
        self._export_traits()
        labels, _ = self.table()
        return {name: trait_array(self.lgca, name).values[labels] for name in self.lgca.props}

    def export(self) -> None:
        """Bring cells, traits and families of the model up to date."""
        self._export_traits()
        self._export_cells()

    def _export_traits(self) -> None:
        """The traits and families of all labels, also of those given since the last time."""
        lgca, core = self.lgca, self.core
        count, families = core.counters()
        for name, index in self.traits.items():
            if name not in lgca.props:
                continue
            first, values = core.new_values(index)
            for trait in (trait_array(lgca, name), self.sent[name]):
                if trait.dtype == np.int32 and np.abs(values).max(initial=0) >= 2 ** 31:  # int, in the browser
                    trait._fit(np.zeros(0, dtype=np.int64))
                old, own = len(trait), values.astype(trait.dtype, copy=False)
                if first < old:
                    trait[first:old] = own[:old - first]
                trait.extend(own[old - first:])
        lgca.maxlabel = count - 1
        self._export_families()
        self.counters = count - 1, int(getattr(lgca, "maxfamily", 0))
        if self.counters[1] != families and hasattr(lgca, "family_props"):
            raise RuntimeError(f"the core has {families} families, the model {self.counters[1]}")

    def _export_families(self):
        lgca = self.lgca
        ancestors = self.core.new_ancestors()
        if len(ancestors):  # as cells._found_families, but some descend from others of them
            _require_family_tree(lgca)
            tree, first = lgca.family_props, int(lgca.maxfamily) + 1
            tree["descendants"].extend([] for _ in ancestors)
            for family, parent in enumerate(ancestors.tolist(), first):
                tree["ancestor"].append(parent)
                tree["descendants"][parent].append(family)
            lgca.maxfamily = first + len(ancestors) - 1

    def _export_cells(self):
        lgca = self.lgca
        if self.lists:
            labels, slots = self.table()
            lgca._set_cell_table(labels, self.maps["padded"][slots])
            self.last = lgca._cell_table()
        else:
            nodes = np.zeros_like(lgca.nodes)
            nodes[self.engine.interior] = self.labels()
            lgca.nodes = nodes
            lgca.apply_boundaries()
            self.last = lgca.nodes.astype(np.uint32)
        lgca.update_dynamic_fields()
