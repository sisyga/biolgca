"""Rules that a record of one call would get wrong are left to NumPy (lgca/fast/outside.py)."""

import functools
import itertools
import random
import time
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
from numpy.random import rand

from lgca import interaction
from lgca.model import ModelSpec, SpaceSpec, StateSpec, TimeSpec, build_model
from lgca.pipeline import InteractionPipelineSpec

pytest.importorskip("lgca_core")

KINDS = {"kind": "birth_death", "families": ("classical", "nove")}
CALLS, RATES, SHARED = [], {"death": 0.0}, SimpleNamespace(count=0)
OWN_RANDOM, LIMIT, TICKS = np.random.default_rng(1), 2, 0


class Counter:
    def __init__(self):
        self.count = 0

    def more(self):
        self.count += 1
        return self.count


class Slot:
    __slots__ = ("count",)


COUNTER, SLOT, STEPS, OWN_MODULE = Counter(), Slot(), itertools.count(), ModuleType("own_module")
SLOT.count = OWN_MODULE.count = 0

def model(*rules, seed=1, **state):
    return build_model(ModelSpec(space=SpaceSpec(geometry="hex", dims=(16, 16)), state=StateSpec(density=2.0, restchannels=2, **state),
                                 time=TimeSpec(steps=5, seed=seed), dynamics=InteractionPipelineSpec(operators=list(rules))), backend="fast")


def number(compiled):
    lgca = compiled.lgca
    return lgca.nodes[lgca.nonborder].sum()


def tick():
    global TICKS
    TICKS += 1
    return TICKS


def catches(state):
    try:
        mean = float(state.density.mean())
    except Exception:  # noqa: BLE001 - what a user may write
        mean = 0.0
    state.remove_cells(1.0 if mean > 1 else 0.0)


def appends(state):
    CALLS.append(1)
    state.remove_cells(0.1)


def appends_to_a_default(state, _calls=[]):  # noqa: B006
    _calls.append(1)
    state.remove_cells(1.0 if len(_calls) > 2 else 0.0)


def counts_in_an_object(state):
    state.remove_cells(1.0 if COUNTER.more() > 100 else 0.0)


def counts_in_a_namespace(state):
    SHARED.count += 1
    state.remove_cells(0.1)


def changes_a_global_in_a_helper(state):
    state.remove_cells(1.0 if tick() > 100 else 0.0)


def draws_on_its_own(state):
    state.remove_cells((OWN_RANDOM.random(state.dims) < 0.5)[..., None] * 1.0)


def draws_with_random(state):
    state.remove_cells(random.random())


def draws_with_numpy(state):
    state.remove_cells(rand(*state.dims)[..., None])


def imports_random(state):
    from random import random as draw
    state.remove_cells(draw())


def advances_an_iterator(state):
    state.remove_cells(1.0 if next(STEPS) > 100 else 0.0)


def counts_in_its_attribute(state):
    counts_in_its_attribute.count += 1
    state.remove_cells(0.1)


counts_in_its_attribute.count = 0


def counts_in_a_slot(state):
    SLOT.count += 1
    state.remove_cells(0.1)


def counts_in_a_module(state):
    OWN_MODULE.count += 1
    state.remove_cells(0.1)


def extends_a_parameter(state, history=()):
    history.append(1)
    state.remove_cells(1.0 if len(history) > 2 else 0.0)


def asks_the_clock(state):
    state.remove_cells(time.time() % 1)


def prints(state):
    print("cells:", state.density.sum())
    state.remove_cells(0.1)


@pytest.mark.parametrize("function, reason", [
    (catches, "reads from the state"), (appends, "changes CALLS"), (appends_to_a_default, "changes a default value"),
    (counts_in_an_object, "changes COUNTER"), (counts_in_a_namespace, "changes SHARED"),
    (changes_a_global_in_a_helper, "global variable TICKS"), (draws_on_its_own, "changes OWN_RANDOM"),
    (draws_with_random, "module random"), (draws_with_numpy, "module random"), (imports_random, "module random"),
    (advances_an_iterator, "an iterator"), (counts_in_its_attribute, "changes counts_in_its_attribute"),
    (counts_in_a_slot, "changes SLOT"), (counts_in_a_module, "changes OWN_MODULE.count"),
    (asks_the_clock, "module time"), (prints, "prints")])
def test_rules_that_do_not_repeat_themselves_run_in_numpy(function, reason):
    before = len(CALLS), COUNTER.count, SHARED.count, TICKS, OWN_RANDOM.bit_generator.state["state"]["state"]
    compiled = model(interaction(**KINDS)(function)())
    calls = [after - at for at, after in zip(before, (len(CALLS), COUNTER.count, SHARED.count, TICKS))]
    compiled.step()
    row, = compiled.backend.report()
    assert not row["compiled"] and reason in row["reason"]
    if function is catches:
        assert number(compiled) == 0
    # recording leaves no trace: a step calls the rule once
    after = len(CALLS), COUNTER.count, SHARED.count, TICKS
    assert sum(after) - sum(before[:4]) - sum(calls) == int(function in (
        appends, counts_in_an_object, counts_in_a_namespace, changes_a_global_in_a_helper))


def test_parameters_and_what_partial_functions_hold():
    held = []
    held_by = functools.partial(lambda held, state: held.append(1), held)
    compiled = model(interaction(**KINDS)(extends_a_parameter)(history=[]), interaction(**KINDS)(lambda state: held_by(state))())
    before = len(held)
    compiled.advance(2)
    assert number(compiled) > 0
    compiled.advance(1)
    assert number(compiled) == 0 and len(held) == before + 3
    assert [row["compiled"] for row in compiled.backend.report()] == [False, False]


def test_new_values_of_globals_count_from_the_next_step_on(monkeypatch):
    threshold = 100

    def dies(state):
        state.remove_cells(np.where(state.density >= LIMIT * threshold, 1.0, RATES["death"])[..., None])

    compiled = model(interaction(**KINDS)(dies)())
    cells = number(compiled)
    compiled.advance(3)
    assert compiled.backend.report()[0]["compiled"] and number(compiled) == cells
    monkeypatch.setitem(globals(), "LIMIT", 0.02)  # nodes with two cells or more
    compiled.advance(1)
    compiled.advance(1)
    assert 0 < number(compiled) < cells
    threshold = 1e9  # an enclosing variable
    monkeypatch.setitem(RATES, "death", 1.0)
    compiled.advance(1)
    assert compiled.backend.report()[0]["compiled"] and number(compiled) == 0


def test_a_rule_that_reads_what_another_one_changes():
    clock = {"time": 0}

    @interaction(**KINDS)
    def ticks(state):
        clock["time"] += 1
        state.counts = np.where((state.density > 100)[..., None, None], 0, state.counts)

    @interaction(**KINDS)
    def dies_later(state):
        state.remove_cells(1.0 if clock["time"] > 5 else 0.0)

    compiled = model(ticks(), dies_later())
    clock["time"] = 0
    compiled.advance(5)
    assert clock["time"] == 5 and number(compiled) > 0
    compiled.advance(2)
    assert clock["time"] == 7 and number(compiled) == 0
    assert "another rule changes clock" in compiled.backend.report()[1]["reason"]
