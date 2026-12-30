"""Turns what a :class:`~lgca.fast.record.Recorder` noted into a program for the machine (``rust/src/machine.rs``).

The machine goes through the lattice in blocks of nodes, or through the table of cells in blocks of cells. Values of
neighbours, of the whole lattice, or of all cells at a node need a pass over all of them first, so the operations are
sorted into *stages*: everything that can be computed before anybody asks for such values, then what needs them, and
so on. A stage is one for nodes or one for the cells of one version of the table (:mod:`lgca.fast.cells`).
Values that a later stage needs are kept in arrays ("globals"); all others live in registers, one per value that is
needed at the same time. Values that are the same everywhere are computed again wherever they are needed.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .record import DRAWS, ELSEWHERE, LATTICE, OPS

__all__ = ["EXACT", "Program", "assemble"]

EXACT = 2 ** 53  # the machine calculates with floats, which hold smaller integers without rounding
_TOO_LARGE = 2 ** 31 - 1  # the guard TOO_MANY of rust/src/machine.rs

_READS = ("cell", "global", "step", "table")  # cheap to read again in every stage
_PASSES = {"lattice_sum": 1, "lattice_max": 2, "lattice_min": 3, "count": 4, "tally": 5, "choose": 6,
           "place": 7, "arrange": 8, "divide": 9, "found": 10}


@dataclass
class Program:
    """A program in the form that ``lgca_core.Core.add_program`` takes, apart from the globals, which are named.

    ``globals`` lists the names of the globals that the code refers to by their place in the list: ``("field", name,
    component)``, ``("data", index)``, ``("trait", name)`` and working space, ``("work", k)`` with a value per node,
    ``("cells", k)`` with one per cell or ``("one", k)``. A stage is what happens before it, its code and what it goes
    through: 0 for the nodes, else the version of the table of cells. ``table``: the version of the table that the
    program ends with, the globals of the cells that are alive and of their channels (None: as before), and of traits.
    """

    stages: list = field(default_factory=list)
    table: tuple | None = None
    constants: list = field(default_factory=list)
    registers: int = 0
    commits: list = field(default_factory=list)
    sums: list = field(default_factory=list)  # over neighbours: (number of the table in the core, weights)
    globals: list = field(default_factory=list)

    def placed(self, place):
        """What ``add_program`` takes: ``place`` gives the number in the core for the name of a global.

        Returns ``(stages, constants, registers, commits, sums)`` and what the program leaves in the table of cells.
        """
        places = [place(key) for key in self.globals]

        def numbers(own):
            return [None if at is None else places[at] for at in own]

        stages = [([(code, table, numbers(sources), numbers(targets), weights, stream)
                    for code, table, sources, targets, weights, stream in before], _named(code, places), over)
                  for before, code, over in self.stages]
        finish = None
        if self.table is not None:
            version, alive, channel, traits = self.table
            finish = version, *numbers((alive, channel)), [tuple(numbers(own)) for own in traits]
        return (stages, self.constants, self.registers, [tuple(numbers(own)) for own in self.commits],
                self.sums), finish


def assemble(recorder, cells, fields, exact=EXACT, repeatable=False) -> Program:
    """The program that computes the values ``cells`` (one per channel) and ``fields`` (key of a global -> value).

    ``cells`` is None for identity-based models, whose cells ``recorder.population`` holds. ``exact``: smaller integers
    are held without rounding. ``repeatable``: every draw has random numbers of its own, so that a program recorded for
    another branch draws the same as this one up to there; else those of a stage share a stream, which is faster.
    """
    made_by, constants, domain, population = recorder.made_by, recorder.constants, recorder.domain, recorder.population
    # first, because they record operations: how daughters get traits that were set before the division, and checks
    outputs = _outputs(population)
    inexact = _inexact(recorder, [*fields.values(), *outputs.values()], exact)
    kinds = 1 if population is None else 1 + population.version

    def align(stage, own):
        """The first stage from ``stage`` on that goes through the nodes, or the cells, of a domain."""
        return stage + ((own or 0) - stage) % kinds

    # the stage in which a value is computed, or before which a pass provides it
    stage_of = {}
    for name, results, operands, _ in recorder.instructions:
        own = domain[results[0]]
        before = max((stage_of.get(value, 0) for value in operands), default=0)
        if own is not None and own > 1 and name != "divide":  # after the division that makes this version
            before = max(before, stage_of[population.divided[own]])
        if name in ("cell", "global", "step"):
            stage = 0
        elif name in LATTICE:
            stage = before + 1
        elif name in ELSEWHERE:  # the first operand is read from an array
            stored = stage_of[operands[0]] + (made_by[operands[0]][0] not in (*LATTICE, "global"))
            stage = align(max([stored, *(stage_of[value] for value in operands[1:])]), own)
        else:
            stage = before if own is None else align(before, own)
        for value in results:
            stage_of[value] = stage

    program = Program()
    sinks = []  # (stage, name, operand, extra)
    for violated, number in recorder.guards:
        sinks += [(align(stage_of.get(value, 0), domain[value]), "guard", value, number) for value in violated]
    sinks += [(align(stage_of[value], domain[value]), "guard", value, _TOO_LARGE) for value in inexact]
    last = max([stage for stage, *_ in sinks] + [
        align(stage_of.get(value, 0), domain[value]) for value in [*(cells or ()), *fields.values(), *outputs.values()]] + [0])
    ends = [(align(last, 0), "put", value, channel) for channel, value in enumerate(cells or ())]
    ends += [(align(last, 0), "store", value, key) for key, value in fields.items()]
    if population is not None:
        there = align(max((stage_of.get(value, 0) for value in outputs.values()), default=0), population.version)
        ends += [(there, "store", value, key) for key, value in outputs.items()]
    last = max([last, *(stage for stage, *_ in ends)])

    # what is needed at all, from the end to the start
    needed, waiting = set(), [value for _, _, value, _ in sinks + ends]
    waiting += [] if population is None else population.divided.values()
    last = max([last, *(stage_of[value] for value in waiting if value not in constants)])
    while waiting:
        value = waiting.pop()
        if value in needed or value in constants:
            continue
        needed.add(value)
        waiting += made_by[value][2]

    # values that cross from one stage to a later one, or that a pass reads, go to globals
    crossing, passes, seen = {}, {}, set()  # value -> last stage that reads it; stage -> instructions before it

    def cross(value, stage, stored=False):
        """Note that a stage, or (``stored``) a pass before it, reads the value."""
        if value in constants or (value, stage, stored) in seen:
            return
        seen.add((value, stage, stored))
        name, _, operands, _ = made_by[value]
        if name in LATTICE or name != "global" and domain[value] is not None and (
                stored or name not in _READS and stage_of[value] < stage):
            crossing[value] = max(crossing.get(value, 0), stage)
        elif domain[value] is None:
            for operand in operands:
                cross(operand, stage)

    for value in sorted(needed):
        name, results, operands, _ = made_by[value]
        if value != next((r for r in results if r in needed), None):
            continue
        if name in LATTICE:
            passes.setdefault(stage_of[value], []).append(made_by[value])
        if name not in _READS and (domain[value] is not None or name in LATTICE):
            for operand in operands[:1] if name in ELSEWHERE else operands:
                cross(operand, stage_of[value], name in LATTICE or name in ELSEWHERE)
    for stage, _, value, _ in sinks + ends:
        cross(value, stage)

    places = {}  # value -> place of its global

    def place(key):
        if key not in program.globals:
            program.globals.append(key)
        return program.globals.index(key)

    free, used = {"work": [], "one": [], "cells": []}, {"work": 0, "one": 0, "cells": 0}

    def work(kind):
        if free[kind]:
            return free[kind].pop()
        used[kind] += 1
        return place((kind, used[kind] - 1))

    def kind_of(value):
        return "one" if domain[value] is None else "cells" if domain[value] else "work"

    order = {value: index for index, value in enumerate(sorted({v for v in _operands(needed, made_by, sinks + ends)
                                                                if v in constants}))}
    program.constants = [constants[value] for value in order]
    writers = _Writer(order, recorder.streams if repeatable else {})
    released = {}  # stage -> globals that are free after it
    kept = {}
    for stage in range(last + 1):
        before = []
        for name, results, operands, extra in passes.get(stage, ()):
            sources = []
            for value in operands if name != "divide" else operands[:1]:
                source = places.get(value)
                sources.append(place(made_by[value][3]) if source is None else source)  # a field, read as it is
            targets = []
            for result in results if name != "divide" else ():
                if result not in needed:
                    targets.append(None)
                    continue
                kind = kind_of(result)
                places[result] = work(kind)
                released.setdefault(crossing.get(result, stage), []).append((kind, places[result]))
                targets.append(places[result])
            weights = [float(extra)] if name == "arrange" else []
            before.append((_PASSES[name], domain[operands[0]] or 0, sources, targets, weights, recorder.streams.get(results[0], 0)))
        for kind, own in released.pop(stage - 1, ()):  # read by the passes above for the last time
            free[kind].append(own)
        goals = [("guard", value, number) for at, _, value, number in sinks if at == stage]
        for value in sorted(crossing):
            name = made_by[value][0]
            if stage_of[value] == stage and name not in LATTICE and crossing[value] > stage:
                kind = kind_of(value)
                places[value] = work(kind)
                released.setdefault(crossing[value], []).append((kind, places[value]))
                goals.append(("store", value, places[value]))
        for at, name, value, target in ends:
            if at != stage:
                continue
            if name == "store":
                own = work("cells" if target[0] == "table" else "work")
                if target[0] == "table":
                    kept[target] = own
                else:
                    program.commits.append((own, place(target)))
                goals.append(("store", value, own))
            else:
                goals.append(("put", value, target))
        code = writers.write(goals, stage, recorder, stage_of, places, place, program.sums)
        program.stages.append((before, code, stage % kinds if len(code) else 0))
    if population is not None:
        program.table = (population.version, kept.get(("table", "alive")), kept.get(("table", "channel")),
                         [(place(("trait", key[2])), own) for key, own in kept.items() if key[1] == "trait"])
    program.registers = writers.registers
    return program


def _named(code, places):
    """The code with the numbers of globals and traits in the core."""
    code, at = code.copy(), 0
    while at < len(code):
        operation, outs, ins = code[at:at + 3]
        if operation in _PLACED:
            code[at + 3 + outs] = places[code[at + 3 + outs]]
        at += 3 + outs + ins
    return code


def _outputs(population) -> dict:
    """What a program leaves in the table of cells: key -> value."""
    if population is None:
        return {}
    rec, outputs = population.recorder, {}
    if rec.constants.get(population.alive) != 1:
        outputs["table", "alive"] = population.alive
    if population.version > 1 or rec.made_by.get(population.channel, ("",))[0] != "table":
        outputs["table", "channel"] = population.channel
    for name in sorted(population.changed):
        outputs["table", "trait", name] = population.trait(name)
    return outputs


def _inexact(recorder, outputs, exact) -> list:
    """Values that are not 0 where an integer has grown so large that floats round it, in products, e.g. of a hash, and in
    what the step leaves behind, e.g. codes of lineages. NumPy then has to go on."""
    constants, bounds, whole = recorder.constants, recorder.bounds, recorder.whole
    large = [value for name, (value, *_), _, _ in recorder.instructions if name in ("mul", "pow") and value in whole]
    large += [value for value in outputs if value in whole]
    limits = {value: max(map(abs, bounds.get(value, (exact,)))) for value in dict.fromkeys(large) if value not in constants}
    return [recorder.do("le", recorder.constant(exact), recorder.do("abs", value)) for value, limit in limits.items() if limit >= exact]


def _operands(needed, made_by, goals):
    for value in needed:
        yield from made_by[value][2]
    for _, _, value, _ in goals:
        yield value


class _Writer:
    """Writes the code of a stage and hands out the registers."""

    def __init__(self, constants, streams):
        self.constants = constants  # value -> register
        self.streams = streams  # value -> number of its draw, for those with a stream of random numbers of their own
        self.registers = len(constants)

    def write(self, goals, stage, recorder, stage_of, places, place, sums):
        made_by, domain = recorder.made_by, recorder.domain
        steps, seen = [], set()  # instructions in an order in which operands come first

        def visit(value):
            waiting = [(value, False)]
            while waiting:
                value, ready = waiting.pop()
                if value in self.constants or value in seen and not ready:
                    continue
                name, results, operands, extra = made_by[value]
                elsewhere = name in LATTICE or name not in _READS and domain[value] is not None and stage_of[value] < stage
                if elsewhere:
                    seen.add(value)
                    steps.append(("global", (value,), (), places[value]))
                elif name == "table":
                    seen.add(value)
                    steps.append((name, results, (), extra))
                elif name in ELSEWHERE:
                    seen.add(value)
                    own = made_by[operands[0]]
                    source = place(own[3]) if own[0] == "global" else places[operands[0]]
                    if name == "neighbours":
                        own = extra[0], [float(w) for w in extra[1]]
                        if own not in sums:
                            sums.append(own)
                        source = source, sums.index(own)
                    steps.append((name, results, (), source))
                elif ready or not operands:
                    if value not in seen:
                        seen.update(results)
                        if name in DRAWS and value in self.streams:
                            steps.append(("stream", (), (), self.streams[value]))
                        if name == "redraw":
                            steps.extend(_loop(results[0], operands, *extra))
                        else:
                            steps.append((name, results, operands, place(
                                extra if name == "global" else ("trait", extra)) if name in ("global", "trait") else extra))
                else:
                    waiting.append((value, True))
                    waiting += [(operand, False) for operand in reversed(operands)]

        for name, value, extra in goals:
            visit(value)
            steps.append((name, (), (value,), extra))

        last = {}
        for index, (_, _, operands, _) in enumerate(steps):
            for value in operands:
                last[value] = index
        registers, free, code = dict(self.constants), list(range(self.registers - 1, len(self.constants) - 1, -1)), []
        start = 0  # of the last loop
        for index, (name, results, operands, extra) in enumerate(steps):
            for value in results:
                if not free:
                    free.append(self.registers)
                    self.registers += 1
                registers[value] = free.pop()
            named = list(extra) if name == "neighbours" else [extra] if name in _NAMED else []
            read = operands
            if name == "until":
                named, read = [len(code) - start], operands[:5]
            code += [OPS[name], len(results), len(named) + len(read), *(registers[value] for value in results), *named,
                     *(registers[value] for value in read)]
            if name == "repeat":
                start = len(code)
            for value in set(operands):
                if last[value] == index and value not in self.constants:
                    free.append(registers[value])
            free += [registers[value] for value in results if value not in last]
        return np.asarray(code, dtype=np.int32)


_PLACED = tuple(OPS[name] for name in ("global", "store", "trait", *sorted(ELSEWHERE)))
_NAMED = ("cell", "global", "store", "put", "guard", "table", "trait", "gather", "carry", "stream")  # an index among the operands


def _loop(value, operands, body, candidate):
    """The steps that draw a value again and again until it lies between two others."""
    mask, low, high, *inputs = operands
    pending = ("pending", value)
    return [("repeat", (value, pending), (mask,), None), *body,
            ("until", (), (value, pending, candidate, low, high, *inputs), None)]
