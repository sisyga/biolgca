"""Turns what a :class:`~lgca.fast.record.Recorder` noted into a program for the machine (``rust/src/machine.rs``).

The machine goes through the lattice in blocks of nodes. Values of neighbours, or of the whole lattice, need a pass
over all nodes first, so the operations are sorted into *stages*: everything that can be computed before the first
such pass, then between the first and the second, and so on. Values that a later stage needs are kept in arrays with
one value per node ("globals"); all others live in registers, one per value that is needed at the same time.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .record import LATTICE, OPS

__all__ = ["Program", "assemble"]

_READS = ("cell", "global", "step")  # cheap to read again in every stage
_PASSES = {"neighbours": 0, "lattice_sum": 1, "lattice_max": 2, "lattice_min": 3}


@dataclass
class Program:
    """A program in the form that ``lgca_core.Core.add_program`` takes, apart from the globals, which are named.

    ``globals`` lists the names of the globals that the code refers to by their place in the list: ``("field", name,
    component)``, ``("data", index)`` and working space, ``("work", k)`` with a value per node or ``("one", k)``.
    """

    stages: list = field(default_factory=list)
    constants: list = field(default_factory=list)
    registers: int = 0
    commits: list = field(default_factory=list)
    globals: list = field(default_factory=list)
    code: list = field(default_factory=list)


def assemble(recorder, cells, fields) -> Program:
    """The program that computes the values ``cells`` (one per channel) and ``fields`` (key of a global -> value)."""
    made_by, constants = recorder.made_by, recorder.constants

    # which stage computes a value
    stage_of = {}
    for name, results, operands, _ in recorder.instructions:
        stage = max((stage_of.get(value, 0) for value in operands), default=0)
        stage += name in LATTICE
        for value in results:
            stage_of[value] = 0 if name in _READS else stage

    program = Program()
    sinks = []  # (stage, name, operand, extra)
    for violated, number in recorder.guards:
        sinks += [(stage_of.get(value, 0), "guard", value, number) for value in violated]
    last = max([stage for stage, *_ in sinks] + [stage_of.get(value, 0) for value in [*cells, *fields.values()]] + [0])
    ends = [(last, "put", value, channel) for channel, value in enumerate(cells)]
    ends += [(last, "store", value, key) for key, value in fields.items()]

    # what is needed at all, from the end to the start
    needed, waiting = set(), [value for _, _, value, _ in sinks + ends]
    while waiting:
        value = waiting.pop()
        if value in needed or value in constants:
            continue
        needed.add(value)
        waiting += made_by[value][2]

    # values that cross from one stage to a later one, or that a pass over the lattice reads, go to globals
    crossing, passes = {}, {}  # value -> last stage that reads it; stage -> instructions between the stages
    for value in sorted(needed):
        name, results, operands, _ = made_by[value]
        if value != next((r for r in results if r in needed), None):
            continue
        if name in LATTICE:
            passes.setdefault(stage_of[value], []).append(made_by[value])
        for operand in operands:
            _cross(crossing, stage_of, made_by, constants, operand, stage_of[value], name in LATTICE)
    for stage, _, value, _ in sinks + ends:
        _cross(crossing, stage_of, made_by, constants, value, stage, False)

    places = {}  # value -> place of its global

    def place(key):
        if key not in program.globals:
            program.globals.append(key)
        return program.globals.index(key)

    free, used = {"work": [], "one": []}, {"work": 0, "one": 0}

    def work(kind):
        if free[kind]:
            return free[kind].pop()
        used[kind] += 1
        return place((kind, used[kind] - 1))

    order = {value: index for index, value in enumerate(sorted({v for v in _operands(needed, made_by, sinks + ends)
                                                                if v in constants}))}
    program.constants = [constants[value] for value in order]
    writers = _Writer(order)
    released = {}  # stage -> globals that are free after it
    for stage in range(last + 1):
        before = []
        for name, results, operands, extra in passes.get(stage, ()):
            value, result = operands[0], results[0]
            source = places.get(value)
            if source is None:  # a field, read as it is
                source = place(made_by[value][3])
            places[result] = work("work" if name == "neighbours" else "one")
            released.setdefault(crossing.get(result, stage), []).append(
                ("work" if name == "neighbours" else "one", places[result]))
            table, weights = extra if name == "neighbours" else (0, ())
            before.append((_PASSES[name], table, source, places[result], [float(w) for w in weights]))
        for kind, own in released.pop(stage - 1, ()):  # read by the passes above for the last time
            free[kind].append(own)
        goals = [("guard", value, number) for at, _, value, number in sinks if at == stage]
        for value in sorted(crossing):
            name = made_by[value][0]
            if stage_of[value] == stage and name not in LATTICE and crossing[value] > stage:
                places[value] = work("work")
                released.setdefault(crossing[value], []).append(("work", places[value]))
                goals.append(("store", value, places[value]))
        if stage == last:
            for _, name, value, target in ends:
                if name == "store":
                    own = work("work")
                    program.commits.append((own, place(target)))
                    goals.append(("store", value, own))
                else:
                    goals.append(("put", value, target))
        code = writers.write(goals, stage, stage_of, made_by, places, place)
        program.stages.append((before, code))
    program.registers = writers.registers
    program.code = [code.tobytes() for _, code in program.stages]
    return program


def _operands(needed, made_by, goals):
    for value in needed:
        yield from made_by[value][2]
    for _, _, value, _ in goals:
        yield value


def _cross(crossing, stage_of, made_by, constants, value, stage, is_pass):
    if value in constants:
        return
    name = made_by[value][0]
    if name == "global" or name in _READS and not is_pass:
        return
    if name in LATTICE or stage_of[value] < stage or is_pass:
        # what a pass reads must be there one stage earlier
        crossing[value] = max(crossing.get(value, 0), stage)


class _Writer:
    """Writes the code of a stage and hands out the registers."""

    def __init__(self, constants):
        self.constants = constants  # value -> register
        self.registers = len(constants)

    def write(self, goals, stage, stage_of, made_by, places, place):
        steps, seen = [], set()  # instructions in an order in which operands come first

        def visit(value):
            waiting = [(value, False)]
            while waiting:
                value, ready = waiting.pop()
                if value in self.constants or value in seen and not ready:
                    continue
                name, results, operands, extra = made_by[value]
                elsewhere = name in LATTICE or name not in _READS and stage_of[value] < stage
                if elsewhere:
                    seen.add(value)
                    steps.append(("global", (value,), (), places[value]))
                elif ready or not operands:
                    if value not in seen:
                        seen.update(results)
                        steps.append((name, results, operands, place(extra) if name == "global" else extra))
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
        for index, (name, results, operands, extra) in enumerate(steps):
            for value in results:
                if not free:
                    free.append(self.registers)
                    self.registers += 1
                registers[value] = free.pop()
            named = [extra] if name in ("cell", "global", "store", "put", "guard") else []
            code += [OPS[name], len(results), len(named) + len(operands), *(registers[value] for value in results), *named,
                     *(registers[value] for value in operands)]
            for value in set(operands):
                if last[value] == index and value not in self.constants:
                    free.append(registers[value])
            free += [registers[value] for value in results if value not in last]
        return np.asarray(code, dtype=np.int32)
