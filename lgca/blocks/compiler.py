"""From a program of blocks to the Python source of a rule, the same source that runs and that is shown.

The source consists of operations of :class:`~lgca.lattice_state.LatticeState` and of
:mod:`lgca.blocks.operations`, as in a rule written by hand. It is put together from checked blocks only
(:mod:`lgca.blocks.check`): names match a pattern and are no keywords, strings are written with ``repr``,
numbers are finite, and titles occur only in the docstring, without quotes and backslashes. It runs in a
namespace of its own that holds nothing but NumPy and the operations.
"""

from __future__ import annotations

import functools
import json
import math
import re
import textwrap
from collections.abc import Mapping
from dataclasses import replace
from typing import NamedTuple

import numpy as np

from .catalogue import LABELLED
from .check import (
    CELL,
    CHANNEL,
    NODE,
    ONE,
    RESERVED,
    SPECIES,
    Analysis,
    Block,
    ProgramError,
    _leaves,
    _oversized,
    analyse,
)
from .words import describe

__all__ = ["CompiledProgram", "compile_program", "to_python"]

# precedence of Python's operators, as far as the compiler uses them
_CHOICE, _EITHER, _BOTH, _NOT, _COMPARE, _OR, _AND, _ADD, _MULTIPLY, _UNARY, _POWER, _ATOM = range(12)
_LONG = 64  # longer expressions are split over several lines


class Code(NamedTuple):
    """An expression: its text, the level of its value and the precedence of its outermost operator."""

    text: str
    level: int = ONE
    precedence: int = _ATOM

    def inside(self, precedence: int) -> str:
        """The text as an operand of an operator, in parentheses if it binds less than that."""
        return self.text if self.precedence >= precedence else f"({self.text})"


class _Mask(NamedTuple):
    """The condition of an 'if' around a statement, kept in a variable of the rule."""

    name: str
    level: int
    negated: bool = False
    labels: bool = False  # the variable holds the labels of the cells instead of a mask


class CompiledProgram:
    """A program as a function of the lattice state; made by :func:`compile_program`.

    Attributes
    ----------
    source : str
        A Python module that defines and registers the rule.
    function : callable
        The rule, ``function(state, **values)``: the function of ``source``, not registered.
    analysis : Analysis
        Kind, model families and the fields and traits that the program reads and writes.
    """

    def __init__(self, arguments, analysis: Analysis, source: str, function_source: str, name: str, paths):
        self._arguments = arguments
        self.analysis, self.source, self.name = analysis, source, name
        self._paths = paths  # line of function_source -> path of the block
        self._filename = f"<blocks: {name}>"
        namespace = {"__name__": "lgca.blocks.program", "__builtins__": {"bool": bool, "float": float, "int": int, "len": len},
                     **_namespace()}
        exec(compile(function_source, self._filename, "exec"), namespace)  # noqa: S102 - see the module's docstring
        self.function = namespace[name]

    def __deepcopy__(self, memo):
        return self  # code, like a rule: the copies of an operator share it

    def __reduce__(self):
        return compile_program, self._arguments

    def path_of(self, error: BaseException) -> list | None:
        """The path of the statement of the program in which ``error`` was raised."""
        path, tb = None, error.__traceback__
        while tb is not None:
            if tb.tb_frame.f_code.co_filename == self._filename:
                path = self._paths.get(tb.tb_lineno)
            tb = tb.tb_next
        return None if path is None else list(path)


def to_python(program, values=None, *, title: str = "", kind: str = "rule", context=None) -> str:
    """The Python source of the rule that a program stands for: the source that runs.

    Parameters
    ----------
    program : list
        The statements, see :func:`lgca.blocks.catalogue`.
    values : mapping, optional
        The parameters of the rule and their default values.
    title : str
        Name of the rule; the function is named after it.
    kind : {"rule", "cue"}
        ``"cue"`` for a term of a :class:`~lgca.pipeline.ReorientationSpec`.
    context : mapping, optional
        The model (:func:`~lgca.blocks.model_context`), to check the program against it.

    Raises
    ------
    ProgramError
        If the program has errors; ``exc.issues`` lists them.

    Examples
    --------
    >>> from lgca.blocks import to_python
    >>> print(to_python([{"block": "die", "p": {"block": "parameter", "name": "r_d"}}], {"r_d": 0.1},
    ...                 title="Constant death"), end="")
    import numpy as np
    <BLANKLINE>
    from lgca import interaction
    <BLANKLINE>
    <BLANKLINE>
    @interaction(kind="birth_death", families=("classical", "nove", "ib", "nove_ib"))
    def constant_death(state, r_d=0.1):
        \"\"\"Constant death: every cell dies with probability r_d.\"\"\"
        state.remove_cells(np.clip(r_d, 0, 1))
    """
    return compile_program(program, values, title, kind, context).source


def compile_program(program, values=None, title: str = "", kind: str = "rule", context=None) -> CompiledProgram:
    """Compile a program (see :func:`to_python`), once for the same program, values, title and model."""
    if _oversized(program) or _oversized(values):  # `json` would follow it until the stack ends (early in a browser)
        return _compile(program, values, str(title), kind, context)
    try:
        key = json.dumps([program, values, str(title), kind, context], default=_plain, sort_keys=False)
    except (TypeError, ValueError, RecursionError):  # malformed: the analysis says how
        return _compile(program, values, str(title), kind, context)
    return _compiled(key)


@functools.lru_cache(maxsize=512)
def _compiled(key):
    return _compile(*json.loads(key))


def _plain(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return dict(value)
    raise TypeError(f"{type(value).__name__} is not data of a program")


def _compile(program, values, title, kind, context):
    analysis = analyse(program, kind, values, context)
    if analysis.errors:
        first = analysis.errors[0]
        raise ProgramError(first["message"], analysis.issues)
    values = dict(values or {})
    text = describe(program, values=values, context=context, kind=kind)
    writer = _Writer(analysis, values, title, text)
    return CompiledProgram((program, values, title, kind, context), analysis, *writer.module())


@functools.lru_cache(maxsize=1)
def _namespace():
    from ..builtin_rules import tanh_switch
    from ..rules import CellWeights
    from . import operations

    return {"np": np, "tanh_switch": tanh_switch, "CellWeights": CellWeights,
            **{name: getattr(operations, name) for name in operations.__all__}}


def _text(value) -> str:
    """User text for a docstring or comment: printable, without quotes and backslashes, on one line."""
    text = "".join(character if character.isprintable() else " " for character in str(value))
    return " ".join(text.replace("\\", "/").replace('"', "'").split())


def function_name(title: str) -> str:
    """A name for the function of a rule, made from its title; never that of a rule of the library."""
    import keyword

    from ..pipeline import _REORIENTATION_TERMS, _TERM_ALIASES
    from ..plugins import default_registry

    words = re.sub(r"[^a-z0-9]+", "_", str(title).lower().encode("ascii", "ignore").decode()).strip("_")[:40].strip("_")
    name = words or "my_rule"
    if not name[0].isalpha():
        name = f"rule_{name}"
    registered = default_registry._plugins.get(default_registry._aliases.get(name, name))
    term = _REORIENTATION_TERMS.get(_TERM_ALIASES.get(name, name))
    modules = (getattr(registered[1], "__module__", None) if registered else None, term.module if term else None)
    if (any(str(module).startswith("lgca") for module in modules if module) or keyword.iskeyword(name)
            or keyword.issoftkeyword(name) or name in _namespace() or name in RESERVED):
        name = f"my_{name}"
    return name


class _Writer:
    """Writes the function of one program, statement by statement."""

    def __init__(self, analysis, values, title, text):
        self.analysis, self.values, self.title, self.text = analysis, values, title, text
        self.labelled = analysis.families == LABELLED  # the statements act on the cells one by one
        self.lines: list[tuple[str, tuple]] = []  # line, path of its statement
        self.header: list[str] = []  # definitions at the top of the function
        self.indent = 1
        self.path: tuple = ("program",)
        self.masks: list[_Mask] = []
        self.outside: list[_Mask] = []  # those around the 'choose direction' whose cues are written
        self.known: dict[str, Code] = {}  # expressions that are in a variable now
        self.names: dict[str, str] = {}  # expression -> the variable it had before
        self.statics: dict[str, str] = {}
        self.noted: set[str] = set()  # comments that are written already
        self.cellwise = False  # whether the current statement needs one value per cell
        self.subset = ""  # the cells it is about: all, or the positions in this variable
        self.name = function_name(title)
        variables = {statement.args["name"] for statement in _leaves(analysis.statements)
                     if statement.type == "remember"} | {
            inner.args["name"] for statement in _leaves(analysis.statements) if statement.type == "choose_direction"
            for inner in _leaves(statement.args["cues"]) if inner.type == "remember"}
        self.taken = {*values, *variables, self.name, *_namespace(), *RESERVED}

    # -------------------------------------------------------------- the module

    def module(self):
        analysis = self.analysis
        cue = analysis.kind == "cue"
        for name in self.first_inside_if():
            self.header.append(f"{name} = np.zeros(state.dims)")
        if cue:
            self.cues(analysis.statements, None)
        else:
            self.statements(analysis.statements)
        body = [(f"    {line}", ("program",)) for line in self.header] + self.lines
        used = "\n".join(line for line, _ in body if not line.lstrip().startswith("#"))
        if re.search(r"\bcells\b", used):
            body.insert(0, ("    cells = state.cells", ("program",)))
        if not body:
            body = [("    return 0.0" if cue else "    pass", ("program",))]
        signature = textwrap.wrap(
            f"def {self.name}({', '.join(['state', *(f'{name}={_literal(value)}' for name, value in self.values.items())])}):",
            width=110, subsequent_indent=" " * (len(self.name) + 5), break_long_words=False, break_on_hyphens=False)
        title = _text(self.title)
        summary = _text(self.text)
        if title:
            summary = f"{title}: {summary[:1].lower()}{summary[1:]}" if summary else f"{title}."
        docstring = textwrap.wrap(f'"""{summary or "Does nothing yet."}', width=106, break_long_words=False,
                                  break_on_hyphens=False)
        docstring = docstring + ['"""'] if len(docstring) > 1 else [f'{docstring[0]}"""']
        head = [*signature, *(f"    {line}" for line in docstring)]
        function_source = "\n".join([*head, *(line for line, _ in body)]) + "\n"
        paths = {len(head) + index: path for index, (_, path) in enumerate(body, start=1)}
        code = "\n".join(line for line, _ in body if not line.lstrip().startswith("#"))
        decorator = ('@reorientation_term(coupling="channels")' if cue else
                     f'@interaction(kind="{analysis.kind}", families={_strings(analysis.families)})')
        imports = ["import numpy as np", ""] if re.search(r"\bnp\.", code) else []
        imports.append(f"from lgca import {'reorientation_term' if cue else 'interaction'}")
        helpers = sorted(name for name in _namespace() if re.search(rf"\b{name}\(", code) and name not in (
            "np", "tanh_switch", "CellWeights"))
        if helpers:
            imports += textwrap.wrap(f"from lgca.blocks import {', '.join(helpers)}", width=110,
                                     break_long_words=False) if len(helpers) < 6 else [
                "from lgca.blocks import (", *(f"    {name}," for name in helpers), ")"]
        if "tanh_switch(" in code:
            imports.append("from lgca.builtin_rules import tanh_switch")
        if "CellWeights(" in code:
            imports.append("from lgca.rules import CellWeights")
        source = "\n".join([*imports, "", "", decorator, function_source])
        return source, function_source, self.name, paths

    def first_inside_if(self):
        """Remembered values that are first set inside an 'if': they start as 0."""
        seen, found = set(), []

        def walk(statements, inside):
            for statement in statements:
                if statement.type == "if":
                    walk(statement.args["then"] + statement.args["otherwise"], True)
                elif statement.type == "choose_direction":
                    walk(statement.args["cues"], inside)
                elif statement.type == "remember" and statement.args["name"] not in seen:
                    seen.add(statement.args["name"])
                    if inside:
                        found.append(statement.args["name"])

        walk(self.analysis.statements, False)
        return found

    def emit(self, text):
        self.lines.append(("    " * self.indent + text, self.path))

    def note(self, text):
        """A comment before the next line, for steps whose reason the code does not show; every comment once."""
        if text not in self.noted:
            self.noted.add(text)
            self.emit(f"# {text}")

    def fresh(self, hint):
        """A variable name that nothing else has."""
        name, number = hint, 2
        while name in self.taken:
            name, number = f"{hint}_{number}", number + 1
        self.taken.add(name)
        return name

    def variable(self, code, hint):
        """``code`` as a variable, set on a line before the statement; the same expression is set once."""
        if re.fullmatch(r"\w+", code.text):
            return code
        random = ".rng." in code.text or "chance(" in code.text
        if not random and code.text in self.known:
            return self.known[code.text]
        name = self.names.get(code.text) if not random else None
        if name is None:
            name = self.fresh(hint)
        result = Code(name, code.level)
        self.emit(f"{name} = {code.text}")
        if not random:
            self.known[code.text], self.names[code.text] = result, name
        return result

    def static(self, text, hint, lines):
        """A variable that is set once, at the top of the function."""
        if text not in self.statics:
            self.statics[text] = self.fresh(hint)
            self.header += [line.replace("NAME", self.statics[text]) for line in lines]
        return self.statics[text]

    # -------------------------------------------------------------- statements

    def statements(self, statements):
        for block in statements:
            self.path = block.path
            if block.type == "if":
                self.condition(block, self.statements)
                continue
            self.cellwise = self.labelled
            getattr(self, f"write_{block.type}")(block)
            self.known.clear()  # the statement may have changed what the expressions read

    def condition(self, block, write):
        then, otherwise = block.args["then"], block.args["otherwise"]
        if not then and not otherwise:
            return
        self.cellwise = self.labelled and block.level > NODE
        condition = self.value(block.args["condition"])
        if condition.level == ONE:
            if not then:
                condition, then, otherwise = _negated(condition), otherwise, []
            self.emit(f"if {condition.text}:")
            self.branch(then, write)
            if otherwise:
                self.path = block.path
                self.emit("else:")
                self.branch(otherwise, write)
            return
        if self.cellwise and condition.level == NODE:
            condition = self.lift(condition, CELL)
        labels = block.tracked and self.labelled
        if labels:
            self.note("the condition holds for these cells, found again by their labels after others died or were born")
        name = condition.text if not labels and condition.text in self.statics.values() else self.fresh("chosen" if condition.level > NODE else "here")
        if name != condition.text:
            self.emit(f"{name} = cells.label[{condition.text}]" if labels else f"{name} = {condition.text}")
        for statements, negated in ((then, False), (otherwise, True)):
            if statements:
                self.masks.append(_Mask(name, condition.level, negated, labels))
                write(statements)
                self.masks.pop()

    def branch(self, statements, write):
        known, lines = dict(self.known), len(self.lines)
        self.indent += 1
        write(statements)
        if len(self.lines) == lines:  # nothing but an empty 'if'
            self.emit("pass")
        self.indent -= 1
        self.known = {} if known != self.known else known  # changed inside, or set only there

    def mask_codes(self, masks=None):
        """The conditions around the current statement, as masks over nodes, species, channels or cells."""
        codes = []
        for mask in self.masks if masks is None else masks:
            sign = "~" if mask.negated else ""
            if mask.labels:
                code = Code(f"{sign}np.isin(cells.label, {mask.name})", CELL, _UNARY if sign else _ATOM)
            else:
                code = Code(f"{sign}{mask.name}", mask.level, _UNARY if sign else _ATOM)
            codes.append(code)
        return codes

    # who takes part

    def chosen_cells(self, block):
        """In models without identities: the mask of the species and channels of a statement, or None."""
        species, channels = block.args.get("species"), block.args.get("channels", "all")
        if channels == "all":
            return None if species is None else self.species_mask(species)
        return self.channel_mask(channels, species)

    def species_mask(self, species):
        text = f"np.arange(state.n_species) == {species}"
        return Code(self.static(text, f"species_{species}", [f"NAME = {text}"]), SPECIES)

    def channel_mask(self, channels, species=None):
        where = "state.velocitychannels:" if channels == "rest" else ":state.velocitychannels"
        hint = "resting" if channels == "rest" else "moving"
        index = where if species is None else f"{species}, {where}"
        note = "# the last axis of state.counts are the channels: the velocity channels, then the rest channels"
        lines = [] if note in self.noted else [note]
        self.noted.add(note)
        return Code(self.static(index, hint if species is None else f"{hint}_{species}", [
            *lines, "NAME = np.zeros(state.counts.shape, dtype=bool)", f"NAME[..., {index}] = True"]), CHANNEL)

    def probability(self, block, species=True, name="p"):
        """The probability of every cell to take part, one value per node, species or channel."""
        masks = [*self.mask_codes(), *([self.chosen_cells(block)] if species else [])]
        return self.where_it_holds(block.args[name], self.limited(self.value(block.args[name])), masks)

    def where_it_holds(self, value, code, masks, hint="p"):
        """``code`` where the conditions hold and 0 elsewhere: a product, unless the value may be undefined there.

        A condition like 'if oxygen > 0' has to keep the logarithm of 0 out of the calculation.
        """
        masks = [mask for mask in masks if mask is not None]
        if not masks or code.level == ONE or not _may_be_undefined(value):
            return self.product([code, *masks], hint)
        level = max(part.level for part in (code, *masks))
        code = self.lift(self.short(code, hint, 40), level)
        return Code(f"np.where({self.conjunction([self.lift(mask, level) for mask in masks]).text}, {code.text}, 0)",
                    level)

    def limited(self, code):
        """A probability, limited to 0..1 unless it is a number in this range."""
        number = _constant(code)
        if number is not None:
            return Code(_literal(min(max(number, 0), 1)))
        code = self.short(code, "p", 50)
        return Code(f"np.clip({code.text}, 0, 1)", code.level)

    def product(self, factors, hint="p"):
        factors = sorted((factor for factor in factors if factor is not None and factor.text != "1"),
                         key=lambda factor: factor.level)
        if not factors:
            return Code("1")
        result = factors[0]
        for factor in factors[1:]:
            result = self.binary("*", result, factor, hint)
        return result

    def which(self, block, taking_part=True, name="p"):
        """In identity-based models: the mask of the cells to which a statement happens."""
        terms = []
        if block.args.get("channels", "all") != "all":
            terms.append(Code(f"cells.in_channels({_string(block.args['channels'])})", CELL))
        masks = [self.lift(code, CELL) for code in self.mask_codes()]
        terms += masks
        if taking_part:
            p = self.chance_of(block, name)
            if masks and p.level != ONE and _may_be_undefined(block.args[name]):
                p = self.where_it_holds(block.args[name], self.lift(p, CELL), masks)
            if p.text != "1":
                terms.append(Code(f"chance(state, {self.lift(p, CELL).text})", CELL))
        if not terms:
            return None
        text = " & ".join(term.inside(_UNARY) for term in terms)
        return Code(text, CELL, _AND if len(terms) > 1 else terms[0].precedence)

    def chance_of(self, block, name="p"):
        """The probability of a statement for ``chance`` and ``rest_or_move``, which limit it themselves."""
        p = self.value(block.args[name])
        return self.limited(p) if _constant(p) is not None else self.short(p, "p", 45)

    def every(self, which, hint):
        return self.variable(which or Code("np.ones(len(cells), dtype=bool)", CELL), hint)

    # cells

    def write_die(self, block):
        if self.cellwise:
            self.emit(f"cells.kill({self.every(self.which(block), 'dying').text})")
        else:
            self.emit(f"state.remove_cells({self.probability(block).text})")

    def write_divide(self, block):
        channels = _set_argument(block.args["into"])
        if self.cellwise:
            self.daughters(block, channels, needed=False)
        else:
            self.emit(f"state.divide_cells({self.probability(block).text}{channels})")

    def write_divide_or_die(self, block):
        channels = _set_argument(block.args["into"])
        if self.cellwise:
            dying = self.every(self.which(block, name="p_die"), "dying")
            self.daughters(block, channels, needed=False, name="p_divide")
            self.emit(f"cells.kill(np.flatnonzero({dying.text}))")  # a mask would lack the daughters
        else:
            p_divide = self.probability(block, name="p_divide")
            p_die = self.short(self.probability(block, name="p_die"), "p_die", 40)
            self.emit(f"divide_and_die(state, {self.short(p_divide, 'p_divide', 40).text}, {p_die.text}{channels})")

    def daughters(self, block, channels, needed, name="p", mothers=None):
        """Division of single cells; the variable of the daughters' positions if something needs it."""
        dividing = self.every(self.which(block, name=name), "dividing").text
        call = f"divide_in_pairs(state, {dividing}{channels})" if mothers else f"cells.divide({dividing}{channels})"
        groups = [mask for mask in self.masks if mask.labels and not mask.negated]
        if not needed and not groups:
            self.emit(call)
            return None
        name = self.fresh("daughters")
        self.emit(f"{name}, {mothers} = {call}" if mothers else f"{name} = {call}")
        for mask in groups:  # a daughter belongs to the cells that its mother belongs to
            self.emit(f"{mask.name} = np.append({mask.name}, cells.label[{name}])")
        return name

    def write_divide_mutate(self, block):
        changes = block.args["changes"]
        mothers = self.fresh("mothers") if _shares(changes) else None
        daughters = self.daughters(block, _set_argument(block.args["into"]), needed=bool(changes), mothers=mothers)
        self.known.clear()
        self.change_daughters(changes, daughters, mothers)
        self.subset = ""

    def change_daughters(self, changes, daughters, mothers):
        """What happens to new cells; ``daughters`` and ``mothers`` are the variables with their positions."""
        for change in changes:
            self.path, self.subset = change.path, daughters
            if change.type == "daughter_event":
                if change.args["changes"]:
                    self.change_daughters(change.args["changes"], *self.some_of(change, daughters, mothers))
                continue
            if change.type == "daughter_share":
                trait, share = _string(change.args["trait"]), self.limited(self.value(change.args["share"]))
                given = self.variable(self.binary("*", self.lift(share, CELL), Code(f"cells[{trait}][{mothers}]", CELL)),
                                      "given")
                self.emit(f"cells.set_trait({daughters}, {trait}, {given.text})")
                self.emit(f"cells.set_trait({mothers}, {trait}, cells[{trait}][{mothers}] - {given.text})")
                self.known.clear()
                continue
            changing, _ = self.some_of(change, daughters, None)
            self.subset = changing
            if change.type == "daughter_clone":
                self.emit(f"cells.found_families({changing})")
            else:
                new = self.new_trait(change)
                self.emit(f"cells.set_trait({changing}, {_string(change.args['trait'])}, {new.text})")
            self.known.clear()

    def some_of(self, change, daughters, mothers):
        """The daughters to which a change with a probability happens, and their mothers if they are needed."""
        p = self.chance_of(change)
        if p.text == "1":
            return daughters, mothers
        chosen, mutants = f"chance(state, {self.lift(p, CELL).text}, len({daughters}))", self.fresh("mutants")
        if mothers and _shares(change.args["changes"]):
            mutated, some = self.fresh("mutated"), self.fresh("mothers")
            self.emit(f"{mutated} = {chosen}")
            chosen = mutated
            self.emit(f"{some} = {mothers}[{mutated}]")
            mothers = some
        self.emit(f"{mutants} = {daughters}[{chosen}]")
        self.known.clear()
        return mutants, mothers

    def new_trait(self, block):
        """The value that a statement gives to a trait."""
        args = block.args
        if "value" in args:
            return self.short(self.value(args["value"]), "new", lift=CELL)
        new = self.binary("+", Code(f"cells[{_string(args['trait'])}]{self.of_subset()}", CELL), self.value(args["by"]))
        return self.bounded(new, args["low"], args["high"])

    def bounded(self, code, low, high):
        low, high = (None if limit is None else self.lift(self.value(limit), code.level) for limit in (low, high))
        if low is None and high is None:
            return code
        code, low, high = (limit and self.short(limit, hint, 30 if hint != "new" else 50)
                           for limit, hint in ((code, "new"), (low, "low"), (high, "high")))
        if high is None:
            return Code(f"np.maximum({code.text}, {low.text})", code.level)
        if low is None:
            return Code(f"np.minimum({code.text}, {high.text})", code.level)
        return Code(f"np.clip({code.text}, {low.text}, {high.text})", code.level)

    def write_set_trait(self, block):
        which = self.every(self.which(block), "changing")
        new = self.new_trait(block)
        values = new.text if new.level == ONE else f"{self.variable(self.lift(new, CELL), 'new').text}[{which.text}]"
        self.emit(f"cells.set_trait({which.text}, {_string(block.args['trait'])}, {values})")

    write_change_trait = write_set_trait

    def write_divide_other(self, block):
        p = self.lift(self.probability(block), CHANNEL)
        dividing = self.variable(Code(f"state.rng.binomial(state.counts, {p.text})", CHANNEL), "dividing")
        self.new_cells("daughters", block.args["daughter"], f"{dividing.text}.sum(axis=(-2, -1))", block)

    def new_cells(self, hint, species, number, block):
        name = self.fresh(hint)
        self.emit(f"{name} = np.zeros(state.dims + (state.n_species,), dtype=int)")
        self.emit(f"{name}[..., {species}] = {number}")
        self.emit(f"state.add_cells({name}{_set_argument(block.args['into'])})")

    def write_add_cells(self, block):
        n = self.where_it_holds(block.args["n"], self.value(block.args["n"]), self.mask_codes(), "n")
        number = _constant(n)
        if number is None or number < 0:
            n = self.short(n, "n", 50)
            n = Code(f"np.maximum({n.text}, 0)", n.level)
        if block.args["how"] == "mean":
            text = f"state.rng.poisson({n.text}, state.dims)"
        else:
            text = n.text if isinstance(number, int) and number >= 0 else f"np.rint({n.text}).astype(int)"
        self.new_cells("arriving", block.args["species"], text, block)

    def write_become(self, block):
        species, to = block.args["species"], block.args["to"]
        channels = f", channels={_string(block.args['into'])}" if block.args["into"] != "same" else ""
        p = self.probability(block, species=False)
        if p.level == CHANNEL or block.args["channels"] != "all":
            p = self.product([p, self.chosen_cells(block)])
            self.emit(f"switch_cells(state, {p.text}, to={to}{channels})")
            return
        if p.level == SPECIES:
            p = self.product([p, self.chosen_cells(block)])
            row = ":"
        else:
            row = ":" if species is None else str(species)
            p = self.lift(p, SPECIES) if species is None and p.level == NODE else p
        rates = self.fresh("rates")
        self.note("rates[..., a, b] is the probability that a cell of species a becomes one of species b")
        self.emit(f"{rates} = np.zeros(state.dims + (state.n_species, state.n_species))")
        self.emit(f"{rates}[..., {row}, {to}] = {p.text}")
        self.emit(f"state.switch_phenotype({rates}{channels})")

    # movement

    def write_move(self, block):
        other = {"rest": "velocity", "velocity": "rest"}.get(block.args["to"])
        if other and block.args["channels"] == "all":  # a cell that rests already must not take a free rest channel
            block = replace(block, args={**block.args, "channels": other})
        to = _string(block.args["to"])
        if self.cellwise:
            self.emit(f"cells.move({self.every(self.which(block), 'changing').text}, {to})")
        else:
            self.emit(f"move_cells(state, {self.probability(block).text}, {to})")

    def write_rest_or_move(self, block):
        if self.cellwise:
            where = self.which(block, taking_part=False)
            p = self.lift(self.chance_of(block), CELL)
            extra = f", where={where.text}" if where else ""
            self.emit(f"rest_or_move(state, {p.text}{extra}, per_cell=True)")
            return
        p = self.limited(self.value(block.args["p"]))
        masks = [*self.mask_codes(), self.chosen_cells(block)]
        where = self.product(masks) if any(mask is not None for mask in masks) else None
        self.emit(f"rest_or_move(state, {p.text}{f', where={where.text}' if where else ''})")

    def write_shuffle(self, block):
        species, channels, where = self.movers(block)
        if where:
            self.emit(f"reorient(state, 0{channels}{species}{where})")
            return
        self.emit(f"state.shuffle_cells({(channels + species).removeprefix(', ')})")

    def movers(self, block):
        """The arguments ``species``, ``channels`` and ``where`` of a reorientation, as text."""
        species, channels = block.args["species"], block.args["channels"]
        masks = self.mask_codes()
        where = f", where={self.conjunction(masks).text}" if masks else ""
        return (f", species={species}" if species is not None and not self.labelled else "",
                f", channels={_string(channels)}" if channels != "all" else "", where)

    def conjunction(self, codes):
        level = max(code.level for code in codes)
        text = " & ".join(self.lift(code, level).inside(_UNARY) for code in codes)
        return Code(text, level, _AND if len(codes) > 1 else codes[0].precedence)

    def write_choose_direction(self, block):
        species, channels, where = self.movers(block)
        cues = block.args["cues"]
        if not cues:
            self.write_shuffle(block)
            return
        masks, self.masks, self.outside = self.masks, [], self.masks
        weights = self.cues(cues, block)
        self.masks, self.outside, self.path = masks, [], block.path
        self.emit(f"reorient(state, {weights}{channels}{species}{where})")

    def cues(self, statements, block):
        """The score of every channel from all cues, in a variable; returned if there is no ``block``."""
        self.cellwise = cellwise = self.labelled and any(
            _varies(statement) for statement in statements)
        weights = self.fresh("weights")
        self.note("the score of every channel: cells prefer channels with a high score")
        shape = "(len(cells), state.K)" if cellwise else "state.dims + (state.K,)"
        self.emit(f"{weights} = np.zeros({shape})")

        def write(statements):
            for statement in statements:
                self.path = statement.path
                self.cellwise = cellwise
                if statement.type == "if":
                    self.condition(statement, write)
                elif statement.type == "remember":
                    self.write_remember(statement)
                    self.known.clear()
                else:
                    self.cue(statement, weights)

        write(statements)
        result = f"CellWeights(cells.label, {weights})" if cellwise else weights
        if block is None:
            self.path = ("program",)
            self.emit(f"return {result}")
        return result

    def cue(self, block, weights):
        args, kind = block.args, block.type
        strength = self.where_it_holds(args["strength"], self.value(args["strength"]), self.mask_codes(), "strength")
        strength = self.short(strength, "strength", 40)
        level = CELL if self.cellwise else NODE
        if strength.level != ONE:
            strength = self.lift(strength, level)
            index = ":, None" if self.cellwise else "..., None"
            strength = Code(f"{strength.inside(_ATOM)}[{index}]", level)
        if kind == "cue_rest":
            self.emit(f"{weights}[..., state.velocitychannels:] += {strength.text}")
            return
        if kind in ("cue_along", "cue_axis"):
            vector = self.short(self.value(args["vector"]), "way", 60)
            scores = (Code(f"{vector.inside(_UNARY)} @ state.c", vector.level, _MULTIPLY) if kind == "cue_along" else
                      Code(f"axis_scores(state, {vector.text})", vector.level))
        elif kind == "cue_neighbours":
            value = self.value(args["value"])
            text = value.text if value.level == NODE else f"np.full(state.dims, {value.text})"
            scores = Code(f"state.neighbor_values({text})", NODE)
        elif kind == "cue_nematic":
            species = "" if args["species"] is None or self.labelled else f", species={args['species']}"
            scores = Code(f"nematic_scores(state{species})", NODE)
        else:
            scores = Code("state.flux @ state.c", NODE, _MULTIPLY)
        scores = self.lift(scores, level)
        if len(strength.text) + len(scores.text) > 56:
            scores = self.variable(scores, "scores")
        text = scores.text if strength.text == "1" else f"{strength.inside(_MULTIPLY)} * {scores.inside(_UNARY)}"
        self.emit(f"{weights}[..., :state.velocitychannels] += {text}")

    # fields and remembered values

    def write_change_field(self, block):
        name = _string(block.args["field"])
        field = self.variable(Code(f"state.field({name})", NODE), self.identifier(block.args["field"]))
        new = self.binary("+", field, self.value(block.args["by"]))
        self.write_field(name, self.bounded(new, block.args["low"], None), field)

    def write_set_field(self, block):
        name = _string(block.args["field"])
        self.write_field(name, self.value(block.args["value"]), Code(f"state.field({name})", NODE))

    def write_field(self, name, new, old):
        masks = self.mask_codes()
        if masks:
            new = Code(f"np.where({self.conjunction(masks).text}, {self.short(new, 'new').text}, {old.text})", NODE)
        elif new.level == ONE:
            new = Code(f"np.full(state.dims, {new.text})", NODE)
        self.emit(f"state.set_field({name}, {new.text})")

    def identifier(self, name):
        """A hint for a variable, from the name of a field."""
        words = re.sub(r"\W+", "_", name.encode("ascii", "ignore").decode()).strip("_")[:24]
        import keyword

        return words if words and words[0].isalpha() and not keyword.iskeyword(words) else "field"

    def write_remember(self, block):
        self.cellwise = False
        name, value = block.args["name"], self.value(block.args["value"])
        masks = self.mask_codes(self.outside + self.masks)
        if masks:
            text = f"np.where({self.conjunction(masks).text}, {value.text}, {name})"
        else:
            text = value.text if value.level == NODE else f"np.full(state.dims, {value.text})"
        self.emit(f"{name} = {text}")

    # -------------------------------------------------------------- values

    def of_subset(self):
        return f"[{self.subset}]" if self.subset else ""

    def lift(self, code, level):
        """``code`` with the shape of a finer level, so that it broadcasts; one number fits everywhere."""
        if code.level in (ONE, level) or code.level > level:
            return code
        if level == CELL:
            if code.level != NODE:
                raise AssertionError(f"{code} has no value per cell")
            return Code(f"{code.inside(_ATOM)}[cells.node]{self.of_subset()}", CELL)
        index = ", None" * (level - code.level)
        return Code(f"{code.inside(_ATOM)}[...{index}]", level)

    def short(self, code, hint, length=_LONG, lift=None):
        """``code``, as a variable if it is long."""
        if lift is not None:
            code = self.lift(code, lift)
        return self.variable(code, hint) if len(code.text) > length else code

    def binary(self, operator, a, b, hint="part"):
        level = max(a.level, b.level)
        if level == ONE and operator in ("&", "|"):  # conditions of Python, not arrays
            word, precedence = ("and", _BOTH) if operator == "&" else ("or", _EITHER)
            return Code(f"{a.inside(precedence)} {word} {b.inside(precedence)}", ONE, precedence)
        if len(a.text) + len(b.text) > _LONG:  # split the longer one off
            if len(a.text) >= len(b.text):
                a = self.variable(a, hint)
            else:
                b = self.variable(b, hint)
        a, b = self.lift(a, level), self.lift(b, level)
        precedence = {"+": _ADD, "-": _ADD, "*": _MULTIPLY, "/": _MULTIPLY, "&": _AND, "|": _OR}.get(operator, _COMPARE)
        left = precedence + (operator in _COMPARISONS)
        right = precedence + (operator in ("-", "/") or operator in _COMPARISONS)
        return Code(f"{a.inside(left)} {operator} {b.inside(right)}", level, precedence)

    def value(self, value) -> Code:
        """The expression of a checked value."""
        if not isinstance(value, Block):
            text = _literal(value)
            return Code(text, ONE, _UNARY if text.startswith("-") else _ATOM)
        code = getattr(self, f"value_{value.type}")(value.args)
        return self.known.get(code.text, code)  # e.g. the field that the statement has read already

    def together(self, *values):
        """The expressions of several values, lifted to the finest level among them, and this level."""
        codes = [value if isinstance(value, Code) else self.value(value) for value in values]
        level = max(code.level for code in codes)
        return [self.lift(code, level) for code in codes], level

    def call(self, function, *values, first=""):
        codes, level = self.together(*values)
        text = ", ".join(code.text for code in codes)
        if len(text) > _LONG:
            codes = [self.short(code, "part", 30) for code in codes]
            text = ", ".join(code.text for code in codes)
        return Code(f"{function}({first}{text})", level)

    # numbers

    def value_parameter(self, args):
        return Code(args["name"])

    def value_variable(self, args):
        return Code(args["name"], NODE)

    def value_arithmetic(self, args):
        a, b = self.value(args["a"]), self.value(args["b"])
        if args["op"] == "/" and not _constant(b) and b.text != "state.capacity":
            return self.call("ratio", a, b)
        return self.binary(args["op"], a, b)

    def value_power(self, args):
        exponent = _constant(self.value(args["b"]))
        counted = isinstance(args["b"], Block) and args["b"].type in ("count", "capacity", "step")
        if (counted or isinstance(exponent, int) and exponent >= 0) and self.fits_integer(args["a"], exponent):
            a, b = self.short(self.value(args["a"]), "base", 40), self.short(self.value(args["b"]), "number", 40)
            level = max(a.level, b.level)
            return Code(f"{self.lift(a, level).inside(_ATOM)} ** {self.lift(b, level).inside(_ATOM)}", level, _POWER)
        (a, b), level = self.together(args["a"], args["b"])
        return Code(f"np.power({a.text}, {b.text}, dtype=float)", level)  # integers have no negative powers

    def fits_integer(self, base, exponent):
        """Whether a power of ``base`` is a decimal number or small: NumPy's integers overflow without a word."""
        size = self.largest(base)
        return size is None or size <= 1 or exponent is not None and size ** min(exponent, 64) < 2 ** 62

    def largest(self, value):
        """A bound for the size of a value that is a whole number in the code; None for decimal numbers."""
        if not isinstance(value, Block):
            return abs(value) if isinstance(value, int) else None
        if value.type == "parameter":
            return self.largest(self.values.get(value.args["name"]))
        if value.type in ("count", "capacity", "step"):
            return 10 ** 6
        if value.type in ("arithmetic", "extremum", "limit", "choose", "power", "function"):
            parts = [self.largest(part) for name, part in value.args.items() if name in ("a", "b", "low", "high")]
            if value.type == "function" and value.args["f"] != "abs" or value.args.get("op") == "/" or None in parts:
                return None
            if value.type == "power":
                return 10 ** 6
            return math.prod(parts) if value.args.get("op") == "*" else sum(parts)
        return None

    def value_function(self, args):
        name = {"exp": "np.exp", "log": "np.log", "sqrt": "np.sqrt", "abs": "np.abs", "round": "np.rint"}[args["f"]]
        return self.call(name, args["a"])

    def value_extremum(self, args):
        return self.call("np.minimum" if args["which"] == "min" else "np.maximum", args["a"], args["b"])

    def value_limit(self, args):
        return self.call("np.clip", args["a"], args["low"], args["high"])

    def value_switch(self, args):
        return self.call("tanh_switch", args["x"], args["steepness"], args["threshold"])

    def value_hill(self, args):
        return self.call("hill", args["x"], args["half"], args["n"])

    def value_ramp(self, args):
        return self.call("ramp", args["x"], args["low"], args["high"])

    def random(self, distribution, args, *names):
        a, b = (self.short(self.value(args[name]), name, 24) for name in names)
        if args["each"] == "node":
            return Code(f"state.rng.{distribution}({a.text}, {b.text}, state.dims)", NODE)
        size = f"len({self.subset or 'cells'})"
        return Code(f"state.rng.{distribution}({self.lift(a, CELL).text}, {self.lift(b, CELL).text}, {size})", CELL)

    def value_random_uniform(self, args):
        return self.random("uniform", args, "low", "high")

    def value_random_normal(self, args):
        return self.random("normal", args, "mean", "sd")

    # conditions

    def value_compare(self, args):
        return self.binary(args["op"], self.value(args["a"]), self.value(args["b"]))

    def value_logic(self, args):
        return self.binary("&" if args["op"] == "and" else "|", self.value(args["a"]), self.value(args["b"]))

    def value_not(self, args):
        return _negated(self.value(args["a"]))

    def value_schedule(self, args):
        step, start, period = Code("state.step"), self.value(args["start"]), self.value(args["period"])
        passed = self.binary("-", step, start)
        level = max(passed.level, period.level)
        phase = Code(f"{self.lift(passed, level).inside(_UNARY)} % {self.lift(period, level).inside(_UNARY)}", level, _MULTIPLY)
        on = self.binary("<", phase, self.value(args["duration"]))
        first = _constant(start)
        return on if first is not None and first <= 1 else self.binary("&", self.binary(">=", step, start), on)

    def value_choose(self, args):
        (condition, a, b), level = self.together(args["condition"], args["a"], args["b"])
        if level == ONE:
            return Code(f"{a.inside(_NOT)} if {condition.inside(_NOT)} else {b.inside(_NOT)}", ONE, _CHOICE)
        return self.call("np.where", condition, self.short(a, "part"), self.short(b, "part"))

    def value_own_species_is(self, args):
        return self.species_mask(args["species"])

    def value_own_state_is(self, args):
        if self.cellwise:
            return Code(f"cells.in_channels({_string(args['state'])}){self.of_subset()}", CELL)
        return self.channel_mask(args["state"])

    # sensing

    def value_count(self, args):
        species, channels = args["species"], args["channels"]
        if species == "own" and self.cellwise:  # models of single cells have one species
            species = None
        part = {"rest": ", state.velocitychannels:", "velocity": ", :state.velocitychannels", "all": ""}[channels]
        level = SPECIES if species == "own" else NODE
        if species is None:
            text = f"state.counts[...{part}].sum(axis=(-2, -1))" if part else "state.density"
        elif species == "own":
            text = f"state.counts[...{part}].sum(axis=-1)" if part else "state.species_density"
        else:
            text = (f"state.counts[..., {species}{part}].sum(axis=-1)" if part else
                    f"state.species_density[..., {species}]")
        here = Code(text, level)
        hint = {"rest": "resting_cells", "velocity": "moving_cells", "all": "around"}[channels]
        return self.with_neighbours(here, args["where"], hint)

    def with_neighbours(self, here, where, hint):
        """A value of the node, summed over the neighbours or both, in a variable if it takes a calculation."""
        if where == "here":
            return self.variable(here, hint) if ".sum(" in here.text else here
        around = f"state.neighbor_sum({here.text})"
        if where == "neighbours":
            return self.variable(Code(around, here.level), hint)
        here = self.variable(here, "own") if len(here.text) > 40 else here
        return self.variable(Code(f"{here.text} + state.neighbor_sum({here.text})", here.level, _ADD), hint)

    def value_crowding(self, args):
        if args["where"] == "here":
            return self.variable(Code("state.density / state.capacity", NODE, _MULTIPLY), "crowding")
        center = ", include_center=True" if args["where"] == "both" else ""
        return self.variable(Code(f"neighbor_mean(state, state.density{center}) / state.capacity", NODE, _MULTIPLY),
                             "crowding_around")

    def value_capacity(self, args):
        return Code("state.capacity")

    def value_alignment(self, args):
        species, where = args["species"], args["where"]
        seen = "state" if species is None or self.labelled else f"state.sensing({species})"
        where = "" if where == "here" else f", {_string(where)}"
        return self.variable(Code(f"polar_order({seen}{where})", NODE), "alignment")

    def value_direction_match(self, args):
        vector = self.short(self.value(args["vector"]), "way", 60)
        match = Code(f"direction_match(state, {vector.text})", CHANNEL)
        if self.cellwise:
            return Code(f"{match.text}[(*cells.node, 0, cells.channel)]{self.of_subset()}", CELL)
        return match

    def value_position(self, args):
        function = "relative_positions" if args["unit"] == "fraction" else "node_positions"
        return Code(f"{function}(state)[..., {'xyz'.index(args['axis'])}]", NODE)

    def value_centre_distance(self, args):
        return Code("centre_distance(state)", NODE)

    def value_step(self, args):
        return Code("state.step")

    def value_field(self, args):
        text = f"state.field({_string(args['field'])})"
        if args["where"] == "here":
            return Code(text, NODE)
        return self.variable(Code(f"neighbor_mean(state, {text})", NODE),
                             f"{self.identifier(args['field'])}_around")

    def value_own_trait(self, args):
        return Code(f"cells[{_string(args['trait'])}]{self.of_subset()}", CELL)

    def value_mean_trait(self, args):
        where = "" if args["where"] == "here" else f", {_string(args['where'])}"
        return Code(f"mean_trait(state, {_string(args['trait'])}{where})", NODE)

    # directions

    def value_flux(self, args):
        species = args["species"]
        flux = "state.flux" if species is None or self.labelled else f"state.sensing({species}).flux"
        around = f"state.neighbor_sum({flux})"
        if args["where"] == "both":
            return Code(f"{flux} + {around}", NODE, _ADD)
        return Code(flux if args["where"] == "here" else around, NODE)

    def value_density_gradient(self, args):
        species = args["species"]
        cells = "state.density" if species is None or self.labelled else f"state.species_density[..., {species}]"
        return Code(f"state.gradient({cells})", NODE)

    def value_gradient(self, args):
        value = args["value"]
        if isinstance(value, Block) and value.type == "field" and value.args["where"] == "here":
            return self.value_field_gradient(value.args)  # by its name, with its values beyond the edge
        code = self.short(self.value(value), "values")
        return Code(f"state.gradient({code.text if code.level == NODE else f'np.full(state.dims, {code.text})'})", NODE)

    def value_field_gradient(self, args):
        return Code(f"state.gradient({_string(args['field'])})", NODE)

    def value_vector_field(self, args):
        return Code(f"state.field({_string(args['field'])})", NODE)

    def value_centre_direction(self, args):
        away = args["way"] == "away"
        return Code("away_from_centre(state)" if away else "-away_from_centre(state)", NODE, _ATOM if away else _UNARY)

    def value_direction(self, args):
        parts = [self.short(self.value(args[axis]), axis, 24) for axis in "xyz"]
        level = max(part.level for part in parts)
        text = ", ".join(self.lift(part, level).text for part in parts)
        if level == ONE:
            return Code(f"np.array([{text}])[:len(state.dims)]")
        return Code(f"np.stack(np.broadcast_arrays({text}), axis=-1)[..., :len(state.dims)]", level)

    def value_own_direction(self, args):
        # the velocity of every channel; rest channels have none
        velocities = self.static("velocities", "velocities", [
            "NAME = np.pad(state.c.T, ((0, state.restchannels), (0, 0)))"])
        return Code(f"{velocities}[cells.channel]{self.of_subset()}", CELL)

    def value_scale(self, args):
        (a, vector), level = self.together(args["a"], args["vector"])
        if a.level != ONE:
            a = self.short(a, "strength", 40)
            a = Code(f"{a.inside(_ATOM)}[{':' if level == CELL else '...'}, None]", level)
        elif _constant(a) == -1:
            return Code(f"-{vector.inside(_UNARY)}", level, _UNARY)
        return Code(f"{a.inside(_MULTIPLY)} * {vector.inside(_UNARY)}", level, _MULTIPLY)

    def value_add_vectors(self, args):
        return self.binary("+", self.value(args["a"]), self.value(args["b"]))

    def value_unit(self, args):
        return self.call("unit_vectors", args["vector"])

    def value_rotate(self, args):
        return self.call("rotate", args["vector"], args["angle"])

    def value_vector_length(self, args):
        vector = self.short(self.value(args["vector"]), "way", 60)
        return Code(f"np.linalg.norm({vector.text}, axis=-1)", vector.level)


_COMPARISONS = (">", ">=", "<", "<=", "==", "!=")


def _shares(changes):
    """Whether daughters share a trait with their mothers, so that the rule has to know who these are."""
    return any(change.type == "daughter_share" or _shares(change.args.get("changes", ())) for change in changes)


def _varies(statement):
    """Whether a cue differs between the cells of a node."""
    if statement.type == "if":
        return statement.level > NODE or any(map(_varies, statement.args["then"] + statement.args["otherwise"]))
    return statement.type != "remember" and statement.level > NODE


def _may_be_undefined(value):
    """Whether a value contains a function that is not a number, or not finite, for some numbers."""
    return isinstance(value, Block) and (
        value.type == "power" or value.type == "function" and value.args["f"] in ("log", "sqrt", "exp")
        or any(map(_may_be_undefined, value.args.values())))


def _negated(code):
    if code.level == ONE:  # a condition of Python: ~True is a number
        return Code(f"not {code.inside(_NOT)}", ONE, _NOT)
    return Code(f"~{code.inside(_UNARY)}", code.level, _UNARY)


def _literal(value) -> str:
    """A number or boolean as Python writes it."""
    if isinstance(value, (bool, np.bool_)):
        return repr(bool(value))
    if isinstance(value, (int, np.integer)):
        return repr(int(value))
    return repr(float(value))


def _constant(code):
    """The number that an expression is, or None."""
    try:
        return json.loads(code.text) if re.fullmatch(r"-?\d[\d.e+-]*", code.text) else None
    except ValueError:
        return None


def _string(text) -> str:
    """A string literal, with double quotes where that is all it takes."""
    return f'"{text}"' if re.fullmatch(r"[\w .-]*", text, re.ASCII) else repr(str(text))


def _strings(values):
    return f"({', '.join(map(_string, values))}{',' if len(values) == 1 else ''})"


def _set_argument(channels):
    """The argument ``channels`` of an operation that adds cells, left out for all free channels."""
    return "" if channels == "all" else f", channels={_string(channels)}"
