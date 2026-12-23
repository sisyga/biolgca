"""Check a program of blocks, and say in plain words what to do about its problems.

:func:`analyse` walks a program once: it fills in defaults, checks every block against its definition and
against the model (:func:`model_context`), and finds out for how many things a value stands (its *level*):
one number for the model, one per node, species or channel, or one per cell. The compiler works on the
result, so what is not checked here is not compiled.
"""

from __future__ import annotations

import difflib
import keyword
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .catalogue import BLOCKS, COUNTED, FAMILIES, LABELLED

__all__ = ["Analysis", "Block", "ProgramError", "analyse", "kind_of", "model_context", "operator_name"]

MAX_DEPTH, MAX_BLOCKS, MAX_NAME = 40, 1000, 40
_WIDTH = {"field": 0, "reorientation": 1, "phenotype_switch": 2, "birth_death": 3}
_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]*\Z")
# what a value has one entry for
ONE, NODE, SPECIES, CHANNEL, CELL = range(5)

# names that the generated code uses
RESERVED = frozenset({
    "state", "np", "cells", "len", "slice", "int", "float", "bool", "interaction", "reorientation_term",
    "CellWeights", "tanh_switch", "lgca", "none", "true", "false", "self", "print"})
_TERM_NAMES = frozenset({"beta", "species", "trait", "sensed_species"})  # set on the term, not by the program

_IDENTITY_ONLY = ("needs cells with an identity, because in this model cells of one type cannot be told apart. "
                  "Switch on 'cells with identity' in the model")


class ProgramError(ValueError):
    """A program of blocks that cannot run; ``issues`` lists what is wrong, as :func:`lgca.blocks.check` does."""

    def __init__(self, message, issues=()):
        super().__init__(message)
        self.issues = list(issues)


@dataclass
class Block:
    """A checked block: its arguments with defaults filled in, and the level of its value or condition."""

    type: str
    args: dict[str, Any]
    path: tuple
    level: int = ONE
    tracked: bool = False  # an 'if' whose cells must be remembered by their labels

    @property
    def definition(self) -> dict[str, Any]:
        return BLOCKS[self.type]


@dataclass
class Analysis:
    """What :func:`analyse` found out about a program."""

    kind: str  # "cue" or the kind of the operator
    statements: list[Block] = field(default_factory=list)
    issues: list[dict[str, Any]] = field(default_factory=list)
    families: tuple[str, ...] = FAMILIES
    fields_read: set[str] = field(default_factory=set)
    fields_written: set[str] = field(default_factory=set)
    traits_written: set[str] = field(default_factory=set)
    parameters: set[str] = field(default_factory=set)

    @property
    def errors(self) -> list[dict[str, Any]]:
        return [issue for issue in self.issues if issue["level"] == "error"]


# ------------------------------------------------------------------ the model

_VECTOR_PATTERNS = {"direction", "radial", "vortex"}
_DIMENSIONS = {"lin": 1, "1d": 1, "cubic": 3, "moore": 3}


def model_context(model, studio=None) -> dict[str, Any]:
    """What a program needs to know about its model, for :func:`lgca.blocks.check`.

    Parameters
    ----------
    model : ModelSpec or mapping
        A model, or the ``model`` section of a model file or of a Studio document.
    studio : mapping, optional
        The ``studio`` section of the document, for the names of the species.

    Returns
    -------
    dict
        ``family``, ``n_species``, ``species`` (names), ``fields`` (name -> ``"scalar"`` or
        ``"vector"``), ``traits`` (names), ``restchannels``, ``dimensions``.
    """
    def part(value, name, default=None):
        found = value.get(name) if isinstance(value, Mapping) else getattr(value, name, None)
        return default if found is None else found

    state, space = part(model, "state", {}), part(model, "space", {})
    exclusion = part(state, "volume_exclusion", True)
    family = ("ib" if exclusion else "nove_ib") if part(state, "identity_based", False) else (
        "classical" if exclusion else "nove")
    dims = part(space, "dims")
    dimensions = len(dims) if isinstance(dims, (list, tuple)) else _DIMENSIONS.get(
        str(part(space, "geometry", "hex")).lower(), 2)
    names = [str(entry.get("name", "")) for entry in part(studio or {}, "species", []) if isinstance(entry, Mapping)]
    return {"family": family, "n_species": part(state, "n_species", 1), "species": names,
            "fields": {str(name): "vector" if _is_vector(value, dimensions) else "scalar"
                       for name, value in part(state, "fields", {}).items()},
            "traits": [str(name) for name in part(state, "traits", {})],
            "restchannels": part(state, "restchannels", 0), "dimensions": dimensions}


def _is_vector(value, dimensions) -> bool:
    if isinstance(value, Mapping):
        if "$pattern" in value:
            return value["$pattern"] in _VECTOR_PATTERNS
        return len(value.get("shape") or ()) > dimensions
    return np.ndim(value) > dimensions


# ------------------------------------------------------------------ kinds

def _oversized(program) -> str | None:
    """Why a program is too large to be walked (also when it contains itself), without recursion."""
    pending, count = [(program, 0)], 0
    while pending:
        value, depth = pending.pop()
        if isinstance(value, Mapping):
            count += 1
            children = value.values()
        elif isinstance(value, (list, tuple)):
            children = value
        else:
            continue
        if depth > 2 * MAX_DEPTH:
            return f"The blocks are nested too deeply (more than {MAX_DEPTH} levels). Remember a part of the " \
                   "calculation under a name and use the name."
        if count > MAX_BLOCKS or len(pending) > 50 * MAX_BLOCKS:
            return f"The rule has too many blocks (more than {MAX_BLOCKS}). Split it into several rules."
        pending.extend((child, depth + 1) for child in children if isinstance(child, (Mapping, list, tuple)))
    return None


_CUES = frozenset(name for name, block in BLOCKS.items() if block["context"] == "cue")


def _statement_types(program, inside=BLOCKS):
    """The types of all statements, also in the blocks ``inside``; unknown and malformed blocks are left out."""
    pending = [program]
    while pending:
        statements = pending.pop()
        for block in statements if isinstance(statements, (list, tuple)) else ():
            definition = BLOCKS.get(_type_of(block))
            if definition is None or definition["shape"] != "statement":
                continue
            yield definition["type"]
            if definition["type"] not in inside:
                continue
            pending.extend(block.get(argument["name"], argument["default"]) for argument in definition["arguments"]
                           if argument["type"] == "statements")


def _type_of(block):
    name = block.get("block") if isinstance(block, Mapping) else None
    return name if isinstance(name, str) else None


def kind_of(program) -> str:
    """``"cue"`` for a program of cues, else the narrowest kind of rule that may do what the program does.

    ``"field"``, ``"reorientation"``, ``"phenotype_switch"`` or ``"birth_death"``; an empty program has the
    narrowest. Unknown blocks are left out. Never raises.

    Examples
    --------
    >>> from lgca.blocks import kind_of
    >>> kind_of([{"block": "shuffle"}, {"block": "die", "p": 0.1}])
    'birth_death'
    """
    if _oversized(program) or not isinstance(program, (list, tuple)):
        return "field"
    if any(name in _CUES for name in _statement_types(program, inside=("if",))):
        return "cue"
    kinds = [BLOCKS[name]["kind"] for name in _statement_types(program) if BLOCKS[name]["kind"]]
    return max(kinds, key=_WIDTH.get, default="field")


def operator_name(program) -> str:
    """The registered operator that runs the program, e.g. ``"blocks.birth_death"`` (or ``"blocks.cue"``)."""
    return f"blocks.{kind_of(program)}"


# ------------------------------------------------------------------ analysis

def analyse(program, kind: str = "rule", values=None, context=None) -> Analysis:
    """Check ``program`` (see :func:`lgca.blocks.check`); never raises for a malformed one."""
    program = [] if program is None else program
    result = Analysis(kind="cue" if kind == "cue" else "field")
    problem = _oversized(program) or _oversized(values)
    if problem is None and not isinstance(program, (list, tuple)):
        problem = "The program must be a list of blocks."
    if problem is None and not isinstance(values, (Mapping, type(None))):
        problem = "The values must map the names of the parameters to numbers."
    if problem is not None:
        result.issues.append({"level": "error", "message": problem, "path": ["program"]})
        return result
    if kind != "cue":
        result.kind = kind_of(program)
        if result.kind == "cue":  # cues at the top of a rule: reported where they are
            result.kind = "reorientation"
    _Checker(result, "cue" if kind == "cue" else "rule", dict(values or {}), context or {}).run(program)
    return result


_LIMITS = {"number": "a number", "boolean": "a condition (yes or no)", "vector": "a direction"}


class _Checker:
    def __init__(self, result, kind, values, context):
        self.result, self.kind, self.values, self.context = result, kind, values, context
        self.family = context.get("family")
        self.variables: set[str] = set()  # remembered so far
        self.identity: list[tuple[tuple, str]] = []  # what needs cells with an identity: path, message
        self.counted: list[tuple] = []  # paths of the blocks that need cells without
        self.masks: list[Block] = []  # the 'if's around a statement
        self.in_cue = kind == "cue"

    def report(self, path, message, level="error"):
        issue = {"level": level, "message": message, "path": list(path)}
        if issue not in self.result.issues:
            self.result.issues.append(issue)

    def run(self, program):
        self.check_values()
        self.result.statements = self.statements(program, ("program",), "cue" if self.kind == "cue" else "rule")
        if not program:
            self.report(("program",), "This cue does nothing yet. Add a block, e.g. 'go along …'." if self.kind == "cue"
                        else "This rule does nothing yet. Add a block, e.g. 'each cell dies …'.", "warning")
        for name in self.values:
            if isinstance(name, str) and name not in self.result.parameters:
                self.report(("values", name), f"The parameter '{name}' is not used by any block.", "warning")
        self.check_families()

    def check_values(self):
        for name, value in self.values.items():
            path = ("values", str(name))
            if not self.valid_name(name, path, "parameter"):
                continue
            if _number(value) is None:
                self.report(path, f"The value of '{name}' must be a number.")

    def check_families(self):
        if self.identity and self.counted:
            self.report(self.counted[0], "This block needs cells without an identity, but another block of the rule "
                        "needs cells that have one. Put them into models of their own.")
        elif self.identity:
            self.result.families = LABELLED
        elif self.counted:
            self.result.families = COUNTED
        if self.family in COUNTED:
            for path, message in self.identity:
                self.report(path, message)
        elif self.family in LABELLED:
            for path in self.counted:
                self.report(path, "This block needs cells without an identity: in this model every cell is an "
                            "individual with traits, and there is one cell type. Change a trait instead, or switch "
                            "off 'cells with identity' in the model.")

    # -------------------------------------------------------------- statements

    def statements(self, items, path, place) -> list[Block]:
        if not isinstance(items, (list, tuple)):
            self.report(path, "This must be a list of blocks.")
            return []
        found = (self.statement(item, (*path, index), place) for index, item in enumerate(items))
        return [block for block in found if block is not None]

    def statement(self, item, path, place):
        definition = self.definition(item, path)
        if definition is None:
            return None
        if definition["shape"] != "statement":
            self.report(path, "This block is a value, not an action. Drag it into a slot of another block.")
            return None
        fits = definition["context"] == place or (definition["context"] == "any" and place != "daughter")
        if not fits:
            self.report(path, {
                "cue": "Only cues for a direction fit here, e.g. 'go along …'.",
                "daughter": "Only changes of the daughter's traits fit here.",
                "rule": "This block fits only inside 'each cell chooses its channel anew, guided by …'."
                        if definition["context"] == "cue" else
                        "This block fits only inside 'the daughter …' of a division.",
            }[place])
            return None
        if definition["type"] == "if":
            return self.condition(item, path, place)
        block = Block(definition["type"], {}, path)
        self.arguments(block, item, path, place)
        self.check_statement(block, path)
        return block

    def condition(self, item, path, place):
        """An 'if': the condition is known before the statements inside are checked."""
        block = Block("if", {}, path)
        for argument in block.definition["arguments"]:
            if argument["type"] == "boolean":
                block.args[argument["name"]] = self.argument(argument, item, path)
        condition = block.args["condition"]
        block.level = _level(condition)
        if self.in_cue and block.level in (SPECIES, CHANNEL):
            self.not_per_species(condition, "A condition about single cells inside a cue")
        self.masks.append(block)
        before = set(self.variables)
        for name in ("then", "otherwise"):
            items = item.get(name)
            block.args[name] = self.statements([] if items is None else items, (*path, name), place)
        self.masks.pop()
        self.unknown_arguments(block.definition, item, path)
        if not block.args["then"] and not block.args["otherwise"]:
            self.report(path, "This 'if' is empty. Put a block inside.", "warning")
        # a variable first remembered inside an 'if' is 0 elsewhere, so it is known after it
        self.variables |= before
        self.check_tracking(block)
        return block

    def check_tracking(self, block):
        """Whether the cells meant by the condition can still be found after the statements inside changed them."""
        inside = list(_leaves(block.args["then"] + block.args["otherwise"]))
        # in a model of single cells a mask over the cells does not outlive their number: labels do
        block.tracked = block.level > NODE and any(
            statement.type in ("die", "divide", "divide_or_die", "divide_mutate") for statement in inside[:-1])
        if block.level not in (SPECIES, CHANNEL):
            return
        moved = None
        for statement in inside:
            if moved is not None:
                self.identity.append((statement.path, (
                    "After an earlier block of this 'if' has moved or changed cells, it is no longer known which "
                    "cells the condition meant, because cells of one type cannot be told apart. Put this block "
                    "into an 'if' of its own" + (", or use 'each cell rests with probability … and moves otherwise'"
                                                 if block.level == CHANNEL else "") + ".")))
                block.level, block.tracked = CELL, True
                self.lift_masks(inside)
                break
            if statement.type in ("become", "divide_other", "add_cells") or (block.level == CHANNEL and (
                    statement.type in ("move", "rest_or_move", "shuffle", "choose_direction", "divide_mutate")
                    or statement.type in ("divide", "divide_or_die") and statement.args.get("into") != "same")):
                moved = statement

    def lift_masks(self, inside):
        for statement in inside:
            if statement.type in ("shuffle", "choose_direction"):
                self.report(statement.path, "The cells of a node choose together. Decide with a condition about the "
                            "node, or choose the cells in the block itself.")

    def check_statement(self, block, path):
        args, kind = block.args, block.type
        masks = self.masks
        if kind in ("change_field", "set_field"):
            self.result.fields_written.add(args["field"])
            self.per_node(block, ("by", "low", "value"), "A field")
            self.node_masks(block, "A field has one value per node, so the condition of the 'if' around it must be "
                            "about the node")
        elif kind == "remember":
            self.per_node(block, ("value",), "A remembered value")
            self.node_masks(block, "A value is remembered per node, so the condition of the 'if' around it must be "
                            "about the node")
            if isinstance(args["name"], str):
                self.variables.add(args["name"])
        elif kind == "add_cells":
            self.per_node(block, ("n",), "The number of new cells")
            self.node_masks(block, "Cells appear per node, so the condition of the 'if' around it must be about the "
                            "node")
        elif kind in ("shuffle", "choose_direction"):
            self.node_masks(block, "The cells of a node choose together, so the condition of the 'if' around it must "
                            "be about the node; choose the cells in the block itself")
        elif block.definition["context"] == "cue":
            if kind == "cue_neighbours":
                self.per_node(block, ("value",), "What neighbours attract with")
            for name in ("strength", "vector"):
                self.not_per_species(args.get(name), "The strength of a cue that differs between the cells of a node")
        elif kind in ("change_trait", "set_trait", "daughter_change", "daughter_set", "daughter_share"):
            if isinstance(args["trait"], str):
                self.result.traits_written.add(args["trait"])
        for name in ("p", "p_divide", "p_die"):
            if name in args:
                self.probability(args[name], (*path, name))
        if "share" in args:
            self.probability(args["share"], (*path, "share"), "A share")
        if kind == "become" and args["species"] == args["to"] and args["to"] is not None:
            self.report((*path, "to"), "Cells cannot become what they already are. Choose another type.")
        if (block.definition.get("needs_rest") or kind == "rest_or_move" or "rest" in (
                args.get("channels"), args.get("into"), args.get("to"))
                or kind == "move" and args["channels"] == "all" and args["to"] == "velocity"):  # resting cells start
            self.rest_channels(path)
        if args.get("into") == "same" and kind != "become" and self.family in ("classical", "ib"):
            self.report((*path, "into"), "The mother's channel is taken: this model has at most one cell per channel. "
                        "Choose a free channel.")
        if kind == "move" and args["channels"] == args["to"] and args["to"] == "rest":
            self.report(path, "These cells already rest, so this block changes nothing.", "warning")
        block.level = max([_level(value) for value in args.values()] + [mask.level for mask in masks], default=ONE)

    def rest_channels(self, path):
        if self.context.get("restchannels") == 0:
            self.report(path, "This model has no rest channels, so no cell can rest. Give the lattice at least one "
                        "rest channel, or choose another channel here.")

    def node_masks(self, block, message):
        if self.in_cue and block.definition["context"] == "cue":
            return
        for mask in self.masks:
            if mask.level > NODE:
                self.report(block.path, f"{message}.")
                return

    def per_node(self, block, names, what):
        for name in names:
            culprit = _culprit(block.args.get(name), NODE)
            if culprit is not None:
                self.report(culprit.path, f"{what} needs one value per node, but this one differs between the cells "
                            f"of a node. {_PER_NODE_HINT.get(culprit.type, 'Use a value of the node.')}")

    def not_per_species(self, value, what):
        """Values per species or channel are used per cell where cells have an identity, and nowhere else."""
        culprit = _culprit(value, NODE)
        if culprit is not None and culprit.type == "own_species_is":
            self.report(culprit.path, _SPECIES_IN_CUE)
        elif culprit is not None and culprit.level != CELL:
            self.needs_identity(culprit, what)

    def needs_identity(self, block, what):
        self.identity.append((block.path if isinstance(block, Block) else (), f"{what} {_IDENTITY_ONLY}."))

    # -------------------------------------------------------------- arguments

    def definition(self, item, path):
        if not isinstance(item, Mapping):
            self.report(path, "This is not a block. Remove it and add it again.")
            return None
        name = item.get("block")
        definition = BLOCKS.get(name) if isinstance(name, str) else None
        if definition is None:
            close = difflib.get_close_matches(str(name)[:MAX_NAME], BLOCKS, n=1)
            hint = f" Did you mean '{close[0]}'?" if close else ""
            self.report(path, f"There is no block '{_shown(name)}'.{hint}")
            return None
        families = tuple(definition["families"])
        if families == LABELLED:
            self.identity.append((path, f"This block {_IDENTITY_ONLY}."))
        elif families == COUNTED:
            self.counted.append(path)
        n_species = self.context.get("n_species")
        if definition.get("min_species", 1) > (n_species or MAX_BLOCKS) and self.family not in LABELLED:
            self.report(path, "This block needs a model with at least two cell types. Add a cell type to the model.")
        dimensions = self.context.get("dimensions")
        if definition.get("dimensions") and dimensions and dimensions not in definition["dimensions"]:
            self.report(path, "This block works only on two-dimensional lattices.")
        return definition

    def unknown_arguments(self, definition, item, path):
        known = [argument["name"] for argument in definition["arguments"]]
        for name in item:
            if name != "block" and name not in known and not str(name).startswith("_"):
                self.report(path, f"The block '{definition['type']}' has no slot '{_shown(name)}'"
                            f"{'; it has ' + ', '.join(known) if known else ''}.")

    def arguments(self, block, item, path, place=None):
        for argument in block.definition["arguments"]:
            if argument["type"] == "statements":
                continue
            block.args[argument["name"]] = self.argument(argument, item, path)
        for argument in block.definition["arguments"]:
            if argument["type"] == "statements":
                items = item.get(argument["name"])
                outside, self.in_cue = self.in_cue, argument["context"] == "cue"
                masks, self.masks = self.masks, [] if self.in_cue else self.masks
                block.args[argument["name"]] = self.statements(
                    argument["default"] if items is None else items, (*path, argument["name"]), argument["context"])
                self.in_cue, self.masks = outside, masks
        self.unknown_arguments(block.definition, item, path)

    def argument(self, argument, item, path):
        name, type_ = argument["name"], argument["type"]
        value = item.get(name, argument["default"])
        path = (*path, name)
        if type_ in _LIMITS:
            if value is None:
                if not argument.get("optional"):
                    self.report(path, f"A slot is empty. Put {_LIMITS[type_]} into it.")
                return None
            return self.value(value, path, type_)
        return getattr(self, f"argument_{type_}")(argument, value, path)

    def argument_choice(self, argument, value, path):
        allowed = [option["value"] for option in argument["options"]]
        if not isinstance(value, str) or value not in allowed:
            self.report(path, f"'{_shown(value)}' is not one of the choices: {', '.join(allowed)}.")
            return argument["default"]
        return value

    argument_channels = argument_choice

    def argument_species(self, argument, value, path):
        if value is None and argument.get("any") or isinstance(value, str) and value == "own" and argument.get("own"):
            return value
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
            self.report(path, "Choose a cell type.")
            return None
        n_species = 1 if self.family in LABELLED else self.context.get("n_species")
        if n_species is not None and value >= n_species:
            self.report(path, f"The model has only {n_species} cell type{'s' * (n_species != 1)}, not the one chosen here "
                        f"(index {int(value)}, counted from 0). Choose another one or add a cell type to the model.")
        elif value >= 1:  # models of single cells have one species
            self.counted.append(path)
        return int(value)

    def _name_in_model(self, value, path, what, known, how):
        if value is None or isinstance(value, str) and not value:
            self.report(path, f"Choose a {what}." if known or known is None else
                        f"This model has no {what} yet. {how}")
            return None
        if not isinstance(value, str) or len(value) > 200 or not value.isprintable():
            self.report(path, f"This is not the name of a {what}.")
            return None
        if known is not None and value not in known:
            others = f" The model has: {', '.join(known)}." if known else f" {how}"
            self.report(path, f"The model has no {what} '{_shown(value)}'.{others}")
        return value

    def argument_field(self, argument, value, path, vector=False):
        fields = self.context.get("fields")
        wanted = "vector" if vector else "scalar"
        what = "field with a direction" if vector else "field"
        known = None if fields is None else [name for name, kind in fields.items() if kind == wanted]
        name = self._name_in_model(value, path, what, known, "Add one to the model first.")
        if name is not None:
            self.result.fields_read.add(name)
        return name

    def argument_vector_field(self, argument, value, path):
        return self.argument_field(argument, value, path, vector=True)

    def argument_trait(self, argument, value, path):
        known = self.context.get("traits") if self.family in (None, *LABELLED) else None
        return self._name_in_model(value, path, "trait", known, "Add one to the model first.")

    def argument_name(self, argument, value, path):
        what = argument["of"]
        if not self.valid_name(value, path, what):
            return None
        if what == "parameter":
            self.result.parameters.add(value)
            if value not in self.values:
                self.report(path, f"The parameter '{value}' has no value yet. Give it one in the list of parameters.")
        elif value in self.values:
            self.report(path, f"'{value}' is already the name of a parameter. Choose another name.")
        return value

    def valid_name(self, name, path, what):
        if not isinstance(name, str) or not _NAME.match(name) or len(name) > MAX_NAME:
            self.report(path, f"'{_shown(name)}' cannot be the name of a {what}. Use up to {MAX_NAME} letters (a to "
                        "z), digits and underscores, starting with a letter, e.g. birth_rate.")
            return False
        taken = name.lower() in RESERVED or keyword.iskeyword(name) or keyword.issoftkeyword(name) or (
            name in _operation_names())
        if self.kind == "cue" and name in _TERM_NAMES:
            self.report(path, f"'{name}' is a setting of every cue. Choose another name, e.g. my_{name}.")
            return False
        if taken:
            self.report(path, f"'{name}' has a meaning in Python or biolgca. Choose another name, e.g. my_{name}.")
            return False
        return True

    # -------------------------------------------------------------- values

    def value(self, item, path, wanted):
        """A checked value of the type ``wanted``: a number, a boolean or a :class:`Block`; None if it is wrong."""
        if not isinstance(item, Mapping):
            return self.constant(item, path, wanted)
        definition = self.definition(item, path)
        if definition is None:
            return None
        if definition["shape"] != "value":
            self.report(path, "This block is an action, not a value. It does not fit into a slot.")
            return None
        if definition["output"] != wanted:
            self.report(path, _WRONG_TYPE[definition["output"], wanted])
            return None
        block = Block(definition["type"], {}, path)
        self.arguments(block, item, path)
        self.check_value(block, path)
        return block

    def constant(self, item, path, wanted):
        if wanted == "boolean":
            if isinstance(item, (bool, np.bool_)):
                return bool(item)
            self.report(path, "Here goes a condition, e.g. 'number of cells here > 2'.")
            return None
        if wanted == "vector":
            self.report(path, "Here goes a direction, e.g. 'way to more cells'.")
            return None
        number = _number(item)
        if number is None:
            self.report(path, _WRONG_TYPE["boolean", "number"] if isinstance(item, (bool, np.bool_)) else
                        f"'{_shown(item)}' is not a number.")
        return number

    def check_value(self, block, path):
        kind, args = block.type, block.args
        children = [_level(value) for value in args.values()]
        block.level = max(children, default=ONE)
        if kind in ("random_uniform", "random_normal"):
            if args["each"] == "cell":
                self.identity.append((path, f"A random number for every cell {_IDENTITY_ONLY}, or choose 'node'."))
                block.level = CELL
            else:
                self.per_node(block, ("low", "high", "mean", "sd"), "A random number for every node")
                block.level = NODE
        elif kind == "count":
            block.level = SPECIES if args["species"] == "own" else NODE
        elif kind == "direction_match":
            self.per_node(block, ("vector",), "The direction to compare with")
            block.level = CHANNEL
        elif kind == "gradient":
            self.per_node(block, ("value",), "The way to more of something")
            block.level = NODE
        elif kind in ("direction", "rotate"):
            self.per_node(block, ("x", "y", "z", "angle"), "A part of a direction")
        elif kind == "scale":
            self.not_per_species(args["a"], "A direction that differs between the cells of a node")
        else:
            block.level = max(block.level, _SOURCES.get(kind, ONE))
        if kind == "variable" and args["name"] is not None and args["name"] not in self.variables:
            self.report(path, f"'{args['name']}' is used before it is remembered. Put 'remember … as {args['name']}' "
                        "above this block.")
        if kind == "position":
            dimensions = self.context.get("dimensions") or 3
            if "xyz".index(args["axis"]) >= dimensions:
                self.report(path, f"This lattice has no {args['axis']} axis. It has {', '.join('xyz'[:dimensions])}.")
        if kind == "own_state_is" and args["state"] == "rest":
            self.rest_channels(path)
        if kind == "schedule" and self.known(args["period"]) is not None and self.known(args["period"]) <= 0:
            self.report((*path, "period"), "The number of steps after which it starts again must be above 0.")
        if kind == "hill" and self.known(args["half"]) is not None and self.known(args["half"]) <= 0:
            self.report((*path, "half"), "'Half at' must be above 0.")
        if kind in ("limit", "random_uniform"):
            low, high = self.known(args["low"]), self.known(args["high"])
            if low is not None and high is not None and low > high:
                self.report((*path, "low"), f"The lower limit ({low:g}) is above the upper one ({high:g}).")
        if kind == "random_normal" and (self.known(args["sd"]) or 0) < 0:
            self.report((*path, "sd"), "The spread must not be negative.")

    def known(self, value):
        """The number that a constant or a parameter stands for, or None."""
        if isinstance(value, Block):
            return _number(self.values.get(value.args["name"])) if value.type == "parameter" else None
        return value

    def probability(self, value, path, what="A probability"):
        number = self.known(value)
        if number is not None and not 0 <= number <= 1:
            self.report(path, f"{what} lies between 0 and 1; {number:g} counts as {0 if number < 0 else 1}.",
                        "warning")


_SOURCES = {"variable": NODE, "crowding": NODE, "alignment": NODE, "position": NODE, "centre_distance": NODE,
            "field": NODE, "own_trait": CELL, "mean_trait": NODE, "own_species_is": SPECIES, "own_state_is": CHANNEL,
            "flux": NODE, "density_gradient": NODE, "field_gradient": NODE, "vector_field": NODE,
            "centre_direction": NODE, "own_direction": CELL}
_PER_NODE_HINT = {
    "own_trait": "Use 'mean … of the cells here'.", "count": "Choose a cell type, or any.",
    "random_uniform": "Choose 'for every node'.", "random_normal": "Choose 'for every node'.",
    "own_species_is": "Use the number of cells of this type here.",
    "own_state_is": "Use the number of resting cells here."}
_SPECIES_IN_CUE = ("The cells of a type choose together. Choose the cell type in 'each … cell chooses its channel "
                   "anew' and use one such block for every cell type.")
_WRONG_TYPE = {
    ("boolean", "number"): "This is a condition (yes or no), but a number is needed. Use '… if …, otherwise …' to make "
                           "a number of it.",
    ("vector", "number"): "This is a direction, but a number is needed. Use 'length of …'.",
    ("number", "boolean"): "This is a number, but a condition is needed. Compare it with another number, e.g. '… > 0'.",
    ("vector", "boolean"): "This is a direction, but a condition is needed. Compare its length with a number.",
    ("number", "vector"): "This is a number, but a direction is needed, e.g. 'way to more cells'.",
    ("boolean", "vector"): "This is a condition, but a direction is needed, e.g. 'way to more cells'.",
}


def _operation_names():
    from . import operations

    return operations.__all__


def _level(value) -> int:
    if isinstance(value, Block):
        return value.level
    if isinstance(value, list):
        return max(map(_level, value), default=ONE)
    return ONE


def _culprit(value, allowed):
    """The innermost block that makes ``value`` differ between more things than ``allowed``, or None."""
    if not isinstance(value, Block) or value.level <= allowed:
        return None
    for child in value.args.values():
        found = _culprit(child, allowed)
        if found is not None:
            return found
    return value


def _leaves(statements):
    """The statements in the order they run, those inside an 'if' in its place."""
    for statement in statements:
        if statement.type == "if":
            yield from _leaves(statement.args["then"] + statement.args["otherwise"])
        else:
            yield statement


def _number(value):
    """``value`` as a finite int or float of Python, or None."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    if not math.isfinite(number):
        return None
    return int(value) if isinstance(value, (int, np.integer)) and abs(number) < 2 ** 53 else number


def _shown(value) -> str:
    """A name as it is shown in a message: short and printable."""
    if isinstance(value, (str, int, float)) and not (isinstance(value, int) and value.bit_length() > 64):
        text = str(value)
    else:
        text = type(value).__name__
    text = "".join(character if character.isprintable() else "?" for character in text)
    return text if len(text) <= MAX_NAME else text[:MAX_NAME - 1] + "…"
