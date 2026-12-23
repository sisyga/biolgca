"""Programs of blocks in plain English: one or a few sentences that say what a rule does."""

from __future__ import annotations

import re
from collections.abc import Mapping

from .catalogue import BLOCKS
from .check import MAX_DEPTH, _oversized, _type_of

__all__ = ["describe", "place_in_words"]

_SUPERSCRIPTS = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")
# binding of the operators in formulas; a value of a lower one stands in parentheses
_CONDITION, _SUM, _PRODUCT, _TERM = range(4)
_INTO = {"all": "a free channel", "rest": "a free rest channel", "velocity": "a free velocity channel",
         "same": "its mother's channel"}
_WHERE = {"here": "here", "neighbours": "at the neighbours", "both": "here and at the neighbours"}
_STATES = {"rest": "resting", "velocity": "moving"}


def describe(program, values=None, context=None, kind: str = "rule") -> str:
    """What a program does, in one or a few sentences; "" if it does nothing. Never raises.

    Parameters
    ----------
    program : list
        The statements, see :func:`lgca.blocks.catalogue`.
    values : mapping, optional
        The parameters; the text gives their names, not their values, so that it stays true when they change.
    context : mapping, optional
        The model (:func:`~lgca.blocks.model_context`), for the names of the species.
    kind : {"rule", "cue"}
        Whether the program is a rule or a cue of a reorientation.

    Examples
    --------
    >>> from lgca.blocks import describe
    >>> describe([{"block": "divide", "channels": "rest", "into": "rest", "p": {
    ...     "block": "arithmetic", "op": "*", "a": 0.2,
    ...     "b": {"block": "arithmetic", "op": "-", "a": 1, "b": {"block": "crowding"}}}}])
    'Every resting cell divides with probability 0.2 × (1 − crowding here); the daughter goes to a free rest channel.'
    """
    if _oversized(program) or not isinstance(program, (list, tuple)):
        return ""
    writer = _Words(context if isinstance(context, Mapping) else {})
    if kind == "cue":
        cues = writer.cues(program)
        return f"Cells prefer{cues}." if cues else ""
    return " ".join(_sentence(text) for text in writer.statements(program))


def place_in_words(program, path) -> str:
    """Where a path of an issue leads to, e.g. ``"block 2, 'each cell dies with probability …'"``."""
    numbers, label = [], ""
    value = {"program": program}
    for key in path:
        try:
            value = value[key]
        except (KeyError, IndexError, TypeError):
            break
        if isinstance(key, int):
            numbers.append(str(key + 1))
            definition = BLOCKS.get(_type_of(value))
            if definition:
                label = re.sub(r"%(species|channels) ", "", definition["message"])
                label = re.sub(r"%\w+", "…", label)
    if not numbers:
        return f"the parameter '{path[1]}'" if len(path) > 1 and path[0] == "values" else ""
    return f"block {'.'.join(numbers)}" + (f", '{label}'" if label else "")


def _sentence(text) -> str:
    return f"{text[:1].upper()}{text[1:]}."


def _join(parts) -> str:
    return parts[0] if len(parts) == 1 else f"{', '.join(parts[:-1])} and {parts[-1]}"


class _Words:
    def __init__(self, context):
        self.names = [str(name) for name in context.get("species") or ()]
        self.several = (context.get("n_species") or 2) > 1
        self.every = "every"  # "every such" or "every other" inside an 'if' about single cells

    # -------------------------------------------------------------- statements

    def statements(self, items) -> list[str]:
        texts = []
        for block in items if isinstance(items, (list, tuple)) else ():
            definition = BLOCKS.get(_type_of(block))
            if definition is None or definition["shape"] != "statement" or definition["context"] in ("cue", "daughter"):
                continue
            text = getattr(self, f"say_{definition['type']}")(_Arguments(block, definition))
            if text:
                texts.append(text)
        return texts

    def cells(self, args, one=None):
        """The cells that a statement is about, e.g. ``every resting tumour cell``."""
        one = self.every if one is None else one
        words = [one, _STATES.get(args.get("channels")), self.species(args.get("species")), "cell" if one else "cells"]
        return " ".join(word for word in words if word)

    def species(self, index):
        """The name of a species as an adjective; None for all cells and for models of one species."""
        if index is None or not self.several:
            return None
        if index == "own":
            return "own-species"
        if isinstance(index, int) and 0 <= index < len(self.names) and self.names[index].strip():
            return re.sub(r"\s+cells?$", "", self.names[index].strip(), flags=re.IGNORECASE)
        return f"species-{index}"

    def with_probability(self, p, before=" with probability "):
        return "" if type(p) in (int, float) and p == 1 else f"{before}{self.value(p)}"

    def say_die(self, args):
        return f"{self.cells(args)} dies{self.with_probability(args['p'])}"

    def say_divide(self, args):
        return (f"{self.cells(args)} divides{self.with_probability(args['p'])}; the daughter goes to "
                f"{_INTO.get(args['into'])}")

    def say_divide_other(self, args):
        return (f"{self.cells(args)} divides{self.with_probability(args['p'])}; the daughter is a "
                f"{self.species(args['daughter']) or 'new'} cell and goes to {_INTO.get(args['into'])}")

    def say_divide_mutate(self, args):
        changes = []
        for change in args["changes"] if isinstance(args["changes"], (list, tuple)) else ():
            definition = BLOCKS.get(_type_of(change))
            if definition is None or definition["context"] != "daughter":
                continue
            inner = _Arguments(change, definition)
            changes.append((f"its {inner['trait']} becomes {self.value(inner['value'])}" if inner.type == "daughter_set"
                            else f"its {inner['trait']} {self.change(inner)}")
                           + self.with_probability(inner["p"]))
        text = self.say_divide(args)
        return f"{text}, and {_join(changes)}" if changes else text

    def change(self, args):
        """``changes by …, between … and …`` for traits."""
        low, high = args["low"], args["high"]
        limits = (f", between {self.value(low)} and {self.value(high)}" if None not in (low, high) else
                  f", but not below {self.value(low)}" if low is not None else
                  f", but not above {self.value(high)}" if high is not None else "")
        return f"changes by {self.value(args['by'])}{limits}"

    def say_change_trait(self, args):
        return f"{args['trait']} of {self.cells(args)} {self.change(args)}{self.with_probability(args['p'], ', with probability ')}"

    def say_set_trait(self, args):
        return f"{args['trait']} of {self.cells(args)} becomes {self.value(args['value'])}{self.with_probability(args['p'])}"

    def say_add_cells(self, args):
        species = self.species(args["species"])
        about = "on average " if args["how"] == "mean" else ""
        return (f"{about}{self.value(args['n'])} new {f'{species} ' if species else ''}cells appear at every node, in "
                f"{_INTO.get(args['into'], '').replace('a free', 'free').replace('channel', 'channels')}")

    def say_become(self, args):
        into = {"same": "", "all": " and goes to a random channel", "rest": " and goes to a rest channel",
                "velocity": " and goes to a velocity channel"}.get(args["into"], "")
        return (f"{self.cells(args)} becomes a {self.species(args['to']) or 'new'} cell"
                f"{self.with_probability(args['p'])}{into}")

    def say_choose_direction(self, args):
        cues = self.cues(args["cues"])
        if not cues:
            return f"{self.cells(args)} chooses its channel at random"
        return f"{self.cells(args)} chooses its channel anew and prefers{cues}"

    def say_shuffle(self, args):
        over = {"velocity": "the velocity channels", "rest": "the rest channels"}.get(args["channels"], "all channels")
        return f"{self.cells({'species': args['species'], 'channels': None}, one='')} spread at random over {over}"

    def say_move(self, args):
        to = {"rest": "goes to a rest channel", "velocity": "goes to a velocity channel"}.get(
            args["to"], "goes to a random channel")
        return f"{self.cells(args)} {to}{self.with_probability(args['p'])}"

    def say_rest_or_move(self, args):
        return f"{self.cells({'species': args['species'], 'channels': None})} rests with probability " \
               f"{self.value(args['p'])} and moves otherwise"

    def say_change_field(self, args):
        low = "" if args["low"] is None else f", but not below {self.value(args['low'])}"
        return f"{args['field']} changes by {self.value(args['by'])}{low}"

    def say_set_field(self, args):
        return f"{args['field']} becomes {self.value(args['value'])}"

    def say_remember(self, args):
        return f"{self.the(args['value'])} is remembered as {args['name']}"

    def say_if(self, args):
        outside, about_cells = self.every, _about_cells(args["condition"])
        if about_cells:
            self.every = "every such"
        then = "; then ".join(self.statements(args["then"]))
        if about_cells:
            self.every = "every other" if then else "every"
        otherwise = "; then ".join(self.statements(args["otherwise"]))
        self.every = outside
        condition = self.value(args["condition"])
        if not then:
            return f"unless {condition}: {otherwise}" if otherwise else ""
        return f"if {condition}: {then}" + (f"; otherwise: {otherwise}" if otherwise else "")

    # -------------------------------------------------------------- cues

    def cues(self, items) -> str:
        """What cells prefer to do, to follow "prefer": `` to …, to … and to …``."""
        plain, conditional = [], []
        for block in items if isinstance(items, (list, tuple)) else ():
            definition = BLOCKS.get(_type_of(block))
            if definition is None:
                continue
            args = _Arguments(block, definition)
            if definition["type"] == "if":
                then, otherwise = self.cues(args["then"]), self.cues(args["otherwise"])
                condition = self.value(args["condition"])
                if then:
                    conditional.append(f", if {condition},{then}" + (f", otherwise{otherwise}" if otherwise else ""))
                elif otherwise:
                    conditional.append(f", unless {condition},{otherwise}")
            elif definition["context"] == "cue":
                plain.append(f" to {getattr(self, f'say_{args.type}')(args)} "
                             f"({self.labelled('strength', args['strength'])})")
        text = f"{','.join(plain[:-1])} and{plain[-1]}" if len(plain) > 1 else "".join(plain)
        return f"{text}{';'.join(conditional)}" if len(conditional) < 2 else f"{text}{'; and'.join(conditional)}"

    def say_cue_along(self, args):
        return f"go along {self.the(args['vector'])}"

    def the(self, value):
        text = self.value(value)
        return f"the {text}" if text[:1].isalpha() and not text.startswith("its ") else text

    def say_cue_axis(self, args):
        return f"go along the axis of {self.the(args['vector'])} in either direction"

    def say_cue_neighbours(self, args):
        return f"go to neighbours with more {self.value(args['value']).removesuffix(' here')}"

    def say_cue_nematic(self, args):
        species = self.species(args["species"])
        return f"line up with {f'{species} cells' if species else 'the cells'} at the neighbours in either direction"

    def say_cue_keep(self, args):
        return "keep going the way their node moves"

    def say_cue_rest(self, args):
        return "rest"

    # -------------------------------------------------------------- values

    def labelled(self, label, value):
        """``strength 2``; a parameter that is called like the label stands for itself."""
        text = self.value(value)
        return text if text == label else f"{label} {text}"

    def value(self, value, binding=_CONDITION, depth=0) -> str:
        """A value as a formula, in parentheses if it binds less than ``binding``."""
        if value is None:
            return "…"
        if isinstance(value, bool):
            return "always" if value else "never"
        if isinstance(value, (int, float)):
            try:
                return f"{value:g}".replace("-", "−")
            except OverflowError:  # an integer beyond all floats
                return "…"
        definition = BLOCKS.get(_type_of(value))
        if definition is None or definition["shape"] != "value" or depth > MAX_DEPTH:
            return "…"
        args = _Arguments(value, definition)

        def inner(name, needed=_CONDITION):
            return self.value(args[name], needed, depth + 1)

        kind = definition["type"]
        if kind in ("parameter", "variable"):
            return str(args["name"])
        if kind == "arithmetic":
            own = _SUM if args["op"] in ("+", "-") else _PRODUCT
            sign = {"+": "+", "-": "−", "*": "×", "/": "÷"}.get(args["op"], "?")
            text = f"{inner('a', own)} {sign} {inner('b', own + (args['op'] in ('-', '/')))}"
            return f"({text})" if own < binding else text
        if kind in ("compare", "logic"):
            sign = {">=": "≥", "<=": "≤", "==": "=", "!=": "≠"}.get(args["op"], args["op"])
            level = _SUM if kind == "compare" else _TERM
            text = f"{inner('a', level)} {sign} {inner('b', level)}"
            return f"({text})" if binding > _CONDITION else text
        if kind == "power":
            exponent = args["b"]
            if isinstance(exponent, int) and not isinstance(exponent, bool) and abs(exponent) < 100:
                return f"{inner('a', _TERM)}{str(exponent).translate(_SUPERSCRIPTS)}"
            return f"{inner('a', _TERM)}^{inner('b', _TERM)}"
        if kind == "function":
            return f"{ {'log': 'ln'}.get(args['f'], args['f']) }({inner('a')})"
        text = self.phrase(kind, args, inner)
        return f"({text})" if binding == _TERM and " " in text and definition["output"] != "boolean" else text

    def phrase(self, kind, args, inner):
        """The values that are words rather than formulas."""
        species = self.species(args.get("species"))
        species = f"{species} " if species else ""
        where = _WHERE.get(args.get("where"), "")
        if kind == "count":
            state = _STATES.get(args["channels"])
            return f"number of {f'{state} ' if state else ''}{species}cells {where}"
        if kind == "own_species_is":
            return f"it is a {species}cell"
        if kind == "own_state_is":
            return f"it is {_STATES.get(args['state'])}"
        if kind == "crowding":
            return f"crowding {where}"
        if kind == "alignment":
            return f"alignment of the {species}cells {where}"
        if kind == "own_trait":
            return f"its {args['trait']}"
        if kind == "mean_trait":
            return f"mean {args['trait']} {where}"
        if kind == "field":
            return f"{args['field']} {where}"
        if kind == "position":
            return f"{args['axis']} position" + (" (0 to 1)" if args["unit"] == "fraction" else "")
        if kind == "choose":
            return f"({inner('a')} if {inner('condition')}, otherwise {inner('b')})"
        if kind == "extremum":
            return f"the {'smaller' if args['which'] == 'min' else 'larger'} of {inner('a')} and {inner('b')}"
        if kind == "limit":
            return f"{inner('a', _PRODUCT)} kept between {inner('low')} and {inner('high')}"
        if kind == "switch":
            return f"switch({inner('x')} above {inner('threshold')}, {self.labelled('steepness', args['steepness'])})"
        if kind == "hill":
            return f"saturation({inner('x')}, half at {inner('half')}, {self.labelled('steepness', args['n'])})"
        if kind == "ramp":
            return f"ramp({inner('x')} from {inner('low')} to {inner('high')})"
        if kind == "random_uniform":
            return f"a random number from {inner('low')} to {inner('high')}"
        if kind == "random_normal":
            return f"a random number around {inner('mean')} (spread {inner('sd')})"
        if kind == "flux":
            return f"movement of {species}cells {where}"
        if kind == "density_gradient":
            return f"way to more {species}cells"
        if kind == "field_gradient":
            return f"way to more {args['field']}"
        if kind == "vector_field":
            return str(args["field"])
        if kind == "centre_direction":
            return "way to the centre" if args["way"] == "towards" else "way away from the centre"
        if kind == "direction":
            return f"direction ({inner('x')}, {inner('y')}, {inner('z')})"
        if kind == "scale":
            return f"{inner('a', _PRODUCT)} × {inner('vector', _PRODUCT)}"
        if kind == "add_vectors":
            return f"sum of {inner('a')} and {inner('b')}"
        if kind == "unit":
            return f"{inner('vector')} with length 1"
        if kind == "rotate":
            return f"{inner('vector')}, turned by {inner('angle')} degrees"
        words = BLOCKS[kind]["message"]
        return re.sub(r"%(\w+)", lambda match: inner(match[1], _TERM), words)


def _about_cells(condition, depth=0) -> bool:
    """Whether a condition differs between the cells of a node."""
    if not isinstance(condition, Mapping) or depth > MAX_DEPTH:
        return False
    return (_type_of(condition) in ("own_trait", "own_species_is", "own_state_is", "own_direction", "direction_match")
            or any(isinstance(condition.get(name), str) and condition[name] == own
                   for name, own in (("species", "own"), ("each", "cell")))
            or any(_about_cells(value, depth + 1) for value in condition.values()))


class _Arguments:
    """The arguments of a block as they are, with defaults for those left out."""

    def __init__(self, block, definition):
        self.type, self._block = definition["type"], block
        self._arguments = {argument["name"]: argument for argument in definition["arguments"]}

    def __getitem__(self, name):
        argument = self._arguments[name]
        value = self._block.get(name, argument["default"])
        if argument["type"] in ("field", "vector_field", "trait", "name"):
            return value if isinstance(value, str) and value else "…"
        if argument["type"] in ("number", "boolean", "vector", "statements"):
            return value
        # choices, species and channels are looked up in tables
        return value if isinstance(value, (str, int)) else None

    def get(self, name):
        return self[name] if name in self._arguments else None
