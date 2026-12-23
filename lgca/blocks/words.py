"""Programs of blocks in plain English: one or a few sentences that say what a rule does."""

from __future__ import annotations

import re
from collections.abc import Mapping

from .catalogue import BLOCKS
from .check import MAX_DEPTH, _oversized, _type_of

__all__ = ["describe", "many_cells", "one_cell", "place_in_words", "with_article"]

_SUPERSCRIPTS = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")
# binding of the operators in formulas; a value of a lower one stands in parentheses
_CONDITION, _SUM, _PRODUCT, _TERM = range(4)
# where a daughter goes; that it takes any free channel is the normal case and goes without saying
_DAUGHTER = {"rest": "rests", "velocity": "moves", "same": "stays in its mother's channel"}
_COMPARISONS = {">": "is above", ">=": "is at least", "<": "is below", "<=": "is at most", "==": "is", "!=": "is not"}
_WHERE = {"here": "here", "neighbours": "at the neighbours", "both": "here and at the neighbours"}
_STATES = {"rest": "resting", "velocity": "moving"}
_IRREGULAR = {"prey": "prey", "bacteria": "bacterium", "mice": "mouse", "wolves": "wolf", "sheep": "sheep", "fish": "fish",
              "fungi": "fungus", "nuclei": "nucleus", "amoebae": "amoeba"}


def one_cell(name) -> str:
    """One cell of the type ``name``: "infected cell", "hunter" for "hunters", "cell of type B" for "type B"."""
    name = str(name).strip()
    if re.match(r"(?:type|species|kind|clone)\b", name, re.IGNORECASE):
        return f"cell of {name}"
    base = re.sub(r"(?:^|\s+)cells?$", "", name, flags=re.IGNORECASE)
    if base != name:
        return f"{base} cell".strip()
    start, _, last = name.rpartition(" ")
    single = _IRREGULAR.get(last.lower())
    if single is None and re.search(r"[a-z]{2}(?<![sui])s$", last):  # a plural, unlike "virus" or "loss"
        single = re.sub(r"ies$", "y", last) if len(last) > 4 and last.endswith("ies") else re.sub(
            r"(?<=ch|sh|ss)es$|(?<=x)es$|s$", "", last)
    return f"{name} cell" if single is None else f"{start} {single}".strip()


def many_cells(name) -> str:
    """The cells of the type ``name``: "infected cells", "hunters", "cells of type B"."""
    name = str(name).strip()
    one = one_cell(name)
    if one.startswith("cell of"):
        return f"cells{one[4:]}"
    return f"{one}s" if one.endswith("cell") else name  # else the name is a plural already


def with_article(noun) -> str:
    """``noun`` with "a" or "an", by its first sound: "an infected cell", "an NK cell", "a T cell"."""
    first = noun.split(" ")[0]
    if len(first) > 1 and first.isupper():  # read letter by letter
        return f"{'an' if first[0] in 'AEFHILMNORSX' else 'a'} {noun}"
    vowel = first[:1].lower() in "aeiou" and len(first) > 1 and not re.match(r"uni|eu|one|us[ei]", first.lower())
    return f"{'an' if vowel else 'a'} {noun}"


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
    'Every resting cell divides with probability 0.2 × (1 − crowding here); the daughter rests.'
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
        """The cells that a statement is about, e.g. ``every resting tumour cell``; many of them with ``one=""``."""
        one = self.every if one is None else one
        return " ".join(word for word in (one, self.noun(args.get("species"), args.get("channels"), not one)) if word)

    def noun(self, index, channels=None, many=True):
        """``moving T cells``: the cells of a species in a state; ``cells`` for None and in models of one species."""
        state = _STATES.get(channels)
        name = "" if index is None or not self.several else index
        if name == "own":
            text = "cells of its own type" if many else "cell of its own type"
        elif name == "":
            text = "cells" if many else "cell"
        else:
            named = isinstance(index, int) and 0 <= index < len(self.names) and self.names[index].strip()
            text = (many_cells if many else one_cell)(self.names[index] if named else f"type {index}")
        return f"{state} {text}" if state and not text.startswith(state) else text

    def with_probability(self, p, before=" with "):
        return "" if type(p) in (int, float) and p == 1 else f"{before}{self.probability(p)}"

    def probability(self, p) -> str:
        """``probability 0.1``; how it depends on something is told in words, not as a formula."""
        if _type_of(p) == "limit" and p.get("low") in (0, None) and p.get("high", 1) == 1:
            p = p.get("a")  # probabilities are limited to 0..1 anyway
        found = _at_least_once(p)
        if found and _type_of(found[1]) == "variable":
            return f"probability {self.value(found[0], _PRODUCT)}, tried {self.value(found[1])} times"
        if found:
            return f"probability {self.value(found[0], _PRODUCT)} for each of the {self.value(found[1]).removeprefix('the number of ')}"
        curves, factors = [], []
        for factor in _factors(p):
            (curves if _type_of(factor) in ("switch", "hill", "ramp") else factors).append(factor)
        if len(curves) != 1:
            return f"probability {self.value(p)}"
        top = " × ".join(self.value(factor, _PRODUCT) for factor in factors) or "1"
        return f"a probability that {self.curve(curves[0], top)}"

    def curve(self, block, top="1") -> str:
        """``rises from 0 to 1 as crowding here passes 0.5 (steepness 5)``, for the responses to a quantity."""
        args = _Arguments(block, BLOCKS[block["block"]])
        x, steep = self.value(args["x"]), args["steepness" if args.type == "switch" else "n"] if args.type != "ramp" else 1
        falls = isinstance(steep, (int, float)) and steep < 0
        way = f"falls from {top} to 0" if falls else f"rises from 0 to {top}"
        if args.type == "ramp":
            return f"{way} as {x} goes from {self.value(args['low'])} to {self.value(args['high'])}"
        steepness = self.labelled("steepness", steep)
        if args.type == "switch":
            return f"{way} as {x} passes {self.value(args['threshold'], _SUM)} ({steepness})"
        extra = "" if steep == 1 else f", {steepness}"
        return f"{way} with {x} (half of it at {self.value(args['half'], _SUM)}{extra})"

    def say_die(self, args):
        return f"{self.cells(args)} dies{self.with_probability(args['p'])}"

    def say_divide(self, args):
        goes = _DAUGHTER.get(args["into"])
        return f"{self.cells(args)} divides{self.with_probability(args['p'])}{f'; the daughter {goes}' if goes else ''}"

    def say_divide_or_die(self, args):
        goes = _DAUGHTER.get(args["into"])
        return (f"{self.cells(args)} divides{self.with_probability(args['p_divide'])} and dies"
                f"{self.with_probability(args['p_die'])}, both decided at once{f'; the daughter {goes}' if goes else ''}")

    def say_divide_other(self, args):
        goes = _DAUGHTER.get(args["into"])
        return (f"{self.cells(args)} divides{self.with_probability(args['p'])}; the daughter is "
                f"{with_article(self.noun(args['daughter'], many=False))}{f' and {goes}' if goes else ''}")

    def say_divide_mutate(self, args):
        changes = self.daughter_changes(args["changes"])
        text = self.say_divide(args)
        if not changes:
            return text
        return f"{text}, and {_join(changes)}" if "; the daughter" in text else \
            f"{text}; in the daughter, {_join(changes)}"

    def daughter_changes(self, items) -> list[str]:
        """What happens to the daughter of a division, one text per block."""
        changes = []
        for change in items if isinstance(items, (list, tuple)) else ():
            definition = BLOCKS.get(_type_of(change))
            if definition is None or definition["context"] != "daughter":
                continue
            args, kind = _Arguments(change, definition), definition["type"]
            if kind == "daughter_event":
                inside = self.daughter_changes(args["changes"])
                if inside:
                    changes.append(f"{self.with_probability(args['p'], 'with ').strip() or 'always'} ({_join(inside)})")
                continue
            if kind == "daughter_share":
                changes.append(f"{args['trait']} is shared: the daughter takes {self.value(args['share'], _PRODUCT)} × "
                               "that of its mother, which keeps the rest")
                continue
            text = ("it founds a new clone" if kind == "daughter_clone" else
                    f"{args['trait']} becomes {self.value(args['value'])}" if kind == "daughter_set" else
                    f"{args['trait']} {self.change(args)}")
            changes.append(text + self.with_probability(args["p"]))
        return changes

    def change(self, args):
        """``changes by …, between … and …`` for traits."""
        low, high = args["low"], args["high"]
        limits = (f", between {self.value(low)} and {self.value(high)}" if None not in (low, high) else
                  f", but not below {self.value(low)}" if low is not None else
                  f", but not above {self.value(high)}" if high is not None else "")
        return f"changes by {self.value(args['by'])}{limits}"

    def say_change_trait(self, args):
        return f"{args['trait']} of {self.cells(args)} {self.change(args)}{self.with_probability(args['p'], ', with ')}"

    def say_set_trait(self, args):
        return f"{args['trait']} of {self.cells(args)} becomes {self.value(args['value'])}{self.with_probability(args['p'])}"

    def say_add_cells(self, args):
        about = "on average " if args["how"] == "mean" else ""
        place = {"rest": "; they rest", "velocity": "; they move"}.get(args["into"], "")
        return f"{about}{self.value(args['n'])} new {self.noun(args['species'])} appear at every node{place}"

    def say_become(self, args):
        into = {"all": ", and takes a new channel", "rest": ", and rests from then on", "velocity": ", and moves from then on"}.get(
            args["into"], "")
        return (f"{self.cells(args)} becomes {with_article(self.noun(args['to'], many=False))}"
                f"{self.with_probability(args['p'])}{into}")

    def say_choose_direction(self, args):
        cues = self.cues(args["cues"])
        if not cues:
            return f"{self.cells(args)} chooses its direction at random"
        return f"{self.cells(args)} chooses its direction anew and prefers{cues}"

    def say_shuffle(self, args):
        over = {"velocity": "the velocity channels", "rest": "the rest channels"}.get(args["channels"], "all channels")
        return f"{self.noun(args['species'])} spread at random over {over}"

    def say_move(self, args):
        to = {"rest": "starts to rest", "velocity": "starts to move"}.get(args["to"], "goes to a random channel")
        return f"{self.cells(args)} {to}{self.with_probability(args['p'])}"

    def say_rest_or_move(self, args):
        chance, who = self.probability(args["p"]), self.cells({"species": args["species"], "channels": None})
        return f"{who} rests with {chance}{',' if ' that ' in chance else ''} and moves otherwise"

    def say_change_field(self, args):
        low = "" if args["low"] is None else f", but not below {self.value(args['low'])}"
        factors = _factors(args["by"])
        if type(factors[0]) in (int, float) and factors[0] < 0:  # "falls by 0.1 × ..." instead of "changes by −0.1 × ..."
            loss = [self.value(factor, _PRODUCT) for factor in (-factors[0], *factors[1:])]
            return f"{args['field']} falls by {' × '.join(loss[loss[0] == '1' and len(loss) > 1:])}{low}"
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
        if about_cells:  # say who "it" is
            condition = re.sub(r"^it ", "a cell ", re.sub(r"^its ", "a cell's ", condition))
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
        return self.way(args["vector"])

    def way(self, vector) -> str:
        """What a cell does that follows a vector: ``go towards more oxygen``."""
        definition = BLOCKS.get(_type_of(vector))
        kind = definition and definition["type"]
        args = definition and _Arguments(vector, definition)
        if kind == "scale":
            factor = args["a"]
            back = _type_of(args["vector"]) in ("density_gradient", "field_gradient", "gradient", "centre_direction")
            if back and type(factor) in (int, float) and factor < 0:
                away = self.way(args["vector"])
                away = re.sub("towards( more| higher)?", "away from", away, count=1) if "towards" in away else away.replace("away from", "towards", 1)
                return away if factor == -1 else f"{away}, weighted by {self.value(-factor)}"
            return f"{self.way(args['vector'])}, weighted by {self.value(factor)}"
        if kind == "rotate":
            return f"{self.way(args['vector'])}, turned by {self.value(args['angle'])} degrees"
        if kind == "density_gradient":
            return f"go towards more {self.noun(args['species'])}"
        if kind == "field_gradient":
            return f"go towards more {args['field']}"
        if kind == "gradient":
            if _type_of(args["value"]) == "count" and args["value"].get("where", "here") == "here":
                value = _Arguments(args["value"], BLOCKS["count"])
                return f"go towards more {self.noun(value['species'], value['channels'])}"
            return f"go towards higher {self.value(args['value'], _PRODUCT)}"
        if kind == "centre_direction":
            return "go towards the centre" if args["way"] == "towards" else "go away from the centre"
        if kind == "own_direction":
            return "keep its own direction"
        if kind == "flux":
            return f"move the way {self.noun(args['species'])} {_WHERE.get(args['where'], '')} move"
        if kind == "vector_field":
            return f"follow {args['field']}"
        return f"go along {self.the(vector)}"

    def the(self, value):
        text = self.value(value)
        return f"the {text}" if text[:1].isalpha() and not re.match(r"(its|the|a|an) ", text) else text

    def say_cue_axis(self, args):
        return f"go along the axis of {self.the(args['vector'])}, forwards or backwards"

    def say_cue_neighbours(self, args):
        if _type_of(args["value"]) == "count":
            value = _Arguments(args["value"], BLOCKS["count"])
            return f"go to neighbours with more {self.noun(value['species'], value['channels'])}"
        return f"go to neighbours with more {self.value(args['value']).removesuffix(' here')}"

    def say_cue_nematic(self, args):
        return f"line up with the {self.noun(args['species'])} at the neighbours, either way"

    def say_cue_keep(self, args):
        return "go on the way the cells of its node move"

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
        if kind == "compare":
            return f"{inner('a', _SUM)} {_COMPARISONS.get(args['op'], args['op'])} {inner('b', _SUM)}"
        if kind == "logic":
            text = f"{inner('a', _TERM)} {args['op']} {inner('b', _TERM)}"
            return f"({text})" if binding > _CONDITION else text
        if kind == "power":
            exponent = args["b"]
            if isinstance(exponent, int) and not isinstance(exponent, bool) and abs(exponent) < 100:
                return f"{inner('a', _TERM)}{str(exponent).translate(_SUPERSCRIPTS)}"
            return f"{inner('a', _TERM)}^{inner('b', _TERM)}"
        if kind == "function":
            return f"{ {'log': 'ln'}.get(args['f'], args['f']) }({inner('a')})"
        text = self.phrase(kind, args, inner)
        return f"({text.removeprefix('the ')})" if binding == _TERM and " " in text and definition["output"] != "boolean" else text

    def phrase(self, kind, args, inner):
        """The values that are words rather than formulas."""
        where = _WHERE.get(args.get("where"), "")
        if kind == "count":
            return f"the number of {self.noun(args['species'], args['channels'])} {where}"
        if kind == "own_species_is":
            return f"it is {with_article(self.noun(args['species'], many=False))}"
        if kind == "schedule":
            start = "" if args["start"] == 1 else f", from step {inner('start', _TERM)} on"
            return (f"the time step is one of the first {inner('duration', _TERM)} of every {inner('period', _TERM)}{start}")
        if kind == "own_state_is":
            return "it rests" if args["state"] == "rest" else "it moves"
        if kind == "crowding":
            return f"crowding {where}"
        if kind == "alignment":
            return f"the alignment of the {self.noun(args['species'])} {where}"
        if kind == "own_trait":
            return f"its {args['trait']}"
        if kind == "mean_trait":
            return f"the mean {args['trait']} of the cells {where}"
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
        if kind in ("switch", "hill", "ramp"):  # within a formula
            if kind == "hill":
                return f"(saturation of {inner('x')}, half at {inner('half')}" + (
                    ")" if args["n"] == 1 else f", {self.labelled('steepness', args['n'])})")
            text = self.curve({**args.block, "block": kind})
            return f"({text.replace('rises from 0 to 1', '0 to 1', 1).replace('falls from 1 to 0', '1 to 0', 1)})"
        if kind == "random_uniform":
            return f"a random number from {inner('low')} to {inner('high')}"
        if kind == "random_normal":
            return f"a random number around {inner('mean')} (spread {inner('sd')})"
        if kind == "flux":
            return f"the movement of {self.noun(args['species'])} {where}"
        if kind == "density_gradient":
            return f"the way to more {self.noun(args['species'])}"
        if kind == "field_gradient":
            return f"the way to more {args['field']}"
        if kind == "gradient":
            return f"the way to higher {self.value(args['value'], _PRODUCT)}"
        if kind == "vector_field":
            return str(args["field"])
        if kind == "centre_direction":
            return "the way to the centre" if args["way"] == "towards" else "the way out from the centre"
        if kind == "direction":
            return f"the direction ({inner('x')}, {inner('y')}, {inner('z')})"
        if kind == "scale":
            return f"{inner('a', _PRODUCT)} × {inner('vector', _PRODUCT)}"
        if kind == "add_vectors":
            return f"the sum of {inner('a')} and {inner('b')}"
        if kind == "unit":
            return f"{inner('vector')} with length 1"
        if kind == "rotate":
            return f"{inner('vector')}, turned by {inner('angle')} degrees"
        words = BLOCKS[kind]["message"]
        return re.sub(r"%(\w+)", lambda match: inner(match[1], _TERM), words)


def _factors(value, depth=0) -> list:
    """The factors of a product."""
    if _type_of(value) == "arithmetic" and value.get("op") == "*" and depth < MAX_DEPTH:
        return [*_factors(value.get("a", 1), depth + 1), *_factors(value.get("b", 1), depth + 1)]
    return [value]


def _at_least_once(value):
    """``(p, count)`` of ``1 − (1 − p)^(number of cells)``: every one of these cells has a chance p; else None."""
    def minus(block):
        if _type_of(block) == "arithmetic" and block.get("op") == "-" and block.get("a", 1) == 1:
            return block.get("b", 1)
        return None

    power = minus(value)
    if _type_of(power) != "power" or _type_of(power.get("b")) not in ("count", "variable"):
        return None
    chance = minus(power.get("a"))
    return None if chance is None else (chance, power["b"])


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
        self.type, self.block = definition["type"], block
        self._arguments = {argument["name"]: argument for argument in definition["arguments"]}

    def __getitem__(self, name):
        argument = self._arguments[name]
        value = self.block.get(name, argument["default"])
        if argument["type"] in ("field", "vector_field", "trait", "name"):
            return value if isinstance(value, str) and value else "…"
        if argument["type"] in ("number", "boolean", "vector", "statements"):
            return value
        # choices, species and channels are looked up in tables
        return value if isinstance(value, (str, int)) else None

    def get(self, name):
        return self[name] if name in self._arguments else None
