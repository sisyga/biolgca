"""The network of a model: cell types and fields as nodes, what they do to each other in its rules as links.

``network(document)`` gives, for the view of the same name::

    {"nodes": [{"id": "cells:0", "kind": "cells", "index": 0, "name": "prey",
                "does": [{"text": "divide", "group": "growth", "rule": "r0", "off": False}]},
               {"id": "field:oxygen", "kind": "field", "name": "oxygen", "vector": False, "does": [...]}],
     "links": [{"from": "field:oxygen", "to": "cells:0", "text": "promotes division", "group": "growth",
                "kind": "influence", "sign": 1, "rule": "r0", "off": False}]}

An influence on how many cells change their type has ``into``, the cell type that they become: it acts on the change
from ``to`` into that one.

A ``change`` turns, makes or uses up what is at its end; an ``influence`` changes what the cells there do. ``sign``
is 1 if more at the beginning means more of it, -1 if less, 0 if it depends. What a node does without another one
(divide, die, spread, respond to all cells alike) is in ``does``. ``off``: a parameter is 0, so that nothing happens
now. Like ``describe``, it never fails: a rule that it cannot read is named by its title at the nodes it is about.
"""

from __future__ import annotations

from collections.abc import Mapping

ALL = "all"  # every cell type alike

# what the source of a link does: [more of it, less of it]; None: said by the code
_VERBS = {
    "attract": ("attract", "repel"), "align": ("align", "turn around"), "axis": ("align", "turn sideways"),
    "push": ("push away", "draw in"), "carry": ("carry along", "drive back"), "guide": ("guide", "turn sideways"),
    "divide": ("promote division", "hold back division"), "die": ("kill", "protect"),
    "rest": ("make rest", "make move"), "arrive": ("bring in cells", "keep out cells"),
    "trait": ("change traits", "change traits"), "become": ("trigger", "hold back"),
}
# the same, said by the cells that respond to all cells alike
_CROWD = {
    "attract": ("gather", "keep apart"), "align": ("align with all", "turn against all"), "axis": ("align with all", "cross all"),
    "push": ("avoid crowds", "seek crowds"), "divide": ("divide more in a crowd", "divide less in a crowd"),
    "die": ("die in a crowd", "die when alone"), "rest": ("rest in a crowd", "move in a crowd"),
    "arrive": ("arrive in a crowd", "arrive where it is empty"), "trait": ("change traits in a crowd", "change traits when alone"),
}
_VERB_ENDINGS = {"carry along": "carries along", "push away": "pushes away"}
_CUES = {  # cue -> (verb, group); what it needs: cells that are sensed, or a field
    "polar_alignment": "align", "nematic_alignment": "axis", "nematic": "axis", "alignment": "axis", "aggregation": "attract",
    "steric_repulsion": "push", "evolution_modes.contact_inhibition": "push", "jamming.pressure": "push",
    "jamming.adhesion": "attract", "chemotaxis": "attract", "directed_motion": "carry", "contact_guidance": "guide",
    "jamming.confinement": "rest",
}
_FIELD_CUES = {"chemotaxis": "signal", "directed_motion": "director", "contact_guidance": "director", "jamming.confinement": "ecm"}
_ALONE = {"random_walk": ("move at random",) * 2, "uniform": ("move at random",) * 2,
          "persistent_walk": ("keep their direction", "tend to turn around"),
          "persistent_motion": ("keep their direction", "tend to turn around"),
          "resting_bias": ("prefer to rest", "prefer to move")}


def network(document: Mapping) -> dict:
    """Nodes and links of the model of a Studio document."""
    operators = document["model"]["dynamics"]["operators"]
    built = _Network(document)
    for operator in operators:
        if operator.get("_muted"):
            continue
        before = built.size
        try:
            built.read(operator)
        except Exception:  # noqa: BLE001 - values that do not fit are reported where they are written
            built.unknown(operator)
        else:
            if built.size == before:
                built.unknown(operator)
    return {"nodes": list(built.nodes.values()), "links": built.links}


def _sign(value) -> int:
    """1 or -1; a trait or a parameter by name counts as positive."""
    return (value > 0) - (value < 0) if isinstance(value, (int, float)) and not isinstance(value, bool) else 1


class _Network:
    def __init__(self, document):
        from ..blocks import model_context

        state = document["model"].get("state") or {}
        names = [entry.get("name") for entry in (document.get("studio") or {}).get("species") or []]
        count = 1 if state.get("identity_based") else int(state.get("n_species") or 1)
        fields = model_context(document["model"], studio=document.get("studio"))["fields"]
        self.types = list(range(count))
        self.nodes = {f"cells:{index}": {
            "id": f"cells:{index}", "kind": "cells", "index": index, "does": [],
            "name": names[index] if index < len(names) and names[index] else "cells" if count == 1 else f"type {index + 1}"}
            for index in self.types}
        self.nodes |= {f"field:{name}": {"id": f"field:{name}", "kind": "field", "name": name, "vector": kind == "vector",
                                         "does": []} for name, kind in fields.items()}
        self.links: list[dict] = []
        self.size = 0  # grows with everything that is said, also if it was said before
        self.rule = None

    # ------------------------------------------------------------ what is said

    def acting(self, species) -> list[int]:
        if species is None:
            return self.types
        chosen = [species] if isinstance(species, int) else list(species)
        return [int(index) for index in chosen if int(index) in self.types]

    def does(self, node, text, group, off=False) -> None:
        self.size += 1
        entries = self.nodes[node]["does"] if node in self.nodes else []
        entry = {"text": text, "group": group, "rule": self.rule, "off": bool(off)}
        if entry not in entries:
            entries.append(entry)

    def link(self, source, target, text, group, kind="influence", sign=1, off=False, into=None) -> None:
        self.size += 1
        if source not in self.nodes or target not in self.nodes:
            return
        entry = {"from": source, "to": target, "text": text, "group": group, "kind": kind, "sign": sign,
                 "rule": self.rule, "off": bool(off)}
        if into is not None:
            entry["into"] = f"cells:{int(into)}"
        if entry not in self.links:
            self.links.append(entry)

    def influence(self, source, target, verb, group, sign=1, off=False, into=None) -> None:
        """``source`` (a node or ALL) changes what the cells of type ``target`` do. ``into``: the type that they become."""
        less = sign < 0
        node = f"cells:{target}"
        if source == ALL and not (len(self.types) == 1 and group == "movement" and verb in ("attract", "align", "axis", "push")):
            text = (f"become {self.name(into)} {'when alone' if less else 'in a crowd'}" if verb == "become" else _CROWD[verb][less])
            self.does(node, text, group, off)
            return
        source = "cells:0" if source == ALL else source
        text = _VERBS[verb][less]
        if source.startswith("field:"):  # "signal attracts", but "hunters attract"
            first, _, rest = text.partition(" ")
            text = _VERB_ENDINGS.get(text, f"{first}s {rest}".strip())
        if sign == 0:
            text = f"{text} or not"
        self.link(source, node, text, group, sign=sign, off=off, into=into)

    def name(self, index) -> str:
        return self.nodes[f"cells:{int(index)}"]["name"]

    def unknown(self, operator) -> None:
        """A rule without a reading of its own: its title, at the fields that it names, or at its cells."""
        from .catalogue import RULES

        self.rule = operator.get("_id")
        name = str(operator.get("name", "reorientation"))
        entry, parameters = RULES.get(name) or {}, operator.get("parameters")
        parameters = parameters if isinstance(parameters, Mapping) else {}
        title = str(operator.get("_label") or parameters.get("title") or entry.get("title")
                    or name.rpartition(".")[2].replace("_", " "))
        title = title[:1].lower() + title[1:]
        group = entry.get("group") if entry.get("group") in ("movement", "growth", "switching", "fields", "evolution") else "custom"
        try:
            cells = self.acting(parameters.get("species"))
        except (TypeError, ValueError):
            cells = self.types
        fields = [value for value in parameters.values() if isinstance(value, str) and f"field:{value}" in self.nodes]
        for index in cells:
            for field in fields:
                self.link(f"field:{field}", f"cells:{index}", title, group, sign=0)
            if not fields:
                self.does(f"cells:{index}", title, group)

    # ------------------------------------------------------------------ rules

    def read(self, operator) -> None:
        self.rule = operator.get("_id")
        parameters = {key: value for key, value in (operator.get("parameters") or {}).items() if value is not None}
        name = operator.get("name", "")
        if operator.get("type") == "reorientation":
            everyone = parameters.get("species")
            for term in operator.get("terms") or []:
                values = {**(term.get("parameters") or {}), "sensed_species": term.get("sensed_species")}
                own = term.get("species")
                self.cue(term["name"], term.get("beta", 1.0), values, self.acting(everyone if own is None else own))
            if not operator.get("terms"):
                self.alone("move at random", "movement", self.acting(everyone))
        elif name.startswith("blocks."):
            _Program(self, parameters).read(parameters.get("program") or [])
        elif name in _CUES or name in _ALONE or name == "resting":
            self.cue(name, parameters.get("beta", 1.0), parameters, self.acting(parameters.get("species")))
        elif name in _READERS:
            _READERS[name](self, parameters)

    def alone(self, text, group, cells, off=False) -> None:
        for index in cells:
            self.does(f"cells:{index}", text, group, off)

    def cue(self, name, beta, parameters, cells) -> None:
        sign = _sign(1.0 if beta is None else beta)
        off = sign == 0
        if name in _ALONE:
            self.alone(_ALONE[name][sign < 0], "movement", cells, off)
        elif name == "resting":
            self.chance(parameters.get("probability"), "rest", "movement", cells)
        elif name in _FIELD_CUES:
            field = parameters.get("field") or _FIELD_CUES[name]
            for index in cells:
                self.influence(f"field:{field}", index, _CUES[name], "movement", sign or 1, off)
        elif name in _CUES:
            sensed = parameters.get("sensed_species")
            whole = sensed is None or len(self.acting(sensed)) == len(self.types)
            for index in cells:
                for source in [ALL] if whole else [f"cells:{other}" for other in self.acting(sensed)]:
                    self.influence(source, index, _CUES[name], "movement", sign or 1, off)
        elif name == "blocks.cue":
            _Program(self, parameters, cells).read(parameters.get("program") or [])
        else:
            title = str(parameters.get("title") or name.rpartition(".")[2].replace("_", " "))
            self.alone(f"follow “{title}”", "movement", cells, off)

    def chance(self, value, verb, group, cells, into=None) -> bool:
        """What raises and lowers a probability, in any of its forms, of every one of these types."""
        any_cues = False
        for index in cells:
            entry = value[index] if isinstance(value, (list, tuple)) and index < len(value) else value
            if not isinstance(entry, Mapping):
                continue
            hill = "hill" in entry
            for cue in entry.get("cues") or entry.get("hill") or []:
                any_cues = True
                steepness = cue.get("n", 1.0) if hill else cue.get("beta", 1.0) if "rate" in entry else cue.get("kappa", 1.0)
                if cue["name"] in ("field", "gradient"):
                    sources = [f"field:{cue.get('field')}"]
                elif cue["name"] == "trait":
                    continue
                else:
                    sensed = cue.get("sensed_species")
                    whole = sensed is None or len(self.acting(sensed)) == len(self.types)
                    sources = [ALL] if whole else [f"cells:{other}" for other in self.acting(sensed)]
                for source in sources:
                    self.influence(source, index, verb, group, _sign(steepness) or 1, _sign(steepness) == 0, into)
        return any_cues

    def happens(self, value, index) -> bool:
        """Whether a probability can be more than 0 for this type."""
        entry = value[index] if isinstance(value, (list, tuple)) and index < len(value) else value
        if isinstance(entry, Mapping):
            return entry.get("max", entry.get("rate", 1.0)) != 0
        return entry not in (0, None, False)

    def birth_death(self, p) -> None:
        birth, death = p.get("birth_rate", 0.0), p.get("death_rate", 0.0)
        cells = self.acting(p.get("species"))
        for index in cells:
            if self.happens(birth, index):
                self.does(f"cells:{index}", "divide, less in a crowd" if p.get("crowding", True) else "divide", "growth")
                self.chance(birth, "divide", "growth", [index])
                if p.get("mutation"):
                    self.does(f"cells:{index}", "mutate", "evolution")
            if self.happens(death, index):
                self.does(f"cells:{index}", "die", "growth")
                self.chance(death, "die", "growth", [index])
        if self.size == 0 or not any(self.happens(rate, index) for rate in (birth, death) for index in cells):
            self.alone("divide", "growth", cells, off=True)

    def growth(self, p) -> None:
        resting = self.types[-1]
        if p.get("r_b", 0.2) != 0:
            self.does(f"cells:{resting}", "divide" if len(self.types) > 1 else "divide while resting", "growth")
            self.chance(p.get("r_b"), "divide", "growth", [resting])
            if p.get("mutation"):
                self.does(f"cells:{resting}", "mutate", "evolution")
        for index in self.types:
            if self.happens(p.get("r_d", 0.01), index):
                self.does(f"cells:{index}", "die", "growth")
        self.chance(p.get("r_d"), "die", "growth", self.types)

    def go_or_rest(self, p) -> None:
        cells = self.acting(p.get("species"))
        if "probability" in p:
            self.alone("rest or move", "switching", cells)
            self.chance(p["probability"], "rest", "switching", cells)
        else:
            sign = _sign(p.get("kappa", 5.0))
            self.alone(_CROWD["rest"][sign < 0], "switching", cells, off=sign == 0)

    def switch(self, p) -> None:
        kappa = p.get("kappa", 5.0)
        sign = _sign(kappa[0] if isinstance(kappa, (list, tuple)) else kappa)
        moving, resting = self.types[0], self.types[-1]
        for start, end, way in ((moving, resting, sign), (resting, moving, -sign)):
            self.link(f"cells:{start}", f"cells:{end}", "in a crowd" if way > 0 else "when alone" if way < 0 else "at random",
                      "switching", "change")

    def phenotype_switch(self, p) -> None:
        for start, row in enumerate(p["rates"]):
            for end, rate in enumerate(row):
                if start != end and rate != 0:
                    self.link(f"cells:{start}", f"cells:{end}", "become", "switching", "change")
                    self.chance([rate if index == start else 0 for index in self.types], "become", "switching", [start], end)

    def pde(self, p) -> None:
        field = f"field:{p.get('field')}"
        for key, text in (("diffusion", "spreads"), ("decay", "decays"), ("advection", "flows"), ("production", "is supplied"),
                          ("reactions", "reacts")):
            if p.get(key):
                self.does(field, text, "fields")
        for reaction in p.get("reactions") or ():
            if isinstance(reaction, Mapping) and str(reaction.get("name")) == "tumour_spheroid.medium":
                self.link(f"field:{(reaction.get('parameters') or {}).get('field', 'medium')}", field, "supplies", "fields", "change")
        for term in p.get("cells") or ():
            uptake = "uptake" in term
            rate = term["uptake" if uptake else "production"]
            for index in self.acting(term.get("species")):
                self.link(f"cells:{index}", field, "use up" if uptake else "release", "fields", "change",
                          -1 if uptake else 1, off=rate == 0)
        self.size += 1

    def excitable(self, p) -> None:
        if len(self.types) == 1:
            self.does("cells:0", "excite each other, then hold back", "custom")
            return
        self.link("cells:1", "cells:0", "excite", "custom", sign=1)
        self.link("cells:0", "cells:1", "hold back", "custom", sign=-1)
        self.link("cells:1", "cells:1", "excite", "custom", sign=1)

    def rest_or_align(self, p) -> None:
        for index in self.types:
            self.influence(ALL, index, "align", "movement", _sign(p.get("beta", 2.0)) or 1)
            self.does(f"cells:{index}", "rest", "movement")

    def traits(self, p) -> None:
        self.alone("change traits", "evolution", self.types)
        entries = p.get("switch")
        for entry in [entries] if isinstance(entries, Mapping) else entries or []:
            self.chance(entry.get("probability"), "trait", "evolution", self.types)

    def stir(self, p) -> None:
        self.does(f"field:{p.get('field', 'medium')}", "stays mixed", "fields")

    def degradation(self, p) -> None:
        for index in self.types:
            self.link(f"cells:{index}", f"field:{p.get('field', 'ecm')}", "break down", "fields", "change", -1)


_READERS = {"birth_death": _Network.birth_death, "go_or_grow.growth": _Network.growth, "go_or_rest": _Network.go_or_rest,
            "go_or_grow.switch": _Network.switch, "phenotype_switch": _Network.phenotype_switch, "pde": _Network.pde,
            "trait_switch": _Network.traits, "excitable_medium": _Network.excitable,
            "custom.rest_or_align": _Network.rest_or_align, "jamming.degradation": _Network.degradation,
            "tumour_spheroid.stir": _Network.stir}


# ------------------------------------------------------------------------ blocks

_CELLS = {"count", "alignment", "flux", "density_gradient"}   # values that sense the cells of a type, or of all
_CROWDING = {"crowding", "mean_trait"}
_FIELDS = {"field", "field_gradient", "vector_field"}
_COMPARED = {">": 1, ">=": 1, "<": -1, "<=": -1, "==": 0, "!=": 0}


class _Program:
    """The statements of a rule or cue from blocks. A value is read as ``{source: sign}``, by the way it goes with each."""

    def __init__(self, network, parameters, cells=None):
        self.net, self.given = network, parameters.get("values") or {}
        self.cells = network.types if cells is None else cells
        self.kept: dict[str, dict] = {}  # what "remember" stored

    def read(self, statements, around=None) -> None:
        for block in statements or []:
            kind = block.get("block")
            reader = getattr(self, "do_" + str(kind), None)
            if reader:
                reader(block, around or {})
            elif kind in ("divide", "divide_mutate"):
                self.event(block, around, "divide", "divide", block.get("p"))
                if kind == "divide_mutate":
                    self.net.alone("mutate", "evolution", self.acting(block))
            elif kind in ("change_trait", "set_trait"):
                self.event(block, around, "change traits", "trait", block.get("p"), "evolution")

    # -- values

    def constant(self, value):
        """The number that a value always has now, or None."""
        if isinstance(value, bool):
            return float(value)
        if isinstance(value, (int, float)):
            return float(value)
        if not isinstance(value, Mapping):
            return None
        kind = value.get("block")
        if kind == "parameter":
            number = self.given.get(value.get("name"))
            return float(number) if isinstance(number, (int, float)) else None
        if kind == "arithmetic":
            a, b = self.constant(value.get("a")), self.constant(value.get("b"))
            if value.get("op") == "*" and 0 in (a, b):
                return 0.0
            if a is None or b is None:
                return None
            return {"+": a + b, "-": a - b, "*": a * b}.get(value.get("op"), a / b if b else None)
        if kind == "limit" and self.constant(value.get("a")) == 0 and self.constant(value.get("low")) == 0:
            return 0.0
        return None

    def way(self, value) -> dict:
        """The sources of a value, with 1 if it grows with them, -1 if it falls, 0 if it depends."""
        if not isinstance(value, Mapping):
            return {}
        kind = value.get("block")
        if kind in _CELLS:
            species = value.get("species")
            return {ALL if species is None or len(self.net.types) == 1 else f"cells:{int(species)}": 1}
        if kind in _CROWDING:
            return {ALL: 1}
        if kind in _FIELDS:
            return {f"field:{value.get('field')}": 1}
        if kind == "variable":
            return self.kept.get(value.get("name"), {})
        if kind == "arithmetic":
            a, b = self.way(value.get("a")), self.way(value.get("b"))
            op = value.get("op")
            if op in ("*", "/"):
                a = _times(a, _sign_of(self.constant(value.get("b"))))
                b = _times(b, _sign_of(self.constant(value.get("a"))))
            return _both(a, _times(b, -1) if op in ("-", "/") else b)
        if kind == "compare":
            sign = _COMPARED.get(value.get("op"), 0)
            return _both(_times(self.way(value.get("a")), sign), _times(self.way(value.get("b")), -sign))
        if kind == "not":
            return _times(self.way(value.get("a")), -1)
        if kind == "switch":
            return _both(_times(self.way(value.get("x")), _sign_of(self.constant(value.get("steepness")))),
                         _times(self.way(value.get("threshold")), -1))
        if kind == "hill":
            return _both(_times(self.way(value.get("x")), _sign_of(self.constant(value.get("n")))),
                         _times(self.way(value.get("half")), -1))
        if kind == "scale":
            return _both(_times(self.way(value.get("vector")), _sign_of(self.constant(value.get("a")))),
                         _times(self.way(value.get("a")), 0))
        if kind == "choose":
            return _both(_both(self.way(value.get("a")), self.way(value.get("b"))), _times(self.way(value.get("condition")), 0))
        found: dict = {}
        turned = kind in ("rotate", "direction_match")
        for part in value.values():
            found = _both(found, _times(self.way(part), 0) if turned else self.way(part))
        return found

    # -- statements

    def acting(self, block) -> list[int]:
        species = block.get("species")
        return self.cells if species is None else self.net.acting(species)

    def event(self, block, around, text, verb, value, group="growth", into=None) -> None:
        """Something that cells do with a probability: ``text`` at their node, and what raises or lowers it."""
        ways, off = _both(self.way(value), around or {}), self.constant(value) == 0
        if verb == "rest" and ways.get(ALL):  # "rest in a crowd" says it all
            text = ""
        for index in self.acting(block):
            crowd = verb == "divide" and ways.get(ALL) == -1
            if text:
                self.net.does(f"cells:{index}", f"{text}, less in a crowd" if crowd else text, group, off)
            for source, sign in ways.items():
                if source == ALL and crowd or source == f"cells:{index}" and verb == "die" and sign == 0:
                    continue
                self.net.influence(source, index, verb, group, sign, off, into)

    def do_if(self, block, around) -> None:
        ways = self.way(block.get("condition"))
        self.read(block.get("then"), _both(around, ways))
        self.read(block.get("otherwise"), _both(around, _times(ways, -1)))

    def do_remember(self, block, around) -> None:
        self.kept[block.get("name")] = self.way(block.get("value"))

    def do_die(self, block, around) -> None:
        self.event(block, around, "die", "die", block.get("p"))

    def do_divide_or_die(self, block, around) -> None:
        self.event(block, around, "divide", "divide", block.get("p_divide"))
        self.event(block, around, "die", "die", block.get("p_die"))

    def do_divide_other(self, block, around) -> None:
        off = self.constant(block.get("p")) == 0
        for index in self.acting(block):
            self.net.link(f"cells:{index}", f"cells:{int(block.get('daughter') or 0)}", "give birth to", "growth", "change", off=off)
        self.event(block, around, "", "divide", block.get("p"))

    def do_add_cells(self, block, around) -> None:
        self.event({**block, "species": block.get("species") or 0}, around, "arrive", "arrive", block.get("n"))

    def do_become(self, block, around) -> None:
        to, off = int(block.get("to") if block.get("to") is not None else 1), self.constant(block.get("p")) == 0
        for index in self.acting(block):
            if index != to:
                self.net.link(f"cells:{index}", f"cells:{to}", "become", "switching", "change", off=off)
                self.event({"species": index}, around, "", "become", block.get("p"), "switching", to)

    def do_shuffle(self, block, around) -> None:
        self.net.alone("move at random", "movement", self.acting(block))

    def do_move(self, block, around) -> None:
        rest = block.get("to") == "rest"
        ways = self.way(block.get("p"))
        self.net.alone("stop" if rest else "start to move", "movement", self.acting(block), self.constant(block.get("p")) == 0)
        for index in self.acting(block):
            for source, sign in _both(ways if rest else _times(ways, -1), around if rest else _times(around, -1)).items():
                self.net.influence(source, index, "rest", "movement", sign)

    def do_rest_or_move(self, block, around) -> None:
        self.event(block, around, "rest or move", "rest", block.get("p"), "movement")

    def do_choose_direction(self, block, around) -> None:
        if not block.get("cues"):
            self.do_shuffle(block, around)
        for cue in block.get("cues") or []:
            self.cue(cue, self.acting(block))

    def cue(self, cue, cells) -> None:
        kind, strength = cue.get("block"), self.constant(cue.get("strength"))
        sign, off = _sign_of(strength), strength == 0
        if kind == "cue_keep":
            self.net.alone("tend to turn around" if sign < 0 else "keep their direction", "movement", cells, off)
        elif kind == "cue_rest":
            self.net.alone("prefer to move" if sign < 0 else "prefer to rest", "movement", cells, off)
        elif kind == "cue_nematic":
            species = cue.get("species")
            self.follow({ALL if species is None else f"cells:{int(species)}": 1}, cells, "axis", sign, off)
        else:
            sensed = cue.get("value") if kind == "cue_neighbours" else cue.get("vector")
            inner = _kinds(sensed)
            verb = "guide" if kind == "cue_axis" else "align" if inner & {"flux"} else "carry" if inner & {"vector_field"} else "attract"
            ways = self.way(sensed)
            if ways:
                self.follow(ways, cells, verb, sign, off)
            else:
                text = {"centre_direction": "head for the middle", "own_direction": "keep their direction"}
                self.net.alone(next((text[name] for name in text if name in inner), "drift in one direction"), "movement", cells, off)
        for source, way in self.way(cue.get("strength")).items():  # how strongly they respond depends on this
            for index in cells:
                if source != ALL:
                    self.net.link(source, f"cells:{index}", "sets how strongly they respond", "movement", sign=way)

    def follow(self, ways, cells, verb, sign, off) -> None:
        for source, way in ways.items():
            for index in cells:
                usual = "attract" if source.startswith("field:") and verb == "align" else verb
                if source == ALL and usual in ("carry", "guide"):
                    usual = "axis" if usual == "guide" else "align"
                self.net.influence(source, index, usual, "movement", way * sign, off)

    do_cue_along = do_cue_axis = do_cue_neighbours = do_cue_nematic = do_cue_keep = do_cue_rest = (
        lambda self, block, around: self.cue(block, self.cells))

    def field_change(self, block, around, value) -> None:
        field, group = f"field:{block.get('field')}", "fields"
        ways, off = _both(self.way(value), around), self.constant(value) == 0
        for source, sign in ways.items():
            for start in [f"cells:{index}" for index in self.cells] if source == ALL else [source]:
                text = "changes with itself" if start == field else ("release" if sign > 0 else "use up" if sign < 0 else "change")
                if start == field:
                    self.net.does(field, text, group, off)
                else:
                    text = {"release": "raises", "use up": "lowers", "change": "changes"}[text] if start.startswith("field:") else text
                    self.net.link(start, field, text, group, "change", sign, off)
        if not ways:
            self.net.does(field, "changes", group, off)

    def do_change_field(self, block, around) -> None:
        self.field_change(block, around, block.get("by"))

    def do_set_field(self, block, around) -> None:
        self.field_change(block, around, block.get("value"))


def _sign_of(number) -> int:
    return 1 if number is None else (number > 0) - (number < 0) or 1


def _times(ways, sign) -> dict:
    return {source: way * sign for source, way in ways.items()}


def _both(first, second) -> dict:
    """Two influences together: 0 for a source whose ways contradict each other."""
    joined = dict(first)
    for source, way in second.items():
        joined[source] = way if joined.get(source, way) == way else 0
    return joined


def _kinds(value) -> set:
    if not isinstance(value, Mapping):
        return set()
    return {value.get("block")}.union(*(_kinds(part) for part in value.values()))
