"""Rules in words: one sentence per rule of a document, with its current values, and the checks of blocks.

``describe`` never fails: a rule it does not know, or one with values that do not fit, is described by its
title and the parameters that are set.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from ..blocks.words import many_cells
from . import python_rules


def describe(operator: Mapping, document: Mapping) -> str:
    """One plain sentence about a rule, e.g. ``"Cells align with their neighbours (β = 2)."``"""
    try:
        words = _Words(document)
        if operator.get("type") == "reorientation":
            return words.combination(operator)
        name, parameters = operator["name"], dict(operator.get("parameters") or {})
        if name.startswith("blocks."):
            return _blocks_text(name, parameters, document)
        if name == python_rules.NAME:
            return python_rules.sentence(parameters)
        if name in _RULES:
            return _RULES[name](words, parameters)
        if name in _CUES:
            who = words.cells(parameters.get("species"), parameters.get("channels"))
            return f"{who} {words.cue(name, parameters.get('beta', 1.0), parameters)}."
    except Exception:  # noqa: BLE001, S110 - a sentence is a courtesy: values that do not fit are the server's to report
        pass
    return _fallback(operator)


def _fallback(operator) -> str:
    from .catalogue import RULES

    name = str(operator.get("name", "reorientation"))
    entry = RULES.get(name)
    if entry:
        return entry["summary"]
    values = [f"{key} = {_number(value)}" for key, value in (operator.get("parameters") or {}).items()
              if isinstance(value, (int, float, str)) and not isinstance(value, bool)]
    title = name.rpartition(".")[2].replace("_", " ")
    return f"{title[:1].upper()}{title[1:]}" + (f" ({', '.join(values)})." if values else ".")


def _blocks_text(name, parameters, document) -> str:
    from .. import blocks

    kind = "cue" if name == "blocks.cue" else "rule"
    text = blocks.describe(parameters.get("program") or [], parameters.get("values"), _context(document), kind)
    return text or "Nothing happens yet: this rule has no blocks."


def _context(document):
    """What the blocks need to know about the model, or None without one."""
    from .. import blocks

    if not isinstance(document, Mapping) or not isinstance(document.get("model"), Mapping):
        return None
    return blocks.model_context(document["model"], studio=document.get("studio"))


def _number(value) -> str:
    if isinstance(value, float):
        return f"{value:.4g}".replace("-", "−")
    return str(value).replace("-", "−") if isinstance(value, int) else f"“{value}”"


def _join(parts: Sequence[str], word="and") -> str:
    parts = list(parts)
    return parts[0] if len(parts) == 1 else f"{', '.join(parts[:-1])} {word} {parts[-1]}"


def _upper(text) -> str:
    return text[:1].upper() + text[1:]


# what cells do for a cue with beta > 0, with beta < 0
_CUES = {
    "random_walk": ("move at random", "move at random"),
    "polar_alignment": ("align with their neighbours", "move against their neighbours"),
    "nematic_alignment": ("align along the axis of their neighbours", "move across the axis of their neighbours"),
    "persistent_walk": ("keep their direction", "tend to turn around"),
    "aggregation": ("move towards other cells", "move away from other cells"),
    "steric_repulsion": ("avoid crowded neighbours", "move into crowded neighbours"),
    "chemotaxis": ("move towards more {field}", "move away from {field}"),
    "directed_motion": ("drift along {field}", "drift against {field}"),
    "contact_guidance": ("move along the fibres of {field}", "move across the fibres of {field}"),
    "resting_bias": ("prefer to rest", "prefer to move"),
    "resting": ("rest {p}", "rest {p}"),
}
_ALIASES = {"uniform": "random_walk", "persistent_motion": "persistent_walk", "nematic": "nematic_alignment",
            "alignment": "nematic_alignment"}
_GO_OR_REST = {"cues": [{"name": "density", "kappa": 5.0, "theta": 0.75}]}


class _Words:
    """Names of the document's cell types, and phrases for the values that rules take."""

    def __init__(self, document):
        self.state = document["model"].get("state", {})
        names = [entry.get("name") for entry in (document.get("studio") or {}).get("species", [])]
        self.n_species = 1 if self.state.get("identity_based") else int(self.state.get("n_species") or 1)
        self.names = [names[index] if index < len(names) and names[index] else f"type {index + 1}"
                      for index in range(self.n_species)]

    def species(self, value) -> str:
        """The names of the cell types, or "" for all of them."""
        if value is None or self.n_species == 1:
            return ""
        indices = [value] if isinstance(value, int) else list(value)
        return "" if len(set(indices)) == self.n_species else _join([self.names[int(index)] for index in indices])

    def many(self, value) -> str:
        """The cells of these types in the plural, "infected cells and hunters"; "" for all of them."""
        if value is None or self.n_species == 1:
            return ""
        indices = [value] if isinstance(value, int) else list(value)
        if len(set(indices)) == self.n_species:
            return ""
        names = [many_cells(self.names[int(index)]) for index in indices]
        if len(names) > 1 and all(name.endswith(" cells") for name in names):  # "resting and dead cells"
            names = [*(name.removesuffix(" cells") for name in names[:-1]), names[-1]]
        return _join(names)

    def cells(self, species=None, channels=None) -> str:
        """The subject of a sentence: "Cells", "Resting cells", "Moving tumour cells"."""
        kind = {"rest": "resting", "velocity": "moving"}.get(channels if isinstance(channels, str) else "", "")
        names = self.many(species) or "cells"
        return _upper(names if not kind or names.lower().startswith(kind) else f"{kind} {names}")

    def cue(self, name, beta, parameters, sensed=None) -> str:
        name = _ALIASES.get(name, name)
        beta = 1.0 if beta is None else beta
        phrases = _CUES.get(name)
        if phrases is None:
            title = parameters.get("title") if name == "blocks.cue" else None  # a cue from blocks has a name of its own
            text = f"follow the cue “{title or name.rpartition('.')[2].replace('_', ' ')}”"
        else:
            text = phrases[beta < 0].format(
                field=f"“{parameters.get('field', 'director')}”",
                p=self.probability(parameters.get("probability") or _GO_OR_REST) if name == "resting" else "")
        names = self.many(parameters.get("sensed_species", sensed))
        if names and name not in ("random_walk", "persistent_walk", "resting_bias", "resting"):
            text = text.replace("other cells", names) if "other cells" in text else f"{text}, sensing only {names}"
        values = [] if name in ("random_walk", "resting") else [
            f"β = {_number(beta)}" + (", no effect" if type(beta) in (int, float) and beta == 0 else "")]
        if parameters.get("trait"):
            values.append(f"times the trait “{parameters['trait']}”")
        return text + (f" ({', '.join(values)})" if values else "")

    def combination(self, operator) -> str:
        parameters, terms = operator.get("parameters") or {}, operator.get("terms") or []
        who = self.cells(parameters.get("species"), parameters.get("channels"))
        if not terms:
            return f"{who} move at random."
        if len(terms) > 1 and all(self.species(term.get("species")) for term in terms):  # every cue moves one type
            together = {}
            for term in terms:
                together.setdefault(self.many(term["species"]), []).append({**term, "species": None})
            parts = [self.combination({"terms": cues}).removesuffix(", in one decision.").rstrip(".").removeprefix("Cells")
                     for cues in together.values()]
            text = "; ".join(f"{names}{part}" for names, part in zip(together, parts))
            return f"{text[:1].upper()}{text[1:]}."
        phrases = []
        for term in terms:
            values = {**(term.get("parameters") or {}), "trait": term.get("trait")}
            text = self.cue(term["name"], term.get("beta", 1.0), values, term.get("sensed_species"))
            only = self.many(term.get("species"))
            phrases.append(f"{text} (only {only})" if only else text)
        return f"{who} {_join(phrases)}, in one decision." if len(phrases) > 1 else f"{who} {phrases[0]}."

    def probability(self, value) -> str:
        """ "with probability 0.1", for every form a probability can have."""
        if isinstance(value, bool) or value is None:
            return "never"
        if isinstance(value, (int, float)):
            return "never" if value == 0 else f"with probability {_number(value)}"
        if isinstance(value, str):
            return f"with the probability in their trait “{value}”"
        if isinstance(value, Mapping):
            return self._response(value)
        if any(isinstance(entry, Mapping) for entry in value):
            return "; ".join(f"{name} {self.probability(entry)}" for name, entry in zip(self.names, value))
        if len(set(value)) == 1:
            return self.probability(value[0])
        return "with probability " + _join([f"{_number(entry)} ({name})" for name, entry in zip(self.names, value) if entry != 0])

    def _response(self, value) -> str:
        cues = value.get("cues") or value.get("hill") or []
        if "rate" in value:
            if not cues:
                return f"with the weight {_number(value['rate'])}"
            parts = [f"{'more' if cue.get('beta', 1.0) >= 0 else 'less'} where {self.sensed(cue)} is high" for cue in cues]
            return f"{_join(parts)} (base weight {_number(value['rate'])})"
        top = value.get("max", 1.0)
        limit = f"the trait “{top}”" if isinstance(top, str) else _number(top)
        if not cues:
            return f"with probability {limit}"
        hill = "hill" in value
        responses = []
        for cue in cues:
            steepness, half = (cue.get("n", 1.0), cue.get("K")) if hill else (cue.get("kappa", 1.0), cue.get("theta", 0.0))
            responses.append((not isinstance(steepness, str) and steepness < 0, self.sensed(cue), _number(half)))
        if len(responses) == 1:
            falls, sensed, half = responses[0]
            way = f"falls from {limit} to 0" if falls else f"rises from 0 to {limit}"
            return f"with a probability that {way} with the {sensed} (half of it at {half})"
        parts = [f"the {sensed} is {'low' if falls else 'high'} (half at {half})" for falls, sensed, half in responses]
        return f"with a probability of up to {limit}, reached where {_join(parts)}"

    def sensed(self, cue) -> str:
        name = cue["name"]
        if name == "density":
            text = "density of the neighbourhood" if cue.get("scope") == "neighbourhood" else "density"
        elif name == "field":
            text = str(cue.get("field"))
        elif name == "gradient":
            text = f"steepness of {cue.get('field')}"
        elif name == "flux":
            text = "common motion"
        else:
            text = str(cue.get("trait") if name == "trait" else name.replace("_", " "))
        names = self.many(cue.get("sensed_species"))
        return f"{text} of {names}" if names else text

    def switch(self, parameters, who="Cells") -> str:
        """Rest or move by kappa and theta."""
        kappa = 5.0 if parameters.get("kappa") is None else parameters["kappa"]
        theta = 0.75 if parameters.get("theta") is None else parameters["theta"]
        where = "neighbourhood" if parameters.get("density") == "neighbourhood" else "node"
        crowded = f"when their {where} is more than {_number(100 * theta)} % full" if isinstance(theta, (int, float)) \
            else f"when their {where} is crowded"
        if isinstance(kappa, str):
            return f"{who} rest or move {crowded}, each with its own steepness “{kappa}”."
        if isinstance(kappa, (int, float)) and kappa < 0:
            return f"{who} move {crowded}, and rest otherwise (κ = {_number(kappa)})."
        values = _join([_number(entry) for entry in kappa], ",") if isinstance(kappa, (list, tuple)) else _number(kappa)
        return f"{who} rest {crowded}, and move otherwise (κ = {values})."

    def mutation(self, value) -> str:
        """What changes in a mutating cell: "the trait “r_b” changes by about 0.02, with probability 0.1"."""
        blocks = [value] if isinstance(value, Mapping) else list(value or ())
        parts = []
        for block in blocks:
            block = block if "traits" in block else {"traits": block}
            changes = [f"“{name}” {_effect(effect)}" for name, effect in (block["traits"] or {}).items()]
            when = [f"“{name}” is {_range(condition)}" for name, condition in (block.get("when") or {}).items()]
            chance = block.get("probability", 1.0)
            text = _join(changes) if changes else "nothing changes"
            if chance != 1.0:
                text += f" {self.probability(chance)}"
            parts.append(text + (f", if {_join(when)}" if when else ""))
        return "; ".join(parts)


def _range(condition) -> str:
    if isinstance(condition, (list, tuple)):
        low, high = condition
        return f"at least {_number(low)}" if high is None else f"at most {_number(high)}" if low is None else \
            f"between {_number(low)} and {_number(high)}"
    return _number(condition)


def _effect(effect) -> str:
    if isinstance(effect, (int, float)):
        return f"changes by about {_number(effect)}"
    verb = {"add": "changes by", "subtract": "falls by", "multiply": "is multiplied by", "set": "becomes"}[
        effect.get("operation", "add")]
    if "value" in effect:
        return f"{verb} {_number(effect['value'])}"
    if "scale" in effect:
        return f"{verb} about {_number(effect['scale'])}"
    return f"{verb} a random amount"


def _random_walk(words, p) -> str:
    channels, who = p.get("channels", "all"), words.cells(p.get("species"), p.get("channels"))
    if channels == "velocity":
        return f"{who} pick a new direction at random."
    return f"{who} change places at random." if channels == "rest" else f"{who} move at random."


def _birth_death(words, p) -> str:
    who = words.cells(p.get("species"), p.get("channels"))
    birth, death = p.get("birth_rate", 0.0), p.get("death_rate", 0.0)
    parts = []
    if isinstance(birth, (list, tuple)) and words.n_species == len(birth) and any(isinstance(b, Mapping) for b in birth):
        dividing = [f"{many_cells(name)} divide {words.probability(entry)}" for name, entry in zip(words.names, birth)
                    if words.probability(entry) != "never"]
        text = "; ".join(dividing) + (", less in crowded places" if p.get("crowding", True) else " while there is room")
        text += f"; {_dying(words, death)}" if words.probability(death) != "never" else ""
        return f"{text[:1].upper()}{text[1:]}." if dividing else f"{who} do not divide."
    if birth != 0:
        parts.append(f"divide {words.probability(birth)}" + (", less in crowded places" if p.get("crowding", True) else
                                                             " while there is room"))
    if death != 0:
        parts.append(f"die {words.probability(death)}")
    text = f"{who} {(', and ' if ',' in parts[0] else ' and ').join(parts)}" if parts else f"{who} neither divide nor die"
    if p.get("mutation") and birth != 0:
        text += f"; in daughters, {words.mutation(p['mutation'])}"
    return text + "."


def _dying(words, value) -> str:
    """"necrotic cells die with probability 0.01": who dies, if it is one type only."""
    if isinstance(value, (list, tuple)) and len(value) == words.n_species:
        mortal = [index for index, entry in enumerate(value) if entry != 0]
        if len(mortal) == 1:
            return f"{words.many(mortal[0]) or 'cells'} die {words.probability(value[mortal[0]])}"
    chance = words.probability(value)
    return "cells never die" if chance == "never" else f"cells die {chance}"


def _growth(words, p) -> str:
    text = f"Resting cells divide {words.probability(p.get('r_b', 0.2))}; {_dying(words, p.get('r_d', 0.01))}"
    if p.get("r_d_resting") is not None:
        text += f", resting ones {words.probability(p['r_d_resting'])}"
    if p.get("mutation"):
        text += f"; in daughters, {words.mutation(p['mutation'])}"
    return text + "."


def _go_or_rest(words, p) -> str:
    who = words.cells(p.get("species"))
    if p.get("probability") is not None:
        return f"{who} rest {words.probability(p['probability'])}, and move otherwise."
    return words.switch(p, who)


def _phenotype_switch(words, p) -> str:
    parts = []
    for a, row in enumerate(p["rates"]):
        for b, rate in enumerate(row):
            if a != b and rate != 0:
                parts.append(f"{many_cells(words.names[a])} become {many_cells(words.names[b])} {words.probability(rate)}")
    return _upper("; ".join(parts)) + "." if parts else "No cell changes its type yet: all probabilities are 0."


def _pde(words, p) -> str:
    field, parts = p.get("field"), []
    if p.get("diffusion"):
        parts.append(f"spreads (D = {_number(p['diffusion'])})")
    if p.get("decay"):
        parts.append(f"decays ({_number(p['decay'])} per step)")
    if p.get("advection"):
        parts.append("is carried by a flow")
    if p.get("production"):
        supply = p["production"]
        parts.append(f"is supplied from the map “{supply}”" if isinstance(supply, str) else
                     f"is supplied everywhere ({_number(supply)} per step)")
    if p.get("reactions"):
        parts.append("reacts")
    text = f"“{field}” {_join(parts)}" if parts else f"“{field}” stays in place"
    for term in p.get("cells") or ():
        kind = "production" if "production" in term else "uptake"
        who = words.cells(term.get("species"), term.get("channels"))
        rate = term[kind]
        amount = f"the amount in their trait “{rate}”" if isinstance(rate, str) else f"{_number(rate)}"
        text += f"; {who[:1].lower()}{who[1:]} {'release it' if kind == 'production' else 'take it up'} ({amount} each)"
    if p.get("solver") == "steady":
        text += ". It is always in balance with the cells"
    return text + "."


def _trait_switch(words, p) -> str:
    return f"In every step, {words.mutation(p['switch'])}."


_RULES = {
    "random_walk": _random_walk, "birth_death": _birth_death, "go_or_grow.growth": _growth, "go_or_rest": _go_or_rest,
    "phenotype_switch": _phenotype_switch, "pde": _pde, "trait_switch": _trait_switch,
    "go_or_grow.switch": lambda words, p: words.switch(p, f"Cells change between {many_cells(words.names[0])} and "
                                                       f"{many_cells(words.names[-1])}: they"),
    "excitable_medium": lambda words, p: ("Moving cells excite their surroundings, resting cells hold the wave back "
                                          f"(α = {_number(p.get('alpha', 1.0))}, β = {_number(p.get('beta', 0.05))})."),
    "custom.rest_or_align": lambda words, p: (f"Cells align with their neighbours (β = {_number(p.get('beta', 2.0))}) or "
                                              f"rest (α = {_number(p.get('alpha', 2.0))})."),
    "birthdeath_discrete": lambda words, p: (f"Cells divide and die (d = {_number(p.get('r_d', 0.02))}); daughters divide "
                                             f"faster or slower by {_number(p.get('drb', 0.01))} with probability "
                                             f"{_number(p.get('pmut', 0.1))}."),
    "go_or_grow_kappa": lambda words, p: (f"Resting cells divide {words.probability(p.get('r_b', 0.2))}; when cells rest is "
                                          f"inherited, κ changes by about {_number(p.get('kappa_std', 0.2))}."),
}

# ------------------------------------------------------------------ blocks

def check(payload: Mapping) -> dict:
    """``POST /api/blocks/check``: the issues of a program, its text and its Python."""
    from .. import blocks

    return blocks.check(payload.get("program") or [], "cue" if payload.get("kind") == "cue" else "rule",
                        values=payload.get("values") or {}, context=_context(payload.get("document")),
                        title=payload.get("title") or "", ranges=payload.get("ranges"))
