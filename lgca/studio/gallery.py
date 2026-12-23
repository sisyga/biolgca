"""The examples of the gallery: models made for Studio, the library's examples and the published models.

- *Start here*: documents in ``examples/*.json``. Next to the model they hold ``gallery``: the question that
  the model answers, its level and its place in the list.
- *More examples*: the models of :mod:`lgca.examples`, with a view, names of the cell types and notes.
- *Published models*: the entries of :mod:`lgca.zoo`, with the reference and the paper's parameters.
"""

from __future__ import annotations

import copy
import json
from functools import lru_cache
from pathlib import Path

from . import documents

__all__ = ["document", "gallery", "load"]

START, LIBRARY, PUBLISHED = "Start here", "More examples", "Published models"
FOLDER = Path(__file__).with_name("examples")

_GREEN, _RED, _BLUE, _YELLOW, _GREY = "#3ddc84", "#ff5d73", "#5aa2ff", "#ffc845", "#8b98a5"


def _types(*pairs):
    return [{"name": name, "color": color} for name, color in pairs]


# title, question, level, view, notes and the names of the cell types of the library's examples
EXAMPLES = {
    "random_walk": {
        "title": "Random walk", "level": "beginner", "view": {"mode": "cells"},
        "question": "What do cells do when nothing guides them?",
        "notes": "Every cell picks a random direction in every step. The cells are spread evenly from the start, "
                 "and they stay so.\n\nTry:\n- Setup > Rest channels: 4. Half of the channels are now for resting.\n"
                 "- Take the tool “Look at a node” and click a node: what happens to its cells in one step?\n- Paint a dense spot with the brush and watch it "
                 "dissolve."},
    "alignment": {
        "title": "Streams of aligned cells", "level": "beginner", "view": {"mode": "flux"},
        "question": "How do cells that copy their neighbours form streams?",
        "notes": "Cells turn towards the direction in which their neighbours move. The colour shows the direction. "
                 "The walls reflect the cells, so the streams bend along them.\n\nTry:\n- Strength β = 0.3: too weak, "
                 "no streams.\n- Setup > At the edges > Periodic: without walls one large stream can win."},
    "aggregation": {
        "title": "Clusters on a square lattice", "level": "beginner", "view": {"mode": "density"},
        "question": "How do clusters grow when cells prefer company?",
        "notes": "Cells move towards nodes with more cells and pause there: this lattice has rest channels.\n\n"
                 "Try:\n- Strength β = 0.3: do clusters still form?\n- Setup > Rest channels: 0. Cells can no longer "
                 "stay where they are."},
    "nematic_interaction": {
        "title": "Lanes with traffic both ways", "level": "intermediate",
        "view": {"mode": "cells", "colouring": "direction"},
        "question": "What if cells share an axis but not a direction?",
        "notes": "Cells align with the axis of their neighbours and do not care about forwards or backwards, like "
                 "elongated cells that glide along each other.\n\nTry:\n- Replace the rule by “Align with "
                 "neighbours”: lanes in both directions turn into a stream in one direction.\n"
                 "- Strength β = 0.5: when do the lanes dissolve?"},
    "chemotaxis": {
        "title": "Climbing a gradient", "level": "beginner",
        "view": {"mode": "cells", "field": "signal", "overlay": "field"},
        "question": "How does a signal that rises to one side guide cells?",
        "notes": "The signal rises from left to right. Cells sense the slope at their node and tend to follow it, "
                 "until they collect at the right wall.\n\nTry:\n- Strength β = 0.2: a weak bias is hard to see in one "
                 "cell, but the crowd still drifts.\n- Strength β = -2: the signal repels the cells."},
    "persistent_movement": {
        "title": "One cell that keeps its direction", "level": "beginner", "view": {"mode": "cells"},
        "question": "What does the path of a cell with a memory look like?",
        "notes": "A single cell runs straight on and turns only now and then. At the wall it is reflected.\n\n"
                 "Try:\n- Strength β = 1: it turns often.\n- Strength β = 0: no memory at all, a random walk."},
    "contact_guidance": {
        "title": "Along the fibres", "level": "beginner",
        "view": {"mode": "cells", "field": "director", "overlay": "field"},
        "question": "How do fibres steer a cell without telling it where to go?",
        "notes": "The tissue has horizontal fibres. A cell moves along them, but both ways are equally good.\n\n"
                 "Try:\n- Setup > Fields > director > angle 90: the fibres now run upwards.\n- Strength β = 0.5: the cell "
                 "leaves the fibre more often.\n- Paint more cells with the brush."},
    "go_and_grow": {
        "title": "A colony from one cell", "level": "beginner", "view": {"mode": "density"},
        "question": "How fast does a colony grow when cells move and divide?",
        "notes": "One cell in the middle divides; its daughters wander about and divide wherever there is room. The "
                 "edge of the colony soon moves outwards at a steady speed.\n\nTry:\n- Division probability r = 0.05: "
                 "slower growth and a wider, thinner edge.\n- Death probability d = 0.05: does the colony always "
                 "survive? Restart a few times with another seed."},
    "go_or_grow": {
        "title": "A colony that is too small", "level": "intermediate", "view": {"mode": "cells"},
        "question": "Why can a small colony die out although its cells can divide?",
        "notes": "Cells either move or rest and divide, and they rest only where it is crowded. A small colony "
                 "scatters before it can grow: an Allee effect.\n\nTry:\n- Setup > Starting cells: twelve cells on a larger "
                 "rectangle. When does the colony survive?\n- Threshold θ = 0.3: cells settle down sooner."},
    "identity_go_and_grow": {
        "title": "Growth on a line, cell by cell", "level": "intermediate",
        "view": {"mode": "trait", "trait": "r_b"},
        "question": "How do small differences between cells add up as a colony grows?",
        "notes": "Every cell has its own division probability r_b, and daughters differ a little from their mother. "
                 "Time runs downwards.\n\nTry:\n- Mutation of daughters > typical size = 0.05: larger steps. Who ends up at the "
                 "edges?"},
    "excitable_medium": {
        "title": "Waves in excitable tissue", "level": "intermediate", "view": {"mode": "density"},
        "question": "How can a wave travel although no cell travels with it?",
        "notes": "Moving cells excite their surroundings, resting cells hold the wave back. Tissue that has just been excited needs time to recover.\n\nTry:\n- Watch it in “Start here > "
                 "Spiral waves” with one colour for each kind of cell.\n- Threshold β = 0.3: no wave survives."},
    "custom_rest_or_align": {
        "title": "A rule written in Python", "level": "advanced", "view": {"mode": "flux"},
        "question": "How does a rule of your own become part of a model?",
        "notes": "Cells rest or align with their neighbours. This rule is not built in: it is a Python function in "
                 "lgca/examples, registered under the name custom.rest_or_align. Studio finds its parameters by "
                 "itself.\n\nTry:\n- α = -2: fewer cells rest.\n- Build the same rule from blocks: “Add a rule > Create "
                 "your own”."},
    "evolutionary_go_and_grow": {
        "title": "Evolution at a moving edge", "level": "intermediate", "view": {"mode": "trait", "trait": "r_b"},
        "question": "Which cells lead a growing front?",
        "notes": "A colony starts at the left wall and spreads to the right. The division probability r_b mutates, "
                 "and time runs downwards.\n\nTry:\n- Mutation of daughters > typical size = 0: how much slower is the front?\n"
                 "- Death probability d = 0.1: selection gets stronger."},
    "evolutionary_go_or_grow": {
        "title": "Evolution of a switch", "level": "advanced", "view": {"mode": "trait", "trait": "kappa"},
        "question": "Does evolution prefer cells that rest in a crowd or cells that flee it?",
        "notes": "Every cell has its own rule for when to move and when to rest: κ > 0 rests in a crowd, κ < 0 rests "
                 "where it is empty. Both parameters mutate.\n\nTry:\n- Watch the mean of κ over time. Which sign "
                 "wins? Repeat with other seeds."},
    "multispecies_birth_death": {
        "title": "Two types grow side by side", "level": "beginner", "view": {"mode": "species"},
        "question": "What decides how many cells there are in the end?",
        "species": _types(("fast", _GREEN), ("slow", _RED)),
        "notes": "Both types die at the same rate, but one divides more often. Each has channels of its own, so they "
                 "take no room from each other. Both level off where births and deaths balance, the fast type at a "
                 "higher number.\n\nTry:\n- Division probability of the slow type = 0.01, as low as its death "
                 "probability: it can no longer grow.\n- Death probability d = 0: both fill all their channels."},
    "identity_tumor_growth": {
        "title": "A tumour of individual cells", "level": "advanced", "view": {"mode": "trait", "trait": "kappa"},
        "question": "How do properties of single cells shape a growing tumour?",
        "notes": "Every cell carries its own switch between moving and dividing (κ and θ) and passes it on with small "
                 "changes.\n\nTry:\n- Colour the cells by θ instead of κ.\n- Give all cells κ = 5 at the start: "
                 "crowded cells now rest. Does the tumour still grow?"},
    "tumour_spheroid": {
        "title": "A tumour spheroid with measured parameters", "level": "advanced",
        "view": {"mode": "species", "field": "oxygen"},
        "question": "How does oxygen divide a spheroid into layers?",
        "species": _types(("proliferating", _GREEN), ("quiescent", _BLUE), ("necrotic", _GREY)),
        "notes": "Cells use oxygen, which comes from the medium around the spheroid. With little of it they stop "
                 "dividing, with almost none they die: a proliferating rim, a quiescent layer and a necrotic core. "
                 "The numbers come from measurements, after Dormann and Deutsch (2002). “Start here > A tumour that "
                 "runs out of oxygen” is a simpler version.\n\nTry:\n- Look at the field oxygen while the tumour "
                 "grows.\n- Oxygen > Uptake per cell twice as large: which layer changes most?"},
}

# view, level, names of the cell types and suggestions for the published models; the rest is on their cards
PUBLISHED_MODELS = {
    "allee_effect": {
        "level": "advanced", "view": {"mode": "density"},
        "try": ["Setup > Starting cells: 1.4 cells per node instead of 2.1. The tumour dies out. In between chance "
                + "decides: repeat it with other seeds.",
                "Steepness κ = -4: crowded cells move instead of resting. Is there still a critical density?"]},
    "evolving_front": {
        "level": "advanced", "view": {"mode": "trait", "trait": "r_b"},
        "try": ["Mutation > typical size = 0: the front moves at a constant speed.",
                "Plot the distribution of r_b while the front moves."]},
    "phenotypic_plasticity": {
        "level": "advanced", "view": {"mode": "trait", "trait": "kappa"},
        "try": ["Threshold θ = 0.9, another regime of the paper: cells with κ < 0, which flee the crowd, win everywhere.",
                "Threshold θ = 0.5 and death probability d = 0, one more regime: most cells migrate.",
                "Compare the centre of the tumour with its edge: where are the cells with κ > 0?"]},
    "clonal_go_or_grow": {
        "level": "advanced", "view": {"mode": "trait", "trait": "r_b"},
        "try": ["Colour by κ: which switch do the successful clones have?",
                "Mutation probability 0.1: many clones at once. Does one still take over?"]},
    "evolution_modes": {
        "level": "advanced", "view": {"mode": "trait", "trait": "r_b"},
        "try": ["Contact inhibition β = 5: cells stop where the tissue is full. Do clones stay in one piece?",
                "Mutation probability 0.001: more drivers, and clones that compete."]},
    "mutational_meltdown": {
        "level": "advanced", "view": {"mode": "trait", "trait": "r_b"},
        "try": ["Resting β = 0: cells move more. Can invasion rescue the tumour?",
                "Run it fast: the decline of r_b by passenger mutations takes thousands of steps."]},
    "excitable_media": {
        "level": "advanced", "view": {"mode": "density"},
        "try": ["Fast reactions per step N = 10: how do the waves change with fewer reactions?",
                "Excitability α = 1.2: how does the width of the waves change?"]},
    "jamming": {
        "level": "advanced", "view": {"mode": "density"},
        "try": ["Adhesion β = 0: do single cells leave the sheet?",
                "Setup > Fields > ecm = 0: without the matrix nothing confines the cells.",
                "Look at the field ecm: cells open paths that others follow."]},
}


@lru_cache(maxsize=1)
def _start_files() -> dict[str, dict]:
    """The documents of "Start here" by their id, in their order."""
    found = {}
    for path in FOLDER.glob("*.json"):
        with open(path, encoding="utf-8") as file:
            found[path.stem] = json.load(file)
    return dict(sorted(found.items(), key=lambda item: (item[1]["gallery"].get("order", 99), item[0])))


@lru_cache(maxsize=1)
def _entries() -> tuple[dict, ...]:
    from .. import zoo
    from ..examples import example_gallery

    entries = []
    for name, start in _start_files().items():
        about, model = start["gallery"], start["model"]
        entries.append({"id": f"start:{name}", "group": START, "title": model["description"]["title"],
                        "question": about["question"], "summary": model["description"]["details"],
                        "level": about["level"], "tags": model["description"]["tags"],
                        "geometry": model["space"]["geometry"]})
    for info in example_gallery():
        about = EXAMPLES.get(info.name, {})
        entries.append({"id": f"example:{info.name}", "group": LIBRARY, "title": about.get("title", info.title),
                        "question": about.get("question", info.question),
                        "summary": _first_paragraph(about.get("notes", info.question)),
                        "level": about.get("level", "intermediate"), "tags": [info.category, *info.concepts],
                        "geometry": _geometry(info.name)})
    for card in zoo.catalogue():
        entries.append({"id": f"zoo:{card.name}", "group": PUBLISHED, "title": card.title, "question": card.question,
                        "summary": f"{card.authors}{f' ({card.year})' if card.year else ''}",
                        "level": PUBLISHED_MODELS.get(card.name, {}).get("level", "advanced"),
                        "tags": list(card.mechanisms), "geometry": _lattice(card.lattice), "authors": card.authors,
                        "year": card.year, "paper": card.paper, "venue": card.venue, "doi": card.doi,
                        "url": f"https://doi.org/{card.doi}" if card.doi else None})
    return tuple(entries)


def _first_paragraph(text) -> str:
    return text.split("\n\n")[0]


def _geometry(name) -> str:
    from ..examples import get_example_spec

    return get_example_spec(name).space.geometry


def _lattice(text) -> str:
    """The geometry in the words of a card, such as "square strip, 4 velocity channels"."""
    for word, geometry in (("hexagonal", "hex"), ("square", "square"), ("1D", "lin")):
        if text.startswith(word):
            return geometry
    return "hex" if "hexagonal" in text else "square"


def gallery() -> list[dict]:
    """What the gallery shows of every example, in its order."""
    return copy.deepcopy(list(_entries()))


def document(identifier: str, assets) -> dict:
    """A new document of the example ``identifier``, e.g. ``"start:flocking"`` or ``"zoo:allee_effect"``."""
    source, _, name = str(identifier).partition(":")
    if source == "start" and name in _start_files():
        found = copy.deepcopy(_start_files()[name])
        found.pop("gallery")
        return found
    entry = next((entry for entry in _entries() if entry["id"] == identifier), None)
    if entry is None:
        raise documents.DocumentError(f"There is no example “{identifier}”. Open the gallery to see all of them.")
    about = (EXAMPLES if source == "example" else PUBLISHED_MODELS).get(name, {})
    notes = about.get("notes", "") if source == "example" else _notes_of(name, about.get("try", ()))
    studio = {"species": copy.deepcopy(about.get("species", [])), "view": dict(about.get("view", {})), "notes": notes}
    found = documents.document_from_spec(load(identifier), assets, studio=studio)
    found["model"]["description"]["title"] = entry["title"]
    return found


def _notes_of(name, suggestions) -> str:
    """The notes of a published model: its question, the reference and what the symbols of the paper mean."""
    from .. import zoo

    card, parameters = zoo.load(name).CARD, zoo.load(name).PARAMETERS.values()
    reference = f"{card.authors} ({card.year}). {card.paper}. {card.venue}." if card.year else \
        f"No paper yet: {card.paper}."
    if card.doi:
        reference += f" https://doi.org/{card.doi}"
    lines = [card.question, "", *(["Try:", *(f"- {text}" for text in suggestions), ""] if suggestions else []),
             "# Reference", reference, f"Compared with the paper: {card.fidelity}." if card.doi else "", "",
             "# Symbols", *(f"- **{p.symbol}** {p.meaning}" + ("" if isinstance(p.value, (tuple, list)) else
                                                              f" ({_number(p.value)})") for p in parameters)]
    return "\n".join(lines)


def _number(value) -> str:
    return f"{value:g}" if isinstance(value, float) else str(value)


def load(identifier: str):
    """The :class:`~lgca.model.ModelSpec` of an example of the library or of a published model."""
    source, _, name = str(identifier).partition(":")
    if source == "example":
        from ..examples import get_example_spec

        return get_example_spec(name)
    if source == "zoo":
        from .. import zoo

        return zoo.load(name).build_spec()
    if source == "start":
        return documents.spec_from_document(document(identifier, documents.AssetStore()), documents.AssetStore())[0]
    raise documents.DocumentError(f"There is no example “{identifier}”.")
