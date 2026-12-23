"""The blocks: one definition each, from which the checks, the compiler and the interface work.

A block is data. ``message`` is the sentence that the interface draws, with a ``%name`` for every
argument; it reads as English when the arguments are filled in. See "Blocks" in
``docs/development/studio.md`` for the format.
"""

from __future__ import annotations

import copy
import functools
from typing import Any

__all__ = ["BLOCKS", "CATEGORIES", "FAMILIES", "catalogue"]

FAMILIES = ("classical", "nove", "ib", "nove_ib")
COUNTED = ("classical", "nove")  # cells are counted per species
LABELLED = ("ib", "nove_ib")  # identity-based: every cell has traits

CATEGORIES = [
    {"name": "cells", "title": "Cells", "color": "var(--growth)", "icon": "split",
     "help": "Cells die, divide, appear or change type."},
    {"name": "movement", "title": "Movement", "color": "var(--movement)", "icon": "footprints",
     "help": "Cells rest or choose the direction of their next step. They move at the end of the time "
             "step."},
    {"name": "cues", "title": "Cues for the direction", "color": "var(--directions)", "icon": "compass",
     "help": "What attracts cells. All cues in one 'choose direction' are one random decision."},
    {"name": "traits", "title": "Traits", "color": "var(--evolution)", "icon": "dna",
     "help": "What each cell carries and passes on, such as its birth rate. Needs individual cells."},
    {"name": "fields", "title": "Fields", "color": "var(--fields)", "icon": "droplets",
     "help": "Values at every node, such as oxygen."},
    {"name": "logic", "title": "Conditions", "color": "var(--logic)", "icon": "git-branch",
     "help": "Only where a condition holds."},
    {"name": "sensing", "title": "What a cell senses", "color": "var(--sensing)", "icon": "eye",
     "help": "Numbers of cells, crowding, position."},
    {"name": "numbers", "title": "Numbers", "color": "var(--maths)", "icon": "sliders-horizontal",
     "help": "Parameters, arithmetic, responses, random numbers."},
    {"name": "vectors", "title": "Directions", "color": "var(--movement)", "icon": "arrow-up-right",
     "help": "Directions for cues: gradients, mean movement, the way to the centre."},
]


def _options(*pairs):
    return [{"value": value, "label": label} for value, label in pairs]


_CELL_CHANNELS = _options(("all", "moving or resting"), ("velocity", "moving"), ("rest", "resting"))
_INTO = _options(("all", "any free channel"), ("rest", "a free rest channel"), ("velocity", "a free moving channel"),
                 ("same", "its mother's channel"))
_WHERE = _options(("here", "here"), ("neighbours", "at the neighbours"), ("both", "here and at the neighbours"))
_EACH = _options(("node", "node"), ("cell", "cell"))


def _species(name="species", **extra):
    """The species of the cells a statement is about; null is any species."""
    return {"name": name, "type": "species", "default": None, "any": True, **extra}


def _channels(name="channels", default="all"):
    """The state of the cells a statement is about."""
    return {"name": name, "type": "channels", "default": default, "options": _CELL_CHANNELS}


def _choice(name, options, default=None):
    return {"name": name, "type": "choice", "options": options,
            "default": options[0]["value"] if default is None else default}


def _number(name, default, **extra):
    return {"name": name, "type": "number", "default": default, **extra}


def _statements(name, context, default=()):
    return {"name": name, "type": "statements", "default": list(default), "context": context}


def _block(type, category, message, arguments, help, *, shape="statement", output=None, kind=None, context="any",
           families=FAMILIES, example="", **extra):
    return {"type": type, "category": category, "shape": shape, "context": context, "message": message,
            "arguments": arguments, "output": output, "kind": kind, "families": list(families), "help": help,
            "example": example, **extra}


def _statement(type, category, message, arguments, help, kind, **options):
    return _block(type, category, message, arguments, help, kind=kind, context=options.pop("context", "rule"),
                  **options)


def _value(type, category, output, message, arguments, help, **options):
    return _block(type, category, message, arguments, help, shape="value", output=output, **options)


_DENSITY = {"block": "count", "species": None, "channels": "all", "where": "here"}
_P = _number("p", 0.1)
_STRENGTH = _number("strength", 2)

_CELLS = [
    _statement("die", "cells", "each %species %channels cell dies with probability %p",
               [_species(), _channels(), _P],
               "Each of these cells dies with this probability per step, independently.",
               "birth_death", example="Cells die with probability 0.01 per time step."),
    _statement("divide", "cells",
               "each %species %channels cell divides with probability %p, the daughter goes to %into",
               [_species(), _channels(), _P, _choice("into", _INTO)],
               "Each of these cells divides with this probability per step. The daughter inherits type and "
               "traits. With volume exclusion, division fails if no such channel is free; 'its mother's "
               "channel' works only without. Blocks below also act on the daughters.",
               "birth_death", example="Multiply the probability by 1 − crowding to let crowded cells stop dividing."),
    _statement("divide_or_die", "cells",
               "each %species %channels cell divides with probability %p_divide and dies with probability %p_die, both "
               "at once, the daughter goes to %into",
               [_species(), _channels(), _number("p_divide", 0.1), _number("p_die", 0.05), _choice("into", _INTO)],
               "Both are decided from the cells as they are now: daughters neither divide nor die yet, and "
               "do not get the channels of dying cells. As two blocks, the second also acts on the "
               "daughters.",
               "birth_death", example="The birth–death process of many models: compare a rate with its theory."),
    _statement("divide_other", "cells",
               "each %species %channels cell divides with probability %p, the daughter is a %daughter cell and goes "
               "to %into",
               [_species(), _channels(), _P, _species("daughter", default=0, any=False),
                _choice("into", _INTO[:3])],
               "For example a stem cell that gives rise to a differentiated cell.", "birth_death", families=COUNTED,
               min_species=2),
    _statement("divide_mutate", "traits",
               "each %channels cell divides with probability %p, the daughter goes to %into and %changes",
               [_channels(), _P, _choice("into", _INTO),
                _statements("changes", "daughter", [{"block": "daughter_change", "trait": None, "p": 1, "low": 0,
                                                     "high": 1, "by": {"block": "random_normal", "mean": 0,
                                                                       "sd": 0.02, "each": "cell"}}])],
               "Division with mutation: the daughter inherits all traits, then the blocks inside change "
               "them.", "birth_death", families=LABELLED,
               example="A birth rate that changes a little at every division, so that selection can act on it."),
    _statement("add_cells", "cells", "add %n %species cells per node to %into, %how",
               [_number("n", 0.01), _species(default=0, any=False), _choice("into", _INTO[:3]),
                _choice("how", _options(("mean", "on average"), ("exactly", "exactly")))],
               "New cells at every node, e.g. from blood vessels. 'On average' draws a random number "
               "(Poisson); 'exactly' rounds. With volume exclusion, only as many as there are free "
               "channels.", "birth_death",
               families=COUNTED, example="Put it into an 'if' to add cells only in a part of the lattice."),
    _statement("become", "cells", "each %species %channels cell changes its type to %to with probability %p, and %into",
               [_species(default=0), _channels(), _species("to", default=1, any=False), _P,
                _choice("into", _options(("same", "keeps its channel"), ("all", "goes to a random channel"),
                                         ("rest", "goes to a rest channel"),
                                         ("velocity", "goes to a moving channel")))],
               "For example, healthy cells become infected. With volume exclusion, the switch fails if a "
               "cell of the new type already holds the channel.", "phenotype_switch",
               families=COUNTED, min_species=2,
               example="Let the probability grow with the number of infected cells here."),
]

_MOVEMENT = [
    _statement("choose_direction", "movement",
               "each %species %channels cell chooses its channel anew, guided by %cues",
               [_species(), _channels(),
                _statements("cues", "cue", [{"block": "cue_along", "strength": 2,
                                             "vector": {"block": "flux", "species": None, "where": "neighbours"}}])],
               "Every cue adds a score s to every channel, and a channel is chosen in proportion to "
               "exp(s): one random decision. Without cues it is a random walk. 'Moving' cells choose among "
               "the moving channels only. Cells stay at their node until the end of the step.", "reorientation"),
    _statement("shuffle", "movement", "%species cells spread at random over %channels",
               [_species(), {"name": "channels", "type": "channels", "default": "all",
                             "options": _options(("all", "all channels"), ("velocity", "the moving channels"),
                                                 ("rest", "the rest channels"))}],
               "A random walk. With 'the moving channels', resting cells keep resting.", "reorientation"),
    _statement("move", "movement", "each %species %channels cell changes to %to with probability %p",
               [_species(), _channels(default="velocity"),
                _choice("to", _options(("rest", "a rest channel (starts resting)"),
                                       ("velocity", "a moving channel (starts moving)"),
                                       ("all", "any channel"))), _P],
               "Cells start to rest, or start to move in a random direction. With volume exclusion they "
               "need a free channel. Cells that already rest (or move) are left alone; 'moving' cells sent "
               "to 'a moving channel' turn at random.",
               "reorientation"),
    _statement("rest_or_move", "movement", "each %species cell rests with probability %p and moves otherwise",
               [_species(), _number("p", {"block": "switch", "x": {"block": "crowding", "where": "here"},
                                          "threshold": 0.5, "steepness": 5})],
               "Go or grow. A moving cell starts resting with this probability, and a resting cell starts "
               "moving with one minus this probability.",
               "reorientation", example="A probability that rises with crowding makes crowded cells stop."),
]

_CUES = [
    _statement("cue_along", "cues", "go along %vector with strength %strength",
               [{"name": "vector", "type": "vector",
                 "default": {"block": "flux", "species": None, "where": "neighbours"}}, _STRENGTH],
               "Cells prefer channels that point this way; a longer vector counts more. Negative: the "
               "other way.", "reorientation", context="cue"),
    _statement("cue_axis", "cues", "go along the axis of %vector, forwards or backwards, with strength %strength",
               [{"name": "vector", "type": "vector", "default": {"block": "direction", "x": 1, "y": 0, "z": 0}},
                _STRENGTH],
               "Cells prefer this line, either way, as along fibres. The length of the vector does not "
               "count.", "reorientation", context="cue"),
    _statement("cue_neighbours", "cues", "go to neighbours with more %value with strength %strength",
               [{"name": "value", "type": "number", "default": _DENSITY}, _STRENGTH],
               "Each neighbouring node attracts cells in proportion to its value. Negative: cells avoid "
               "high values. Beyond a wall the value is 0.",
               "reorientation", context="cue", example="More cells with a negative strength: cells avoid crowds."),
    _statement("cue_nematic", "cues",
               "line up with %species cells at the neighbours, either way, with strength %strength",
               [_species(), _STRENGTH],
               "Cells prefer the axis of their neighbours, either way, as elongated cells do.", "reorientation",
               context="cue"),
    _statement("cue_keep", "cues", "keep going with strength %strength", [_STRENGTH],
               "Cells prefer the mean direction of the cells at their node.",
               "reorientation", context="cue"),
    _statement("cue_rest", "cues", "prefer to rest with strength %strength", [_number("strength", 1)],
               "The score of the rest channels. Negative: cells prefer to move.", "reorientation",
               context="cue", needs_rest=True),
]

_TRAITS = [
    _statement("change_trait", "traits",
               "%trait of each %channels cell changes by %by, between %low and %high, with probability %p",
               [{"name": "trait", "type": "trait", "default": None}, _channels(),
                _number("by", {"block": "random_normal", "mean": 0, "sd": 0.02, "each": "cell"}),
                _number("low", 0, optional=True), _number("high", 1, optional=True), _number("p", 1)],
               "Adds a number to a trait, within the limits; empty: no limit.", "phenotype_switch", families=LABELLED),
    _statement("set_trait", "traits", "%trait of each %channels cell becomes %value with probability %p",
               [{"name": "trait", "type": "trait", "default": None}, _channels(), _number("value", 1),
                _number("p", 1)],
               "Sets a trait.", "phenotype_switch", families=LABELLED),
    _statement("daughter_change", "traits",
               "changes its %trait by %by, between %low and %high, with probability %p",
               [{"name": "trait", "type": "trait", "default": None},
                _number("by", {"block": "random_normal", "mean": 0, "sd": 0.02, "each": "cell"}),
                _number("low", 0, optional=True), _number("high", 1, optional=True), _number("p", 1)],
               "A mutation: adds a number to the inherited trait. Empty limit: none.",
               "birth_death", context="daughter", families=LABELLED),
    _statement("daughter_set", "traits", "gets the value %value for its %trait with probability %p",
               [_number("value", 1), {"name": "trait", "type": "trait", "default": None}, _number("p", 1)],
               "A new value in place of the inherited one.", "birth_death", context="daughter",
               families=LABELLED),
    _statement("daughter_share", "traits", "takes the share %share of its mother's %trait, which keeps the rest",
               [_number("share", 0.5), {"name": "trait", "type": "trait", "default": None}],
               "Splits the amount between mother and daughter, e.g. a protein or damage: the sum stays the "
               "same.", "birth_death", context="daughter", families=LABELLED,
               example="The share 0.5 dilutes a protein at every division; 0.1 keeps damage in the mother."),
    _statement("daughter_event", "traits", "with probability %p all of this happens: %changes",
               [_number("p", 0.01), _statements("changes", "daughter", [
                   {"block": "daughter_change", "trait": None, "p": 1, "low": 0, "high": 1, "by": 0.05},
                   {"block": "daughter_clone", "p": 1}])],
               "One event with several consequences: the daughter gets all changes inside, or none.", "birth_death",
               context="daughter", families=LABELLED),
    _statement("daughter_clone", "traits", "founds a new clone with probability %p", [_number("p", 1)],
               "A new 'family' number, inherited by her daughters. In Python, lgca.muller_plot draws the "
               "clones.", "birth_death", context="daughter",
               families=LABELLED, example="Together with a mutation in 'with probability … all of this happens'."),
    _value("own_trait", "traits", "number", "its %trait", [{"name": "trait", "type": "trait", "default": None}],
           "The trait of the cell itself.", families=LABELLED),
    _value("mean_trait", "traits", "number", "mean %trait of the cells %where",
           [{"name": "trait", "type": "trait", "default": None}, _choice("where", _WHERE)],
           "0 where there are no cells.", families=LABELLED),
]

_FIELDS = [
    _statement("change_field", "fields", "change %field by %by, but not below %low",
               [{"name": "field", "type": "field", "default": None}, _number("by", {
                   "block": "arithmetic", "op": "*", "a": 0.1, "b": _DENSITY}), _number("low", 0, optional=True)],
               "Adds a number at every node. Positive: cells produce the substance. Negative: they use it "
               "up. Empty limit: none.", "field"),
    _statement("set_field", "fields", "set %field to %value",
               [{"name": "field", "type": "field", "default": None}, _number("value", 1)],
               "Sets the field at every node.", "field",
               example="Inside an 'if': keep the oxygen at 1 at the edge."),
    _value("field", "fields", "number", "%field %where",
           [{"name": "field", "type": "field", "default": None},
            _choice("where", _options(("here", "here"), ("neighbours", "at the neighbours (mean)")))],
           "The value at the node of the cell, or the mean of the neighbours."),
]

_LOGIC = [
    _statement("if", "logic", "if %condition then %then otherwise %otherwise",
               [{"name": "condition", "type": "boolean",
                 "default": {"block": "compare", "op": ">", "a": _DENSITY, "b": 2}},
                _statements("then", None), _statements("otherwise", None)],
               "Asked once, before the blocks inside run; 'otherwise' acts everywhere else. The condition "
               "can be about a node (crowding) or a cell (its type, a trait).", None, context="any"),
    _value("compare", "logic", "boolean", "%a %op %b",
           [_number("a", _DENSITY), _choice("op", _options((">", ">"), (">=", "≥"), ("<", "<"), ("<=", "≤"),
                                                           ("==", "="), ("!=", "≠"))), _number("b", 2)],
           "True where the comparison holds."),
    _value("logic", "logic", "boolean", "%a %op %b",
           [{"name": "a", "type": "boolean", "default": None}, _choice("op", _options(("and", "and"), ("or", "or"))),
            {"name": "b", "type": "boolean", "default": None}],
           "'And' is true if both conditions hold, 'or' if at least one does."),
    _value("not", "logic", "boolean", "not %a", [{"name": "a", "type": "boolean", "default": None}],
           "True where the condition does not hold."),
    _value("schedule", "logic", "boolean",
           "the time step is one of the first %duration of every %period, from step %start on",
           [_number("duration", 5), _number("period", 50), _number("start", 1)],
           "For example a treatment for 5 steps in every 50, from step 'from' on.",
           example="In an 'if' with 'each cell dies': rounds of chemotherapy."),
    _value("choose", "logic", "number", "%a if %condition, otherwise %b",
           [_number("a", 1), {"name": "condition", "type": "boolean", "default": None}, _number("b", 0)],
           "One of two numbers."),
    _value("own_species_is", "logic", "boolean", "it is a %species cell", [_species(default=0, any=False)],
           "The type of the cell.", families=COUNTED, min_species=2),
    _value("own_state_is", "logic", "boolean", "it is %state",
           [_choice("state", _options(("rest", "resting"), ("velocity", "moving")))],
           "Whether the cell is in a rest channel or a moving channel."),
]

_SENSING = [
    _value("count", "sensing", "number", "number of %species %channels cells %where",
           [_species(own=True), _channels(), _choice("where", _WHERE)],
           "Cells at the node (the cell itself included), at the neighbouring nodes together, or both. "
           "'Its own type': the type of the cell that asks."),
    _value("crowding", "sensing", "number", "crowding %where", [_choice("where", _WHERE)],
           "Cells divided by the capacity: 0 empty, 1 full. Over several nodes it is the mean. It can "
           "exceed 1 without volume exclusion, and with several types, which have channels of their own."),
    _value("capacity", "sensing", "number", "capacity", [],
           "The crowding scale under Cells in Setup."),
    _value("alignment", "sensing", "number", "alignment of %species cells %where",
           [_species(), _choice("where", _options(("both", "here and at the neighbours"), ("here", "here"),
                                                  ("neighbours", "at the neighbours")))],
           "1: all move the same way. 0: in all directions, or resting."),
    _value("direction_match", "sensing", "number", "how well its direction matches %vector",
           [{"name": "vector", "type": "vector", "default": {"block": "field_gradient", "field": None}}],
           "1: along the vector. 0: across, or resting. −1: against it."),
    _value("position", "sensing", "number", "%axis position %unit",
           [_choice("axis", _options(("x", "x"), ("y", "y"), ("z", "z"))),
            _choice("unit", _options(("fraction", "(0 to 1 across the lattice)"), ("nodes", "in nodes")))],
           "x from left to right, y from bottom to top, z in depth."),
    _value("centre_distance", "sensing", "number", "distance from the centre", [],
           "Neighbouring nodes are 1 apart."),
    _value("step", "sensing", "number", "time step", [], "The first step is 1.",
           example="If the time step is above 100, add a drug."),
]

_NUMBERS = [
    _value("parameter", "numbers", "number", "%name", [{"name": "name", "type": "name", "of": "parameter",
                                                        "default": "rate"}],
           "A number with a name and a slider."),
    _statement("remember", "numbers", "remember %value as %name",
               [_number("value", _DENSITY), {"name": "name", "type": "name", "of": "variable", "default": "before"}],
               "Keeps a value for the blocks below, until the end of the step. Inside an 'if' it is kept "
               "only where the condition holds.",
               None, context="any"),
    _value("variable", "numbers", "number", "%name", [{"name": "name", "type": "name", "of": "variable",
                                                       "default": "before"}],
           "A value remembered above."),
    _value("arithmetic", "numbers", "number", "%a %op %b",
           [_number("a", 1), _choice("op", _options(("+", "+"), ("-", "−"), ("*", "×"), ("/", "÷"))),
            _number("b", 1)],
           "Division by 0 gives 0, e.g. for 'per cell' at an empty node."),
    _value("power", "numbers", "number", "%a to the power %b", [_number("a", _DENSITY), _number("b", 2)],
           "a multiplied by itself b times."),
    _value("function", "numbers", "number", "%f of %a",
           [_choice("f", _options(("exp", "exponential"), ("log", "natural logarithm"), ("sqrt", "square root"),
                                  ("abs", "absolute value"), ("round", "nearest whole number"))), _number("a", 1)],
           "The logarithm needs a number above 0, the square root one that is not negative."),
    _value("extremum", "numbers", "number", "%which of %a and %b",
           [_choice("which", _options(("min", "smaller"), ("max", "larger"))), _number("a", 1), _number("b", 0)],
           "The smaller or the larger of two numbers."),
    _value("limit", "numbers", "number", "%a kept between %low and %high",
           [_number("a", _DENSITY), _number("low", 0), _number("high", 1)],
           "The number itself, or the limit it would pass."),
    _value("switch", "numbers", "number", "switch: %x above %threshold, steepness %steepness",
           [_number("x", {"block": "crowding", "where": "here"}), _number("threshold", 0.5),
            _number("steepness", 5)],
           "Rises from 0 to 1, one half at the threshold. A large steepness is sharp, a negative one "
           "falls. (1 + tanh(steepness × (x − threshold))) / 2."),
    _value("hill", "numbers", "number", "saturation: %x, half at %half, steepness %n",
           [_number("x", _DENSITY), _number("half", 1), _number("n", 1)],
           "Hill function: rises with x to 1, one half at 'half at'. Steepness 1 is Michaelis–Menten; "
           "negative: it falls. xⁿ / (halfⁿ + xⁿ)."),
    _value("ramp", "numbers", "number", "ramp: %x from %low to %high",
           [_number("x", _DENSITY), _number("low", 0), _number("high", 5)],
           "0 below the first number, 1 above the second, straight in between."),
    _value("random_uniform", "numbers", "number", "random number from %low to %high for every %each",
           [_number("low", 0), _number("high", 1), _choice("each", _EACH)],
           "Every value is equally likely. 'For every cell' needs individual cells."),
    _value("random_normal", "numbers", "number", "random number around %mean with spread %sd for every %each",
           [_number("mean", 0), _number("sd", 0.1), _choice("each", _EACH)],
           "Normal distribution; the spread is the standard deviation. 'For every cell' needs individual "
           "cells."),
]

_VECTORS = [
    _value("flux", "vectors", "vector", "movement of %species cells %where",
           [_species(), _choice("where", _WHERE, "neighbours")],
           "Sum of the directions: long if cells move the same way, zero if in all directions."),
    _value("density_gradient", "vectors", "vector", "way to more %species cells", [_species()],
           "The gradient of the number of cells. Beyond a wall there are no cells, so there it points away "
           "from the wall."),
    _value("gradient", "vectors", "vector", "way to higher %value",
           [_number("value", {"block": "count", "species": None, "channels": "rest", "where": "here"})],
           "The gradient of a number that differs between nodes. Beyond a wall it counts as 0.",
           example="The number of resting cells: moving cells gather where others have settled."),
    _value("field_gradient", "vectors", "vector", "way to more %field",
           [{"name": "field", "type": "field", "default": None}],
           "The gradient of a field."),
    _value("vector_field", "vectors", "vector", "%field",
           [{"name": "field", "type": "vector_field", "default": None}],
           "A direction at every node, e.g. a flow or fibres."),
    _value("centre_direction", "vectors", "vector", "direction %way the centre",
           [_choice("way", _options(("towards", "towards"), ("away", "away from")))],
           "Length 1."),
    _value("direction", "vectors", "vector", "direction x %x y %y z %z",
           [_number("x", 1), _number("y", 0), _number("z", 0)],
           "x to the right, y up, z into the depth."),
    _value("own_direction", "vectors", "vector", "its own direction", [],
           "Zero if the cell rests.",
           families=LABELLED),
    _value("scale", "vectors", "vector", "%a × %vector",
           [_number("a", 2), {"name": "vector", "type": "vector", "default": None}],
           "Longer or shorter; a negative number turns it round."),
    _value("add_vectors", "vectors", "vector", "%a + %b",
           [{"name": "a", "type": "vector", "default": None}, {"name": "b", "type": "vector", "default": None}],
           "The sum: a compromise between both."),
    _value("unit", "vectors", "vector", "%vector with length 1", [{"name": "vector", "type": "vector",
                                                                   "default": None}],
           "Only the direction counts; zero stays zero."),
    _value("rotate", "vectors", "vector", "%vector turned by %angle degrees",
           [{"name": "vector", "type": "vector", "default": None}, _number("angle", 90)],
           "Counter-clockwise; negative: clockwise. 2D lattices only.", dimensions=[2]),
    _value("vector_length", "vectors", "number", "length of %vector",
           [{"name": "vector", "type": "vector", "default": None}], "How long a vector is."),
]

BLOCKS: dict[str, dict[str, Any]] = {
    block["type"]: block
    for block in (*_CELLS, *_MOVEMENT, *_CUES, *_TRAITS, *_FIELDS, *_LOGIC, *_SENSING, *_NUMBERS, *_VECTORS)}


@functools.lru_cache(maxsize=1)
def _catalogue() -> dict[str, Any]:
    from .phrases import KEYWORDS, PHRASES
    from .templates import TEMPLATES

    order = {category["name"]: index for index, category in enumerate(CATEGORIES)}
    return {"categories": CATEGORIES,
            "blocks": [{**block, "keywords": KEYWORDS.get(name, "")}
                       for name, block in sorted(BLOCKS.items(), key=lambda item: order[item[1]["category"]])],
            "templates": TEMPLATES, "phrases": PHRASES}


def catalogue() -> dict[str, Any]:
    """The categories, blocks and templates, as JSON-ready data from which the interface draws its blocks.

    Returns
    -------
    dict
        ``{"categories": [...], "blocks": [...], "templates": [...], "phrases": [...]}``, a copy that may be changed.

    Examples
    --------
    >>> from lgca.blocks import catalogue
    >>> [block["message"] for block in catalogue()["blocks"]][0]
    'each %species %channels cell dies with probability %p'
    """
    return copy.deepcopy(_catalogue())
