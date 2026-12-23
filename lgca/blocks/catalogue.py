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
     "help": "What happens to cells: they die, divide, appear or change their species."},
    {"name": "movement", "title": "Movement", "color": "var(--movement)", "icon": "footprints",
     "help": "Cells rest, start moving or choose the direction of their next step. A cell in a velocity channel "
             "moves to the neighbouring node at the end of the time step; a cell in a rest channel stays."},
    {"name": "cues", "title": "Cues for the direction", "color": "var(--directions)", "icon": "compass",
     "help": "What cells take into account when they choose a direction. All cues in one 'choose direction' act "
             "together in one random decision."},
    {"name": "traits", "title": "Traits", "color": "var(--evolution)", "icon": "dna",
     "help": "Properties that every cell carries and passes on to its daughters, such as its own birth rate. Only "
             "in models whose cells have an identity."},
    {"name": "fields", "title": "Fields", "color": "var(--fields)", "icon": "droplets",
     "help": "Substances and signals with a value at every node, such as oxygen."},
    {"name": "logic", "title": "Conditions", "color": "var(--logic)", "icon": "git-branch",
     "help": "Do something only where a condition holds."},
    {"name": "sensing", "title": "What a cell senses", "color": "var(--sensing)", "icon": "eye",
     "help": "Numbers from the surroundings of a cell: how many cells there are, how crowded it is, where it is."},
    {"name": "numbers", "title": "Numbers", "color": "var(--maths)", "icon": "sliders-horizontal",
     "help": "Parameters with a slider of their own, arithmetic, responses that saturate, and random numbers."},
    {"name": "vectors", "title": "Directions", "color": "var(--movement)", "icon": "arrow-up-right",
     "help": "Directions with a length, for cues: gradients, the mean movement of cells, the way to the centre."},
]


def _options(*pairs):
    return [{"value": value, "label": label} for value, label in pairs]


_CELL_CHANNELS = _options(("all", "moving or resting"), ("velocity", "moving"), ("rest", "resting"))
_INTO = _options(("all", "any free channel"), ("rest", "a free rest channel"), ("velocity", "a free velocity channel"),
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
               "Every one of these cells dies with this probability in a time step, independently of the others.",
               "birth_death", example="Cells die with probability 0.01 per time step."),
    _statement("divide", "cells",
               "each %species %channels cell divides with probability %p, the daughter goes to %into",
               [_species(), _channels(), _P, _choice("into", _INTO)],
               "Every one of these cells divides with this probability in a time step. The daughter has the species "
               "and the traits of its mother. With volume exclusion (at most one cell per channel) the division "
               "fails if no channel of this sort is free. 'Its mother's channel' works only without volume "
               "exclusion. Blocks further down in the rule act on the daughters as well.",
               "birth_death", example="Multiply the probability by 1 − crowding to let crowded cells stop dividing."),
    _statement("divide_or_die", "cells",
               "each %species %channels cell divides with probability %p_divide and dies with probability %p_die, both "
               "at once, the daughter goes to %into",
               [_species(), _channels(), _number("p_divide", 0.1), _number("p_die", 0.05), _choice("into", _INTO)],
               "Birth and death in one block. Both are decided from the cells as they are now, so daughters neither "
               "divide nor die yet, and they do not get the channels of the cells that die. With 'divides' and 'dies' "
               "as two blocks, the second one also acts on the daughters of the first.",
               "birth_death", example="The birth–death process of many models: compare a rate with its theory."),
    _statement("divide_other", "cells",
               "each %species %channels cell divides with probability %p, the daughter is a %daughter cell and goes "
               "to %into",
               [_species(), _channels(), _P, _species("daughter", default=0, any=False),
                _choice("into", _INTO[:3])],
               "A division whose daughter belongs to another species, e.g. a stem cell that gives rise to a "
               "differentiated cell.", "birth_death", families=COUNTED, min_species=2),
    _statement("divide_mutate", "traits",
               "each %channels cell divides with probability %p, the daughter goes to %into and %changes",
               [_channels(), _P, _choice("into", _INTO),
                _statements("changes", "daughter", [{"block": "daughter_change", "trait": None, "p": 1, "low": 0,
                                                     "high": 1, "by": {"block": "random_normal", "mean": 0,
                                                                       "sd": 0.02, "each": "cell"}}])],
               "A division with mutation: the daughter inherits the traits of its mother, and then the blocks inside "
               "change them.", "birth_death", families=LABELLED,
               example="A birth rate that changes a little at every division, so that selection can act on it."),
    _statement("add_cells", "cells", "add %n %species cells per node to %into, %how",
               [_number("n", 0.01), _species(default=0, any=False), _choice("into", _INTO[:3]),
                _choice("how", _options(("mean", "on average"), ("exactly", "exactly")))],
               "New cells appear at every node, e.g. cells that arrive through blood vessels. 'On average' draws the "
               "number at random (a Poisson distribution); 'exactly' rounds it to a whole number. With volume exclusion "
               "only as many appear as there are free channels.", "birth_death",
               families=COUNTED, example="Put it into an 'if' to add cells only in a part of the lattice."),
    _statement("become", "cells", "each %species %channels cell changes its type to %to with probability %p, and %into",
               [_species(default=0), _channels(), _species("to", default=1, any=False), _P,
                _choice("into", _options(("same", "keeps its channel"), ("all", "goes to a random channel"),
                                         ("rest", "goes to a rest channel"),
                                         ("velocity", "goes to a velocity channel")))],
               "Cells change their species, e.g. healthy cells become infected. With volume exclusion the switch "
               "fails if the channel is already taken by a cell of the new species.", "phenotype_switch",
               families=COUNTED, min_species=2,
               example="Let the probability grow with the number of infected cells here."),
]

_MOVEMENT = [
    _statement("choose_direction", "movement",
               "each %species %channels cell chooses its channel anew, guided by %cues",
               [_species(), _channels(),
                _statements("cues", "cue", [{"block": "cue_along", "strength": 2,
                                             "vector": {"block": "flux", "species": None, "where": "neighbours"}}])],
               "Cells pick a channel at random, preferring those with a high score: every cue adds a score to every "
               "channel, and a channel with the score s is chosen in proportion to exp(s). All cues inside act in "
               "one decision. Cells stay at their node until the end of the time step. Without cues the choice is "
               "a random walk. 'Moving' cells choose among the velocity channels only.", "reorientation"),
    _statement("shuffle", "movement", "%species cells spread at random over %channels",
               [_species(), {"name": "channels", "type": "channels", "default": "all",
                             "options": _options(("all", "all channels"), ("velocity", "the velocity channels"),
                                                 ("rest", "the rest channels"))}],
               "A random walk: the cells pick new channels of their node at random. With 'the velocity channels' "
               "resting cells keep resting and moving cells turn.", "reorientation"),
    _statement("move", "movement", "each %species %channels cell changes to %to with probability %p",
               [_species(), _channels(default="velocity"),
                _choice("to", _options(("rest", "a rest channel (starts resting)"),
                                       ("velocity", "a velocity channel (starts moving)"),
                                       ("all", "any channel"))), _P],
               "Moving cells start to rest, or resting cells start to move in a random direction. With volume "
               "exclusion the cell needs a free channel; otherwise it stays as it is. Cells that already rest (or "
               "move) are left alone; with 'moving' cells and 'a velocity channel' they turn in a random direction.",
               "reorientation"),
    _statement("rest_or_move", "movement", "each %species cell rests with probability %p and moves otherwise",
               [_species(), _number("p", {"block": "switch", "x": {"block": "crowding", "where": "here"},
                                          "threshold": 0.5, "steepness": 5})],
               "Go or grow: every cell decides whether it rests. A moving cell starts resting with this probability, "
               "and a resting cell starts moving with one minus this probability; the others stay as they are.",
               "reorientation", example="A probability that rises with crowding makes crowded cells stop."),
]

_CUES = [
    _statement("cue_along", "cues", "go along %vector with strength %strength",
               [{"name": "vector", "type": "vector",
                 "default": {"block": "flux", "species": None, "where": "neighbours"}}, _STRENGTH],
               "Cells prefer channels that point in this direction; a long vector counts more than a short one. A "
               "negative strength makes them go the other way.", "reorientation", context="cue"),
    _statement("cue_axis", "cues", "go along the axis of %vector, forwards or backwards, with strength %strength",
               [{"name": "vector", "type": "vector", "default": {"block": "direction", "x": 1, "y": 0, "z": 0}},
                _STRENGTH],
               "Cells prefer channels along this line and do not care which way, as cells that follow fibres do. Only "
               "the direction of the vector counts, not its length.", "reorientation", context="cue"),
    _statement("cue_neighbours", "cues", "go to neighbours with more %value with strength %strength",
               [{"name": "value", "type": "number", "default": _DENSITY}, _STRENGTH],
               "Every neighbouring node attracts cells in proportion to the value it has. Unlike a gradient, this "
               "compares the neighbours one by one. A negative strength makes cells avoid high values. Beyond a wall "
               "the value counts as 0.",
               "reorientation", context="cue", example="More cells with a negative strength: cells avoid crowds."),
    _statement("cue_nematic", "cues", "line up with %species cells at the neighbours, either way, with strength %strength",
               [_species(), _STRENGTH],
               "Cells prefer the axis along which neighbouring cells move; opposite directions count the same, as in "
               "tissues of elongated cells.", "reorientation", context="cue"),
    _statement("cue_keep", "cues", "keep going with strength %strength", [_STRENGTH],
               "Cells prefer the direction in which the cells of their node already move together.",
               "reorientation", context="cue"),
    _statement("cue_rest", "cues", "prefer to rest with strength %strength", [_number("strength", 1)],
               "Rest channels get this score. A negative strength makes cells prefer to move.", "reorientation",
               context="cue", needs_rest=True),
]

_TRAITS = [
    _statement("change_trait", "traits",
               "%trait of each %channels cell changes by %by, between %low and %high, with probability %p",
               [{"name": "trait", "type": "trait", "default": None}, _channels(),
                _number("by", {"block": "random_normal", "mean": 0, "sd": 0.02, "each": "cell"}),
                _number("low", 0, optional=True), _number("high", 1, optional=True), _number("p", 1)],
               "Adds a number to a trait of the cells. The result is kept between the two limits; leave a limit empty "
               "for none.", "phenotype_switch", families=LABELLED),
    _statement("set_trait", "traits", "%trait of each %channels cell becomes %value with probability %p",
               [{"name": "trait", "type": "trait", "default": None}, _channels(), _number("value", 1),
                _number("p", 1)],
               "Gives a trait of the cells a new value.", "phenotype_switch", families=LABELLED),
    _statement("daughter_change", "traits",
               "changes its %trait by %by, between %low and %high, with probability %p",
               [{"name": "trait", "type": "trait", "default": None},
                _number("by", {"block": "random_normal", "mean": 0, "sd": 0.02, "each": "cell"}),
                _number("low", 0, optional=True), _number("high", 1, optional=True), _number("p", 1)],
               "A mutation of the daughter: adds a number to the trait it inherited. Leave a limit empty for none.",
               "birth_death", context="daughter", families=LABELLED),
    _statement("daughter_set", "traits", "gets the value %value for its %trait with probability %p",
               [_number("value", 1), {"name": "trait", "type": "trait", "default": None}, _number("p", 1)],
               "The daughter gets a new value of a trait instead of its mother's.", "birth_death", context="daughter",
               families=LABELLED),
    _statement("daughter_share", "traits", "takes the share %share of its mother's %trait, which keeps the rest",
               [_number("share", 0.5), {"name": "trait", "type": "trait", "default": None}],
               "Divides what the mother has between both cells, e.g. a protein, damage or energy: the sum of the two "
               "stays the same. All other traits are copied.", "birth_death", context="daughter", families=LABELLED,
               example="The share 0.5 dilutes a protein at every division; 0.1 keeps damage in the mother."),
    _statement("daughter_event", "traits", "with probability %p all of this happens: %changes",
               [_number("p", 0.01), _statements("changes", "daughter", [
                   {"block": "daughter_change", "trait": None, "p": 1, "low": 0, "high": 1, "by": 0.05},
                   {"block": "daughter_clone", "p": 1}])],
               "One rare event with several consequences, e.g. a mutation that changes two traits: a daughter gets "
               "either all of the changes inside or none.", "birth_death", context="daughter", families=LABELLED),
    _statement("daughter_clone", "traits", "founds a new clone with probability %p", [_number("p", 1)],
               "The daughter gets a new number as its 'family', which it passes on to its own daughters. In Python you can "
               "follow the clones with it, e.g. draw their sizes over time (lgca.muller_plot).", "birth_death", context="daughter",
               families=LABELLED, example="Together with a mutation in 'with probability … all of this happens'."),
    _value("own_trait", "traits", "number", "its %trait", [{"name": "trait", "type": "trait", "default": None}],
           "The value of a trait of the cell itself.", families=LABELLED),
    _value("mean_trait", "traits", "number", "mean %trait of the cells %where",
           [{"name": "trait", "type": "trait", "default": None}, _choice("where", _WHERE)],
           "The mean of a trait over the cells around; 0 where there are none.", families=LABELLED),
]

_FIELDS = [
    _statement("change_field", "fields", "change %field by %by, but not below %low",
               [{"name": "field", "type": "field", "default": None}, _number("by", {
                   "block": "arithmetic", "op": "*", "a": 0.1, "b": _DENSITY}), _number("low", 0, optional=True)],
               "Adds a number to the field at every node: positive if cells produce the substance, negative if they "
               "use it up. Leave the limit empty for none.", "field"),
    _statement("set_field", "fields", "set %field to %value",
               [{"name": "field", "type": "field", "default": None}, _number("value", 1)],
               "Gives the field a new value at every node.", "field",
               example="Inside an 'if': keep the oxygen at 1 at the edge."),
    _value("field", "fields", "number", "%field %where",
           [{"name": "field", "type": "field", "default": None},
            _choice("where", _options(("here", "here"), ("neighbours", "at the neighbours (mean)")))],
           "The value of the field at the node of the cell, or its mean over the neighbouring nodes."),
]

_LOGIC = [
    _statement("if", "logic", "if %condition then %then otherwise %otherwise",
               [{"name": "condition", "type": "boolean",
                 "default": {"block": "compare", "op": ">", "a": _DENSITY, "b": 2}},
                _statements("then", None), _statements("otherwise", None)],
               "The blocks inside act only where the condition holds, those under 'otherwise' everywhere else. The "
               "condition is decided once, before the blocks inside run. It can be about a node (how crowded it is) "
               "or about a cell (its species, a trait).", None, context="any"),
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
    _value("schedule", "logic", "boolean", "the time step is one of the first %duration of every %period, from step %start on",
           [_number("duration", 5), _number("period", 50), _number("start", 1)],
           "True again and again, e.g. for a treatment that is given for 5 steps every 50 steps, for the first time in "
           "step 'from'. Before that it is false.",
           example="In an 'if' with 'each cell dies': rounds of chemotherapy."),
    _value("choose", "logic", "number", "%a if %condition, otherwise %b",
           [_number("a", 1), {"name": "condition", "type": "boolean", "default": None}, _number("b", 0)],
           "One of two numbers, depending on a condition."),
    _value("own_species_is", "logic", "boolean", "it is a %species cell", [_species(default=0, any=False)],
           "Whether the cell belongs to this species.", families=COUNTED, min_species=2),
    _value("own_state_is", "logic", "boolean", "it is %state",
           [_choice("state", _options(("rest", "resting"), ("velocity", "moving")))],
           "Whether the cell rests (is in a rest channel) or moves (is in a velocity channel)."),
]

_SENSING = [
    _value("count", "sensing", "number", "number of %species %channels cells %where",
           [_species(own=True), _channels(), _choice("where", _WHERE)],
           "How many cells there are at the node of the cell (itself included), at the neighbouring nodes together, "
           "or both. 'Its own species' counts the cells of the species of the cell that asks."),
    _value("crowding", "sensing", "number", "crowding %where", [_choice("where", _WHERE)],
           "Cells divided by the capacity of a node: 0 where it is empty, 1 where it is full. Over several nodes it "
           "is the mean, at a wall over the neighbours that exist. It can be above 1: without volume exclusion a node "
           "can hold more cells than its capacity, and with several species each has channels of its own, while the "
           "capacity is the number of channels unless you set another one."),
    _value("capacity", "sensing", "number", "capacity", [],
           "The number of cells at which a node counts as full, set with the lattice."),
    _value("alignment", "sensing", "number", "alignment of %species cells %where",
           [_species(), _choice("where", _options(("both", "here and at the neighbours"), ("here", "here"),
                                                  ("neighbours", "at the neighbours")))],
           "How much the cells around move in the same direction: 0 if they move in all directions or rest, 1 if all "
           "move the same way."),
    _value("direction_match", "sensing", "number", "how well its direction matches %vector",
           [{"name": "vector", "type": "vector", "default": {"block": "field_gradient", "field": None}}],
           "Compares the direction of the cell with a vector: 1 if it moves exactly along it, 0 if across it or if "
           "the cell rests, −1 if it moves the opposite way."),
    _value("position", "sensing", "number", "%axis position %unit",
           [_choice("axis", _options(("x", "x"), ("y", "y"), ("z", "z"))),
            _choice("unit", _options(("fraction", "(0 to 1 across the lattice)"), ("nodes", "in nodes")))],
           "Where the node lies: x from left to right, y from bottom to top, z in depth."),
    _value("centre_distance", "sensing", "number", "distance from the centre", [],
           "Distance of the node from the centre of the lattice; neighbouring nodes are 1 apart."),
    _value("step", "sensing", "number", "time step", [], "The number of the current time step; the first is 1.",
           example="If the time step is above 100, add a drug."),
]

_NUMBERS = [
    _value("parameter", "numbers", "number", "%name", [{"name": "name", "type": "name", "of": "parameter",
                                                        "default": "rate"}],
           "A number with a name and a slider of its own, so that you can change it while the model runs."),
    _statement("remember", "numbers", "remember %value as %name",
               [_number("value", _DENSITY), {"name": "name", "type": "name", "of": "variable", "default": "before"}],
               "Keeps a value of every node for the blocks below, e.g. the number of cells before some of them die. It "
               "is forgotten at the end of the time step. Inside an 'if' it is kept only where the condition holds.",
               None, context="any"),
    _value("variable", "numbers", "number", "%name", [{"name": "name", "type": "name", "of": "variable",
                                                       "default": "before"}],
           "A value remembered further up in this rule."),
    _value("arithmetic", "numbers", "number", "%a %op %b",
           [_number("a", 1), _choice("op", _options(("+", "+"), ("-", "−"), ("*", "×"), ("/", "÷"))),
            _number("b", 1)],
           "Add, subtract, multiply or divide. A division by 0 gives 0, e.g. for 'per cell' at an empty node."),
    _value("power", "numbers", "number", "%a to the power %b", [_number("a", _DENSITY), _number("b", 2)],
           "a multiplied by itself b times."),
    _value("function", "numbers", "number", "%f of %a",
           [_choice("f", _options(("exp", "exponential"), ("log", "natural logarithm"), ("sqrt", "square root"),
                                  ("abs", "absolute value"), ("round", "nearest whole number"))), _number("a", 1)],
           "A function of a number. The logarithm needs a number above 0, the square root one that is not "
           "negative."),
    _value("extremum", "numbers", "number", "%which of %a and %b",
           [_choice("which", _options(("min", "smaller"), ("max", "larger"))), _number("a", 1), _number("b", 0)],
           "The smaller or the larger of two numbers."),
    _value("limit", "numbers", "number", "%a kept between %low and %high",
           [_number("a", _DENSITY), _number("low", 0), _number("high", 1)],
           "The number itself, or the limit it would pass."),
    _value("switch", "numbers", "number", "switch: %x above %threshold, steepness %steepness",
           [_number("x", {"block": "crowding", "where": "here"}), _number("threshold", 0.5),
            _number("steepness", 5)],
           "Rises smoothly from 0 to 1; it is one half at the threshold. A large steepness makes it a sharp switch, a "
           "negative one makes it fall from 1 to 0. Formula: (1 + tanh(steepness × (x − threshold))) / 2."),
    _value("hill", "numbers", "number", "saturation: %x, half at %half, steepness %n",
           [_number("x", _DENSITY), _number("half", 1), _number("n", 1)],
           "Hill function: grows with x and levels off at 1; it is one half where x equals 'half at'. Steepness 1 is "
           "Michaelis–Menten kinetics; a negative one makes it fall from 1 to 0. Formula: xⁿ / (halfⁿ + xⁿ)."),
    _value("ramp", "numbers", "number", "ramp: %x from %low to %high",
           [_number("x", _DENSITY), _number("low", 0), _number("high", 5)],
           "0 below the first number, 1 above the second, and a straight line in between."),
    _value("random_uniform", "numbers", "number", "random number from %low to %high for every %each",
           [_number("low", 0), _number("high", 1), _choice("each", _EACH)],
           "Every value in the range is equally likely; it is drawn anew each time. 'For every cell' needs cells with "
           "an identity."),
    _value("random_normal", "numbers", "number", "random number around %mean with spread %sd for every %each",
           [_number("mean", 0), _number("sd", 0.1), _choice("each", _EACH)],
           "A normal distribution: the spread is the standard deviation. 'For every cell' needs cells with an "
           "identity."),
]

_VECTORS = [
    _value("flux", "vectors", "vector", "movement of %species cells %where",
           [_species(), _choice("where", _WHERE, "neighbours")],
           "The sum of the directions of the cells: long if many cells move the same way, zero if they move in all "
           "directions."),
    _value("density_gradient", "vectors", "vector", "way to more %species cells", [_species()],
           "The gradient of the number of cells: it points to where there are more, and is longer where the number "
           "changes faster. Beyond a wall there are no cells, so there it points away from the wall."),
    _value("gradient", "vectors", "vector", "way to higher %value",
           [_number("value", {"block": "count", "species": None, "channels": "rest", "where": "here"})],
           "The gradient of any number that differs between nodes: it points to where the number is higher, and is "
           "longer where it changes faster. Beyond a wall the number counts as 0.",
           example="The number of resting cells: moving cells gather where others have settled."),
    _value("field_gradient", "vectors", "vector", "way to more %field",
           [{"name": "field", "type": "field", "default": None}],
           "The gradient of a field: it points to where the value is higher, and is longer where it changes faster."),
    _value("vector_field", "vectors", "vector", "%field",
           [{"name": "field", "type": "vector_field", "default": None}],
           "A field that has a direction at every node, e.g. a flow or the fibres of a matrix."),
    _value("centre_direction", "vectors", "vector", "direction %way the centre",
           [_choice("way", _options(("towards", "towards"), ("away", "away from")))],
           "Points to or away from the centre of the lattice, with length 1."),
    _value("direction", "vectors", "vector", "direction x %x y %y z %z",
           [_number("x", 1), _number("y", 0), _number("z", 0)],
           "A direction given by its parts: x to the right, y up, z into the depth. Parts that the lattice does not "
           "have are ignored."),
    _value("own_direction", "vectors", "vector", "its own direction", [],
           "The direction in which the cell itself moves, zero if it rests. For cells that keep their own way.",
           families=LABELLED),
    _value("scale", "vectors", "vector", "%a × %vector",
           [_number("a", 2), {"name": "vector", "type": "vector", "default": None}],
           "Makes a vector longer or shorter; a negative number turns it round."),
    _value("add_vectors", "vectors", "vector", "%a + %b",
           [{"name": "a", "type": "vector", "default": None}, {"name": "b", "type": "vector", "default": None}],
           "The sum of two vectors: a compromise between both directions."),
    _value("unit", "vectors", "vector", "%vector with length 1", [{"name": "vector", "type": "vector", "default": None}],
           "Keeps only the direction, so that the strength of a cue does not depend on the length; zero stays "
           "zero."),
    _value("rotate", "vectors", "vector", "%vector turned by %angle degrees",
           [{"name": "vector", "type": "vector", "default": None}, _number("angle", 90)],
           "Turns a vector counter-clockwise; a negative angle turns it clockwise. Only on two-dimensional "
           "lattices.", dimensions=[2]),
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
