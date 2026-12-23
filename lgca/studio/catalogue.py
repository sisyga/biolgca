"""What the interface shows about rules, cues and lattices (docs/development/studio.md, "Catalogue").

The built-in rules are described by hand in :data:`RULES`: titles, summaries and the ranges of sliders that
a student can start from. Their defaults come from the registry, so they cannot drift from the code. Rules
that a user's module registers get a form inferred from their signature.
"""

from __future__ import annotations

import importlib
import math
from collections.abc import Mapping

IDENTITY = ["ib", "nove_ib"]
COUNTED = ["classical", "nove"]
EXCLUSION = ["classical", "ib"]
FAMILIES = ["classical", "nove", "ib", "nove_ib"]

GROUPS = [
    {"name": "movement", "title": "Movement", "color": "var(--movement)", "icon": "move",
     "help": "Cells choose new directions. The number of cells stays the same."},
    {"name": "growth", "title": "Growth and death", "color": "var(--growth)", "icon": "sprout",
     "help": "Cells divide and die."},
    {"name": "switching", "title": "Switching", "color": "var(--switching)", "icon": "split",
     "help": "Cells change what they are or do: resting or moving, one type or another."},
    {"name": "fields", "title": "Fields", "color": "var(--fields)", "icon": "waves",
     "help": "Substances and materials around the cells: they spread, decay, and cells make or use them."},
    {"name": "evolution", "title": "Evolution", "color": "var(--evolution)", "icon": "dna",
     "help": "Every cell has traits of its own, which daughters inherit with small changes. For models that "
             "track individual cells."},
    {"name": "models", "title": "Ready-made models", "color": "var(--logic)", "icon": "book-open",
     "help": "Rules of published models and of examples."},
    {"name": "custom", "title": "Your own rules", "color": "var(--custom)", "icon": "blocks",
     "help": "Rules that you build from blocks or write in Python."},
]

GEOMETRIES = [
    {"value": "lin", "label": "Line", "dimensions": 1, "velocitychannels": 2, "default_dims": [150],
     "axes": ["x"], "icon": "minus",
     "help": "One dimension. Cells move left or right. Fast, and time can be shown as the second axis."},
    {"value": "square", "label": "Square", "dimensions": 2, "velocitychannels": 4, "default_dims": [60, 60],
     "axes": ["x", "y"], "icon": "square",
     "help": "Cells move in 4 directions. Patterns may line up with the lattice axes."},
    {"value": "hex", "label": "Hexagonal", "dimensions": 2, "velocitychannels": 6, "default_dims": [60, 60],
     "axes": ["x", "y"], "icon": "hexagon", "even_axis": 1,
     "help": "Cells move in 6 directions. The best choice in two dimensions: patterns look the same in all "
             "directions. A periodic lattice needs an even number of rows."},
    {"value": "cubic", "label": "Cubic", "dimensions": 3, "velocitychannels": 6, "default_dims": [20, 20, 20],
     "axes": ["x", "y", "z"], "icon": "box",
     "help": "Three dimensions. Cells move along the axes, in 6 directions."},
    {"value": "moore", "label": "Cubic with diagonals", "dimensions": 3, "velocitychannels": 26,
     "default_dims": [16, 16, 16], "axes": ["x", "y", "z"], "icon": "box",
     "help": "Three dimensions with all 26 neighbours of a cube, also across edges and corners. Slower."},
]

BOUNDARIES = [
    {"value": "periodic", "label": "Periodic", "icon": "repeat",
     "help": "Opposite edges are connected: a cell that leaves on the right comes back on the left."},
    {"value": "reflecting", "label": "Walls", "icon": "square",
     "help": "Cells bounce back at the edge. No cell leaves."},
    {"value": "absorbing", "label": "Open", "icon": "log-out",
     "help": "Cells that cross the edge are gone."},
]


def _p(label, type, help, **extra) -> dict:
    return {"label": label, "type": type, "help": help, **extra}


def _chance(label, help, top=1.0, **extra) -> dict:
    """A probability per time step that is one plain number."""
    return _p(label, "number", help, min=0.0, max=top, step=_step(top), limits=[0, 1], unit="per step", **extra)


def _step(top) -> float:
    return 10.0 ** (math.floor(math.log10(top)) - 2)


def _options(*pairs) -> list[dict]:
    return [{"value": value, "label": label} for value, label in pairs]


WHEN_FULL = _p("When there is no room", "choice",
               "Every channel holds at most one cell. What happens if more cells want to switch or divide "
               "than there are free channels: let only as many try as there are free channels, or let all "
               "try and stop those that find no room.", advanced=True,
               options=_options(("legacy", "Only as many cells try as fit"),
                                ("reject", "All try; those without room fail")), when={"family": EXCLUSION})
DENSITY = _p("Cells that count", "choice",
             "Whether a cell senses how crowded its own node is, or the average over its node and the "
             "neighbouring nodes.",
             options=_options(("node", "At the node"), ("neighbourhood", "At the node and its neighbours")))
SPECIES = _p("Cell types", "species_list", "The cell types this rule applies to. The others stay as they are.",
             when={"species": "several"})
CHANNELS = _p("Which cells", "channels",
              "Which cells take part: all, only moving cells (moving channels) or only resting cells "
              "(rest channels).", advanced=True)
MUTATION = _p("Mutation of daughters", "mutation",
              "How the traits of a daughter cell differ from its mother's.", when={"family": IDENTITY})
FAMILY = _p("Mutants found a family", "boolean",
            "Give every mutated daughter a family number of its own, so that you can follow the clones.",
            when={"family": IDENTITY}, advanced=True)

# parameters that every cue has when it stands alone as a rule; in a combination of cues, `level` says where
# they are written: "term" in the term itself, "rule" in the parameters of the combination
CUE_PARAMETERS = {
    "beta": _p("Strength β", "number",
               "How strongly cells follow the cue. 0: not at all, a random walk. Negative: they do the "
               "opposite.", min=-5.0, max=5.0, step=0.1, level="term"),
    "species": _p("Cell types that move", "species_list",
                  "The cell types whose cells choose new directions. The others keep theirs.",
                  when={"species": "several"}, level="rule"),
    "sensed_species": _p("Cell types they sense", "species_list",
                         "The cell types that the cue is computed from.", when={"species": "several"}, level="term"),
    "trait": _p("Trait that scales β", "trait",
                "The strength is multiplied by this trait of the cell, so that every cell responds in its own "
                "way.", when={"family": IDENTITY}, advanced=True, level="term"),
    "channels": {**CHANNELS, "level": "rule"},
    "sweeps": _p("Sampling sweeps", "integer",
                 "How long the random choice of a node's channels is refined when every cell has its own "
                 "strength. 10 is enough in most models.", min=1, max=50, step=1, advanced=True,
                 when={"family": ["ib"]}, level="rule"),
}


def _cue(title, summary, formula, icon, beta=None, start=None, needs=(), senses=False, **own) -> dict:
    """A rule that is also a term of a reorientation: its own parameters and those that all cues share."""
    shared = {name: dict(entry) for name, entry in CUE_PARAMETERS.items() if senses or name != "sensed_species"}
    shared["beta"].update(beta or {})
    return {"title": title, "group": "movement", "summary": summary, "formula": formula, "icon": icon, "cue": True,
            "start": {"beta": 2.0, **(start or {})}, "needs": list(needs),
            "parameters": {"beta": shared.pop("beta"), **own, **shared}}


RULES: dict[str, dict] = {
    "random_walk": {
        "title": "Move randomly", "group": "movement", "icon": "shuffle",
        "summary": "Every cell picks a new channel at random, so the population spreads by diffusion.",
        "formula": "P(channel) = 1 / number of channels",
        "start": {}, "parameters": {"channels": {**CHANNELS, "advanced": False}, "species": SPECIES}},
    "polar_alignment": _cue(
        "Align with neighbours", "Cells turn towards the direction in which their neighbours move. Above a "
        "certain strength, flocks form.", "P(s′) ∝ exp(β · J(neighbours) · J(s′))", "compass", senses=True,
        beta={"min": 0.0, "max": 6.0,   # "drag it to the end" has to mean no alignment; a smaller number can be typed
              "help": "How closely cells follow their neighbours. 0: not at all, a random walk. Negative, if you "
                      "type it: they move against them."},
        include_center=_p("Include the cell's own node", "boolean", "Cells also align with the others at their own node."),
        normalize=_p("Follow the average direction", "boolean",
                     "Off: many neighbours pull more strongly than few. On: only the average direction counts, "
                     "not the number of neighbours.")),
    "nematic_alignment": _cue(
        "Align along an axis", "Cells move along the same axis as their neighbours, in either direction, like "
        "elongated cells that slide past each other.", "P(s′) ∝ exp(β · Σ (cₖ · cᵢ)² − |cₖ|² |cᵢ|² / d)",
        "equal", senses=True, beta={"min": -2.0, "max": 6.0}),
    "persistent_walk": _cue(
        "Keep the direction", "Cells tend to go on in the direction they had, a persistent random walk.",
        "P(s′) ∝ exp(β · J(s) · J(s′))", "arrow-right", beta={"min": -2.0, "max": 6.0}),
    "aggregation": _cue(
        "Move towards other cells", "Cells climb the gradient of the cell density: they gather in clusters.",
        "P(s′) ∝ exp(β · ∇ρ · J(s′))", "magnet", senses=True, beta={"min": -3.0, "max": 6.0}),
    "steric_repulsion": _cue(
        "Avoid crowded neighbours", "Cells turn away from neighbouring nodes that are full of cells.",
        "P(s′) ∝ exp(−β · Σ ρ(neighbour ahead))", "move-3d", senses=True, beta={"min": -2.0, "max": 5.0},
        start={"beta": 1.0}),
    "chemotaxis": _cue(
        "Follow a signal", "Cells climb the gradient of a field, for example a chemical that attracts them.",
        "P(s′) ∝ exp(β · ∇f · J(s′))", "trending-up", needs=["scalar_field"],
        beta={"min": -50.0, "max": 50.0, "step": 0.5,
              "help": "How strongly cells follow the signal. Negative: they flee from it. The effect depends on "
                      "how steep the field is: a shallow gradient needs a large β."},
        start={"beta": 10.0},
        field=_p("Field", "field", "The field whose gradient the cells climb.")),
    "directed_motion": _cue(
        "Drift along a flow", "Cells are carried along a given vector field, for example a flow or an outer force.",
        "P(s′) ∝ exp(β · g · J(s′))", "wind", needs=["vector_field"], start={"beta": 1.0},
        field=_p("Vector field", "vector_field", "The direction and strength of the drift at every node.")),
    "contact_guidance": _cue(
        "Move along fibres", "Cells move along the direction of fibres, in either sense, as on aligned collagen.",
        "P(s′) ∝ exp(β · Σ (n · cᵢ)² − |cᵢ|² / d)", "route", needs=["vector_field"], beta={"min": -2.0, "max": 6.0},
        field=_p("Fibre direction", "vector_field", "The direction of the fibres at every node. Its length does "
                                                    "not matter.")),
    "resting_bias": _cue(
        "Prefer to rest", "Cells prefer rest channels: the larger β, the more cells stay where they are.",
        "P(s′) ∝ exp(β · number of resting cells)", "pause", needs=["rest_channels"], start={"beta": 1.0}),
    "resting": _cue(
        "Rest with a probability", "Cells rest with a probability that may depend on their surroundings, and move "
        "otherwise. Meant to be combined with other cues.", "P(rest) = p(surroundings)", "circle-pause",
        needs=["rest_channels"], start={"beta": 1.0},
        beta={"min": 0.0, "max": 3.0, "advanced": True,
              "help": "1: cells rest with exactly the given probability. 0: the probability has no effect."},
        probability=_p("Probability to rest", "probability", "How likely a cell rests: a number, or a response to "
                                                             "its surroundings.", forms=["number", "cues"],
                       effective={"cues": [{"name": "density", "kappa": 5.0, "theta": 0.75}]})),
    "go_or_rest": {
        "title": "Rest or move", "group": "switching", "icon": "split", "needs": ["rest_channels"],
        "summary": "Cells stop or start moving depending on how crowded they are. With κ > 0, crowded cells rest.",
        "formula": "P(rest) = (1 + tanh(κ (ρ − θ))) / 2", "start": {"kappa": 5.0, "theta": 0.75},
        "parameters": {
            "kappa": _p("Steepness κ", "number", "How sharply cells switch around the threshold. Positive: crowded "
                        "cells rest. Negative: crowded cells move.", min=-15.0, max=15.0, step=0.1, effective=5.0,
                        forms=["number", "species", "trait"], unless="probability"),
            "theta": _p("Threshold θ", "number", "How full a node is when half of the cells rest (0: empty, 1: full).",
                        min=0.0, max=1.5, step=0.01, effective=0.75, forms=["number", "species", "trait"],
                        unless="probability"),
            "probability": _p("Another response", "probability", "Use this instead of κ and θ when resting depends "
                              "on something else, such as oxygen.", forms=["number", "cues"], advanced=True,
                              unless=["kappa", "theta"]),
            "density": {**DENSITY, "unless": "probability"}, "species": SPECIES, "when_full": WHEN_FULL}},
    "go_or_grow.switch": {
        "title": "Switch between moving and resting type", "group": "switching", "icon": "split", "species": "two",
        "needs": ["rest_channels"],
        "summary": "Two cell types: moving cells (first type) become resting cells (second type) in crowded places, "
                   "and back.",
        "formula": "P(moving → resting) = (1 + tanh(κ (ρ − θ))) / 2", "start": {"kappa": 5.0, "theta": 0.75},
        "parameters": {
            "kappa": _p("Steepness κ", "number", "How sharply cells switch around the threshold. Positive: crowded "
                        "cells rest. Negative: crowded cells move.", min=-15.0, max=15.0, step=0.1),
            "theta": _p("Threshold θ", "number", "How full a node is when half of the cells rest (0: empty, 1: full).",
                        min=0.0, max=1.5, step=0.01),
            "density": DENSITY, "when_full": WHEN_FULL}},
    "phenotype_switch": {
        "title": "Change cell type", "group": "switching", "icon": "git-branch", "species": "several",
        "summary": "Cells turn from one type into another, at constant rates or in response to their surroundings.",
        "formula": "P(a → b) = rate[a][b]", "start": {},
        "parameters": {
            "rates": _p("Switching probabilities", "rates", "Row a, column b: the probability per step that a cell of "
                        "type a becomes type b. Each row may add up to at most 1.", entries="probability",
                        diagonal=False, rows="at most 1", forms=["number", "cues"]),
            "channels": _p("Where switched cells go", "channels", "The channels in which a cell continues after it "
                           "has changed its type.", advanced=True,
                           options=_options(("all", "Any channel"), ("velocity", "Moving"), ("rest", "Resting"),
                                            ("same", "Keep the channel")))}},
    "trait_switch": {
        "title": "Change a trait", "group": "switching", "icon": "sliders-horizontal", "needs": ["trait"],
        "summary": "Living cells change a trait, for example start to align, with a probability that may depend on "
                   "their surroundings.",
        "formula": "trait → new value with probability p", "start": {},
        "parameters": {"switch": _p("Events", "mutation", "Which trait changes, how, and how likely.", events=True),
                       "new_family": {**FAMILY, "label": "Changed cells found a family"}}},
    "birth_death": {
        "title": "Divide and die", "group": "growth", "icon": "sprout",
        "summary": "Cells divide while there is room, and die. Crowded cells divide less: growth slows down as the "
                   "tissue fills up.",
        "formula": "P(divide) = r · (1 − n / K),  P(die) = d", "start": {"birth_rate": 0.1, "death_rate": 0.01},
        "parameters": {
            "birth_rate": _p("Division probability r", "probability", "Probability per step that a cell divides, if "
                             "there is room.", min=0.0, max=0.5, step=0.005, limits=[0, 1], unit="per step",
                             forms=["number", "species", "trait", "cues"]),
            "death_rate": _p("Death probability d", "probability", "Probability per step that a cell dies.", min=0.0,
                             max=0.2, step=0.002, limits=[0, 1], unit="per step",
                             forms=["number", "species", "trait", "cues"]),
            "crowding": _p("Crowding slows division", "boolean", "On: the fuller a node, the fewer cells divide. Off: "
                           "cells divide at the full rate until the node is full."),
            "species": SPECIES, "channels": {**CHANNELS, "help": "Which cells divide and die, and where daughters go: "
                                             "all, only moving cells or only resting cells."},
            "mutation_matrix": _p("Type of the daughters", "rates", "Row a, column b: the probability that a daughter "
                                  "of a type a cell has type b. Each row adds up to 1.", entries="number",
                                  diagonal=True, rows="1", when={"family": COUNTED, "species": "several"},
                                  advanced=True),
            "mutation": MUTATION, "new_family": FAMILY}},
    "go_or_grow.growth": {
        "title": "Resting cells divide", "group": "growth", "icon": "sprout", "species": "one or two",
        "needs": ["rest_channels"],
        "summary": "The growth part of go-or-grow: only resting cells divide, and all cells may die.",
        "formula": "P(divide | resting) = r_b,  P(die) = r_d", "start": {"r_b": 0.2, "r_d": 0.01},
        "parameters": {
            "r_b": _chance("Division probability r_b", "Probability per step that a resting cell divides.", 0.5,
                           forms=["number", "trait"]),
            "r_d": _chance("Death probability r_d", "Probability per step that a cell dies.", 0.2,
                           forms=["number", "trait"]),
            "r_d_resting": _chance("Death probability of resting cells", "If resting cells die at another rate than "
                                   "moving cells. Empty: the same rate.", 0.2, forms=["number", "trait"], advanced=True,
                                   nullable=True),
            "mutation": MUTATION, "new_family": FAMILY, "when_full": WHEN_FULL}},
    "pde": {
        "title": "Let a field spread and react", "group": "fields", "icon": "waves", "needs": ["scalar_field"],
        "summary": "A substance diffuses and decays, and cells release it or take it up: oxygen, a signal, a drug.",
        "formula": "∂c/∂t = D Δc − ∇·(v c) + P − L c", "start": {"diffusion": 1.0, "decay": 0.05},
        "parameters": {
            "field": _p("Field", "field", "The field that this rule changes."),
            "diffusion": _p("Diffusion D", "number", "How fast the substance spreads, in nodes² per step.", min=0.0,
                            max=20.0, step=0.1, limits=[0, None], unit="nodes² per step"),
            "decay": _p("Decay", "number", "The fraction that is lost per step, everywhere.", min=0.0, max=1.0,
                        step=0.005, limits=[0, None], unit="per step"),
            "cells": _p("What cells do", "pde_cells", "Cells release the substance or take it up."),
            "production": _p("Constant supply", "number", "How much is added at every node per step, without cells: a "
                             "number, or a field that says where, such as a map of vessels.", min=0.0, max=1.0,
                             step=0.01, limits=[0, None], forms=["number", "field"]),
            "boundary": _p("At the edge", "pde_boundary", "Whether the substance stays in, or has a fixed "
                           "concentration at the edge, for example oxygen from outside. On a periodic lattice the "
                           "field is periodic too."),
            "advection": _p("Flow", "advection", "A flow that carries the substance along: a direction, or a vector "
                            "field.", advanced=True),
            "reactions": _p("Reactions", "reactions", "Reactions registered in Python.", advanced=True),
            "solver": _p("Time scale", "choice", "Step by step suits most fields. Use “always in balance” for "
                         "substances that spread much faster than cells move, such as oxygen; something must then "
                         "remove the substance.",
                         options=_options(("implicit", "Step by step"), ("steady", "Always in balance"),
                                          ("explicit", "Step by step, error controlled")), advanced=True),
            "solver_options": _p("Solver options", "json", "Numerical settings, for example {\"substeps\": 4}.",
                                 advanced=True)}},
    "excitable_medium": {
        "title": "Excitable medium", "group": "models", "icon": "radio", "species": "one or two",
        "needs": ["rest_channels"],
        "summary": "Waves as in heart muscle or a slime mould colony: moving cells excite their surroundings, resting "
                   "cells hold the wave back.",
        "formula": "x → x + x² (1 + (y + β)/α),  x → x − x³ − x (y + β)/α", "start": {},
        "parameters": {
            "alpha": _p("Excitability α", "number", "How easily the medium is excited.", min=0.2, max=2.0, step=0.01),
            "beta": _p("Threshold β", "number", "How strong a stimulus must be to start a wave.", min=0.0, max=0.3,
                       step=0.005),
            "N": _p("Fast reactions per step", "integer", "How much faster excitation is than recovery.", min=1, max=100,
                    step=1)}},
    "custom.rest_or_align": {
        "title": "Rest or align", "group": "models", "icon": "compass", "needs": ["rest_channels"],
        "summary": "Cells either align with their neighbours or rest. An example of a rule written in Python.",
        "formula": "P(s′) ∝ exp(β · J(neighbours) · J(s′) + α · resting cells)", "start": {},
        "parameters": {
            "beta": _p("Alignment β", "number", "How strongly cells align with their neighbours.", min=0.0, max=6.0,
                       step=0.1),
            "alpha": _p("Preference to rest α", "number", "How strongly cells prefer to rest.", min=-2.0, max=6.0,
                        step=0.1)}},
}

_R_B = _chance("Initial division probability r_b", "Division probability of the first cells. Every cell carries its "
               "own value, which daughters inherit.", 0.5)
_R_D = _chance("Death probability r_d", "Probability per step that a cell dies.", 0.2)
_KAPPA = _p("Initial steepness κ", "number", "How sharply the first cells switch to resting in crowded places. Every cell "
            "carries its own value.", min=-15.0, max=15.0, step=0.1)
_THETA = _p("Threshold θ", "number", "How full the surroundings are when half of the cells rest.", min=0.0, max=1.5,
            step=0.01)
_KAPPA_STD = _p("Mutation of κ", "number", "Typical change of κ from mother to daughter (standard deviation).", min=0.0,
                max=1.0, step=0.01, limits=[0, None])
_FITNESS = _p("Gain per mutation", "number", "A mutation multiplies the division probability by this factor.", min=1.0,
              max=2.0, step=0.01, limits=[0, None])
_R_M = _chance("Mutation probability", "Probability that a daughter mutates.", 0.1)
_A_MAX = _p("Highest division probability", "number", "Division probabilities cannot rise above this value.", min=0.0,
            max=1.0, step=0.01, limits=[0, 1], advanced=True)

RULES.update({
    "birthdeath_discrete": {
        "title": "Growth with small mutation steps", "group": "evolution", "icon": "dna",
        "summary": "Cells divide, die and move. Daughters may divide a little faster or slower than their mothers, so "
                   "fast growers take over.",
        "formula": "r_b(daughter) = r_b ± Δ", "start": {},
        "parameters": {"r_b": _R_B, "r_d": _R_D, "drb": _p("Size of a mutation Δ", "number", "By how much a mutation "
                       "raises or lowers the division probability.", min=0.0, max=0.1, step=0.001, limits=[0, None]),
                       "pmut": _chance("Mutation probability", "Probability that a daughter mutates."), "a_max": _A_MAX}},
    "birthdeath_cancerdfe": {
        "title": "Driver and passenger mutations", "group": "evolution", "icon": "dna",
        "summary": "Rare mutations help a cell to divide (drivers), frequent ones harm it a little (passengers), as in "
                   "tumours.",
        "formula": "r_b + Exp(s_d) with p_d,  r_b − Exp(s_p) with p_p", "start": {},
        "parameters": {
            "r_b": _R_B, "r_d": _R_D,
            "p_d": _p("Driver probability", "number", "Probability that a daughter gets a helpful mutation.", min=1e-6,
                      max=1e-1, step=1e-6, log=True, limits=[0, 1]),
            "p_p": _chance("Passenger probability", "Probability that a daughter gets a harmful mutation."),
            "s_d": _p("Mean gain by a driver", "number", "Mean rise of the division probability. Empty: a tenth of the "
                      "initial one.", min=0.0, max=0.2, step=0.001, limits=[0, None], nullable=True, advanced=True),
            "s_p": _p("Mean loss by a passenger", "number", "Mean fall of the division probability. Empty: a thousandth "
                      "of the initial one.", min=0.0, max=0.02, step=0.0001, limits=[0, None], nullable=True,
                      advanced=True),
            "a_max": _A_MAX,
            "gamma": _p("Preference to rest", "number", "How strongly cells prefer to rest.", min=-5.0, max=5.0, step=0.1,
                        advanced=True)}},
    "go_and_grow_mutations": {
        "title": "Growth with clones", "group": "evolution", "icon": "dna",
        "summary": "Cells divide, die and move. A mutated daughter founds a new clone, with or without an advantage.",
        "formula": "r_b(mutant) = gain · r_b", "start": {},
        "parameters": {
            "r_b": _R_B, "r_d": _R_D, "r_m": _R_M,
            "effect": _p("Effect of a mutation", "choice", "Whether mutants divide faster or just carry a new label.",
                         options=_options(("passenger_mutation", "None (a neutral label)"),
                                          ("driver_mutation", "Divides faster"))),
            "fitness_increase": _FITNESS}},
    "evo_steric": {
        "title": "Evolving cells that push apart", "group": "evolution", "icon": "dna", "needs": ["rest_channels"],
        "summary": "Mutants divide faster while all cells avoid crowded neighbours, as at the edge of a colony.",
        "formula": "r_b(mutant) = gain · r_b;  cells avoid crowded nodes", "start": {},
        "parameters": {
            "r_b": _R_B, "r_d": _chance("Death probability r_d", "Probability per step that a cell dies. Empty: just "
                                        "below the initial division probability (98 %).", 0.2, nullable=True),
            "r_m": _R_M, "fitness_increase": _FITNESS,
            "alpha": _p("Repulsion", "number", "How strongly cells avoid crowded neighbours.", min=0.0, max=6.0, step=0.1),
            "gamma": _p("Preference to rest", "number", "How strongly cells prefer to rest.", min=-2.0, max=6.0,
                        step=0.1)}},
    "go_or_grow_kappa": {
        "title": "Go-or-grow that evolves", "group": "evolution", "icon": "dna", "needs": ["rest_channels"],
        "summary": "Cells either move or divide. How they respond to crowding is inherited and evolves.",
        "formula": "κ(daughter) = κ + N(0, σ)", "start": {},
        "parameters": {"r_b": _chance("Division probability r_b", "Probability per step that a resting cell divides.",
                                      0.5), "r_d": _R_D, "kappa": _KAPPA, "theta": _THETA, "kappa_std": _KAPPA_STD}},
    "go_or_grow_kappa_chemo": {
        "title": "Evolving go-or-grow with attraction", "group": "evolution", "icon": "dna", "needs": ["rest_channels"],
        "summary": "As “Go-or-grow that evolves”, and moving cells head for places with many cells.",
        "formula": "κ(daughter) = κ + N(0, σ);  cells climb ∇ρ", "start": {},
        "parameters": {"r_b": _chance("Division probability r_b", "Probability per step that a resting cell divides.",
                                      0.5), "r_d": _R_D, "kappa": _KAPPA, "theta": _THETA, "kappa_std": _KAPPA_STD,
                       "beta": _p("Attraction β", "number", "How strongly moving cells head for crowded places. Negative: "
                                  "they avoid them.", min=-20.0, max=20.0, step=0.5)}},
    "go_or_grow_glioblastoma": {
        "title": "Brain tumour with evolving clones", "group": "evolution", "icon": "dna", "needs": ["rest_channels"],
        "summary": "Cells either move or divide. Mutants found clones that divide faster and respond differently to "
                   "crowding.",
        "formula": "mutant: r_b · gain,  κ + N(0, σ)", "start": {},
        "parameters": {"r_b": _R_B, "r_d": _R_D, "r_m": _R_M, "fitness_increase": _FITNESS, "kappa": _KAPPA,
                       "theta": _THETA, "kappa_std": _KAPPA_STD}},
    # rules that examples and zoo entries register
    "tumour_spheroid.stir": {
        "title": "Stirred medium around the cells", "group": "models", "icon": "waves", "needs": ["scalar_field"],
        "summary": "Marks the well-mixed medium away from the cells, where the concentration stays constant.",
        "formula": "medium = 1 farther than the layer from any cell", "start": {},
        "parameters": {"field": _p("Field", "field", "The field that marks the stirred medium."),
                       "layer": _p("Unstirred layer", "number", "Thickness of the layer around the cells that is not mixed, "
                                   "in nodes.", min=0.0, max=10.0, step=0.5, limits=[0, None], unit="nodes")}},
    "jamming.influx": {
        "title": "Cells flow in", "group": "models", "icon": "log-in",
        "summary": "Fills free channels of the source nodes, so that new cells keep coming.",
        "formula": "P(fill a free channel) = rate", "start": {},
        "parameters": {"source": _p("Source", "field", "The field that marks where cells come in: nodes where it is "
                                    "positive."),
                       "rate": _chance("Rate", "Probability per step that a free channel of the source is filled.")}},
    "jamming.degradation": {
        "title": "Cells break down the matrix", "group": "models", "icon": "eraser", "needs": ["scalar_field"],
        "summary": "Cells open up the material around them, so that others can follow.",
        "formula": "matrix → matrix · (1 − α n / K)", "start": {},
        "parameters": {"field": _p("Matrix field", "field", "The field that holds the density of the matrix."),
                       "alpha": _p("Rate α", "number", "How fast cells break down the matrix. With 1, a full node clears it "
                                   "in one step.", min=0.0, max=1.0, step=0.01, limits=[0, None])}},
})

COMBINATION = {
    "name": "reorientation", "type": "reorientation", "title": "Combine several cues", "group": "movement",
    "kind": "reorientation", "families": FAMILIES, "species": "any", "icon": "compass", "color": "var(--movement)",
    "cue": False, "needs": [], "start": {},
    "summary": "Cells weigh several cues in one decision, for example align with neighbours and follow a signal.",
    "formula": "P(s′) ∝ exp(β₁ · cue₁ + β₂ · cue₂ + …)",
    "template": {"type": "reorientation", "sampler": "boltzmann", "parameters": {},
                 "terms": [{"name": "polar_alignment", "beta": 2.0, "parameters": {}, "species": None, "trait": None,
                            "sensed_species": None}]},
}

# ------------------------------------------------------------------ responses of probabilities to cues

_SCOPE = _p("Where", "choice", "The cell's own node, or its node and the neighbouring nodes.", default="node",
            options=_options(("node", "At the node"), ("neighbourhood", "At the node and its neighbours")))
SWITCH_CUES = {
    "density": {"title": "How crowded it is", "range": [0, 1], "unit": "",
                "summary": "Cells at the node divided by the capacity: 0 is empty, 1 is full.",
                "parameters": [{"name": "scope", **_SCOPE}]},
    "field": {"title": "Value of a field", "range": [0, 1], "unit": "",
              "summary": "The concentration of a substance at the cell, such as oxygen.",
              "parameters": [{"name": "field", **_p("Field", "field", "The field that the cell senses.", required=True,
                                                    default=None)}]},
    "gradient": {"title": "Steepness of a field", "range": [0, 1], "unit": "",
                 "summary": "How much a field changes from node to node.",
                 "parameters": [{"name": "field", **_p("Field", "field", "The field whose steepness the cell senses.",
                                                       required=True, default=None)}]},
    "flux": {"title": "How well cells move together", "range": [0, 1], "unit": "",
             "summary": "1 if all cells move in the same direction, 0 if their directions cancel out.",
             "parameters": [{"name": "scope", **_SCOPE},
                            {"name": "normalize", **_p("Divide by the number of cells", "boolean", "Off: many cells that "
                                                       "move together count more than few.", default=True,
                                                       advanced=True)}]},
    "trait": {"title": "A trait of the cell", "range": [0, 1], "unit": "", "when": {"family": IDENTITY},
              "summary": "The value of one of the cell's own traits.",
              "parameters": [{"name": "trait", **_p("Trait", "trait", "The trait that decides.", required=True,
                                                    default=None)}]},
}
SENSED = {"name": "sensed_species", **_p("Cell types that count", "species_list", "The cell types that the cue is computed "
                                         "from.", default=None, when={"species": "several"})}


def _response(name, label, help, default, **extra) -> dict:
    return {"name": name, **_p(label, "number", help, default=default, forms=["number", "trait"], **extra)}


_MAX = _response("max", "Highest probability", "The probability when the response is fully on.", 1.0, min=0.0, max=1.0,
                 step=0.01, limits=[0, 1])
SWITCH_FORMS = [
    {"value": "tanh", "key": "cues", "label": "Switch at a threshold",
     "help": "Little below the threshold, much above it (or the other way round with κ < 0).",
     "formula": "p = max · (1 + tanh(Σ κ (cue − θ))) / 2", "parameters": [_MAX],
     "cue_parameters": [
         _response("kappa", "Steepness κ", "How sharp the switch is. Negative: the probability falls as the cue rises.",
                   1.0, min=-20.0, max=20.0, step=0.1),
         _response("theta", "Threshold θ", "The value of the cue at half of the highest probability.", 0.0, min=0.0,
                   max=1.0, step=0.01)],
     "start": {"max": 0.2, "cues": [{"name": "density", "kappa": 5.0, "theta": 0.5}]}},
    {"value": "hill", "key": "hill", "label": "Saturate (Hill)",
     "help": "Rises with the cue and levels off, like the uptake of a nutrient. With n < 0 it falls.",
     "formula": "p = max · Π cueⁿ / (Kⁿ + cueⁿ)", "parameters": [_MAX],
     "cue_parameters": [
         _response("K", "Half-way value K", "The value of the cue at half of the highest probability.", None, min=0.01,
                   max=1.0, step=0.01, required=True, limits=[0, None]),
         _response("n", "Steepness n", "How sharp the response is. Negative: it falls as the cue rises.", 1.0, min=-6.0,
                   max=6.0, step=0.5)],
     "start": {"max": 0.2, "hill": [{"name": "density", "K": 0.5, "n": 2}]}},
    {"value": "boltzmann", "key": "rate", "label": "Weigh cues (Boltzmann)",
     "help": "The cues raise or lower the odds of switching against staying.",
     "formula": "p = w / (1 + w),  w = rate · exp(Σ β · cue)",
     "parameters": [{"name": "rate", **_p("Base weight", "number", "About the probability where all cues are 0.",
                                          default=None, required=True, min=0.0, max=1.0, step=0.01, limits=[0, None])}],
     "cue_parameters": [_response("beta", "Weight β", "How strongly the cue favours switching.", 1.0, min=-10.0, max=10.0,
                                  step=0.1)],
     "start": {"rate": 0.05, "cues": [{"name": "density", "beta": 3.0}]}},
]

MUTATIONS = {
    "distributions": [
        {"value": "normal", "label": "Up or down, mostly small (normal)", "parameters": [
            {"name": "scale", "label": "Typical size", "default": 0.1, "min": 0.0, "max": 1.0, "step": 0.01}]},
        {"value": "exponential", "label": "Only up, mostly small (exponential)", "parameters": [
            {"name": "scale", "label": "Mean size", "default": 0.1, "min": 0.0, "max": 1.0, "step": 0.01}]},
        {"value": "uniform", "label": "Any value in a range (uniform)", "parameters": [
            {"name": "low", "label": "From", "default": -0.1, "min": -1.0, "max": 1.0, "step": 0.01},
            {"name": "high", "label": "To", "default": 0.1, "min": -1.0, "max": 1.0, "step": 0.01}]},
    ],
    "operations": _options(("add", "Add"), ("subtract", "Subtract"), ("multiply", "Multiply by"), ("set", "Set to")),
    "at_bounds": _options(("clip", "Stop at the limit"), ("redraw", "Draw again")),
    "start": {"probability": 0.1, "traits": {}},
    "effect_start": {"distribution": "normal", "scale": 0.1},
}

# ------------------------------------------------------------------ initial cells and fields


def _place(label="Centre") -> dict:
    return {"name": "center", "label": label, "type": "position", "default": 0.5, "help": "Position from 0 to 1 along "
            "every axis."}


def _number(name, label, default, low, high, step=0.01, help="") -> dict:
    return {"name": name, "label": label, "type": "number", "default": default, "min": low, "max": high, "step": step,
            "help": help}


_AXIS = {"name": "axis", "label": "Along", "type": "axis", "default": 0, "help": "The axis along which the values "
         "change."}
REGION_SHAPES = [
    {"value": "everywhere", "label": "Everywhere", "icon": "grid-3x3", "parameters": []},
    {"value": "disc", "label": "Disc or ball", "icon": "circle", "parameters": [
        _place(), _number("radius", "Radius", 0.1, 0.0, 0.7, help="As a fraction of the shorter side.")]},
    {"value": "rectangle", "label": "Rectangle or stripe", "icon": "square", "parameters": [
        {"name": "from", "label": "From", "type": "position", "default": 0.0, "help": "Lower corner, from 0 to 1."},
        {"name": "to", "label": "To", "type": "position", "default": 0.3, "help": "Upper corner, from 0 to 1."}]},
]
PATTERNS = [
    {"value": "constant", "label": "The same everywhere", "kind": "scalar", "icon": "square",
     "parameters": [_number("value", "Value", 1.0, 0.0, 5.0)]},
    {"value": "gradient", "label": "Gradient", "kind": "scalar", "icon": "trending-up", "parameters": [
        _AXIS, _number("from", "From", 0.0, 0.0, 5.0), _number("to", "To", 1.0, 0.0, 5.0)]},
    {"value": "spot", "label": "Spot", "kind": "scalar", "icon": "circle-dot", "parameters": [
        _place(), _number("width", "Width", 0.15, 0.01, 1.0), _number("height", "Height", 1.0, 0.0, 5.0),
        _number("base", "Background", 0.0, 0.0, 5.0)]},
    {"value": "stripes", "label": "Stripes", "kind": "scalar", "icon": "columns-2", "parameters": [
        _AXIS, _number("period", "Distance of the stripes", 0.25, 0.02, 1.0), _number("low", "Low", 0.0, 0.0, 5.0),
        _number("high", "High", 1.0, 0.0, 5.0)]},
    {"value": "noise", "label": "Random", "kind": "scalar", "icon": "dices", "parameters": [
        _number("mean", "Mean", 1.0, 0.0, 5.0), _number("sd", "Variation", 0.1, 0.0, 2.0)]},
    {"value": "direction", "label": "One direction", "kind": "vector", "icon": "arrow-right", "parameters": [
        _number("angle", "Angle", 0.0, 0.0, 360.0, 1.0, "In degrees, anticlockwise from the right."),
        _number("strength", "Strength", 1.0, 0.0, 5.0)]},
    {"value": "radial", "label": "Away from a point", "kind": "vector", "icon": "maximize", "parameters": [
        _place(), _number("strength", "Strength", 1.0, -5.0, 5.0, help="Negative: towards the point.")]},
    {"value": "vortex", "label": "Around a point", "kind": "vector", "icon": "tornado", "parameters": [
        _place(), _number("strength", "Strength", 1.0, -5.0, 5.0, help="Negative: clockwise.")]},
]


# ------------------------------------------------------------------ the catalogue

def catalogue() -> dict:
    """Everything the interface needs to draw rules, cues, blocks and lattices."""
    from .. import blocks
    from ..fields import _REACTIONS
    from ..model import _package_version
    from ..plugins import list_plugins
    from ..switching import _CUES

    _import_shipped()
    rules = [COMBINATION]
    names = {info.name for info in list_plugins()}
    order = {name: index for index, name in enumerate(RULES)}
    for info in sorted(list_plugins(), key=lambda info: (order.get(info.name, len(order)), info.name)):
        if info.name.startswith("blocks."):  # rules of the block builder describe themselves
            continue
        rules.append(_rule(info))
    from ..pipeline import _REORIENTATION_TERMS

    for name, term in sorted(_REORIENTATION_TERMS.items()):
        if name not in names and not name.startswith("blocks."):  # a term that is no rule of its own
            rules.append(_rule(term.info, term_only=True))
    group_order = {group["name"]: index for index, group in enumerate(GROUPS)}
    rules.sort(key=lambda rule: group_order[rule["group"]])
    return {"version": str(_package_version()), "geometries": GEOMETRIES, "boundaries": BOUNDARIES, "groups": GROUPS, "rules": rules,
            "switch_cues": [*(_switch_cue(name) for name in ("density", "field", "gradient", "flux")),
                            *(_switch_cue(name, function) for name, function in sorted(_CUES.items())
                              if name not in SWITCH_CUES),
                            _switch_cue("trait")],
            "switch_forms": SWITCH_FORMS, "mutations": MUTATIONS,
            "reactions": [_reaction(name, function) for name, function in sorted(_REACTIONS.items())],
            "region_shapes": REGION_SHAPES, "patterns": PATTERNS, "blocks": blocks.catalogue()}


def _import_shipped() -> None:
    """Import the examples and the zoo, whose rules register on import, so that every document finds its rules."""
    from ..examples import example_gallery
    from ..zoo import ENTRIES

    example_gallery()
    for entry in ENTRIES:
        importlib.import_module(f"lgca.zoo.{entry}")


def _families(info) -> list[str]:
    return [family for family in FAMILIES if family in info.backend_families]


def _rule(info, term_only=False) -> dict:
    """The entry of one registered rule: written by hand, or inferred from its signature."""
    written = RULES.get(info.name)
    entry = written or _inferred(info, term_only)
    parameters = []
    for name, described in entry["parameters"].items():
        spec = info.parameter_specs.get(name)
        parameter = {"name": name, "advanced": False, "required": bool(spec and spec.required), "log": False, **described}
        if spec is not None:
            parameter["default"] = _plain(spec.default)
        parameters.append(parameter)
    group = next(group for group in GROUPS if group["name"] == entry["group"])
    return {"name": info.name, "kind": "reorientation" if term_only else info.operator_kind, "families": _families(info),
            "species": "any", "cue": False, "color": group["color"], "needs": [], "start": {}, "builtin": written is not None,
            **entry, "parameters": parameters, **({"cue_only": True} if term_only else {})}


def _inferred(info, term_only) -> dict:
    """A form for a rule that nobody described: labels from the names, types and ranges from the defaults."""
    from ..examples import example_names
    from ..zoo import ENTRIES

    shipped = info.name.partition(".")[0] in {*example_names(), *ENTRIES}
    single_cue = "sensed_species" in info.parameter_specs and "sweeps" in info.parameter_specs
    is_cue = term_only or single_cue
    parameters = {}
    for name, spec in info.parameter_specs.items():
        parameters[name] = dict(CUE_PARAMETERS[name]) if is_cue and name in CUE_PARAMETERS else _guess(name, spec)
    if term_only:
        parameters = {"beta": dict(CUE_PARAMETERS["beta"], default=1.0), **parameters}
    summary = info.description.partition(" (one cue; see")[0]
    return {"title": _words(info.name.rpartition(".")[2]), "group": "models" if shipped else "custom",
            "summary": _plain_text(summary) or "A rule of your own, written in Python.", "formula": "", "icon": "code",
            "cue": is_cue, "species": "any" if term_only or _multispecies(info) else "one", "parameters": parameters}


def _multispecies(info) -> bool:
    return "multispecies" in info.backend_families or not {"classical", "nove"} & set(info.backend_families)


def _guess(name, spec) -> dict:
    default, text = spec.default, _plain_text(spec.description)
    label = _words(name)
    known = {"species": "species_list", "sensed_species": "species_list", "channels": "channels", "field": "field",
             "trait": "trait", "mutation": "mutation"}
    if spec.allowed_values is not None:
        return _p(label, "choice", text, options=_options(*((value, _words(str(value))) for value in spec.allowed_values)))
    if name in known:
        return _p(label, known[name], text)
    if isinstance(default, bool) or spec.type_label == "boolean":
        return _p(label, "boolean", text)
    if spec.type_label in ("positive integer", "non-negative integer"):
        low = int(spec.type_label == "positive integer")
        return _p(label, "integer", text, min=low, max=max(10, 5 * int(default or 0)), step=1, limits=[low, None])
    if spec.type_label == "probability":
        return _p(label, "number", text, min=0.0, max=1.0, step=0.01, limits=[0, 1])
    if isinstance(default, (int, float)) and math.isfinite(default):
        words = f"{name} {text}".lower()
        if 0 <= default <= 1 and any(word in words for word in ("probab", "rate", "fraction", "chance")):
            return _p(label, "number", text, min=0.0, max=1.0, step=0.01)
        size = 10.0 ** math.ceil(math.log10(abs(default))) if default else 1.0
        top = max(size, 4 * abs(default))
        return _p(label, "number", text, min=-top if default < 0 else 0.0, max=top, step=size / 100)
    if spec.required and default is None and spec.type_label == "finite scalar":
        return _p(label, "number", text, min=0.0, max=1.0, step=0.01)
    if isinstance(default, str) and ("field" in name or "field" in text.lower()):
        return _p(label, "field", text)
    return _p(label, "json", text)


def _switch_cue(name, function=None) -> dict:
    described = SWITCH_CUES.get(name)
    if described is None:
        import inspect

        from ..operator_base import ParameterSpec

        parameters = []
        for argument in list(inspect.signature(function).parameters.values())[1:]:
            required = argument.default is argument.empty
            spec = ParameterSpec(default=None if required else argument.default, required=required)
            parameters.append({"name": argument.name, "default": _plain(spec.default), "required": required,
                               **_guess(argument.name, spec)})
        doc = (inspect.getdoc(function) or "").split("\n\n")[0]
        described = {"title": _words(name), "range": [0, 1], "unit": "", "summary": _plain_text(doc),
                     "parameters": parameters}
    extra = [] if name in ("trait", "field", "gradient") else [SENSED]
    return {"name": name, "when": {}, **described, "parameters": [
        {"advanced": False, "required": False, **parameter} for parameter in (*described["parameters"], *extra)]}


def _reaction(name, function) -> dict:
    import inspect

    from ..operator_base import ParameterSpec

    parameters = []
    for argument in list(inspect.signature(function).parameters.values())[2:]:
        required = argument.default is argument.empty
        spec = ParameterSpec(default=None if required else argument.default, required=required)
        parameters.append({"name": argument.name, "default": _plain(spec.default), "required": required, "advanced": False,
                           **_guess(argument.name, spec)})
    return {"name": name, "title": _words(name.rpartition(".")[2]), "parameters": parameters,
            "summary": _plain_text((inspect.getdoc(function) or "").split("\n\n")[0])}


def _words(name) -> str:
    text = str(name).replace("_", " ").strip()
    return text[:1].upper() + text[1:]


def _plain_text(text) -> str:
    return " ".join(str(text or "").replace("``", "").replace("`", "").split())


def _plain(value):
    """A default as JSON: anything else than plain data is shown as absent."""
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if hasattr(value, "tolist"):
        return _plain(value.tolist())
    return value if value is None or isinstance(value, (bool, int, float, str)) else None


def describe_operators(document) -> list[dict]:
    """One plain sentence per rule of the document, with its current values: ``[{id, summary}]``."""
    from .describe import describe

    return [{"id": operator.get("_id"), "summary": describe(operator, document)}
            for operator in document["model"]["dynamics"]["operators"]]


def check_blocks(payload) -> dict:
    """Whether a program of blocks is valid, what it does in words, and in Python (contract, "Blocks")."""
    from .describe import check

    return check(payload)
