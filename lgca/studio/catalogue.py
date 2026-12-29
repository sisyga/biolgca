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
     "help": "Where cells go"},
    {"name": "growth", "title": "Growth and death", "color": "var(--growth)", "icon": "sprout",
     "help": "Division and death"},
    {"name": "switching", "title": "Switching", "color": "var(--switching)", "icon": "split",
     "help": "Changes of type or between moving and resting"},
    {"name": "fields", "title": "Fields", "color": "var(--fields)", "icon": "waves",
     "help": "Substances that spread, decay, and react with cells"},
    {"name": "evolution", "title": "Evolution", "color": "var(--evolution)", "icon": "dna",
     "help": "Individual cells whose daughters inherit traits with small changes"},
    {"name": "models", "title": "Ready-made models", "color": "var(--logic)", "icon": "book-open",
     "help": "From publications and examples"},
    {"name": "custom", "title": "Your own rules", "color": "var(--custom)", "icon": "blocks",
     "help": "From blocks or Python"},
]

GEOMETRIES = [
    {"value": "lin", "label": "Line", "dimensions": 1, "velocitychannels": 2, "default_dims": [150],
     "axes": ["x"], "icon": "minus",
     "help": "Left or right. Time is the second axis."},
    {"value": "square", "label": "Square", "dimensions": 2, "velocitychannels": 4, "default_dims": [60, 60],
     "axes": ["x", "y"], "icon": "square",
     "help": "4 directions. Patterns may line up with the axes."},
    {"value": "hex", "label": "Hexagonal", "dimensions": 2, "velocitychannels": 6, "default_dims": [60, 60],
     "axes": ["x", "y"], "icon": "hexagon", "even_axis": 1,
     "help": "6 directions: patterns look the same all around. A periodic lattice needs an even number of "
             "rows."},
    {"value": "cubic", "label": "Cubic", "dimensions": 3, "velocitychannels": 6, "default_dims": [20, 20, 20],
     "axes": ["x", "y", "z"], "icon": "box",
     "help": "6 directions along the axes."},
    {"value": "moore", "label": "Cubic with diagonals", "dimensions": 3, "velocitychannels": 26,
     "default_dims": [16, 16, 16], "axes": ["x", "y", "z"], "icon": "box",
     "help": "All 26 neighbours of a cube. Slower."},
]

BOUNDARIES = [
    {"value": "periodic", "label": "Periodic", "icon": "repeat",
     "help": "Cells that leave on one side return on the other."},
    {"value": "reflecting", "label": "Walls", "icon": "square",
     "help": "Cells bounce back."},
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
               "When more cells want to switch or divide than channels are free.", advanced=True,
               options=_options(("legacy", "Only as many cells try as fit"),
                                ("reject", "All try; those without room fail")), when={"family": EXCLUSION})
DENSITY = _p("Cells that count", "choice",
             "Crowding of its node, or the mean with the neighbours.",
             options=_options(("node", "At the node"), ("neighbourhood", "At the node and its neighbours")))
SPECIES = _p("Cell types", "species_list", "Cell types that this rule acts on.",
             when={"species": "several"})
CHANNELS = _p("Which cells", "channels",
              "All cells, only moving ones, or only resting ones.", advanced=True)
MUTATION = _p("Mutation of daughters", "mutation",
              "How daughters differ from their mother.", when={"family": IDENTITY})
FAMILY = _p("Mutants found a family", "boolean",
            "A family number for every mutant, to follow the clones.",
            when={"family": IDENTITY}, advanced=True)

# parameters that every cue has when it stands alone as a rule; in a combination of cues, `level` says where
# they are written: "term" in the term itself, "rule" in the parameters of the combination
CUE_PARAMETERS = {
    "beta": _p("Strength β", "number",
               "0: a random walk. Negative: the opposite.", min=-5.0, max=5.0, step=0.1, level="term"),
    "species": _p("Cell types that move", "species_list",
                  "Cell types that turn.",
                  when={"species": "several"}, level="rule"),
    "sensed_species": _p("Cell types they sense", "species_list",
                         "Cell types that the cue reads.", when={"species": "several"}, level="term"),
    "trait": _p("Trait that scales β", "trait",
                "Multiplies the strength, so that every cell responds in its own way.", when={"family": IDENTITY},
                advanced=True, level="term"),
    "channels": {**CHANNELS, "level": "rule"},
    "sweeps": _p("Sampling sweeps", "integer",
                 "Sampling steps when every cell has its own strength. 10 is enough in most models.", min=1, max=50,
                 step=1, advanced=True,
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
        "summary": "Every cell picks a random channel: diffusion.",
        "formula": "P(channel) = 1 / number of channels",
        "start": {}, "parameters": {"channels": {**CHANNELS, "advanced": False}, "species": SPECIES}},
    "polar_alignment": _cue(
        "Align with neighbours", "Cells turn the way their neighbours move. Strong alignment makes flocks.",
        "P(s′) ∝ exp(β · J(neighbours) · J(s′))", "compass", senses=True,
        beta={"min": 0.0, "max": 6.0,   # "drag it to the end" has to mean no alignment; a smaller number can be typed
              "help": "0: a random walk. Negative: against the neighbours."},
        include_center=_p("Include the cell's own node", "boolean", "Count the cells at the same node."),
        normalize=_p("Follow the average direction", "boolean",
                     "Off: many neighbours pull more than few. On: only their mean direction counts.")),
    "nematic_alignment": _cue(
        "Align along an axis", "Cells move along the axis of their neighbours, either way, like elongated "
                               "cells.", "P(s′) ∝ exp(β · Σ (cₖ · cᵢ)² − |cₖ|² |cᵢ|² / d)",
        "equal", senses=True, beta={"min": -2.0, "max": 6.0}),
    "persistent_walk": _cue(
        "Keep the direction", "Cells keep their direction: a persistent random walk.",
        "P(s′) ∝ exp(β · J(s) · J(s′))", "arrow-right", beta={"min": -2.0, "max": 6.0}),
    "aggregation": _cue(
        "Move towards other cells", "Cells move towards more cells and form clusters.",
        "P(s′) ∝ exp(β · ∇ρ · J(s′))", "magnet", senses=True, beta={"min": -3.0, "max": 6.0}),
    "steric_repulsion": _cue(
        "Avoid crowded neighbours", "Cells avoid crowded neighbouring nodes.",
        "P(s′) ∝ exp(−β · Σ ρ(neighbour ahead))", "move-3d", senses=True, beta={"min": -2.0, "max": 5.0},
        start={"beta": 1.0}),
    "chemotaxis": _cue(
        "Follow a signal", "Cells move towards more of a field, such as a signal.",
        "P(s′) ∝ exp(β · ∇f · J(s′))", "trending-up", needs=["scalar_field"],
        beta={"min": -50.0, "max": 50.0, "step": 0.5,
              "help": "Negative: cells flee. A shallow gradient needs a large β."},
        start={"beta": 10.0},
        field=_p("Field", "field", "The field that cells follow.")),
    "directed_motion": _cue(
        "Drift along a flow", "Cells drift along a vector field, such as a flow or a force.",
        "P(s′) ∝ exp(β · g · J(s′))", "wind", needs=["vector_field"], start={"beta": 1.0},
        field=_p("Vector field", "vector_field", "Direction and strength of the drift.")),
    "contact_guidance": _cue(
        "Move along fibres", "Cells move along fibres, either way, as on aligned collagen.",
        "P(s′) ∝ exp(β · Σ (n · cᵢ)² − |cᵢ|² / d)", "route", needs=["vector_field"], beta={"min": -2.0, "max": 6.0},
        field=_p("Fibre direction", "vector_field", "Direction of the fibres; its length does not matter.")),
    "resting_bias": _cue(
        "Prefer to rest", "The larger β, the more cells stay.",
        "P(s′) ∝ exp(β · number of resting cells)", "pause", needs=["rest_channels"], start={"beta": 1.0}),
    "resting": _cue(
        "Rest with a probability", "Cells rest with a probability that may depend on their surroundings. "
                                   "Combine it with other cues.", "P(rest) = p(surroundings)", "circle-pause",
        needs=["rest_channels"], start={"beta": 1.0},
        beta={"min": 0.0, "max": 3.0, "advanced": True,
              "help": "1: exactly the given probability. 0: no effect."},
        probability=_p("Probability to rest", "probability", "A number, or a response to the surroundings.",
                       forms=["number", "cues"],
                       effective={"cues": [{"name": "density", "kappa": 5.0, "theta": 0.75}]})),
    "go_or_rest": {
        "title": "Rest or move", "group": "switching", "icon": "split", "needs": ["rest_channels"],
        "summary": "Crowded cells rest (κ > 0) or move (κ < 0).",
        "formula": "P(rest) = (1 + tanh(κ (ρ − θ))) / 2", "start": {"kappa": 5.0, "theta": 0.75},
        "parameters": {
            "kappa": _p("Steepness κ", "number", "Sharpness of the switch. Negative: crowded cells move.",
                        min=-15.0, max=15.0, step=0.1, effective=5.0,
                        forms=["number", "species", "trait"], unless="probability"),
            "theta": _p("Threshold θ", "number", "Crowding at which half of the cells rest (0: empty, 1: "
                                                 "full).",
                        min=0.0, max=1.5, step=0.01, effective=0.75, forms=["number", "species", "trait"],
                        unless="probability"),
            "probability": _p("Another response", "probability", "In place of κ and θ, when resting depends on "
                                                                 "something else, such as oxygen.", forms=["number",
                                                                                                           "cues"], advanced=True,
                              unless=["kappa", "theta"]),
            "density": {**DENSITY, "unless": "probability"}, "species": SPECIES, "when_full": WHEN_FULL}},
    "go_or_grow.switch": {
        "title": "Switch between moving and resting type", "group": "switching", "icon": "split", "species": "two",
        "needs": ["rest_channels"],
        "summary": "Moving cells (first type) become resting cells (second type) in crowds, and back.",
        "formula": "P(moving → resting) = (1 + tanh(κ (ρ − θ))) / 2", "start": {"kappa": 5.0, "theta": 0.75},
        "parameters": {
            "kappa": _p("Steepness κ", "number", "Sharpness of the switch. Negative: crowded cells move.",
                        min=-15.0, max=15.0, step=0.1),
            "theta": _p("Threshold θ", "number", "Crowding at which half of the cells rest (0: empty, 1: "
                                                 "full).",
                        min=0.0, max=1.5, step=0.01),
            "density": DENSITY, "when_full": WHEN_FULL}},
    "phenotype_switch": {
        "title": "Change cell type", "group": "switching", "icon": "git-branch", "species": "several",
        "summary": "Cells change their type, at fixed rates or in response to their surroundings.",
        "formula": "P(a → b) = rate[a][b]", "start": {},
        "parameters": {
            "rates": _p("Switching probabilities", "rates", "Row a, column b: probability per step that type "
                                                            "a becomes type b. Each row adds up to at most "
                                                            "1.", entries="probability",
                        diagonal=False, rows="at most 1", forms=["number", "cues"]),
            "channels": _p("Where switched cells go", "channels", "Channels of a cell after the change.", advanced=True,
                           options=_options(("all", "Any channel"), ("velocity", "Moving"), ("rest", "Resting"),
                                            ("same", "Keep the channel")))}},
    "trait_switch": {
        "title": "Change a trait", "group": "switching", "icon": "sliders-horizontal", "needs": ["trait"],
        "summary": "Cells change a trait during their life, for example start to align.",
        "formula": "trait → new value with probability p", "start": {},
        "parameters": {"switch": _p("Events", "mutation", "Which trait, how, and how likely.", events=True),
                       "new_family": {**FAMILY, "label": "Changed cells found a family"}}},
    "birth_death": {
        "title": "Divide and die", "group": "growth", "icon": "sprout",
        "summary": "Cells divide and die. Crowding slows division.",
        "formula": "P(divide) = r · (1 − n / K),  P(die) = d", "start": {"birth_rate": 0.1, "death_rate": 0.01},
        "parameters": {
            "birth_rate": _p("Division probability r", "probability", "Probability per step, if there is room.",
                             min=0.0, max=0.5, step=0.005, limits=[0, 1], unit="per step",
                             forms=["number", "species", "trait", "cues"]),
            "death_rate": _p("Death probability d", "probability", "Probability per step.", min=0.0,
                             max=0.2, step=0.002, limits=[0, 1], unit="per step",
                             forms=["number", "species", "trait", "cues"]),
            "crowding": _p("Crowding slows division", "boolean", "On: crowding lowers the rate. Off: the full "
                                                                 "rate until the node is full."),
            "species": SPECIES, "channels": {**CHANNELS, "help": "Which cells divide and die, and where daughters "
                                                                 "go."},
            "mutation_matrix": _p("Type of the daughters", "rates", "Row a, column b: probability that a daughter of "
                                                                    "type a has type b. Each row adds up to 1.",
                                                                    entries="number",
                                  diagonal=True, rows="1", when={"family": COUNTED, "species": "several"},
                                  advanced=True),
            "mutation": MUTATION, "new_family": FAMILY}},
    "go_or_grow.growth": {
        "title": "Resting cells divide", "group": "growth", "icon": "sprout", "species": "one or two",
        "needs": ["rest_channels"],
        "summary": "Go or grow: only resting cells divide; all may die.",
        "formula": "P(divide | resting) = r_b,  P(die) = r_d", "start": {"r_b": 0.2, "r_d": 0.01},
        "parameters": {
            "r_b": _chance("Division probability r_b", "Probability per step.", 0.5,
                           forms=["number", "trait"]),
            "r_d": _chance("Death probability r_d", "Probability per step.", 0.2,
                           forms=["number", "trait"]),
            "r_d_resting": _chance("Death probability of resting cells", "Empty: the same rate as moving cells.",
                                   0.2, forms=["number", "trait"], advanced=True,
                                   nullable=True),
            "mutation": MUTATION, "new_family": FAMILY, "when_full": WHEN_FULL}},
    "pde": {
        "title": "Let a field spread and react", "group": "fields", "icon": "waves", "needs": ["scalar_field"],
        "summary": "Diffusion, decay, release and uptake: oxygen, a signal, a drug.",
        "formula": "∂c/∂t = D Δc − ∇·(v c) + P − L c", "start": {"diffusion": 1.0, "decay": 0.05},
        "parameters": {
            "field": _p("Field", "field", "The field that changes."),
            "diffusion": _p("Diffusion D", "number", "In nodes² per step.", min=0.0,
                            max=20.0, step=0.1, limits=[0, None], unit="nodes² per step"),
            "decay": _p("Decay", "number", "Fraction lost per step.", min=0.0, max=1.0,
                        step=0.005, limits=[0, None], unit="per step"),
            "cells": _p("What cells do", "pde_cells", "Release or uptake by cells."),
            "production": _p("Constant supply", "number", "Added per node and step, without cells: a "
                                                          "number, or a field such as a map of vessels.", min=0.0,
                                                          max=1.0,
                             step=0.01, limits=[0, None], forms=["number", "field"]),
            "boundary": _p("At the edge", "pde_boundary", "Closed, or a fixed concentration beyond the "
                                                          "edge, such as oxygen from outside. A periodic "
                                                          "lattice has a periodic field."),
            "advection": _p("Flow", "advection", "A flow that carries the substance.", advanced=True),
            "reactions": _p("Reactions", "reactions", "Reactions registered in Python.", advanced=True),
            "solver": _p("Time scale", "choice", "“Always in balance” suits substances much faster than "
                                                 "cells, such as oxygen; something must remove them.",
                         options=_options(("implicit", "Step by step"), ("steady", "Always in balance"),
                                          ("explicit", "Step by step, error controlled")), advanced=True),
            "solver_options": _p("Solver options", "json", "Numerical settings, for example {\"substeps\": 4}.",
                                 advanced=True)}},
    "excitable_medium": {
        "title": "Excitable medium", "group": "models", "icon": "radio", "species": "one or two",
        "needs": ["rest_channels"],
        "summary": "Moving cells excite their surroundings, resting cells hold the wave back, as in heart "
                   "muscle.",
        "formula": "x → x + x² (1 + (y + β)/α),  x → x − x³ − x (y + β)/α", "start": {},
        "parameters": {
            "alpha": _p("Excitability α", "number", "How easily the medium is excited.", min=0.2, max=2.0, step=0.01),
            "beta": _p("Threshold β", "number", "How strong a stimulus must be to start a wave.", min=0.0, max=0.3,
                       step=0.005),
            "N": _p("Fast reactions per step", "integer", "How much faster excitation is than recovery.", min=1,
                    max=100,
                    step=1)}},
    "custom.rest_or_align": {
        "title": "Rest or align", "group": "models", "icon": "compass", "needs": ["rest_channels"],
        "summary": "Cells align or rest. An example of a rule in Python.",
        "formula": "P(s′) ∝ exp(β · J(neighbours) · J(s′) + α · resting cells)", "start": {},
        "parameters": {
            "beta": _p("Alignment β", "number", "How strongly cells align with their neighbours.", min=0.0, max=6.0,
                       step=0.1),
            "alpha": _p("Preference to rest α", "number", "How strongly cells prefer to rest.", min=-2.0, max=6.0,
                        step=0.1)}},
}

_R_B = _chance("Initial division probability r_b", "Division probability of the first cells; daughters "
                                                   "inherit it.", 0.5)
_R_D = _chance("Death probability r_d", "Probability per step.", 0.2)
_KAPPA = _p("Initial steepness κ", "number", "Sharpness of the switch to resting in the first cells; each "
                                             "cell has its own.", min=-15.0, max=15.0, step=0.1)
_THETA = _p("Threshold θ", "number", "Crowding at which half of the cells rest.", min=0.0, max=1.5,
            step=0.01)
_KAPPA_STD = _p("Mutation of κ", "number", "Standard deviation of the change of κ per division.", min=0.0,
                max=1.0, step=0.01, limits=[0, None])
_FITNESS = _p("Gain per mutation", "number", "Factor on the division probability.", min=1.0,
              max=2.0, step=0.01, limits=[0, None])
_R_M = _chance("Mutation probability", "Probability that a daughter mutates.", 0.1)
_A_MAX = _p("Highest division probability", "number", "Upper limit of the division probability.", min=0.0,
            max=1.0, step=0.01, limits=[0, 1], advanced=True)

RULES.update({
    "birthdeath_discrete": {
        "title": "Growth with small mutation steps", "group": "evolution", "icon": "dna",
        "summary": "Daughters divide a little faster or slower than their mothers. Fast growers take over.",
        "formula": "r_b(daughter) = r_b ± Δ", "start": {},
        "parameters": {"r_b": _R_B, "r_d": _R_D, "drb": _p("Size of a mutation Δ", "number",
                                                           "Change of the division probability per "
                                                                                             "mutation.", min=0.0,
                                                                                             max=0.1, step=0.001, limits=[0, None]),
                       "pmut": _chance("Mutation probability", "Probability that a daughter mutates."),
                       "a_max": _A_MAX}},
    "birthdeath_cancerdfe": {
        "title": "Driver and passenger mutations", "group": "evolution", "icon": "dna",
        "summary": "Rare mutations speed up division (drivers), frequent ones slow it a little "
                   "(passengers), as in tumours.",
        "formula": "r_b + Exp(s_d) with p_d,  r_b − Exp(s_p) with p_p", "start": {},
        "parameters": {
            "r_b": _R_B, "r_d": _R_D,
            "p_d": _p("Driver probability", "number", "Probability that a daughter gets a helpful mutation.", min=1e-6,
                      max=1e-1, step=1e-6, log=True, limits=[0, 1]),
            "p_p": _chance("Passenger probability", "Probability that a daughter gets a harmful mutation."),
            "s_d": _p("Mean gain by a driver", "number", "Empty: a tenth of the initial probability.", min=0.0,
                      max=0.2, step=0.001, limits=[0, None], nullable=True, advanced=True),
            "s_p": _p("Mean loss by a passenger", "number", "Empty: a thousandth of the initial probability.",
                      min=0.0, max=0.02, step=0.0001, limits=[0, None], nullable=True,
                      advanced=True),
            "a_max": _A_MAX,
            "gamma": _p("Preference to rest", "number", "How strongly cells prefer to rest.", min=-5.0, max=5.0,
                        step=0.1,
                        advanced=True)}},
    "go_and_grow_mutations": {
        "title": "Growth with clones", "group": "evolution", "icon": "dna",
        "summary": "A mutant founds a clone, with or without an advantage.",
        "formula": "r_b(mutant) = gain · r_b", "start": {},
        "parameters": {
            "r_b": _R_B, "r_d": _R_D, "r_m": _R_M,
            "effect": _p("Effect of a mutation", "choice", "Faster division, or only a new label.",
                         options=_options(("passenger_mutation", "None (a neutral label)"),
                                          ("driver_mutation", "Divides faster"))),
            "fitness_increase": _FITNESS}},
    "evo_steric": {
        "title": "Evolving cells that push apart", "group": "evolution", "icon": "dna", "needs": ["rest_channels"],
        "summary": "Mutants divide faster, and all cells avoid crowds, as at the edge of a colony.",
        "formula": "r_b(mutant) = gain · r_b;  cells avoid crowded nodes", "start": {},
        "parameters": {
            "r_b": _R_B, "r_d": _chance("Death probability r_d", "Per step. Empty: just below the initial "
                                                                 "division probability (98 %).", 0.2, nullable=True),
            "r_m": _R_M, "fitness_increase": _FITNESS,
            "alpha": _p("Repulsion", "number", "How strongly cells avoid crowded neighbours.", min=0.0, max=6.0,
                        step=0.1),
            "gamma": _p("Preference to rest", "number", "How strongly cells prefer to rest.", min=-2.0, max=6.0,
                        step=0.1)}},
    "go_or_grow_kappa": {
        "title": "Go-or-grow that evolves", "group": "evolution", "icon": "dna", "needs": ["rest_channels"],
        "summary": "Cells move or divide. Their response to crowding is inherited and evolves.",
        "formula": "κ(daughter) = κ + N(0, σ)", "start": {},
        "parameters": {"r_b": _chance("Division probability r_b", "Probability per step.",
                                      0.5), "r_d": _R_D, "kappa": _KAPPA, "theta": _THETA, "kappa_std": _KAPPA_STD}},
    "go_or_grow_kappa_chemo": {
        "title": "Evolving go-or-grow with attraction", "group": "evolution", "icon": "dna", "needs": ["rest_channels"],
        "summary": "As “Go-or-grow that evolves”, and moving cells head for places with many cells.",
        "formula": "κ(daughter) = κ + N(0, σ);  cells climb ∇ρ", "start": {},
        "parameters": {"r_b": _chance("Division probability r_b", "Probability per step.",
                                      0.5), "r_d": _R_D, "kappa": _KAPPA, "theta": _THETA, "kappa_std": _KAPPA_STD,
                       "beta": _p("Attraction β", "number", "Negative: they avoid crowds.", min=-20.0, max=20.0,
                                  step=0.5)}},
    "go_or_grow_glioblastoma": {
        "title": "Brain tumour with evolving clones", "group": "evolution", "icon": "dna", "needs": ["rest_channels"],
        "summary": "Cells move or divide. Mutants divide faster and respond differently to crowding.",
        "formula": "mutant: r_b · gain,  κ + N(0, σ)", "start": {},
        "parameters": {"r_b": _R_B, "r_d": _R_D, "r_m": _R_M, "fitness_increase": _FITNESS, "kappa": _KAPPA,
                       "theta": _THETA, "kappa_std": _KAPPA_STD}},
    # rules that examples and zoo entries register
    "tumour_spheroid.stir": {
        "title": "Stirred medium around the cells", "group": "models", "icon": "waves", "needs": ["scalar_field"],
        "summary": "Marks the medium away from the cells, where the concentration stays constant.",
        "formula": "medium = 1 farther than the layer from any cell", "start": {},
        "parameters": {"field": _p("Field", "field", "The field that marks the stirred medium."),
                       "layer": _p("Unstirred layer", "number",
                                   "Thickness of the layer around the cells that is not mixed, "
                                   "in nodes.", min=0.0, max=10.0, step=0.5, limits=[0, None], unit="nodes")}},
    "jamming.influx": {
        "title": "Cells flow in", "group": "models", "icon": "log-in",
        "summary": "New cells keep coming at the source nodes.",
        "formula": "P(fill a free channel) = rate", "start": {},
        "parameters": {"source": _p("Source", "field", "Cells come in where this field is positive."),
                       "rate": _chance("Rate", "Probability per step and free channel.")}},
    "jamming.degradation": {
        "title": "Cells break down the matrix", "group": "models", "icon": "eraser", "needs": ["scalar_field"],
        "summary": "Cells clear the matrix so that others can follow.",
        "formula": "matrix → matrix · (1 − α n / K)", "start": {},
        "parameters": {"field": _p("Matrix field", "field", "Density of the matrix."),
                       "alpha": _p("Rate α", "number", "With 1, a full node clears the matrix in one step.",
                                   min=0.0, max=1.0, step=0.01, limits=[0, None])}},
})

COMBINATION = {
    "name": "reorientation", "type": "reorientation", "title": "Combine several cues", "group": "movement",
    "kind": "reorientation", "families": FAMILIES, "species": "any", "icon": "compass", "color": "var(--movement)",
    "cue": False, "needs": [], "start": {},
    "summary": "Several cues in one decision, such as alignment and a signal.",
    "formula": "P(s′) ∝ exp(β₁ · cue₁ + β₂ · cue₂ + …)",
    "template": {"type": "reorientation", "sampler": "boltzmann", "parameters": {},
                 "terms": [{"name": "polar_alignment", "beta": 2.0, "parameters": {}, "species": None, "trait": None,
                            "sensed_species": None}]},
}

# ------------------------------------------------------------------ responses of probabilities to cues

_SCOPE = _p("Where", "choice", "Its node, or with the neighbouring nodes.", default="node",
            options=_options(("node", "At the node"), ("neighbourhood", "At the node and its neighbours")))
SWITCH_CUES = {
    "density": {"title": "How crowded it is", "range": [0, 1], "unit": "",
                "summary": "0 is empty, 1 is full (the capacity).",
                "parameters": [{"name": "scope", **_SCOPE}]},
    "field": {"title": "Value of a field", "range": [0, 1], "unit": "",
              "summary": "Concentration at the cell, such as oxygen.",
              "parameters": [{"name": "field", **_p("Field", "field", "The field that the cell senses.", required=True,
                                                    default=None)}]},
    "gradient": {"title": "Steepness of a field", "range": [0, 1], "unit": "",
                 "summary": "Change of the field from node to node.",
                 "parameters": [{"name": "field", **_p("Field", "field", "The field whose steepness the cell senses.",
                                                       required=True, default=None)}]},
    "flux": {"title": "How well cells move together", "range": [0, 1], "unit": "",
             "summary": "1: all the same way. 0: directions cancel out.",
             "parameters": [{"name": "scope", **_SCOPE},
                            {"name": "normalize", **_p("Divide by the number of cells", "boolean",
                                                       "Off: many cells that "
                                                       "move together count more than few.", default=True,
                                                       advanced=True)}]},
    "trait": {"title": "A trait of the cell", "range": [0, 1], "unit": "", "when": {"family": IDENTITY},
              "summary": "One of the cell's own traits.",
              "parameters": [{"name": "trait", **_p("Trait", "trait", "The trait that decides.", required=True,
                                                    default=None)}]},
}
SENSED = {"name": "sensed_species", **_p("Cell types that count", "species_list", "Cell types that the cue reads.",
                                         default=None, when={"species": "several"})}


def _response(name, label, help, default, **extra) -> dict:
    return {"name": name, **_p(label, "number", help, default=default, forms=["number", "trait"], **extra)}


_MAX = _response("max", "Highest probability", "Highest probability.", 1.0, min=0.0, max=1.0,
                 step=0.01, limits=[0, 1])
SWITCH_FORMS = [
    {"value": "tanh", "key": "cues", "label": "Switch at a threshold",
     "help": "Low below the threshold, high above it (reversed for κ < 0).",
     "formula": "p = max · (1 + tanh(Σ κ (cue − θ))) / 2", "parameters": [_MAX],
     "cue_parameters": [
         _response("kappa", "Steepness κ", "Sharpness. Negative: falls as the cue rises.",
                   1.0, min=-20.0, max=20.0, step=0.1),
         _response("theta", "Threshold θ", "Cue at half the highest probability.", 0.0, min=0.0,
                   max=1.0, step=0.01)],
     "start": {"max": 0.2, "cues": [{"name": "density", "kappa": 5.0, "theta": 0.5}]}},
    {"value": "hill", "key": "hill", "label": "Saturate (Hill)",
     "help": "Rises and levels off, like uptake of a nutrient. With n < 0 it falls.",
     "formula": "p = max · Π cueⁿ / (Kⁿ + cueⁿ)", "parameters": [_MAX],
     "cue_parameters": [
         _response("K", "Half-way value K", "Cue at half the highest probability.", None, min=0.01,
                   max=1.0, step=0.01, required=True, limits=[0, None]),
         _response("n", "Steepness n", "Sharpness. Negative: falls as the cue rises.", 1.0, min=-6.0,
                   max=6.0, step=0.5)],
     "start": {"max": 0.2, "hill": [{"name": "density", "K": 0.5, "n": 2}]}},
    {"value": "boltzmann", "key": "rate", "label": "Weigh cues (Boltzmann)",
     "help": "Cues change the odds of switching.",
     "formula": "p = w / (1 + w),  w = rate · exp(Σ β · cue)",
     "parameters": [{"name": "rate", **_p("Base weight", "number", "Roughly the probability at cue 0.",
                                          default=None, required=True, min=0.0, max=1.0, step=0.01, limits=[0, None])}],
     "cue_parameters": [_response("beta", "Weight β", "Strength of the cue.", 1.0, min=-10.0, max=10.0,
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
    {"value": "area", "label": "Area", "kind": "scalar", "icon": "scan", "parameters": [
        _place(), {"name": "size", "label": "Size", "type": "position", "default": 0.3,
                   "help": "Fractions of the lattice. 1: from edge to edge."},
        _number("value", "Inside", 1.0, 0.0, 5.0), _number("base", "Outside", 0.0, 0.0, 5.0)]},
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
    from .python_rules import MARK, enabled
    from .python_templates import TEMPLATES, WORDS

    _import_shipped()
    rules = [COMBINATION]
    names = {info.name for info in list_plugins()}
    order = {name: index for index, name in enumerate(RULES)}
    for info in sorted(list_plugins(), key=lambda info: (order.get(info.name, len(order)), info.name)):
        # rules of the block builder describe themselves, and so do those written in Python inside a document
        if info.name.startswith(("blocks.", "python.")) or MARK in info.name:
            continue
        rules.append(_rule(info))
    from ..pipeline import _REORIENTATION_TERMS

    for name, term in sorted(_REORIENTATION_TERMS.items()):
        if name not in names and not name.startswith("blocks.") and MARK not in name:  # a term that is no rule of its own
            rules.append(_rule(term.info, term_only=True))
    group_order = {group["name"]: index for index, group in enumerate(GROUPS)}
    rules.sort(key=lambda rule: group_order[rule["group"]])
    return {"version": str(_package_version()), "geometries": GEOMETRIES, "boundaries": BOUNDARIES,
            "groups": GROUPS, "rules": rules,
            "switch_cues": [*(_switch_cue(name) for name in ("density", "field", "gradient", "flux")),
                            *(_switch_cue(name, function) for name, function in sorted(_CUES.items())
                              if name not in SWITCH_CUES),
                            _switch_cue("trait")],
            "switch_forms": SWITCH_FORMS, "mutations": MUTATIONS,
            "python": {"templates": TEMPLATES, "words": WORDS} if enabled() else None,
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
        parameter = {"name": name, "advanced": False, "required": bool(spec and spec.required), "log": False,
                     **described}
        if spec is not None:
            parameter["default"] = _plain(spec.default)
        parameters.append(parameter)
    group = next(group for group in GROUPS if group["name"] == entry["group"])
    return {"name": info.name, "kind": "reorientation" if term_only else info.operator_kind,
            "families": _families(info),
            "species": "any", "cue": False, "color": group["color"], "needs": [], "start": {},
            "builtin": written is not None,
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
        return _p(label, "choice", text, options=_options(*((value,
                                                             _words(str(value))) for value in spec.allowed_values)))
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
        parameters.append({"name": argument.name, "default": _plain(spec.default), "required": required,
                           "advanced": False,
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
