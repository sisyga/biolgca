"""Ready-made steps of a rule and the words by which blocks are found.

A phrase is one statement with everything inside that a common wish needs, such as "cells climb the gradient
of a signal": the block builder offers it whole, to be changed afterwards. Keywords are what a biologist
would type into the search field ("proliferation", "apoptosis"), which the messages of the blocks avoid.
"""

from __future__ import annotations

from typing import Any

__all__ = ["KEYWORDS", "PHRASES"]


def _calculate(a, op, b):
    return {"block": "arithmetic", "op": op, "a": a, "b": b}


def _count(species=None, where="here"):
    return {"block": "count", "species": species, "channels": "all", "where": where}


def _field(where="here"):
    return {"block": "field", "field": None, "where": where}


def _crowding(where="here"):
    return {"block": "crowding", "where": where}


def _choose(vector, strength=2, species=None):
    cues = vector if isinstance(vector, list) else [_along(vector, strength)]
    return {"block": "choose_direction", "species": species, "channels": "all", "cues": cues}


def _along(vector, strength=2):
    return {"block": "cue_along", "strength": strength, "vector": vector}


def _more_cells(species=None):
    return {"block": "density_gradient", "species": species}


def _divide(p, **more):
    return {"block": "divide", "species": None, "channels": "all", "into": "all", "p": p, **more}


def _die(p):
    return {"block": "die", "species": None, "channels": "all", "p": p}


def _change(by):
    return {"block": "change_field", "field": None, "low": 0, "by": by}


def _if(a, op, b, *then):
    return {"block": "if", "condition": {"block": "compare", "op": op, "a": a, "b": b}, "then": list(then), "otherwise": []}


def _phrase(id, title, keywords, block) -> dict[str, Any]:
    return {"id": id, "title": title, "keywords": keywords, "block": block}


PHRASES: list[dict[str, Any]] = [
    _phrase("growth", "Divide less where it is crowded", "proliferation logistic growth contact inhibition birth carrying "
            "capacity density dependent division mitosis", _divide(_calculate(0.1, "*", _calculate(1, "-", _crowding())))),
    _phrase("allee", "Divide only with enough neighbours", "allee effect cooperation proliferation threshold quorum "
            "density dependent division", _if(_count(where="both"), ">=", 4, _divide(0.1))),
    _phrase("crowded_death", "Die where it is crowded", "density dependent death apoptosis competition overcrowding "
            "mortality", _die(_calculate(0.1, "*", _crowding()))),
    _phrase("starvation", "Die where a field is too low", "hypoxia necrosis starvation oxygen nutrient dependent death apoptosis "
            "threshold", _if(_field(), "<", 0.2, _die(0.1))),
    _phrase("fed_growth", "Divide more where a field is high", "nutrient oxygen growth factor dependent division proliferation "
            "saturation michaelis menten",
            _divide(_calculate(0.1, "*", {"block": "hill", "x": _field(), "half": 0.5, "n": 1}))),
    _phrase("drug", "Killed by a drug or toxin", "drug toxin therapy chemotherapy killing dose response death antibiotic",
            _die(_calculate(0.2, "*", {"block": "hill", "x": _field(), "half": 0.5, "n": 2}))),
    _phrase("gradient", "Turn towards more of a field", "chemotaxis haptotaxis durotaxis gradient signal attraction attractant "
            "migration climb follow oxygen aerotaxis", _choose({"block": "field_gradient", "field": None}, 5)),
    _phrase("adhesion", "Move towards other cells", "adhesion aggregation cohesion attraction clustering sorting",
            _choose(_more_cells())),
    _phrase("repulsion", "Turn away from other cells", "contact inhibition of locomotion cil repulsion avoidance dispersal "
            "spreading exclusion", _choose({"block": "scale", "a": -1, "vector": _more_cells()})),
    _phrase("sorting", "Prefer cells of the own type", "differential adhesion cell sorting segregation two types homophilic",
            _choose([_along(_more_cells(0), 1), _along({"block": "scale", "a": -1, "vector": _more_cells(1)}, 1)], species=0)),
    _phrase("alignment", "Move the way the neighbours move", "alignment flocking swarming collective migration polar vicsek "
            "velocity follow", _choose({"block": "flux", "species": None, "where": "neighbours"})),
    _phrase("persistence", "Keep the own direction", "persistence persistent walk inertia directional memory motility polarity",
            _choose({"block": "own_direction"}, 3)),
    _phrase("go_or_grow", "Rest where it is crowded, move otherwise", "go or grow switch phenotype migration proliferation "
            "dichotomy motility jamming stop", {"block": "rest_or_move", "species": None, "p": {
                "block": "switch", "x": _crowding(), "threshold": 0.5, "steepness": 5}}),
    _phrase("infection", "Turned by contact with another type", "infection infect contagion transmission epidemic spread conversion "
            "sir contact recruit", {"block": "become", "species": 0, "channels": "all", "to": 1, "into": "same", "p": _calculate(
                1, "-", {"block": "power", "a": _calculate(1, "-", 0.1), "b": _count(1)})}),
    _phrase("stopping", "One type of cell stops moving", "quarantine stop rest arrest settle attach immobile isolation",
            {"block": "move", "species": 0, "channels": "velocity", "to": "rest", "p": 0.5}),
    _phrase("secretion", "Cells release a substance", "secretion secrete production produce release emit signal morphogen "
            "cytokine deposit", _change(_calculate(0.1, "*", _count()))),
    _phrase("uptake", "Cells use a substance up", "uptake consumption consume take up nutrient oxygen depletion degrade matrix "
            "eat", _change(_calculate(_calculate(-0.05, "*", _count()), "*", _field()))),
    _phrase("decay", "A substance decays", "decay degradation degrade breakdown half life evaporation",
            _change(_calculate(-0.1, "*", _field()))),
]

KEYWORDS: dict[str, str] = {
    "die": "death apoptosis necrosis mortality kill killing remove lysis",
    "divide": "proliferation proliferate birth growth mitosis reproduce replicate cell division",
    "divide_or_die": "birth death fate proliferation apoptosis competition turnover",
    "divide_other": "asymmetric division differentiation stem cell lineage",
    "divide_mutate": "mutation mutate evolution heredity inheritance selection variation offspring proliferation",
    "add_cells": "influx immigration source recruitment appear seed inflow",
    "become": "differentiation transition infection switch phenotype conversion transform emt recovery state",
    "choose_direction": "migration motility reorientation turn steer taxis chemotaxis haptotaxis adhesion alignment move contact "
                        "inhibition locomotion",
    "shuffle": "random walk diffusion brownian migration motility noise tumble",
    "move": "stop start arrest detach attach motility migration",
    "rest_or_move": "go or grow migration motility switch arrest quiescence",
    "cue_along": "chemotaxis haptotaxis attraction taxis gradient bias follow turn towards",
    "cue_axis": "contact guidance fibres matrix nematic ecm align",
    "cue_neighbours": "adhesion attraction repulsion avoidance contact inhibition",
    "cue_nematic": "nematic alignment elongated rods fibroblasts",
    "cue_keep": "persistence inertia memory polarity",
    "cue_rest": "pause stop arrest stick",
    "change_trait": "mutation plasticity adaptation drift evolution ageing",
    "set_trait": "mutation reset assign memory",
    "daughter_change": "mutation mutate evolution heredity variation",
    "daughter_set": "mutation mutate evolution",
    "daughter_share": "partition split inherit dilution half",
    "daughter_event": "mutation event driver passenger rare",
    "daughter_clone": "clone family lineage barcode founder muller",
    "gradient": "slope direction towards more chemotaxis",
    "own_trait": "trait property individual heterogeneity phenotype",
    "mean_trait": "average trait neighbours",
    "change_field": "secretion secrete production uptake consumption consume release degrade decay signal oxygen nutrient morphogen "
                    "deposit",
    "set_field": "source supply vessel boundary signal oxygen",
    "field": "concentration signal oxygen nutrient drug morphogen matrix sense",
    "if": "condition threshold when depends unless",
    "compare": "threshold greater less larger smaller more than less than condition",
    "logic": "both either condition combine",
    "schedule": "treatment therapy dose cycle periodic repeat every interval pulse time clock",
    "own_species_is": "type phenotype", "own_state_is": "moving resting state",
    "count": "density neighbours contact quorum sensing local number",
    "crowding": "density occupancy confluence packing contact inhibition carrying capacity volume fraction",
    "capacity": "carrying capacity maximum channels",
    "alignment": "order polarisation polarity coordination",
    "direction_match": "angle cosine polarity against along",
    "position": "place coordinate location left right boundary edge",
    "centre_distance": "radius place location middle",
    "step": "time clock start treatment schedule delay",
    "parameter": "constant rate coefficient slider",
    "remember": "variable store keep before",
    "arithmetic": "add subtract multiply divide plus minus times calculate formula product",
    "power": "exponent square hill", "function": "exp log root absolute round",
    "extremum": "minimum maximum min max", "limit": "clip clamp minimum maximum bounds",
    "switch": "sigmoid threshold tanh logistic response on off steep",
    "hill": "michaelis menten saturation response dose receptor sigmoid threshold",
    "ramp": "linear threshold response", "random_uniform": "noise stochastic chance",
    "random_normal": "noise stochastic gaussian mutation variation",
    "flux": "alignment flow velocity mean direction neighbours momentum",
    "density_gradient": "adhesion aggregation crowd attraction repulsion neighbours",
    "field_gradient": "chemotaxis haptotaxis gradient signal slope oxygen",
    "vector_field": "flow wind fibres guidance", "centre_direction": "centre middle gravity inwards outwards radial",
    "direction": "constant direction wind drift bias left right up down",
    "own_direction": "persistence memory polarity inertia", "scale": "multiply opposite away reverse against weight",
    "add_vectors": "combine sum", "unit": "normalise normalize", "rotate": "turn chirality swirl angle",
    "vector_length": "norm magnitude steepness slope",
}
