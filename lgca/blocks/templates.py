"""Ready programs to start from: one to six blocks each, for the model families that ``needs`` names."""

from __future__ import annotations

from typing import Any

from .catalogue import COUNTED, FAMILIES, LABELLED

__all__ = ["TEMPLATES"]


def _parameter(name):
    return {"block": "parameter", "name": name}


def _calculate(a, op, b):
    return {"block": "arithmetic", "op": op, "a": a, "b": b}


def _count(species=None, channels="all", where="here"):
    return {"block": "count", "species": species, "channels": channels, "where": where}


def _field(name):
    return {"block": "field", "field": name, "where": "here"}


def _not_crowded(rate):
    """``rate × (1 − crowding here)``."""
    return _calculate(rate, "*", _calculate(1, "-", {"block": "crowding", "where": "here"}))


def _at_least_once(chance, number):
    """The probability that at least one of ``number`` independent events of probability ``chance`` happens."""
    return _calculate(1, "-", {"block": "power", "a": _calculate(1, "-", chance), "b": number})


def _die(p, species=None):
    return {"block": "die", "species": species, "channels": "all", "p": p}


def _divide(p, species=None, channels="all", into="all"):
    return {"block": "divide", "species": species, "channels": channels, "p": p, "into": into}


def _template(id, title, summary, program, values, ranges, *, kind="rule", families=FAMILIES, n_species=1, fields=(),
              vector_fields=(), traits=None, restchannels=0, dimensions=None) -> dict[str, Any]:
    return {"id": id, "title": title, "summary": summary, "kind": kind, "program": program, "values": values,
            "ranges": ranges, "needs": {
                "n_species": n_species, "fields": list(fields), "vector_fields": list(vector_fields),
                "traits": dict(traits or {}), "restchannels": restchannels, "families": list(families),
                "dimensions": dimensions}}


TEMPLATES: list[dict[str, Any]] = [
    _template(
        "logistic_growth", "Logistic growth",
        "Cells divide and die; the more cells there are at a node, the less they divide.",
        [_divide(_not_crowded(_parameter("r_b"))), _die(_parameter("r_d"))],
        {"r_b": 0.2, "r_d": 0.02}, {"r_b": [0, 1], "r_d": [0, 0.2]}),
    _template(
        "contact_inhibition", "Contact inhibition",
        "Cells divide only as long as few cells touch them: here and at the neighbouring nodes together.",
        [{"block": "if",
          "condition": {"block": "compare", "a": _count(where="both"), "op": "<", "b": _parameter("max_neighbours")},
          "then": [_divide(_parameter("r_b"))], "otherwise": []}],
        {"max_neighbours": 6, "r_b": 0.1}, {"max_neighbours": [0, 30], "r_b": [0, 1]}),
    _template(
        "quorum_sensing", "Quorum sensing",
        "Cells give off a signal that decays, and stop dividing where the signal is above a threshold. Add a rule "
        "that lets the signal diffuse to make them sense cells further away.",
        [{"block": "change_field", "field": "signal", "low": 0, "by": _calculate(
            _calculate(_parameter("production"), "*", _count()), "-",
            _calculate(_parameter("decay"), "*", _field("signal")))},
         _divide(_calculate(_parameter("r_b"), "*", {
             "block": "switch", "x": _field("signal"), "threshold": _parameter("threshold"), "steepness": -5}))],
        {"production": 0.1, "decay": 0.1, "threshold": 2, "r_b": 0.1},
        {"production": [0, 1], "decay": [0, 1], "threshold": [0, 10], "r_b": [0, 1]}, fields=["signal"]),
    _template(
        "infection", "Infection by contact",
        "Healthy cells become infected by the infected cells at their node; infected cells recover and stay immune.",
        [{"block": "become", "species": 0, "channels": "all", "to": 1, "into": "same",
          "p": _at_least_once(_parameter("infection"), _count(1))},
         {"block": "become", "species": 1, "channels": "all", "to": 2, "into": "same", "p": _parameter("recovery")}],
        {"infection": 0.1, "recovery": 0.02}, {"infection": [0, 1], "recovery": [0, 0.5]},
        families=COUNTED, n_species=3),
    _template(
        "predator_prey", "Predators and prey",
        "Prey divide and are eaten by the predators at their node; predators divide where they find prey, and "
        "starve otherwise. The first species is the prey, the second the predators.",
        [{"block": "remember", "value": _count(0), "name": "prey"},
         _divide(_not_crowded(_parameter("prey_birth")), species=0),
         _die(_at_least_once(_parameter("attack"), _count(1)), species=0),
         _divide(_at_least_once(_parameter("feeding"), {"block": "variable", "name": "prey"}), species=1),
         _die(_parameter("starvation"), species=1)],
        {"prey_birth": 0.1, "attack": 0.3, "feeding": 0.1, "starvation": 0.1},
        {"prey_birth": [0, 1], "attack": [0, 1], "feeding": [0, 1], "starvation": [0, 1]},
        families=COUNTED, n_species=2),
    _template(
        "go_or_grow", "Go or grow",
        "Cells either rest and divide or move: the more crowded a node is, the more of them rest.",
        [{"block": "rest_or_move", "species": None, "p": {
            "block": "switch", "x": {"block": "crowding", "where": "here"}, "threshold": _parameter("threshold"),
            "steepness": _parameter("steepness")}},
         _divide(_not_crowded(_parameter("r_b")), channels="rest", into="rest"), _die(_parameter("r_d"))],
        {"threshold": 0.3, "steepness": 5, "r_b": 0.2, "r_d": 0.01},
        {"threshold": [0, 1], "steepness": [-20, 20], "r_b": [0, 1], "r_d": [0, 0.2]}, restchannels=1),
    _template(
        "saturating_chemotaxis", "Chemotaxis that saturates",
        "Cells climb the gradient of a signal, less so where there is much of it because their receptors are full. "
        "A cue: combine it with others in one choice of direction.",
        [{"block": "cue_along", "strength": _parameter("strength"), "vector": {
            "block": "scale", "a": _calculate(1, "-", {
                "block": "hill", "x": _field("signal"), "half": _parameter("half"), "n": 1}),
            "vector": {"block": "field_gradient", "field": "signal"}}}],
        {"strength": 10, "half": 1}, {"strength": [-50, 50], "half": [0.01, 10]}, kind="cue", fields=["signal"]),
    _template(
        "swirling", "Swirling",
        "Cells align with their neighbours but turn a little to one side, so that they move in circles.",
        [{"block": "choose_direction", "species": None, "channels": "all", "cues": [{
            "block": "cue_along", "strength": _parameter("alignment"), "vector": {
                "block": "rotate", "angle": _parameter("angle"),
                "vector": {"block": "flux", "species": None, "where": "neighbours"}}}]}],
        {"alignment": 1, "angle": -30}, {"alignment": [0, 5], "angle": [-180, 180]}, dimensions=[2]),
    _template(
        "wound_response", "Wound response",
        "Cells move away from crowds, into the gap, and divide faster where their neighbourhood is empty.",
        [{"block": "choose_direction", "species": None, "channels": "all", "cues": [{
            "block": "cue_along", "strength": _parameter("migration"), "vector": {
                "block": "scale", "a": -1, "vector": {"block": "density_gradient", "species": None}}}]},
         {"block": "if", "condition": {"block": "compare", "op": "<", "b": _parameter("edge"),
                                       "a": {"block": "crowding", "where": "neighbours"}},
          "then": [_divide(_parameter("r_edge"))], "otherwise": [_divide(_not_crowded(_parameter("r_inside")))]}],
        {"migration": 1, "edge": 0.3, "r_edge": 0.2, "r_inside": 0.01},
        {"migration": [0, 5], "edge": [0, 1], "r_edge": [0, 1], "r_inside": [0, 1]}),
    _template(
        "drug", "Killing by a drug",
        "A drug kills cells, more where there is more of it, and every cell takes up a share of the drug at its node.",
        [_die(_calculate(_parameter("max_kill"), "*", {
            "block": "hill", "x": _field("drug"), "half": _parameter("half_dose"), "n": 2})),
         {"block": "set_field", "field": "drug", "value": _calculate(_field("drug"), "*", {
             "block": "power", "a": _calculate(1, "-", _parameter("uptake")), "b": _count()})}],
        {"max_kill": 0.2, "half_dose": 0.5, "uptake": 0.05},
        {"max_kill": [0, 1], "half_dose": [0.01, 5], "uptake": [0, 1]}, fields=["drug"]),
    _template(
        "evolution", "Evolving birth rate",
        "Every cell has a birth rate of its own, and daughters differ a little from their mothers: faster cells "
        "take over.",
        [{"block": "divide_mutate", "channels": "all", "into": "all",
          "p": _not_crowded({"block": "own_trait", "trait": "r_b"}),
          "changes": [{"block": "daughter_change", "trait": "r_b", "low": 0, "high": 1, "p": 1, "by": {
              "block": "random_normal", "mean": 0, "sd": _parameter("mutation"), "each": "cell"}}]},
         _die(_parameter("r_d"))],
        {"mutation": 0.02, "r_d": 0.05}, {"mutation": [0, 0.2], "r_d": [0, 0.5]}, families=LABELLED,
        traits={"r_b": 0.2}),
    _template(
        "persistent_cells", "Cells that keep their way",
        "Every single cell tends to go on in its own direction and turns now and then.",
        [{"block": "choose_direction", "species": None, "channels": "velocity", "cues": [{
            "block": "cue_along", "strength": _parameter("persistence"), "vector": {"block": "own_direction"}}]}],
        {"persistence": 3}, {"persistence": [0, 10]}, families=LABELLED),
]
