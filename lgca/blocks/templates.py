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


def _choose(species, *cues):
    return {"block": "choose_direction", "species": species, "channels": "all", "cues": list(cues)}


def _towards(species, strength):
    """A cue: go to where there are more cells of a type."""
    return {"block": "cue_along", "strength": strength, "vector": {"block": "density_gradient",
    "species": species}}


def _away(species, strength):
    cue = _towards(species, strength)
    return {**cue, "vector": {"block": "scale", "a": -1, "vector": cue["vector"]}}


def _template(id, title, summary, program, values, ranges, *, kind="rule", families=FAMILIES, n_species=1,
fields=(),
              vector_fields=(), traits=None, restchannels=0, dimensions=None, species=(), starts=None,
              keywords="") -> dict[str, Any]:
    return {"id": id, "title": title, "summary": summary, "kind": kind, "keywords": keywords,
    "program": program, "values": values,
            "ranges": ranges, "needs": {
                "n_species": n_species, "fields": list(fields), "vector_fields": list(vector_fields),
                "traits": dict(traits or {}), "restchannels": restchannels, "families": list(families),
                "dimensions": dimensions, "species": list(species), "starts": dict(starts or {})}}


def _cell_type(name, color, *start) -> dict[str, Any]:
    """A cell type that a template brings: its name, its colour and the regions where it starts."""
    return {"name": name, "color": color, "start": list(start)}


def _everywhere(density):
    """Cells over the whole lattice; ``density`` as a share of a full node."""
    return {"shape": "everywhere", "filling": density, "channels": "all"}


def _disc(density, radius):
    return {"shape": "disc", "filling": density, "channels": "all", "center": [0.5, 0.5], "radius": radius}


TEMPLATES: list[dict[str, Any]] = [
    _template(
        "logistic_growth", "Logistic growth",
        "Cells divide and die; the more cells there are at a node, the less they divide.",
        [_divide(_not_crowded(_parameter("division_rate"))), _die(_parameter("death_rate"))],
        {"division_rate": 0.2, "death_rate": 0.02}, {"division_rate": [0, 1], "death_rate": [0, 0.2]},
        keywords="proliferation apoptosis carrying capacity density dependent"),
    _template(
        "contact_inhibition", "Contact inhibition",
        "Cells divide only as long as few cells touch them: here and at the neighbouring nodes together.",
        [{"block": "if",
          "condition": {"block": "compare", "a": _count(where="both"), "op": "<",
          "b": _parameter("max_neighbours")},
          "then": [_divide(_parameter("division_rate"))], "otherwise": []}],
        {"max_neighbours": 6, "division_rate": 0.1}, {"max_neighbours": [0, 30], "division_rate": [0, 1]},
        keywords="proliferation arrest confluence density dependent"),
    _template(
        "quorum_sensing", "Quorum sensing",
        "Cells give off a signal that decays, and stop dividing where the signal is above a threshold. Add a rule "
        "that lets the signal diffuse to make them sense cells further away.",
        [{"block": "change_field", "field": "signal", "low": 0, "by": _calculate(
            _calculate(_parameter("production"), "*", _count()), "-",
            _calculate(_parameter("decay"), "*", _field("signal")))},
         _divide(_calculate(_parameter("division_rate"), "*", {
             "block": "switch", "x": _field("signal"), "threshold": _parameter("threshold"), "steepness": -5}))],
        {"production": 0.1, "decay": 0.1, "threshold": 2, "division_rate": 0.1},
        {"production": [0, 1], "decay": [0, 1], "threshold": [0, 10], "division_rate": [0, 1]}, fields=["signal"],
        starts={"signal": {"$pattern": "constant", "value": 0}},
        keywords="secretion bacteria autoinducer secrete"),
    _template(
        "infection", "Infection by contact",
        "Healthy cells become infected by the infected cells at their node; infected cells recover and stay immune.",
        [{"block": "become", "species": 0, "channels": "all", "to": 1, "into": "same",
          "p": _at_least_once(_parameter("infection"), _count(1))},
         {"block": "become", "species": 1, "channels": "all", "to": 2, "into": "same",
         "p": _parameter("recovery")}],
        {"infection": 0.1, "recovery": 0.02}, {"infection": [0, 1], "recovery": [0, 0.5]},
        families=COUNTED, n_species=3, species=[
            _cell_type("susceptible", "#3ddc84", _everywhere(0.3)), _cell_type("infected", "#ff5d73",
            _disc(0.3, 0.06)),
            _cell_type("recovered", "#5aa2ff")],
        keywords="epidemic virus contagion transmission sir disease spread"),
    _template(
        "quarantine", "Quarantine",
        "Infected cells stop moving, each with the probability “quarantine” per step. Put this rule below the ones that "
        "move the cells. Works for any type of cell that settles.",
        [{"block": "move", "species": 1, "channels": "velocity", "to": "rest", "p": _parameter("quarantine")}],
        {"quarantine": 1}, {"quarantine": [0, 1]}, families=COUNTED, n_species=2, restchannels=1, species=[
            _cell_type("susceptible", "#3ddc84", _everywhere(0.3)), _cell_type("infected", "#ff5d73",
            _disc(0.3, 0.06))],
        keywords="isolation stop rest immobile infection settle attach arrest"),
    _template(
        "predator_prey", "Predators and prey",
        "Prey divide and are eaten by the predators at their node; predators divide where they find prey, and "
        "starve otherwise.",
        [{"block": "remember", "value": _count(0), "name": "prey"},
         _divide(_not_crowded(_parameter("prey_birth")), species=0),
         _die(_at_least_once(_parameter("attack"), _count(1)), species=0),
         _divide(_at_least_once(_parameter("feeding"), {"block": "variable", "name": "prey"}), species=1),
         _die(_parameter("starvation"), species=1)],
        {"prey_birth": 0.1, "attack": 0.3, "feeding": 0.1, "starvation": 0.1},
        {"prey_birth": [0, 1], "attack": [0, 1], "feeding": [0, 1], "starvation": [0, 1]},
        families=COUNTED, n_species=2, species=[
            _cell_type("prey", "#3ddc84", _everywhere(0.25)), _cell_type("predators", "#ff5d73", _disc(0.25,
            0.12))],
        keywords="lotka volterra immune kill hunt competition"),
    _template(
        "go_or_grow", "Go or grow",
        "Cells either rest and divide or move: the more crowded a node is, the more of them rest.",
        [{"block": "rest_or_move", "species": None, "p": {
            "block": "switch", "x": {"block": "crowding", "where": "here"}, "threshold": _parameter("threshold"),
            "steepness": _parameter("steepness")}},
         _divide(_not_crowded(_parameter("division_rate")), channels="rest", into="rest"),
         _die(_parameter("death_rate"))],
        {"threshold": 0.3, "steepness": 5, "division_rate": 0.2, "death_rate": 0.01},
        {"threshold": [0, 1], "steepness": [-20, 20], "division_rate": [0, 1], "death_rate": [0, 0.2]},
        restchannels=1,
        keywords="glioma migration proliferation dichotomy phenotype"),
    _template(
        "saturating_chemotaxis", "Chemotaxis that saturates",
        "Cells climb the gradient of a signal, less so where there is much of it because their receptors are full. "
        "A cue: combine it with others in one choice of direction.",
        [{"block": "cue_along", "strength": _parameter("strength"), "vector": {
            "block": "scale", "a": _calculate(1, "-", {
                "block": "hill", "x": _field("signal"), "half": _parameter("half"), "n": 1}),
            "vector": {"block": "field_gradient", "field": "signal"}}}],
        {"strength": 10, "half": 1}, {"strength": [-50, 50], "half": [0.01, 10]}, kind="cue", fields=["signal"],
        starts={"signal": {"$pattern": "spot", "center": [0.5, 0.5], "width": 0.15, "height": 1, "base": 0}},
        keywords="gradient receptor oxygen haptotaxis"),
    _template(
        "sorting", "Differential adhesion",
        "Cells of each type move towards their own type and away from the other: a mixture sorts itself into patches.",
        [_choose(0, _towards(0, _parameter("attraction")), _away(1, _parameter("repulsion"))),
         _choose(1, _towards(1, _parameter("attraction")), _away(0, _parameter("repulsion")))],
        {"attraction": 0.6, "repulsion": 0.6}, {"attraction": [0, 3], "repulsion": [0, 3]}, families=COUNTED,
        n_species=2,
        species=[_cell_type("green cells", "#3ddc84", _everywhere(0.25)), _cell_type("red cells", "#ff5d73",
        _everywhere(0.25))],
        keywords="cell sorting different adhesion cadherin segregation demixing tissue"),
    _template(
        "sticky_or_mobile", "Sticky against mobile cells",
        "Two types divide and die alike, but one sticks together while the other wanders. Who takes over the edge?",
        [_choose(0, _towards(0, _parameter("adhesion"))), _choose(1),
         _divide(_not_crowded(_parameter("division_rate"))),
         _die(_parameter("death_rate"))],
        {"adhesion": 1, "division_rate": 0.1, "death_rate": 0.01}, {"adhesion": [0, 5], "division_rate": [0,
        1], "death_rate": [0, 0.2]}, families=COUNTED,
        n_species=2, species=[_cell_type("sticky cells", "#3ddc84", _disc(0.2, 0.12)),
                              _cell_type("mobile cells", "#ff5d73", _disc(0.2, 0.12))],
        keywords="competition compete different adhesion motility invasion front edge migration expansion"),
    _template(
        "swirling", "Swirling",
        "Cells align with their neighbours but turn a little to one side, so that they move in circles.",
        [{"block": "choose_direction", "species": None, "channels": "all", "cues": [{
            "block": "cue_along", "strength": _parameter("alignment"), "vector": {
                "block": "rotate", "angle": _parameter("angle"),
                "vector": {"block": "flux", "species": None, "where": "neighbours"}}}]}],
        {"alignment": 1, "angle": -30}, {"alignment": [0, 5], "angle": [-180, 180]}, dimensions=[2],
        keywords="rotation chirality alignment vortex"),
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
        {"migration": [0, 5], "edge": [0, 1], "r_edge": [0, 1], "r_inside": [0, 1]},
        keywords="wound healing gap closure migration contact inhibition of locomotion"),
    _template(
        "drug", "Killing by a drug",
        "A drug kills cells, more where there is more of it, and every cell takes up a share of the drug at its node.",
        [_die(_calculate(_parameter("max_kill"), "*", {
            "block": "hill", "x": _field("drug"), "half": _parameter("half_dose"), "n": 2})),
         {"block": "set_field", "field": "drug", "value": _calculate(_field("drug"), "*", {
             "block": "power", "a": _calculate(1, "-", _parameter("uptake")), "b": _count()})}],
        {"max_kill": 0.2, "half_dose": 0.5, "uptake": 0.05},
        {"max_kill": [0, 1], "half_dose": [0.01, 5], "uptake": [0, 1]}, fields=["drug"],
        starts={"drug": {"$pattern": "gradient", "axis": 0, "from": 0, "to": 1}},
        keywords="therapy chemotherapy toxin dose response antibiotic uptake consume"),
    _template(
        "oxygen", "Cells that need oxygen",
        "Oxygen arrives and cells use it up. They divide where there is enough of it and die where it runs out. Add "
        "“Follow a signal” to let them move towards it.",
        [{"block": "change_field", "field": "oxygen", "low": None, "by": _calculate(
            _parameter("supply"), "*", _calculate(1, "-", _field("oxygen")))},
         {"block": "change_field", "field": "oxygen", "low": 0, "by": _calculate(
            _calculate(_calculate(-1, "*", _parameter("uptake")), "*", _count()), "*", _field("oxygen"))},
         _divide(_calculate(_not_crowded(_parameter("division_rate")), "*", {
             "block": "hill", "x": _field("oxygen"), "half": _parameter("half"), "n": 1})),
         {"block": "if", "condition": {"block": "compare", "a": _field("oxygen"), "op": "<",
         "b": _parameter("too_little")},
          "then": [_die(_parameter("death_rate"))], "otherwise": []}],
        {"supply": 0.03, "uptake": 0.04, "division_rate": 0.2, "half": 0.3, "too_little": 0.2, "death_rate": 0.1},
        {"supply": [0, 0.2], "uptake": [0, 0.2], "division_rate": [0, 1], "half": [0.01, 1], "too_little": [0, 1],
        "death_rate": [0, 1]}, fields=["oxygen"],
        starts={"oxygen": {"$pattern": "constant", "value": 1}},
        keywords="hypoxia necrosis nutrient consume uptake starvation die death glioma tumour survive"),
    _template(
        "evolution", "Evolving birth rate",
        "Every cell has a birth rate of its own, and daughters differ a little from their mothers: faster cells "
        "take over.",
        [{"block": "divide_mutate", "channels": "all", "into": "all",
          "p": _not_crowded({"block": "own_trait", "trait": "r_b"}),
          "changes": [{"block": "daughter_change", "trait": "r_b", "low": 0, "high": 1, "p": 1, "by": {
              "block": "random_normal", "mean": 0, "sd": _parameter("mutation"), "each": "cell"}}]},
         _die(_parameter("death_rate"))],
        {"mutation": 0.02, "death_rate": 0.05}, {"mutation": [0, 0.2], "death_rate": [0, 0.5]}, families=LABELLED,
        traits={"r_b": 0.2},
        keywords="mutation selection fitness heredity competition"),
    _template(
        "persistent_cells", "Cells that keep their way",
        "Every single cell tends to go on in its own direction and turns now and then.",
        [{"block": "choose_direction", "species": None, "channels": "velocity", "cues": [{
            "block": "cue_along", "strength": _parameter("persistence"), "vector": {"block": "own_direction"}}]}],
        {"persistence": 3}, {"persistence": [0, 10]}, families=LABELLED,
        keywords="persistence persistent walk inertia motility"),
]
