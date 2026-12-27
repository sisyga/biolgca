"""The interaction names of earlier versions run stacks of rules that match the legacy functions.

``get_lgca(interaction=name)`` translates every legacy name of every family (``lgca.legacy_names``). One step
of the translation and of the legacy function (frozen in ``tests/legacy``) must agree in distribution."""

import warnings

import numpy as np
import pytest

from lgca import get_lgca
from lgca.legacy_names import legacy_names
from lgca.model import (
    ModelSpec,
    SpaceSpec,
    StateSpec,
    TimeSpec,
    build_model,
)
from lgca.pipeline import InteractionPipelineSpec
from tests.legacy import legacy_lgca

# ---------------------------------------------------------------------------------------------------- every name

DIMS = (100, 100)
# family: get_lgca keywords and how the initial nodes are drawn
FAMILIES = {
    "classical": {"ve": True, "ib": False, "n_species": 1, "restchannels": 2},
    "nove": {"ve": False, "ib": False, "n_species": 1, "restchannels": 1, "capacity": 8},
    "ib": {"ve": True, "ib": True, "n_species": 1, "restchannels": 2},
    "nove_ib": {"ve": False, "ib": True, "n_species": 1, "restchannels": 1, "capacity": 8},
    "multispecies_ve": {"ve": True, "ib": False, "n_species": 2, "restchannels": 4},
    "multispecies": {"ve": False, "ib": False, "n_species": 2, "restchannels": 1, "capacity": 8},
}
# parameters that keep a documented difference out of the comparison
PARAMETERS = {
    "go_or_grow_kappa_chemo": {"kappa": 0.0},  # the legacy neighbourhood mean divided by one node too few
}
# get_lgca names that the legacy classes did not have, so there is nothing to compare with
NEW = {"classical": {"persistent_walk"}, "nove_ib": {"evo_steric", "go_or_grow_kappa_chemo"}}
LEGACY_MULTISPECIES = {"multispecies_ve": ("random_walk", "only_propagation", "excitable_medium_ms"),
                       "multispecies": ("birth", "birthdeath", "go_or_grow", "only_propagation")}
# legacy restrictions of the model
MODEL = {"dd_alignment": {"restchannels": 0}, "di_alignment": {"restchannels": 0}}


def _nodes(keywords, rng):
    K = 4 + keywords["restchannels"]
    shape = DIMS + ((keywords["n_species"],) if keywords["n_species"] > 1 else ()) + (K,)
    if keywords["ve"]:
        occupied = rng.random(shape) < 0.4
        if not keywords["ib"]:
            return occupied
        return np.where(occupied, np.cumsum(occupied).reshape(shape), 0).astype(np.uint64)
    counts = rng.poisson(0.5, shape)
    if not keywords["ib"]:
        return counts
    nodes = np.empty(shape, dtype=object)
    first = 1
    for index in np.ndindex(shape):
        nodes[index] = list(range(first, first + counts[index]))
        first += counts[index]
    return nodes


def _cases():
    for family in FAMILIES:
        names = LEGACY_MULTISPECIES.get(family) or set(legacy_names(family, ndim=2)) - NEW.get(family, set())
        for name in sorted(names):
            yield pytest.param(family, name, id=f"{family}-{name}")


def _statistics(lgca):
    """Cells, resting cells and flux per node."""
    counts = lgca._channel_counts(lgca.nodes[lgca.nonborder]).astype(float)
    n = counts.sum(-1)
    rest = counts[..., lgca.velocitychannels:].sum(-1)
    flux = counts[..., :lgca.velocitychannels] @ lgca.c.T
    return [n.ravel(), rest.ravel(), flux[..., 0].ravel(), flux[..., 1].ravel()]


@pytest.mark.parametrize("family, name", list(_cases()))
def test_every_legacy_name_matches_the_legacy_function(family, name):
    keywords = {**FAMILIES[family], **MODEL.get(name, {})}
    nodes = _nodes(keywords, np.random.default_rng(3))
    parameters = PARAMETERS.get(name, {})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # e.g. "system will die out" for go_or_grow with volume exclusion
        new = get_lgca(geometry="square", nodes=nodes, interaction=name, seed=1, **keywords, **parameters)
        legacy = legacy_lgca(geometry="square", nodes=nodes, interaction=name, seed=2, **keywords, **parameters)
    before = _statistics(new)
    new.interaction(new)
    legacy.interaction(legacy)
    legacy.update_dynamic_fields()
    # both start from the same nodes: compare the changes, whose spread is small
    for statistic, start, a, b in zip(("cells", "resting", "flux x", "flux y"), before,
                                      _statistics(new), _statistics(legacy)):
        a, b = a - start, b - start
        error = np.sqrt((a.var() + b.var()) / len(a))
        assert abs(a.mean() - b.mean()) <= 5 * error + 1e-12, (statistic, a.mean(), b.mean())


@pytest.mark.parametrize("family, name", [("classical", "alignment"), ("ib", "birthdeath"),
                                          ("nove_ib", "go_or_grow"), ("multispecies", "go_or_grow")])
def test_a_prefixed_name_in_a_model_file_warns_and_runs_what_get_lgca_runs(family, name):
    keywords = FAMILIES[family]
    nodes = _nodes(keywords, np.random.default_rng(4))
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # get_lgca uses the legacy names without a warning
        lgca = get_lgca(geometry="square", nodes=nodes, interaction=name, seed=5, **keywords)
    lgca.timeevo(3, record=True, showprogress=False)
    spec = ModelSpec(
        space=SpaceSpec(geometry="square", dims=DIMS),
        state=StateSpec(nodes=nodes, restchannels=keywords["restchannels"], volume_exclusion=keywords["ve"],
                        identity_based=keywords["ib"], n_species=keywords["n_species"],
                        capacity=keywords.get("capacity") if not keywords["ib"] else 8 if not keywords["ve"] else None),
        time=TimeSpec(steps=3, seed=5),
        dynamics=InteractionPipelineSpec(operators=[{"name": f"{family}.{name}"}]))
    with pytest.warns(FutureWarning, match=f"'{family}.{name}' is deprecated"):
        model = build_model(spec)
    model.run(False)
    np.testing.assert_array_equal(lgca._channel_counts(lgca.nodes[lgca.nonborder]),
                                  model.lgca._channel_counts(model.lgca.nodes[model.lgca.nonborder]))


# ------------------------------------------------------------------------------------------ the published models

MODEL_DIMS = (100, 100)


def _initial(ve, density, seed=0, K=7):
    rng = np.random.default_rng(seed)
    if ve:
        occupied = rng.random(MODEL_DIMS + (K,)) < density
        return np.where(occupied, np.cumsum(occupied).reshape(occupied.shape), 0).astype(np.uint64)
    counts = rng.poisson(density, MODEL_DIMS + (K,))
    nodes = np.empty(counts.shape, dtype=object)
    first = 0
    for index in np.ndindex(counts.shape):
        nodes[index] = list(range(first, first + counts[index]))
        first += counts[index]
    return nodes


def _model(name, parameters, nodes, ve, seed, propagation=False):
    return build_model(ModelSpec(
        space=SpaceSpec(geometry="hex", dims=MODEL_DIMS, boundary="periodic"),
        state=StateSpec(nodes=nodes, restchannels=1, volume_exclusion=ve, identity_based=True,
                        capacity=None if ve else 8),
        time=TimeSpec(steps=1, seed=seed),
        dynamics=InteractionPipelineSpec(operators=[{"name": name, "parameters": parameters}],
                                         propagation=propagation)))


def _step(name, parameters, nodes, ve, seed):
    model = _model(name, parameters, nodes, ve, seed)
    lgca = model.lgca
    before = lgca.cell_density[lgca.nonborder].astype(int).copy()
    first = int(lgca.maxlabel) + 1
    model.step()
    interior = lgca.nodes[lgca.nonborder]
    if ve:
        cells = np.asarray(interior > 0, dtype=int)
        labels = interior[interior > 0].astype(int)
    else:
        cells = np.vectorize(len)(interior)
        labels = np.array([label for channel in interior.flat for label in channel], dtype=int)
    return {"lgca": lgca, "before": before, "total": cells.sum(-1), "rest": cells[..., -1],
            "labels": labels, "daughters": labels[labels >= first]}


def _assert_same_nodes(new, legacy):
    inner = np.zeros(MODEL_DIMS, dtype=bool)
    inner[1:-1, 1:-1] = True
    compared = 0
    for level in np.unique(new["before"]):
        at = (new["before"] == level) & inner
        if at.sum() < 200:
            continue
        for key in ("total", "rest"):
            x, y = new[key][at], legacy[key][at]
            error = np.sqrt((x.var() + y.var()) / at.sum())
            assert abs(x.mean() - y.mean()) < 4 * error + 1e-12, (key, level)
        compared += 1
    assert compared >= 3


def _trait(result, name, cells):
    lgca = result["lgca"]
    if name in lgca.props:
        return np.asarray(lgca.props[name])[cells]
    families = np.asarray(lgca.props["family"])[cells]  # legacy: the trait of the cell's family
    return np.asarray(lgca.family_props[name])[families]


def _assert_same_mean(a, b):
    error = np.sqrt(a.var() / len(a) + b.var() / len(b))
    assert abs(a.mean() - b.mean()) < 4 * error + 1e-12


def _founded(result):
    """Fraction of daughters in a family that none of the initial cells belongs to."""
    lgca = result["lgca"]
    family = np.asarray(lgca.props["family"])
    initial = family[result["labels"][~np.isin(result["labels"], result["daughters"])]]
    return np.mean(~np.isin(family[result["daughters"]], initial)), len(result["daughters"])


NOVE = {
    "go_or_grow_kappa": {"r_b": 0.3, "r_d": 0.05, "kappa": 4.0, "theta": 0.4},
    "go_or_grow_glioblastoma": {"r_b": 0.3, "r_d": 0.05, "kappa": 4.0, "theta": 0.4, "r_m": 0.2,
                                "fitness_increase": 1.5},
    # kappa = 0: half of the cells rest at any density, which the legacy normalization does not change
    "go_or_grow_kappa_chemo": {"r_b": 0.3, "r_d": 0.05, "kappa": 0.0, "theta": 0.4, "beta": 5.0},
    "birthdeath_cancerdfe": {"r_b": 0.3, "r_d": 0.05, "p_d": 0.2, "p_p": 0.3, "s_d": 0.05, "s_p": 0.03,
                             "a_max": 0.35, "gamma": 1.0},
    "evo_steric": {"r_b": 0.3, "r_d": 0.05, "r_m": 0.2, "fitness_increase": 1.5, "alpha": 1.0, "gamma": 1.0},
}
TRAITS = {"go_or_grow_kappa": ("kappa",), "go_or_grow_glioblastoma": ("r_b", "kappa"), "go_or_grow_kappa_chemo": (),
          "birthdeath_cancerdfe": ("r_b",), "evo_steric": ("r_b",)}


@pytest.mark.parametrize("name", list(NOVE))
def test_models_without_volume_exclusion_match_the_legacy_rules(name):
    nodes = _initial(False, 0.8)
    new = _step(name, NOVE[name], nodes, False, 1)
    legacy = _step(f"legacy.nove_ib.{name}", NOVE[name], nodes, False, 2)
    _assert_same_nodes(new, legacy)
    for trait in TRAITS[name]:
        _assert_same_mean(_trait(new, trait, new["daughters"]), _trait(legacy, trait, legacy["daughters"]))
    if "r_m" in NOVE[name]:
        (p_new, n_new), (p_legacy, n_legacy) = _founded(new), _founded(legacy)
        assert abs(p_new - NOVE[name]["r_m"]) < 4 * np.sqrt(0.16 / n_new)
        assert abs(p_legacy - NOVE[name]["r_m"]) < 4 * np.sqrt(0.16 / n_legacy)


def test_chemotaxis_of_moving_cells_matches_the_legacy_rule():
    from lgca.lattice_state import LatticeState

    nodes = _initial(False, 0.8)
    parameters = {"r_b": 0.0, "r_d": 0.0, "kappa": 0.0, "beta": 8.0}
    scores = []
    for name, seed in (("go_or_grow_kappa_chemo", 1), ("legacy.nove_ib.go_or_grow_kappa_chemo", 2)):
        model = _model(name, parameters, nodes, False, seed)
        lgca = model.lgca
        gradient = LatticeState(lgca).gradient(lgca.cell_density[lgca.nonborder])
        model.step()
        moving = np.vectorize(len)(lgca.nodes[lgca.nonborder])[..., :6]
        scores.append((moving * (gradient @ lgca.c)).sum(-1)[1:-1, 1:-1].ravel())
    _assert_same_mean(*scores)
    assert scores[0].mean() > 0.5  # cells do move up the gradient


VE = {
    "go_and_grow_mutations": {"r_b": 0.4, "r_d": 0.1, "r_m": 0.2, "effect": "driver_mutation",
                              "fitness_increase": 1.5},
    # a_max above every step up: the legacy rule lets r_b + drb exceed a_max, the stack clips it
    "birthdeath_discrete": {"r_b": 0.4, "r_d": 0.1, "drb": 0.05, "pmut": 0.5, "a_max": 1.0},
}


@pytest.mark.parametrize("name", list(VE))
def test_models_with_volume_exclusion_match_the_legacy_rules(name):
    nodes = _initial(True, 0.45)
    new = _step(name, VE[name], nodes, True, 1)
    legacy = _step(f"legacy.ib.{name}", VE[name], nodes, True, 2)
    _assert_same_nodes(new, legacy)
    _assert_same_mean(_trait(new, "r_b", new["daughters"]), _trait(legacy, "r_b", legacy["daughters"]))


@pytest.mark.parametrize("n_species, legacy", [(1, "legacy.classical.excitable_medium"),
                                               (2, "legacy.multispecies.excitable_medium_ms")])
def test_the_excitable_medium_matches_the_legacy_rule(n_species, legacy):
    rng = np.random.default_rng(0)
    nodes = rng.random((150, 150) + ((2,) if n_species == 2 else ()) + (8,)) < 0.3
    if n_species == 2:  # inhibitors (species 0) rest, activators (species 1) move
        nodes[..., 0, :4] = nodes[..., 1, 4:] = False
    counts = []
    for name, seed in (("excitable_medium", 1), (legacy, 2)):
        model = build_model(ModelSpec(
            space=SpaceSpec(geometry="square", dims=(150, 150), boundary="periodic"),
            state=StateSpec(nodes=nodes, restchannels=4, n_species=n_species), time=TimeSpec(steps=1, seed=seed),
            dynamics=InteractionPipelineSpec(operators=[{"name": name, "parameters": {"N": 10}}],
                                             propagation=False)))
        model.step()
        after = model.lgca.nodes[model.lgca.nonborder]
        if n_species == 2:
            counts.append((after[..., 1, :4].sum(-1), after[..., 0, 4:].sum(-1)))
        else:
            counts.append((after[..., :4].sum(-1), after[..., 4:].sum(-1)))
    for new, old in zip(*counts):
        for x, y in ((new, old), (new ** 2, old ** 2)):
            _assert_same_mean(x.ravel().astype(float), y.ravel().astype(float))
