"""Regressions of the get_lgca interaction names (bug hunt of December 2026)."""

import warnings

import numpy as np
import pytest

from lgca import get_lgca
from lgca.model import ModelSpec, SpaceSpec, StateSpec, TimeSpec, build_model
from lgca.pipeline import InteractionPipelineSpec

FAMILIES = {"classical": dict(), "nove": dict(ve=False), "ib": dict(ib=True), "nove_ib": dict(ib=True, ve=False),
            "species": dict(n_species=2), "nove species": dict(ve=False, n_species=2)}


def _model(name, family="classical", geometry="lin", dims=30, density=1.0, restchannels=None, seed=1, **parameters):
    if restchannels is None:
        restchannels = 1 if family == "nove_ib" else 2
    return get_lgca(geometry=geometry, dims=dims, density=density, restchannels=restchannels, seed=seed,
                    interaction=name, **FAMILIES[family], **parameters)


def _labels(lgca):
    """The labels of the living cells."""
    nodes = lgca.nodes[lgca.nonborder]
    if nodes.dtype == object:
        return np.array(sorted(label for channel in nodes.flat for label in channel), dtype=int)
    return np.sort(nodes[nodes > 0]).astype(int)


def _trait(lgca, name):
    """The values of a trait of the living cells."""
    return np.asarray(lgca.props[name])[_labels(lgca)]


# --------------------------------------------------------------------- traits given to set_interaction

TRAITS = [("ib", "birth", "r_b"), ("ib", "birthdeath", "r_b"), ("ib", "go_and_grow", "r_b"),
          ("ib", "go_or_grow", "kappa"), ("ib", "go_or_grow", "theta"), ("ib", "birthdeath_discrete", "r_b"),
          ("ib", "go_and_grow_mutations", "r_b"),
          ("nove_ib", "birth", "r_b"), ("nove_ib", "birthdeath", "r_b"), ("nove_ib", "go_or_grow", "kappa"),
          ("nove_ib", "go_or_grow", "theta"), ("nove_ib", "birthdeath_cancerdfe", "r_b"),
          ("nove_ib", "evo_steric", "r_b"), ("nove_ib", "go_or_grow_kappa", "kappa"),
          ("nove_ib", "go_or_grow_kappa_chemo", "kappa"), ("nove_ib", "go_or_grow_glioblastoma", "kappa"),
          ("nove_ib", "go_or_grow_glioblastoma", "r_b")]


@pytest.mark.filterwarnings("ignore:Not enough rest channels")
@pytest.mark.parametrize("family, name, trait", TRAITS)
def test_set_interaction_sets_a_given_trait_for_all_cells(family, name, trait):
    """The cells kept the value of the interaction before, while interaction_params showed the new one."""
    lgca = _model(name, family, **{trait: 0.1})
    lgca.timeevo(2, showprogress=False)
    lgca.set_interaction(interaction=name, **{trait: 0.9})
    assert lgca.interaction_params[trait] == 0.9
    assert len(_labels(lgca)) and np.all(_trait(lgca, trait) == 0.9)
    lgca.timeevo(2, showprogress=False)


def test_a_model_with_a_new_birth_rate_grows_like_a_new_model():
    nodes = _model("random_walk", "ib", dims=200).nodes[1:-1]
    new = get_lgca(geometry="lin", ib=True, nodes=nodes, interaction="birthdeath", r_b=0.9, seed=5)
    used = get_lgca(geometry="lin", ib=True, nodes=nodes, interaction="birthdeath", r_b=0.1, seed=5)
    used.set_interaction(interaction="birthdeath", r_b=0.9)
    for lgca in (new, used):
        lgca.timeevo(5, showprogress=False)
    np.testing.assert_array_equal(new.nodes, used.nodes)


@pytest.mark.parametrize("family", ["ib", "nove_ib"])
def test_set_interaction_without_the_trait_keeps_the_evolved_cells(family):
    lgca = _model("birthdeath", family, r_b=0.5, std=0.1)
    lgca.timeevo(5, showprogress=False)
    lgca.props["own"] = list(range(lgca.maxlabel + 1))
    evolved = _trait(lgca, "r_b")
    assert len(np.unique(evolved)) > 1
    lgca.set_interaction(interaction="birthdeath", r_d=0.3)
    np.testing.assert_array_equal(_trait(lgca, "r_b"), evolved)
    lgca.set_interaction(interaction="birthdeath", r_d=0.3, r_b=0.2)
    assert np.all(_trait(lgca, "r_b") == 0.2)
    np.testing.assert_array_equal(_trait(lgca, "own"), _labels(lgca))  # a trait of the user's


@pytest.mark.parametrize("parameters, error", [(dict(r_b=[0.1, 0.2]), "initial cells"), (dict(r_d=2.0), "r_d"),
                                               (dict(r_b=0.4, a_max=-1), "a_max")])
def test_a_failed_set_interaction_leaves_the_model_as_it_was(parameters, error):
    lgca, unchanged = (_model("birthdeath", "nove_ib", r_b=0.3, capacity=20) for _ in range(2))
    with pytest.raises(ValueError, match=error):
        lgca.set_interaction(interaction="birthdeath", capacity=5, **parameters)
    assert lgca.interaction_params == unchanged.interaction_params and lgca.capacity == 20
    np.testing.assert_array_equal(_trait(lgca, "r_b"), _trait(unchanged, "r_b"))
    for model in (lgca, unchanged):
        model.timeevo(3, showprogress=False)
    np.testing.assert_array_equal(_trait(lgca, "r_b"), _trait(unchanged, "r_b"))


def test_reconfigure_warns_that_an_initial_trait_does_not_reach_the_cells():
    spec = ModelSpec(space=SpaceSpec(geometry="lin", dims=(20,)),
                     state=StateSpec(density=1.0, restchannels=1, identity_based=True),
                     time=TimeSpec(steps=2, seed=1),
                     dynamics=InteractionPipelineSpec(operators=[{"name": "birthdeath_discrete",
                                                                  "parameters": {"r_b": 0.1}}]))
    model = build_model(spec)
    with pytest.warns(UserWarning, match="r_b of birthdeath_discrete is the initial value of a cell trait"):
        model.reconfigure({"r_b": 0.9})
    assert np.all(_trait(model.lgca, "r_b") == 0.1)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.reconfigure({"r_d": 0.3})
