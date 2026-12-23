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


# ---------------------------------------------------------------- lgca.interaction_params changed directly


@pytest.mark.parametrize("family, name, changes", [
    ("classical", "birthdeath", dict(r_d=0.6)), ("classical", "alignment", dict(beta=0.0)),
    ("nove", "dd_alignment", dict(beta=0.0, include_center=True)), ("nove", "go_or_grow", dict(capacity=3)),
    ("ib", "birthdeath", dict(r_d=0.6)), ("nove_ib", "birthdeath", dict(r_d=0.6, capacity=3)),
    ("nove_ib", "evo_steric", dict(r_d=0.4)), ("species", "birth", dict(r_b=0.9)),
    ("nove species", "birthdeath", dict(r_b=[0.1, 0.9]))])
def test_a_changed_entry_of_interaction_params_is_used(family, name, changes):
    """The dictionary was a copy: a change showed in print(lgca), but the model ran with the old value."""
    changed, expected, untouched = (_model(name, family, dims=100) for _ in range(3))
    for lgca in (changed, expected, untouched):
        lgca.timeevo(2, showprogress=False)
    parameters = changed.interaction_params
    for key, value in changes.items():
        parameters[key] = value
    expected.set_interaction(interaction=name, **changes)
    for lgca in (changed, expected, untouched):
        lgca.timeevo(5, showprogress=False)
    counts = [lgca._channel_counts(lgca.nodes) for lgca in (changed, expected, untouched)]
    np.testing.assert_array_equal(counts[0], counts[1])
    assert not np.array_equal(counts[0], counts[2])
    assert changed.interaction_params is parameters and changed.interaction_params == expected.interaction_params
    assert changed._compiled_model._step == 7  # the same model goes on


def test_an_array_of_interaction_params_changed_in_place_is_used():
    lgca = _model("chemotaxis", dims=50, density=0.5, gradient=np.ones((52, 1)), beta=20.0)
    lgca.interaction_params["gradient"][:] = -1.0
    lgca.interaction(lgca)  # also without a step
    flux = lgca.calc_flux(lgca.nodes[lgca.nonborder])
    assert flux.min() < 0 and flux.max() <= 0


def test_a_deleted_entry_of_interaction_params_returns_to_its_default():
    lgca = _model("birthdeath", r_d=0.9)
    del lgca.interaction_params["r_d"]
    lgca.timestep()
    assert lgca.interaction_params == {"r_b": 0.2, "r_d": 0.05}


@pytest.mark.parametrize("changes, error", [(dict(r_d=2.0), "r_d"), (dict(rd=0.1), "'rd', which 'birthdeath' does not"),
                                            (dict(capacity=-1), "capacity")])
def test_a_wrong_entry_of_interaction_params_is_refused_and_can_be_corrected(changes, error):
    lgca, unchanged = (_model("birthdeath", "nove_ib") for _ in range(2))
    before = dict(lgca.interaction_params)
    lgca.interaction_params.update(changes)
    for _ in range(2):
        with pytest.raises(ValueError, match=error):
            lgca.timestep()
    assert lgca.capacity == unchanged.capacity
    lgca.interaction_params.clear()
    lgca.interaction_params.update(before)
    for model in (lgca, unchanged):
        model.timeevo(3, showprogress=False)
    np.testing.assert_array_equal(_trait(lgca, "r_b"), _trait(unchanged, "r_b"))


def test_a_changed_initial_trait_in_interaction_params_warns_and_leaves_the_cells():
    lgca = _model("birthdeath", "ib", r_b=0.1, std=0.0)
    lgca.interaction_params["r_b"] = 0.9
    with pytest.warns(UserWarning, match=r"set_interaction\(interaction='birthdeath', r_b=...\)"):
        lgca.timestep()
    assert np.all(_trait(lgca, "r_b") == 0.1)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # once per change
        lgca.timestep()


def test_a_function_still_reads_its_live_parameters():
    seen = []
    lgca = _model(lambda lgca: seen.append(lgca.interaction_params["rate"]), rate=1)
    lgca.timestep()
    lgca.interaction_params["rate"] = 2
    lgca.timestep()
    assert seen == [1, 2]


# -------------------------------------------------------- fields and families that an interaction brings


@pytest.mark.parametrize("family", ["classical", "species"])
def test_a_given_gradient_leaves_the_methods_of_the_model(family):
    """The field was stored as lgca.gradient, in place of the method."""
    lgca = _model("chemotaxis", family, geometry="square", dims=(6, 6), gradient=np.ones((8, 8, 2)))
    lgca.timeevo(2, showprogress=False)
    lgca.gradient(lgca.cell_density.astype(float))
    lgca.set_interaction(interaction="aggregation")
    lgca.timeevo(2, showprogress=False)
    lgca.set_interaction(interaction="chemotaxis")
    lgca.timeevo(2, showprogress=False)


def _spec(name, fields=None, geometry="square", dims=(8, 8), identity_based=False, **parameters):
    return ModelSpec(space=SpaceSpec(geometry=geometry, dims=dims),
                     state=StateSpec(density=1.0, restchannels=1, identity_based=identity_based, fields=fields or {}),
                     time=TimeSpec(steps=3, seed=1),
                     dynamics=InteractionPipelineSpec(operators=[{"name": name, "parameters": parameters}]))


@pytest.mark.filterwarnings("ignore::FutureWarning")
@pytest.mark.parametrize("name, field, shape", [("classical.chemotaxis", "concentration", (8, 8)),
                                                ("classical.contact_guidance", "director", (8, 8, 2))])
def test_reconfigure_keeps_the_field_of_the_spec(name, field, shape):
    """The default field of the interaction replaced it."""
    values = np.random.default_rng(1).random(shape)
    model = build_model(_spec(name, {field: values}, beta=2.0))
    before = np.array(getattr(model.lgca, field))
    model.reconfigure({"beta": 3.0})
    np.testing.assert_array_equal(getattr(model.lgca, field), before)
    np.testing.assert_array_equal(before[model.lgca.nonborder], values)


def test_contact_guidance_returns_to_its_default_director():
    lgca = _model("contact_guidance", geometry="square", dims=(6, 6), director=np.full((8, 8, 2), 0.5))
    assert np.all(lgca.director == 0.5)
    lgca.interaction_params["beta"] = 3.0
    lgca.timestep()
    assert np.all(lgca.director == 0.5)
    lgca.set_interaction(interaction="contact_guidance")
    assert np.all(lgca.director[..., 0] == 1) and np.all(lgca.director[..., 1] == 0)


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_a_changed_parameter_keeps_the_families():
    """reconfigure and set_interaction made every living cell a family of its own."""
    lgca = _model("birthdeath", "ib", r_d=0.3, track_inheritance=True)
    model = build_model(_spec("ib.birthdeath", None, "lin", (30,), True, r_d=0.3, track_inheritance=True))
    changes = [lambda: lgca.set_interaction(interaction="birthdeath", r_d=0.1, track_inheritance=True),
               lambda: lgca.interaction_params.update(r_d=0.2) or lgca.interaction(lgca)]
    lgca.timeevo(10, showprogress=False)
    for change in changes:
        families = set(_trait(lgca, "family"))
        assert len(families) < len(_labels(lgca))
        change()
        assert set(_trait(lgca, "family")) <= families
    for _ in range(10):
        model.step()
    families = _trait(model.lgca, "family")
    model.reconfigure({"r_d": 0.1})
    np.testing.assert_array_equal(_trait(model.lgca, "family"), families)
    lgca.random_reset(1.0)  # a new population
    assert len(set(_trait(lgca, "family"))) == len(_labels(lgca))
