"""Regressions of the get_lgca interaction names (bug hunt of December 2026)."""

import warnings

import numpy as np
import pytest

from lgca import get_lgca
from lgca.model import ModelSpec, SpaceSpec, StateSpec, TimeSpec, build_model
from lgca.pipeline import InteractionPipelineSpec

FAMILIES = {"classical": {}, "nove": {"ve": False}, "ib": {"ib": True}, "nove_ib": {"ib": True, "ve": False},
            "species": {"n_species": 2}, "nove species": {"ve": False, "n_species": 2}}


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
def test_set_interaction_without_the_trait_sets_its_default(family):
    """As in version 1.0; an interaction kept from before goes on with the traits that the cells have."""
    lgca = _model("birthdeath", family, r_b=0.5, std=0.1)
    lgca.timeevo(5, showprogress=False)
    lgca.props["own"] = list(range(lgca.maxlabel + 1))
    evolved = _trait(lgca, "r_b")
    assert len(np.unique(evolved)) > 1
    kept = lgca.interaction
    lgca.set_interaction(interaction="random_walk")
    np.testing.assert_array_equal(_trait(lgca, "r_b"), evolved)  # not one of its traits
    lgca.set_interaction(interaction=kept, r_d=0.3)
    np.testing.assert_array_equal(_trait(lgca, "r_b"), evolved)
    lgca.set_interaction(interaction="birthdeath", r_d=0.3, r_b=0.6)
    assert np.all(_trait(lgca, "r_b") == 0.6)
    lgca.set_interaction(interaction="birthdeath", r_d=0.3)
    assert np.all(_trait(lgca, "r_b") == 0.2) and lgca.interaction_params["r_b"] == 0.2
    np.testing.assert_array_equal(_trait(lgca, "own"), _labels(lgca))  # a trait of the user's


@pytest.mark.parametrize("parameters, error", [({"r_b": [0.1, 0.2]}, "initial cells"), ({"r_d": 2.0}, "r_d"),
                                               ({"r_b": 0.4, "a_max": -1}, "a_max")])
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
    with pytest.warns(UserWarning, match="initial trait 'r_b'; the living cells keep their values"):
        model.reconfigure({"r_b": 0.9})
    assert np.all(_trait(model.lgca, "r_b") == 0.1)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.reconfigure({"r_d": 0.3})


# ---------------------------------------------------------------- lgca.interaction_params changed directly


@pytest.mark.parametrize("family, name, changes", [
    ("classical", "birthdeath", {"r_d": 0.6}), ("classical", "alignment", {"beta": 0.0}),
    ("nove", "dd_alignment", {"beta": 0.0, "include_center": True}), ("nove", "go_or_grow", {"capacity": 3}),
    ("ib", "birthdeath", {"r_d": 0.6}), ("nove_ib", "birthdeath", {"r_d": 0.6, "capacity": 3}),
    ("nove_ib", "evo_steric", {"r_d": 0.4}), ("species", "birth", {"r_b": 0.9}),
    ("nove species", "birthdeath", {"r_b": [0.1, 0.9]})])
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


@pytest.mark.parametrize("changes, error", [({"r_d": 2.0}, "r_d"), ({"rd": 0.1}, "'rd', which 'birthdeath' does not"),
                                            ({"capacity": -1}, "capacity")])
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


def _flux_to_the_centre(lgca):
    """The flux of every node in the direction of the middle of the lattice, after one interaction step."""
    lgca.interaction(lgca)
    axes = np.meshgrid(*[np.arange(length) - (length - 1) / 2 for length in lgca.dims], indexing="ij")
    towards = -np.stack(axes, axis=-1)
    towards /= np.maximum(np.linalg.norm(towards, axis=-1, keepdims=True), 1e-9)
    return (lgca.calc_flux(lgca.nodes[lgca.nonborder].astype(float)) * towards).sum(-1).ravel()


@pytest.mark.parametrize("geometry, dims, beta", [("lin", (10000,), 2.0), ("lin", (10000,), -1.0),
                                                  ("square", (100, 100), 50.0)])
def test_default_chemotaxis_is_as_strong_as_in_version_1(geometry, dims, beta):
    """In 1D, beta multiplied the raw gradient, about 2 / l, instead of the gradient divided by its largest value."""
    from tests.legacy import legacy_lgca

    nodes = np.random.default_rng(1).random(dims + (2 * len(dims),)) < 0.5
    new, legacy = (_flux_to_the_centre(factory(geometry=geometry, nodes=nodes, interaction="chemotaxis", beta=beta,
                                               seed=seed)) for seed, factory in enumerate((get_lgca, legacy_lgca)))
    error = np.sqrt((new.var() + legacy.var()) / len(new))
    assert abs(legacy.mean()) > 20 * error
    assert abs(new.mean() - legacy.mean()) < 4 * error


def test_the_strength_of_1d_chemotaxis_does_not_depend_on_the_length_of_the_lattice():
    short = np.concatenate([_flux_to_the_centre(_model("chemotaxis", dims=100, density=1.0, restchannels=0, seed=seed))
                            for seed in range(100)])
    long = _flux_to_the_centre(_model("chemotaxis", dims=10000, density=1.0, restchannels=0))
    error = np.sqrt((short.var() + long.var()) / len(long))
    assert long.mean() > 20 * error
    assert abs(short.mean() - long.mean()) < 4 * error


@pytest.mark.parametrize("dims", [1, 2, 3])
def test_1d_chemotaxis_runs_on_the_shortest_lattices(dims):
    lgca = _model("chemotaxis", dims=dims, density=1.0)
    lgca.timeevo(3, showprogress=False)
    assert np.isfinite(lgca.concentration).all() and lgca.concentration.max() <= 1


def test_a_changed_beta_keeps_the_scale_of_1d_chemotaxis_and_a_field_of_the_user():
    changed, new = _model("chemotaxis", dims=300, beta=0.0), _model("chemotaxis", dims=300, beta=3.0)
    changed.interaction_params["beta"] = 3.0
    for lgca in (changed, new):
        lgca.timeevo(5, showprogress=False)
    np.testing.assert_array_equal(changed.nodes, new.nodes)
    changed.concentration = own = np.linspace(0, 1, 300)
    changed.interaction_params["beta"] = 4.0
    changed.timestep()
    assert changed.concentration is own
    changed.set_interaction(interaction="chemotaxis")  # starts with its own field
    np.testing.assert_array_equal(changed.concentration, new.concentration)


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


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_a_1d_concentration_of_the_spec_is_not_scaled():
    values = np.random.default_rng(1).random(50)
    legacy, rule = (build_model(_spec(name, {"concentration": values}, "lin", (50,), beta=2.0, **parameters))
                    for name, parameters in (("classical.chemotaxis", {}), ("chemotaxis", {"field": "concentration"})))
    for model in (legacy, rule):
        model.run(False)
    np.testing.assert_array_equal(legacy.lgca.nodes, rule.lgca.nodes)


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


# ------------------------------------------------------------------------- what get_lgca takes as interaction


def _decorated():
    import lgca as package
    from lgca.builtin_rules import polar_alignment, random_walk
    from lgca.legacy_names import _NAMES

    @package.reorientation_term(coupling="flux", register=False)
    def own_term(state):
        return state.gradient(state.density)

    return {"built-in term": polar_alignment, "own term": own_term, "rule": random_walk,
            "stack": _NAMES["classical"]["alignment"].stack}


@pytest.mark.parametrize("family", ["classical", "nove_ib", "species"])
@pytest.mark.parametrize("kind", ["built-in term", "own term", "rule", "stack"])
def test_a_decorated_rule_or_term_is_refused_as_interaction(kind, family):
    """A term was accepted and did nothing, a rule failed at the first step with a message about its call."""
    decorated = _decorated()[kind]
    message = r"ReorientationSpec\(terms" if "term" in kind else r"operators=\["
    with pytest.raises(TypeError, match=message):
        _model(decorated, family)
    lgca, unchanged = (_model("random_walk", family) for _ in range(2))
    with pytest.raises(TypeError, match=message):
        lgca.set_interaction(interaction=decorated)
    for model in (lgca, unchanged):
        model.timeevo(2, showprogress=False)
    np.testing.assert_array_equal(lgca._channel_counts(lgca.nodes), unchanged._channel_counts(unchanged.nodes))


def test_functions_and_callable_objects_are_still_interactions():
    import functools

    class Emptying:
        def __call__(self, lgca):
            lgca.nodes[...] = 0

    def empty(lgca, value):
        lgca.nodes[...] = value

    for interaction in (Emptying(), functools.partial(empty, value=0), lambda lgca: empty(lgca, 0)):
        lgca = _model(interaction)
        lgca.timestep()
        assert not lgca.nodes.any()


# ----------------------------------------------------------------- the names a model accepts, and those that run

MODELS = [(family, 1 if "species" not in family else n) for family in FAMILIES
          for n in ((1,) if "species" not in family else (2, 3))]


@pytest.mark.filterwarnings("ignore:Not enough rest channels", "ignore:identity-based models without volume exclusion")
@pytest.mark.parametrize("geometry, dims", [("lin", 12), ("square", (6, 6)), ("cubic", (3, 3, 3))])
@pytest.mark.parametrize("family, n_species", MODELS)
def test_every_listed_interaction_runs(family, n_species, geometry, dims):
    """go_or_grow with volume exclusion and several species, and excitable_medium with three, failed at every step."""
    keywords = {**FAMILIES[family], **({"n_species": n_species} if n_species > 1 else {})}
    model = {"geometry": geometry, "dims": dims, "density": 1.0, "seed": 1,
             "restchannels": 1 if family == "nove_ib" else 2}
    names = get_lgca(interaction="only_propagation", **model, **keywords).interactions
    for name in names:
        get_lgca(interaction=name, **model, **keywords).timeevo(2, showprogress=False)
    with pytest.raises(ValueError, match="Unknown interaction 'alignmnet'") as error:
        get_lgca(interaction="alignmnet", **model, **keywords)
    assert str(error.value).split("Implemented interactions: ")[1].split(", ") == names


@pytest.mark.parametrize("name, n_species, refused", [("go_or_grow", 2, True), ("go_or_grow", 3, True),
                                                      ("excitable_medium", 2, False), ("excitable_medium", 3, True),
                                                      ("excitable_medium_ms", 2, False),
                                                      ("excitable_medium_ms", 3, True)])
def test_a_name_that_does_not_fit_the_number_of_species_is_refused_when_the_model_is_built(name, n_species, refused):
    lgca = get_lgca(geometry="square", dims=(5, 5), n_species=n_species, restchannels=2, interaction="random_walk")
    assert (name in lgca.interactions) is not refused
    if refused:
        with pytest.raises(ValueError, match=f"{name} works with .* species.* but this model has {n_species}"):
            lgca.set_interaction(interaction=name)
        assert lgca.interaction.__name__ == "random_walk"
    else:
        lgca.set_interaction(interaction=name)
    lgca.timestep()


@pytest.mark.parametrize("family, name", [
    ("classical", "go_or_rest"), ("classical", "go_or_grow"), ("classical", "excitable_medium"),
    ("nove", "go_or_rest"), ("nove", "go_or_grow"), ("ib", "go_or_grow"), ("species", "go_or_rest"),
    ("species", "excitable_medium"), ("species", "excitable_medium_ms"), ("nove species", "go_or_rest"),
    ("nove species", "go_or_grow")])
def test_an_interaction_that_needs_a_rest_channel_is_refused_when_the_model_is_built(family, name):
    with pytest.raises(ValueError, match=f"{name} requires at least one rest channel"):
        _model(name, family, restchannels=0)


def test_excitable_medium_ms_takes_the_rest_channels_of_the_nodes():
    """It asked for restchannels=4 although the nodes have them."""
    nodes = np.random.default_rng(1).random((6, 6, 2, 8)) < 0.4
    models = [get_lgca(geometry="square", n_species=2, nodes=nodes, interaction="excitable_medium_ms", seed=1, **rest)
              for rest in ({}, {"restchannels": 4})]
    for lgca in models:
        assert lgca.restchannels == 4
        lgca.timeevo(2, showprogress=False)
    np.testing.assert_array_equal(models[0].nodes, models[1].nodes)
    with pytest.raises(ValueError, match="restchannels must be a non-negative integer"):
        get_lgca(geometry="square", n_species=2, dims=(6, 6), interaction="excitable_medium_ms", restchannels=None)


# ----------------------------------------------------------------------------------- capacity after random_reset


@pytest.mark.parametrize("name, capacity", [("evo_steric", 512), ("random_walk", 3), ("birthdeath", 8)])
def test_random_reset_does_not_turn_the_default_capacity_into_a_given_one(name, capacity):
    lgca = _model("birth", "nove_ib")
    lgca.random_reset(1.0)
    assert lgca.capacity == lgca.interaction_params["capacity"] == 8
    lgca.set_interaction(interaction=name)
    assert lgca.capacity == lgca.interaction_params["capacity"] == capacity


@pytest.mark.parametrize("give", [lambda capacity: _model("birth", "nove_ib", capacity=capacity),
                                  lambda capacity: _model("birth", "nove_ib")])
def test_a_given_capacity_survives_random_reset(give):
    lgca = give(20)
    lgca.interaction_params["capacity"] = 20  # or changed there
    lgca.random_reset(1.0)
    lgca.set_interaction(interaction="evo_steric")
    assert lgca.capacity == lgca.interaction_params["capacity"] == 20


# ---------------------------------------------------------------------------------- descriptions and messages


@pytest.mark.parametrize("name", ["classical.excitable_medium", "multispecies.excitable_medium_ms"])
def test_the_excitable_medium_stacks_describe_the_species_and_parameters_of_the_rule(name):
    """Species 0 and 1 were swapped, and beta, a threshold, was the 'sensitivity to the directional cue'."""
    from lgca.plugins import describe_plugin

    stack, rule = describe_plugin(name), describe_plugin("excitable_medium")
    assert "Barkley" in stack.description
    if name.endswith("_ms"):
        assert "activators (species 1) move, inhibitors (species 0) rest" in stack.description
    for parameter in ("alpha", "beta", "N"):
        description = rule.parameter_specs[parameter].description
        assert description and stack.parameter_specs[parameter].description == description


def test_the_default_capacity_and_the_traits_are_logged(caplog):
    with caplog.at_level("INFO", logger="lgca"):
        lgca = _model("evo_steric", "nove_ib")
        assert "evo_steric: capacity set to 512 (default)" in caplog.messages
        assert "evo_steric: r_b set to 0.1 (default)" in caplog.messages
        caplog.clear()
        lgca.set_interaction(interaction="birthdeath", capacity=20)
        assert not [message for message in caplog.messages if "capacity" in message]
        assert "birthdeath: r_b set to 0.2 (default)" in caplog.messages
        kept = lgca.interaction
        caplog.clear()
        lgca.set_interaction(interaction=kept)
        assert [message for message in caplog.messages if "keep their trait r_b" in message]
        caplog.clear()
        _model("random_walk", "nove_ib")  # the capacity is that of the model
        assert not [message for message in caplog.messages if "capacity" in message]


@pytest.mark.parametrize("family", FAMILIES)
def test_the_default_interaction_is_the_documented_one(family):
    lgca = get_lgca(geometry="lin", dims=6, seed=1, **FAMILIES[family])
    assert lgca.interaction.__name__ == ("dd_alignment" if family == "nove" else "random_walk")
