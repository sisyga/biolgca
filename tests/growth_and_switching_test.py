"""Birth, death, mutation, go-or-grow and phenotype switching against their probabilities and earlier versions."""

import numpy as np
import pytest

from lgca.builtin_rules import go_or_grow_layout, tanh_switch
from lgca.lattice_state import LatticeState
from lgca.model import (
    Description,
    ModelSpec,
    SpaceSpec,
    StateSpec,
    TimeSpec,
    build_model,
)
from lgca.pipeline import InteractionPipelineSpec
from lgca.switching import parse_probability
from lgca.testing import check_interaction

# ----------------------------------------------------------------------------------------------- birth and death

GROWTH_DIMS = (100, 100)


def _growing(nodes, operator, geometry="square", ve=True, identity=False, seed=1, capacity=None, traits=None,
           n_species=1, rest=1):
    return build_model(ModelSpec(
        space=SpaceSpec(geometry=geometry, dims=nodes.shape[:len(nodes.shape) - 1 - (n_species > 1)]),
        state=StateSpec(nodes=nodes, restchannels=rest, volume_exclusion=ve, identity_based=identity,
                        capacity=capacity, traits=traits or {}, n_species=n_species),
        time=TimeSpec(steps=1, seed=seed),
        dynamics=InteractionPipelineSpec(operators=[operator], propagation=False)))


def _counts(model, n_species=1):
    lgca = model.lgca
    if n_species > 1:
        return lgca.nodes[lgca.nonborder].sum(-1).astype(int)
    return lgca.cell_density[lgca.nonborder].astype(int)


def _births(nodes, operator, n_species=1, **options):
    model = _growing(nodes, operator, n_species=n_species, **options)
    before = _counts(model, n_species)
    model.step()
    return before, _counts(model, n_species) - before


def _labels(occupied):
    return np.where(occupied, np.cumsum(occupied).reshape(occupied.shape), 0).astype(np.uint64)


def _lists(counts):
    nodes = np.empty(counts.shape, dtype=object)
    first = 0
    for index in np.ndindex(counts.shape):
        nodes[index] = list(range(first, first + counts[index]))
        first += counts[index]
    return nodes


def _assert_same_distribution(new, legacy, spread=True):
    (density, a), (density_legacy, b) = new, legacy
    np.testing.assert_array_equal(density, density_legacy)
    total = density.sum(-1) if density.ndim > len(GROWTH_DIMS) else density
    compared = 0
    for level in np.unique(total):
        at = total == level
        if at.sum() < 100:
            continue
        for x, y in ((a[at], b[at]), (a[at] ** 2, b[at] ** 2))[:1 + spread]:
            error = np.sqrt((x.var(0) + y.var(0)) / at.sum())
            assert np.all(np.abs(x.mean(0) - y.mean(0)) <= 4 * error + 1e-12), level
        compared += 1
    assert compared >= 3


def test_classical_births_match_the_legacy_rule_in_the_mean():
    # legacy: every empty channel is filled with probability r_b * n / K, so the variance differs
    nodes = np.random.default_rng(0).random(GROWTH_DIMS + (5,)) < 0.4
    new = _births(nodes, {"name": "birth_death", "parameters": {"birth_rate": 0.4, "death_rate": 0.2}})
    legacy = _births(nodes, {"name": "legacy.classical.birthdeath", "parameters": {"r_b": 0.4, "r_d": 0.2}}, seed=2)
    _assert_same_distribution(new, legacy, spread=False)


def test_identity_births_without_volume_exclusion_match_the_legacy_rule():
    lists = _lists(np.random.default_rng(0).poisson(0.8, GROWTH_DIMS + (5,)))
    options = {"ve": False, "identity": True, "capacity": 10}
    new = _births(lists, {"name": "birth_death", "parameters": {"birth_rate": "r_b", "death_rate": 0.2}},
                  traits={"r_b": 0.4}, **options)
    legacy = _births(lists, {"name": "legacy.nove_ib.birthdeath", "parameters": {"r_b": 0.4, "r_d": 0.2, "std": 1e-9,
                                                                         "a_max": 1.0}}, seed=2, **options)
    _assert_same_distribution(new, legacy)


def test_species_births_with_mutations_match_the_legacy_rule():
    nodes = np.random.default_rng(0).poisson(0.4, GROWTH_DIMS + (2, 5))
    matrix = [[0.9, 0.1], [0.2, 0.8]]
    options = {"ve": False, "capacity": 8, "n_species": 2}
    new = _births(nodes, {"name": "birth_death", "parameters": {"birth_rate": [0.3, 0.6], "death_rate": 0.2,
                                                                "mutation_matrix": matrix}}, **options)
    legacy = _births(nodes, {"name": "legacy.multispecies.birthdeath", "parameters": {"r_b": [0.3, 0.6], "r_d": 0.2,
                                                                              "mutation_matrix": matrix}},
                     seed=2, **options)
    _assert_same_distribution(new, legacy)


@pytest.mark.parametrize("identity", [False, True])
def test_volume_exclusion_gives_logistic_growth(identity):
    # a node with n of K cells changes by r_b n (K - n) / K - r_d n on average, also when nearly full
    occupied = np.random.default_rng(4).random((200, 200, 5)) < 0.7
    nodes = _labels(occupied) if identity else occupied
    parameters = {"birth_rate": "r_b" if identity else 0.4, "death_rate": 0.1}
    density, births = _births(nodes, {"name": "birth_death", "parameters": parameters}, identity=identity,
                              traits={"r_b": 0.4} if identity else None)
    for n in range(1, 5):
        at = density == n
        error = births[at].std() / np.sqrt(at.sum())
        assert abs(births[at].mean() - (0.4 * n * (5 - n) / 5 - 0.1 * n)) < 4 * error, n


def _identity_model(ve, parameters, traits, seed=3):
    counts = np.zeros((100, 100, 5), dtype=int)
    counts[..., 0] = 1
    nodes = _labels(counts.astype(bool)) if ve else _lists(counts)
    return _growing(nodes, {"name": "birth_death", "parameters": parameters}, ve=ve, identity=True,
                  capacity=None if ve else 100, traits=traits, seed=seed)


def _daughter_values(model, name, first):
    labels = np.array([label for channel in model.lgca.nodes[model.lgca.nonborder].flat
                       for label in (channel if isinstance(channel, list) else [channel]) if label >= first])
    return np.asarray(model.lgca.props[name])[labels]


@pytest.mark.parametrize("ve", [True, False])
def test_a_redrawn_normal_change_is_a_truncated_normal(ve):
    effect = {"distribution": "normal", "scale": 0.1, "bounds": [0.0, 0.5], "at_bounds": "redraw"}
    model = _identity_model(ve, {"birth_rate": 1.0, "mutation": {"r": effect}}, {"r": 0.45})
    first = model.lgca.maxlabel + 1
    model.step()
    values = _daughter_values(model, "r", first)
    assert len(values) > 5000 and values.min() >= 0 and values.max() <= 0.5
    from scipy.stats import truncnorm

    law = truncnorm((0 - 0.45) / 0.1, (0.5 - 0.45) / 0.1, loc=0.45, scale=0.1)
    assert abs(values.mean() - law.mean()) < 4 * law.std() / np.sqrt(len(values))
    assert abs(values.std() - law.std()) < 0.05 * law.std()


def _rest_counts(model):
    lgca = model.lgca
    counts = lgca._channel_counts(lgca.nodes[lgca.nonborder]).astype(int)
    return counts[..., :lgca.velocitychannels], counts[..., lgca.velocitychannels:]


@pytest.mark.parametrize("ve, identity", [(True, False), (False, False), (True, True), (False, True)])
def test_a_channel_set_limits_who_dies_and_divides_and_where_daughters_go(ve, identity):
    # go-or-grow: only resting cells divide, into rest channels; the logistic factor counts the cells of
    # the set with volume exclusion (4 rest channels) and all cells of the node without (one rest channel)
    rng = np.random.default_rng(5)
    rest = 4 if ve else 1
    if ve:
        occupied = rng.random(GROWTH_DIMS + (4 + rest,)) < 0.4
        nodes = _labels(occupied) if identity else occupied
    else:
        counts = rng.poisson(0.6, GROWTH_DIMS + (4 + rest,))
        nodes = _lists(counts) if identity else counts
    model = _growing(nodes, {"name": "birth_death", "parameters": {
        "birth_rate": 0.5, "death_rate": 0.1, "channels": "rest"}}, ve=ve, identity=identity, rest=rest,
        capacity=None if ve else 12, seed=3)
    moving, resting = _rest_counts(model)
    model.step()
    moving_after, resting_after = _rest_counts(model)
    np.testing.assert_array_equal(moving_after, moving)  # moving cells neither die nor divide
    n_rest = resting.sum(-1)
    change = resting_after.sum(-1) - n_rest
    crowding = 1 - n_rest / rest if ve else 1 - (moving.sum(-1) + n_rest) / 12
    expected = 0.5 * n_rest * np.clip(crowding, 0, 1) - 0.1 * n_rest
    error = np.sqrt(np.maximum(change.var(), 1e-12) / change.size)
    assert abs(change.mean() - expected.mean()) < 4 * error


def _levels_model(family_ve, identity, parameters, n_nodes=20000, levels=5, n_species=1, traits=None):
    """One cell per node (and species) in channel 0 of a 1D lattice; the field u has ``levels`` values."""
    K = 3
    occupied = np.zeros((n_nodes,) + ((n_species,) if n_species > 1 else ()) + (K,), dtype=bool)
    occupied[..., 0] = True
    if identity:
        nodes = _labels(occupied) if family_ve else _lists(occupied.astype(int))
    else:
        nodes = occupied if family_ve else occupied.astype(int)
    level = np.arange(n_nodes) * levels // n_nodes
    model = build_model(ModelSpec(
        space=SpaceSpec(geometry="lin", dims=(n_nodes,)),
        state=StateSpec(nodes=nodes, restchannels=1, volume_exclusion=family_ve, identity_based=identity,
                        capacity=None if family_ve else 4, n_species=n_species, traits=traits or {},
                        fields={"u": level / (levels - 1)}),
        time=TimeSpec(steps=1, seed=21),
        dynamics=InteractionPipelineSpec(operators=[{"name": "birth_death", "parameters": parameters}],
                                         propagation=False)))
    return model, level, (K if family_ve else 4) * (n_species if family_ve and not identity else 1)


def _assert_one_cell_per_level(after, level, p_birth, p_death, capacity):
    """One cell per node: after one step 0, 1 or 2 cells, with the probabilities of the node's level."""
    for value in np.unique(level):
        u = value / level.max()
        q, d = p_birth(u) * (1 - 1 / capacity), p_death(u)
        expected = np.array([d * (1 - q), (1 - d) * (1 - q) + d * q, (1 - d) * q])
        at = after[level == value]
        observed = np.bincount(at, minlength=3)[:3] / at.size
        np.testing.assert_allclose(observed, expected, atol=4 * np.sqrt(0.25 / at.size), err_msg=str(u))


def test_a_rate_that_responds_to_cues_may_read_traits():
    # every cell divides with its own maximal rate and half-saturation constant
    model, level, capacity = _levels_model(False, True, {"birth_rate": {"max": "top", "hill": [
        {"name": "field", "field": "u", "K": "K"}]}}, traits={"K": 0.5, "top": 0.9})
    model.step()
    after = model.lgca.cell_density[model.lgca.nonborder].astype(int)
    _assert_one_cell_per_level(after, level, lambda u: 0.9 * u / (0.5 + u), lambda u: 0.0, capacity)


# ---------------------------------------------------------------------------------------------------- go-or-grow

SWITCH_DIMS = (60, 60)
REST_CHANNELS = {True: 6, False: 1}
PARAMETERS = {"kappa": 4.0, "theta": 0.5, "r_b": 0.3, "r_d": 0.05}


def _legacy_nodes(ve, seed):
    """Random states over the whole density range: node i holds about i % 13 cells."""
    rng = np.random.default_rng(seed)
    channels = 6 + REST_CHANNELS[ve]
    level = (np.arange(np.prod(SWITCH_DIMS)) % 13).reshape(SWITCH_DIMS) / 12
    if ve:
        return rng.random(SWITCH_DIMS + (channels,)) < level[..., None]
    return rng.poisson(1.5 * level[..., None], SWITCH_DIMS + (channels,))


def _two_species(nodes):
    split = np.zeros(nodes.shape[:-1] + (2, nodes.shape[-1]), dtype=nodes.dtype)
    split[..., 0, :6] = nodes[..., :6]
    split[..., 1, 6:] = nodes[..., 6:]
    return split


def _step(nodes, operators, **state):
    compiled = build_model(ModelSpec(
        description=Description(title="go-or-grow step"),
        space=SpaceSpec(geometry="hex", dims=SWITCH_DIMS),
        state=StateSpec(nodes=nodes, restchannels=REST_CHANNELS[nodes.dtype == bool],
                        volume_exclusion=nodes.dtype == bool, **state),
        time=TimeSpec(steps=1, seed=1),
        dynamics=InteractionPipelineSpec(operators=operators, propagation=False),
    ))
    compiled.step()
    return compiled.lgca.nodes[compiled.lgca.nonborder]


def _migrating_and_resting(nodes):
    if nodes.ndim == 4:
        return nodes[..., 0, :].sum(-1), nodes[..., 1, :].sum(-1)
    return nodes[..., :6].sum(-1), nodes[..., 6:].sum(-1)


def _go_or_grow(n_species, when_full="legacy"):
    switch = {key: PARAMETERS[key] for key in ("kappa", "theta")}
    growth = {key: PARAMETERS[key] for key in ("r_b", "r_d")}
    walk = {"channels": "velocity"} | ({"species": 0} if n_species == 2 else {})
    return [{"name": "go_or_rest" if n_species == 1 else "go_or_grow.switch",
             "parameters": switch | {"when_full": when_full}},
            {"name": "go_or_grow.growth", "parameters": growth | {"when_full": when_full}},
            {"name": "random_walk", "parameters": walk}]


@pytest.mark.parametrize("n_species", [1, 2])
@pytest.mark.parametrize("ve", [True, False])
def test_one_step_matches_the_legacy_rule_at_every_density(ve, n_species):
    nodes = _legacy_nodes(ve, seed=4)
    legacy = _step(nodes, [{"name": "legacy.classical.go_or_grow" if ve else "legacy.nove.go_or_grow",
                            "parameters": PARAMETERS}])
    if n_species == 1:
        two = _step(nodes, _go_or_grow(1))
    else:
        two = _step(_two_species(nodes), _go_or_grow(2), n_species=2)

    density = nodes.sum(-1)
    for expected, measured in zip(_migrating_and_resting(legacy), _migrating_and_resting(two)):
        for level in np.unique(density):
            at_level = density == level
            if at_level.sum() < 50:
                continue
            error = np.sqrt((expected[at_level].var() + measured[at_level].var()) / at_level.sum())
            assert abs(expected[at_level].mean() - measured[at_level].mean()) < 4 * error + 1e-9, level


@pytest.mark.parametrize("rule, parameters", [
    ("go_or_rest", {"kappa": 4.0, "theta": 0.5}),
    ("go_or_rest", {"kappa": -4.0, "theta": 0.5, "when_full": "reject"}),
    ("go_or_grow.switch", {"kappa": 4.0, "theta": 0.5}),
    ("go_or_grow.switch", {"kappa": -4.0, "theta": 0.5, "when_full": "reject"}),
    ("go_or_grow.growth", {"r_b": 0.3, "r_d": 0.05}),
    ("go_or_grow.growth", {"r_b": 0.3, "r_d": 0.05, "r_d_resting": 0.0, "when_full": "reject"}),
])
def test_go_or_grow_rules_keep_each_species_in_its_channels(rule, parameters):
    species = 1 if rule == "go_or_rest" else 2
    check_interaction(rule, parameters, families=("classical", "nove"), n_species=(species,),
                      prepare=go_or_grow_layout)
    if species == 1:
        return
    compiled = build_model(ModelSpec(
        description=Description(title="layout"),
        space=SpaceSpec(geometry="hex", dims=(20, 20)),
        state=StateSpec(nodes=_two_species(_legacy_nodes(True, 1)[:20, :20]), restchannels=6, n_species=2),
        time=TimeSpec(steps=5, seed=2),
        dynamics=InteractionPipelineSpec(operators=[{"name": rule, "parameters": parameters}]),
    ))
    for _ in range(5):
        compiled.step()
        nodes = compiled.lgca.nodes[compiled.lgca.nonborder]
        assert not nodes[..., 0, 6:].any() and not nodes[..., 1, :6].any()


def _rest_model(nodes, parameters, identity=False, fields=None, n_species=1, capacity=None):
    ve = nodes.dtype == bool
    return build_model(ModelSpec(
        space=SpaceSpec(geometry="square", dims=nodes.shape[:2]),
        state=StateSpec(nodes=nodes, restchannels=1, volume_exclusion=ve, identity_based=identity,
                        n_species=n_species, capacity=capacity if ve else 8, fields=fields or {}),
        time=TimeSpec(steps=1, seed=3),
        dynamics=InteractionPipelineSpec(operators=[{"name": "go_or_rest", "parameters": parameters}],
                                         propagation=False)))


def test_cells_rest_with_a_probability_that_responds_to_a_field():
    # no volume exclusion: every cell rests with p(field), whatever its channel before
    rng = np.random.default_rng(6)
    counts = rng.poisson(1.0, (100, 60, 5))
    level = np.repeat(np.arange(5), 20)[:, None] * np.ones((1, 60)) / 4
    probability = {"max": 0.9, "hill": [{"name": "field", "field": "oxygen", "K": 0.3, "n": -2}]}
    model = _rest_model(counts, {"probability": probability}, fields={"oxygen": level})
    model.step()
    after = model.lgca.nodes[model.lgca.nonborder]
    resting, cells = after[..., 4:].sum(-1), after.sum(-1)
    for value in np.unique(level):
        at = level == value
        n = cells[at].sum()
        p = 0.9 * 0.09 / (0.09 + value ** 2)
        assert abs(resting[at].sum() / n - p) < 4 * np.sqrt(p * (1 - p) / n), value


# ---------------------------------------------------------------------------------------- go-or-grow with traits

TRAIT_DIMS = (60, 60)
REST = {True: 6, False: 1}
CAPACITY = 12


def _initial(ve, seed=4):
    """Random states over the whole density range: node i holds about i % 13 cells."""
    rng = np.random.default_rng(seed)
    channels = 6 + REST[ve]
    level = (np.arange(np.prod(TRAIT_DIMS)) % 13).reshape(TRAIT_DIMS) / 12
    if ve:
        nodes = rng.random(TRAIT_DIMS + (channels,)) < level[..., None]
    else:
        nodes = rng.poisson(1.5 * level[..., None], TRAIT_DIMS + (channels,))
    kappa = rng.uniform(-4, 6, int(nodes.sum()))  # one value per cell, in label order
    return nodes, kappa


def _with_traits(nodes, kappa, operators, traits=None, seed=1):
    ve = nodes.dtype == bool
    return build_model(ModelSpec(
        space=SpaceSpec(geometry="hex", dims=TRAIT_DIMS),
        state=StateSpec(nodes=nodes, restchannels=REST[ve], volume_exclusion=ve, identity_based=True,
                        traits=traits or {}, **({} if ve else {"capacity": CAPACITY})),
        time=TimeSpec(steps=1, seed=seed),
        dynamics=InteractionPipelineSpec(operators=operators, propagation=False),
    ))


def _trait_pipeline(r_b, r_d, when_full="legacy"):
    return [{"name": "go_or_rest", "parameters": {"kappa": "kappa", "theta": 0.5, "when_full": when_full}},
            {"name": "go_or_grow.growth", "parameters": {"r_b": r_b, "r_d": r_d, "when_full": when_full}},
            {"name": "random_walk", "parameters": {"channels": "velocity"}}]


def _summary(lgca):
    """Moving cells, resting cells and the summed kappa of resting cells per node."""
    inner = lgca.nodes[lgca.nonborder]
    kappa = np.asarray(lgca.props["kappa"], dtype=float)
    velocity = lgca.velocitychannels
    if inner.dtype == object:
        counts = lgca._channel_counts(inner)
        rest_kappa = np.array([kappa[[label for channel in node[velocity:] for label in channel]].sum()
                               for node in inner.reshape(-1, lgca.K).tolist()]).reshape(TRAIT_DIMS)
    else:
        counts = inner > 0
        rest_kappa = np.where(counts[..., velocity:], kappa[inner[..., velocity:].astype(int)], 0).sum(-1)
    return counts[..., :velocity].sum(-1), counts[..., velocity:].sum(-1), rest_kappa


def _assert_same_by_density(density, expected, measured):
    for a, b in zip(expected, measured):
        for level in np.unique(density):
            at_level = density == level
            if at_level.sum() < 50:
                continue
            error = np.sqrt((a[at_level].var() + b[at_level].var()) / at_level.sum())
            assert abs(a[at_level].mean() - b[at_level].mean()) < 4 * error + 1e-9, level


@pytest.mark.parametrize("ve", [True, False])
def test_one_step_with_a_kappa_per_cell_matches_the_legacy_rule(ve):
    # without death, the legacy order (death first) and the classical order agree
    nodes, kappa = _initial(ve)
    legacy = _with_traits(nodes, kappa, [{
        "name": "legacy.ib.go_or_grow" if ve else "legacy.nove_ib.go_or_grow",
        "parameters": {"r_b": 0.3, "r_d": 0.0, "kappa": kappa.tolist(), "theta": 0.5,
                       "kappa_std": 0.0, "theta_std": 0.0}}])
    new = _with_traits(nodes, kappa, _trait_pipeline(0.3, 0.0), traits={"kappa": kappa})
    legacy.step()
    new.step()
    density = nodes.sum(-1)
    _assert_same_by_density(density, _summary(legacy.lgca), _summary(new.lgca))


def _cells(lgca):
    """Label, channel and node density of every cell."""
    inner = lgca.nodes[lgca.nonborder].reshape(-1, lgca.K)
    density = lgca._channel_counts(inner).sum(-1)
    labels, channels, nodes = [], [], []
    for node, channels_of_node in enumerate(inner.tolist()):
        for channel, content in enumerate(channels_of_node):
            for label in (content if isinstance(content, list) else [content] if content else []):
                labels.append(label), channels.append(channel), nodes.append(node)
    order = np.argsort(labels)
    return (np.asarray(labels)[order], np.asarray(channels)[order],
            density[np.asarray(nodes)[order]])


@pytest.mark.parametrize("ve", [True, False])
def test_every_cell_rests_with_its_own_probability(ve):
    # where no channel is full, a cell rests after the switch with probability
    # (1 + tanh(kappa (rho - theta))) / 2 for its own kappa, whether it rested before or not
    nodes, kappa = _initial(ve)
    model = _with_traits(nodes, kappa, [_trait_pipeline(0.0, 0.0)[0]], traits={"kappa": kappa})
    lgca = model.lgca
    labels, _, density = _cells(lgca)
    capacity = lgca.K if ve else CAPACITY
    model.step()
    after_labels, channel, _ = _cells(lgca)
    np.testing.assert_array_equal(after_labels, labels)
    resting = channel >= lgca.velocitychannels
    cell_kappa = np.asarray(lgca.props["kappa"])[labels]
    p = 0.5 * (1 + np.tanh(cell_kappa * (density / capacity - 0.5)))  # the documented switch
    sparse = density <= 3 if ve else density >= 0  # with VE: at most 3 cells, no channel set is full
    for low, high in ((-4, -1), (-1, 2), (2, 6)):
        cells = sparse & (cell_kappa >= low) & (cell_kappa < high)
        expected = p[cells].mean()
        error = np.sqrt((p[cells] * (1 - p[cells])).sum()) / cells.sum()
        assert abs(resting[cells].mean() - expected) < 4 * error, (low, high)


@pytest.mark.parametrize("ve", [True, False])
def test_daughters_inherit_and_mutate_traits_and_can_found_families(ve):
    nodes, _ = _initial(ve)
    model = _with_traits(nodes, None, [
        {"name": "go_or_rest", "parameters": {"kappa": "kappa", "theta": 0.5}},
        {"name": "go_or_grow.growth", "parameters": {"r_b": 0.5, "r_d": 0.0, "mutation": {"kappa": 0.1},
                                                     "new_family": True}},
    ], traits={"kappa": 2.0, "theta": 0.5})
    assert type(model.lgca.maxlabel) is int  # a NumPy integer + 1 is a float with NumPy 1.x
    first_new = model.lgca.maxlabel + 1
    model.step()
    lgca = model.lgca
    born = lgca.maxlabel + 1 - first_new
    assert born > 200
    kappa, theta = np.asarray(lgca.props["kappa"]), np.asarray(lgca.props["theta"])
    family = np.asarray(lgca.props["family"])
    assert len(kappa) == len(theta) == len(family) == lgca.maxlabel + 1
    np.testing.assert_array_equal(theta[first_new:], 0.5)  # inherited unchanged
    change = kappa[first_new:] - 2.0  # mutated: normal with standard deviation 0.1
    assert abs(change.mean()) < 4 * 0.1 / np.sqrt(born)
    assert abs(change.std() - 0.1) < 4 * 0.1 / np.sqrt(2 * born)
    assert len(set(family[first_new:])) == born  # every daughter founded a family
    ancestors = np.asarray(lgca.family_props["ancestor"])[family[first_new:]]
    assert np.all(ancestors == 1)  # all initial cells belong to family 1
    assert lgca.num_families_alive() == born + 1


# --------------------------------------------------------------------------------- switches that respond to cues

DIMS = (60, 60)
DENSITY_CUE = {"max": 0.8, "cues": [{"name": "density", "kappa": 4.0, "theta": 0.5}]}


def _classical(ve, operators, nodes, fields=None, seed=1):
    return build_model(ModelSpec(
        space=SpaceSpec(geometry="square", dims=DIMS),
        state=StateSpec(nodes=nodes, restchannels=1, n_species=nodes.shape[-2], volume_exclusion=ve,
                        capacity=None if ve else 10, fields=fields or {}),
        time=TimeSpec(steps=1, seed=seed),
        dynamics=InteractionPipelineSpec(operators=operators, propagation=False)))


def _assert_by_level(level, trials, successes, p):
    """Successes out of trials at every level, against the probability p(level)."""
    compared = 0
    for value in np.unique(level):
        at = level == value
        n = trials[at].sum()
        if n < 200:
            continue
        expected = p(value)
        assert abs(successes[at].sum() / n - expected) < 4 * np.sqrt(expected * (1 - expected) / n) + 1e-9, value
        compared += 1
    assert compared >= 3


@pytest.mark.parametrize("ve", [True, False])
def test_species_switch_responds_to_the_density(ve):
    # species 0 switches to species 1, which has no cells: every switch finds a free channel
    rng = np.random.default_rng(0)
    nodes = np.zeros(DIMS + (2, 5), dtype=bool if ve else np.int64)
    nodes[..., 0, :] = rng.random(DIMS + (5,)) < 0.5 if ve else rng.poisson(1.2, DIMS + (5,))
    model = _classical(ve, [{"name": "phenotype_switch", "parameters": {"rates": [[0, DENSITY_CUE], [0, 0]]}}],
                       nodes)
    capacity = 5 if ve else 10  # the capacity of the lattice state: K with volume exclusion, for any species
    cells = nodes[..., 0, :].sum(-1)
    model.step()
    switched = model.lgca.nodes[model.lgca.nonborder][..., 1, :].sum(-1)
    _assert_by_level(cells, cells, switched, lambda n: 0.8 * tanh_switch(n / capacity, 4.0, 0.5))


def test_species_switch_responds_to_a_field_of_the_species_it_senses():
    rng = np.random.default_rng(1)
    signal = np.add.outer(np.arange(DIMS[0]), np.zeros(DIMS[1])) / DIMS[0]
    nodes = np.zeros(DIMS + (2, 5), dtype=np.int64)
    nodes[..., 0, :] = rng.poisson(0.5, DIMS + (5,))
    rates = [[0, {"cues": [{"name": "field", "field": "signal", "kappa": 3.0, "theta": 0.5}]}], [0, 0]]
    model = _classical(False, [{"name": "phenotype_switch", "parameters": {"rates": rates}}], nodes,
                       fields={"signal": signal})
    cells = nodes[..., 0, :].sum(-1)
    model.step()
    switched = model.lgca.nodes[model.lgca.nonborder][..., 1, :].sum(-1)
    column = np.round(signal * 10).astype(int)  # levels of the field
    _assert_by_level(column, cells, switched, lambda level: tanh_switch(level / 10, 3.0, 0.5))


@pytest.mark.parametrize("ve", [True, False])
def test_cells_switch_a_trait_with_their_own_sensitivity_and_state(ve):
    # non-aligning cells (0) start to align with a density switch whose steepness is a trait of every
    # cell; aligning cells (2) are left alone by that event
    rng = np.random.default_rng(3)
    switch = {"when": {"alignment": 0}, "traits": {"alignment": {"value": 2.0, "operation": "set"}},
              "probability": {"cues": [{"name": "density", "kappa": "kappa", "theta": 0.3}]}}
    model = build_model(ModelSpec(
        space=SpaceSpec(geometry="square", dims=DIMS),
        state=StateSpec(density=2.5 if ve else 1.5, restchannels=1, identity_based=True, volume_exclusion=ve,
                        capacity=None if ve else 8, traits={"alignment": 0.0, "kappa": 0.0}),
        time=TimeSpec(steps=1, seed=4),
        dynamics=InteractionPipelineSpec(operators=[{"name": "trait_switch", "parameters": {"switch": switch}}],
                                         propagation=False)))
    lgca = model.lgca
    state = LatticeState(lgca)
    cells = state.cells
    kappa = rng.choice([-4.0, 4.0], len(cells))
    alignment = rng.choice([0.0, 2.0], len(cells))
    lgca.props["kappa"][cells.label] = kappa
    lgca.props["alignment"][cells.label] = alignment
    rho = (state.density / state.capacity).reshape(-1)[cells.index]
    model.step()
    after = np.asarray(lgca.props["alignment"])[cells.label]
    assert np.all(after[alignment == 2.0] == 2.0)
    for sign in (-4.0, 4.0):
        chosen = (alignment == 0) & (kappa == sign)
        _assert_by_level(rho[chosen], np.ones(chosen.sum()), after[chosen] == 2.0,
                         lambda level, sign=sign: tanh_switch(level, sign, 0.3))


def _weight(rate, beta, cue):
    return rate * np.exp(beta * cue)


@pytest.mark.parametrize("ve", [True, False])
def test_boltzmann_rows_choose_between_several_switches(ve):
    # species 0 turns into 1 (more in crowded nodes) or into 2 (less in crowded nodes); both are empty,
    # so every switch finds a free channel
    rng = np.random.default_rng(6)
    nodes = np.zeros(DIMS + (3, 5), dtype=bool if ve else np.int64)
    nodes[..., 0, :] = rng.random(DIMS + (5,)) < rng.random(DIMS + (1,)) if ve else rng.poisson(1.5, DIMS + (5,))
    to_1 = {"rate": 0.3, "cues": [{"name": "density", "beta": 6.0}]}
    to_2 = {"rate": 1.5, "cues": [{"name": "density", "beta": -4.0}]}
    model = _classical(ve, [{"name": "phenotype_switch", "parameters": {"rates": [[0, to_1, to_2], [0, 0, 0],
                                                                                  [0, 0, 0]]}}], nodes)
    capacity = 5 if ve else 10
    cells = nodes[..., 0, :].sum(-1)
    model.step()
    after = model.lgca.nodes[model.lgca.nonborder]

    def probability(n, own, other):
        rho = n / capacity
        return _weight(*own, rho) / (1 + _weight(0.3, 6.0, rho) + _weight(1.5, -4.0, rho))

    _assert_by_level(cells, cells, after[..., 1, :].sum(-1), lambda n: probability(n, (0.3, 6.0), None))
    _assert_by_level(cells, cells, after[..., 2, :].sum(-1), lambda n: probability(n, (1.5, -4.0), None))


def _hill(c, K, n):
    c, K = np.asarray(c, dtype=float), np.asarray(K, dtype=float)
    return K ** -n / (K ** -n + c ** -n) if n < 0 else c ** n / (K ** n + c ** n)


def _field_state(values, **fields):
    nodes = np.zeros(DIMS + (2, 5), dtype=np.int64)
    model = _classical(False, [{"name": "random_walk"}], nodes, fields={"u": values, **fields})
    return LatticeState(model.lgca, capacity=10)


@pytest.mark.parametrize("n", [1, 2, 0.5, -1, -3])
def test_the_hill_form_is_half_its_maximum_at_K_and_saturates(n):
    values = np.zeros(DIMS)
    values[:, :30] = np.linspace(0, 1e4, 60)[:, None]
    values[:, 30] = 0.3  # c = K
    state = _field_state(values)
    p = parse_probability({"max": 0.6, "hill": [{"name": "field", "field": "u", "K": 0.3, "n": n}]})
    probability = p.nodes(state)
    np.testing.assert_allclose(probability, 0.6 * _hill(values, 0.3, n), rtol=1e-12, atol=1e-300)
    np.testing.assert_allclose(probability[:, 30], 0.3, rtol=1e-12)
    assert probability[0, 0] == (0.0 if n > 0 else 0.6)  # c = 0
    assert probability[-1, 0] == pytest.approx(0.6 if n > 0 else 0.0, abs=1e-4 if abs(n) >= 1 else 5e-3)
    with np.errstate(divide="ignore"):
        np.testing.assert_allclose(p.log_odds(state), np.clip(np.log(probability / (1 - probability)), -500, 500),
                                   rtol=1e-9)


@pytest.mark.parametrize("n_species", [1, 2])
def test_growth_without_crowding_fills_every_channel(n_species):
    nodes = np.zeros((20, n_species, 3), dtype=bool)
    nodes[..., 0] = True  # a cell of every species at every node
    model = build_model(ModelSpec(
        space=SpaceSpec(geometry="lin", dims=20),
        state=StateSpec(nodes=nodes if n_species > 1 else nodes[:, 0], restchannels=1, n_species=n_species),
        time=TimeSpec(steps=8, seed=1), dynamics=InteractionPipelineSpec(propagation=False, operators=[
            {"name": "birth_death", "parameters": {"birth_rate": 1.0, "crowding": False}}])))
    model.run(showprogress=False)
    assert model.lgca.nodes[model.lgca.nonborder].all()


@pytest.mark.parametrize("state, channels", [
    ({}, [0, 6, 7]), ({"n_species": 2}, [0, 1, 6]), ({"volume_exclusion": False}, [0, 6, 7])], ids=str)
def test_a_lone_cell_rests_with_the_given_probability_in_any_channel_set(state, channels):
    nodes = np.zeros((60, 60, 8), dtype=int)
    nodes[..., 0] = 1
    if "n_species" in state:
        nodes = np.stack([nodes, 0 * nodes], axis=-2)
    model = build_model(ModelSpec(
        space=SpaceSpec(geometry="hex", dims=(60, 60)), state=StateSpec(nodes=nodes, restchannels=2, **state),
        time=TimeSpec(steps=1, seed=1), dynamics=InteractionPipelineSpec(propagation=False, operators=[
            {"name": "resting", "parameters": {"probability": 0.3, "channels": channels}}])))
    model.step()
    counts = LatticeState(model.lgca).counts.sum(-2)
    assert counts[..., 6:].sum() / 3600 == pytest.approx(0.3, abs=4 * np.sqrt(0.3 * 0.7 / 3600))
