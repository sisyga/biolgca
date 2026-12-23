"""One step of the built-in interactions against their transition probabilities, written out or enumerated."""

import itertools

import numpy as np
import pytest
from scipy.special import softmax

from lgca import get_lgca, reorientation_term
from lgca.model import (
    ModelSpec,
    SpaceSpec,
    StateSpec,
    TimeSpec,
    build_model,
)
from lgca.pipeline import (
    InteractionPipelineSpec,
    ReorientationSpec,
    ReorientationTermSpec,
)
from tests.legacy import legacy_lgca

# ---------------------------------------------------------------------------------- the interactions of get_lgca

E_X = np.array([1.0, 0.0])
SQUARE_C = np.array([[1, 0], [0, 1], [-1, 0], [0, -1]], dtype=float)  # channel velocities, independent of lgca.c


def _boltzmann(scores):
    weights = np.exp(np.asarray(scores, dtype=float))
    return weights / weights.sum()


def _legacy_states(geometry, nodes, interaction, repeats, ve=True, **params):
    lgca = legacy_lgca(geometry=geometry, nodes=nodes, ve=ve, interaction=interaction, seed=0, **params)
    start = lgca.nodes.copy()
    states = []
    for _ in range(repeats):
        lgca.nodes = start.copy()
        lgca.update_dynamic_fields()
        lgca.interaction(lgca)
        states.append(np.asarray(lgca.nodes[lgca.nonborder]))
    return np.stack(states)


def _model_spec_states(geometry, nodes, operator, repeats, ve=True, velocitychannels=4, fields=None,
                       capacity=None):
    compiled = build_model(ModelSpec(
        space=SpaceSpec(geometry=geometry, dims=nodes.shape[:-1], boundary="periodic"),
        state=StateSpec(nodes=nodes, restchannels=nodes.shape[-1] - velocitychannels,
                        volume_exclusion=ve, fields=fields or {}, capacity=capacity),
        time=TimeSpec(steps=1, seed=0),
        dynamics=InteractionPipelineSpec(operators=[operator], propagation=False),
    ))
    lgca = compiled.lgca
    start = lgca.nodes.copy()
    states = []
    for _ in range(repeats):
        lgca.nodes = start.copy()
        lgca.update_dynamic_fields()
        compiled.step()
        states.append(np.asarray(lgca.nodes[lgca.nonborder]))
    return np.stack(states)


def _states(entry, geometry, nodes, repeats, *, legacy, plugin, composed=None, ve=True, velocitychannels=4,
            fields=None, capacity=None):
    if entry == "legacy":
        interaction, params = legacy
        return _legacy_states(geometry, nodes, interaction, repeats, ve=ve, **params)
    operator = plugin if entry == "plugin" else composed
    return _model_spec_states(geometry, nodes, operator, repeats, ve=ve, velocitychannels=velocitychannels,
                              fields=fields, capacity=capacity)


def _assert_channel_frequencies(occupancy, expected, particles_per_node=1):
    """Compare the fraction of particles found in each channel with the expected probabilities."""
    samples = occupancy.reshape(-1, occupancy.shape[-1]).astype(float)
    trials = samples.shape[0] * particles_per_node
    observed = samples.sum(axis=0) / trials
    tolerance = 4 * np.sqrt(expected * (1 - expected) / trials) + 1e-12
    assert np.all(np.abs(observed - expected) <= tolerance), (observed, expected, tolerance)


def _uniform_right_movers(dims=(10, 10), restchannels=0):
    nodes = np.zeros(dims + (4 + restchannels,), dtype=bool)
    nodes[..., 0] = True
    return nodes


REORIENTATION_ENTRIES = ["legacy", "plugin", "composed"]


@pytest.mark.parametrize("entry", REORIENTATION_ENTRIES)
def test_polar_alignment_follows_the_boltzmann_weight_of_the_neighbour_flux(entry):
    beta = 0.3
    states = _states(entry, "square", _uniform_right_movers(), 30,
                     legacy=("alignment", dict(beta=beta)),
                     plugin={"name": "classical.alignment", "parameters": {"beta": beta}},
                     composed=ReorientationSpec(terms=[ReorientationTermSpec("polar_alignment", beta=beta)]))

    # Four neighbours, each moving along +x: neighbour flux G = (4, 0).
    _assert_channel_frequencies(states, _boltzmann(beta * SQUARE_C @ (4 * E_X)))


@pytest.mark.parametrize("entry", REORIENTATION_ENTRIES)
def test_persistent_walk_follows_the_boltzmann_weight_of_the_own_flux(entry):
    beta = 1.0
    states = _states(entry, "square", _uniform_right_movers(), 30,
                     legacy=("persistent_motion", dict(beta=beta)),
                     plugin={"name": "classical.persistent_walk", "parameters": {"beta": beta}},
                     composed=ReorientationSpec(terms=[ReorientationTermSpec("persistent_walk", beta=beta)]))

    _assert_channel_frequencies(states, _boltzmann(beta * SQUARE_C @ E_X))


@pytest.mark.parametrize("entry", REORIENTATION_ENTRIES)
def test_nematic_alignment_favours_the_neighbour_axis_in_both_directions(entry):
    beta = 0.3
    states = _states(entry, "square", _uniform_right_movers(), 30,
                     legacy=("nematic", dict(beta=beta)),
                     plugin={"name": "classical.nematic", "parameters": {"beta": beta}},
                     composed=ReorientationSpec(terms=[ReorientationTermSpec("nematic_alignment", beta=beta)]))

    # Score 4 (c_k . e_x)^2 up to a constant: channels along x are favoured, both directions equally.
    _assert_channel_frequencies(states, _boltzmann(beta * 4 * (SQUARE_C @ E_X) ** 2))


@pytest.mark.parametrize("entry", REORIENTATION_ENTRIES)
def test_chemotaxis_follows_the_boltzmann_weight_of_the_signal_gradient(entry):
    beta = 1.0
    nodes = _uniform_right_movers()
    padded_gradient = np.zeros((12, 12, 2))
    padded_gradient[..., 0] = 1.0
    signal = np.repeat(np.arange(10, dtype=float)[:, None], 10, axis=1)  # slope 1 along x
    states = _states(entry, "square", nodes, 30,
                     legacy=("chemotaxis", dict(beta=beta, gradient=padded_gradient)),
                     plugin={"name": "classical.chemotaxis",
                             "parameters": {"beta": beta, "gradient": padded_gradient[1:-1, 1:-1]}},
                     composed=ReorientationSpec(terms=[ReorientationTermSpec("chemotaxis", beta=beta,
                                                                             parameters={"field": "signal"})]),
                     fields={"signal": signal})

    # the slope is 1 away from the edges in x, where the periodic lattice joins x = 9 to x = 0
    _assert_channel_frequencies(states[:, 1:-1], _boltzmann(beta * SQUARE_C @ E_X))


@pytest.mark.parametrize("entry", REORIENTATION_ENTRIES)
def test_aggregation_follows_the_boltzmann_weight_of_the_density_gradient(entry):
    beta = 1.0
    nodes = np.zeros((12, 6, 4), dtype=bool)
    nodes[1::3, :, 1] = True  # sampled column: one particle per node
    nodes[2::3, :, :2] = True  # its right neighbour holds two particles, its left neighbour none
    states = _states(entry, "square", nodes, 60,
                     legacy=("aggregation", dict(beta=beta)),
                     plugin={"name": "classical.aggregation", "parameters": {"beta": beta}},
                     composed=ReorientationSpec(terms=[ReorientationTermSpec("aggregation", beta=beta)]))

    # Density gradient: (n(x + 1) - n(x - 1)) / 2 = (2 - 0) / 2 along x.
    _assert_channel_frequencies(states[:, 1::3], _boltzmann(beta * SQUARE_C @ E_X))


@pytest.mark.parametrize("entry", REORIENTATION_ENTRIES)
def test_random_walk_places_a_particle_uniformly_in_all_channels(entry):
    states = _states(entry, "square", _uniform_right_movers(restchannels=1), 30,
                     legacy=("random_walk", {}),
                     plugin={"name": "classical.random_walk"},
                     composed=ReorientationSpec(terms=[ReorientationTermSpec("random_walk")]))

    _assert_channel_frequencies(states, np.full(5, 1 / 5))


@pytest.mark.parametrize("entry", ["legacy", "plugin"])
def test_birth_fills_empty_channels_in_proportion_to_local_density(entry):
    r_b = 0.5
    nodes = np.zeros((10, 10, 5), dtype=bool)
    nodes[::2, :, 0] = True  # occupied columns with one particle; the other columns stay empty
    states = _states(entry, "square", nodes, 30, legacy=("birth", dict(r_b=r_b)),
                     plugin={"name": "classical.birth", "parameters": {"r_b": r_b}})

    assert not states[:, 1::2].any(), "empty nodes must not give birth"
    births = states[:, ::2].sum(axis=-1) - 1
    # Each of the four empty channels is filled with probability r_b * n / K = r_b / 5.
    trials = 4 * births.size
    p = r_b / 5
    assert abs(births.sum() - trials * p) < 4 * np.sqrt(trials * p * (1 - p))


@pytest.mark.parametrize("entry", ["legacy", "plugin"])
@pytest.mark.parametrize("theta,r_d,expected_moving,expected_resting", [
    (0.0, 0.0, 0, 2),  # density above threshold: both cells switch to rest
    (1.0, 0.0, 2, 0),  # density below threshold: both cells keep moving
    (0.0, 1.0, 0, 0),  # certain death removes resting cells
    (1.0, 1.0, 0, 0),  # and moving cells
])
def test_go_or_grow_switches_by_density_threshold_and_removes_dead_cells(entry, theta, r_d, expected_moving,
                                                                         expected_resting):
    nodes = np.zeros((6, 6, 6), dtype=bool)
    nodes[..., :2] = True  # two moving cells, two free rest channels
    params = dict(r_b=0.0, r_d=r_d, kappa=50.0, theta=theta)
    states = _states(entry, "square", nodes, 3, legacy=("go_or_grow", params),
                     plugin={"name": "classical.go_or_grow", "parameters": params})

    assert np.all(states[..., :4].sum(axis=-1) == expected_moving)
    assert np.all(states[..., 4:].sum(axis=-1) == expected_resting)


@pytest.mark.parametrize("entry", ["legacy", "plugin"])
def test_nove_density_dependent_alignment_follows_the_neighbour_flux(entry):
    beta = 0.1
    nodes = np.zeros((10, 10, 4), dtype=np.uint)
    nodes[..., 0] = 3
    states = _states(entry, "square", nodes, 30, ve=False,
                     legacy=("dd_alignment", dict(beta=beta, restchannels=0)),
                     plugin={"name": "nove.dd_alignment", "parameters": {"beta": beta}})

    # Neighbour flux G = 4 nodes x 3 particles along +x = (12, 0).
    _assert_channel_frequencies(states, _boltzmann(beta * SQUARE_C @ (12 * E_X)), particles_per_node=3)


@pytest.mark.parametrize("entry", ["legacy", "plugin"])
def test_nove_random_walk_spreads_particles_over_all_channels(entry):
    nodes = np.zeros((10, 10, 5), dtype=np.uint)
    nodes[..., 0] = 5
    states = _states(entry, "square", nodes, 30, ve=False, legacy=("random_walk", dict(restchannels=1)),
                     plugin={"name": "nove.random_walk"})

    _assert_channel_frequencies(states, np.full(5, 1 / 5), particles_per_node=5)


@pytest.mark.parametrize("entry", ["legacy", "plugin"])
@pytest.mark.parametrize("cells,capacity", [(8, 8), (4, 8)])
def test_nove_go_or_grow_birth_is_logistic_in_node_density(entry, cells, capacity):
    r_b = 0.6
    nodes = np.zeros((10, 10, 5), dtype=np.uint)
    nodes[..., 4] = cells  # all cells resting; the steep switch keeps them resting
    params = dict(r_b=r_b, r_d=0.0, kappa=50.0, theta=0.0)
    states = _states(entry, "square", nodes, 20, ve=False, capacity=capacity,
                     legacy=("go_or_grow", dict(params, restchannels=1, capacity=capacity)),
                     plugin={"name": "nove.go_or_grow", "parameters": params})

    births = states.sum(axis=-1) - cells
    trials = cells * births.size
    p = r_b * (1 - cells / capacity)
    assert abs(births.sum() - trials * p) <= 4 * np.sqrt(trials * p * (1 - p))


# -------------------------------- chemotaxis along the default gradient, and a new parameter for a running model

FAMILIES = {"classical": {}, "nove": {"ve": False}, "ib": {"ib": True}, "nove_ib": {"ib": True, "ve": False},
            "species": {"n_species": 2}, "nove species": {"ve": False, "n_species": 2}}


def _named(name, family="classical", geometry="lin", dims=30, density=1.0, restchannels=None, seed=1, **parameters):
    if restchannels is None:
        restchannels = 1 if family == "nove_ib" else 2
    return get_lgca(geometry=geometry, dims=dims, density=density, restchannels=restchannels, seed=seed,
                    interaction=name, **FAMILIES[family], **parameters)


@pytest.mark.parametrize("change", ["set_interaction", "interaction_params", "back to the default"])
def test_a_model_with_a_new_birth_rate_grows_like_a_new_model(change):
    nodes = _named("random_walk", "ib", dims=200).nodes[1:-1]
    rate = {} if change == "back to the default" else {"r_b": 0.9}
    new = get_lgca(geometry="lin", ib=True, nodes=nodes, interaction="birthdeath", r_d=0.6, **rate, seed=5)
    used = get_lgca(geometry="lin", ib=True, nodes=nodes, interaction="birthdeath", r_b=0.1, seed=5)
    used.set_interaction(interaction="birthdeath", **rate, **({} if change == "interaction_params" else {"r_d": 0.6}))
    if change == "interaction_params":
        used.interaction_params["r_d"] = 0.6
    for lgca in (new, used):
        lgca.timeevo(5, showprogress=False)
    np.testing.assert_array_equal(new.nodes, used.nodes)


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


# ------------------------------------------------------------- cues without volume exclusion and with identities

LATTICES = [("lin", (20,)), ("square", (8, 8)), ("hex", (8, 8)), ("cubic", (4, 4, 4)), ("moore", (3, 3, 3))]
TERMS = [ReorientationTermSpec("polar_alignment", beta=0.5), ReorientationTermSpec("resting_bias", beta=0.3)]


def _aligning(geometry, dims, operators, *, nodes=None, density=3, restchannels=0, ve=False, ib=False,
           n_species=1, seed=3, propagation=True):
    extra = {} if ve else {"capacity": 8}
    state = StateSpec(nodes=nodes, density=None if nodes is not None else density, restchannels=restchannels, volume_exclusion=ve,
                      identity_based=ib, n_species=n_species, **extra)
    return build_model(ModelSpec(space=SpaceSpec(geometry=geometry, dims=dims), state=state,
                                 time=TimeSpec(steps=1, seed=seed),
                                 dynamics=InteractionPipelineSpec(operators=operators, propagation=propagation)))


def _run(model, steps):
    for _ in range(steps):
        model.step()
    return model.lgca.nodes


ALIGNMENT_GEOMETRIES = [("lin", (400,)), ("square", (20, 20)), ("hex", (20, 20)), ("cubic", (8, 8, 8)),
                        ("moore", (6, 6, 6))]


@pytest.mark.parametrize("geometry,dims", ALIGNMENT_GEOMETRIES)
def test_polar_alignment_steers_cells_along_the_flux_of_their_neighbours(geometry, dims):
    # n cells in channel 0 at every node of a periodic lattice: each of the b neighbours
    # carries the flux n c_0, so a cell picks channel k with P(k) ∝ exp(beta b n c_k · c_0).
    # On hex the rows alternate their neighbours, so both row parities are checked.
    n, beta = 10, 0.06
    channels = _aligning(geometry, dims, [], restchannels=0).lgca.K
    nodes = np.zeros(dims + (channels,), dtype=int)
    nodes[..., 0] = n
    model = _aligning(geometry, dims, [ReorientationSpec(terms=[ReorientationTermSpec("polar_alignment",
                                                                                    beta=beta)])],
                   nodes=nodes, propagation=False)
    lgca = model.lgca
    expected = softmax(beta * channels * n * (lgca.c.T @ lgca.c[:, 0]))
    counts = _run(model, 1)[lgca.nonborder]
    np.testing.assert_array_equal(counts.sum(-1), n)
    rows = np.indices(dims)[1] % 2 if len(dims) > 1 else np.zeros(dims, dtype=int)
    for parity in np.unique(rows):
        cells = counts[rows == parity].sum(0)
        total = cells.sum()
        tolerance = 4 * np.sqrt(expected * (1 - expected) / total) + 1 / total
        np.testing.assert_array_less(np.abs(cells / total - expected), tolerance, err_msg=f"rows {parity}")


def _labels_per_node(lgca):
    inner = lgca.nodes[lgca.nonborder].reshape(-1, lgca.K)
    if inner.dtype == object:
        return [sorted(label for channel in node for label in channel) for node in inner]
    return [sorted(node[node > 0].tolist()) for node in inner]


@pytest.mark.parametrize("ve", [True, False])
@pytest.mark.parametrize("geometry,dims", LATTICES)
def test_identity_models_move_like_classical_ones_and_keep_their_cells(geometry, dims, ve):
    rng = np.random.default_rng(0)
    channels = _aligning(geometry, dims, [], ve=ve, restchannels=1).lgca.K
    if ve:
        classical_nodes = rng.random(dims + (channels,)) < (0.1 if geometry == "moore" else 0.4)
        identity_nodes = classical_nodes.astype(np.uint64)
        identity_nodes[classical_nodes] = np.arange(1, classical_nodes.sum() + 1)
    else:
        classical_nodes = identity_nodes = rng.poisson(0.5, dims + (channels,))
    operators = [ReorientationSpec(terms=TERMS)]
    classical = _aligning(geometry, dims, operators, nodes=classical_nodes, restchannels=1, ve=ve,
                       propagation=False, seed=7)
    identity = _aligning(geometry, dims, operators, nodes=identity_nodes, restchannels=1, ve=ve, ib=True,
                      propagation=False, seed=7)
    before = _labels_per_node(identity.lgca)
    classical.step()
    identity.step()  # the same random numbers for the cell numbers, then the labels
    lgca = identity.lgca
    counts = lgca._channel_counts(lgca.nodes[lgca.nonborder]).astype(int)
    np.testing.assert_array_equal(counts, classical.lgca.nodes[classical.lgca.nonborder].astype(int))
    assert _labels_per_node(lgca) == before


# --------------------------------------------------------------------------- cues scaled by a trait of the cells

STRENGTHS = np.array([0.0, 1.0, 2.0, 4.0])
DIRECTION = np.array([1.0, 0.3])


@pytest.fixture(autouse=True)
def drift():  # removed after every test by the fixture in conftest.py
    @reorientation_term(coupling="flux")
    def drift(state, direction=(1.0, 0.0)):
        """Cells move in a fixed direction."""
        return np.asarray(direction, dtype=float)

    return drift


def _drifting(nodes, strength, terms, ve=True, sweeps=None, seed=5, geometry="hex"):
    dims = nodes.shape[:-1]
    parameters = {} if sweeps is None else {"sweeps": sweeps}
    return build_model(ModelSpec(
        space=SpaceSpec(geometry=geometry, dims=dims),
        state=StateSpec(nodes=nodes, restchannels=1, volume_exclusion=ve, identity_based=True,
                        traits={"strength": strength}, **({} if ve else {"capacity": 8})),
        time=TimeSpec(steps=1, seed=seed),
        dynamics=InteractionPipelineSpec(operators=[ReorientationSpec(terms=terms, parameters=parameters)],
                                         propagation=False)))


def _channel_weights(model):
    angles = np.arange(6) * np.pi / 3
    return np.append(np.cos(angles) * DIRECTION[0] + np.sin(angles) * DIRECTION[1], 0.0)


def _exact(weights, strengths, K=7):
    """Mean channel weight and resting probability of every cell, by enumerating all arrangements."""
    maps = np.array(list(itertools.permutations(range(K), len(strengths))))
    p = np.exp((strengths * weights[maps]).sum(1))
    p /= p.sum()
    return (p[:, None] * weights[maps]).sum(0), (p[:, None] * (maps == K - 1)).sum(0)


def test_cells_with_their_own_strength_follow_the_joint_boltzmann_distribution(drift):
    # 60 x 60 hex nodes, each with 4 cells of strengths 0, 1, 2 and 4 in channels 0 to 3
    dims = (60, 60)
    n_nodes = np.prod(dims)
    nodes = np.zeros(dims + (7,), dtype=np.uint64)
    nodes[..., :4] = np.arange(1, 4 * n_nodes + 1).reshape(dims + (4,))
    model = _drifting(nodes, np.tile(STRENGTHS, n_nodes), [drift(beta=1.0, trait="strength", direction=DIRECTION)])
    weights = _channel_weights(model)
    model.step()
    labels = model.lgca.nodes[model.lgca.nonborder].reshape(n_nodes, 7)
    channel = np.argsort(labels, axis=1)[:, 3:]  # channels of the cells, in label order
    expected_weight, expected_rest = _exact(weights, STRENGTHS)
    measured_weight = weights[channel].mean(0)
    measured_rest = (channel == 6).mean(0)
    np.testing.assert_allclose(measured_weight, expected_weight, atol=4 * weights.std() / np.sqrt(n_nodes))
    np.testing.assert_allclose(measured_rest, expected_rest, atol=4 * np.sqrt(0.25 / n_nodes))
    assert measured_weight[3] > measured_weight[1] + 0.3  # the strongest cell follows the drift most


def test_without_volume_exclusion_every_cell_draws_from_its_own_weights(drift):
    dims = (60, 60)
    n_nodes = np.prod(dims)
    nodes = np.empty(dims + (7,), dtype=object)
    for index in np.ndindex(dims):
        first = 4 * np.ravel_multi_index(index, dims)
        nodes[index] = [list(range(first, first + 4))] + [[] for _ in range(6)]
    model = _drifting(nodes, np.tile(STRENGTHS, n_nodes), [drift(beta=1.0, trait="strength", direction=DIRECTION)],
                   ve=False)
    weights = _channel_weights(model)
    model.step()
    channel = np.empty(4 * n_nodes, dtype=int)
    for node in model.lgca.nodes[model.lgca.nonborder].reshape(n_nodes, 7):
        for k, content in enumerate(node):
            channel[content] = k
    for cell, strength in enumerate(STRENGTHS):
        p = np.exp(strength * weights)
        p /= p.sum()
        observed = np.bincount(channel[cell::4], minlength=7) / n_nodes
        np.testing.assert_allclose(observed, p, atol=4 * np.sqrt(0.25 / n_nodes))


# ------------------------------------------------------------------------------------------------- crowded nodes

VELOCITIES = {"square": 4, "hex": 6, "moore": 26}


def _exact_occupation(weights, cells):
    """Mean occupation of every channel under P(s) ∝ exp(Σ_i s_i w_i) with ``cells`` cells."""
    factors = np.exp(weights - weights.max())

    def ways(factors):  # elementary symmetric polynomials
        sums = np.eye(1, cells + 1)[0]
        for factor in factors:
            sums[1:] += factor * sums[:-1].copy()
        return sums

    others = np.array([ways(np.delete(factors, i))[cells - 1] for i in range(len(factors))])
    return factors * others / ways(factors)[cells]


def _one_cue(geometry, dims, rest, cells, name, beta, trait=None, seed=1, **parameters):
    """A model with ``cells`` cells per node after one step of one cue, and the weights of the channels."""
    K, d = VELOCITIES[geometry] + rest, len(dims)
    nodes = np.zeros(dims + (K,), dtype=np.uint64)
    nodes[..., :cells] = np.arange(1, np.prod(dims) * cells + 1).reshape(dims + (cells,))
    direction = np.eye(d)[0]
    model = build_model(ModelSpec(
        space=SpaceSpec(geometry=geometry, dims=dims),
        state=StateSpec(nodes=nodes if trait else nodes > 0, restchannels=rest, identity_based=trait is not None,
                        fields={"direction": np.broadcast_to(direction, dims + (d,)).copy()},
                        **({"traits": {trait: 1.0}} if trait else {})),
        time=TimeSpec(steps=1, seed=seed),
        dynamics=InteractionPipelineSpec(propagation=False, operators=[ReorientationSpec(parameters=parameters, terms=[
            ReorientationTermSpec(name, beta=beta, trait=trait,
                                  parameters={"field": "direction"} if name == "directed_motion" else {})])])))
    model.step()
    weights = (np.append(direction @ model.lgca.c, np.zeros(rest)) if name == "directed_motion"
               else np.arange(K) >= VELOCITIES[geometry])
    return model.lgca.nodes[model.lgca.nonborder].reshape(-1, K) > 0, beta * weights


def _assert_boltzmann(occupied, weights, cells):
    """The states hold ``cells`` cells and have the exact mean occupations and mean score."""
    np.testing.assert_array_equal(occupied.sum(-1), cells)
    exact = _exact_occupation(weights, cells)
    n = len(occupied)
    # five standard errors, and five counts where the expected number of cells or holes is small
    tolerance = 5 * np.sqrt(exact * (1 - exact) / n) + 5 / n
    assert np.all(np.abs(occupied.mean(0) - exact) < tolerance)
    score = occupied @ weights
    assert abs(score.mean() - exact @ weights) < 4 * score.std() / np.sqrt(n) + 1e-9 + 5 * np.ptp(weights) / n


@pytest.mark.parametrize("geometry, dims, rest, cells, beta", [
    ("moore", (14, 14, 14), 1, 6, 0.7), ("moore", (14, 14, 14), 1, 13, 0.7), ("moore", (14, 14, 14), 1, 21, 3.0),
    ("square", (50, 50), 60, 32, 1.0)])  # more than 32 channels need more than one random number per node
def test_crowded_nodes_with_many_channels_follow_the_boltzmann_distribution(geometry, dims, rest, cells, beta):
    occupied, weights = _one_cue(geometry, dims, rest, cells, "directed_motion", beta)
    _assert_boltzmann(occupied, weights, cells)


@pytest.mark.parametrize("geometry, dims, rest, cells, name, beta", [
    ("square", (90, 90), 1, 4, "directed_motion", 6.0), ("hex", (80, 80), 6, 10, "directed_motion", 6.0),
    ("moore", (13, 13, 13), 1, 15, "directed_motion", 6.0), ("hex", (60, 60), 6, 6, "resting_bias", -8.0)])
def test_cues_scaled_by_a_trait_follow_the_boltzmann_distribution(geometry, dims, rest, cells, name, beta):
    # the trait is 1 for every cell, so the occupations are those of the cue without a trait
    occupied, weights = _one_cue(geometry, dims, rest, cells, name, beta, trait="strength")
    _assert_boltzmann(occupied, weights, cells)
