"""Regressions of December 2026 in the samplers of the reorientation with volume exclusion."""

import tracemalloc

import numpy as np
import pytest

from lgca import pipeline
from lgca.model import ModelSpec, SpaceSpec, StateSpec, TimeSpec, build_model
from lgca.pipeline import InteractionPipelineSpec, ReorientationSpec, ReorientationTermSpec
from lgca.testing import check_interaction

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


def _one_cue(geometry, dims, rest, cells, name, beta, trait=None, seed=1):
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
        dynamics=InteractionPipelineSpec(propagation=False, operators=[ReorientationSpec(terms=[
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


@pytest.mark.parametrize("state, parameters", [
    ({}, {}), ({"n_species": 2}, {}), ({"n_species": 2}, {"species": [1]}), ({"identity_based": True}, {}),
    ({}, {"channels": [0, 2, 3, 5, 6]})], ids=["classical", "two_species", "one_moves", "identity", "channels"])
def test_the_draw_without_enumeration_chooses_the_states_of_the_enumeration(state, parameters, monkeypatch):
    def run():
        model = build_model(ModelSpec(
            space=SpaceSpec(geometry="hex", dims=(12, 12)),
            state=StateSpec(density=3.0, restchannels=2, fields={"signal": np.arange(144.0).reshape(12, 12)}, **state),
            time=TimeSpec(steps=5, seed=4),
            dynamics=InteractionPipelineSpec(operators=[ReorientationSpec(parameters=parameters, terms=[
                ReorientationTermSpec("polar_alignment", beta=0.8), ReorientationTermSpec("resting_bias", beta=0.4),
                ReorientationTermSpec("chemotaxis", beta=0.3, parameters={"field": "signal"})])])))
        for _ in range(5):
            model.step()
        return model.lgca.nodes.copy(), model.lgca.rng.bit_generator.state

    nodes, stream = run()
    monkeypatch.setattr(pipeline, "_MAX_CANDIDATE_BATCH_BYTES", 1)
    nodes_drawn, stream_drawn = run()
    np.testing.assert_array_equal(nodes_drawn, nodes)
    assert stream_drawn == stream


@pytest.mark.parametrize("geometry, dims, rest, cells, beta", [
    ("moore", (14, 14, 14), 1, 6, 0.7), ("moore", (14, 14, 14), 1, 13, 0.7), ("moore", (14, 14, 14), 1, 21, 3.0),
    ("square", (50, 50), 60, 32, 1.0)])  # more than 32 channels need more than one random number per node
def test_crowded_nodes_with_many_channels_follow_the_boltzmann_distribution(geometry, dims, rest, cells, beta):
    occupied, weights = _one_cue(geometry, dims, rest, cells, "directed_motion", beta)
    _assert_boltzmann(occupied, weights, cells)


def test_a_very_strong_cue_fills_the_best_channels():
    weights = np.random.default_rng(0).normal(size=(50, 27)) * 1000
    states = pipeline._draw_occupations(weights, 13, np.random.default_rng(1).random(50), np.random.default_rng(2))
    best = np.argsort(np.argsort(-weights, axis=1), axis=1) < 13
    np.testing.assert_array_equal(states, best)


def test_the_draw_without_enumeration_needs_little_memory():
    weights = np.zeros((20, 20, 20, 1, 27))
    nodes = np.broadcast_to(np.arange(27) < 13, (20, 20, 20, 27)).copy()
    model = build_model(ModelSpec(space=SpaceSpec(geometry="moore", dims=(20, 20, 20)),
                                  state=StateSpec(nodes=nodes, restchannels=1),
                                  dynamics=InteractionPipelineSpec(operators=[ReorientationSpec()])))
    tracemalloc.start()
    try:
        model.pipeline.operators[0]._sample_states(model.lgca, weights, nodes, write=False)
        assert tracemalloc.get_traced_memory()[1] < 40 * 1024 ** 2  # one table of all nodes: 85 MiB
    finally:
        tracemalloc.stop()


@pytest.mark.parametrize("name", ["polar_alignment", "resting", "custom.rest_or_align"])
def test_reorientation_passes_check_interaction_on_the_moore_lattice(name):
    # 10.8 cells per node; stopped with "Candidate states require 479,536,200 bytes" before
    check_interaction(name, geometries=["moore"])


@pytest.mark.parametrize("beta", [2.0, 100.0])
def test_rest_or_align_picks_the_best_aligned_state_for_a_strong_cue(beta):
    # all nodes hold cells in channels 2, 3 and 4: the state with the largest flux along their flux
    nodes = np.zeros((8, 8, 7), dtype=bool)
    nodes[..., 2:5] = True
    model = build_model(ModelSpec(
        space=SpaceSpec(geometry="hex", dims=(8, 8)), state=StateSpec(nodes=nodes, restchannels=1),
        time=TimeSpec(steps=1, seed=1), dynamics=InteractionPipelineSpec(propagation=False, operators=[
            {"name": "custom.rest_or_align", "parameters": {"beta": beta, "alpha": 0.0}}])))
    model.step()
    np.testing.assert_array_equal(model.lgca.nodes[model.lgca.nonborder], nodes)
