"""Regression tests of the review of the sampler (December 2026): cells with a weight of their own.

With volume exclusion, the labelled state of a node follows ``P(σ) ∝ exp(Σ_a s_a w_σ(a))``. The Markov chain
that swaps two channels at a time was caught in local optima when two strong cues competed.
"""
import itertools

import numpy as np
import pytest

from lgca import pipeline
from lgca.model import ModelSpec, SpaceSpec, StateSpec, TimeSpec, build_model
from lgca.pipeline import (
    InteractionPipelineSpec,
    ReorientationSpec,
    ReorientationTermSpec,
)


def _states(cells, channels):
    return np.array(list(itertools.permutations(range(channels), cells)))


def _assert_boltzmann(channel, scores):
    """The channels ``(nodes, cells)`` follow the exact distribution over all labelled states."""
    cells, K = scores.shape
    states = _states(cells, K)
    energy = scores[np.arange(cells), states].sum(1)
    p = np.exp(energy - energy.max())
    p /= p.sum()
    key = K ** np.arange(cells)
    order = np.argsort(states @ key)
    observed = np.bincount(order[np.searchsorted((states @ key)[order], channel @ key)], minlength=len(states))
    n = len(channel)
    # five standard errors, and five counts for the many states that are hardly ever expected
    assert np.all(np.abs(observed - n * p) < 5 * np.sqrt(n * p * (1 - p)) + 5)
    # the total variation distance of a sample of this size is at most about its expectation, half the summed errors
    assert np.abs(observed / n - p).sum() / 2 < 1.3 * np.sqrt(p * (1 - p) / n).sum() / 2 + 5 / n
    deviation = np.sqrt(p @ (energy - p @ energy) ** 2 / n)
    assert abs(observed @ energy / n - p @ energy) < 4 * deviation + 5 * np.ptp(energy) / n * (p.max() > 1 - 5 / n)


def _operator(**parameters):
    return pipeline.BoltzmannReorientationOperator(ReorientationSpec(parameters=parameters))


def _arrange(scores, nodes, seed=1, **parameters):
    """The channels of the cells of ``nodes`` equal nodes with the given scores ``(cells, K)``."""
    cells, K = scores.shape
    index = np.repeat(np.arange(nodes), cells)
    new = _operator(**parameters)._arrange(index, np.tile(scores, (nodes, 1)), K, np.random.default_rng(seed))
    return new.reshape(nodes, cells)


@pytest.mark.parametrize("beta", [3.0, 5.0, 8.0, 10.0, 15.0])
def test_two_strong_cues_one_scaled_by_a_trait_follow_the_boltzmann_distribution(beta):
    # with beta 8, the chain left 27 % of the nodes in states that no swap of two channels improves
    L, sensitivity, angle = 90, np.array([1.5, 2.0, 0.0]), np.radians(75)
    nodes = np.zeros((L, L, 7), dtype=np.uint64)
    nodes[..., :3] = np.arange(1, 3 * L * L + 1).reshape(L, L, 3)
    flow, signal = np.zeros((L, L, 2)), np.zeros((L, L, 2))
    flow[...] = 1.0, 0.0
    signal[...] = np.cos(angle), np.sin(angle)
    model = build_model(ModelSpec(
        space=SpaceSpec(geometry="hex", dims=(L, L)),
        state=StateSpec(nodes=nodes, restchannels=1, identity_based=True, fields={"flow": flow, "signal": signal},
                        traits={"sensitivity": np.tile(sensitivity, L * L)}),
        time=TimeSpec(steps=1, seed=5),
        dynamics=InteractionPipelineSpec(propagation=False, operators=[ReorientationSpec(terms=[
            ReorientationTermSpec("directed_motion", beta=beta, parameters={"field": "flow"}),
            ReorientationTermSpec("directed_motion", beta=beta, parameters={"field": "signal"},
                                  trait="sensitivity")])])))
    model.step()
    labels = model.lgca.nodes[model.lgca.nonborder].reshape(-1, 7)
    channel = np.argsort(labels, axis=1)[:, 4:]  # in label order
    c = np.append(model.lgca.c, np.zeros((2, 1)), axis=1)
    _assert_boltzmann(channel, beta * (flow[0, 0] @ c + sensitivity[:, None] * (signal[0, 0] @ c)))


@pytest.mark.parametrize("cells, channels, strength", [
    (7, 7, 3.0), (7, 7, 10.0), (6, 7, 10.0), (8, 8, 10.0), (4, 8, 8.0), (5, 5, 10.0), (2, 2, 1.0), (1, 7, 2.0),
    (3, 9, 3.0), (2, 12, 3.0)])
def test_cells_with_weights_of_their_own_follow_the_boltzmann_distribution(cells, channels, strength):
    scores = strength * np.random.default_rng(3).normal(size=(cells, channels))
    _assert_boltzmann(_arrange(scores, 30000), scores)


def test_nodes_with_different_numbers_of_cells_are_drawn_together():
    rng = np.random.default_rng(4)
    scores = [4 * rng.normal(size=(cells, 6)) for cells in (1, 3, 6)]
    index = np.repeat(np.arange(30000), np.tile([1, 3, 6], 10000))
    shuffled = rng.permutation(len(index))  # the cells of a node need not lie next to each other
    channel = np.empty(len(index), dtype=int)
    channel[shuffled] = _operator()._arrange(index[shuffled], np.tile(np.concatenate(scores), (10000, 1))[shuffled],
                                             6, rng)
    channel = channel.reshape(10000, 10)
    for part, own in zip(np.split(channel, [1, 4], axis=1), scores):
        _assert_boltzmann(part, own)


@pytest.mark.parametrize("strength", [300.0, 1e6])
def test_scores_beyond_the_range_of_exp_keep_their_distribution(strength):
    # both cells want channel 0 much more than any other; which one gives way, and to where, is decided by
    # small differences between products of factors that all underflow
    scores = np.array([[strength * 4, 1.0, 0.0, 0.5], [strength * 4, 0.0, 0.3, 0.2], [strength * 4, 0.7, 0.1, 0.0]])
    _assert_boltzmann(_arrange(scores, 30000), scores)


def test_only_the_chain_for_many_channels_uses_the_sweeps():
    rng = np.random.default_rng(5)
    for K, same in ((8, True), (9, False)):  # the draw is exact up to 8 channels
        scores = rng.normal(size=(4, K))
        assert np.array_equal(_arrange(scores, 50, sweeps=1), _arrange(scores, 50, sweeps=10)) == same


@pytest.mark.parametrize("trait", [1e200, 1e100])  # inf (and NaN where the weight is 0), and 1e300
def test_scores_that_overflow_are_refused_before_a_cell_moves(trait):
    nodes = np.zeros((4, 4, 7), dtype=np.uint64)
    nodes[..., :3] = np.arange(1, 49).reshape(4, 4, 3)
    field = np.broadcast_to([1.0, 0.0], (4, 4, 2)).copy()
    model = build_model(ModelSpec(
        space=SpaceSpec(geometry="hex", dims=(4, 4)),
        state=StateSpec(nodes=nodes, restchannels=1, identity_based=True, fields={"direction": field},
                        traits={"strength": trait}),
        time=TimeSpec(steps=1, seed=1),
        dynamics=InteractionPipelineSpec(propagation=False, operators=[ReorientationSpec(terms=[
            ReorientationTermSpec("directed_motion", beta=1e200, parameters={"field": "direction"},
                                  trait="strength")])])))
    with np.errstate(all="ignore"), pytest.raises(ValueError, match="scores of the cells .* are too large"):
        model.step()
    np.testing.assert_array_equal(model.lgca.nodes[model.lgca.nonborder], nodes)
