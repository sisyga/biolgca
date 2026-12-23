"""Sampling that looks only at the occupied channels gives, draw by draw, what looking at all of them gave.

Published runs are repeated by their seed, so an operation may become faster but must not change its random
numbers. The functions here are the plain versions that the fast ones replaced.
"""

import numpy as np
import pytest

from lgca import builtin_rules, get_lgca
from lgca.lattice_state import LatticeState, random_occupancy

CHANNELS = {"lin": 2, "square": 4, "hex": 6, "cubic": 6, "moore": 26}
DIMS = {"lin": (60,), "square": (12, 9), "hex": (10, 12), "cubic": (5, 4, 6), "moore": (4, 4, 3)}


def plain_transition(rates, n_species):
    off_diagonal = rates * (1 - np.eye(n_species))
    leaving = off_diagonal.sum(axis=-1)
    return off_diagonal + np.eye(n_species) * np.clip(1 - leaving, 0, 1)[..., None]


def plain_switch(rng, counts, transition, allowed):
    """Volume exclusion, ``counts`` of shape ``dims + (n_species, K)``; the new counts and the switches."""
    n_species, K = counts.shape[-2:]
    cumulative = np.cumsum(transition, axis=-1)
    draws = rng.random(counts.shape)
    target = np.zeros(counts.shape, dtype=np.int64)
    for species in range(n_species - 1):
        target += draws >= cumulative[..., :, species, None]
    own = np.arange(n_species)[:, None]
    free = counts == 0
    removed, added = np.zeros_like(counts), np.zeros_like(counts)
    switched = np.zeros((*counts.shape[:-1], n_species), dtype=np.int64)
    for species in range(n_species):
        candidates = (counts == 1) & (target == species) & (own != species)
        if not candidates.any():
            continue
        scores = rng.random(counts.shape)
        scores[~candidates] = np.inf
        if allowed is None:
            winner = np.argmin(scores, axis=-2)[..., None, :] == own
            accepted = candidates & winner & free[..., species, None, :]
            added[..., species, :] = accepted.any(axis=-2)
        else:
            options = np.flatnonzero(allowed[species])
            aiming = np.minimum(candidates.sum(axis=(-2, -1)), len(options))
            landed = np.zeros((*counts.shape[:-2], K), dtype=bool)
            landed[..., options] = random_occupancy(rng, aiming, len(options))
            landed &= free[..., species, :]
            flat, number = scores.reshape((*counts.shape[:-2], -1)), landed.sum(axis=-1)
            threshold = np.take_along_axis(np.sort(flat, axis=-1), np.maximum(number - 1, 0)[..., None], axis=-1)
            accepted = candidates & ((flat <= threshold) & (number[..., None] > 0)).reshape(counts.shape)
            added[..., species, :] = landed
        removed += accepted
        switched[..., species] = accepted.sum(axis=-1)
    return counts - removed + added, switched


@pytest.mark.parametrize("geometry", CHANNELS)
@pytest.mark.parametrize("n_species", [2, 3, 4])
@pytest.mark.parametrize("restchannels", [0, 3])
def test_switching_with_volume_exclusion(geometry, n_species, restchannels):
    dims, K = DIMS[geometry], CHANNELS[geometry] + restchannels
    rng = np.random.default_rng(n_species + restchannels)
    channel_sets = {"same": None, "all": np.ones(K, dtype=bool), "velocity": np.arange(K) < CHANNELS[geometry]}
    if restchannels:
        channel_sets["rest"] = ~channel_sets["velocity"]
    for density in (0.0, 0.03, 0.4, 0.95):
        nodes = rng.random((*dims, n_species, K)) < density
        lgca = get_lgca(geometry=geometry, ve=True, n_species=n_species, restchannels=restchannels, dims=dims,
                        nodes=nodes, interaction="random_walk", propagation=False)
        for name, channels in channel_sets.items():
            for per_node in (False, True):
                rates = rng.random((*(dims if per_node else ()), n_species, n_species)) / n_species
                lgca.rng = np.random.default_rng(7)
                state, before = LatticeState(lgca), nodes.astype(int)
                switched = state.switch_phenotype(rates, channels=name)
                allowed = None if channels is None else np.broadcast_to(channels, (n_species, K))
                plain = np.random.default_rng(7)
                counts, expected = plain_switch(plain, before, plain_transition(rates, n_species), allowed)
                np.testing.assert_array_equal(state.counts, counts)
                np.testing.assert_array_equal(switched, expected)
                assert lgca.rng.random() == plain.random()


def test_picking_among_candidates():
    rng = np.random.default_rng(1)
    for shape in ((40, 7), (6, 5, 2, 9), (4, 1)):
        candidates = rng.random(shape) < 0.4
        for number in (np.minimum(rng.integers(0, 4, shape[:-1]), candidates.sum(axis=-1)), np.zeros(shape[:-1], int)):
            scores = np.where(candidates, np.random.default_rng(3).random(shape), np.inf)
            ranks = np.argsort(np.argsort(scores, axis=-1), axis=-1)
            chosen = builtin_rules._pick(np.random.default_rng(3), candidates, number)
            np.testing.assert_array_equal(chosen, ranks < number[..., None])
            assert chosen.dtype == np.int64
