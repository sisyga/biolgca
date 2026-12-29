"""Rules of the package in a form that can be recorded, where the original works on a list of nodes."""

from __future__ import annotations

import numpy as np

from .. import lattice_state
from ..research_models import _net_change, excitable_medium

__all__ = ["recordable"]


def _excitable_medium(state, alpha=1.0, beta=0.05, N=50):
    """:func:`lgca.research_models.excitable_medium` for all nodes; the original leaves out those without activators."""
    velocity, rest, rng = state.velocitychannels, state.restchannels, state.rng
    activator, inhibitor = (0, 0) if state.n_species == 1 else (1, 0)
    counts = state.counts
    x, n_y = counts[..., activator, :velocity].sum(-1), counts[..., inhibitor, velocity:].sum(-1)
    inhibition = (n_y / rest + beta) / alpha
    n_y = np.clip(n_y + _net_change(rng, x / velocity, n_y / rest), 0, rest)
    for _ in range(int(N)):
        rho = x / velocity
        x = np.clip(x + _net_change(rng, rho**2 * (1 + inhibition), rho * (rho**2 + inhibition)), 0, velocity)
    new = np.zeros_like(counts)
    new[..., activator, :velocity] = lattice_state.random_occupancy(rng, x, velocity)  # (the module's own: `recording` replaces it)
    new[..., inhibitor, velocity:] = np.arange(rest) < n_y[..., None]
    state.counts = new


def recordable(function):
    """The function to record for the rule ``function``: itself, but for a rule that works on a list of nodes."""
    return _excitable_medium if function is excitable_medium.function else function
