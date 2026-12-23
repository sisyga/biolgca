"""Regressions in the examples, the model zoo and their notebooks, found in the December 2026 bug hunt."""

from dataclasses import replace

import numpy as np
import pytest

from lgca.model import build_model, run_model


# ------------------------------------------------------------------ examples


def _cells_per_species(spec):
    lgca = run_model(spec, showprogress=False).lgca
    return lgca.species_density[lgca.nonborder].sum((0, 1))


def test_the_species_of_the_multispecies_example_compete():
    """Without a capacity every species was limited by its own channels only, and the slow one grew as if it
    were alone."""
    from lgca.examples.multispecies_birth_death import build_spec

    spec = build_spec()
    alone = np.array(spec.dynamics.operators[0].parameters["birth_rate"]) * [0, 1]
    slow, slow_alone = [], []
    for seed in range(4):
        time = replace(spec.time, steps=300, seed=seed)
        slow.append(_cells_per_species(replace(spec, time=time))[1])
        operators = [{"name": "birth_death", "parameters": {"birth_rate": list(alone), "death_rate": [1.0, 0.01]}}]
        slow_alone.append(_cells_per_species(replace(
            spec, time=time, dynamics=replace(spec.dynamics, operators=operators)))[1])
    error = np.sqrt((np.var(slow, ddof=1) + np.var(slow_alone, ddof=1)) / 4)
    assert np.mean(slow) < np.mean(slow_alone) - 5 * error
    assert np.mean(slow) < 0.6 * np.mean(slow_alone)
