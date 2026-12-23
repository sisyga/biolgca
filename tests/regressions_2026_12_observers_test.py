"""Regressions of the bug hunt of December 2026 in the observers, the recordings and ``timeevo``."""

import numpy as np
import pytest

from lgca.model import (
    AnalysisSpec,
    ModelSpec,
    SpaceSpec,
    StateSpec,
    TimeSpec,
    run_model,
)
from lgca.pipeline import InteractionPipelineSpec
from lgca.simulation import (
    ChannelDensityRecorder,
    DensityRecorder,
    PopulationRecorder,
    ScalarTimeSeriesRecorder,
)

FAMILIES = {  # volume exclusion, identities
    "classical": (True, False), "nove": (False, False), "ib": (True, True), "nove_ib": (False, True)}


def _spec(family, *operators, observers=(), steps=6, geometry="square", dims=(6, 6), boundary="periodic", seed=3,
          **state):
    volume_exclusion, identity = FAMILIES[family]
    state = {"density": 0.5 if volume_exclusion else 2.0, "restchannels": 1, **state}
    return ModelSpec(
        space=SpaceSpec(geometry=geometry, dims=dims, boundary=boundary),
        state=StateSpec(volume_exclusion=volume_exclusion, identity_based=identity, **state),
        time=TimeSpec(steps=steps, seed=seed),
        dynamics=InteractionPipelineSpec(operators=[
            operator if isinstance(operator, dict) else {"name": operator} for operator in operators]),
        analysis=AnalysisSpec(observers=tuple(observers)))


def _operator(name, **parameters):
    return {"name": name, "parameters": parameters}


@pytest.mark.parametrize("family", FAMILIES)
def test_recorded_counts_are_signed(family):
    """Differences of a shrinking population wrapped around to 1.8e19."""
    volume_exclusion, _ = FAMILIES[family]
    observers = [PopulationRecorder(), DensityRecorder(), ScalarTimeSeriesRecorder({"cells": _cells})]
    observers += [] if volume_exclusion else [ChannelDensityRecorder()]
    result = run_model(_spec(family, _operator("birth_death", death_rate=0.3), observers=observers),
                       showprogress=False)
    population = result.data["population"]
    assert population.dtype == np.int64
    np.testing.assert_array_equal(np.diff(population), np.diff(result.data["cells"]))
    assert np.diff(population).min() < 0 and population[-1] - population[0] < 0
    for name in result.data:
        assert result.data[name].dtype.kind == "i", name
    if not volume_exclusion:
        channels = result.data["channel_population"]
        np.testing.assert_array_equal(channels.sum(axis=(1, 2, 3)), population)
        assert np.diff(channels, axis=0).min() < 0
    assert result.lgca.cell_density.dtype == np.int64


def _cells(lgca):
    return int(lgca.cell_density[lgca.nonborder].sum())
