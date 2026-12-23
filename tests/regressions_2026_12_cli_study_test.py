"""Regressions of the December 2026 bug hunt: the ``biolgca`` command and :func:`lgca.study.sweep`."""

import json

import numpy as np
import pandas as pd
import pytest

from lgca.cli import _parse_value, main
from lgca.model import AnalysisSpec, ModelSpec, SpaceSpec, StateSpec, TimeSpec, run_model, save_model_spec
from lgca.pipeline import InteractionPipelineSpec
from lgca.study import sweep, vary


def _growth(observers=(), steps=5, operators=None, **state):
    """Cells that divide and move on a line."""
    if not {"density", "nodes", "initializer"} & set(state):
        state["density"] = 0.4
    if operators is None:
        operators = [{"name": "birth_death", "parameters": {"birth_rate": 0.1}},
                     {"name": "random_walk", "parameters": {"channels": "velocity"}}]
    return ModelSpec(space=SpaceSpec(geometry="lin", dims=30), state=StateSpec(**{"restchannels": 1, **state}),
                     time=TimeSpec(steps=steps, seed=1), dynamics=InteractionPipelineSpec(operators=operators),
                     analysis=AnalysisSpec(observers=list(observers)))


def _alignment(**parameters):
    return ModelSpec(space=SpaceSpec(geometry="hex", dims=(10, 10)), state=StateSpec(density=0.3),
                     time=TimeSpec(steps=5, seed=3), dynamics=InteractionPipelineSpec(operators=[
                         {"name": "polar_alignment", "parameters": {"beta": 2.0, **parameters}}]))


@pytest.mark.parametrize("text, value", [
    ("True", True), ("False", False), ("None", None), ("true", True), ("null", None),
    (".5", 0.5), ("1.", 1.0), ("+0.1", 0.1), ("-.5e-3", -0.5e-3), ("+3", 3), ("3", 3), ("1e2", 100.0),
    ("velocity", "velocity"), ("TRUE", "TRUE"), ("1_000", "1_000"), ("nan", "nan"), ("inf", "inf"),
    ("a.npz", "a.npz"), ("1.2.3", "1.2.3"),
])
def test_vary_reads_python_and_json_spellings(text, value):
    parsed = _parse_value(text)
    assert parsed == value and type(parsed) is type(value)


@pytest.mark.parametrize("flag", ["include_center", "normalize"])
def test_a_sweep_row_labelled_false_ran_with_the_flag_off(flag, tmp_path):
    model = save_model_spec(_alignment(), tmp_path / "model.json")
    tables = {}
    for spelling in ("True,False", "true,false"):
        output = tmp_path / spelling
        assert main(["sweep", str(model), "--vary", f"{flag}={spelling}", "--measure", "nodes",
                     "--output", str(output)]) == 0
        tables[spelling] = pd.read_csv(output / "table.csv")
    assert tables["True,False"][flag].tolist() == [True, False]
    pd.testing.assert_frame_equal(tables["True,False"], tables["true,false"])
    on, off = tables["True,False"].nodes
    assert on != off


@pytest.mark.parametrize("flag", ["include_center", "normalize"])
@pytest.mark.parametrize("value", ["False", "", None, 2])
def test_polar_alignment_refuses_flags_that_are_not_booleans(flag, value):
    with pytest.raises(TypeError, match=f"{flag} must be True or False"):
        run_model(_alignment(**{flag: value}), showprogress=False)


@pytest.mark.parametrize("value", [0, 1, np.False_, np.True_])
def test_polar_alignment_takes_zero_and_one(value):
    given = run_model(_alignment(normalize=value), showprogress=False).lgca.nodes
    np.testing.assert_array_equal(given, run_model(_alignment(normalize=bool(value)), showprogress=False).lgca.nodes)
