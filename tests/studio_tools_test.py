"""The tools of the lattice view: painting by hand, one step taken apart, states that the user keeps."""

import base64

import numpy as np
import pytest

from lgca.lattice_state import LatticeState
from lgca.model import ModelSpec, SpaceSpec, StateSpec, TimeSpec, build_model
from lgca.pipeline import InteractionPipelineSpec
from lgca.studio.anatomy import anatomy
from lgca.studio.brush import paint
from lgca.studio.documents import AssetStore, document_from_spec
from lgca.studio.session import MAX_KEPT, MAX_SNAPSHOTS, Session, StudioError


def make_model(identity_based=False, geometry="square", **state):
    operators = [{"name": "birth_death", "parameters": {"birth_rate": 0.4, "death_rate": 0.2}},
                 {"name": "random_walk", "parameters": {}}]
    if identity_based:
        state["traits"] = {"weight": 1.0}
    dims = {"lin": (30,), "square": (8, 7), "hex": (8, 8), "cubic": (5, 4, 3)}[geometry]
    spec = ModelSpec(space=SpaceSpec(geometry=geometry, dims=dims),
                     state=StateSpec(density=0.5, restchannels=1, identity_based=identity_based, **state), time=TimeSpec(steps=5, seed=4),
                     dynamics=InteractionPipelineSpec(operators=operators))
    return spec, build_model(spec)


def test_a_soft_brush_sets_a_value_per_node():
    _, model = make_model(fields={"signal": np.zeros((8, 7)), "wind": np.zeros((8, 7, 2))})
    assert paint(model, "field", [9, 3, 3], field="signal", values=[0.5, 2.0, 7.0]) == 2
    field = LatticeState(model.lgca).field("signal").ravel()
    assert field[3] == 2.0 and field[9] == 0.5 and np.count_nonzero(field) == 2  # the first value of a node counts
    paint(model, "field", [0, 1], field="wind", values=[[1.0, 0.0], [0.0, 3.0]])
    with pytest.raises(ValueError, match="1 values are given for 2 nodes"):
        paint(model, "field", [0, 1], field="signal", values=[1.0])
    with pytest.raises(ValueError, match="needs a vector with 2 numbers"):
        paint(model, "field", [0, 1], field="wind", values=[1.0, 2.0])


@pytest.mark.parametrize("geometry", ["lin", "square", "hex", "cubic"])
def test_the_events_of_a_step_account_for_every_individual(geometry):
    _, model = make_model(identity_based=True, geometry=geometry)
    stages = anatomy(model)
    tables = [np.frombuffer(base64.b64decode(stage["cells"]), dtype="<i4").reshape(3, -1) for stage in stages]
    born = died = 0
    for before, after, stage in zip(tables, tables[1:], stages[1:]):
        events = stage["events"]
        assert after.shape[1] - before.shape[1] == events["born"] - events["died"]
        assert np.all(np.diff(after[0]) > 0)  # by label
        born, died = born + events["born"], died + events["died"]
    assert born and died
    walk, move = stages[-2], stages[-1]
    assert walk["events"]["born"] == walk["events"]["died"] == 0 < walk["events"]["turned"]
    assert move["name"] == "propagation" and move["events"]["turned"] == 0


def test_a_classical_model_has_no_individuals_to_follow():
    _, model = make_model()
    assert all("cells" not in stage and "events" not in stage for stage in anatomy(model))


def test_states_that_the_user_keeps_outlive_the_automatic_ones():
    spec, _ = make_model()
    assets = AssetStore()
    session = Session(assets, lambda message: None)
    try:
        session.do_sync({"document": document_from_spec(spec, assets)})
        kept = session.do_snapshot({"keep": True})["snapshot"]
        for _ in range(MAX_SNAPSHOTS + 3):
            names = [item["snapshot"] for item in session.do_snapshot({})["snapshots"]]
        assert kept in names and len(names) == MAX_SNAPSHOTS + 1
        assert session.do_restore({"snapshot": kept})["step"] == 0
        for _ in range(MAX_KEPT - 1):
            session.do_snapshot({"keep": True})
        with pytest.raises(StudioError, match="remove one"):
            session.do_snapshot({"keep": True})
        left = session.do_snapshot({"forget": [kept], "take": False})
        assert left["snapshot"] is None and kept not in [item["snapshot"] for item in left["snapshots"]]
        session.do_snapshot({"keep": True})
    finally:
        session.close()
