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


@pytest.mark.needs_threads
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


# ------------------------------------------------------------------------- what a stroke means in each view


def counts_at(model, nodes):
    state = LatticeState(model.lgca)
    return np.asarray(state.counts).reshape(-1, state.n_species, state.K)[nodes].astype(int)


def flux_at(model, nodes, species=slice(None)):
    V = int(model.lgca.velocitychannels)
    velocities = np.asarray(model.lgca.c, dtype=float).reshape(-1, V).T
    return counts_at(model, nodes)[:, species, :V].reshape(len(nodes), -1, V).sum(axis=1) @ velocities


@pytest.mark.parametrize("geometry", ["lin", "square", "hex", "cubic"])
@pytest.mark.parametrize("family", [{}, {"identity_based": True}, {"volume_exclusion": False},
                                    {"identity_based": True, "volume_exclusion": False}])
def test_a_stroke_in_the_density_view_sets_the_number_of_cells(geometry, family):
    _, model = make_model(geometry=geometry, **family)
    nodes, others = [0, 4, 9], [1, 2, 3]
    before = counts_at(model, others)
    for number in (2, 0, 3):
        paint(model, "set", nodes, amount=number)
        assert np.all(counts_at(model, nodes).sum(axis=(1, 2)) == min(number, model.lgca.K if not family else 99))
        model.lgca.apply_boundaries()
    np.testing.assert_array_equal(counts_at(model, others), before)
    everywhere = np.arange(int(np.prod(model.lgca.dims)))
    paint(model, "set", everywhere, amount=0.25, fresh=True)
    share = counts_at(model, everywhere).sum() / len(everywhere)
    assert abs(share - 0.25) < 5 * np.sqrt(0.25 * 0.75 / len(everywhere))
    assert counts_at(model, everywhere).sum(axis=(1, 2)).max() == 1


def test_setting_the_number_keeps_the_cells_that_stay():
    _, model = make_model(geometry="hex")
    paint(model, "fill", [5, 5, 5], channels=[0, 2, 6])
    before = counts_at(model, [5])[0, 0]
    paint(model, "set", [5], amount=int(before.sum()) - 1)
    assert np.all(counts_at(model, [5])[0, 0] <= before)
    paint(model, "set", [5], amount=7)
    assert np.all(counts_at(model, [5]) == 1)


@pytest.mark.parametrize("family", [{}, {"identity_based": True}, {"volume_exclusion": False},
                                    {"identity_based": True, "volume_exclusion": False}])
@pytest.mark.parametrize("geometry", ["lin", "square", "hex", "cubic"])
def test_a_stroke_in_the_flux_view_gives_the_nodes_this_direction(geometry, family):
    _, model = make_model(geometry=geometry, **family)
    nodes = np.arange(int(np.prod(model.lgca.dims)))
    for way in np.asarray(model.lgca.c, dtype=float).reshape(-1, model.lgca.velocitychannels).T:
        for number in (1, 2, 3):
            if geometry == "lin" and number == 3 and model.spec.state.volume_exclusion:
                continue  # one channel to the right and one to rest: the third cell can only go left
            paint(model, "set", nodes, amount=number, direction=way.tolist())
            assert np.all(counts_at(model, nodes).sum(axis=(1, 2)) == number)
            flux = flux_at(model, nodes)
            np.testing.assert_allclose(flux, (flux @ way)[:, None] * way / (way @ way), atol=1e-9)
            assert np.all(flux @ way > 0.5)


def test_cells_that_may_share_a_channel_follow_a_stroke_between_two_channels():
    _, model = make_model(geometry="hex", volume_exclusion=False)
    nodes, angle = np.arange(64), np.deg2rad(20)
    paint(model, "set", nodes, amount=200, direction=[np.cos(angle), np.sin(angle)], fresh=True)
    x, y = flux_at(model, nodes).sum(axis=0)
    # 12 800 cells in two channels, 60 degrees apart: the standard error of the mean direction is about 0.3 degrees
    assert abs(np.degrees(np.arctan2(y, x)) - 20) < 1.5


def test_only_the_types_on_view_give_way():
    _, model = make_model(geometry="hex", n_species=2)
    nodes = np.arange(10)
    before = counts_at(model, nodes)
    paint(model, "set", nodes, species=1, over=1, amount=2)
    after = counts_at(model, nodes)
    np.testing.assert_array_equal(after[:, 0], before[:, 0])
    assert np.all(after[:, 1].sum(axis=1) == 2)
    paint(model, "set", nodes, species=1, amount=3)  # the picture shows all types: the stroke leaves its own
    after = counts_at(model, nodes)
    assert not after[:, 0].any() and np.all(after[:, 1].sum(axis=1) == 3)
    paint(model, "set", nodes, species=0, over=0, amount=1, direction=[1, 0])
    assert np.all(counts_at(model, nodes)[:, 0, 0] == 1) and np.all(counts_at(model, nodes)[:, 1].sum(axis=1) == 3)


@pytest.mark.parametrize("family", [{}, {"identity_based": True}, {"volume_exclusion": False},
                                    {"identity_based": True, "volume_exclusion": False}])
def test_single_channels_are_filled_and_cleared(family):
    _, model = make_model(geometry="hex", **family)
    paint(model, "erase", np.arange(64), species=None)
    assert paint(model, "fill", [3, 3, 8, 8], channels=[0, 6, 2, 2]) == 3  # a pair given twice counts once
    counts = counts_at(model, [3, 8])[:, 0]
    np.testing.assert_array_equal(counts, [[1, 0, 0, 0, 0, 0, 1], [0, 0, 1, 0, 0, 0, 0]])
    again = paint(model, "fill", [3], channels=[0])
    assert again == (0 if model.spec.state.volume_exclusion else 1)
    assert paint(model, "clear", [3, 8], channels=[0, 5]) == 1 + again
    np.testing.assert_array_equal(counts_at(model, [3, 8])[:, 0], [[0, 0, 0, 0, 0, 0, 1], [0, 0, 1, 0, 0, 0, 0]])


def test_a_stroke_in_the_trait_view_changes_the_cells_under_it():
    _, model = make_model(identity_based=True)
    cells = LatticeState(model.lgca).cells
    inside = np.isin(cells.index, [0, 1, 2])
    assert paint(model, "trait", [0, 1, 2], trait="weight", value=2.5) == inside.sum() > 0
    np.testing.assert_array_equal(LatticeState(model.lgca).cells["weight"], np.where(inside, 2.5, 1.0))


@pytest.mark.parametrize("wrong, message", [
    ({"tool": "set", "amount": -1}, "between 0 and 10000"), ({"tool": "set", "direction": [0, 0]}, "not all zero"),
    ({"tool": "set", "direction": [1]}, "needs 2 numbers"), ({"tool": "set", "over": 3}, "there is no type 4"),
    ({"tool": "fill", "channels": [0]}, "1 channels are given for 2 nodes"),
    ({"tool": "clear", "channels": [0, 9]}, "with the channels 0 to 4"),
    ({"tool": "trait", "trait": "weight", "value": 1}, "no trait"), ({"tool": "spray"}, "unknown brush")])
def test_a_stroke_that_makes_no_sense_is_refused(wrong, message):
    _, model = make_model()
    before = counts_at(model, np.arange(56))
    with pytest.raises(ValueError, match=message):
        paint(model, wrong.pop("tool"), [0, 1], **wrong)
    np.testing.assert_array_equal(counts_at(model, np.arange(56)), before)
