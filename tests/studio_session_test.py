"""biolgca Studio: a running model and the commands of the browser, without a server."""

import io
import json
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

import numpy as np
import pytest

from lgca.fields import PDESpec
from lgca.lattice_state import LatticeState
from lgca.model import ModelSpec, SpaceSpec, StateSpec, TimeSpec, build_model, run_model
from lgca.pipeline import InteractionPipelineSpec
from lgca.rules import interaction
from lgca.studio.documents import AssetStore, document_from_spec
from lgca.studio.frames import Look, describe_measures, inspect, measure, pack
from lgca.studio.messages import collect_warnings, explain
from lgca.studio.session import UNDER_WAY, History, Session, _copy_model

pytestmark = pytest.mark.needs_threads

DIMS = {"lin": 12, "square": (6, 5), "hex": (6, 6), "cubic": (4, 3, 3), "moore": (3, 3, 4)}
FAMILIES = {"classical": {}, "nove": {"volume_exclusion": False}, "ib": {"identity_based": True},
            "nove_ib": {"identity_based": True, "volume_exclusion": False}}


def make_spec(family="classical", geometry="square", *, operators=None, seed=3, **state):
    options = {"density": 1.5, "restchannels": 1, **FAMILIES[family], **state}
    if options.get("identity_based"):
        options.setdefault("traits", {"kappa": 2.0})
    if operators is None:
        operators = [{"name": "birth_death", "parameters": {"birth_rate": 0.1, "death_rate": 0.05}}, {"name": "random_walk"}]
    return ModelSpec(space=SpaceSpec(geometry=geometry, dims=DIMS[geometry]), state=StateSpec(**options),
                     time=TimeSpec(steps=10, seed=seed), dynamics=InteractionPipelineSpec(operators=operators))


class Browser:
    """What the page does: sends commands, keeps messages, acknowledges frames (unless ``slow``)."""

    def __init__(self, spec=None, slow=False):
        self.assets, self.slow = AssetStore(), slow
        self.messages, self.frames = [], []
        self.session = Session(self.assets, self.receive)
        self.document = None
        if spec is not None:
            self.document = document_from_spec(spec, self.assets)
            self.synced = self.ask("sync", document=self.document)

    def receive(self, message):
        if isinstance(message, bytes):
            length = struct.unpack("<I", message[:4])[0]
            header = json.loads(message[4:4 + length])
            header["data"] = {name: np.frombuffer(message, dtype=np.dtype(meta["dtype"]).newbyteorder("<"), offset=4 + length + meta["offset"],
                                                  count=int(np.prod(meta["shape"]))).reshape(meta["shape"])
                              for name, meta in header["arrays"].items()}
            self.frames.append(header)
            if not self.slow:
                self.session.do_ack({"frame": header["frame"]})
        else:
            self.messages.append(json.loads(json.dumps(message, allow_nan=False)))

    def ask(self, kind, **fields):
        answer = self._answer(kind, fields)
        assert answer["ok"], answer
        return answer

    def refused(self, kind, **fields):
        answer = self._answer(kind, fields)
        assert not answer["ok"]
        return answer["error"]

    def _answer(self, kind, fields):
        answer = self.session.answer(json.loads(json.dumps({"id": 1, "type": kind, **fields})))
        return json.loads(json.dumps(answer, allow_nan=False))

    def series(self):
        return [step for frame in self.frames for step in frame["series"]["steps"]]


@pytest.fixture
def browser():
    opened = []

    def start(*args, **kwargs):
        opened.append(Browser(*args, **kwargs))
        return opened[-1]

    yield start
    for one in opened:
        one.session.close()
        one.session.thread.join(5)
        assert not one.session.thread.is_alive()


def until(condition, seconds=20.0):
    end = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < end, "timed out"
        time.sleep(0.005)


def same_state(one, other):
    first, second = Look(one.lgca), Look(other.lgca)
    np.testing.assert_array_equal(first.counts, second.counts)
    if first.cells is not None:
        for look in (first, second):
            look.order = np.argsort(look.cells.label)
        np.testing.assert_array_equal(first.cells.label[first.order], second.cells.label[second.order])
        np.testing.assert_array_equal(first.cells.index[first.order], second.cells.index[second.order])
        np.testing.assert_array_equal(first.cells.channel[first.order], second.cells.channel[second.order])
        for name in first.traits():
            np.testing.assert_array_equal(first.trait(name)[first.order], second.trait(name)[second.order])
    for name in one.spec.state.fields:
        np.testing.assert_array_equal(first.field(name), second.field(name))


# ------------------------------------------------------- frames and measurements

@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("geometry", DIMS)
def test_watching_a_model_does_not_change_its_course(browser, family, geometry):
    spec = make_spec(family, geometry)
    page = browser(spec)
    page.ask("subscribe", traits=["kappa"], trait_values="kappa")
    page.ask("step", n=8)
    page.ask("inspect", node=1)
    page.ask("anatomy")
    page.ask("step", n=2)
    same_state(page.session.model, run_model(spec, showprogress=False))

    info, frame, dims = page.synced["info"], page.frames[-1], tuple(np.atleast_1d(DIMS[geometry]))
    assert info["family"] == family and tuple(info["dims"]) == dims
    assert frame["step"] == 10 and page.series() == list(range(11))
    counts = frame["data"]["counts"]
    assert counts.shape == (*dims, 1, info["K"]) and counts.sum() == frame["series"]["values"]["cells"][-1]
    assert np.shape(info["c"]) == (info["velocitychannels"], len(dims))
    if info["identity_based"]:
        assert info["traits"] == ["kappa"]
        occupied = counts.sum(axis=(-2, -1)) > 0
        np.testing.assert_array_equal(np.isnan(frame["data"]["trait:kappa"]), ~occupied)
        assert frame["data"]["trait_values:kappa"].shape == (counts.sum(),)


def test_frames_are_aligned_and_never_hold_nan_in_their_header():
    frame = pack({"frame": 1}, {"a": np.arange(3, dtype=np.uint8), "b": np.array([np.nan, 1.5], dtype=np.float32),
                                "c": np.full(2, np.nan, dtype=np.float32)})
    length = struct.unpack("<I", frame[:4])[0]
    header = json.loads(frame[4:4 + length])
    assert (4 + length) % 8 == 0 and all(meta["offset"] % 8 == 0 for meta in header["arrays"].values())
    assert (header["arrays"]["b"]["min"], header["arrays"]["b"]["max"]) == (1.5, 1.5)
    assert (header["arrays"]["c"]["min"], header["arrays"]["c"]["max"]) == (0.0, 1.0)


def test_measurements_of_known_states():
    nodes = np.zeros((4, 4, 2, 5), dtype=bool)
    nodes[0, 0, 0, 0] = nodes[1, 1, 0, 0] = nodes[1, 1, 1, 0] = nodes[2, 2, 1, 4] = True  # three go right, one rests
    fields = {"oxygen": np.full((4, 4), 0.25), "way": np.ones((4, 4, 2))}
    model = build_model(ModelSpec(space=SpaceSpec(geometry="square", dims=(4, 4)),
                                  state=StateSpec(nodes=nodes, n_species=2, restchannels=1, fields=fields)))
    values = measure(model.lgca, fields)
    assert values == {"cells": 4, "cells:0": 2, "cells:1": 2, "occupied": 3 / 16, "moving": 0.75, "alignment": pytest.approx(1.0),
                      "field:oxygen": 0.25}
    labels = {item["name"]: item["label"] for item in describe_measures(values, ["go", None])}
    assert labels["cells:0"] == "go" and labels["cells:1"] == "type 2"


@pytest.mark.parametrize("geometry", DIMS)
def test_alignment_is_zero_for_all_directions_and_one_for_one(geometry):
    dims = DIMS[geometry]
    model = build_model(ModelSpec(space=SpaceSpec(geometry=geometry, dims=dims), state=StateSpec(density=0)))
    for channels, expected in ((slice(None), 0.0), (0, 1.0), (-1, 1.0)):
        model.lgca.nodes[...] = False
        model.lgca.nodes[(*model.lgca.nonborder, channels)] = True
        assert measure(model.lgca)["alignment"] == (pytest.approx(expected, abs=1e-12) if expected else 0)


def test_measurements_of_an_empty_lattice_are_null_in_json(browser):
    page = browser(make_spec("ib", density=0.0))
    values = page.frames[-1]["series"]["values"]
    assert values["cells"] == [0] and values["alignment"] == [None] and values["trait:kappa"] == [None]


def test_history_keeps_long_runs_in_bounded_memory(monkeypatch):
    monkeypatch.setattr(History, "LIMIT", 100)
    history = History()
    for step in range(1000):
        if history.wants(step):
            history.add(step, {"cells": step, **({"late": 1.5} if step >= 500 else {})})
    assert len(history) <= 101 and list(history.steps) == list(range(0, 1000, history.every))
    news = history.news()
    assert news["values"]["cells"] == news["steps"] and news["values"]["late"][0] is None and news["values"]["late"][-1] == 1.5
    history.add(history.steps[-1], {"cells": 7})
    assert history.news() == {"steps": [history.steps[-1]], "values": {"cells": [7], "late": [None]}}


# ----------------------------------------------------------------- the document

def test_only_what_changes_the_start_builds_the_model_again(browser):
    page = browser(make_spec())
    page.ask("step", n=3)
    run = page.synced["info"]["run"]

    def sync(change, **options):
        document = deepcopy(page.document)
        change(document)
        answer = page.ask("sync", document=document, **options)
        page.document = document
        return answer["restarted"], answer["changed"], answer["info"]["step"]

    model = page.document["model"]
    assert model["dynamics"]["operators"][0]["_id"] == "r0"
    assert sync(lambda d: d["model"]["description"].update(title="Another name")) == (False, False, 3)
    assert sync(lambda d: d["studio"].update(notes="n", view={"mode": "flux"})) == (False, False, 3)
    assert sync(lambda d: d["model"]["time"].update(steps=500)) == (False, False, 3)
    assert sync(lambda d: d["model"]["dynamics"]["operators"][0].update(_label="Growth")) == (False, False, 3)
    assert sync(lambda d: d["model"]["state"].update(capacity=None)) == (False, False, 3)
    assert sync(lambda d: d["model"]["dynamics"]["operators"][0]["parameters"].update(birth_rate=0.2)) == (False, True, 3)
    assert sync(lambda d: d["model"]["dynamics"]["operators"][0].update(_muted=True)) == (False, True, 3)
    assert [item["id"] for item in page.ask("sync", document=page.document)["info"]["operators"]] == ["r1"]
    assert sync(lambda d: d["model"]["dynamics"]["operators"].reverse()) == (False, False, 3)  # one rule runs, as before
    assert page.session.run_number == run
    assert sync(lambda d: d["model"]["state"].update(density=0.5)) == (True, False, 0)
    assert page.session.run_number == run + 1
    page.ask("step", n=2)
    assert sync(lambda d: d["model"]["time"].update(seed=99)) == (True, False, 0)
    page.ask("step", n=2)
    assert sync(lambda d: None, restart=True) == (True, False, 0)


def test_a_changed_rule_goes_on_with_the_cells_that_are_there(browser):
    page = browser(make_spec())
    page.ask("step", n=4)
    before = Look(page.session.model.lgca).counts.copy()
    page.document["model"]["dynamics"]["operators"][0]["parameters"]["birth_rate"] = 1.0
    page.ask("sync", document=page.document)
    np.testing.assert_array_equal(Look(page.session.model.lgca).counts, before)
    expected = build_model(make_spec())
    for _ in range(4):
        expected.step()
    expected.reconfigure({"dynamics.operators[0].parameters.birth_rate": 1.0})
    page.ask("step", n=3)
    for _ in range(3):
        expected.step()
    same_state(page.session.model, expected)


def test_a_document_that_fails_leaves_the_running_model_and_names_the_rule(browser):
    page = browser(make_spec())
    page.ask("step", n=2)
    model, good = page.session.model, deepcopy(page.document)

    def fail(change):
        document = deepcopy(good)
        change(document["model"])
        error = page.refused("sync", document=document)
        assert page.session.model is model and model._step >= 2
        assert "dynamics.operators" not in error["message"] and "model." not in error["message"]
        return error

    def rate(value):
        return lambda m: m["dynamics"]["operators"][0]["parameters"].update(death_rate=value)

    assert fail(rate(7.0))["operator"] == "r0"
    assert fail(rate("much"))["operator"] == "r0"
    assert fail(lambda m: m["dynamics"]["operators"][1].update(name="no_such_rule"))["operator"] == "r1"
    assert fail(lambda m: m["dynamics"]["operators"].append(
        {"name": "chemotaxis", "parameters": {"field": "sugar"}, "_id": "new"}))["operator"] == "new"
    assert fail(lambda m: m["state"].update(density=-1))["operator"] is None
    assert fail(lambda m: m["space"].update(dims=[10 ** 5, 10 ** 5]))["operator"] is None
    # a muted rule before the wrong one does not shift the ids
    error = fail(lambda m: (m["dynamics"]["operators"][0].update(_muted=True), m["dynamics"]["operators"][1].update(name="nothing")))
    assert error["operator"] == "r1"
    assert not page.ask("sync", document=good)["restarted"]
    page.ask("step")


def test_warnings_of_rules_reach_the_user_once(browser):
    @interaction(kind="reorientation", families="classical", name="studio_leaky_rule")
    def leaky(state):
        state.remove_cells(0.1)

    def with_rate(document):  # a change of the rules is tried with one step
        changed = deepcopy(document)
        changed["model"]["dynamics"]["operators"].insert(1, {"name": "random_walk", "_id": "r9"})
        return changed

    page = browser(make_spec())
    document = document_from_spec(make_spec(operators=[{"name": "random_walk"}, {"name": "studio_leaky_rule"}]), page.assets)
    with ThreadPoolExecutor(1) as pool:  # as in the server: warnings are attributed to the module that started the thread
        for density in (1.0, 0.5):
            document["model"]["state"]["density"] = density
            assert pool.submit(page.ask, "sync", document=document).result()["restarted"]
            answer = pool.submit(page.ask, "sync", document=with_rate(document)).result()
            (warning,) = answer["warnings"]
            assert warning["operator"] == "r1" and warning["message"].startswith("studio_leaky_rule: a reorientation rule may not")
    page.ask("speed", fps=0)
    page.ask("play")
    until(lambda: page.session.step_number > 5)
    page.ask("pause")
    (notice,) = [message for message in page.messages if message["type"] == "notice"]
    assert notice["level"] == "warning" and notice["operator"] == "r1"


def test_warnings_of_other_threads_are_not_collected():
    import warnings

    def both():
        with collect_warnings() as found:
            warnings.warn("collected", UserWarning, stacklevel=1)
            thread = threading.Thread(target=warnings.warn, args=("mine", UserWarning))
            thread.start()
            thread.join()
        return [str(item) for item in found]

    with pytest.warns(UserWarning, match="mine") as passed_on:
        assert both() == ["collected"]
    assert len(passed_on) == 1


def test_a_step_that_fails_pauses_names_the_rule_and_is_rolled_back(browser):
    @interaction(kind="field", families="classical", name="studio_test_rule")
    def impatient(state):
        if state.step == 3:
            raise ValueError("this rule had enough")

    spec = make_spec(operators=[{"name": "random_walk"}, {"name": "studio_test_rule"}])
    page = browser(spec)
    page.ask("speed", fps=0)
    page.ask("play")
    until(lambda: any(message["type"] == "failed" for message in page.messages))
    failed = next(message for message in page.messages if message["type"] == "failed")
    assert failed == {"type": "failed", "message": "This rule had enough", "operator": "r1", "path": None, "step": 3}
    until(lambda: page.frames[-1]["step"] == 2 and not page.frames[-1]["playing"])
    assert not page.session.playing
    expected = run_model(make_spec(operators=[{"name": "random_walk"}]), showprogress=False)  # the walk alone, ten steps
    error = page.refused("step", n=5)
    assert error["operator"] == "r1" and error["message"].startswith("Step 3 failed")
    page.document["model"]["dynamics"]["operators"][1]["_muted"] = True
    assert not page.ask("sync", document=page.document)["restarted"]
    page.ask("step", n=8)
    same_state(page.session.model, expected)


@pytest.mark.parametrize("text, words, path", [
    ("dynamics.operators[0].terms[1] parameters: unknown plugin parameter(s): aggregation.nonsense; aggregation takes: none",
     "Cue 2: this rule has no settings, but the file gives it 'nonsense'", "terms[1]"),
    ("dynamics.operators[0].parameters unknown plugin parameter(s): x.a, x.b; x takes: c", "no setting 'a' and 'b', only 'c'", "parameters"),
    ("model.state.fields.nodes collides with simulator state or methods", "A field cannot be called 'nodes'", "state.fields.nodes"),
    ("model.state.density must be a finite non-negative scalar, got -1", "The starting density must be a number of at least 0", "state.density"),
    ("density must not exceed the available channel count (6).", "a node has 6 channels", "state.density"),
    (("go-or-grow keeps migrating cells (species 0) in velocity channels and resting cells (species 1) in rest channels; "
      "the state has cells elsewhere"), "This rule keeps the cells of the first type in moving channels", None),
    ("the switching probabilities of each species must sum to at most 1", "probabilities of each cell type must sum", None),
    ("go_or_grow.growth works with one or two species, not 3", "with one or two cell types, not 3", None),
])
def test_errors_of_the_model_say_what_to_do(text, words, path):
    found = explain(ValueError(text), ["r0"])
    assert words in found["message"] and found["path"] == path
    assert not any(word in found["message"] for word in ("terms[", "plugin", "species"))


def test_errors_in_plain_words():
    assert explain(KeyError("no such thing"))["message"] == "No such thing"
    assert explain(ValueError("mine.json is damaged"))["message"] == "mine.json is damaged"
    assert explain(ValueError("r_b must be a number"))["message"] == "r_b must be a number"
    assert explain(ZeroDivisionError("division by zero"))["message"] == "ZeroDivisionError: division by zero"
    found = explain(ValueError("dynamics.operators[1].parameters.beta must be a number"), ["a", "b"])
    assert found == {"message": "Must be a number", "operator": "b", "path": "parameters.beta"} or found["operator"] == "b"


# ------------------------------------------------------------------- the thread

def test_pause_answers_after_the_running_step_and_shows_the_final_state(browser):
    page = browser(make_spec())
    page.ask("speed", fps=0, steps_per_frame=1)
    for _ in range(5):
        page.ask("play")
        until(lambda: page.session.playing and page.session.step_number > len(page.messages) // 50)
        time.sleep(0.02)
        step = page.ask("pause")["step"]
        time.sleep(0.03)
        assert page.session.step_number == step
        until(lambda: page.frames[-1]["step"] == step)  # noqa: B023 - used at once
        assert not page.frames[-1]["playing"]
    assert page.series() == list(range(page.session.step_number + 1))


def _slow_steps(session, seconds):
    step = session.model.step

    def slow():
        time.sleep(seconds)
        step()

    session.model.step = slow


def test_commands_wait_for_one_step_at_most(browser):
    page = browser(make_spec())
    _slow_steps(page.session, 0.1)
    page.ask("speed", fps=30, steps_per_frame=10_000)
    page.ask("play")
    time.sleep(0.05)
    waits = []
    for _ in range(5):
        start = time.monotonic()
        page.ask("inspect", node=0)
        waits.append(time.monotonic() - start)
    start = time.monotonic()
    page.ask("pause")
    waits.append(time.monotonic() - start)
    assert np.median(waits) < 0.5  # a batch would take 1000 seconds


def test_a_pause_ends_a_long_walk_and_a_play_that_waits_behind_it(browser):
    page = browser(make_spec())
    _slow_steps(page.session, 0.01)
    walk = page.session.receive({"id": 1, "type": "step", "n": 100_000})
    play = page.session.receive({"id": 2, "type": "play"})
    pause = page.session.receive({"id": 3, "type": "pause"})  # arrives before the others have run
    for message in (walk, play, pause):
        assert page.session.answer(message)["ok"]
    assert page.session.step_number == 1 and not page.session.playing
    assert page.session.answer(page.session.receive({"id": 4, "type": "step", "n": 5}))["step"] == 6


def test_a_slow_browser_gets_few_frames_and_misses_no_measurement(browser):
    page = browser(make_spec(), slow=True)
    page.session.do_ack({"frame": 1})
    page.ask("speed", fps=0)
    page.ask("play")
    until(lambda: page.session.step_number > 50 and len(page.frames) == 1 + UNDER_WAY)
    step = page.session.step_number
    until(lambda: page.session.step_number > step + 20)
    page.ask("pause")
    assert len(page.frames) == 1 + UNDER_WAY  # the model went on, the frames did not pile up
    page.slow = False
    page.session.do_ack({"frame": page.frames[-1]["frame"]})
    until(lambda: page.frames[-1]["step"] == page.session.step_number)
    assert len(page.frames) == 2 + UNDER_WAY
    assert page.series() == list(range(page.session.step_number + 1))


def test_a_lost_connection_goes_on_and_the_browser_gets_the_whole_run(browser):
    page = browser(make_spec())
    page.ask("speed", fps=0)
    page.ask("play")
    page.session.detach()
    seen, step = len(page.frames), page.session.step_number
    until(lambda: page.session.step_number > step + 5)
    assert len(page.frames) == seen
    page.frames.clear()
    page.session.attach(page.receive)
    time.sleep(0.02)
    assert not page.frames  # not before the browser knows the model
    assert not page.ask("sync", document=page.document)["restarted"]
    page.ask("pause")
    until(lambda: page.frames[-1]["step"] == page.session.step_number)
    assert page.series() == list(range(page.session.step_number + 1))


def test_a_run_that_nobody_watches_pauses(browser, monkeypatch):
    monkeypatch.setattr("lgca.studio.session.UNWATCHED", 0.05)
    page = browser(make_spec())
    page.ask("speed", fps=0)
    page.ask("play")
    page.session.detach()
    until(lambda: not page.session.playing)
    page.session.attach(page.receive)
    assert any(message["type"] == "notice" and "paused at step" in message["message"] for message in page.messages)


def test_commands_from_several_threads(browser):
    page = browser(make_spec())
    page.ask("speed", fps=0)
    documents = []
    for rate in (0.0, 0.1, 0.2):
        for density in (0.5, 1.0):
            document = deepcopy(page.document)
            document["model"]["dynamics"]["operators"][0]["parameters"]["birth_rate"] = rate
            document["model"]["state"]["density"] = density
            documents.append(document)
    errors, end = [], time.monotonic() + 1.5

    def worker(number):
        rng = np.random.default_rng(number)
        try:
            while time.monotonic() < end:
                kind = rng.choice(["play", "pause", "sync", "step", "reset", "paint", "inspect", "snapshot", "speed"])
                fields = {"sync": {"document": documents[rng.integers(len(documents))]}, "step": {"n": 3}, "inspect": {"node": 2},
                          "paint": {"tool": "add", "nodes": [1, 2]}, "speed": {"fps": int(rng.choice([0, 200]))}}.get(kind, {})
                answer = page.session.answer({"id": number, "type": str(kind), **fields})
                if not answer["ok"]:
                    errors.append((kind, answer))
        except Exception as exc:  # noqa: BLE001 - a thread cannot fail the test by itself
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(number,)) for number in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30)
        assert not thread.is_alive()
    assert not errors and page.session.thread.is_alive() and page.session.waiting == 0
    step = page.ask("pause")["step"]
    until(lambda: (page.frames[-1]["step"], page.frames[-1]["run"]) == (step, page.session.run_number))
    assert not any(message["type"] in ("failed", "notice") for message in page.messages)


# --------------------------------------------------------- painting and snapshots

@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("geometry", DIMS)
def test_painted_cells_are_cells_like_the_others(browser, family, geometry):
    page = browser(make_spec(family, geometry, density=0.0))
    K = page.synced["info"]["K"]
    added = page.ask("paint", tool="add", nodes=[0, 3, 3], species=0, channels="all", amount=2)["changed"]
    assert added == 4
    counts = page.frames[-1]["data"]["counts"].reshape(-1, K)
    assert counts[0].sum() == counts[3].sum() == 2 and counts.sum() == 4
    assert page.ask("paint", tool="add", nodes=[5], channels="rest", amount=1)["changed"] == 1
    assert page.frames[-1]["data"]["counts"].reshape(-1, K)[5].tolist() == [0] * (K - 1) + [1]
    assert page.frames[-1]["series"] == {**page.frames[-1]["series"], "steps": [0]}
    if page.synced["info"]["identity_based"]:
        cells = page.ask("inspect", node=0)["cells"]
        assert len({cell["label"] for cell in cells}) == 2 and all(cell["traits"]["kappa"] == 2.0 for cell in cells)
    page.ask("step", n=5)
    page.ask("paint", tool="erase", nodes=list(range(int(np.prod(DIMS[geometry])))), species=None)
    assert page.frames[-1]["data"]["counts"].sum() == 0
    page.ask("step", n=2)


@pytest.mark.parametrize("family", FAMILIES)
def test_a_full_node_takes_no_more_cells_with_volume_exclusion(browser, family):
    page = browser(make_spec(family, density=0.0))
    K = page.synced["info"]["K"]
    changed = page.ask("paint", tool="add", nodes=[4], amount=K + 3)["changed"]
    assert changed == (K if page.synced["info"]["volume_exclusion"] else K + 3)
    assert page.ask("paint", tool="erase", nodes=[4], amount=2)["changed"] == 2
    assert page.frames[-1]["data"]["counts"].sum() == changed - 2


def test_painting_one_species_and_fields(browser):
    fields = {"oxygen": np.zeros((6, 5)), "way": np.zeros((6, 5, 2))}
    page = browser(make_spec(density=0.0, n_species=2, fields=fields))
    page.ask("subscribe", fields=["oxygen", "way"])
    page.ask("paint", tool="add", nodes=[7], species=1, amount=3)
    page.ask("paint", tool="add", nodes=[7], species=0, amount=1)
    assert page.ask("inspect", node=7)["channels"][1] == page.frames[-1]["data"]["counts"][1, 2, 1].tolist()
    page.ask("paint", tool="erase", nodes=[7], species=1)
    assert page.frames[-1]["data"]["counts"][1, 2].sum(axis=-1).tolist() == [1, 0]
    page.ask("paint", tool="field", nodes=[7, 8], field="oxygen", value=0.5)
    page.ask("paint", tool="field", nodes=[7], field="way", value=[1, 0])
    assert page.frames[-1]["data"]["field:oxygen"].sum() == 1.0 and page.frames[-1]["data"]["field:way"][1, 2].tolist() == [1, 0]
    assert page.ask("inspect", node=7)["fields"] == {"oxygen": 0.5, "way": [1.0, 0.0]}
    for wrong in ({"tool": "add", "nodes": [30]}, {"tool": "add", "nodes": [1], "species": 2}, {"tool": "spray", "nodes": [1]},
                  {"tool": "field", "nodes": [1], "field": "sugar", "value": 1}, {"tool": "field", "nodes": [1], "field": "way", "value": 1},
                  {"tool": "field", "nodes": [1], "field": "oxygen", "value": None}):
        assert page.refused("paint", **wrong)["message"]


@pytest.mark.parametrize("n_species", [1, 2])
@pytest.mark.parametrize("family", FAMILIES)
def test_a_drawing_becomes_the_start_of_the_document(browser, family, n_species):
    if n_species > 1 and FAMILIES[family].get("identity_based"):
        pytest.skip("identity-based models have one species")
    page = browser(make_spec(family, density=0.0, n_species=n_species, fields={"oxygen": np.zeros((6, 5)), "way": np.zeros((6, 5, 2))}))
    page.ask("subscribe", fields=["oxygen", "way"])
    page.ask("paint", tool="add", nodes=[0, 8, 8, 29], amount=3, species=n_species - 1, fresh=True)
    page.ask("paint", tool="field", nodes=[7], field="oxygen", value=0.1)
    page.ask("paint", tool="field", nodes=[7], field="way", value=[1, -2])
    drawn = page.frames[-1]["data"]
    taken = page.ask("capture", cells=True, fields=["oxygen", "way"])
    assert taken["count"] == drawn["counts"].sum() == 9 and taken["step"] == 0
    state = page.document["model"]["state"]
    state.update(nodes=taken["nodes"], density=None, initializer=None)
    state["fields"].update(taken["fields"])
    page.ask("step", n=3)
    assert page.ask("sync", document=page.document)["restarted"]
    again = page.frames[-1]
    assert again["step"] == 0 and np.array_equal(again["data"]["counts"], drawn["counts"])
    assert np.array_equal(again["data"]["field:way"], drawn["field:way"]) and page.assets.get(taken["fields"]["oxygen"])[1, 2] == 0.1
    page.ask("step", n=2)
    assert page.ask("capture", cells=False)["nodes"] is None


def test_fresh_paint_leaves_the_random_numbers_of_the_model_alone(browser):
    page = browser(make_spec(density=0.0))
    before = page.session.model.lgca.rng.bit_generator.state
    seen = set()
    for _ in range(12):  # the model is built anew after every stroke of a drawing: the channels still differ
        page.ask("reset")
        page.ask("paint", tool="add", nodes=[7], fresh=True)
        seen.add(int(np.flatnonzero(page.frames[-1]["data"]["counts"][1, 2, 0])[0]))
    assert len(seen) > 1 and page.session.model.lgca.rng.bit_generator.state == before


def _snapshot_spec(family):
    operators = [{"name": "birth_death", "parameters": {"birth_rate": 0.2, "death_rate": 0.1}}, {"name": "random_walk"},
                 PDESpec(field="oxygen", diffusion=0.5, decay=0.1, solver="implicit")]
    return make_spec(family, fields={"oxygen": np.linspace(0, 1, 30).reshape(6, 5)}, operators=operators)


@pytest.mark.parametrize("family", FAMILIES)
def test_a_restored_state_goes_on_exactly_as_before(browser, family):
    page = browser(_snapshot_spec(family))
    page.ask("step", n=4)
    kept = page.ask("snapshot")
    page.ask("step", n=6)
    expected, values = _copy_model(page.session.model), page.session.history.copy()
    run = page.session.run_number
    for _ in range(2):  # a snapshot can be used again
        page.ask("paint", tool="erase", nodes=list(range(10)), species=None)
        page.frames.clear()
        answer = page.ask("restore", snapshot=kept["snapshot"])
        assert answer["step"] == 4 and page.frames[-1]["step"] == 4 and page.series() == [0, 1, 2, 3, 4]
        page.ask("step", n=6)
        same_state(page.session.model, expected)
        assert page.session.history.values == values.values
    assert page.session.run_number == run + 2


def test_snapshots_are_limited_and_keep_the_present_rules(browser):
    page = browser(make_spec())
    names = [page.ask("snapshot")["snapshot"] for _ in range(22)]
    assert page.refused("restore", snapshot=names[0])["message"]
    left = page.ask("snapshot", forget=[names[5], "unknown"])["snapshots"]
    assert [one["snapshot"] for one in left[:-1]] == [name for name in names[2:] if name != names[5]] and left[-1]["snapshot"] not in names
    page.document["model"]["dynamics"]["operators"][0]["parameters"].update(birth_rate=0.0, death_rate=1.0)
    page.ask("sync", document=page.document)
    page.ask("restore", snapshot=names[-1])
    page.ask("step")
    assert page.frames[-1]["series"]["values"]["cells"] == [0]
    page.document["model"]["space"]["dims"] = [7, 7]
    page.ask("sync", document=page.document)
    assert "another lattice" in page.refused("restore", snapshot=names[-1])["message"]


def test_states_of_large_models_take_bounded_memory(browser, monkeypatch):
    page = browser(make_spec())
    kept = page.ask("snapshot", keep=True)["snapshot"]
    size = page.session.snapshots[kept]["bytes"]
    assert size > 6 * 5 * 5
    monkeypatch.setattr("lgca.studio.session.MAX_SNAPSHOT_BYTES", 2.5 * size)
    names = [page.ask("snapshot")["snapshot"] for _ in range(4)]
    assert list(page.session.snapshots) == [kept, *names[-2:]]
    monkeypatch.setattr("lgca.studio.session.MAX_SNAPSHOT_BYTES", 0)
    assert page.ask("snapshot")["snapshots"][0]["snapshot"] == kept and len(page.session.snapshots) == 2


# ---------------------------------------------------------------- anatomy, files

def test_anatomy_takes_the_next_step_apart_without_taking_it(browser):
    page = browser(_snapshot_spec("nove"))
    page.ask("step", n=3)
    before = _copy_model(page.session.model)
    stages = page.ask("anatomy")["stages"]
    same_state(page.session.model, before)
    assert [stage["operator"] for stage in stages] == [None, *page.session.ids, None]
    import base64

    counts = [np.frombuffer(base64.b64decode(stage["counts"]), stage["dtype"]).reshape(stage["shape"]) for stage in stages]
    np.testing.assert_array_equal(counts[0], Look(before.lgca).counts)
    page.ask("step")
    np.testing.assert_array_equal(counts[-1], Look(page.session.model.lgca).counts)
    for one, other, stage in zip(counts, counts[1:], stages[1:]):
        changed = np.flatnonzero((one != other).any(axis=(-2, -1)))
        assert stage["changed"] == changed.tolist()


def test_anatomy_of_combined_cues_and_of_individuals(browser):
    cues = [{"name": "polar_alignment", "beta": 2.0}, {"name": "aggregation", "beta": 1.0}]
    page = browser()
    page.document = document_from_spec(make_spec("ib"), page.assets)
    page.document["model"]["dynamics"]["operators"] = [{"type": "reorientation", "terms": cues, "_id": "x"}]
    page.ask("sync", document=page.document)
    stages = page.ask("anatomy")["stages"]
    assert [stage["operator"] for stage in stages] == [None, "x", None] and len(stages[1]["changed"]) > 0


def test_files_of_a_run(browser):
    import pandas as pd

    page = browser(make_spec("ib", fields={"oxygen": np.ones((6, 5))}))
    page.ask("record", on=True, every=2)
    page.ask("step", n=4)
    page.document["model"]["dynamics"]["operators"][0]["parameters"]["birth_rate"] = 0.3
    page.ask("sync", document=page.document)
    page.ask("step", n=2)
    assert page.ask("record", on=False)["recorded"] == 4
    text = page.session.timeseries_csv()
    assert "changed at step 4" in text and "birth_rate: 0.1 -> 0.3" in text and "seed 3" in text
    table = pd.read_csv(io.StringIO(text), comment="#")
    assert table["step"].tolist() == list(range(7)) and table["field:oxygen"].eq(1).all()

    state = page.session.state_arrays()
    assert state["step"] == 6 and json.loads(str(state["model"]))["model"]["space"]["geometry"] == "square"
    again = build_model(make_spec("ib", density=None, nodes=state["nodes"], traits={"kappa": state["trait_kappa"]}))
    np.testing.assert_array_equal(Look(again.lgca).counts, state["counts"])
    np.testing.assert_array_equal(np.sort(LatticeState(again.lgca).cells["kappa"]), np.sort(state["trait_kappa"]))

    recording = page.session.recording_arrays()
    assert recording["steps"].tolist() == [0, 2, 4, 6] and recording["counts"].shape == (4, 6, 5, 1, 5)
    np.testing.assert_array_equal(recording["counts"][-1], state["counts"])


def test_a_recording_ends_at_its_limit(browser):
    page = browser(make_spec("nove"))
    page.ask("record", on=True)
    page.session.recording.limit = 1000
    page.ask("step", n=20)
    assert any(message["type"] == "notice" and "full" in message["message"] for message in page.messages)
    assert page.messages[-1]["recording"] is False
    assert len(page.session.recording_arrays()["steps"]) == 1000 // (6 * 5 * 5)


def test_a_recording_tells_the_model_that_was_recorded(browser):
    """It can still be saved when another run has begun."""
    page = browser(make_spec())
    page.ask("record", on=True)
    page.ask("step", n=2)
    page.ask("record", on=False)
    page.ask("reset", seed=5)
    recording = page.session.recording_arrays()
    assert recording["seed"] == 3 and json.loads(str(recording["model"]))["model"]["time"]["seed"] == 3


def test_a_new_seed_and_the_same_one(browser):
    page = browser(make_spec())
    first = page.frames[-1]["data"]["counts"]
    page.ask("step", n=3)
    assert page.ask("reset")["info"]["seed"] == 3
    np.testing.assert_array_equal(page.frames[-1]["data"]["counts"], first)
    seed = page.ask("reset", seed="new")["info"]["seed"]
    assert seed != 3 and not np.array_equal(page.frames[-1]["data"]["counts"], first)
    page.document["model"]["time"]["seed"] = seed  # the page writes it into the document
    assert not page.ask("sync", document=page.document)["restarted"]
    assert page.ask("reset", seed=5)["info"]["seed"] == 5


def test_one_node_in_detail():
    model = build_model(make_spec("nove_ib", density=3.0))
    look = Look(model.lgca)
    node = int(np.argmax(look.counts.sum(axis=(-2, -1))))
    answer = inspect(model.lgca, node)
    assert len(answer["cells"]) == answer["total"] == sum(answer["channels"][0]) > 0
    density = look.counts.sum(axis=(-2, -1))
    assert answer["neighbours"] == look.state.neighbor_sum(density).ravel()[node]
    with pytest.raises(ValueError, match="nodes 0 to 29"):
        inspect(model.lgca, 30)
