"""biolgca Studio: a run, a sweep and the command through the server, which answers nobody else."""

import asyncio
import csv
import io
import json
import time
import urllib.error
import urllib.request

import numpy as np
import pytest

pytest.importorskip("tornado", reason='needs tornado, pip install "biolgca[gui]"')

import tornado.httpclient
import tornado.websocket

from lgca.cli import main
from lgca.examples import get_example_spec
from lgca.model import save_model_spec
from lgca.studio.server import Running
from lgca.studio.sweeps import with_value

pytestmark = pytest.mark.needs_threads
TOKEN = "a-secret"


@pytest.fixture(autouse=True)
def few_workers(monkeypatch):
    monkeypatch.setattr("lgca.studio.sweeps.MAX_WORKERS", 2)


@pytest.fixture(scope="module")
def studio():
    running = Running(port=0, token=TOKEN).start()
    yield running
    running.stop()
    assert not running._thread.is_alive()


def ask(running, path, body=None, *, method=None, headers=None, token=TOKEN):
    """``(status, headers, body)`` of a request; JSON is read."""
    data = body if body is None or isinstance(body, bytes) else json.dumps(body).encode()
    request = urllib.request.Request(f"http://127.0.0.1:{running.port}{path}", data=data, method=method,
                                     headers={**({"Authorization": f"token {token}"} if token else {}), **(headers or {})})
    try:
        with urllib.request.urlopen(request, timeout=60) as answer:
            status, found, content = answer.status, answer.headers, answer.read()
    except urllib.error.HTTPError as exc:
        status, found, content = exc.code, exc.headers, exc.read()
    if found.get_content_type() == "application/json" and "Content-Disposition" not in found:
        content = json.loads(content, parse_constant=lambda name: pytest.fail(f"{name} in JSON"))
    return status, found, content


class Page:
    """A WebSocket client: frames are acknowledged, answers awaited by their id."""

    def __init__(self, running, session="abc", **headers):
        self.url = f"ws://127.0.0.1:{running.port}/ws?session={session}"
        self.headers = {"Authorization": f"token {TOKEN}", **headers}
        self.frames, self.messages, self.answers, self.number = [], [], {}, 0

    async def __aenter__(self):
        self.socket = await tornado.websocket.websocket_connect(tornado.httpclient.HTTPRequest(self.url, headers=self.headers))
        self.reader = asyncio.create_task(self._read())
        return self

    async def __aexit__(self, *exc):
        self.socket.close()
        await self.reader

    async def _read(self):
        while (message := await self.socket.read_message()) is not None:
            if isinstance(message, bytes):
                header = json.loads(message[4:4 + int.from_bytes(message[:4], "little")])
                self.frames.append(header)
                await self.socket.write_message(json.dumps({"type": "ack", "frame": header["frame"]}))
            else:
                message = json.loads(message)
                self.answers.setdefault(message["re"], message) if "re" in message else self.messages.append(message)

    def send(self, kind, **fields):
        self.number += 1
        self.socket.write_message(json.dumps({"id": self.number, "type": kind, **fields}))
        return self.number

    async def ask(self, kind, **fields):
        number = self.send(kind, **fields)
        await self.until(lambda: number in self.answers)
        return self.answers[number]

    async def until(self, condition, seconds=20):
        end = time.monotonic() + seconds
        while not condition():
            assert time.monotonic() < end, "timed out"
            await asyncio.sleep(0.005)


def small_document(running, **state):
    status, _, document = ask(running, "/api/start")
    assert status == 200
    document["model"]["space"]["dims"] = [8, 8]
    document["model"]["state"].update(state)
    return document


def test_only_requests_with_the_token_are_answered(studio):
    for path in ("/", "/api/catalogue", "/api/start", "/static/js/main.js", "/ws?session=a", "/api/session/abc/state.npz"):
        for options in ({"token": None}, {"token": "wrong"}, {"token": None, "headers": {"Cookie": f"{studio.studio.cookie}=wrong"}}):
            status, _, body = ask(studio, path, **options)
            assert status == 403 and TOKEN not in str(body), path
    assert ask(studio, f"/api/start?token={TOKEN}", token=None)[0] == 200
    assert ask(studio, "/api/start", token=None, headers={"Cookie": f"{studio.studio.cookie}={TOKEN}"})[0] == 200


@pytest.mark.parametrize("headers", [
    {"Host": "evil.example"}, {"Host": "evil.example:8765"}, {"Host": "127.0.0.1.evil.example:8765"}, {"Host": "localhost@evil.example"},
    {"Origin": "http://evil.example"}, {"Origin": "null"}, {"Origin": "http://localhost:1"}])
def test_other_pages_and_rebound_names_are_refused(studio, headers):
    for path in ("/api/start", "/", "/static/js/main.js", "/ws?session=a"):
        assert ask(studio, path, headers=headers)[0] in (400, 403)  # 400: tornado itself refuses a malformed name

    async def connect():
        with pytest.raises(tornado.httpclient.HTTPClientError, match="40[03]"):
            await tornado.websocket.websocket_connect(tornado.httpclient.HTTPRequest(
                f"ws://127.0.0.1:{studio.port}/ws?session=x", headers={"Authorization": f"token {TOKEN}", **headers}))

    asyncio.run(connect())
    assert "x" not in studio.studio.sessions


def test_static_files_stay_in_their_folder(studio):
    status, headers, _ = ask(studio, "/static/js/main.js")
    assert status == 200 and headers.get_content_type() == "text/javascript"
    for path in ("/static/../server.py", "/static/%2e%2e/server.py", "/static//etc/passwd", "/static/js/../../session.py", "/static/nothing.js"):
        assert ask(studio, path)[0] in (403, 404), path


def test_a_run_over_the_websocket(studio):
    document = small_document(studio)

    async def run():
        async with Page(studio, "run1", Origin=f"http://127.0.0.1:{studio.port}") as page:
            refused = await page.ask("play")
            assert not refused["ok"] and "no model" in refused["error"]["message"]
            answer = await page.ask("sync", document=document)
            assert answer["ok"] and answer["restarted"] and answer["info"]["dims"] == [8, 8]
            await page.ask("speed", fps=0)
            await page.ask("play")
            await page.until(lambda: len(page.frames) > 5)
            step = (await page.ask("pause"))["step"]
            await page.until(lambda: page.frames[-1]["step"] == step)
            assert any(message["type"] == "status" and message["playing"] for message in page.messages)
            wrong = json.loads(json.dumps(document))
            wrong["model"]["dynamics"]["operators"][0]["name"] = "no_such_rule"
            refused = await page.ask("sync", document=wrong)
            assert refused["error"]["operator"] == document["model"]["dynamics"]["operators"][0]["_id"]
            assert (await page.ask("nonsense"))["ok"] is False
            await page.socket.write_message("not json")
            await page.until(lambda: any("does not understand" in message.get("message", "") for message in page.messages))
        return step

    step = asyncio.run(run())
    status, headers, text = ask(studio, "/api/session/run1/timeseries.csv")
    assert status == 200 and "attachment" in headers["Content-Disposition"] and len(text.decode().splitlines()) > step
    status, _, data = ask(studio, "/api/session/run1/state.npz")
    with np.load(io.BytesIO(data), allow_pickle=False) as state:
        assert state["step"] == step and state["nodes"].shape[:2] == (8, 8)
    assert ask(studio, "/api/session/run1/recording.npz")[2]["error"]["message"].startswith("Nothing was recorded")

    async def come_back():  # the model is still there, and all that was measured
        async with Page(studio, "run1") as page:
            answer = await page.ask("sync", document=document)
            assert not answer["restarted"] and answer["info"]["step"] == step
            await page.until(lambda: page.frames)
            steps = page.frames[0]["series"]["steps"]  # thinned out if there were very many
            assert (steps[0], steps[-1]) == (0, step) and steps == sorted(set(steps))
            await page.ask("record", on=True)
            await page.ask("step", n=3)

    asyncio.run(come_back())
    with np.load(io.BytesIO(ask(studio, "/api/session/run1/recording.npz")[2]), allow_pickle=False) as recording:
        assert recording["steps"].tolist() == list(range(step, step + 4)) and recording["counts"].shape[1:3] == (8, 8)
        assert json.loads(str(recording["model"]))["model"]["space"]["dims"] == [8, 8]


@pytest.mark.needs_processes
def test_a_sweep_runs_in_the_background(studio):
    from lgca.studio.frames import measure
    from lgca.studio.sweeps import MAX_RUNS

    document = small_document(studio)
    rule = document["model"]["dynamics"]["operators"][0]["_id"]
    request = {"document": document, "changes": {f"{rule}.parameters.beta": [0.0, 4.0], "state.density": [0.5, 1.0]}, "seeds": 2, "steps": 12,
               "measure": ["alignment", "cells"]}
    for wrong in ({"changes": {}}, {"changes": {"nowhere.x": [1]}}, {"changes": {"state.density": []}}, {"seeds": MAX_RUNS}):
        status, _, answer = ask(studio, "/api/sweep", {**request, **wrong})
        assert status == 400 and answer["error"]["message"]
    status, _, job = ask(studio, "/api/sweep", request)
    assert status == 200 and job["state"] == "running" and job["total"] == 8
    assert ask(studio, "/api/sweep", request)[0] == 409
    end = time.monotonic() + 100
    while (job := ask(studio, f"/api/sweep/{job['id']}")[2])["state"] == "running":
        assert time.monotonic() < end
        time.sleep(0.1)
    assert job["state"] == "done" and job["done"] == 8 and job["failed"] == 0, job
    assert {(tuple(row["values"]), row["seed"]) for row in job["rows"]} == {
        ((beta, density), document["model"]["time"]["seed"] + k) for beta in (0.0, 4.0) for density in (0.5, 1.0) for k in (0, 1)}

    # the same run by hand
    from dataclasses import replace

    from lgca.studio.documents import spec_from_document
    from lgca.studio.replay import core_version, replay

    row = next(row for row in job["rows"] if row["values"] == [4.0, 1.0])
    changed = with_value(with_value(document, f"{rule}.parameters.beta", 4.0), "state.density", 1.0)
    changed["model"]["time"]["seed"] = row["seed"]
    spec = spec_from_document(changed, studio.studio.assets)[0]
    result = replay(replace(spec, time=replace(spec.time, steps=12)), backend="fast" if core_version() else "numpy", showprogress=False)
    values = measure(result.lgca)
    assert row["results"] == {"alignment": pytest.approx(values["alignment"]), "cells": values["cells"]}
    assert row["result"] == row["results"]["alignment"]

    table = list(csv.DictReader(io.StringIO(ask(studio, f"/api/sweep/{job['id']}.csv")[2].decode())))
    assert list(table[0])[1:] == ["state.density", "seed", "steps", "alignment", "cells", "backend", "biolgca"] and len(table) == 8
    engine = f"lgca_core {core_version()}" if core_version() else f"numpy {np.__version__}"
    for line, row in zip(table, job["rows"]):  # numbers in full
        assert [float(line[name]) for name in list(table[0])[:5]] == [*row["values"], row["seed"], 12, row["results"]["alignment"]]
        assert line["backend"] == row["backend"] == engine


def test_the_command_starts_the_interface(tmp_path, monkeypatch, capsys):
    path = save_model_spec(get_example_spec("alignment"), tmp_path / "mine.json")
    seen = []

    async def interrupted(self, ready=None):  # Ctrl+C as soon as the server is there
        seen.append(self)
        for one in self.sockets:
            one.close()
        raise KeyboardInterrupt

    monkeypatch.setattr(Running, "main", interrupted)
    assert main(["studio", str(path), "--port", "0", "--token", "mine", "--no-browser"]) == 0
    printed = capsys.readouterr().out
    assert "token=mine" in printed and "stopped" in printed and len(seen) == 1
