"""biolgca Studio: the server, as the page and as others see it."""

import asyncio
import importlib
import io
import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import tomllib
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("tornado", reason='needs tornado, pip install "biolgca[gui]"')

import tornado.httpclient
import tornado.websocket

from lgca.examples import get_example_spec
from lgca.model import save_model_spec
from lgca.studio import launch, server
from lgca.studio.documents import AssetStore, document_from_spec
from lgca.studio.server import Running, bind, tunnel
from lgca.studio.sweeps import with_value

pytestmark = pytest.mark.needs_threads
ROOT = Path(__file__).resolve().parents[1]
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


# ------------------------------------------------------------------ who may ask

def test_only_requests_with_the_token_are_answered(studio):
    for path in ("/", "/api/catalogue", "/api/start", "/static/js/main.js", "/ws?session=a", "/api/session/abc/state.npz"):
        for options in ({"token": None}, {"token": "wrong"}, {"token": None, "headers": {"Cookie": f"{studio.studio.cookie}=wrong"}}):
            status, _, body = ask(studio, path, **options)
            assert status == 403 and TOKEN not in str(body), path
    assert ask(studio, f"/api/start?token={TOKEN}", token=None)[0] == 200
    assert ask(studio, "/api/start", token=None, headers={"Cookie": f"{studio.studio.cookie}={TOKEN}"})[0] == 200


def test_strangers_cannot_fill_the_memory(studio):
    for token, answer in (("wrong", b"HTTP/1.1 400"), (TOKEN, b"")):  # refused at once, or waiting for the rest
        with socket.create_connection(("127.0.0.1", studio.port), timeout=1) as connection:
            connection.sendall(f"POST /api/open HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: token {token}\r\n"
                               "Content-Length: 200000000\r\n\r\n".encode() + bytes(1000))
            try:
                assert connection.recv(1000).startswith(answer) and answer
            except TimeoutError:
                assert not answer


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


@pytest.mark.parametrize("host", ["localhost:9999", "127.0.0.1:1234", "[::1]:8765", "localhost", "LOCALHOST:1"])
def test_the_port_may_be_that_of_a_tunnel(studio, host):
    assert ask(studio, "/api/start", headers={"Host": host, "Origin": f"http://{host}"})[0] == 200


def test_the_page_allows_only_its_own_files(studio):
    status, headers, body = ask(studio, f"/?token={TOKEN}", token=None)
    assert status == 200 and b"importmap" in body
    policy = headers["Content-Security-Policy"]
    assert re.search(r"script-src 'self' 'sha256-[\w+/=]+';", policy) and "unsafe-eval" not in policy
    cookie = headers["Set-Cookie"]
    assert cookie.startswith(f"{studio.studio.cookie}={TOKEN}") and "HttpOnly" in cookie and "SameSite=Strict" in cookie


def test_static_files_stay_in_their_folder(studio):
    status, headers, _ = ask(studio, "/static/js/main.js")
    assert status == 200 and headers.get_content_type() == "text/javascript"
    for path in ("/static/../server.py", "/static/%2e%2e/server.py", "/static//etc/passwd", "/static/js/../../session.py", "/static/nothing.js"):
        assert ask(studio, path)[0] in (403, 404), path


def test_files_of_the_page_are_kept_until_they_change(studio, tmp_path, monkeypatch):
    monkeypatch.setattr(server, "STATIC", tmp_path)
    for name, text in {"index.html": '<script type="importmap">{"imports": {"lib": "/static/lib.mjs"}}</script>'
                                     '<link href="/static/a.css"><script type="module" src="/static/js/main.js"></script>',
                       "lib.mjs": "", "a.css": "", "js/main.js": "import {\n  b } from './sub/b.js';", "js/sub/b.js": "import '../c.js'",
                       "js/c.js": "import('./later.js')", "js/later.js": ""}.items():
        (tmp_path / name).parent.mkdir(exist_ok=True, parents=True)
        (tmp_path / name).write_text(text)
    page = server._page()
    imports = json.loads(re.search(r'importmap">(.*?)</script>', page)[1])["imports"]
    assert set(imports) == {"lib", *(f"/static/js/{name}.js" for name in ("main", "sub/b", "c", "later"))}
    first = re.findall(r'modulepreload" href="([^"]+)"', page)
    assert first == [imports[name] for name in ("lib", "/static/js/main.js", "/static/js/sub/b.js", "/static/js/c.js")]
    assert f'src="{imports["/static/js/main.js"]}"' in page and re.search(r'href="/static/a.css\?v=\w{16}"', page)
    (tmp_path / "js" / "c.js").write_text("changed")
    assert imports["/static/js/c.js"] not in server._page() and imports["/static/js/main.js"] in server._page()


def test_static_files_are_answered_with_their_version(studio):
    address = server._address("js/main.js")
    _, headers, _ = ask(studio, address)
    assert "immutable" in headers["Cache-Control"]
    for other in ("/static/js/main.js", "/static/js/main.js?v=0123456789abcdef"):  # that of a page from before an update
        assert ask(studio, other)[1]["Cache-Control"] == "no-cache"
    assert ask(studio, "/static/js/main.js", headers={"If-None-Match": headers["Etag"]})[0] == 304


@pytest.mark.parametrize("path", ["/api/export/python", "/api/export/project", "/api/export/model", "/api/blocks/check",
                                  "/api/operators/describe", "/api/network", "/api/sweep", "/api/open?name=a.json"])
@pytest.mark.parametrize("body", [b"[" * 100_000, b'{"a":' * 100_000 + b"1" + b"}" * 100_000, b"null", b"[1]", b'{"model": 3}',
                                  b'{"model": {"space": null}}', b'{"document": "x"}',
                                  b'{"model": {"dynamics": {"operators": [1]}}, "document": {"model": {"dynamics": {"operators": 7}}}}'],
                         ids=lambda body: body[:12].decode())  # pytest puts the name into the environment: Windows limits its length
def test_nonsense_is_refused_with_a_message(studio, path, body):
    status, _, answer = ask(studio, path, body)
    assert status in (200, 400) and (status == 200 or answer["error"]["message"])
    assert "Traceback" not in str(answer) and "object has no attribute" not in str(answer)


def test_a_lattice_that_does_not_fit_is_refused_before_it_is_made(studio):
    document = small_document(studio)
    document["model"]["space"]["dims"] = [100_000, 100_000]
    for path, body in (("/api/export/python", document), ("/api/export/model", document),
                       ("/api/sweep", {"document": document, "changes": {"state.density": [0.1]}, "seeds": 1})):
        status, _, answer = ask(studio, path, body)
        assert status == 400 and "too large to watch" in answer["error"]["message"] and answer["error"]["path"] == "space.dims"


@pytest.mark.parametrize("request_", [{"changes": {"state.density": list(range(100_000))}, "seeds": 100_000},
                                      {"changes": {"state.density": [1]}, "seeds": 10 ** 30}])
def test_a_sweep_of_too_many_runs_is_refused_at_once(studio, request_):
    status, _, answer = ask(studio, "/api/sweep", {"document": small_document(studio), **request_})
    assert status == 400 and "at most 5,000" in answer["error"]["message"]


# ------------------------------------------------------------------------- HTTP

def test_catalogue_gallery_and_first_document(studio):
    assert {"rules", "blocks", "geometries"} <= ask(studio, "/api/catalogue")[2].keys()
    entries = ask(studio, "/api/gallery")[2]
    assert entries and all(entry["id"] and entry["title"] for entry in entries)
    document = ask(studio, f"/api/gallery/{urllib.request.quote(entries[0]['id'], safe='')}")[2]
    assert document["format"] == "biolgca-studio" and document["model"]["dynamics"]["operators"][0]["_id"]
    assert ask(studio, "/api/start")[2]["format"] == "biolgca-studio"


def test_errors_are_json_and_say_what_to_do(studio):
    for path, body, expected in (("/api/nothing", None, 404), ("/api/gallery/none", None, 400), ("/api/session/none/state.npz", None, 404),
                                 ("/api/sweep/123", None, 404), ("/api/open?name=a.json", b"not a model", 400),
                                 ("/api/open?name=a.json", b"", 400), ("/api/export/model", b"[1]", 400), ("/api/sweep", b"{", 400)):
        status, _, answer = ask(studio, path, body, method=None if body is None else "POST")
        assert status == expected and answer["error"]["message"], (path, answer)


def test_files_of_the_user_are_opened(studio, tmp_path):
    path = save_model_spec(get_example_spec("go_or_grow"), tmp_path / "mine.json")
    status, _, answer = ask(studio, "/api/open?name=mine.json", path.read_bytes())  # its arrays are in another file
    assert status == 400 and answer["error"]["message"].startswith("“mine.json”")
    path = save_model_spec(get_example_spec("go_or_grow"), path, max_inline_array=None)
    status, _, document = ask(studio, "/api/open?name=mine.json", path.read_bytes())
    assert status == 200 and document["model"]["description"]["title"] == get_example_spec("go_or_grow").description.title
    rules = document["model"]["dynamics"]["operators"]
    described = ask(studio, "/api/operators/describe", {"document": document})[2]
    assert [one["id"] for one in described] == [rule["_id"] for rule in rules] and all(one["summary"] for one in described)
    found = ask(studio, "/api/network", {"document": document})[2]
    assert [node["id"] for node in found["nodes"]] == ["cells:0"] and found["nodes"][0]["does"]
    again = ask(studio, "/api/open?name=mine.biolgca.json", document)  # a project
    assert again[0] == 200 and again[2]["model"]["dynamics"] == document["model"]["dynamics"]


def test_a_program_of_blocks_is_checked(studio):
    document = ask(studio, "/api/start")[2]
    program = [{"block": "die", "species": None, "channels": "all", "p": {"block": "parameter", "name": "r_d"}}]
    request = {"kind": "rule", "program": program, "values": {"r_d": 0.1}, "document": document}
    good = ask(studio, "/api/blocks/check", request)[2]
    assert good["ok"] and good["operator"] == "blocks.birth_death" and good["text"] and good["python"]
    bad = ask(studio, "/api/blocks/check", {**request, "program": [{"block": "no_such_block"}]})
    assert bad[0] == 200 and not bad[2]["ok"] and bad[2]["issues"][0]["message"]


def test_files_are_exported_with_safe_names(studio, monkeypatch):
    seen = []

    def model_file(document, assets):
        seen.append((document, assets))
        return '../a "strange"\r\nname.json', b"content"

    monkeypatch.setattr("lgca.studio.export.model_file", model_file)
    status, headers, content = ask(studio, "/api/export/model", {"model": {}})
    assert status == 200 and content == b"content" and seen == [({"model": {}}, studio.studio.assets)]
    name = headers.get_filename()
    assert name.endswith("name.json") and not set(name) & set('/\\"\r\n') and "attachment" in headers["Content-Disposition"]
    assert ask(studio, "/api/export/anything", {"model": {}})[0] == 404


# -------------------------------------------------------------------- WebSocket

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
            assert page.frames[0]["series"]["steps"] == list(range(step + 1))
            await page.ask("record", on=True)
            await page.ask("step", n=3)

    asyncio.run(come_back())
    with np.load(io.BytesIO(ask(studio, "/api/session/run1/recording.npz")[2]), allow_pickle=False) as recording:
        assert recording["steps"].tolist() == list(range(step, step + 4)) and recording["counts"].shape[1:3] == (8, 8)
        assert json.loads(str(recording["model"]))["model"]["space"]["dims"] == [8, 8]


def test_a_pause_overtakes_a_long_walk(studio):
    document = small_document(studio)

    async def run():
        async with Page(studio, "walk") as page:
            await page.ask("sync", document=document)
            walk = page.send("step", n=10_000_000)
            await page.until(lambda: len(page.frames) > 1)  # it shows how it goes
            assert (await page.ask("inspect", node=0))["ok"] and walk not in page.answers
            await page.ask("pause")
            await page.until(lambda: walk in page.answers)
            first = page.answers[walk]["step"]
            numbers = [page.send("step", n=5), page.send("step", n=5)]
            await page.until(lambda: numbers[1] in page.answers)
            assert page.answers[numbers[1]]["step"] == first + 10

    asyncio.run(run())


def test_a_copied_tab_takes_the_session_over(studio):
    document = small_document(studio)

    async def run():
        async with Page(studio, "twice") as one:
            await one.ask("sync", document=document)
            async with Page(studio, "twice") as other:
                await one.until(lambda: one.socket.close_code is not None)
                assert one.socket.close_code == server.TAKEN_OVER
                assert (await other.ask("sync", document=document))["restarted"] is False
                await other.until(lambda: other.frames)

    asyncio.run(run())


def test_a_page_that_is_reloaded_at_once_is_not_there_for_ever(studio):
    """The session belongs to the last connection, and to none when that one closed while it was being taken up."""
    document = small_document(studio)

    async def run():
        async with Page(studio, "hasty") as page:
            await page.ask("sync", document=document)
        session = studio.studio.sessions["hasty"]
        for _ in range(20):
            async with Page(studio, "hasty"):
                pass
        await page.until(lambda: session.left_at is not None and "hasty" not in studio.studio.sockets)
        await asyncio.sleep(0.1)
        assert session.left_at is not None
        async with Page(studio, "hasty") as one, Page(studio, "hasty") as other:
            await one.until(lambda: one.socket.close_code == server.TAKEN_OVER)
            assert (await other.ask("sync", document=document))["ok"]
            await other.until(lambda: other.frames)
            assert session.left_at is None

    asyncio.run(run())


def test_malformed_messages_are_refused_and_harm_nothing(studio):
    document = small_document(studio)
    wrong = [("sync", {}), ("sync", {"document": None}), ("sync", {"document": {"model": []}}), ("step", {"n": "x"}), ("speed", {"fps": "x"}),
             ("subscribe", {"fields": 3}), ("paint", {"tool": "add", "nodes": [10 ** 9]}), ("paint", {"tool": "add", "nodes": [-1]}),
             ("paint", {"tool": "field", "nodes": [0], "field": "nodes", "value": 1}), ("inspect", {}), ("inspect", {"node": -1}),
             ("inspect", {"node": 64}), ("restore", {}), ("reset", {"seed": "x"}), ("reset", {"seed": -1}), ("__init__", {}), ("", {})]

    async def run():
        async with Page(studio, "wrong") as page:
            await page.ask("sync", document=document)
            before = await page.ask("step", n=2)
            for kind, fields in wrong:
                answer = await page.ask(kind, **fields)
                assert not answer["ok"] and answer["error"]["message"], (kind, fields)
            for text in ("[]", "3", '"play"', "{}", '{"type": []}', '{"type": "ack"}', '{"type": "ack", "frame": "x"}', '{"type": null, "id": "x"}'):
                await page.socket.write_message(text)
            assert (await page.ask("step", n=1))["step"] == before["step"] + 1

    asyncio.run(run())


def test_sessions_are_limited_and_end_when_nobody_comes_back(monkeypatch):
    monkeypatch.setattr(server, "MAX_SESSIONS", 2)
    monkeypatch.setattr(server, "KEEP", 0.3)
    running = Running(port=0, token=TOKEN).start()

    async def run():
        async with Page(running, "a") as first, Page(running, "b"):
            await first.until(lambda: len(running.studio.sessions) == 2)
            async with Page(running, "c") as third:
                await third.until(lambda: third.socket.close_code == server.TOO_MANY)
                assert "2 windows are open" in third.messages[-1]["message"]
        await first.until(lambda: all(session.left_at is not None for session in running.studio.sessions.values()))
        async with Page(running, "c") as third:  # the others left
            await third.until(lambda: "c" in running.studio.sessions)
            assert len(running.studio.sessions) <= 2
        threads = [session.thread for session in running.studio.sessions.values()]
        end = time.monotonic() + 10
        while running.studio.sessions and time.monotonic() < end:
            await asyncio.sleep(0.05)
        assert not running.studio.sessions
        for thread in threads:
            thread.join(5)
            assert not thread.is_alive()

    try:
        asyncio.run(run())
    finally:
        running.stop()


# ----------------------------------------------------------------------- sweeps

def test_values_are_set_at_the_rule_or_the_place():
    document = document_from_spec(get_example_spec("go_or_grow"), AssetStore())
    rules = document["model"]["dynamics"]["operators"]
    rules[0]["_muted"] = True
    name = next(iter(rules[1]["parameters"]))
    changed = with_value(document, f"{rules[1]['_id']}.parameters.{name}", 0.77)
    assert changed["model"]["dynamics"]["operators"][1]["parameters"][name] == 0.77 != rules[1]["parameters"][name]
    assert with_value(document, f"dynamics.operators[0].parameters.{name}", 0.77) == changed  # as lgca counts: without the muted one
    assert with_value(document, "state.density", 2)["model"]["state"]["density"] == 2
    for path in ("r99.parameters.x", f"{rules[0]['_id']}.parameters.x", f"{rules[1]['_id']}", "state.fields.oxygen.x", "dynamics.operators[7].parameters.x",
                 "state..x", f"{rules[1]['_id']}.parameters.{name}[4]"):
        with pytest.raises(ValueError, match=r".") as error:
            with_value(document, path, 1)
        assert str(error.value)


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

    from lgca.model import run_model
    from lgca.studio.documents import spec_from_document

    row = next(row for row in job["rows"] if row["values"] == [4.0, 1.0])
    changed = with_value(with_value(document, f"{rule}.parameters.beta", 4.0), "state.density", 1.0)
    changed["model"]["time"]["seed"] = row["seed"]
    spec = spec_from_document(changed, studio.studio.assets)[0]
    result = run_model(replace(spec, time=replace(spec.time, steps=12)), showprogress=False)
    values = measure(result.lgca)
    assert row["results"] == {"alignment": pytest.approx(values["alignment"]), "cells": values["cells"]}
    assert row["result"] == row["results"]["alignment"]

    lines = ask(studio, f"/api/sweep/{job['id']}.csv")[2].decode().splitlines()
    assert lines[0].endswith("state.density,seed,steps,alignment,cells") and "beta" in lines[0] and len(lines) == 9


@pytest.mark.needs_processes
def test_a_sweep_can_be_stopped_and_tells_what_failed(studio):
    document = small_document(studio)
    rule = document["model"]["dynamics"]["operators"][0]["_id"]
    _, _, job = ask(studio, "/api/sweep", {"document": document, "changes": {"state.density": [0.5]}, "seeds": 4, "steps": 10_000_000})
    time.sleep(0.5)
    start = time.monotonic()
    stopped = ask(studio, f"/api/sweep/{job['id']}", method="DELETE")[2]
    assert stopped["state"] == "cancelled" and time.monotonic() - start < 5
    assert ask(studio, f"/api/sweep/{job['id']}.csv")[0] == 200
    _, _, job = ask(studio, "/api/sweep", {"document": document, "changes": {"state.density": [0.5, 10 ** 6]}, "steps": 2})
    end = time.monotonic() + 60
    while (job := ask(studio, f"/api/sweep/{job['id']}")[2])["state"] == "running":
        assert time.monotonic() < end
        time.sleep(0.1)
    good, bad = job["rows"]
    assert job["state"] == "done" and good["error"] is None and bad["result"] is None and bad["error"], (job, rule)


@pytest.mark.needs_processes
def test_a_sweep_that_is_stopped_while_its_first_worker_starts_leaves_none_behind(studio, monkeypatch):
    from lgca.studio import sweeps

    starting, workers = threading.Event(), []

    class SlowStart(sweeps.ProcessPoolExecutor):
        def _spawn_process(self):
            starting.set()  # `cancel` comes now, when there is no worker yet
            time.sleep(1)
            super()._spawn_process()
            workers[:] = self._processes.values()

    monkeypatch.setattr(sweeps, "ProcessPoolExecutor", SlowStart)
    _, _, job = ask(studio, "/api/sweep", {"document": small_document(studio), "changes": {"state.density": [0.5]}, "seeds": 4,
                                           "steps": 10_000_000})
    assert starting.wait(30)
    assert ask(studio, f"/api/sweep/{job['id']}", method="DELETE")[2]["state"] == "cancelled"
    try:
        for worker in workers:
            worker.join(10)
        assert workers and not any(worker.is_alive() for worker in workers)
    finally:
        for worker in workers:
            worker.kill()


# --------------------------------------------------------------------- starting

def test_a_taken_port_gives_the_next_one():
    taken, port = bind(0)
    try:
        sockets, other = bind(port)
        assert port < other < port + 50
        for one in sockets:
            one.close()
        with pytest.raises(RuntimeError, match="--port"):
            bind(port, tries=1)
    finally:
        for one in taken:
            one.close()


def test_the_command_for_a_tunnel(monkeypatch):
    monkeypatch.setenv("SSH_CONNECTION", "10.0.0.2 50000 10.0.0.9 22")
    monkeypatch.setenv("USER", "ada")
    monkeypatch.setenv("LOGNAME", "ada")
    assert tunnel(8770) == "ssh -N -L 8770:127.0.0.1:8770 ada@10.0.0.9"
    monkeypatch.setenv("SSH_CONNECTION", "10.0.0.2 50000 10.0.0.9 2222")
    assert tunnel(8770) == "ssh -N -L 8770:127.0.0.1:8770 -p 2222 ada@10.0.0.9"
    monkeypatch.delenv("SSH_CONNECTION")
    assert tunnel(8770).endswith(f"ada@{socket.gethostname()}")


@pytest.mark.parametrize("remote", [True, False])
def test_launch_in_a_notebook_and_with_a_file(tmp_path, monkeypatch, capsys, remote):
    opened = []
    monkeypatch.setattr("webbrowser.open", opened.append)
    monkeypatch.setattr(server, "has_display", lambda: not remote)
    path = save_model_spec(get_example_spec("go_or_grow"), tmp_path / "mine.json")

    async def cell():  # an event loop runs already
        return launch(path, port=0)

    running = asyncio.run(cell())
    try:
        printed = capsys.readouterr().out
        assert running.url in printed and ("ssh -N -L" in printed) == remote and len(opened) == (not remote)
        for address in opened:  # other users can read it in the list of processes, so it works once
            assert running.studio.token not in address and address.startswith(f"http://127.0.0.1:{running.port}/?once=")
            jar = urllib.request.build_opener(urllib.request.HTTPCookieProcessor())
            assert b"importmap" in jar.open(address).read()
            assert ask(running, address.partition(str(running.port))[2], token=None)[0] == 403
            assert ask(running, "/api/start", token=None)[0] == 403
        assert running.url in running._repr_html_()
        document = ask(running, "/api/start", token=running.studio.token)[2]
        assert document["model"]["description"]["title"] == get_example_spec("go_or_grow").description.title
    finally:
        running.stop()
    with pytest.raises(OSError, match=r"."), socket.create_connection(("127.0.0.1", running.port), timeout=2):
        pass


def test_the_command_starts_the_interface(tmp_path, monkeypatch, capsys):
    main = importlib.import_module("lgca.cli").main
    path = save_model_spec(get_example_spec("alignment"), tmp_path / "mine.json")
    (tmp_path / "studio_test_plugin.py").write_text("loaded = True\n")
    monkeypatch.setenv("BIOLGCA_STUDIO_TOKEN", "from-the-environment")
    seen = []

    async def interrupted(self, ready=None):  # Ctrl+C as soon as the server is there
        seen.append(self)
        for one in self.sockets:
            one.close()
        raise KeyboardInterrupt

    monkeypatch.setattr(Running, "main", interrupted)
    assert main(["studio", str(path), "--port", "0", "--no-browser", "--plugins", "studio_test_plugin"]) == 0
    printed = capsys.readouterr().out
    assert "token=from-the-environment" in printed and "stopped" in printed and seen[0].studio.plugins == ("studio_test_plugin",)
    assert main(["studio", "--port", "0", "--token", "mine", "--no-browser"]) == 0 and "token=mine" in capsys.readouterr().out
    sys.modules.pop("studio_test_plugin", None)
    assert main(["studio", str(tmp_path / "none.json")]) == 2 and "none.json" in capsys.readouterr().err
    (tmp_path / "broken.json").write_text("{")
    assert main(["studio", str(tmp_path / "broken.json"), "--no-browser"]) == 2 and capsys.readouterr().err.startswith("error:")
    monkeypatch.setitem(sys.modules, "tornado", None)
    assert main(["studio"]) == 2 and 'pip install "biolgca[gui]"' in capsys.readouterr().err


@pytest.mark.skipif(sys.platform == "win32", reason="signals of POSIX")
@pytest.mark.parametrize("ending", ["SIGHUP", "SIGKILL"])
def test_no_process_is_left_behind(ending):
    """The terminal is closed, or the server is killed, during a sweep: its workers end too."""
    environment = {**os.environ, "BIOLGCA_STUDIO_TOKEN": TOKEN, "PYTHONPATH": str(ROOT)}
    command = [sys.executable, "-c", "from lgca.studio.server import serve; serve(port=0, open_browser=False)"]
    process = subprocess.Popen(command, env=environment, stdout=subprocess.PIPE, text=True)
    try:
        printed = iter(process.stdout.readline, "")
        port = next(int(found[1]) for line in printed if (found := re.search(r"127\.0\.0\.1:(\d+)/", line)))
        there = SimpleNamespace(port=port)
        request = {"document": small_document(there), "changes": {"state.density": [0.1, 0.2]}, "seeds": 2, "steps": 10_000_000}
        assert ask(there, "/api/sweep", request)[0] == 200
        deadline, workers = time.monotonic() + 30, []
        while len(workers) < 2 and time.monotonic() < deadline:
            time.sleep(0.2)
            workers = _descendants(process.pid)
        time.sleep(2)  # until they import what they need
        workers = _descendants(process.pid)
        process.send_signal(getattr(signal, ending))
        process.wait(20)
        while (left := [pid for pid in workers if _runs(pid)]) and time.monotonic() < deadline + 20:
            time.sleep(0.2)
        assert workers and not left
    finally:
        process.kill()
        process.stdout.close()


def _descendants(pid):
    listing = subprocess.run(["ps", "-A", "-o", "pid=,ppid="], capture_output=True, text=True, check=True).stdout
    children = {}
    for line in listing.splitlines():
        child, parent = map(int, line.split())
        children.setdefault(parent, []).append(child)
    found, waiting = [], [pid]
    while waiting:
        new = children.get(waiting.pop(), [])
        found += new
        waiting += new
    return found


def _runs(pid):
    state = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True, check=False).stdout.strip()
    return bool(state) and not state.startswith("Z")


def test_the_installed_package_holds_the_page():
    """Every module and every file of the page is declared; a wheel made from the declaration holds them."""
    settings = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["setuptools"]
    packages = {".".join(path.parent.relative_to(ROOT).parts) for path in (ROOT / "lgca").rglob("__init__.py")}
    assert packages == set(settings["packages"])
    folder = ROOT / "lgca" / "studio"
    declared = {path for pattern in settings["package-data"]["lgca.studio"] for path in folder.glob(pattern) if path.is_file()}
    shipped = [*(folder / "static").rglob("*"), *(folder / "examples").glob("*.json"),
               *(folder / "lessons").glob("*.json")]
    assert declared == {path for path in shipped if path.is_file()}
    assert folder / "static" / "index.html" in declared and any(path.suffix == ".mjs" for path in declared)


def test_many_requests_at_once(studio):
    answers = []
    threads = [threading.Thread(target=lambda: answers.append(ask(studio, "/api/catalogue")[0])) for _ in range(12)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(60)
    assert answers == [200] * 12
