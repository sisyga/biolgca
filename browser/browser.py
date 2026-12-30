"""biolgca Studio without a server: what lgca/studio/server.py does, on the event loop of Pyodide in a web worker.

The page calls `request` (instead of HTTP) and `Connection` (instead of the WebSocket). There are no
threads here, so a session runs as a task that gives way to messages between two steps.

While Python waits for the graphics card, other tasks go on. ``models`` therefore belongs to the task that works with a
model; what comes from the page in between is only noted (`Connection.receive`).
"""
import asyncio
import io
import json
import re
import time
from collections import deque

import numpy as np
from js import MessageChannel
from pyodide.ffi import create_proxy

from lgca.studio import catalogue, course, documents, export, gallery, python_rules
from lgca.studio.frames import finite
from lgca.studio.messages import collect_warnings, explain
from lgca.studio.network import network
from lgca.studio.session import (
    ANY,
    FASTEST,
    LONGEST_BATCH,
    UNDER_WAY,
    Session,
    _nobody,
)
from lgca.studio.sweeps import Sweep, run

python_rules.enable()  # Python runs in this worker, without access to files or to the machine
SLICE = 0.012  # seconds of steps between two looks at the messages

models = asyncio.Lock()
_channel, _waiting = MessageChannel.new(), deque()


def _woken(event):
    if not (waiter := _waiting.popleft()).done():
        waiter.set_result(None)


_channel.port1.onmessage = create_proxy(_woken)


async def turn():
    """Give way to what the page sent until now.

    Not ``asyncio.sleep(0)``: Pyodide wakes Python through a queue of messages that gets shorter only while Python has
    nothing to do. Under a model that never rests, as a large one, it grows, and what the page sends waits behind it for
    longer and longer. While Python waits here, that queue runs empty.
    """
    _waiting.append(waiter := asyncio.get_running_loop().create_future())
    _channel.port2.postMessage(None)
    await waiter


class BrowserSession(Session):
    """A running model as a task that gives way to messages every few steps."""

    def _start(self):
        self.wake = asyncio.Event()
        self.breath = time.monotonic()
        self.task = asyncio.ensure_future(self._run())

    async def _breathe(self):
        if time.monotonic() - self.breath > SLICE:
            await turn()
            self.breath = time.monotonic()

    async def _rest(self, seconds):
        try:
            await asyncio.wait_for(self.wake.wait(), seconds)
        except TimeoutError:
            pass
        self.wake.clear()
        self.breath = time.monotonic()

    async def answer_async(self, message):
        if message.get("type") != "step" or self.model is None:
            async with models:
                return self.answer(message)
        answer = {"re": message.get("id"), "ok": True}
        try:
            answer.update(finite(await self._steps(message)))
        except Exception as exc:  # noqa: BLE001 - as Session.answer
            answer.update(ok=False, error=explain(exc, getattr(exc, "_studio_ids", self.ids)))
        return answer

    async def _steps(self, message):  # do_step
        started, run = message.get("interrupts", self.interrupts), self.run_number
        number = max(1, min(int(message.get("n", 1)), 10_000_000))
        self.playing = False
        self.pace.clear()
        index = 0
        while index < number:
            async with models:
                if index and (self.interrupts != started or self.playing or self.closed or self.run_number != run):
                    break
                try:
                    index += self._advance(number - index)
                except Exception as exc:
                    raise self._failed(exc) from exc
                if number > 1:
                    if time.monotonic() - self.last_frame > 0.2:
                        self._show()
                    self._status()
            await self._breathe()
        async with models:
            self._show()
        self._status(force=True)
        return {"step": self.step_number}

    async def _run(self):  # _loop
        due = time.monotonic()
        while not self.closed:
            try:
                if self.want_frame and self.ready and self.frame_number - self.acked < UNDER_WAY:
                    async with models:
                        self._show()
                if not self.playing or self.model is None:
                    await self._rest(None)
                    due = time.monotonic()
                    continue
                due = await self._frame(due)
            except Exception as exc:  # noqa: BLE001 - as Session._loop
                self.playing = False
                self._notice("error", f"The run stopped: {type(exc).__name__}: {exc}")

    async def _frame(self, due):  # _play_frame
        made = 0
        while made < (wanted := self.steps_per_frame if self.fps else 1):
            async with models:
                if not (more := self._step_if_playing(wanted - made if self.fps else ANY)):
                    return time.monotonic()
            made += more
            self._status()
            await self._breathe()
            if time.monotonic() - self.last_frame > LONGEST_BATCH:
                break
        fps = self.fps
        async with models:
            if self.playing and (fps or time.monotonic() - self.last_frame >= 1 / FASTEST):
                self._show()
            else:
                self.want_frame = self.want_frame or not self.playing
        if not fps:
            return time.monotonic()
        due = max(due + 1 / fps, time.monotonic() - min(2 / fps, 0.25))
        while self.playing and not self.closed and (rest := due - time.monotonic()) > 0:
            if self.want_frame and self.frame_number - self.acked < UNDER_WAY:
                async with models:
                    self._show()
            fps, before = self.fps, fps
            if fps != before:
                return time.monotonic()
            await self._rest(rest)
        await self._breathe()
        return due


class BrowserSweep(Sweep):
    """One run after another; bridge.js gives them a worker of their own where the memory allows it."""

    def _start(self):
        self.task = asyncio.ensure_future(self._all())

    async def _all(self):
        for index, (values, seed) in enumerate(self.jobs):
            await asyncio.sleep(0.001)
            if self.status != "running":
                return
            try:
                going = run(self._spec(values, seed), self.measures, self.backend)
                while True:
                    with collect_warnings():
                        next(going)
                    await turn()
            except StopIteration as end:
                self._finish(index, *end.value, None)
            except Exception as exc:  # noqa: BLE001 - told in the row of the run
                self._finish(index, None, None, explain(exc, self.ids)["message"])
        failed = [row for row in self.rows if row["error"]]
        if len(failed) == len(self.rows):
            self.error = failed[0]["error"]
        self._end("failed" if self.error else "done")


assets, sessions, sweeps = documents.AssetStore(), {}, {}


class Connection:
    """What the WebSocket handler does."""

    def __init__(self, key, send):
        self.send, self.queue = send, asyncio.Queue()
        if key not in sessions:
            sessions[key] = BrowserSession(assets, _nobody)
        self.session = sessions[key]
        self.session.attach(self.deliver)
        self.task = asyncio.ensure_future(self._work())

    def deliver(self, message):
        if isinstance(message, bytes):
            self.send(message, False)
        else:  # why not as it is: see worker.js
            self.send(json.dumps(finite(message), allow_nan=False).encode(), True)

    def receive(self, text):
        message = json.loads(text)
        if message["type"] == "ack":
            self.session.do_ack(message)
        else:
            self.queue.put_nowait(self.session.receive(message))

    async def _work(self):
        walk = None
        while True:
            message = await self.queue.get()
            if message["type"] == "step":
                if walk is not None:
                    await walk
                walk = asyncio.ensure_future(self._answer(message))
                if message.get("n", 1) == 1:
                    await walk
            else:
                await self._answer(message)

    async def _answer(self, message):
        self.deliver(await self.session.answer_async(message))


class Refused(Exception):
    def __init__(self, status, message):
        self.status, self.detail = status, {"message": message}


def _file_name(name):
    name = re.sub(r"[^\w.() -]+", "_", str(name).replace("\\", "/").rpartition("/")[2], flags=re.ASCII).strip(" .")
    return name or "biolgca"


def _file(name, data, kind="application/octet-stream"):
    return 200, {"Content-Type": kind, "Content-Disposition": f'attachment; filename="{_file_name(name)}"'}, \
        data if isinstance(data, bytes) else data.encode()


def _json(value, status=200):
    return status, {"Content-Type": "application/json"}, json.dumps(finite(value)).encode()


def _route(method, path, query, body):
    def data():
        return json.loads(body)

    parts = path.split("/")
    match parts:
        case ["catalogue"]: return _json(catalogue.catalogue())
        case ["gallery"]: return _json(gallery.gallery())
        case ["gallery", *rest]: return _json(gallery.document("/".join(rest), assets))
        case ["lessons"]: return _json(course.lessons())
        case ["lessons", name]: return _json(course.lesson(name))
        case ["start"]: return _json(gallery.document("start:flocking", assets))
        case ["open"]: return _json(documents.open_file(query.get("name", "model.json"), body, assets))
        case ["export", kind]:
            return _file(*export.write(kind, data(), assets, sessions.get(data().get("session"))))
        case ["blocks", "check"]: return _json(catalogue.check_blocks(data()))
        case ["python", "check"]: return _json(python_rules.check(data()["source"]))
        case ["operators", "describe"]: return _json(catalogue.describe_operators(data().get("document", data())))
        case ["network"]: return _json(network(data().get("document", data())))
        case ["session", key, what]:
            session = sessions.get(key)
            if session is None or session.model is None:
                raise Refused(404, "this model does not run any more; reload the page to start it again")
            if what == "timeseries.csv":
                return _file(f"{session.title()}_measurements.csv", session.timeseries_csv(), "text/csv; charset=UTF-8")
            arrays = session.state_arrays() if what == "state.npz" else session.recording_arrays()
            name = f"step_{session.step_number}.npz" if what == "state.npz" else "recording.npz"
            np.savez_compressed(file := io.BytesIO(), **arrays)
            return _file(f"{session.title()}_{name}", file.getvalue())
        case ["sweep"]:
            if any(sweep.status == "running" for sweep in sweeps.values()):
                raise Refused(409, "another comparison is running; stop it or wait for its end")
            sweep = BrowserSweep(data(), assets)
            sweeps[sweep.id] = sweep
            return _json(sweep.state())
        case ["sweep", name] if name.endswith(".csv"):
            return _file("comparison.csv", sweeps[name[:-4]].csv(), "text/csv; charset=UTF-8")
        case ["sweep", name]:
            if method == "DELETE":
                sweeps[name].cancel()
            return _json(sweeps[name].state())
    raise Refused(404, f"there is nothing at {path}")


async def request(method, path, query, body):
    """(status, headers as JSON, content), errors included; both as bytes, see worker.js."""
    status, headers, content = await _replied(method, path, dict(query), bytes(body))
    return status, json.dumps(headers).encode(), content


async def _replied(method, path, query, body):
    try:
        async with models:
            with collect_warnings():
                return _route(method, path, query, body)
    except Refused as exc:
        return _json({"error": exc.detail}, exc.status)
    except Exception as exc:  # noqa: BLE001 - the user's to read, as in server.py
        return _json({"error": explain(exc)}, 400)


def _room(size):
    return bytearray(size)


def _dict(text):
    return json.loads(text)
