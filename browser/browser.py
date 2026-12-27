"""biolgca studio without a server: what server.py does, on the event loop of Pyodide in a web worker.

Prototype. The page calls `request` (instead of HTTP) and `Connection` (instead of the WebSocket). There are no
threads here, so a session runs as a task that gives way to messages between two steps.
"""
import asyncio, io, json, re, threading, time, types
import numpy as np

import lgca.studio.session as session_module
import lgca.studio.sweeps as sweeps_module
from lgca.studio import catalogue, course, documents, export, gallery, python_rules
from lgca.studio.frames import finite
from lgca.studio.messages import collect_warnings, explain, explain_warnings
from lgca.studio.network import network
from lgca.studio.session import Session, StudioError, _nobody, UNDER_WAY, FASTEST, LONGEST_BATCH

python_rules.enable()  # Python runs in this worker, without access to files or to the machine
SLICE = 0.012  # seconds of steps between two looks at the messages


class _NoThread:
    def __init__(self, *args, **kwargs): pass
    def start(self): pass


# Session and Sweep start a thread in __init__; a version for the package would make that a method to override
_threading = types.SimpleNamespace(**{name: getattr(threading, name) for name in ("RLock", "Lock", "Condition", "Event")}, Thread=_NoThread)
session_module.threading = sweeps_module.threading = _threading


class BrowserSession(Session):
    def __init__(self, assets, emit):
        super().__init__(assets, emit)
        self.wake = asyncio.Event()
        self.breath = time.monotonic()
        self.task = asyncio.ensure_future(self._run())

    async def _breathe(self):
        if time.monotonic() - self.breath > SLICE:
            await asyncio.sleep(0)
            self.breath = time.monotonic()

    async def _rest(self, seconds):
        try:
            await asyncio.wait_for(self.wake.wait(), seconds)
        except (asyncio.TimeoutError, TimeoutError):
            pass
        self.wake.clear()
        self.breath = time.monotonic()

    async def answer_async(self, message):
        if message.get("type") != "step" or self.model is None:
            return self.answer(message)
        answer = {"re": message.get("id"), "ok": True}
        try:
            answer.update(finite(await self._steps(message)))
        except Exception as exc:
            answer.update(ok=False, error=explain(exc, getattr(exc, "_studio_ids", self.ids)))
        return answer

    async def _steps(self, message):  # do_step
        started, run = message.get("interrupts", self.interrupts), self.run_number
        number = max(1, min(int(message.get("n", 1)), 10_000_000))
        self.playing = False
        self.pace.clear()
        for index in range(number):
            if index and (self.interrupts != started or self.playing or self.closed or self.run_number != run):
                break
            try:
                self._advance()
            except Exception as exc:
                raise self._failed(exc) from exc
            if number > 1:
                if time.monotonic() - self.last_frame > 0.2:
                    self._show()
                self._status()
            await self._breathe()
        self._show()
        self._status(force=True)
        return {"step": self.step_number}

    async def _run(self):  # _loop
        due = time.monotonic()
        while not self.closed:
            try:
                if self.want_frame and self.ready and self.frame_number - self.acked < UNDER_WAY:
                    self._show()
                if not self.playing or self.model is None:
                    await self._rest(None)
                    due = time.monotonic()
                    continue
                due = await self._frame(due)
            except Exception as exc:
                self.playing = False
                self._notice("error", f"The run stopped: {type(exc).__name__}: {exc}")

    async def _frame(self, due):  # _play_frame
        for _ in range(self.steps_per_frame if self.fps else 1):
            if not self._step_if_playing():
                return time.monotonic()
            self._status()
            await self._breathe()
            if time.monotonic() - self.last_frame > LONGEST_BATCH:
                break
        fps = self.fps
        if self.playing and (fps or time.monotonic() - self.last_frame >= 1 / FASTEST):
            self._show()
        else:
            self.want_frame = self.want_frame or not self.playing
        if not fps:
            return time.monotonic()
        due = max(due + 1 / fps, time.monotonic() - min(2 / fps, 0.25))
        while self.playing and not self.closed and (rest := due - time.monotonic()) > 0:
            if self.want_frame and self.frame_number - self.acked < UNDER_WAY:
                self._show()
            fps, before = self.fps, fps
            if fps != before:
                return time.monotonic()
            await self._rest(rest)
        await self._breathe()
        return due


async def _one_run(spec, names):
    """What `_run` of sweeps.py does through lgca.study.sweep, whose table needs pandas (4 MB more to download)."""
    from lgca.model import build_model

    with collect_warnings():
        model, left, number = build_model(spec, backend="fast"), spec.time.steps, 1
    while left > 0:
        before = time.monotonic()
        with collect_warnings():
            model.backend.advance(model, number := min(number, left), sync=False)
        left -= number
        took = time.monotonic() - before
        if took < SLICE / 2:
            number *= 2
        await asyncio.sleep(0)
    model.backend.export()
    return sweeps_module.Measured(names)(types.SimpleNamespace(lgca=model.lgca, spec=spec))


class BrowserSweep(sweeps_module.Sweep):
    """One run after another; a second worker would keep the model playing meanwhile."""

    def begin(self):
        self.task = asyncio.ensure_future(self._all())
        return self

    async def _all(self):
        for index, (values, seed) in enumerate(self.jobs):
            await asyncio.sleep(0.001)
            if self.status != "running":
                return
            try:
                results, error = await _one_run(self._spec(values, seed), self.measures), None
            except Exception as exc:
                results, error = None, explain(exc, self.ids)["message"]
            self._finish(index, results, error)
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
        self.send(message if isinstance(message, bytes) else json.dumps(finite(message), allow_nan=False))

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
            document = data()
            write = {"model": export.model_file, "python": export.python_script, "project": export.project_file}[kind]
            return _file(*write(document.get("document", document), assets))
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
            sweep = BrowserSweep(data(), assets).begin()
            sweeps[sweep.id] = sweep
            return _json(sweep.state())
        case ["sweep", name] if name.endswith(".csv"):
            return _file("comparison.csv", sweeps[name[:-4]].csv(), "text/csv; charset=UTF-8")
        case ["sweep", name]:
            if method == "DELETE":
                sweeps[name].cancel()
            return _json(sweeps[name].state())
    raise Refused(404, f"there is nothing at {path}")


def request(method, path, query, body):
    """(status, headers, bytes), errors included."""
    try:
        with collect_warnings():
            return _route(method, path, dict(query), body)
    except Refused as exc:
        return _json({"error": exc.detail}, exc.status)
    except Exception as exc:
        return _json({"error": explain(exc)}, 400)


def _bytes(buffer):
    return buffer.to_bytes() if hasattr(buffer, "to_bytes") else bytes(buffer)


def _dict(text):
    return json.loads(text)
