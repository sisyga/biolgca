"""The web server of the interface (docs/development/studio.md).

It serves one user: the page, the models that run for it and the files it saves. Only requests with the
token, to a local host name and from the page itself are answered, so that no other web page that is open in
the same browser can reach it.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import functools
import hashlib
import hmac
import importlib
import json
import os
import re
import secrets
import signal
import socket
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import tornado.httpserver
import tornado.iostream
import tornado.log
import tornado.netutil
import tornado.web
import tornado.websocket

from . import course, documents
from .frames import finite
from .messages import collect_warnings, explain
from .session import Session, StudioError, _nobody

STATIC = Path(__file__).parent / "static"
LOCAL = {"localhost", "127.0.0.1", "[::1]"}
COOKIE = "biolgca_studio"
FIRST = "start:flocking"
KEEP = 600.0                 # seconds that a session waits for its browser to come back
MAX_SESSIONS = 12
MAX_UPLOAD = 256 * 1024 ** 2
MAX_MESSAGE = 32 * 1024 ** 2  # documents refer to arrays by name, so they are small
TAKEN_OVER = 4409            # close code: the same page is open in another tab, which goes on with this session
TOO_MANY = 4429


class Studio:
    """What the requests share: the arrays of the documents, the running models, the sweeps, the token."""

    def __init__(self, start=None, token=None, plugins=()):
        self.token = token or secrets.token_urlsafe(24)
        self.assets = documents.AssetStore()
        self.sessions: dict[str, Session] = {}
        self.sockets: dict[str, Socket] = {}
        self.doors: dict[str, asyncio.Lock] = {}
        self.sweeps: dict = {}
        self.sweeping = asyncio.Lock()  # while one is being started
        self.start, self.plugins = start, tuple(plugins)
        self.ticket: str | None = None  # opens the page once, see Running.once
        self.pool = ThreadPoolExecutor(16, thread_name_prefix="biolgca-studio")
        # cookies are shared by all ports of a host: two servers with different tokens need two names
        self.cookie = f"{COOKIE}_{hashlib.sha256(self.token.encode()).hexdigest()[:10]}"

    async def run(self, function, *args):
        """``function`` in a worker thread, so that the server answers others meanwhile."""
        return await asyncio.get_running_loop().run_in_executor(self.pool, functools.partial(function, *args))

    def first_document(self) -> dict:
        """The document that the page opens first: that of the user, or the first example."""
        start = self.start
        if start is None:
            return _example(FIRST, self.assets)
        if isinstance(start, (str, os.PathLike)):
            path = Path(start)
            if not path.is_file():
                raise StudioError(f"there is no file {path}")
            return _open(path.name, path.read_bytes(), self.assets, path)
        if isinstance(start, dict):
            return start
        return documents.document_from_spec(start, self.assets)

    def session(self, key) -> Session:
        session = self.sessions.get(key)
        if session is None or session.model is None:
            raise tornado.web.HTTPError(404, "this model does not run any more; reload the page to start it again")
        return session

    def room(self) -> bool:
        """Make room for one more session: the one whose browser left first goes."""
        while len(self.sessions) >= MAX_SESSIONS:
            left = [(session.left_at, key) for key, session in self.sessions.items() if session.left_at is not None]
            if not left:
                return False
            self.drop(min(left)[1])
        return True

    def drop(self, key) -> None:
        self.sessions.pop(key).close()
        self.doors.pop(key, None)

    async def sweep_up(self):
        """End the sessions whose browser did not come back."""
        while True:
            await asyncio.sleep(min(30.0, KEEP / 4))
            now = time.monotonic()
            for key, session in list(self.sessions.items()):
                if session.left_at is not None and now - session.left_at > KEEP:
                    self.drop(key)

    def close(self) -> None:
        for sweep in self.sweeps.values():
            sweep.cancel()
        for key in list(self.sessions):
            self.drop(key)
        for one in list(self.sockets.values()):
            one.close(1001, "the server stopped")
        self.pool.shutdown(wait=False, cancel_futures=True)


# ------------------------------------------------------------------- requests

def _knows_token(request, studio) -> bool:
    header, cookie = request.headers.get("Authorization", ""), request.cookies.get(studio.cookie)
    given = [header[6:].encode() if header.startswith("token ") else None, cookie.value.encode() if cookie else None,
             *request.query_arguments.get("token", ())]
    return any(hmac.compare_digest(one, studio.token.encode()) for one in given if one)


class _Application(tornado.web.Application):
    """Reads large bodies only from the user: a handler is asked no earlier than when all of a body has arrived."""

    def find_handler(self, request, **kwargs):
        known = _knows_token(request, self.settings["studio"])
        request.connection.set_max_body_size(MAX_UPLOAD if known else 2 ** 16)
        return super().find_handler(request, **kwargs)


class Guard:
    """Only the user's own browser: a local host name, the same origin and the token.

    The host name keeps out pages whose name is made to point to this computer (DNS rebinding). The port may
    be another one than the server's, at the other end of an SSH tunnel.
    """

    def prepare(self):
        studio: Studio = self.settings["studio"]
        host = self.request.host.lower()
        name, _, port = host.rpartition(":")
        if not (name and port.isdigit()):
            name = host
        origin = self.request.headers.get("Origin")
        if name not in LOCAL or (origin is not None and origin.lower().partition("://")[2] != host):
            raise tornado.web.HTTPError(403, "this server answers only the page it serves itself, at http://127.0.0.1")
        if self._ticket(studio):
            return
        if not _knows_token(self.request, studio):
            raise tornado.web.HTTPError(403, "open the address with the token that 'biolgca studio' printed in the terminal")
        self.studio = studio

    def _ticket(self, studio) -> bool:
        return False

    def log_exception(self, typ, value, tb):
        """Refused requests are answered, not printed in the user's terminal; errors of the server are."""
        if not (isinstance(value, tornado.web.HTTPError) and value.status_code < 500 or getattr(value, "status_code", 0) == 501):
            super().log_exception(typ, value, tb)

    def set_default_headers(self):
        self.set_header("Server", "biolgca")
        self.set_header("X-Content-Type-Options", "nosniff")
        self.set_header("Referrer-Policy", "no-referrer")
        self.set_header("Cross-Origin-Resource-Policy", "same-origin")


_versions: dict[Path, tuple] = {}
_IMPORT = re.compile(r"""^\s*(?:import|export)\b[^'"`;(]*?["'](\.{1,2}/[\w./-]+)["']""", re.MULTILINE)
# what the window shows first; the rest (the block editor, the lessons) is loaded when it is opened
_FIRST_MODULES = ("js/main.js", "js/view/view.js", "js/view/tools/tools.js", "js/view/tools/history.js", "js/rules/rules.js",
                  "js/setup/setup.js", "js/plots/plots.js")


def _version(path: Path) -> str:
    """A hash of the content of a file, computed again when the file has changed."""
    stat = path.stat()
    known = _versions.get(path)
    if known is None or known[:2] != (stat.st_mtime_ns, stat.st_size):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
        known = _versions[path] = (stat.st_mtime_ns, stat.st_size, digest)
    return known[2]


def _address(name: str) -> str:
    """``/static/<name>`` with the version of the file, so that a browser may keep it until it changes."""
    path = STATIC / name
    return f"/static/{name}?v={_version(path)}" if path.is_file() else f"/static/{name}"


def _modules(names) -> list[str]:
    """The modules ``names`` and all that they import, as paths in the folder of static files."""
    found, waiting = [], list(names)
    while waiting:
        name = waiting.pop(0)
        path = STATIC / name
        if name in found or not path.is_file():
            continue
        found.append(name)
        waiting += [os.path.normpath(f"{os.path.dirname(name)}/{one}").replace(os.sep, "/")
                    for one in _IMPORT.findall(path.read_text(encoding="utf-8"))]
    return found


def _page() -> str:
    """The page, with addresses of its files that change with their content.

    Through a tunnel every question costs a round trip. An import map gives each module its address with the
    version, so that nothing is asked for twice, and the modules needed first are fetched side by side rather
    than one after the other as the browser discovers them. The modules themselves know nothing of this.
    """
    text = (STATIC / "index.html").read_text(encoding="utf-8")

    def versioned(match):
        return f'{match[1]}="{_address(match[2])}"'

    def mapped(match):
        content = json.loads(match[2])
        imports = {name: _address(target.removeprefix("/static/")) for name, target in content["imports"].items()}
        scripts = sorted(path.relative_to(STATIC).as_posix() for path in (STATIC / "js").rglob("*.js"))
        imports |= {f"/static/{name}": _address(name) for name in scripts}
        vendor = [target for name, target in imports.items() if not name.startswith("/")]
        first = [*vendor, *map(_address, _modules(_FIRST_MODULES))]
        links = "".join(f'\n<link rel="modulepreload" href="{address}">' for address in first)
        return f"{match[1]}{json.dumps({**content, 'imports': imports})}{match[3]}{links}"

    text = re.sub(r"""\b(href|src)="/static/([^"?]+)\"""", versioned, text)
    return re.sub(r"""(<script type="importmap">)(.*?)(</script>)""", mapped, text, flags=re.DOTALL)


class Page(Guard, tornado.web.RequestHandler):
    def _ticket(self, studio):
        """The address that opens the page once: it leads to the page with the cookie, and is worthless then."""
        given, ticket = self.get_query_argument("once", None), studio.ticket
        if not given or not ticket or not hmac.compare_digest(given.encode(), ticket.encode()):
            return False
        studio.ticket = None
        self.set_cookie(studio.cookie, studio.token, httponly=True, samesite="Strict", path="/")
        self.set_header("Cache-Control", "no-store")
        self.redirect("/")
        return True

    def get(self):
        text = _page()
        self.set_cookie(self.studio.cookie, self.studio.token, httponly=True, samesite="Strict", path="/")
        self.set_header("Cache-Control", "no-store")
        self.set_header("Content-Type", "text/html; charset=UTF-8")
        self.set_header("Content-Security-Policy", _policy(text))
        self.set_header("Cross-Origin-Opener-Policy", "same-origin")
        self.finish(text)

    def write_error(self, status_code, **kwargs):
        exc = kwargs.get("exc_info", (None, None))[1]
        message = tornado.web.escape.xhtml_escape(getattr(exc, "log_message", None) or "The page could not be shown.")
        self.set_header("Content-Security-Policy", "default-src 'none'; style-src 'unsafe-inline'")
        self.finish("<!doctype html><meta charset=utf-8><title>biolgca Studio</title><body style='font:16px/1.5 system-ui;"
                    "max-width:34rem;margin:20vh auto;padding:0 1rem;color-scheme:light dark'><h1 style='font-size:1.3rem'>"
                    f"biolgca Studio</h1><p>{message[:1].upper()}{message[1:]}.</p>")


def _policy(page: str) -> str:
    """Content-Security-Policy of the page: only its own files, and its inline scripts (the import map) by hash."""
    inline = re.findall(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", page, flags=re.DOTALL)
    hashes = " ".join(f"'sha256-{base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()}'" for script in inline)
    return "; ".join([
        "default-src 'self'", f"script-src 'self' {hashes}".rstrip(),
        "style-src 'self' 'unsafe-inline'",  # Blockly and uPlot set styles
        "img-src 'self' data: blob:", "media-src 'self' data: blob:", "font-src 'self' data:", "worker-src 'self' blob:",
        "connect-src 'self' ws://localhost:* ws://127.0.0.1:*", "object-src 'none'", "base-uri 'none'",
        "form-action 'none'", "frame-ancestors 'self'"])


class Static(Guard, tornado.web.StaticFileHandler):
    def set_extra_headers(self, path):
        version = self.get_query_argument("v", None)
        if version is not None and version == _version(Path(self.absolute_path)):
            self.set_header("Cache-Control", "private, max-age=31536000, immutable")  # a change gets another address
        elif path.endswith(".woff2"):
            self.set_header("Cache-Control", "private, max-age=604800")
        else:
            self.set_header("Cache-Control", "no-cache")  # asked for again, answered with 304 while unchanged

    def compute_etag(self):  # tornado's own forgets to look whether a file has changed since it was first sent
        return f'"{_version(Path(self.absolute_path))}"'

    @classmethod
    def get_content_type_for(cls, path):  # the registry of Windows may call .js files text/plain
        return {".js": "text/javascript", ".mjs": "text/javascript", ".css": "text/css", ".svg": "image/svg+xml",
                ".json": "application/json", ".woff2": "font/woff2", ".html": "text/html"}.get(Path(path).suffix)

    def get_content_type(self):
        return self.get_content_type_for(self.absolute_path) or super().get_content_type()


class Api(Guard, tornado.web.RequestHandler):
    """Answers in JSON, errors included: ``{"error": {"message", "operator", "path"}}``."""

    def write_error(self, status_code, **kwargs):
        exc = kwargs.get("exc_info", (None, None))[1]
        detail = getattr(exc, "detail", None) or {"message": getattr(exc, "log_message", None) or self._reason or str(exc)}
        self.set_header("Content-Type", "application/json")
        self.finish(json.dumps({"error": finite(detail)}))

    def json(self) -> dict:
        try:
            body = json.loads(self.request.body)
        except (ValueError, RecursionError):
            raise tornado.web.HTTPError(400, "the request is not JSON") from None
        if not isinstance(body, dict):
            raise tornado.web.HTTPError(400, "the request must be an object")
        return body

    async def result(self, function, *args, status=400):
        """``function`` in a worker thread; its errors are the user's to read."""
        def quiet():  # warnings about a document are shown when it runs
            with collect_warnings():
                return function(*args)

        try:
            return await self.studio.run(quiet)
        except tornado.web.HTTPError:
            raise
        except Exception as exc:  # also bugs, e.g. in a rule of the user that is described
            raise _failure(501 if isinstance(exc, _Missing) else status, explain(exc)) from exc

    async def answer(self, function, *args):
        value = await self.result(function, *args)
        self.set_header("Content-Type", "application/json")
        self.set_header("Cache-Control", "no-store")
        self.finish(json.dumps(finite(value)))

    def attach(self, name, content_type):
        self.set_header("Content-Type", content_type)
        self.set_header("Cache-Control", "no-store")
        self.set_header("Content-Disposition", f'attachment; filename="{_file_name(name)}"')

    async def file(self, path, name, content_type):
        """Send a file in pieces, so that a large one need not fit in the memory twice."""
        self.attach(name, content_type)
        self.set_header("Content-Length", str(path.stat().st_size))
        with path.open("rb") as file, contextlib.suppress(tornado.iostream.StreamClosedError):
            while chunk := file.read(1024 ** 2):
                self.write(chunk)
                await self.flush()


def _failure(status, detail) -> tornado.web.HTTPError:
    error = tornado.web.HTTPError(status, "%s", detail["message"])
    error.detail = detail  # what is shown; see write_error
    return error


def _file_name(name) -> str:
    """A name that is safe in a header and as a file: no paths, quotes or control characters."""
    name = re.sub(r"[^\w.() -]+", "_", str(name).replace("\\", "/").rpartition("/")[2], flags=re.ASCII).strip(" .")
    return name or "biolgca"


class _Missing(RuntimeError):
    """A part of the interface that this version does not have."""


def _part(module, *names):
    """A function of another module of the interface, by the first of ``names`` it has."""
    try:
        found = importlib.import_module(f"lgca.studio.{module}")
    except ImportError as exc:
        raise _Missing(f"this version of biolgca Studio cannot do this yet ({exc})") from exc
    for name in names:
        if hasattr(found, name):
            return getattr(found, name)
    raise _Missing(f"this version of biolgca Studio cannot do this yet ({module}.{names[0]} is missing)")


class Catalogue(Api):
    async def get(self):
        await self.answer(lambda: _part("catalogue", "catalogue")())


class Gallery(Api):
    async def get(self, identifier=None):
        if identifier is None:
            await self.answer(lambda: _part("gallery", "gallery")())
        else:
            await self.answer(_example, identifier, self.studio.assets)


class Lessons(Api):
    """The guided lessons: the list without its steps, or one lesson."""

    async def get(self, identifier=None):
        await self.answer(course.lessons if identifier is None else lambda: course.lesson(identifier))


def _example(identifier, assets) -> dict:
    try:
        make = _part("gallery", "document")
    except _Missing:
        return documents.document_from_spec(_part("gallery", "load")(identifier), assets)
    return make(identifier, assets)


class Start(Api):
    async def get(self):
        await self.answer(self.studio.first_document)


def _open(name, data, assets, path=None) -> dict:
    """The document of a file. ``path``, where the server can read it itself: files next to it are found."""
    from ..model import load_model_spec

    if path is not None and path.suffix.lower() in (".json", ".yaml", ".yml"):
        text = data[:4096] + data[-4096:]
        if b"biolgca-studio" not in text:  # a model file, which may refer to array files in its folder
            spec = load_model_spec(path)
            folder = path.parent
            if spec.state.initializer is not None and spec.state.initializer.get("name") == "from_npz":
                spec = _with_cells_of(spec, folder)
            return documents.document_from_spec(spec, assets)
    return _part("documents", "open_file")(name, data, assets)


def _with_cells_of(spec, folder):
    """The model with the cells that its ``from_npz`` initializer reads as ``nodes``: they become part of the document."""
    from dataclasses import replace

    from ..initializers import resolve_resource_path

    parameters = spec.state.initializer.get("parameters", {})
    path = resolve_resource_path(parameters["path"], resource_base=folder)
    with np.load(path, allow_pickle=False) as archive:
        nodes = archive[parameters.get("key", "nodes")]
    return replace(spec, state=replace(spec.state, initializer=None, nodes=nodes))


class Open(Api):
    async def post(self):
        name = self.get_query_argument("name", "model.json")
        if not self.request.body:
            raise tornado.web.HTTPError(400, "the file is empty")
        await self.answer(lambda: _part("documents", "open_file")(name, self.request.body, self.studio.assets))


class Export(Api):
    async def post(self, kind):
        document = self.json()
        document = document.get("document", document)
        function = {"model": "model_file", "python": "python_script", "project": "project_file"}[kind]
        name, data = await self.result(lambda: _part("export", function)(document, self.studio.assets))
        self.attach(name, {"python": "text/x-python; charset=UTF-8"}.get(kind, _content_type(name)))
        self.finish(data if isinstance(data, bytes) else data.encode())


def _warm_up() -> None:
    """Import and describe all rules before the browser asks, which takes a second or two."""
    with contextlib.suppress(Exception), collect_warnings():
        _part("catalogue", "catalogue")()
        _part("gallery", "gallery")()


def _content_type(name) -> str:
    return {".json": "application/json", ".yaml": "application/yaml", ".csv": "text/csv; charset=UTF-8"}.get(
        Path(name).suffix, "application/octet-stream")


class CheckBlocks(Api):
    async def post(self):
        body = self.json()
        await self.answer(lambda: _part("catalogue", "check_blocks")(body))


class Describe(Api):
    async def post(self):
        body = self.json()
        await self.answer(lambda: _part("catalogue", "describe_operators")(body.get("document", body)))


class Data(Api):
    """The data of a running model as files."""

    async def get(self, key, what):
        session = self.studio.session(key)
        if what == "timeseries.csv":
            text = await self.result(session.timeseries_csv)
            self.attach(f"{session.title()}_measurements.csv", "text/csv; charset=UTF-8")
            self.finish(text)
            return
        arrays = await self.result(session.state_arrays if what == "state.npz" else session.recording_arrays)
        name = f"{session.title()}_" + (f"step_{session.step_number}.npz" if what == "state.npz" else "recording.npz")
        folder = tempfile.TemporaryDirectory(prefix="biolgca-studio-")
        try:
            path = Path(folder.name) / "data.npz"
            await self.studio.run(functools.partial(np.savez_compressed, path, **arrays))
            del arrays
            await self.file(path, name, "application/octet-stream")
        finally:
            folder.cleanup()


class Sweeps(Api):
    async def post(self):
        from .sweeps import MAX_JOBS, Sweep

        body = self.json()
        async with self.studio.sweeping:
            if any(sweep.status == "running" for sweep in self.studio.sweeps.values()):
                raise tornado.web.HTTPError(409, "another comparison is running; stop it or wait for its end")
            sweep = await self.result(lambda: Sweep(body, self.studio.assets, self.studio.plugins))
            self.studio.sweeps[sweep.id] = sweep
        while len(self.studio.sweeps) > MAX_JOBS:
            del self.studio.sweeps[next(iter(self.studio.sweeps))]
        self.set_header("Content-Type", "application/json")
        self.finish(json.dumps(finite(sweep.state())))


class SweepState(Api):
    def prepare(self):
        super().prepare()
        self.sweep = self.studio.sweeps.get(self.path_args[0])
        if self.sweep is None:
            raise tornado.web.HTTPError(404, "this comparison is not kept any more; run it again")

    async def get(self, _key, as_csv=None):
        if as_csv:
            self.attach("comparison.csv", "text/csv; charset=UTF-8")
            self.finish(self.sweep.csv())
        else:
            await self.answer(self.sweep.state)

    async def delete(self, _key, _as_csv=None):
        self.sweep.cancel()
        await self.answer(self.sweep.state)


class NotFound(Api):
    def get(self, *_):
        raise tornado.web.HTTPError(404, f"there is nothing at {self.request.path}")

    post = put = delete = get


# ------------------------------------------------------------------ WebSocket

class Socket(Guard, tornado.websocket.WebSocketHandler):
    """Carries the messages of a session. Commands run one after another in a worker thread; acknowledgements and
    the first half of a pause take effect at once, also while a slow command runs."""

    session: Session | None = None

    def check_origin(self, origin):
        return True  # Guard.prepare compared it with the host, more strictly

    async def open(self):
        self.set_nodelay(True)  # else a small frame waits up to 40 ms for the receipt of the one before
        studio, self.key = self.studio, self.get_query_argument("session", "")
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", self.key):
            self.close(4400, "a session needs a name of letters and digits")
            return
        self.queue: asyncio.Queue = asyncio.Queue()
        before = studio.sockets.get(self.key)
        if self.key not in studio.sessions:
            if not studio.room():
                self.deliver({"type": "notice", "level": "error", "message": f"{MAX_SESSIONS} windows are open already; close one of them"})
                self.close(TOO_MANY, "too many windows")
                return
            studio.sessions[self.key] = Session(studio.assets, _nobody)
        studio.sockets[self.key] = self
        if before is not None:  # a connection that broke unnoticed, or a copy of the tab
            before.close(TAKEN_OVER, "opened again elsewhere")
        self.session, loop = studio.sessions[self.key], asyncio.get_running_loop()
        self.session.left_at = None
        async with studio.doors.setdefault(self.key, asyncio.Lock()):  # attaching waits for a step: one after another
            if studio.sockets.get(self.key) is self:
                await studio.run(self.session.attach, functools.partial(_forward, loop, self))
            if self.key not in studio.sockets:  # it closed meanwhile, and nobody else came
                self.session.detach()
        if studio.sockets.get(self.key) is self:
            self.worker = asyncio.create_task(self._work())

    def get_compression_options(self):
        return {"compression_level": 1, "mem_level": 5}  # frames of mostly empty nodes shrink to a tenth

    def deliver(self, message):
        """Send a message; in the thread of the server."""
        if self.ws_connection is None or self.ws_connection.is_closing():
            return
        with contextlib.suppress(tornado.websocket.WebSocketClosedError, tornado.iostream.StreamClosedError):
            if isinstance(message, bytes):
                self.write_message(message, binary=True)
            else:
                self.write_message(json.dumps(finite(message), allow_nan=False))

    def on_message(self, text):
        if self.session is None:
            return
        try:
            message = json.loads(text)
            kind = message["type"]
        except (ValueError, TypeError, KeyError, RecursionError):
            self.deliver({"type": "notice", "level": "error", "message": "the server got a message that it does not understand"})
            return
        if kind == "ack":
            with contextlib.suppress(ValueError, TypeError, KeyError):
                self.session.do_ack(message)
            return
        self.queue.put_nowait(self.session.receive(message))

    async def _work(self):
        """The commands in the order they came. A walk of many steps does not hold up the others."""
        walk = None
        while True:
            message = await self.queue.get()
            if message["type"] == "step":
                if walk is not None:
                    await walk  # steps of two commands add up
                walk = asyncio.create_task(self._answer(message))
                if message.get("n", 1) == 1:
                    await walk
            else:
                await self._answer(message)

    async def _answer(self, message):
        self.deliver(await self.studio.run(self.session.answer, message))

    def on_close(self):
        if self.session is None or self.studio.sockets.get(self.key) is not self:
            if hasattr(self, "worker"):
                self.worker.cancel()
            return
        del self.studio.sockets[self.key]
        self.session.detach()
        if hasattr(self, "worker"):
            self.worker.cancel()


def _forward(loop, target, message):
    """From the thread of a session to that of the server."""
    with contextlib.suppress(RuntimeError):  # the server stopped
        loop.call_soon_threadsafe(target.deliver, message)


# --------------------------------------------------------------------- server

def make_app(studio: Studio) -> tornado.web.Application:
    return _Application([
        (r"/", Page),
        (r"/static/(.*)", Static, {"path": str(STATIC)}),
        (r"/api/catalogue", Catalogue),
        (r"/api/gallery", Gallery),
        (r"/api/gallery/(.+)", Gallery),
        (r"/api/lessons", Lessons),
        (r"/api/lessons/([a-z0-9_]+)", Lessons),
        (r"/api/start", Start),
        (r"/api/open", Open),
        (r"/api/export/(model|python|project)", Export),
        (r"/api/blocks/check", CheckBlocks),
        (r"/api/operators/describe", Describe),
        (r"/api/session/([A-Za-z0-9_-]+)/(timeseries\.csv|state\.npz|recording\.npz)", Data),
        (r"/api/sweep", Sweeps),
        (r"/api/sweep/([0-9a-f]+)(\.csv)?", SweepState),
        (r"/ws", Socket),
        (r"/.*", NotFound),
    ], studio=studio, websocket_max_message_size=MAX_MESSAGE, websocket_ping_interval=20, websocket_ping_timeout=20,
        log_function=_log, compress_response=True)


def _log(handler) -> None:
    """Quiet: only what the server itself got wrong."""
    if handler.get_status() >= 500 and handler.get_status() != 501:
        tornado.log.access_log.error("%d %s", handler.get_status(), handler.request.path)  # without the query: it may hold the token


def bind(port: int, host: str = "127.0.0.1", tries: int = 50):
    """Sockets at ``port``, or at the next one that is free; ``(sockets, port)``."""
    for candidate in range(port, min(port + tries, 65536)) if port else (0,):
        try:
            sockets = tornado.netutil.bind_sockets(candidate, host, family=socket.AF_INET if ":" not in host else socket.AF_INET6,
                                                   reuse_port=False)
        except OSError:
            continue
        return sockets, sockets[0].getsockname()[1]
    raise RuntimeError(f"none of the ports {port} to {port + tries - 1} can be used; choose another one with --port")


def has_display() -> bool:
    """Whether a browser started here would be seen by the user."""
    if os.environ.get("SSH_CONNECTION") or os.environ.get("SSH_TTY"):
        return False
    return not sys.platform.startswith("linux") or bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def tunnel(port: int) -> str:
    """The command that the user runs on their own computer to reach this server."""
    import getpass

    try:
        user = getpass.getuser()
    except (KeyError, OSError):  # a container without the user
        user = "user"
    connection = os.environ.get("SSH_CONNECTION", "").split()
    # the address under which the user's computer reached this one, if they are logged in from there
    host, ssh_port = (connection[2], connection[3]) if len(connection) == 4 else (socket.gethostname(), "22")
    return f"ssh -N -L {port}:127.0.0.1:{port} {'' if ssh_port == '22' else f'-p {ssh_port} '}{user}@{host}"


def announce(url: str, port: int, opened: bool) -> None:
    lines = ["", "  biolgca Studio is running", "", f"    {url}", ""]
    if not has_display():
        lines += ["  On another computer? Run this there in a terminal, leave it open, and then open the address above:", "",
                  f"    {tunnel(port)}", ""]
    elif not opened:
        lines += ["  Open this address in your browser.", ""]
    print("\n".join([*lines, "  Stop it with Ctrl+C.", ""]), flush=True)


class Running:
    """The interface as it runs in the background, e.g. of a notebook: ``url`` and ``stop()``."""

    def __init__(self, model=None, *, port=8765, host="127.0.0.1", token=None, plugins=()):
        self.studio = Studio(model, token or os.environ.get("BIOLGCA_STUDIO_TOKEN"), plugins)
        if model is not None:  # a file that cannot be opened is told here, not in the page
            self.studio.first_document()
        self.sockets, self.port = bind(port, host)
        self.url = f"http://{'127.0.0.1' if host in ('localhost', '0.0.0.0', '') else host}:{self.port}/?token={self.studio.token}"
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stopping: asyncio.Event | None = None
        self._thread: threading.Thread | None = None

    def once(self) -> str:
        """An address for the browser that is started here. Other users of the computer can read it in the list of
        processes, so it does not hold the token and works only the first time.
        """
        self.studio.ticket = secrets.token_urlsafe(24)
        return f"{self.url.partition('?')[0]}?once={self.studio.ticket}"

    async def main(self, ready=None):
        self._loop, self._stopping = asyncio.get_running_loop(), asyncio.Event()
        server = tornado.httpserver.HTTPServer(make_app(self.studio), max_body_size=MAX_UPLOAD, max_buffer_size=MAX_UPLOAD + 1024 ** 2)
        server.add_sockets(self.sockets)
        cleaner = asyncio.create_task(self.studio.sweep_up())
        self.studio.pool.submit(_warm_up)
        if ready is not None:
            ready.set()
        try:
            await self._stopping.wait()
        finally:
            cleaner.cancel()
            server.stop()
            self.studio.close()
            await asyncio.sleep(0.05)  # the browsers hear that the server stops

    def start(self) -> Running:
        """Serve in a thread of its own."""
        ready = threading.Event()
        self._thread = threading.Thread(target=lambda: asyncio.run(self.main(ready)), daemon=True, name="biolgca-studio")
        self._thread.start()
        ready.wait(10)
        return self

    def stop(self) -> None:
        """End the server and the models that run in it."""
        if self._loop is not None and not self._loop.is_closed():
            with contextlib.suppress(RuntimeError):
                self._loop.call_soon_threadsafe(self._stopping.set)
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(10)

    def __repr__(self) -> str:
        return f"<biolgca Studio at {self.url}>"

    def _repr_html_(self) -> str:
        return f'<a href="{self.url}" target="_blank" rel="noopener">Open biolgca Studio</a>'


def keep_memory() -> None:
    """Keep freed memory in this process instead of giving it back to the system after every array (glibc only).

    A step makes and frees arrays of some megabytes. Without this the system has to clear new pages for them
    again and again, which takes a third of the time of a step on lattices of 80 x 80 nodes.
    """
    if not sys.platform.startswith("linux"):
        return
    import ctypes

    with contextlib.suppress(OSError, AttributeError):  # another C library, e.g. musl
        mallopt = ctypes.CDLL(None).mallopt
        # M_MMAP_THRESHOLD, M_TRIM_THRESHOLD, M_TOP_PAD, and M_ARENA_MAX, as every thread would keep memory of its own
        for option, size in ((-3, 32 * 1024 ** 2), (-1, 256 * 1024 ** 2), (-2, 16 * 1024 ** 2), (-8, 4)):
            mallopt(option, size)


def serve(model=None, *, port=8765, host="127.0.0.1", open_browser=True, token=None, plugins=(), quiet=False) -> None:
    """Serve until Ctrl+C (or the process is asked to end)."""
    keep_memory()  # this process belongs to the interface; a notebook that launches it does not
    running = Running(model, port=port, host=host, token=token, plugins=plugins)
    opened = open_browser and has_display()

    async def main():
        for name in ("SIGTERM", "SIGHUP"):  # asked to end; the terminal or the connection to this computer was closed
            with contextlib.suppress(NotImplementedError, RuntimeError, ValueError, AttributeError):  # Windows; not the main thread
                number = getattr(signal, name)
                if signal.getsignal(number) is not signal.SIG_IGN:  # nohup: go on when the connection ends
                    asyncio.get_running_loop().add_signal_handler(number, running.stop)
        if not quiet:
            announce(running.url, running.port, opened)
        if opened:
            import webbrowser

            asyncio.get_running_loop().run_in_executor(running.studio.pool, webbrowser.open, running.once())
        await running.main()

    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n  biolgca Studio stopped.", flush=True)


if __name__ == "__main__":
    serve(port=int(sys.argv[1]) if len(sys.argv) > 1 else 8765, token=sys.argv[2] if len(sys.argv) > 2 else None, open_browser=False)
