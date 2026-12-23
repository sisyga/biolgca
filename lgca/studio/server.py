"""The web server of the interface (docs/development/studio.md)."""

from __future__ import annotations

import asyncio
import functools
import hmac
import json
import secrets
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import tornado.web
import tornado.websocket

from .catalogue import catalogue
from .documents import AssetStore, document_from_spec
from .gallery import gallery, load
from .session import Session

STATIC = Path(__file__).parent / "static"
LOCAL = {"localhost", "127.0.0.1", "[::1]"}
COOKIE = "biolgca_studio"


class Studio:
    """What the requests share: the arrays of the documents, the running models, the token."""

    def __init__(self, start=None, token=None):
        self.token = token or secrets.token_urlsafe(24)
        self.assets = AssetStore()
        self.sessions: dict[str, Session] = {}
        self.sockets: dict[str, Socket] = {}
        self.start = start
        self.pool = ThreadPoolExecutor(4)


class Guard:
    """Only the user's own browser: a local host name, the same origin and the token."""

    def prepare(self):
        studio: Studio = self.settings["studio"]
        host = self.request.host
        name = host.rpartition(":")[0] if host.rpartition(":")[2].isdigit() else host
        origin = self.request.headers.get("Origin")
        if name not in LOCAL or (origin and origin.partition("://")[2] != host):
            raise tornado.web.HTTPError(403, "not a local request")
        given = self.get_query_argument("token", None) or self.get_cookie(COOKIE) or ""
        header = self.request.headers.get("Authorization", "")
        if header.startswith("token "):
            given = header[6:]
        if not hmac.compare_digest(given.encode(), studio.token.encode()):
            raise tornado.web.HTTPError(403, "open the address with the token that `biolgca studio` printed")
        self.studio = studio


class Page(Guard, tornado.web.RequestHandler):
    def get(self):
        self.set_cookie(COOKIE, self.studio.token, httponly=True, samesite="Strict")
        self.set_header("Cache-Control", "no-store")
        self.finish((STATIC / "index.html").read_text(encoding="utf-8"))


class Static(tornado.web.StaticFileHandler):
    def set_extra_headers(self, path):
        self.set_header("Cache-Control", "no-cache")


class Api(Guard, tornado.web.RequestHandler):
    def write_error(self, status_code, **kwargs):
        exc = kwargs.get("exc_info", (None, None))[1]
        message = getattr(exc, "log_message", None) or str(exc)
        self.finish(json.dumps({"error": {"message": message}}))

    async def run(self, function, *args):
        """``function`` in a worker thread; its errors are the user's to read."""
        try:
            answer = await asyncio.get_running_loop().run_in_executor(self.studio.pool, functools.partial(function, *args))
        except (KeyError, TypeError, ValueError, RuntimeError, NotImplementedError) as exc:
            raise tornado.web.HTTPError(400, str(exc).replace("%", "%%")) from exc
        self.set_header("Content-Type", "application/json")
        self.finish(json.dumps(answer))


class Catalogue(Api):
    async def get(self):
        await self.run(catalogue)


class Gallery(Api):
    async def get(self, identifier=None):
        await self.run(gallery if identifier is None else lambda: document_from_spec(load(identifier), self.studio.assets))


class Start(Api):
    async def get(self):
        await self.run(lambda: document_from_spec(self.studio.start or load("example:alignment"), self.studio.assets))


class Socket(Guard, tornado.websocket.WebSocketHandler):
    def open(self):
        self.key = self.get_query_argument("session")
        loop = asyncio.get_running_loop()
        self.studio.sockets[self.key] = self
        if self.key not in self.studio.sessions:
            def emit(message, key=self.key):
                loop.call_soon_threadsafe(self.studio.sockets[key].deliver, message)

            self.studio.sessions[self.key] = Session(self.studio.assets, emit)
        self.session = self.studio.sessions[self.key]
        self.session.acked = self.session.frame_number

    def get_compression_options(self):
        return {"compression_level": 1}

    def deliver(self, message):
        if self.ws_connection is not None:
            self.write_message(message if isinstance(message, bytes) else json.dumps(message), binary=isinstance(message, bytes))

    async def on_message(self, text):
        message = json.loads(text)
        if message.get("type") == "ack":
            self.session.do_ack(message)
            return
        answer = {"re": message.get("id"), "ok": True}
        try:
            answer.update(await asyncio.get_running_loop().run_in_executor(self.studio.pool, self.session.handle, message))
        except Exception as exc:  # noqa: BLE001 - whatever the model raises is shown to the user
            answer.update(ok=False, error={"message": str(exc)})
        self.deliver(answer)


def make_app(studio: Studio) -> tornado.web.Application:
    return tornado.web.Application([
        (r"/", Page),
        (r"/static/(.*)", Static, {"path": str(STATIC)}),
        (r"/api/catalogue", Catalogue),
        (r"/api/gallery", Gallery),
        (r"/api/gallery/(.+)", Gallery),
        (r"/api/start", Start),
        (r"/ws", Socket),
    ], studio=studio, websocket_max_message_size=256 * 1024 ** 2)


def serve(model=None, *, port=8765, host="127.0.0.1", open_browser=True, token=None):
    async def main():
        studio = Studio(model, token)
        make_app(studio).listen(port, host)
        print(f"biolgca Studio runs at http://{host}:{port}/?token={studio.token}")
        await asyncio.Event().wait()

    asyncio.run(main())


if __name__ == "__main__":
    import sys

    serve(port=int(sys.argv[1]) if len(sys.argv) > 1 else 8765, token=sys.argv[2] if len(sys.argv) > 2 else None)
