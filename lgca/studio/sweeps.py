"""Sweeps of the interface: the model of a document for several values and seeds, in processes of their own.

Runs go to a few worker processes and use the compiled core where the model does (:func:`run`). Values are set in the
document, not in the finished model: patterns of starting cells and fields are then
drawn for the size of the lattice and the seed of the run.
"""

from __future__ import annotations

import csv
import io
import itertools
import math
import multiprocessing
import os
import re
import secrets
import sys
import threading
import time
from collections import deque
from collections.abc import Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from copy import deepcopy
from dataclasses import replace

import numpy as np

from ..fast import available
from . import documents, python_rules
from .messages import explain
from .replay import core_version
from .session import StudioError

MAX_RUNS = 5000
MAX_JOBS = 20  # finished sweeps that are kept for their tables
MAX_WORKERS = 8
AT_ONCE = 0.01  # seconds of steps between two looks at what else there is to do


def _processors() -> int:
    """The processors that this process may use: fewer than the machine has under ``taskset`` or a batch system."""
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1


def run(spec, names, backend):
    """One run, in pieces of about ``AT_ONCE``: a generator that yields after each of them and returns the
    measurements ``names`` (:func:`lgca.studio.frames.measure`) of the last state, and what ran it."""
    from ..model import build_model
    from .frames import finite, measure

    model, left, number = build_model(spec, backend=backend), spec.time.steps, 1
    while left > 0:
        started, number = time.perf_counter(), min(number, left)
        if model.backend is not None:
            model.backend.advance(model, number)
        else:
            for _ in range(number):
                model.step()
        left -= number
        if time.perf_counter() - started < AT_ONCE / 2:
            number *= 2
        yield
    values = measure(model.lgca, list(spec.state.fields))
    unknown = [name for name in names if name not in values]
    if unknown:
        raise ValueError(f"the model has no measurement {unknown[0]!r}; it has {', '.join(values)}")
    numpy = model.backend is None or model.backend.unsupported
    return finite([values[name] for name in names]), f"numpy {np.__version__}" if numpy else f"lgca_core {core_version()}"


def _prepare(path, plugins, python):
    """In a worker process, before its first run: find and import the user's own rules."""
    from importlib import import_module

    from tqdm.std import tqdm

    from .server import keep_memory

    keep_memory()
    threading.Thread(target=_end_with_parent, daemon=True).start()
    # tqdm makes a lock shared by processes even for hidden bars; one of a run that is stopped would be left behind
    tqdm.set_lock(threading.RLock())
    sys.path[:] = path
    for module in plugins:
        import_module(module)
    if python:
        python_rules.enable()


def _end_with_parent():
    """End this worker when the server is gone, however it ended: nobody would ever collect its results."""
    parent = multiprocessing.parent_process()
    if parent is not None:
        parent.join()
        os._exit(1)


def _run(spec, names, backend, ids=()):
    """One run in a worker process: ``(measurements, what ran it, None)``, or ``(None, None, what went wrong)``."""
    going = run(spec, names, backend)
    try:
        while True:
            next(going)
    except StopIteration as end:
        return *end.value, None
    except Exception as exc:  # noqa: BLE001 - explained here, where its traceback is
        return None, None, explain(exc, ids)["message"]


# ---------------------------------------------------------------- the values

_TOKEN = re.compile(r"\.?([A-Za-z_][\w ]*|\$\w+)|\[(\d+)\]")


def _tokens(path: str) -> list:
    tokens, position = [], 0
    while position < len(path):
        match = _TOKEN.match(path, position)
        if match is None:
            raise StudioError(f"{path!r} is not a place in a model")
        tokens.append(match[1] if match[1] is not None else int(match[2]))
        position = match.end()
    return tokens


def with_value(document, path: str, value) -> dict:
    """``document`` with ``value`` at ``path``: ``"r3.parameters.beta"`` with the id of a rule, or a path in the
    model, e.g. ``"state.density"``. Rules can also be counted, ``"dynamics.operators[0].parameters.beta"``;
    as in lgca, rules that are switched off do not count.
    """
    document = {**document, "model": deepcopy(document["model"])}
    model, rules = document["model"], document["model"]["dynamics"]["operators"]
    identifier, _, rest = path.partition(".")
    rule = next((rule for rule in rules if rule.get("_id") == identifier), None)
    if rule is not None:
        if rule.get("_muted"):
            raise StudioError("this rule is switched off; switch it on to vary its parameters", identifier)
        node, tokens = rule, _tokens(rest)
    else:
        node, tokens = model, _tokens(path.removeprefix("model."))
        if tokens[:2] == ["dynamics", "operators"] and len(tokens) > 3 and isinstance(tokens[2], int):
            running = [rule for rule in rules if not rule.get("_muted")]
            if tokens[2] >= len(running):
                raise StudioError(f"there is no rule {tokens[2] + 1}")
            node, tokens = running[tokens[2]], tokens[3:]
        elif tokens[:1] not in (["state"], ["space"], ["dynamics"]):
            raise StudioError(f"{path!r} is no parameter of this model")
    if not tokens:
        raise StudioError(f"{path!r} is a rule; give one of its parameters")
    for position, token in enumerate(tokens):
        last = position == len(tokens) - 1
        if isinstance(token, int):
            if not isinstance(node, list) or token >= len(node):
                raise StudioError(f"{path!r} is no parameter of this model")
        elif not isinstance(node, dict) or not last and token not in node:
            # a parameter that is not set has its default and may be missing; what holds it may not
            raise StudioError(f"{path!r} is no parameter of this model")
        if last:
            node[token] = value
        else:
            node = node[token]
    return document


# ------------------------------------------------------------------- the job

class Sweep:
    """A sweep that runs in the background; :meth:`state` tells how far it is."""

    def __init__(self, request: Mapping, assets, plugins=()):
        document, changes = request.get("document"), request.get("changes") or {}
        documents.checked(document)
        if not isinstance(changes, Mapping) or not 1 <= len(changes) <= 2:
            raise StudioError("choose one or two parameters to vary")
        for path, values in changes.items():
            if not isinstance(values, Sequence) or isinstance(values, str) or not values:
                raise StudioError(f"give the values of {path}")
        self.id = secrets.token_hex(6)
        self.document, self.paths = document, list(changes)
        self.measures = [request["measure"]] if isinstance(request.get("measure"), str) else list(request.get("measure") or ["cells"])
        self.steps = int(request.get("steps") or 100)
        if not 0 <= self.steps <= 10_000_000:
            raise StudioError("the number of steps must be between 0 and 10 million")
        seeds = request.get("seeds", 1)
        if isinstance(seeds, Sequence):
            seeds = [int(seed) for seed in seeds]
        else:
            first = (document["model"].get("time") or {}).get("seed")
            first = int(np.random.SeedSequence().generate_state(1)[0]) % 1_000_000 if first is None else int(first)
            seeds = range(first, first + int(seeds))
        number = math.prod(map(len, changes.values())) * (seeds.stop - seeds.start if isinstance(seeds, range) else len(seeds))
        if number > MAX_RUNS:  # before the list of them is made
            raise StudioError(f"these are {number:,} runs; at most {MAX_RUNS:,} fit in one comparison. Choose fewer values or "
                              "fewer repeats")
        self.combinations = list(itertools.product(*changes.values()))
        self.jobs = [(values, seed) for values in self.combinations for seed in seeds]
        if not self.jobs:
            raise StudioError("give at least one repeat")
        self.assets, self.plugins = assets, tuple(plugins)
        self.backend = "fast" if available() and (document.get("studio") or {}).get("backend") != "numpy" else "numpy"
        self._spec(*self.jobs[0])  # a document or path that is wrong is told at once, not by every run
        self.rows: list[dict | None] = [None] * len(self.jobs)
        self.status, self.error = "running", None
        self.started, self.ended = time.time(), None
        self.pool: ProcessPoolExecutor | None = None
        self.lock = threading.Lock()
        self._start()

    def _start(self) -> None:
        self.thread = threading.Thread(target=self._work, daemon=True, name="biolgca-studio-sweep")
        self.thread.start()

    def _spec(self, values, seed):
        document = self.document
        for path, value in zip(self.paths, values):
            document = with_value(document, path, value)
        model = {**document["model"], "time": {**(document["model"].get("time") or {}), "seed": seed, "steps": self.steps}}
        spec, ids = documents.spec_from_document({**document, "model": model}, self.assets)
        self.ids = ids
        return replace(spec, analysis=None)

    def _work(self):
        from ..study import _start_method

        workers = min(max(1, _processors() // 2), MAX_WORKERS, len(self.jobs))
        environment = _single_threaded()
        try:
            with self.lock:
                if self.status != "running":
                    return
                self.pool = ProcessPoolExecutor(workers, mp_context=_start_method(), initializer=_prepare,
                                                initargs=(list(sys.path), self.plugins, python_rules.enabled()))
            futures, waiting = {}, deque(range(len(self.jobs)))
            with environment:
                while futures or waiting:
                    while waiting and len(futures) < 3 * workers:  # not all at once: each holds the arrays of its model
                        if self.status != "running":
                            return
                        index = waiting.popleft()
                        values, seed = self.jobs[index]
                        try:
                            spec = self._spec(values, seed)
                        except Exception as exc:  # noqa: BLE001 - this value is not possible; others may be
                            self._finish(index, None, None, explain(exc, self.ids)["message"])
                            continue
                        futures[self.pool.submit(_run, spec, self.measures, self.backend, self.ids)] = index
                    for future in wait(futures, return_when=FIRST_COMPLETED).done:
                        if self.status != "running":
                            return
                        error = future.exception()
                        if isinstance(error, BrokenProcessPool):
                            raise error
                        self._finish(futures.pop(future), *((None, None, explain(error)["message"]) if error else future.result()))
            failed = [row for row in self.rows if row["error"]]
            if len(failed) == len(self.rows):
                self.error = failed[0]["error"]
            self._end("failed" if self.error else "done")
        except Exception as exc:  # noqa: BLE001 - told to the browser with the next question
            if self.status == "running":
                self.error = ("the processes of the comparison stopped, perhaps for lack of memory; try fewer or shorter runs"
                              if isinstance(exc, BrokenProcessPool) else f"{type(exc).__name__}: {exc}")
                self._end("failed")
        finally:
            if self.pool is not None:
                self.pool.shutdown(wait=False, cancel_futures=True)

    def _finish(self, index, results, engine, error):
        values, seed = self.jobs[index]
        self.rows[index] = {"values": list(values), "seed": seed, "result": None if results is None else results[0],
                            "results": None if results is None else dict(zip(self.measures, results)), "backend": engine, "error": error}

    def _end(self, status):
        with self.lock:
            if self.status == "running":
                self.status, self.ended = status, time.time()

    def cancel(self) -> None:
        """Stop: runs that are under way are ended, what is finished stays."""
        self._end("cancelled")
        with self.lock:
            pool = self.pool
        if pool is not None:
            processes = getattr(pool, "_processes", None)  # this very dict: a worker that is just being started joins it
            pool.shutdown(wait=False, cancel_futures=True)  # waits for that worker, and lets no other start
            for process in list((processes or {}).values()):
                process.terminate()

    def state(self) -> dict:
        rows = [row for row in self.rows if row is not None]
        return {"id": self.id, "state": self.status, "done": len(rows), "total": len(self.jobs), "paths": self.paths, "steps": self.steps,
                "measures": self.measures, "rows": rows, "failed": sum(row["error"] is not None for row in rows), "error": self.error,
                "seconds": round((self.ended or time.time()) - self.started, 1)}

    def csv(self) -> str:
        """One row per run, from which all that is shown can be calculated again."""
        from ..model import _package_version

        file, version = io.StringIO(), _package_version()
        writer = csv.writer(file, lineterminator="\n")
        rows = [row for row in self.rows if row is not None]
        failed = any(row["error"] for row in rows)
        writer.writerow([*(self._name(path) for path in self.paths), "seed", "steps", *self.measures, "backend", "biolgca",
                         *(["error"] if failed else [])])
        for row in rows:
            results = row["results"] or {}
            writer.writerow([*row["values"], row["seed"], self.steps, *(results.get(name) for name in self.measures),
                             row["backend"], version, *([row["error"] or ""] if failed else [])])
        return file.getvalue()

    def _name(self, path) -> str:
        """The path with the name of the rule in place of its id, which means nothing outside this document."""
        identifier, _, rest = path.partition(".")
        rule = next((rule for rule in self.document["model"]["dynamics"]["operators"] if rule.get("_id") == identifier), None)
        titled = ((rule or {}).get("parameters") or {}).get("title")
        return path if rule is None else f"{rule.get('_label') or titled or rule.get('name') or rule.get('type')}.{rest.removeprefix('parameters.')}"


class _single_threaded:
    """Worker processes that start inside use one thread for linear algebra: there is one of them per CPU."""

    NAMES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")

    def __enter__(self):
        self.old = {name: os.environ.get(name) for name in self.NAMES}
        os.environ.update(dict.fromkeys(self.NAMES, "1"))

    def __exit__(self, *exc):
        for name, value in self.old.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def in_worker() -> bool:
    """Whether this process is a worker that imports the script which started the interface."""
    return multiprocessing.current_process().name != "MainProcess"
