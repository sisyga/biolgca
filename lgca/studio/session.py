"""One running model of the interface: a thread that steps it, and the commands of the browser.

Three rules keep the thread and the commands apart:

- The model is touched only under ``lock``, which the thread takes for one step at a time and leaves to a
  waiting command first (:meth:`Session._touch`). So a command waits for one step at most.
- Commands that change the model come one after another (``commands``); ``play``, ``pause``, ``step``,
  ``speed`` and ``ack`` do not wait for them. A ``pause`` also ends a long ``step`` that was sent before it.
- The browser acknowledges frames. With two under way none is sent; what it missed comes with the next one,
  so there is never a backlog, however slow the connection is.
"""

from __future__ import annotations

import contextlib
import gc
import json
import math
import re
import sys
import threading
import time
from array import array
from collections import deque
from collections.abc import Mapping
from copy import deepcopy

import numpy as np

from ..cells import forget_the_dead
from ..fast import available
from ..fields import PDEOperator
from ..gpu import CardLostError, reason_not_to
from ..gpu import reason_against as no_card
from ..model import CompiledModel, ModelContext, _compile_running, _try_step, build_model
from ..pipeline import BoltzmannReorientationOperator
from ..regular import LARGE
from . import documents, python_rules
from .frames import (
    Look,
    card_arrays,
    describe_measures,
    finite,
    frame_arrays,
    inspect,
    measure,
    measure_cells,
    pack,
    smallest,
)
from .messages import collect_warnings, explain, explain_warnings
from .patterns import MAX_CHANNELS, MAX_NODES
from .replay import core_version, engine

ANY = 10 ** 9            # steps: as many as the graphics card makes in the time of a picture
ENGINES = {"numpy": "NumPy", "fast": "the compiled core", "gpu": "the graphics card"}
UNDER_WAY = 2            # frames sent and not acknowledged
FASTEST = 30             # frames per second of a run "as fast as possible": each takes time from the steps
LONGEST_BATCH = 1.0      # seconds between two frames, also where the steps of one frame take longer
UNWATCHED = 120.0        # seconds that a run goes on after its browser went away
MAX_SNAPSHOTS = 20
MAX_SNAPSHOT_BYTES = 4e8 if sys.platform == "emscripten" else 1e9  # of these 20; the newest one stays, however large it is
MAX_KEPT = 20  # states that the user keeps on purpose, in addition
MOST_DEAD = 200_000      # cells whose traits are kept in any case
MAX_LOG = 5000           # changes of a run that a script can repeat
MAX_POINTS_SENT = 4000   # of the measurements, when a browser gets those of the whole run at once


class StudioError(ValueError):
    """An error for the user of the interface; ``operator`` is the id of the rule it belongs to."""

    def __init__(self, message, operator=None, path=None):
        super().__init__(message)
        self.operator, self.path = operator, path


class History:
    """The measurements of every step of a run, one array per name."""

    LIMIT = 400_000  # steps kept; beyond it every second one is dropped, again and again

    def __init__(self):
        self.steps = array("q")
        self.values: dict[str, array] = {}
        self.every = 1
        self.sent = 0  # how many the browser has

    def __len__(self):
        return len(self.steps)

    def wants(self, step) -> bool:
        return step % self.every == 0

    def add(self, step: int, values: Mapping[str, float]) -> None:
        if len(self.steps) and self.steps[-1] >= step:  # the same step measured again, e.g. after painting
            self.cut(step)
        for name in values:
            if name not in self.values:  # e.g. families, counted from the first mutation on
                self.values[name] = array("d", [math.nan] * len(self.steps))
        self.steps.append(step)
        for name, column in self.values.items():
            column.append(values.get(name, math.nan))
        if len(self.steps) > self.LIMIT:
            self.every *= 2
            kept = [index for index, at in enumerate(self.steps) if at % self.every == 0]
            self.sent = sum(index < self.sent for index in kept)
            self.steps = array("q", [self.steps[index] for index in kept])
            self.values = {name: array("d", [column[index] for index in kept]) for name, column in self.values.items()}

    def extend(self, first: int, values: Mapping[str, np.ndarray]) -> None:
        """The measurements of several steps, one after the other from ``first`` on."""
        steps = np.arange(first, first + len(next(iter(values.values()))))
        chosen = steps % self.every == 0
        if len(self.steps) + chosen.sum() > self.LIMIT or len(self.steps) and self.steps[-1] >= first:
            for row, step in enumerate(steps):
                if self.wants(int(step)):
                    self.add(int(step), {name: float(column[row]) for name, column in values.items()})
            return
        for name in values:
            if name not in self.values:
                self.values[name] = array("d", [math.nan] * len(self.steps))
        self.steps.extend(steps[chosen].tolist())
        for name, column in self.values.items():
            column.extend(np.asarray(values[name], dtype=float)[chosen].tolist() if name in values else [math.nan] * int(chosen.sum()))

    def cut(self, step: int) -> None:
        """Forget ``step`` and all later ones."""
        keep = int(np.searchsorted(np.asarray(self.steps), step))
        del self.steps[keep:]
        for column in self.values.values():
            del column[keep:]
        self.sent = min(self.sent, keep)

    def news(self) -> dict:
        """What the browser does not have yet, as the ``series`` of a frame; thinned out if it is a lot."""
        chosen = range(self.sent, len(self.steps))
        if len(chosen) > MAX_POINTS_SENT:
            stride = -(-len(chosen) // MAX_POINTS_SENT)
            chosen = [*chosen[:-1:stride], chosen[-1]]
        self.sent = len(self.steps)
        # counts are whole numbers, and shorter without ".0"
        def shown(value):
            return None if not math.isfinite(value) else int(value) if value.is_integer() else float(f"{value:.7g}")

        return {"steps": [self.steps[index] for index in chosen],
                "values": {name: [shown(column[index]) for index in chosen] for name, column in self.values.items()}}

    def copy(self) -> History:
        other = History()
        other.steps, other.every = self.steps[:], self.every
        other.values = {name: column[:] for name, column in self.values.items()}
        return other


class Recording:
    """The channel counts of a run every ``every`` steps, up to a memory limit."""

    def __init__(self, every=1, limit_mb=500):
        self.every, self.limit = max(1, int(every)), max(1.0, float(limit_mb)) * 1e6
        self.on, self.full = True, False
        self.steps: list[int] = []
        self.counts: list[np.ndarray] = []
        self.size = 0
        self.about: dict | None = None  # the model that was recorded, noted when the recording ends

    def add(self, step, counts) -> None:

        if not self.on or step % self.every or self.steps and self.steps[-1] >= step:
            return
        counts = np.array(smallest(counts))
        if self.size + counts.nbytes > self.limit:
            self.on, self.full = False, True
            return
        self.steps.append(step)
        self.counts.append(counts)
        self.size += counts.nbytes


class Session:
    """A model that runs, pauses and changes; ``emit(message)`` gets dicts (JSON) and bytes (frames)."""

    def __init__(self, assets, emit):
        self.assets, self.emit = assets, emit
        self.lock = threading.RLock()       # the model and everything that belongs to its state
        self.commands = threading.RLock()   # one command that changes the model at a time
        self.turn = threading.Condition()   # a waiting command goes before the next step
        self.waiting = 0
        self.wake = threading.Event()
        self.interrupts = 0                 # grows with every pause that is asked for
        self.model: CompiledModel | None = None
        self.document = None
        self.ids: list = []
        self.playing = self.closed = False
        self.wanted = "fast" if available() else "numpy"  # what shall run the rules: also "gpu"
        self.steps_per_frame, self.fps = 1, 12.0
        # unlike the run of an earlier server that the same page may have watched
        self.run_number = int(time.time()) % 10_000_000
        self.frame_number = self.acked = 0
        self.want_frame = False
        self.ready = False                  # the browser knows the model: from its first sync on
        self.left_at: float | None = None
        self.stopped_alone = False
        self.frame_time = 0.0  # seconds that the last picture took
        self.last_frame = 0.0
        self.pace: deque = deque()
        self.last_status = 0.0
        self.subscribed = {"fields": [], "traits": [], "trait_values": None}
        self.history = History()
        self.changes: list[tuple[int, str]] = []
        # what repeats the run: the document it was built from, and (step, kind, value) of all that was changed since
        self.start: dict | None = None
        self.log: list[tuple] = []
        self.engines: dict = {}             # what runs the rules, as the page was last told
        self.told: dict | None = None       # the engine of a project that the user was told of
        self.snapshots: dict[str, dict] = {}
        self.snapshot_number = 0
        self.recording: Recording | None = None
        self.noticed: set = set()
        self.tried: set = set()             # the code of rules in Python that made a step
        self.look: Look | None = None
        self.tidied = 0.0
        self._start()

    def _start(self) -> None:
        self.thread = threading.Thread(target=self._loop, daemon=True, name="biolgca-studio-session")
        self.thread.start()

    @property
    def fast(self) -> bool:
        """Whether the rules shall be compiled, for the processor or for the graphics card."""
        return self.wanted != "numpy"

    @property
    def step_number(self) -> int:
        return 0 if self.model is None else self.model._step

    # ------------------------------------------------------- the connection

    def attach(self, emit) -> None:
        """A browser is there (again): it first gets the document's ``info``, then the whole history."""
        with self._touch(export=False):
            self.emit, self.ready, self.left_at = emit, False, None
            self.acked = self.frame_number
            self.history.sent = 0
        self._status(force=True)
        if self.stopped_alone:
            self.stopped_alone = False
            self._notice("info", f"Nobody was watching, so the run was paused at step {self.step_number}.")

    def detach(self) -> None:
        self.emit, self.ready, self.left_at = _nobody, False, time.monotonic()
        self.wake.set()

    def receive(self, message: dict) -> dict:
        """What has to happen at once, before commands that are still waiting; returns the message to queue.

        Called in the thread of the server: must not wait. A pause takes effect here, so that it is quick
        while another command, e.g. one that builds a large model, still runs; every message notes how many
        pauses came before it.
        """
        if message.get("type") == "pause":
            self.interrupts += 1
            self.playing = False
            self.wake.set()
        return {**message, "interrupts": self.interrupts}

    def answer(self, message: dict) -> dict:
        """Run a command and answer it as the contract says, also if it fails."""
        answer = {"re": message.get("id"), "ok": True}
        try:
            answer.update(finite(self.handle(message)))
        except Exception as exc:  # noqa: BLE001 - whatever the model raises is shown to the user
            ids = getattr(exc, "_studio_ids", self.ids)
            answer.update(ok=False, error=explain(exc, ids))
        return answer

    def handle(self, message: dict) -> dict:
        """Run one command; the answer without ``re`` and ``ok``. Raises what the model raises."""
        name = str(message.get("type"))
        command = getattr(self, "do_" + name, None) if name.isidentifier() else None
        if command is None:
            raise StudioError(f"unknown message type {name!r}")
        if self.model is None and name not in ("sync", "speed", "subscribe", "ack", "pause"):
            raise StudioError("there is no model yet; open an example or a file first")
        return command({key: value for key, value in message.items() if key not in ("id", "type")}) or {}

    # ------------------------------------------------------------ commands

    def do_sync(self, message):
        """Make the running model match the document; one that fails changes nothing."""
        document = message["document"]
        with self.commands:
            try:
                return self._sync(document, bool(message.get("restart")))
            finally:
                if self.model is not None and not self.ready:  # the first of a browser that came (back)
                    with self._touch():
                        self.ready = True
                        self._show()

    def _sync(self, document, restart):
        ids, found, before = [], [], None if self.model is None else self.model.spec
        try:
            with collect_warnings() as found:
                keep = self.model is not None and not restart and self._same_start(document)
                spec, ids = documents.spec_from_document(document, self.assets, seed=self.model.spec.time.seed if keep else None)
                changed = keep and _rules(self.document) != _rules(document)
                wanted = _wanted(document)
                if not keep:
                    self.wanted = wanted
                # before the first step nothing has happened yet: the model starts with the new rules
                anew = not keep or changed and not self.step_number and not self.log
                model = self._built(spec) if anew else None
                if anew or changed:
                    self._try_code(spec, model)
                fresh = anew and not (keep and self.step_number)
                # nobody asks for the cells of a model that goes, and new rules are tried on a piece of a large lattice
                with self._touch(export=not fresh and not self._large):
                    if fresh:
                        self._replace(model, document, same_run=keep)
                    elif changed:
                        try:
                            self._reconfigure(spec, document)
                        except MemoryError:
                            again = True
                        else:
                            again = False
                        if again:  # not above: the error still holds what did not fit
                            self._make_room()
                            self._reconfigure(spec, document)
                        self._note_changes(self.document, document)
                    self.document, self.ids = document, ids
                    self.look = None
                    if wanted != self.wanted:
                        self._switch(wanted)
                    if anew:
                        self._show()
        except Exception as exc:
            exc._studio_ids = ids  # its rules are those of the document that failed
            if isinstance(exc, MemoryError):
                self._make_room()
            if before is not None and self.model is None:
                self.wanted = _wanted(self.document)
                self._bring_back(before)
            raise
        self._tell_engine((document.get("studio") or {}).get("ran"))
        names = [operator.name for operator in self.model.pipeline.operators]
        self._tidy()
        return {"info": self.info(), "restarted": not keep, "changed": changed, "warnings": explain_warnings(found, ids, names)}

    def _try_code(self, spec, model) -> None:
        """Make one step with a rule in Python whose code is new, on a copy: a mistake in it shows when it is written,
        not when the model plays."""
        code = {str(rule["parameters"].get("source")) for rule in spec.dynamics.operators
                if isinstance(rule, Mapping) and rule.get("name") == python_rules.NAME} - self.tried
        if not code:
            return
        try:
            with self._touch(export=not self._large) if model is None else contextlib.nullcontext():
                _try_step(model or self.model, spec)
        except Exception as error:
            if python_rules.line_of(error):
                raise
        self.tried |= code

    @property
    def _undecided(self) -> bool:
        """Whether nobody chose what runs the rules."""
        return ((self.document or {}).get("studio") or {}).get("backend") is None

    @property
    def _large(self) -> bool:
        return self.model is not None and math.prod(self.model.lgca.dims) > LARGE

    def _same_start(self, document) -> bool:
        """Whether the document gives the lattice and starting cells that the model was built from."""
        old, new = self.document["model"], document["model"]
        if any(_bare(old.get(part)) != _bare(new.get(part)) for part in ("space", "state")):
            return False
        seeds = [(model.get("time") or {}).get("seed") for model in (old, new)]
        return seeds[0] == seeds[1] or seeds[1] == self.model.spec.time.seed

    def _reconfigure(self, spec, document):
        fields = any(operator.operator_kind == "field" for operator in self.model.pipeline.operators)
        self.model.reconfigure(_dynamics(spec))
        # the session keeps its own, short log; this one holds all rules, old and new, for every move of a slider
        self.model.metadata.pop("reconfigurations", None)
        self.noticed.clear()
        _prepare(self.model)
        # a slider on its way: the last value counts, but for steady fields, whose solution starts from the one before
        if self.log and self.log[-1][:2] == (self.step_number, "rules") and not fields:
            self.log.pop()
        self._remember("rules", document)

    def _switch(self, wanted):
        """Go on with NumPy, with the compiled core or on the graphics card: the same model, but other random numbers."""
        self.wanted = wanted
        self.model.use_backend(wanted)
        _prepare(self.model)
        self.pace.clear()
        if not self.step_number and not self.log:
            self.start["backend"] = self._backend()
        else:
            self._note(f"run with {ENGINES[wanted]}")
            self._remember("backend", wanted)

    def _tell_engine(self, ran) -> None:
        """Tell once that a project ran with a compiled core that is not here: its seed then gives another run."""
        if not isinstance(ran, Mapping) or ran == self.told or ran.get("backend") != "fast" or not self.document:
            return
        self.told, wanted, here = dict(ran), str(ran.get("lgca_core"))[:40], core_version()
        if wanted != here:
            self._notice("warning", f"This project ran with {engine('fast', wanted)}, which is " + (
                "not installed here" if here is None else f"version {here} here") + ". The same seed may give another run.")

    def _backend(self) -> str:
        """What runs the model; one that the core cannot run at all runs as with NumPy alone, and one that the graphics card
        cannot run as with the core."""
        backend = self.model.backend
        return "numpy" if backend is None or backend.unsupported else "gpu" if getattr(backend, "on_card", False) else "fast"

    def do_play(self, message):
        if message.get("interrupts", self.interrupts) != self.interrupts:
            return  # a pause came later and is waiting behind this
        self.playing = True
        self.pace.clear()
        self.wake.set()
        self._status(force=True)

    def do_pause(self, message):
        """After the answer no step runs, and the last frame shows the state that is reached."""
        self.interrupts += "interrupts" not in message  # called directly, not through receive()
        self.playing = False
        self.wake.set()
        if self.model is not None:
            with self._touch(export=False):
                self._show()
        self._status(force=True)
        return {"step": self.step_number}

    def do_step(self, message):
        """``n`` steps; fewer if a pause, play or another model comes in between. Other commands take their
        turns meanwhile, as while the model plays."""
        started, run = message.get("interrupts", self.interrupts), self.run_number
        number = max(1, min(int(message.get("n", 1)), 10_000_000))
        self.playing = False
        self.pace.clear()
        index = 0
        while index < number:
            with self._step_turn():
                if index and (self.interrupts != started or self.playing or self.closed or self.run_number != run):
                    break
                try:
                    index += self._advance(number - index)
                except Exception as exc:
                    raise self._failed(exc) from exc
                if number > 1 and time.monotonic() - self.last_frame > 0.2:  # a long way: show how it goes
                    self._show()
            if number > 1:
                self._status()
        with self._touch(export=False):
            self._show()
        self._status(force=True)
        return {"step": self.step_number}

    def do_reset(self, message):
        """Build the model again, with its seed, a new or a given one."""
        with self.commands:
            seed = message.get("seed", "same")
            if seed == "same":
                seed = self.model.spec.time.seed
            elif seed == "new":
                seed = _new_seed() % 1_000_000
            with collect_warnings() as found:
                spec, ids = documents.spec_from_document(self.document, self.assets, seed=int(seed))  # also for random patterns
                model = self._built(spec)
            with self._touch():
                self._replace(model, self.document)
                self.ids = ids
                self._show()
            return {"info": self.info(), "warnings": explain_warnings(found, ids, model.pipeline.operator_names)}

    def do_speed(self, message):
        self.steps_per_frame = max(1, min(int(message.get("steps_per_frame", self.steps_per_frame)), 1_000_000))
        self.fps = max(0.0, min(float(message.get("fps", self.fps)), 240.0))
        self.wake.set()

    def do_subscribe(self, message):
        self.subscribed = {"fields": [str(name) for name in message.get("fields") or ()],
                           "traits": [str(name) for name in message.get("traits") or ()], "trait_values": message.get("trait_values")}
        if self.model is not None and not self.playing:
            with self._touch(export=False):
                self._show()

    def do_ack(self, message):
        """Called in the thread of the server: must not wait."""
        self.acked = max(self.acked, min(int(message["frame"]), self.frame_number))
        self.wake.set()

    def do_paint(self, message):
        from .brush import paint

        given = {name: message[name] for name in ("species", "channels", "amount", "field", "value", "values", "over",
                                                  "direction", "trait") if message.get(name) is not None}
        given = {"tool": message.get("tool"), "nodes": message.get("nodes", ()), "species": None, **given}
        if message.get("fresh"):
            given["fresh"] = _new_seed()
        with self.commands, self._touch():
            transaction = self.model._begin()  # a brush that fails leaves no trace
            try:
                changed = paint(self.model, **given)
            except BaseException:
                transaction.rollback()
                raise
            transaction.commit()
            self._remember("paint", given)
            if changed:
                self.look = None
                self._measure(again=True)
                self._note(f"painted ({message.get('tool')})")
                self._show()
            return {"changed": changed, "step": self.step_number}

    def do_capture(self, message):
        """References to the present cells and fields, for a document that starts from them."""
        with self._touch():
            state, look = self.model.spec.state, self._look()
            nodes, count, lattice = None, int(look.counts.sum()), documents.lattice_of(self.document["model"])
            if message.get("cells", True):
                counts = look.counts if state.n_species > 1 else look.counts[..., 0, :]
                nodes = documents.with_like(self.assets.put(
                    counts.astype(bool) if state.volume_exclusion else smallest(counts)), self.assets, lattice)
            fields = {str(name): documents.with_like(self.assets.put(look.field(name)), self.assets, lattice, cells=False) for name in message.get("fields") or ()}
            traits = self._traits_of_the_start(look) if nodes is not None and state.identity_based else {}
            return {"nodes": nodes, "fields": fields, "traits": traits, "count": count, "step": self.step_number}

    def _traits_of_the_start(self, look) -> dict:
        """The traits that the document declares: one number if all cells agree, else a value for every cell."""
        order = np.lexsort((look.cells.channel, look.cells.index))  # as a new model labels its first cells
        traits = {}
        for name in self.model.spec.state.traits:
            values = np.asarray(look.trait(name))[order]
            if len(values):
                traits[str(name)] = values[0].item() if np.all(values == values[0]) else self.assets.put(values)
        return traits

    def do_inspect(self, message):
        with self._touch():
            return {"step": self.step_number,
                    **inspect(self.model.lgca, int(message["node"]), list(self.model.spec.state.fields), look=self._look())}

    def do_values(self, message):
        """What the value blocks of a rule give at a node of the present state (js/blocks/live.js)."""
        from .values import values_at

        with self._touch():
            return {"step": self.step_number,
                    **values_at(self.model.lgca, message.get("program") or [], message.get("values"), message.get("node"),
                                step=self.step_number, capacity=self.model.spec.state.capacity)}

    def do_snapshot(self, message):
        """Keep the whole state, random numbers to come included. ``forget`` names states that need not be kept.

        States with ``keep`` were asked for by the user: they stay until they are forgotten by name. With
        ``take`` false, names are only forgotten.
        """
        with self.commands, self._touch(export=False), self._for_a_copy():
            self._forget(message.get("forget") or ())
            if message.get("take") is False:
                return {"snapshot": None, "step": self.step_number, "snapshots": self._snapshot_list()}
            keep = bool(message.get("keep"))
            if keep and sum(item["keep"] for item in self.snapshots.values()) >= MAX_KEPT:
                raise StudioError(f"{MAX_KEPT} states are kept already; remove one that you do not need any more")
            passing = [one for one, item in self.snapshots.items() if not item["keep"]]
            if passing and 2 * _together([self.snapshots[passing[-1]]["sizes"]]) > MAX_SNAPSHOT_BYTES:
                self._forget(passing)  # there is no room for two of this size: the old one goes first
            self.snapshot_number += 1
            name = f"s{self.snapshot_number}"
            copy, sizes = _copy_and_sizes(self.model)
            sizes[None] = 8 * len(self.history) * (len(self.history.values) + 1)
            self.snapshots[name] = {"step": self.step_number, "run": self.run_number, "copy": copy, "document": self.document,
                                    "shape": self._shape(self.model), "history": self.history.copy(), "changes": list(self.changes),
                                    "start": dict(self.start), "log": list(self.log),
                                    "keep": keep, "sizes": sizes}
            passing = [one for one, item in self.snapshots.items() if not item["keep"]]
            old = 0
            while len(passing) - old > MAX_SNAPSHOTS or len(passing) - old > 1 and (
                    _together(self.snapshots[one]["sizes"] for one in passing[old:]) > MAX_SNAPSHOT_BYTES):
                old += 1
            self._forget(passing[:old])
            return {"snapshot": name, "step": self.step_number, "snapshots": self._snapshot_list()}

    def _forget(self, names) -> None:
        """Drop states. A model refers to itself, so that Python alone would free its arrays much later."""
        for name in names:
            self.snapshots.pop(name, None)
        if names and self._large:
            gc.collect()

    def do_restore(self, message):
        """Back to a snapshot. The rules stay those of the document, also if they were others then."""
        name = message.get("snapshot")
        with self.commands:
            snapshot = self.snapshots.get(name)
            if snapshot is None:
                raise StudioError("this state is not kept any more")
            with self._touch():
                if snapshot["shape"] != self._shape(self.model):
                    raise StudioError("this state belongs to another lattice, other channels or other fields than the model has "
                                      "now; undo the changes of Setup to go back to it")
                old = self.model, self.start, self.log, self.changes
                spec, self.model = self.model.spec, _copy_model(snapshot["copy"])
                self.start, self.log, self.changes = dict(snapshot["start"]), list(snapshot["log"]), list(snapshot["changes"])
                try:
                    if _rules(snapshot["document"]) != _rules(self.document):
                        self._reconfigure(spec, self.document)
                        self._note_changes(snapshot["document"], self.document)
                    if self.wanted != ("numpy" if self.model.backend is None else self.model.backend.name):
                        self._switch(self.wanted)
                except Exception:
                    self.model, self.start, self.log, self.changes = old
                    raise
                self.run_number += 1
                self.look, self.history = None, snapshot["history"].copy()
                self._forget_recording()
                self.pace.clear()
                self._show()
                return {"info": self.info(), "step": self.step_number}

    def do_record(self, message):
        with self._touch():
            if message.get("on", True):
                self.recording = Recording(message.get("every") or 1, message.get("limit_mb") or 500)
                self._record()
            elif self.recording is not None and self.recording.on:
                self.recording.on, self.recording.about = False, self._about_run()
        self._status(force=True)
        return self._recorded()

    def do_anatomy(self, message):
        from .anatomy import anatomy

        with self._touch(), collect_warnings():
            stages = anatomy(self.model, self.ids, self._titles())
            return {"step": self.step_number + 1, "stages": stages}

    # ------------------------------------------------------------ the model

    @contextlib.contextmanager
    def _touch(self, export=True):
        """The model for a command: after the step that is running, before the next one of the thread. Without ``export``
        its arrays may be behind, see :meth:`_export`."""
        with self.turn:
            self.waiting += 1
        with self.lock:
            with self.turn:
                self.waiting -= 1
                self.turn.notify_all()
            if export:
                self._export()
            yield

    @contextlib.contextmanager
    def _step_turn(self):
        """The model for one step of many: commands that wait go first, as a lock that is released and taken
        again at once would starve them."""
        with self.turn:
            self.turn.wait_for(lambda: not self.waiting or self.closed)
        with self.lock:
            yield

    def _built(self, spec) -> CompiledModel:
        state, dims = spec.state, np.atleast_1d(np.asarray(spec.space.dims if spec.space.dims is not None else 1, dtype=float))
        channels = float(np.prod(dims)) * (int(state.restchannels or 0) + 6) * int(state.n_species or 1)
        if channels > MAX_CHANNELS or np.prod(dims) > MAX_NODES:
            raise StudioError(f"this lattice is too large to watch ({np.prod(dims):,.0f} nodes); choose a smaller one here and "
                              "run the large one with 'biolgca run'")
        with contextlib.suppress(MemoryError):
            return _new_model(spec, self.wanted)
        self._make_room()
        if self.model is None:
            return _new_model(spec, self.wanted)
        with contextlib.suppress(MemoryError):
            return _new_model(spec, self.wanted)
        with self.lock:  # two large models do not fit side by side: the one that runs goes first
            self.model = self.look = None
            self._make_room()
            return _new_model(spec, self.wanted)

    def _bring_back(self, spec) -> None:
        """The model from before at its start, if it had to go for a new one that could not be built."""
        with self.lock:
            self._make_room()
            self._replace(_new_model(spec, self.wanted), self.document, same_run=True)
            self._show()

    def _make_room(self) -> None:
        """The memory is full: the states that nobody asked to keep go, and what an attempt that failed left behind."""
        with self.lock:
            self.snapshots = {name: item for name, item in self.snapshots.items() if item["keep"]}
        gc.collect()

    def _tidy(self) -> None:
        """What a change leaves behind refers to itself; of a large lattice that soon fills the memory of a page."""
        now = time.monotonic()
        if self._large and now - self.tidied > 2:
            self.tidied = now
            gc.collect()

    def _export(self) -> None:
        """The compiled core and the graphics card keep the cells to themselves while the model runs."""
        if self.model is not None and self.model.backend is not None:
            try:
                self.model.backend.export()
            except CardLostError as error:
                self._recover(error)

    def _recover(self, error) -> None:
        """The graphics card broke off, and the present state with it: the compiled core goes on from the last one that is known."""
        model = self.model
        model.backend.abandon(model, error)
        known = [item for item in self.snapshots.values() if item["run"] == self.run_number and item["step"] > self.step_number
                 and _rules(item["document"]) == _rules(self.document)]
        if known:
            last = max(known, key=lambda item: item["step"])
            self.model, self.history = _copy_model(last["copy"]), last["history"].copy()
            self.start, self.log, self.changes = dict(last["start"]), list(last["log"]), list(last["changes"])
        else:
            self.history.cut(self.step_number + 1)
            self.history.sent = 0
            self.log = [entry for entry in self.log if entry[0] <= self.step_number]
        self.wanted = "fast"
        self._switch("fast")
        self.run_number += 1  # for the page it is another run: its pictures of later steps are of no use
        self.look = None
        self._forget_recording()
        self._notice("warning", f"The graphics card stopped working. The compiled core goes on from step {self.step_number}.")

    @contextlib.contextmanager
    def _for_a_copy(self):
        """The cells from the graphics card for a moment, see :meth:`lgca.gpu.GpuBackend.for_a_copy`."""
        backend = self.model.backend
        if not getattr(backend, "on_card", False):
            self._export()
            yield
            return
        with backend.for_a_copy() as again:
            yield
        if again:
            self.look = None

    def _replace(self, model, document, same_run=False) -> None:
        self.model = model
        if np.prod(model.lgca.dims) * model.lgca.K > 1e6:
            gc.collect()  # the model of before refers to itself, and a page in the browser has little memory
        self.run_number += not same_run
        self.look, self.history, self.changes = None, History(), []
        self.start = {"document": document, "seed": model.spec.time.seed, "backend": self._backend()}
        self.log = []
        self.noticed.clear()
        self.pace.clear()
        self._forget_recording()
        self._measure()

    def _forget_recording(self):
        """The recording belongs to one run; if it is on, that of the new run begins."""
        if self.recording is not None and (self.recording.on or self.recording.full):
            self.recording = Recording(self.recording.every, self.recording.limit / 1e6)
            self._record()

    def _record(self):
        """Add the present state to the recording."""
        with self._for_a_copy():
            self.recording.add(self.step_number, self._look().counts)
        if self.recording.full:
            self.recording.about = self._about_run()

    def _about_run(self) -> dict[str, np.ndarray]:
        """What a recording tells about its model, which may be another one by the time it is saved."""
        return {"seed": np.array(self.model.spec.time.seed), "backend": np.array(engine(self._backend(), core_version())),
                "model": np.array(self._model_json()),
                "changes": np.array([f"step {step}: {text}" for step, text in self.changes], dtype=str)}

    def _look(self) -> Look:
        """What the browser is shown of the present state, computed once per step."""
        self._export()
        if self.look is None or self.look.lgca is not self.model.lgca:
            self.look = Look(self.model.lgca)
        return self.look

    def _measure(self, again=False) -> None:
        if again or self.history.wants(self.step_number):
            backend, fields = self.model.backend, self.model.spec.state.fields
            table = None if backend is None else backend.table
            if (backend is not None and backend.ahead and backend.written.isdisjoint(fields)
                    and not (table is not None and getattr(backend, "on_card", False))):
                # without a copy of all cells; but the traits are those of the cells that live now
                look, totals = Look(self.model.lgca, None if table is None else table.living_traits()), backend.measure()
            else:
                look, totals = self._look(), None
            self.history.add(self.step_number, measure(self.model.lgca, fields, look, totals))

    def _measure_many(self, found) -> None:
        """The measurements of steps on the graphics card, see :meth:`lgca.gpu.GpuBackend.sums`."""
        lgca, nodes, look = self.model.lgca, math.prod(self.model.lgca.dims), Look(self.model.lgca)
        for first, cells, occupied, fields, traits in found:
            values = measure_cells(lgca, cells, occupied)
            for name in self.model.spec.state.fields:
                if not look.is_vector(name):
                    values[f"field:{name}"] = fields[name] / nodes if name in fields else np.full(len(cells), look.field(name).mean())
            for name, (mean, spread) in traits.items():
                values |= {"families": mean} if name == "family" else {f"trait:{name}": mean, f"trait_sd:{name}": spread}
            self.history.extend(first, values)

    def _advance(self, most=1) -> int:
        """One step; one that fails is rolled back by the model. On the graphics card up to ``most`` steps at once, as many
        as take about the time of a picture. Returns how many were made."""
        before, backend = self.step_number, self.model.backend
        self._forget_the_dead()
        if (on_card := getattr(backend, "on_card", False)):
            if self.recording is not None and self.recording.on:
                most = min(most, self.recording.every - before % self.recording.every)
            most = min(most, backend.at_once(1 / FASTEST))
            backend.watch()
        with collect_warnings() as found:
            try:
                if on_card and most > 1:
                    self.model._in_core(most, False)
                else:
                    self.model.step(export=False)
            except CardLostError as error:
                lost = error
            else:
                lost = None
        if lost is not None:
            self._recover(lost)
            self._show()
            return most  # whoever asked for these steps shall see first where the model is now
        self.look = None
        if on_card:
            self._measure_many(backend.sums())
        if not self.history.steps or self.history.steps[-1] != self.step_number:
            self._measure()
        if self.recording is not None and self.recording.on and self.step_number % self.recording.every == 0:
            self._record()
            if self.recording.full:
                self._notice("warning", f"The recording is full ({self.recording.limit / 1e6:.0f} MB) and ended at step "
                             f"{self.recording.steps[-1] if self.recording.steps else self.step_number}. What was recorded can be saved.")
        now = time.monotonic()
        self.pace.append((now, self.step_number))
        while len(self.pace) > 2 and now - self.pace[0][0] > 1.5:
            self.pace.popleft()
        if found:
            for warning in explain_warnings(found, self.ids, self.model.pipeline.operator_names):
                if warning["message"] not in self.noticed:
                    self.noticed.add(warning["message"])
                    self._notice("warning", warning["message"], operator=warning["operator"])
        return self.step_number - before

    def _forget_the_dead(self) -> None:
        """A model keeps the traits of all cells that ever lived; after many births they would fill the memory."""
        lgca, backend = self.model.lgca, self.model.backend
        if self.history.values.get("cells") and getattr(lgca, "maxlabel", 0) > MOST_DEAD + 3 * self.history.values["cells"][-1] and not (
                backend is not None and backend.ahead):
            forget_the_dead(lgca)

    def _failed(self, exc) -> StudioError:
        """Pause, tell the browser which rule failed, and give the error of a command that ran the step."""
        self.playing = False
        self.look = None
        if isinstance(exc, MemoryError):
            self._make_room()
        error = explain(exc, self.ids)
        step = self.step_number + 1
        self._send({"type": "failed", **error, "step": step})
        self._show()
        return StudioError(f"Step {step} failed: {error['message']}", error["operator"], error["path"])

    def _shape(self, model) -> tuple:
        """What two models must share so that the state of one fits the other."""
        lgca, state = model.lgca, model.spec.state
        return (lgca.geometry, tuple(lgca.dims), lgca.bc, int(lgca.K), state.n_species, state.volume_exclusion, state.identity_based,
                state.capacity, json.dumps(dict(state.parameters), default=str, sort_keys=True),
                tuple((name, np.shape(getattr(lgca, name))) for name in sorted(state.fields)), tuple(sorted(state.traits)))

    def _rate(self) -> float:
        """Steps per second over the last second or so."""
        if len(self.pace) < 2:
            return 0.0
        (first, start), (last, end) = self.pace[0], self.pace[-1]
        return (end - start) / max(last - first, 1e-9)

    # ---------------------------------------------------------- descriptions

    def _titles(self) -> list[str]:
        rules = {rule.get("_id"): rule for rule in self.document["model"]["dynamics"]["operators"]}
        try:
            from .catalogue import catalogue

            known = {rule["name"]: rule.get("title") for rule in catalogue()["rules"]}
        except Exception:  # noqa: BLE001 - titles are a courtesy
            known = {}
        titles = []
        for identifier, operator in zip(self.ids, self.model.pipeline.operators):
            rule = rules.get(identifier) or {}
            titles.append(rule.get("_label") or (rule.get("parameters") or {}).get("title") or known.get(operator.name)
                          or ("Move by several cues" if rule.get("type") == "reorientation" else operator.name.replace("_", " ")))
        return titles

    def _species_names(self) -> list:
        return [item.get("name") for item in ((self.document or {}).get("studio") or {}).get("species") or [] if isinstance(item, Mapping)]

    def _snapshot_list(self) -> list[dict]:
        return [{"snapshot": name, "step": item["step"]} for name, item in self.snapshots.items()]

    def info(self) -> dict:
        with self._touch(export=False):  # not the lock alone: a fast run would leave it for moments only
            model, look = self.model, Look(self.model.lgca)
            lgca, state = model.lgca, model.spec.state
            family = (("ib" if state.volume_exclusion else "nove_ib") if state.identity_based else
                      "classical" if state.volume_exclusion else "nove")
            return {
                "run": self.run_number, "step": self.step_number, "seed": model.spec.time.seed, "geometry": lgca.geometry,
                "dims": [int(size) for size in lgca.dims], "boundary": model.spec.space.boundary, "n_species": state.n_species,
                "K": int(lgca.K), "velocitychannels": int(lgca.velocitychannels), "restchannels": int(lgca.K - lgca.velocitychannels),
                "volume_exclusion": state.volume_exclusion, "identity_based": state.identity_based, "family": family,
                "capacity": int(getattr(lgca, "capacity", None) or state.capacity or lgca.K),
                "c": np.asarray(lgca.c, dtype=float).reshape(-1, lgca.velocitychannels).T.tolist(),
                "fields": [{"name": name, "vector": look.is_vector(name)} for name in state.fields], "traits": look.traits(),
                "measures": describe_measures(self.history.values, self._species_names()),
                **self._engines(always=True), "snapshots": self._snapshot_list()}

    def _engines(self, always=False) -> dict:
        """What runs the rules; empty if that is as last told. It can change on the way: a rule that does something new at
        some step may need NumPy then, and so may a model whose numbers grow too large."""
        if self.model is None:
            return {}
        backend, operators = self.model.backend, self.model.pipeline.operators
        engines = {"operators": [{"id": identifier, "name": operator.name, "kind": operator.operator_kind, **_engine(self.model, operator)}
                                 for identifier, operator in zip(self.ids, operators)],
                   "backend": {"available": available(), "fast": self.fast, "gpu": {
                                   "wanted": self.wanted == "gpu", "runs": getattr(backend, "on_card", False), "missing": no_card(),
                                   "reason": getattr(backend, "refusal", None),
                                   "against": reason_not_to() if self.wanted == "fast" and self._undecided else None},
                               "reason": backend.unsupported if backend is not None else None}}
        changed, self.engines = engines != self.engines, engines
        return engines if always or changed else {}

    # ------------------------------------------------------------- the log

    def _note(self, text) -> None:
        if not (self.changes and self.changes[-1] == (self.step_number, text)):
            self.changes.append((self.step_number, text))

    def _remember(self, kind, value) -> None:
        """What a script has to do again to repeat the run."""
        if len(self.log) <= MAX_LOG:  # one more than a script takes: it is told that the log is not whole
            self.log.append((self.step_number, kind, value))

    def what_ran(self, document=None) -> dict | None:
        """What the files of a model tell about its run, and what a script needs to repeat it (:mod:`lgca.studio.export`);
        None if this session runs another model than ``document``."""
        with self._touch():
            if self.model is None or document is not None and not (
                    self._same_start(document) and _rules(document) == _rules(self.document)):
                return None
            return {**self.start, "backend_now": self._backend(), "wanted": self.wanted,
                    "core": core_version(), "step": self.step_number, "changes": list(self.changes),
                    "log": list(self.log) if len(self.log) <= MAX_LOG else None}

    def _note_changes(self, before, after) -> None:
        """What the user changed in the rules while the model ran, for the file of the measurements."""
        for path, old, new in _differences(_rules(before), _rules(after)):
            step, start = self.step_number, f"{path}: "
            if self.changes and self.changes[-1][0] == step and self.changes[-1][1].startswith(start):  # a slider on its way
                old = self.changes.pop()[1][len(start):].partition(" -> ")[0]
            self.changes.append((step, f"{start}{old} -> {new}"))

    # ------------------------------------------------------------ frames

    def _send(self, message) -> None:
        try:
            self.emit(message)
        except Exception:  # noqa: BLE001 - the browser is gone; the model does not care
            self.detach()

    def _notice(self, level, message, **more) -> None:
        self._send({"type": "notice", "level": level, "message": message, **more})

    def _show(self) -> None:
        """Send the present state now, or as soon as the browser has room for it. Under ``lock``."""
        if self.model is None:
            return
        if not self.ready or self.frame_number - self.acked >= UNDER_WAY:
            self.want_frame = True  # the thread sends it when an acknowledgement comes
            return
        self.last_frame = time.monotonic()
        try:
            try:
                message = self._packed()
            except MemoryError as error:
                error.__traceback__ = None  # it holds what did not fit
                self._make_room()
                message = self._packed()
        except CardLostError as error:
            self._recover(error)
            return self._show()
        # not before: the browser never acknowledges a frame for which there was no memory
        self.want_frame, self.frame_number = False, self.frame_number + 1
        self._send(message)
        self.frame_time = time.monotonic() - self.last_frame

    def _frame_due(self) -> bool:
        """Of a run as fast as possible: whether it is time for a picture. Those of large lattices take long, and the steps
        shall have as much time as they."""
        return time.monotonic() - self.last_frame >= max(1 / FASTEST, 2 * self.frame_time)

    def _packed(self) -> bytes:
        """The next frame."""
        sent, card = self.history.sent, getattr(self.model.backend, "running", False)
        header = {"frame": self.frame_number + 1, "step": self.step_number, "playing": self.playing, "run": self.run_number,
                  "series": self.history.news()}
        try:
            if card:  # only the picture leaves the graphics card
                header["channels"] = [self.model.spec.state.n_species, int(self.model.lgca.K)]
                return pack(header, card_arrays(self.model.lgca, self.model.backend, **self.subscribed))
            return pack(header, frame_arrays(self.model.lgca, look=self._look(), **self.subscribed))
        except BaseException:
            self.history.sent = sent  # the browser still waits for the measurements
            raise

    def _recorded(self) -> dict:
        recording = self.recording
        return {"recording": bool(recording and recording.on), "recorded": len(recording.steps) if recording else 0,
                "recorded_mb": round(recording.size / 1e6, 1) if recording else 0}

    def _status(self, force=False) -> None:
        """Now and then while the model runs, and at once when something changes."""
        now = time.monotonic()
        if not force and now - self.last_status < 0.25:
            return
        self.last_status = now
        rate = self._rate() if self.playing or not force else 0.0
        self._send({"type": "status", "playing": self.playing, "step": self.step_number,
                    "steps_per_second": round(rate, 1 if rate >= 1 else 3), **self._recorded(), **self._engines()})

    # ------------------------------------------------------------ the thread

    def _step_if_playing(self, most=1) -> int:
        """Up to ``most`` steps, how many: 0 if the model does not play (any more)."""
        with self._step_turn():
            if not self.playing or self.closed or self.model is None:
                return 0
            try:
                return self._advance(most)
            except Exception as exc:  # noqa: BLE001 - whatever the model raises is shown to the user
                self._failed(exc)
                self._status(force=True)
                return 0

    def _loop(self):
        due = time.monotonic()  # when the next frame should appear
        while not self.closed:
            try:
                if self.want_frame and self.ready and self.frame_number - self.acked < UNDER_WAY:
                    with self.lock:
                        self._show()
                if not self.playing or self.model is None:
                    self._sleep(None)
                    due = time.monotonic()
                    continue
                if self.left_at is not None and time.monotonic() - self.left_at > UNWATCHED:
                    self.playing, self.stopped_alone = False, True
                    continue
                due = self._play_frame(due)
            except Exception as exc:  # noqa: BLE001 - the thread must live as long as the session
                self.playing = False
                self._notice("error", f"The run stopped: {type(exc).__name__}: {exc}")

    def _play_frame(self, due) -> float:
        """The steps of one frame, the frame, and the time until the next; returns when that is due."""
        # as fast as possible: as many steps between two frames as the model manages
        made = 0
        while made < (wanted := self.steps_per_frame if self.fps else 1):
            if not (more := self._step_if_playing(wanted - made if self.fps else ANY)):
                return time.monotonic()
            made += more
            self._status()
            if time.monotonic() - self.last_frame > LONGEST_BATCH:
                break
        fps = self.fps
        with self.lock:
            if self.playing and (fps or self._frame_due()):
                self._show()
            else:
                self.want_frame = self.want_frame or not self.playing
        if not fps:
            return time.monotonic()
        # a short delay is made up for by the next frames, so that the mean speed is right; a long one is not
        due = max(due + 1 / fps, time.monotonic() - min(2 / fps, 0.25))
        while self.playing and not self.closed and (rest := due - time.monotonic()) > 0:
            if self.want_frame and self.frame_number - self.acked < UNDER_WAY:
                with self.lock:
                    self._show()
            fps, before = self.fps, fps
            if fps != before:
                return time.monotonic()
            self._sleep(rest)
        return due

    def _sleep(self, seconds) -> None:
        """Until something happens (a command, an acknowledgement), at most ``seconds``."""
        self.wake.wait(seconds)
        self.wake.clear()

    def close(self):
        self.closed, self.playing = True, False
        self.emit = _nobody
        self.wake.set()
        with self.turn:
            self.turn.notify_all()

    # ------------------------------------------------------------ files

    def title(self) -> str:
        """A name for files of this model."""
        title = ((self.document or {}).get("model", {}).get("description") or {}).get("title") or "model"
        return re.sub(r"[^\w-]+", "_", title.strip(), flags=re.ASCII).strip("_")[:60] or "model"

    def _heading(self) -> list[str]:
        from ..model import _package_version

        spec, title = self.model.spec, ((self.document["model"].get("description") or {}).get("title") or "").strip()
        size = " x ".join(str(size) for size in self.model.lgca.dims)
        return [f"model: {title or 'untitled'}",
                (f"biolgca {_package_version()}, {spec.space.geometry} lattice {size}, {spec.space.boundary} boundary, "
                 f"seed {spec.time.seed}"),
                f"run by {engine(self.start['backend'], core_version())}"]

    def timeseries_csv(self) -> str:
        """The measurements of every step; lines that start with # tell the model, its seed and what changed."""
        with self._touch():
            measures = describe_measures(self.history.values, self._species_names())
            lines = [f"# {line}" for line in self._heading()]
            if self.history.every > 1:
                lines.append(f"# a long run: every {self.history.every}th step is kept")
            lines += [f"# changed at step {step}: {_line(text)}" for step, text in self.changes]
            lines += [f"# {item['name']}: {_line(item['help'])}" for item in measures]
            lines.append(",".join(["step", *(json.dumps(name) if "," in name or '"' in name else name for name in self.history.values)]))
            columns = [column[:] for column in self.history.values.values()]
            steps = self.history.steps[:]
        for index, step in enumerate(steps):
            row = (column[index] for column in columns)
            lines.append(",".join([str(step), *("" if math.isnan(value) else f"{value:.10g}" for value in row)]))
        return "\n".join(lines) + "\n"

    def _model_json(self) -> str:
        from ..model import model_spec_to_json

        return model_spec_to_json(self.model.spec)

    def state_arrays(self) -> dict[str, np.ndarray]:
        """The present state for ``numpy.savez``.

        ``nodes`` has the shape that ``StateSpec(nodes=...)`` and the ``from_npz`` initializer read. Cells
        with identities without volume exclusion have no such array of numbers: they are given by
        ``cell_label``, ``cell_node`` (flat index) and ``cell_channel``. Traits have one value per cell, in the
        order of the labels, as ``StateSpec(traits=...)`` reads them.
        """
        with self._touch():
            model, look = self.model, self._look()
            state = model.spec.state
            arrays = {"counts": np.array(look.counts)}
            if not state.identity_based:
                arrays["nodes"] = np.array(model.lgca.nodes[look.interior])
            else:
                cells = look.cells
                order = np.argsort(cells.label)
                if state.volume_exclusion:
                    arrays["nodes"] = np.array(model.lgca.nodes[look.interior])
                arrays |= {"cell_label": cells.label[order], "cell_node": cells.index[order], "cell_channel": cells.channel[order]}
                arrays |= {f"trait_{name}": np.array(look.trait(name)[order]) for name in look.traits()}
            arrays |= {f"field_{name}": np.array(look.field(name)) for name in state.fields}
            arrays |= {"step": np.array(self.step_number), "seed": np.array(model.spec.time.seed),
                       "backend": np.array(engine(self._backend(), core_version())), "model": np.array(self._model_json())}
            return arrays

    def recording_arrays(self) -> dict[str, np.ndarray]:
        """The recording for ``numpy.savez``: ``counts`` of shape ``(times,) + dims + (n_species, K)``."""
        with self._touch():
            if self.recording is None or not self.recording.steps:
                raise StudioError("nothing was recorded yet; switch the recording on and run the model")
            counts, steps = list(self.recording.counts), list(self.recording.steps)
            head = {"steps": np.array(steps), **(self.recording.about or self._about_run())}
        return {"counts": np.stack(counts).astype(np.result_type(*counts), copy=False), **head}


def _wanted(document) -> str:
    """What shall run the rules: what the document says, as far as it is here; else the graphics card if there is a real one,
    then the compiled core, then NumPy."""
    wanted = (document.get("studio") or {}).get("backend")
    if not available() or wanted == "numpy":
        return "numpy"
    reason = no_card() if wanted == "gpu" else reason_not_to() if wanted is None else "somebody chose the compiled core"
    return "fast" if reason else "gpu"


def _dynamics(spec) -> dict:
    """The parts of a model that may change while it runs."""
    return {"dynamics.operators": spec.dynamics.operators, "dynamics.propagation": spec.dynamics.propagation,
            "dynamics.field_updates": spec.dynamics.field_updates}


def _new_model(spec, backend) -> CompiledModel:
    model = build_model(spec, backend=backend)
    _prepare(model)
    return model


def _prepare(model) -> None:
    lattice = model.lgca
    if hasattr(lattice, "_cell_table") and lattice._cell_table() is not None:  # a list for every channel takes much memory
        lattice._set_cell_table(*lattice._cell_table())
    if model.backend is not None:
        model.backend.patient = False  # Session._recover may know a later state than the model
        model.backend.prepare(model)


def _engine(model, operator) -> dict:
    """Whether the compiled core runs a rule, and if not, why."""
    if model.backend is None:
        return {"compiled": False, "reason": ""}
    rows = model.backend.report([operator])
    return {"compiled": all(row["compiled"] for row in rows), "reason": next((row["reason"] for row in rows if not row["compiled"]), "")}


def _new_seed() -> int:
    return int(np.random.SeedSequence().generate_state(1)[0])


def _nobody(message) -> None:
    """Where the messages of a session go while no browser is connected."""


def _line(text) -> str:
    return " ".join(str(text).split())


def _copy_model(model: CompiledModel) -> CompiledModel:
    """A copy that goes on exactly as the model itself would."""
    return _copy_and_sizes(model)[0]


def _lasting(model) -> tuple[list, list]:
    """Of a large model: what never changes, so that copies share it, and what every step computes anew before it uses it."""
    lattice, operators, lasting, passing = model.lgca, list(model.pipeline.operators), [model.spec], []
    lasting += [vars(lattice).get(name) for name in ("coord_pairs", "nonborder", "xcoords", "ycoords", "zcoords")]
    while operators:
        operator = operators.pop()
        operators += getattr(operator, "operators", ())
        if isinstance(operator, PDEOperator):  # new ones are made where the flow of a field changes
            lasting += [vars(operator).get(name) for name in (*PDEOperator._MATRICES, "_base", "_outline")]
        if isinstance(operator, BoltzmannReorientationOperator):
            passing += [value for term in operator.terms for value in (term.field, term.weights)
                        if value is not None and not any(value is own for own in vars(lattice).values())]
    return [value for value in lasting if value is not None], passing


def _size(value) -> int:
    if isinstance(value, np.ndarray):
        return value.nbytes
    if isinstance(value, tuple):
        return sum(map(_size, value))
    if isinstance(value, list):
        return 110 * len(value)
    return sum(map(_size, (value.data, value.indices, value.indptr))) if hasattr(value, "indptr") else 0


def _together(sizes) -> int:
    """The memory of several copies: what they share counts once."""
    return sum({key: size for own in sizes for key, size in own.items()}.values())


def _copy_and_sizes(model: CompiledModel) -> tuple[CompiledModel, dict]:
    """A copy, and the bytes of its large parts by their identity."""
    lasting, passing = _lasting(model)
    memo = {id(model._transaction): None, **{id(value): value for value in lasting}, **{id(value): None for value in passing}}
    sizes = {id(value): _size(value) for value in lasting}
    try:
        copy = deepcopy(model, memo)
        sizes.update((id(value), value.nbytes) for value in memo.values() if isinstance(value, np.ndarray) and value.base is None)
        return copy, sizes
    except TypeError:  # a rule holds something that cannot be copied: its rules are compiled anew from the spec
        lattice, metadata = deepcopy(model.lgca, {id(model): None, **{id(value): value for value in lasting}}), deepcopy(model.metadata)
        context = ModelContext(lgca=lattice, spec=model.spec, fields=dict(model.context.fields), metadata=metadata,
                               first_step=model._step + 1)
        copy = CompiledModel(lgca=lattice, spec=model.spec, context=context, metadata=metadata, _step=model._step,
                             pipeline=_compile_running(context, model._step))
        lattice._compiled_model = copy
        sizes.update((id(value), value.nbytes) for value in vars(lattice).values() if isinstance(value, np.ndarray))
        return copy, sizes


def _bare(value):
    """A part of a document without what does not matter: keys that start with ``_``, and unset ones."""
    if isinstance(value, Mapping):
        return {key: _bare(item) for key, item in value.items() if not str(key).startswith("_") and item is not None}
    return [_bare(item) for item in value] if isinstance(value, (list, tuple)) else value


def _rules(document) -> dict:
    """The dynamics of a document as far as they run: without muted rules, names and notes."""
    dynamics = document["model"].get("dynamics") or {}
    running = [_bare(rule) for rule in dynamics.get("operators") or () if not rule.get("_muted")]
    return {"propagation": "default", "field_updates": "simultaneous", **_bare(dynamics), "operators": running}


def _differences(old, new, path=""):
    """``(path, old, new)`` of what differs between two dynamics, in words that fit in one line."""
    if isinstance(old, Mapping) and isinstance(new, Mapping):
        for key in dict.fromkeys([*old, *new]):
            if old.get(key) != new.get(key):
                yield from _differences(old.get(key), new.get(key), f"{path}.{key}" if path else str(key))
    elif isinstance(old, list) and isinstance(new, list) and len(old) == len(new):
        for index, (one, other) in enumerate(zip(old, new)):
            if one != other:
                name = other.get("name") if isinstance(other, Mapping) else None
                same = name and isinstance(one, Mapping) and one.get("name") == name
                yield from _differences(one, other, f"{path}[{index}]" + (f" {name}" if same else ""))
    else:
        yield path, _short(old), _short(new)


def _short(value) -> str:
    if isinstance(value, list) and value and all(isinstance(item, Mapping) for item in value):
        value = [item.get("name") or item.get("type") or item.get("block") for item in value]
    text = "default" if value is None else json.dumps(value, default=str)
    return text if len(text) <= 200 else text[:197] + "..."
