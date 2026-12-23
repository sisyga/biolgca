"""One running model of the interface: a thread that steps it, and the commands of the browser."""

from __future__ import annotations

import threading
import time

import numpy as np

from ..model import build_model
from .documents import AssetStore, spec_from_document
from .frames import frame_arrays, measure, pack


class Session:
    """A model that runs, pauses and changes; ``emit(message)`` gets dicts (JSON) and bytes (frames)."""

    def __init__(self, assets: AssetStore, emit):
        self.assets, self.emit = assets, emit
        self.lock = threading.RLock()
        self.wake = threading.Event()
        self.model = self.spec = self.document = None
        self.ids: list = []
        self.playing = self.closed = False
        self.steps_per_frame, self.fps = 1, 12
        self.step_number = self.run_number = self.frame_number = self.acked = 0
        self.subscribed = {"fields": [], "traits": [], "trait_values": None}
        self._new_series()
        self.thread = threading.Thread(target=self._loop, daemon=True, name="biolgca-studio-session")
        self.thread.start()

    # ------------------------------------------------------------ commands

    def handle(self, message: dict) -> dict:
        """Run one command; the answer without ``re`` and ``ok``. Raises what the model raises."""
        command = getattr(self, "do_" + str(message.get("type")), None)
        if command is None:
            raise ValueError(f"unknown message type {message.get('type')!r}")
        return command({key: value for key, value in message.items() if key not in ("id", "type")}) or {}

    def do_sync(self, message):
        document = message["document"]
        spec, ids = spec_from_document(document, self.assets)
        with self.lock:
            keep = (self.model is not None and not message.get("restart")
                    and all(self.document["model"].get(part) == document["model"].get(part) for part in ("space", "state", "time")))
            changed = keep and self.document["model"]["dynamics"] != document["model"]["dynamics"]
            if changed:
                self.model.reconfigure({"dynamics.operators": spec.dynamics.operators, "dynamics.propagation": spec.dynamics.propagation,
                                        "dynamics.field_updates": spec.dynamics.field_updates})
            elif not keep:
                self._build(spec)
            self.spec, self.document, self.ids = spec, document, ids
            if not keep:
                self._send_frame(force=True)
            return {"info": self.info(), "restarted": not keep, "changed": changed, "warnings": []}

    def do_play(self, message):
        self.playing = True
        self.wake.set()

    def do_pause(self, message):
        self.playing = False
        with self.lock:
            self._status()

    def do_step(self, message):
        self.playing = False
        with self.lock:
            for _ in range(max(1, int(message.get("n", 1)))):
                self._advance()
            self._send_frame(force=True)

    def do_reset(self, message):
        from dataclasses import replace

        with self.lock:
            seed = message.get("seed", "same")
            spec = self.spec
            if seed != "same":
                seed = int(np.random.SeedSequence().generate_state(1)[0]) if seed == "new" else int(seed)
                spec = replace(spec, time=replace(spec.time, seed=seed))
            self._build(spec)
            self._send_frame(force=True)
            return {"info": self.info()}

    def do_speed(self, message):
        self.steps_per_frame = max(1, int(message.get("steps_per_frame", self.steps_per_frame)))
        self.fps = max(0.0, float(message.get("fps", self.fps)))

    def do_subscribe(self, message):
        self.subscribed = {"fields": list(message.get("fields", ())), "traits": list(message.get("traits", ())), "trait_values": message.get("trait_values")}
        with self.lock:
            if self.model is not None and not self.playing:
                self._send_frame(force=True)

    def do_ack(self, message):
        self.acked = max(self.acked, int(message["frame"]))
        self.wake.set()

    # ------------------------------------------------------------ the model

    def _build(self, spec):
        self.model = build_model(spec)
        self.step_number = 0
        self.run_number += 1
        self._new_series()
        self._measure()

    def _new_series(self):
        self.series = {"steps": [], "values": {}}

    def _measure(self):
        self.series["steps"].append(self.step_number)
        for name, value in measure(self.model.lgca).items():
            self.series["values"].setdefault(name, []).append(value)

    def _advance(self):
        self.model.step()
        self.step_number += 1
        self._measure()

    def info(self) -> dict:
        lgca, state = self.model.lgca, self.model.spec.state
        traits = []
        if state.identity_based:
            from ..lattice_state import LatticeState

            traits = [name for name in LatticeState(lgca).cells.traits if name != "family"]
        family = ("ib" if state.volume_exclusion else "nove_ib") if state.identity_based else "classical" if state.volume_exclusion else "nove"
        return {"run": self.run_number, "step": self.step_number, "seed": self.model.spec.time.seed, "geometry": lgca.geometry,
                "dims": list(lgca.dims), "boundary": self.model.spec.space.boundary, "n_species": state.n_species, "K": int(lgca.K),
                "velocitychannels": int(lgca.velocitychannels), "restchannels": int(lgca.K - lgca.velocitychannels),
                "volume_exclusion": state.volume_exclusion, "identity_based": state.identity_based, "family": family,
                "capacity": int(getattr(lgca, "capacity", None) or lgca.K), "c": np.asarray(lgca.c, dtype=float).reshape(-1, lgca.velocitychannels).T.tolist(),
                "fields": [{"name": name, "vector": np.ndim(getattr(lgca, name)) > len(lgca.dims)} for name in state.fields],
                "traits": traits, "measures": [{"name": name, "label": name} for name in self.series["values"]],
                "operators": [{"id": identifier, "name": operator.name, "kind": operator.operator_kind}
                              for identifier, operator in zip(self.ids, self.model.pipeline.operators)]}

    # ------------------------------------------------------------ frames

    def _send_frame(self, force=False):
        self.frame_number += 1
        header = {"frame": self.frame_number, "step": self.step_number, "playing": self.playing, "run": self.run_number, "series": self.series}
        self._new_series()
        self.emit(pack(header, frame_arrays(self.model.lgca, **self.subscribed)))

    def _status(self, rate=0.0):
        self.emit({"type": "status", "playing": self.playing, "step": self.step_number, "steps_per_second": round(rate, 1), "recording": False})

    def _loop(self):
        while not self.closed:
            if not self.playing or self.model is None:
                self.wake.wait()
                self.wake.clear()
                continue
            start = time.perf_counter()
            try:
                with self.lock:
                    for _ in range(self.steps_per_frame):
                        self._advance()
            except Exception as exc:  # noqa: BLE001 - whatever the model raises is shown to the user
                self.playing = False
                self.emit({"type": "failed", "message": str(exc), "operator": None, "step": self.step_number + 1})
            while self.playing and self.frame_number - self.acked >= 2 and not self.closed:  # the browser is behind
                self.wake.wait(1.0)
                self.wake.clear()
            with self.lock:
                self._send_frame()
            if self.fps:
                time.sleep(max(0.0, 1 / self.fps - (time.perf_counter() - start)))
            self._status(self.steps_per_frame / max(time.perf_counter() - start, 1e-9))

    def close(self):
        self.closed, self.playing = True, False
        self.wake.set()
