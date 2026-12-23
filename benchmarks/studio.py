"""Where the time of a step goes in biolgca Studio, for the examples of its gallery.

Every example runs for some steps as in a session of the interface; the time per step is split into the
operators, propagation, the rest of the step (checkpoint, boundaries), the measurements of the plots, packing
the frame and compressing it for the browser::

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run python benchmarks/studio.py
    ... benchmarks/studio.py start:epidemic start:predator_prey --seconds 4 --operators
    ... benchmarks/studio.py --output after.json --compare before.json
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
import zlib
from pathlib import Path

from lgca.model import build_model
from lgca.studio import documents, gallery
from lgca.studio.frames import Look, frame_arrays, measure, pack
from lgca.studio.server import keep_memory

PARTS = ("operators", "propagation", "rest", "measure", "pack", "compress")


def split(identifier: str, seconds: float = 2.0, warm_up: int = 20) -> dict:
    """Milliseconds per step of the example ``identifier``, by part; every step sends a frame."""
    assets = documents.AssetStore()
    document = gallery.document(identifier, assets)
    spec, _ = documents.spec_from_document(document, assets)
    model = build_model(spec)
    fields = list(spec.state.fields)
    shown = [name for name in fields[:1]]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(warm_up):
            model.step()
        total, timing, steps, size, sent = dict.fromkeys(PARTS, 0.0), {}, 0, 0, 0
        compressor = zlib.compressobj(1, zlib.DEFLATED, -15, 5)
        started = time.perf_counter()
        while time.perf_counter() - started < seconds:
            marks = [time.perf_counter()]
            model.step(timing=timing)
            marks.append(time.perf_counter())
            look = Look(model.lgca)
            values = measure(model.lgca, spec.state.fields, look)
            marks.append(time.perf_counter())
            data = pack({"step": steps, "series": {"steps": [steps], "values": {name: [0] for name in values}}},
                        frame_arrays(model.lgca, fields=shown, look=look))
            marks.append(time.perf_counter())
            sent += len(compressor.compress(data)) + len(compressor.flush(zlib.Z_SYNC_FLUSH))
            marks.append(time.perf_counter())
            for part, begin, end in zip(("rest", "measure", "pack", "compress"), marks, marks[1:]):
                total[part] += end - begin
            steps += 1
            size += len(data)
    names = {}
    for (name, kind), item in timing.items():
        part = "propagation" if kind == "propagation" else "operators"
        total[part] += item["total_seconds"]
        total["rest"] -= item["total_seconds"]
        if part == "operators":
            names[name] = round(1000 * item["total_seconds"] / steps, 2)
    milliseconds = {part: round(1000 * total[part] / steps, 2) for part in PARTS}
    whole = sum(milliseconds.values())
    return {"id": identifier, "dims": list(spec.space.dims), "geometry": spec.space.geometry, "cells": int(look.counts.sum()),
            "steps": steps, "milliseconds": milliseconds, "total": round(whole, 2), "steps_per_second": round(1000 / whole, 1),
            "frame_kb": round(size / steps / 1000, 1), "sent_kb": round(sent / steps / 1000, 1), "operators": names}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.partition("\n")[0])
    parser.add_argument("ids", nargs="*", help="examples, e.g. start:epidemic; default: all")
    parser.add_argument("--seconds", type=float, default=2.0, help="time for each example")
    parser.add_argument("--operators", action="store_true", help="also the time of every operator")
    parser.add_argument("--output", type=Path, help="write the results as JSON")
    parser.add_argument("--compare", type=Path, help="results of an earlier run, to print the gain")
    options = parser.parse_args()
    keep_memory()  # as the server does
    before = {row["id"]: row for row in json.loads(options.compare.read_text())} if options.compare else {}
    rows = []
    print(f"{'example':<40}{'cells':>8}{'steps/s':>9}{'ms':>8}  " + "".join(f"{part:>12}" for part in PARTS) + f"{'kB sent':>9}")
    for identifier in options.ids or [entry["id"] for entry in gallery.gallery()]:
        row = split(identifier, options.seconds)
        rows.append(row)
        gain = f"  was {before[identifier]['total']:.1f} ms" if identifier in before else ""
        print(f"{identifier:<40}{row['cells']:>8}{row['steps_per_second']:>9}{row['total']:>8}  "
              + "".join(f"{row['milliseconds'][part]:>12}" for part in PARTS) + f"{row['sent_kb']:>9}{gain}", flush=True)
        if options.operators:
            print("    " + ", ".join(f"{name} {value}" for name, value in row["operators"].items()))
    if options.output:
        options.output.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
