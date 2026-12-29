"""Time per step of the compiled core and of NumPy, for models of several kinds.

    OMP_NUM_THREADS=1 uv run python benchmarks/backends.py
    OMP_NUM_THREADS=1 uv run python benchmarks/backends.py --size 100 --only evolution

Every model runs with both backends for ``--seconds`` after some steps that do not count, in which the core records the
rules. The table names the median time of a step, without observers.
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from lgca.model import ModelSpec, SpaceSpec, StateSpec, TimeSpec, build_model
from lgca.pipeline import InteractionPipelineSpec, ReorientationSpec
from lgca.pipeline import ReorientationTermSpec as Term

WALK = {"name": "random_walk"}
GROWTH = {"name": "birth_death", "parameters": {"birth_rate": 0.2, "death_rate": 0.05}}
MUTATION = {"r_b": {"distribution": "normal", "scale": 0.02, "bounds": [0, 1]}}


def models(size: int) -> dict:
    """name -> (lattice, options of the state, operators)."""
    plane, cube = ("hex", (size, size)), ("cubic", (round(size ** (2 / 3)),) * 3)
    return {
        "growth and random walk": (plane, {}, [GROWTH, WALK]),
        "growth and random walk, 3D": (cube, {}, [GROWTH, WALK]),
        "alignment (flocking)": (plane, {}, [ReorientationSpec(terms=[Term("polar_alignment", beta=1.0)])]),
        "go or grow, no volume exclusion": (plane, {"volume_exclusion": False, "capacity": 8}, [
            {"name": "go_or_rest", "parameters": {"kappa": 4.0, "theta": 0.2}},
            {"name": "go_or_grow.growth", "parameters": {"r_b": 0.5, "r_d": 0.05}},
            {"name": "random_walk", "parameters": {"channels": "velocity"}}]),
        "chemotaxis to a signal that the cells secrete": (plane, {"fields": {"signal": np.zeros(plane[1])}}, [
            {"name": "pde", "parameters": {"field": "signal", "diffusion": 1.0, "decay": 0.1, "cells": [{"production": 0.1}]}},
            ReorientationSpec(terms=[Term("chemotaxis", beta=2.0, parameters={"field": "signal"})])]),
        "individual cells: evolution of the birth rate": (
            plane, {"identity_based": True, "traits": {"r_b": 0.2}},
            [{"name": "birth_death", "parameters": {"birth_rate": "r_b", "death_rate": 0.05, "mutation": MUTATION}}, WALK]),
        "the same without volume exclusion": (
            plane, {"identity_based": True, "volume_exclusion": False, "capacity": 8, "traits": {"r_b": 0.2}},
            [{"name": "birth_death", "parameters": {"birth_rate": "r_b", "death_rate": 0.05, "mutation": MUTATION}}, WALK]),
        "individual cells: alignment by a trait": (
            plane, {"identity_based": True, "traits": {"strength": 1.0}},
            [ReorientationSpec(terms=[Term("polar_alignment", beta=1.0, trait="strength")])]),
    }


def milliseconds(spec, backend, seconds, warm_up=5) -> tuple[float, int]:
    """The median time of a step, and the number of cells at the end."""
    model = build_model(spec, backend=backend)
    model.advance(warm_up)
    times, end = [], time.perf_counter() + seconds
    while len(times) < 3 or time.perf_counter() < end:
        start = time.perf_counter()
        model.step(export=False) if backend == "fast" else model.step()
        times.append(time.perf_counter() - start)
    if backend == "fast":
        left = [row["name"] for row in model.backend.report() if not row["compiled"]]
        assert not left, f"NumPy runs {left}"
        model.backend.export()
    return 1000 * float(np.median(times)), int(model.lgca.cell_density[model.lgca.nonborder].sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--size", type=int, default=200, help="nodes along each axis (default 200)")
    parser.add_argument("--seconds", type=float, default=2.0, help="for each model and backend")
    parser.add_argument("--only", default="", help="models whose name contains this")
    options = parser.parse_args()
    print("| Model | Nodes | Cells | NumPy, ms per step | Core, ms per step | Times faster |\n|---|---|---|---|---|---|")
    for name, ((geometry, dims), state, operators) in models(options.size).items():
        if options.only not in name:
            continue
        spec = ModelSpec(space=SpaceSpec(geometry=geometry, dims=dims), state=StateSpec(density=0.4 * 7, restchannels=1, **state),
                         time=TimeSpec(steps=1, seed=1), dynamics=InteractionPipelineSpec(operators=operators))
        (slow, _), (fast, cells) = (milliseconds(spec, backend, options.seconds) for backend in ("numpy", "fast"))
        print(f"| {name} | {' × '.join(map(str, dims))} | {cells:,} | {slow:.1f} | {fast:.2f} | {slow / fast:.0f} |", flush=True)


if __name__ == "__main__":
    main()
