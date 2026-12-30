"""The compiled core and NumPy of biolgca on this machine, same models as bench.js: milliseconds per step."""
import sys, time
from lgca.model import ModelSpec, SpaceSpec, StateSpec, TimeSpec, build_model
from lgca.pipeline import InteractionPipelineSpec

def median(work, seconds=0.5):
    times, end = [], time.perf_counter() + seconds
    while len(times) < 3 or time.perf_counter() < end:
        t = time.perf_counter(); work(); times.append((time.perf_counter() - t) * 1000)
    return sorted(times)[len(times) // 2]

print("size,density,backend,ms_per_step")
for backend, sizes in (("fast", (52, 100, 200, 500, 1000, 2000)), ("numpy", (52, 200, 1000))):
    for size in sizes:
        for density in (0.5, 3.0):
            m = build_model(ModelSpec(space=SpaceSpec(geometry="hex", dims=(size, size), boundary="reflecting"),
                state=StateSpec(density=density, restchannels=0), time=TimeSpec(steps=1, seed=1),
                dynamics=InteractionPipelineSpec(operators=[{"name": "polar_alignment", "parameters": {"beta": 3.0}}])), backend=backend)
            m.rollback = False
            work = (lambda: m.step(export=False)) if backend == "fast" else m.step
            for _ in range(min(60, max(3, 6_000_000 // size ** 2)) if backend == "fast" else 3): work()
            print(f"{size}x{size},{density},{backend},{median(work):.4f}", flush=True)
