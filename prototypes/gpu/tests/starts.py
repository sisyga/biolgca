"""Writes the starts for check_gpu.mjs, and what biolgca (NumPy) makes of the same starts: python tests/starts.py FOLDER"""
import sys, json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from lgca.model import ModelSpec, SpaceSpec, StateSpec, TimeSpec, build_model
from lgca.pipeline import InteractionPipelineSpec

BIT = 1 << np.arange(6)
CASES = {"example": (50, 50, "reflecting", 0.5), "dense": (50, 50, "periodic", 3.0), "wall": (50, 50, "reflecting", 3.0),
         "weak": (50, 50, "periodic", 2.0)}
BETA = {"example": 3.0, "dense": 3.0, "wall": 1.0, "weak": 0.3}
RUNS, STEPS = 240, 100

def model(name, seed, dims=None, density=None):
    w, h, boundary, d = CASES[name]
    return build_model(ModelSpec(space=SpaceSpec(geometry="hex", dims=dims or (w, h), boundary=boundary),
        state=StateSpec(density=density or d, restchannels=0), time=TimeSpec(steps=STEPS, seed=seed),
        dynamics=InteractionPipelineSpec(operators=[{"name": "polar_alignment", "parameters": {"beta": BETA[name]}}])))

def pack(lgca):  # (x, y, channel) -> byte per node, x next to each other
    return (lgca.nodes[lgca.nonborder] @ BIT).T.astype(np.uint8)

def one(job):
    name, seed = job
    m = model(name, seed)
    start = pack(m.lgca)
    m.advance(STEPS)
    return start, pack(m.lgca)

def main(folder):
    folder.mkdir(exist_ok=True)
    with ProcessPoolExecutor(4) as pool:
        for name in CASES:
            found = list(pool.map(one, [(name, s) for s in range(RUNS)], chunksize=10))
            for k, what in enumerate(("start", "numpy")):
                np.stack([f[k] for f in found]).tofile(folder / f"{name}.{what}.bin")
    # small lattices from ordered runs, to compare the probabilities of single nodes
    for name, density in (("dense", 3.0), ("dense", 1.5), ("wall", 3.5), ("example", 2.0)):
        m = model(name, 7, dims=(8, 8), density=density)
        m.advance(30)
        pack(m.lgca).tofile(folder / f"single.{name}.{density}.bin")
    json.dump({"cases": {k: [*v, BETA[k]] for k, v in CASES.items()}, "runs": RUNS, "steps": STEPS}, open(folder / "cases.json", "w"))

if __name__ == "__main__":
    main(Path(sys.argv[1]))
