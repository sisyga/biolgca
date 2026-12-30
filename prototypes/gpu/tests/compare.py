"""Does the graphics card do the same as biolgca in NumPy?  python tests/compare.py FOLDER"""
import json, sys
from pathlib import Path
import numpy as np
from scipy import stats
from starts import BETA, BIT, CASES, model, pack

folder = Path(sys.argv[1])
info = json.load(open(folder / "cases.json"))
KERNELS = [k for k in ("enumerate", "channels") if list(folder.glob(f"*.{k}.bin"))]
CX, CY = np.cos(np.arange(6) * np.pi / 3), np.sin(np.arange(6) * np.pi / 3)
CONFIGS = (np.arange(64)[:, None] >> np.arange(6)) & 1
FLUX = CONFIGS @ np.c_[CX, CY]

def nodes(states):  # bytes (y, x) -> biolgca's (x, y, channel)
    return ((states.T[..., None] >> np.arange(6)) & 1).astype(bool)

def measures(name):
    lgca = model(name, 0).lgca
    inner = lgca.nonborder
    def of(states):
        lgca.nodes[...] = False
        lgca.nodes[inner] = nodes(states)
        lgca.apply_boundaries(); lgca.update_dynamic_fields()
        density, flux = lgca.cell_density.astype(float), lgca.calc_flux(lgca.nodes)
        near, crowd = lgca.nb_sum(flux)[inner], lgca.nb_sum(density)[inner]
        d, j = density[inner], flux[inner]
        n = d.sum()
        a = np.r_[d[0], d[-1], d[:, 0], d[:, -1]].mean()
        return [n, np.hypot(*j.sum((0, 1))) / n, (j * near).sum() / n, d.var(), (d * crowd).mean(), (j ** 2).sum() / n, a,
                np.hypot(*j[:10, :10].sum((0, 1)))]
    return of

LABELS = ["cells", "polarization", "alignment with neighbours", "variance of density", "density next door", "flux squared", "cells at walls", "local stream"]
worst = []
for name, (w, h, *_ ) in CASES.items():
    of = measures(name)
    read = lambda what: np.array([of(s) for s in np.fromfile(folder / f"{name}.{what}.bin", np.uint8).reshape(-1, h, w)])
    base = read("numpy")
    for kernel in KERNELS:
        mine = read(kernel)
        assert np.array_equal(base[:, 0], mine[:, 0]), "number of cells"
        for k, label in enumerate(LABELS[1:], 1):
            t, ks = stats.ttest_rel(base[:, k], mine[:, k]).pvalue, stats.ks_2samp(base[:, k], mine[:, k]).pvalue
            worst += [t, ks]
            print(f"{name:8} {kernel:10} {label:26} {base[:, k].mean():8.4f} {mine[:, k].mean():8.4f}  t {t:.3f}  KS {ks:.3f}")
print(f"{len(worst)} tests, smallest p {min(worst):.4f} (times number of tests: {min(worst) * len(worst):.2f})\n")

# single nodes: how often every configuration follows, against exp(beta J . J(s)) / Z in double precision
for file in sorted(folder.glob("single.*.bin")):
    name = file.name.split(".")[1]
    start = np.fromfile(file, np.uint8).reshape(8, 8)
    lgca = model(name, 0, dims=(8, 8)).lgca
    inner = lgca.nonborder
    # where does the propagation of biolgca bring every cell?
    target = np.empty((8, 8, 6), int)
    for x, y, k in np.ndindex(8, 8, 6):
        lgca.nodes[...] = False
        lgca.nodes[x + 1, y + 1, k] = True
        lgca.apply_boundaries(); lgca.propagation(); lgca.apply_boundaries()
        target[x, y, k] = np.flatnonzero(lgca.nodes[inner])[0]
    lgca.nodes[...] = False
    lgca.nodes[inner] = nodes(start)
    lgca.apply_boundaries()
    near = lgca.nb_sum(lgca.calc_flux(lgca.nodes))[inner]
    n = nodes(start).sum(-1)
    score = BETA[name] * near @ FLUX.T
    score[CONFIGS.sum(-1) != n[..., None]] = -np.inf
    p = np.exp(score - score.max(-1, keepdims=True)); p /= p.sum(-1, keepdims=True)
    for kernel in KERNELS:
        out = np.fromfile(str(file)[:-4] + f".{kernel}.out", np.uint8).reshape(-1, 8, 8)
        bits = ((out.transpose(0, 2, 1)[..., None] >> np.arange(6)) & 1).reshape(len(out), -1)
        after = (bits[:, target.ravel()].reshape(-1, 8, 8, 6) * BIT).sum(-1)
        chi, free, rare, seen_rare = 0.0, 0, 0.0, 0
        values = []
        for x, y in np.ndindex(8, 8):
            seen, expected = np.bincount(after[:, x, y], minlength=64), p[x, y] * len(out)
            assert not seen[p[x, y] == 0].any(), "an impossible configuration"
            usual = expected >= 5
            rare += expected[~usual].sum(); seen_rare += seen[~usual].sum()
            if usual.sum() > 1:
                e = np.r_[expected[usual], expected[~usual].sum()]; s = np.r_[seen[usual], seen[~usual].sum()]
                keep = e >= 1
                c = ((s - e)[keep] ** 2 / e[keep]).sum(); f = keep.sum() - 1
                chi += c; free += f; values.append(stats.chi2.sf(c, f))
        print(f"{file.name:26} {kernel:10} largest flux next door {np.hypot(*near.T).max():.1f}  chi2 {chi:.0f} for {free} degrees: p {stats.chi2.sf(chi, free):.3f}, "
              f"smallest of {len(values)} nodes {min(values):.4f}; rare configurations {seen_rare}, expected {rare:.1f}")
