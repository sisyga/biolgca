"""Does the compiled core (``backend="fast"``) do the same as NumPy? A comparison of many short runs.

The two use different random numbers, so single runs differ. This script runs every model many times with both and
compares the distributions of what the runs measure: numbers of cells, crowding, polarization, correlations of
neighbours, cells at the walls, moments of the fields, and in identity-based models traits, their coupling to the density,
and families. Run ``k`` of both starts from the same cells, so the means are compared with a paired t-test and the
distributions with a Kolmogorov-Smirnov test.

    uv run python benchmarks/backend_agreement.py --output agreement.json --report agreement.md
    uv run python benchmarks/backend_agreement.py gallery --runs 100        # one group of models
    uv run python benchmarks/backend_agreement.py rules -k hex -k birth     # names that contain all of these
    uv run python benchmarks/backend_agreement.py --backend gpu             # the graphics card in place of the core

A model fails if a p-value, multiplied by the number of tests of the model, is below ``--alpha`` divided by the number
of models, in the first runs and again in four times as many with other seeds. Rules that the core leaves to NumPy are
named in the report.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import lru_cache

import numpy as np

DIMS = {"lin": (120,), "square": (14, 12), "hex": (14, 12), "cubic": (6, 7, 5), "moore": (6, 5, 7)}
FAMILIES = {"ve": (True, False), "nove": (False, False), "ib": (True, True), "nove_ib": (False, True)}
BOUNDARIES = ("periodic", "reflect", "absorb")


# ------------------------------------------------------------------------------------------- the models

@lru_cache(maxsize=1)
def cases() -> dict:
    """name -> function that returns a ``ModelSpec`` and functions that draw the traits of the first cells."""
    found = {}
    from lgca.studio import gallery

    for entry in gallery.gallery():
        found[f"gallery {entry['id']}"] = lambda name=entry["id"]: (gallery.load(name), {})
    boundary = 0
    for rule, (families, operators, options) in _rules().items():
        for family in families:
            for geometry in DIMS:
                boundary += 1  # every rule and every geometry meets all of them
                name = f"rules {rule}, {geometry}, {family}, {BOUNDARIES[boundary % 3]}"
                found[name] = lambda a=(geometry, family, BOUNDARIES[boundary % 3], operators, options): _spec(*a)
            if not FAMILIES[family][1]:  # for blocks of empty or full nodes, the core has shorter programs
                found[f"regions {rule}, {family}"] = lambda a=("hex", family, "reflect", operators, options): _spec(*a, regions=True)
    return found


def _spec(geometry, family, boundary, operators, options, regions=False):
    from lgca.model import ModelSpec, SpaceSpec, StateSpec
    from lgca.pipeline import InteractionPipelineSpec

    exclusion, identity = FAMILIES[family]
    dims, state = DIMS[geometry], {"density": 2.5, "restchannels": 2 if exclusion else 1, **options}
    if regions:
        dims, species = (24, 36), state.get("n_species", 1)
        y = np.arange(36)[:, None, None]  # from empty nodes over mixed ones to full ones
        nodes = np.random.default_rng(1).random((*dims, species, 6 + state["restchannels"])) < np.where(y < 12, 0, np.where(y < 24, 0.4, 1))
        state |= {"density": None, "nodes": (nodes if species > 1 else nodes[:, :, 0]).astype(int)}
    traits = state.pop("traits", {})
    fields = {name: _field(kind, dims) for name, kind in state.pop("fields", {}).items()}
    drawn = {name: own for name, own in traits.items() if callable(own)}
    if identity:
        state["traits"] = {name: own(np.random.default_rng(1), 1)[0] if name in drawn else own for name, own in traits.items()}
    if not exclusion:
        state.setdefault("capacity", 6)
    spec = ModelSpec(space=SpaceSpec(geometry=geometry, dims=dims, boundary=boundary),
                     state=StateSpec(volume_exclusion=exclusion, identity_based=identity, fields=fields, **state),
                     dynamics=InteractionPipelineSpec(operators=operators(identity)))
    return spec, drawn


def _field(kind, dims):
    x = np.indices(dims).astype(float)
    if kind == "wave":
        return 1 + np.sin(2 * np.pi * x[0] / dims[0])
    if kind == "vector":
        return np.stack([np.cos(2 * np.pi * own / size) for own, size in zip(x, dims)], axis=-1)
    raise ValueError(kind)


def _rules() -> dict:
    """name -> (state families, function that returns the operators, options of the state)."""
    from lgca.pipeline import ReorientationSpec
    from lgca.pipeline import ReorientationTermSpec as Term

    every, unlabelled, labelled = tuple(FAMILIES), ("ve", "nove"), ("ib", "nove_ib")
    walk = {"name": "random_walk"}

    def turn(*terms, **options):
        return lambda identity: [ReorientationSpec(terms=list(terms), **options)]

    def grow(mutation, **parameters):
        return lambda identity: [{"name": "birth_death", "parameters": {
            "birth_rate": "r_b", "death_rate": 0.1, "mutation": mutation, **parameters}}, walk]

    return {
        "random walk": (every, lambda identity: [walk], {}),
        "walk of moving cells": (every, lambda identity: [{"name": "random_walk", "parameters": {"channels": "velocity"}}], {}),
        "birth and death": (every, lambda identity: [
            {"name": "birth_death", "parameters": {"birth_rate": 0.3, "death_rate": 0.1}}, walk], {}),
        "birth without crowding": (every, lambda identity: [
            {"name": "birth_death", "parameters": {"birth_rate": 0.1, "death_rate": 0.05, "crowding": False}}, walk],
            {"density": 1.0}),
        "go or rest": (every, lambda identity: [
            {"name": "go_or_rest", "parameters": {"kappa": 4.0, "theta": 0.4}},
            {"name": "random_walk", "parameters": {"channels": "velocity"}}], {}),
        "go or grow": (every, lambda identity: [
            {"name": "go_or_rest", "parameters": {"kappa": 4.0, "theta": 0.4}},
            {"name": "go_or_grow.growth", "parameters": {"r_b": 0.4, "r_d": 0.1}},
            {"name": "random_walk", "parameters": {"channels": "velocity"}}], {}),
        "alignment": (every, turn(Term("polar_alignment", beta=0.6), Term("resting_bias", beta=0.5)), {}),
        "nematic alignment and repulsion": (every, turn(Term("nematic_alignment", beta=0.4), Term("steric_repulsion", beta=0.2)), {}),
        "aggregation and persistence": (every, turn(Term("aggregation", beta=0.3), Term("persistent_walk", beta=0.5)), {}),
        "chemotaxis": (every, turn(Term("chemotaxis", beta=3.0, parameters={"field": "signal"})), {"fields": {"signal": "wave"}}),
        "directed motion": (every, turn(Term("directed_motion", beta=0.8, parameters={"field": "wind"})),
                            {"fields": {"wind": "vector"}}),
        "reorientation in the velocity channels": (every, turn(Term("polar_alignment", beta=0.8),
                                                               parameters={"channels": "velocity"}), {}),
        "switch of species": (unlabelled, lambda identity: [
            {"name": "phenotype_switch", "parameters": {"rates": [[0.0, 0.3], [0.1, 0.0]]}}, walk], {"n_species": 2}),
        "two species": (unlabelled, turn(Term("aggregation", beta=0.5, species=0, sensed_species=1),
                                         Term("polar_alignment", beta=0.5, species=1)), {"n_species": 2}),
        "births of two species": (unlabelled, lambda identity: [
            {"name": "birth_death", "parameters": {"birth_rate": [0.3, 0.1], "death_rate": [0.0, 0.2]}}, walk],
            {"n_species": 2, "density": 1.5}),
        "birth rates that mutate": (labelled, grow({"r_b": {"distribution": "normal", "scale": 0.1, "bounds": [0, 1]}}),
                                    {"traits": {"r_b": lambda rng, n: rng.uniform(0.1, 0.9, n)}}),
        "mutations drawn again at a bound": (labelled, grow({"r_b": {
            "distribution": "normal", "scale": 0.3, "bounds": [0, 1], "at_bounds": "redraw"}}), {"traits": {"r_b": 0.4}}),
        "drivers and passengers": (labelled, grow([
            {"probability": 0.2, "traits": {"r_b": {"distribution": "exponential", "scale": 0.2}}},
            {"probability": 0.8, "traits": {"r_b": {"distribution": "gamma", "shape": 0.7, "scale": 0.1, "operation": "subtract"},
                                            "size": {"distribution": "lognormal", "sigma": 0.3, "operation": "multiply"}}},
            {"probability": 0.5, "when": {"size": [1.0, None]}, "traits": {"size": {"value": 0.5, "operation": "set"}}}]),
            {"traits": {"r_b": 0.4, "size": 1.0}}),
        "families": (labelled, grow({"probability": 0.3, "traits": {"r_b": {
            "distribution": "uniform", "low": -0.1, "high": 0.1, "bounds": [0, 1]}}}, new_family=True), {"traits": {"r_b": 0.4}}),
        "go or grow with traits": (labelled, lambda identity: [
            {"name": "go_or_rest", "parameters": {"kappa": "kappa", "theta": "theta"}},
            {"name": "go_or_grow.growth", "parameters": {"r_b": 0.4, "r_d": 0.1, "mutation": {"kappa": 1.0, "theta": 0.05}}},
            {"name": "random_walk", "parameters": {"channels": "velocity"}}],
            {"traits": {"kappa": lambda rng, n: rng.normal(0, 4, n), "theta": 0.4}}),
        "switch of a trait": (labelled, lambda identity: [{"name": "trait_switch", "parameters": {"switch": [
            {"when": {"type": 0}, "traits": {"type": {"value": 1, "operation": "set"}},
             "probability": {"max": 0.5, "cues": [{"name": "density", "kappa": 6, "theta": 0.5}]}},
            {"when": {"type": 1}, "probability": 0.2, "traits": {"type": {"value": 0, "operation": "set"}}}]}}, walk],
            {"traits": {"type": lambda rng, n: rng.integers(0, 2, n)}}),
        "alignment by a trait": (labelled, turn(Term("polar_alignment", beta=1.0, trait="strength"), Term("aggregation", beta=0.2)),
                                 {"traits": {"strength": lambda rng, n: rng.uniform(-1, 2, n)}}),
    }


# ------------------------------------------------------------------------------------- what is measured

def measure(model) -> dict[str, float]:
    """Numbers that describe the state of a model."""
    from lgca.lattice_state import LatticeState

    state = LatticeState(model.lgca)
    counts, axes = state.counts.astype(float), tuple(range(len(state.dims)))
    velocity, found = state.velocitychannels, {}
    density, flux = counts.sum(-1), counts[..., :velocity] @ np.asarray(state.c).T
    for species in range(counts.shape[-2]):
        own, turned, name = density[..., species], flux[..., species, :], f" {species}" if counts.shape[-2] > 1 else ""
        around = np.asarray(state.neighbor_sum(own))
        found.update({
            f"cells{name}": own.sum(), f"resting{name}": counts[..., species, velocity:].sum(),
            f"density²{name}": (own ** 2).sum(), f"neighbours{name}": (own * around).sum(),
            f"empty nodes{name}": (own == 0).sum(), f"most cells{name}": own.max(),
            f"flux²{name}": (turned ** 2).sum(),
            f"flux of neighbours{name}": (turned * np.asarray(state.neighbor_sum(turned))).sum(),
            **{f"flux {'xyz'[axis]}{name}": turned[..., axis].sum() for axis in axes},
            **{f"wall {'xyz'[axis]}{side}{name}": np.take(own, at, axis=axis).sum() for axis in axes
               for side, at in (("-", 0), ("+", -1))}})
    if counts.shape[-2] == 2:
        found["both species"] = (density[..., 0] * density[..., 1]).sum()
    for name in model.spec.state.fields:
        values = np.asarray(state.field(name), dtype=float)
        found[f"mean {name}"], found[f"mean {name}²"] = values.mean(), (values ** 2).mean()
        if values.shape == state.dims:
            found[f"{name} at cells"] = (values[..., None] * density).sum()
    if state.identity_based:
        cells, total = state.cells, density[..., 0]
        for name in cells.traits:
            if name != "family":
                own = np.asarray(cells[name], dtype=float)
                found.update({f"sum {name}": own.sum(), f"sum {name}²": (own ** 2).sum(),
                              f"{name} · density": (own * total[cells.node]).sum(),
                              f"{name} at rest": own[cells.channel >= velocity].sum()})
        if "family" in cells.traits:
            sizes = np.bincount(np.asarray(cells["family"], dtype=int))
            found.update({"families": (sizes > 0).sum(), "largest family": sizes.max(initial=0), "families²": (sizes ** 2.0).sum(),
                          "families so far": model.lgca.maxfamily})
        found["labels so far"] = model.lgca.maxlabel
    return {name: float(value) for name, value in found.items()}


def runs(name, seeds, steps, other="fast"):
    """The measurements of runs with both backends, ``{backend: {observable: values}}``, times and what NumPy ran."""
    from lgca.model import TimeSpec, build_model

    warnings.simplefilter("ignore")
    (spec, traits), left = cases()[name](), {}
    times = sorted({max(1, steps // 3), steps})
    values, seconds = {"numpy": {}, "fast": {}}, {"numpy": 0.0, "fast": 0.0}
    for seed in seeds:
        for backend, own in values.items():  # "fast" stands for the other backend, also if that is the graphics card
            model = build_model(replace(spec, time=TimeSpec(steps=steps, seed=int(seed))), backend=other if backend == "fast" else backend)
            for trait, draw in traits.items():
                values_of_cells = model.lgca.props[trait]
                values_of_cells[:] = draw(np.random.default_rng(seed), len(values_of_cells))
            start, done = time.perf_counter(), 0
            for until in times:
                model.advance(until - done)
                done = until
                seconds[backend] += time.perf_counter()  # measuring does not count
                for observable, value in measure(model).items():
                    if observable == "labels so far" and other == "gpu":
                        continue  # cells that are born and die on the card between two looks get none
                    own.setdefault(f"{observable}, step {until}", []).append(value)
                seconds[backend] -= time.perf_counter()
            seconds[backend] += time.perf_counter() - start
            if backend == "fast":
                left.update({row["name"]: row["reason"] for row in model.backend.report() if not row["compiled"]})
                if other == "gpu" and model.backend.refusal:
                    left["not on the graphics card"] = model.backend.refusal
    return values, seconds, left


def compare(values, rounding=1e-9) -> dict:
    """p-values of all observables; the differences in standard errors and relative to the mean."""
    from scipy import stats

    rows = {}
    for observable, slow in values["numpy"].items():
        fast = values["fast"].get(observable, [])
        if len(fast) != len(slow):  # e.g. families that only one of the backends has
            rows[observable] = {"p": 0.0, "z": math.inf, "difference": math.nan, "error": math.nan}
            continue
        slow, fast = np.array(slow), np.array(fast)
        difference = fast - slow
        error = difference.std(ddof=1) / math.sqrt(len(slow))
        scale = max(abs(slow.mean()), slow.std(), 1e-300)
        if np.allclose(slow, fast, rtol=rounding, atol=rounding):
            p, z = 1.0, 0.0
        elif error == 0:
            p, z = 0.0, math.inf
        else:
            z = difference.mean() / error
            p = 2 * stats.t.sf(abs(z), len(slow) - 1)
            p = min(1.0, 2 * min(p, stats.ks_2samp(slow, fast).pvalue))
        rows[observable] = {"p": float(p), "z": float(z), "difference": float(difference.mean() / scale), "error": float(error / scale)}
    return rows


def check(pool, name, number, steps, first_seed, chunks=4, other="fast") -> dict:
    """Run a model and compare the backends."""
    seeds = np.arange(first_seed, first_seed + number)
    parts = [pool.submit(runs, name, own.tolist(), steps, other) for own in np.array_split(seeds, chunks)]
    return {"parts": parts, "name": name, "runs": number, "steps": steps, "rounding": 3e-6 if other == "gpu" else 1e-9}


def result(job) -> dict:
    values, seconds, left = {"numpy": {}, "fast": {}}, {"numpy": 0.0, "fast": 0.0}, {}
    for part in job["parts"]:
        try:
            own, spent, other = part.result()
        except Exception as error:  # noqa: BLE001 - the other models go on
            return {"name": job["name"], "runs": job["runs"], "steps": job["steps"], "tests": 0, "p": 0.0, "z": math.nan,
                    "worst": f"{type(error).__name__}: {error}", "difference": math.nan, "exact": False, "precision": math.nan,
                    "numpy_ms": math.nan, "fast_ms": math.nan, "left_to_numpy": {}, "rows": {}, "error": True}
        left.update(other)
        for backend, found in values.items():
            seconds[backend] += spent[backend]
            for observable, more in own[backend].items():
                found.setdefault(observable, []).extend(more)
    rows = compare(values, job["rounding"])
    worst = min(rows, key=lambda key: rows[key]["p"])
    precision = [row["error"] for row in rows.values() if math.isfinite(row["error"])]
    return {"name": job["name"], "runs": job["runs"], "steps": job["steps"], "tests": len(rows),
            "p": min(1.0, rows[worst]["p"] * len(rows)), "worst": worst, **{key: rows[worst][key] for key in ("z", "difference")},
            "exact": all(row["z"] == 0 for row in rows.values()), "precision": float(np.median(precision or [0])),
            "numpy_ms": 1000 * seconds["numpy"] / job["runs"] / job["steps"],
            "fast_ms": 1000 * seconds["fast"] / job["runs"] / job["steps"], "left_to_numpy": left, "rows": rows}


# --------------------------------------------------------------------------------------------- the report

def together(results) -> str:
    """All differences of means at once: a small error that many models share would make them larger than chance does."""
    from scipy import stats

    drawn = [(row["z"], model["runs"] - 1) for model in results for row in model["rows"].values() if 0 < abs(row["z"]) < math.inf]
    if not drawn:
        return ""
    z, free = np.array(drawn).T
    expected = 2 * stats.t.sf(3, free).mean()
    return (f"All {len(z)} differences of means that are not exactly 0, in standard errors: mean {z.mean():+.3f}, spread "
            f"{z.std():.3f} (0 and {np.sqrt(np.mean(free / (free - 2))):.3f} by chance alone); {np.mean(abs(z) > 3):.2%} are "
            f"above 3 (by chance {expected:.2%}).")


def report(results, alpha) -> str:
    failed = [row for row in results if row["failed"]]
    explanation = (
        "p: the smallest p-value of the model, multiplied by its number of comparisons. Precision: the median standard error "
        f"of a difference, relative to the mean or spread. A model differs if p < {alpha} / {len(results)} in the first runs "
        "and again in four times as many with other seeds.")
    totals = (f"{len(results)} models, {sum(row['runs'] for row in results)} runs with each backend, "
              f"{sum(row['tests'] for row in results)} comparisons. Models that differ: {len(failed)}.")
    lines = ["# Agreement of the compiled core with NumPy", "", totals, "", together(results), "", explanation, "",
             "| Model | Runs × steps | p | Largest difference | Precision | ms per step, NumPy → core | Rules left to NumPy |",
             "|---|---|---|---|---|---|---|"]
    for row in sorted(results, key=lambda row: (not row["failed"], row["name"])):
        left = "; ".join(f"{name}: {reason}" for name, reason in row["left_to_numpy"].items())
        verdict = "**differs** " if row["failed"] else ""
        p = "exactly equal" if row["exact"] else f"{row['p']:.2g}"
        lines.append(f"| {row['name']} | {row['runs']} × {row['steps']} | {verdict}{p} | {row['worst']}: {row['difference']:+.2%} "
                     f"({row['z']:+.1f} se) | {row['precision']:.2%} | {row['numpy_ms']:.2f} → {row['fast_ms']:.2f} | {left} |")
    return "\n".join(lines) + "\n"


def main(arguments=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("group", nargs="*", help="gallery, rules, or the start of names")
    parser.add_argument("-k", action="append", default=[], help="only names that contain this (repeat for more words)")
    parser.add_argument("--runs", type=int, default=60)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--alpha", type=float, default=0.01)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--backend", choices=("fast", "gpu"), default="fast", help="what is compared with NumPy")
    parser.add_argument("--output", help="JSON file with all comparisons")
    parser.add_argument("--report", help="Markdown file")
    options = parser.parse_args(arguments)
    names = [name for name in cases() if (not options.group or any(name.startswith(group) for group in options.group))
             and all(word in name for word in options.k)]
    limit, results = options.alpha / max(len(names), 1), []
    with ProcessPoolExecutor(options.workers) as pool:
        jobs = [check(pool, name, options.runs, options.steps, options.seed, other=options.backend) for name in names]
        for job in jobs:
            row = result(job)
            row["failed"] = row["p"] < limit
            if row["failed"] and "error" not in row:  # again, with other seeds: rare events make p-values too small now and then
                again = result(check(pool, row["name"], 4 * options.runs, options.steps, options.seed + 10 ** 6, options.workers, options.backend))
                again["failed"] = again["p"] < limit
                row = again
            results.append(row)
            print(f"{'DIFFERS' if row['failed'] else 'agrees ':8} {row['name']:70} p = {row['p']:.2g}  {row['worst']} "
                  f"{row['z']:+.1f} se  {row['numpy_ms']:.2f} -> {row['fast_ms']:.2f} ms  "
                  f"{'NumPy: ' + str(row['left_to_numpy']) if row['left_to_numpy'] else ''}", flush=True)
    print(together(results))
    if options.output:
        with open(options.output, "w", encoding="utf-8") as file:
            json.dump(results, file, indent=1)
    if options.report:
        with open(options.report, "w", encoding="utf-8") as file:
            file.write(report(results, options.alpha))
    return int(any(row["failed"] for row in results))


if __name__ == "__main__":
    sys.exit(main())
