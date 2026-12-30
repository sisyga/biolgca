"""The graphics card (``backend="gpu"``): single draws against their exact distributions, and whole models.

Runs on any WebGPU adapter, also one in software (Mesa's llvmpipe); skipped without one.
"""

import math
from dataclasses import replace

import numpy as np
import pytest
from scipy import stats

pytest.importorskip("wgpu")
pytest.importorskip("lgca_core")

import fast_fields_test as own  # noqa: E402

from lgca.fields import PDESpec  # noqa: E402
from lgca.gpu.card import card  # noqa: E402
from lgca.gpu.core import GpuCore  # noqa: E402
from lgca.gpu.translate import UnsupportedError  # noqa: E402
from lgca.model import build_model  # noqa: E402

try:
    card()
except UnsupportedError as error:
    pytest.skip(str(error), allow_module_level=True)

NODES = 2 ** 17


def draws(operation, given, outs=1, seed=1):
    """``outs`` arrays: what an operation of the recorded programs gives on every node for constant arguments."""
    core = GpuCore(NODES, 1, False)
    core.set_moves([(0, 0, 0, 0, NODES)])
    places = [core.add_global(NODES) for _ in range(outs)]
    constants = [float(value) for value in given]
    first = len(constants)
    code = [operation, outs, len(given), *range(first, first + outs), *range(len(given))]
    for k, place in enumerate(places):
        code += [2, 0, 2, place, first + k]
    program = core.add_program([([], np.array(code, dtype=np.int32), None)], constants, first + outs, [], [])
    assert core.run_program(program, seed, 1, 1, False) == (1, -1)
    return np.array([core.global_values(place) for place in places])


def fits(values, probabilities, alpha=1e-5):
    """A chi-square test of whole numbers from 0 on; rare values are taken together."""
    probabilities = np.append(probabilities, max(0.0, 1 - np.sum(probabilities)))
    found = np.bincount(values.astype(int), minlength=len(probabilities))
    assert len(found) == len(probabilities)
    assert found[probabilities == 0].sum() == 0
    expected = probabilities * len(values)
    order = np.argsort(expected)
    rare = order[np.cumsum(expected[order]) < 20]
    own = np.ones(len(expected), dtype=bool)
    own[rare] = False
    found, expected = np.append(found[own], found[rare].sum()), np.append(expected[own], expected[rare].sum())
    keep = expected > 0
    assert keep.sum() > 1
    chi2 = ((found - expected)[keep] ** 2 / np.maximum(expected[keep], 1)).sum()
    assert stats.chi2.sf(chi2, keep.sum() - 1) > alpha


@pytest.mark.parametrize("n, p", [(1, 0.3), (7, 0.5), (12, 0.97), (13, 0.02), (40, 0.1), (40, 0.5), (60, 0.9), (1000, 0.013),
                                  (1000, 0.4), (30000, 0.7)])
def test_binomial_numbers(n, p):
    fits(draws(82, [n, p])[0], stats.binom.pmf(np.arange(n + 1), n, p))


@pytest.mark.parametrize("mean", [0.01, 1.0, 9.5, 10.5, 30.0, 400.0])
def test_poisson_numbers(mean):
    fits(draws(83, [mean])[0], stats.poisson.pmf(np.arange(int(mean + 12 * math.sqrt(mean) + 12)), mean))


@pytest.mark.parametrize("good, bad, number", [(3, 4, 2), (10, 5, 12), (30, 50, 40)])
def test_hypergeometric_numbers(good, bad, number):
    fits(draws(90, [good, bad, number])[0], stats.hypergeom.pmf(np.arange(good + 1), good + bad, good, number))


@pytest.mark.parametrize("operation, given, law", [
    (80, [], stats.uniform()), (81, [], stats.norm()), (94, [], stats.expon()), (95, [0.4], stats.gamma(0.4)),
    (95, [1.0], stats.gamma(1)), (95, [7.5], stats.gamma(7.5))])
def test_real_numbers(operation, given, law):
    assert stats.kstest(draws(operation, given)[0], law.cdf).pvalue > 1e-5


def test_categories():
    scores = np.array([0.0, 1.5, -40.0, -math.inf, 1.0])
    fits(draws(93, [1.0, *scores])[0], np.exp(scores) / np.exp(scores).sum())


@pytest.mark.parametrize("n", [0, 1, 5, 9, 60])
def test_cells_spread_over_channels(n):
    weights = np.array([0.1, 0.0, 0.45, 0.25, 0.2])
    own = draws(87, [n, *weights], 5)
    assert (own.sum(0) == n).all() and not own[1].any()
    if n:
        for k in (0, 2, 3, 4):
            fits(own[k], stats.binom.pmf(np.arange(n + 1), n, weights[k]))
        fits(own[0] + own[4], stats.binom.pmf(np.arange(n + 1), n, 0.3))
        with np.errstate(divide="ignore"):
            scores = np.log(weights) + 3
        soft = draws(89, [n, *scores], 5)
        assert (soft.sum(0) == n).all()
        fits(soft[2], stats.binom.pmf(np.arange(n + 1), n, 0.45))


def configurations(size, n, scores):
    """The probability of every set of ``n`` occupied channels, by the number whose bits they are."""
    sets = np.arange(2 ** size)
    occupied = sets[:, None] >> np.arange(size) & 1
    energy = np.where(occupied, scores, 0).sum(1)
    weights = np.where(occupied.sum(1) == n, np.exp(energy - energy[occupied.sum(1) == n].max()), 0)
    return weights / weights.sum()


@pytest.mark.parametrize("size, n, spread", [(4, 2, 1.0), (7, 1, 2.0), (7, 3, 1.0), (7, 5, 3.0), (7, 6, 1.0), (8, 4, 50.0), (10, 5, 0.3)])
def test_configurations_with_scores(size, n, spread):
    scores = np.random.default_rng(size).normal(0, spread, size)
    own = draws(88, [n, *scores], size)
    fits((own * 2.0 ** np.arange(size)[:, None]).sum(0), configurations(size, n, scores))


@pytest.mark.parametrize("n", [0, 1, 3, 5, 6, 7])
def test_configurations_alike(n):
    size, own = 7, draws(84, [n], 7)
    found = (own * 2.0 ** np.arange(size)[:, None]).sum(0)
    if n in (0, size):
        assert (found == (2 ** size - 1 if n else 0)).all()
    else:
        fits(found, configurations(size, n, np.zeros(size)))


def test_other_seeds_and_steps_give_other_numbers():
    one, two = draws(80, [], seed=1)[0], draws(80, [], seed=2)[0]
    assert (one == draws(80, [], seed=1)[0]).all()
    for related in (np.corrcoef(one, two)[0, 1], *(np.corrcoef(one[:-lag], one[lag:])[0, 1] for lag in (1, 2, 64, 512))):
        assert abs(related) < 5 / math.sqrt(NODES)


@pytest.mark.parametrize("boundary", ["periodic", "no flux", "fixed", "mixed"])
@pytest.mark.parametrize("geometry", ["lin", "square", "hex", "cubic", "moore"])
def test_the_card_solves_the_same_equations(geometry, boundary):
    """Every term and solver against the NumPy backend with a factorized matrix and a tight tolerance."""
    cells, sides = own.BOUNDARIES[boundary]
    if boundary == "mixed" and geometry in ("hex", "moore"):
        sides = {"value": 0.2}
    for number, (name, terms) in enumerate(own.TERMS.items()):
        for solver, options in (("implicit", {"substeps": 1 + number % 2}), ("steady", {})):
            if "reactions" in terms or solver == "steady" and "decay" not in terms:
                continue  # left to the compiled core, see the tests below
            equation = {"field": "u", "diffusion": (0.4, 20.0)[number % 2], "solver": solver, "boundary": sides, **terms}
            slow, fast = (own._model([PDESpec(**equation, solver_options={**options, **more})], backend, geometry, boundary=cells,
                                     propagation=False, volume_exclusion=number % 3 > 0)
                          for backend, more in (("numpy", own.EXACT), ("gpu", {})))
            slow.advance(3)
            fast.advance(3)
            assert fast.backend.refusal is None and not fast.backend.lost
            largest = np.abs(own._field(slow)).max()
            np.testing.assert_allclose(own._field(fast), own._field(slow), rtol=0, atol=1e-5 * largest, err_msg=f"{name}, {solver}")


@pytest.mark.parametrize("flow, D", [((0.2, -0.1), 0.5), ("flow", 4.0)])
def test_fields_that_a_flow_carries(flow, D):
    fields = {"u": np.random.default_rng(5).random((14, 11)), "w": 1.0, "flow": np.random.default_rng(6).normal(0, 0.3, size=(14, 11, 2))}
    slow, fast = (own._model([PDESpec("u", diffusion=D, advection=flow, **own.TERMS["saturating"])], backend, fields=fields, propagation=False)
                  for backend in ("numpy", "gpu"))
    slow.advance(3)
    fast.advance(3)
    assert fast.backend.refusal is None and not fast.backend.lost
    np.testing.assert_allclose(own._field(fast), own._field(slow), rtol=0, atol=1e-5 * own._field(slow).max())


@pytest.mark.parametrize("backend", ["numpy", "fast"])
def test_fields_and_rules_in_one_step_and_other_backends_after_it(backend):
    """Rules before and after two coupled equations; Python changes a field; the backend changes."""
    operators = [own.follow_the_cells(), PDESpec("u", diffusion=1.0, decay=0.1, production="w"),
                 PDESpec("v", diffusion=5.0, decay=0.2, production="u"), own.leave()]
    slow, fast = (own._model(operators, name, propagation=False) for name in ("numpy", "gpu"))
    for model in (slow, fast):
        model.advance(4)
        model.lgca.u = model.lgca.u * 1.5
        model.advance(3)
    assert fast.backend.refusal is None and len(fast.backend.plan) > 1
    fast.use_backend(backend)
    for model in (slow, fast):
        model.advance(2)
    assert (slow.lgca.nodes == fast.lgca.nodes).all()
    for name in "uvw":
        np.testing.assert_allclose(own._field(fast, name), own._field(slow, name), rtol=2e-5)


@pytest.mark.parametrize("terms, reason", [
    ({"decay": 0.1, "reactions": [{"name": "_logistic"}]}, "reaction"),
    ({"solver": "steady", "boundary": {"value": 1.0}, "cells": [{"uptake": 0.1}]}, "only the cells or the edges remove"),
    ({"solver": "explicit", "decay": 0.1}, "explicit")])
def test_a_model_that_the_card_cannot_run_goes_on_in_the_core(terms, reason):
    model = own._model([PDESpec("u", diffusion=1.0, **terms)], "gpu")
    model.advance(2)
    assert reason in model.backend.refusal
    assert model.metadata["provenance"]["backend"]["name"] == "gpu"
    assert type(model.backend.core).__name__ == "Core"


# ------------------------------------------------------------------------------------- what Studio takes from the card

EXAMPLES = ["start:flocking", "start:slime_mould", "start:cell_sorting", "start:spirals", "start:tumour_3d"]


def example(name):
    from lgca.studio import documents, gallery

    assets = documents.AssetStore()
    return gallery.document(name, assets), assets


@pytest.mark.parametrize("name", EXAMPLES)
def test_sums_and_pictures_of_the_card_are_those_of_the_state(name):
    """All steps of a batch, measured on the card, and the packed picture after it."""
    from lgca.studio.documents import spec_from_document
    from lgca.studio.frames import Look

    spec, _ = spec_from_document(*example(name))
    batch, single = (build_model(spec, backend="gpu") for _ in range(2))
    batch.backend.watch()
    batch.backend.prepare(batch)
    batch._in_core(7, False)
    fields = list(spec.state.fields)
    pieces, (cells, whole, values) = batch.backend.sums(), batch.backend.picture(fields)
    channels = np.concatenate([piece[1] for piece in pieces])
    occupied = np.concatenate([piece[2] for piece in pieces])
    assert len(channels) == 7
    for step in range(7):
        single.step()
        look = Look(single.lgca)
        counts = look.counts.reshape(-1, *look.counts.shape[-2:])
        np.testing.assert_array_equal(channels[step], counts.sum(axis=0))
        assert occupied[step] == counts.any(axis=(1, 2)).sum()
    if whole:
        cells = (cells.ravel()[:, None].astype(np.uint32) >> np.arange(counts[0].size, dtype=np.uint32)) & 1
    np.testing.assert_array_equal(cells.reshape(counts.shape), counts)
    for field in values:
        np.testing.assert_array_equal(values[field], look.field(field).astype(np.float32))


@pytest.mark.parametrize("name", ["start:flocking", "start:cell_sorting"])
def test_studio_on_the_card(name):
    """Playing in batches, other settings on the way, back to a state, and other engines: the same run as step by step."""
    from studio_test import Browser

    document, assets = example(name)
    document["studio"] = {**document.get("studio", {}), "backend": "gpu"}
    pages = []
    try:
        for sizes in ((30, 1, 9), (1,) * 40):
            page = Browser()
            pages.append(page)
            page.session.assets = assets
            info = page.ask("sync", document=document, restart=True)["info"]
            assert info["backend"]["gpu"] == {"wanted": True, "runs": True, "missing": None, "reason": None}
            for n in sizes:
                page.ask("step", n=n)
        batches, single = pages
        assert batches.series() == single.series() == list(range(41))
        for key, values in single.session.history.values.items():
            np.testing.assert_allclose(batches.session.history.values[key], values, rtol=1e-6, equal_nan=True)
        frame = batches.frames[-1]
        species, channels = frame["channels"]
        bits = frame["data"]["bits"].astype(np.uint32)
        counts = bits[..., None] >> np.arange(species * channels, dtype=np.uint32) & 1
        np.testing.assert_array_equal(counts.reshape(*bits.shape, species, channels), batches.session._look().counts)

        kept = batches.ask("snapshot")["snapshot"]
        batches.ask("step", n=5)
        after = batches.session._look().counts.copy()
        batches.ask("restore", snapshot=kept)
        batches.ask("step", n=5)
        np.testing.assert_array_equal(batches.session._look().counts, after)
        for engine in ("fast", "numpy", "gpu"):
            document["studio"]["backend"] = engine
            batches.ask("sync", document=document)
            batches.ask("step", n=2)
            assert batches.session._backend() == engine
        assert batches.session.step_number == 51 and batches.session._look().counts.sum() == after.sum()
    finally:
        for page in pages:
            page.session.close()


def test_studio_says_why_a_model_does_not_run_on_the_card():
    from studio_test import Browser, make_spec

    spec = make_spec("ib")
    page = Browser(replace(spec, space=replace(spec.space, dims=(40, 40))))
    try:
        page.document["studio"] = {**page.document.get("studio", {}), "backend": "gpu"}
        page.ask("sync", document=page.document)
        page.ask("step", n=2)
        gpu = page.ask("sync", document=page.document)["info"]["backend"]["gpu"]
        assert gpu["wanted"] and not gpu["runs"] and gpu["reason"]
        assert "counts" in page.frames[-1]["data"]
    finally:
        page.session.close()
