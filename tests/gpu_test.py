"""The graphics card (``backend="gpu"``): single draws against their exact distributions, and whole models.

Runs on any WebGPU adapter, also one in software (Mesa's llvmpipe); skipped without one.
"""

import itertools
import math
import re
import time
import warnings
from dataclasses import replace

import numpy as np
import pytest
from scipy import stats

pytest.importorskip("wgpu")
pytest.importorskip("lgca_core")

import fast_fields_test as own  # noqa: E402

from lgca.fields import PDESpec, reaction  # noqa: E402
from lgca.gpu import card as card_module  # noqa: E402
from lgca.gpu import engine  # noqa: E402
from lgca.gpu.card import CardLostError, card  # noqa: E402
from lgca.gpu.core import GpuCore  # noqa: E402
from lgca.gpu.translate import UnsupportedError  # noqa: E402
from lgca.lattice_state import LatticeState  # noqa: E402
from lgca.model import AnalysisSpec, build_model  # noqa: E402
from lgca.simulation import DensityRecorder

try:
    card()
except UnsupportedError as error:
    pytest.skip(str(error), allow_module_level=True)

NODES = 2 ** 17


def draws(operation, given, outs=1, seed=1):
    """``outs`` arrays: what an operation of the recorded programs gives on every node for constant arguments."""
    first = len(given)
    return results([(operation, range(first, first + outs), range(first))], given, range(first, first + outs), seed)


def results(operations, constants, wanted, seed=1):
    """The registers ``wanted`` after ``operations``, each (number, registers for the results, registers it reads)."""
    core = GpuCore(NODES, 1, False)
    core.set_moves(np.zeros((1, 1, 1), dtype=np.int64), np.zeros((1, 1, 1), dtype=np.int64), np.zeros(NODES, dtype=np.int64))
    places, code = [core.add_global(NODES) for _ in wanted], []
    for operation, out, given in operations:
        code += [operation, len(out), len(given), *out, *given]
    for place, register in zip(places, wanted):
        code += [2, 0, 2, place, register]
    registers = 1 + max([len(constants), *(k for _, out, _ in operations for k in out)])
    program = core.add_program([([], np.array(code, dtype=np.int32), None)], [float(value) for value in constants], registers, [], [])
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


def test_many_draws_of_a_kind_that_need_each_other():
    """They go in loops: here two rounds of them, with arguments that all of them have and others that differ."""
    numbers, constants = [3, 20, 45, 0, 200], [0.4, 0.7, 1.0, 0.0, 2.0]
    many, first = len(numbers), len(constants)
    drawn, kept, real, spread = (range(first + many * k, first + many * (k + 1)) for k in range(1, 5))
    operations = [(82, [own], [first + k, 0]) for k, own in enumerate(drawn)]  # binomial
    operations += [(82, [own], [before, 1]) for own, before in zip(kept, drawn)]
    operations += [(95, [own], [4, 2 if k % 2 else 3]) for k, own in enumerate(real)]  # gamma, only where the last one is not 0
    end = spread[-1] + 1
    operations += [(87, [end + 2 * k, end + 2 * k + 1], [before, 0, 1]) for k, before in enumerate(kept)]  # multinomial
    left = results(operations, constants + numbers, [*drawn, *kept, *real, *range(end, end + 2 * many)])
    drawn, kept, real, spread = left[:many], left[many:2 * many], left[2 * many:3 * many], left[3 * many:]
    for k, n in enumerate(numbers):
        assert (kept[k] <= drawn[k]).all() and (spread[2 * k] + spread[2 * k + 1] == kept[k]).all()
        if n:
            for own, p in ((drawn[k], 0.4), (kept[k], 0.28), (spread[2 * k], 0.28 * 4 / 11)):
                fits(own, stats.binom.pmf(np.arange(n + 1), n, p))
        assert stats.kstest(real[k], stats.gamma(2).cdf).pvalue > 1e-5 if k % 2 else not real[k].any()
    for a, b in ((drawn[1], drawn[2]), (drawn[2], drawn[4]), (real[1], real[3]), (spread[2], spread[4])):
        assert abs(np.corrcoef(a, b)[0, 1]) < 5 / math.sqrt(NODES)


def test_shaders_stay_short_where_a_rule_draws_for_every_channel(monkeypatch):
    """The compilers of the graphics cards copy a function to every place that calls it: with 83 of them, the card needed
    minutes for the first step of this model, in which nothing happened."""
    from lgca.examples.tumour_spheroid import build_spec

    texts, pipelines = [], card().pipelines
    monkeypatch.setattr(card(), "pipelines", lambda codes, *limit: texts.extend(codes) or pipelines(codes, *limit))
    spec = build_spec("moore", (14, 14, 14), radius=45.0)
    stir, *others = spec.dynamics.operators
    model = build_model(replace(spec, dynamics=replace(spec.dynamics, operators=others)), backend="gpu")
    model.advance(2)
    assert model.backend.on_card
    bodies = [text.partition("fn main(")[2] for text in texts]
    assert any("multinomial27(" in body for body in bodies)
    assert max(len(re.findall(r"(?:binomial|multinomial\d+|poisson|gamma|choose|boltzmann\d+)\(", body)) for body in bodies) < 15


def test_no_shader_is_made_for_a_rule_that_needs_numpy_in_the_end(monkeypatch):
    """The first rule of this model asks whether there are cells; only without any could the card run it."""
    from lgca.examples.tumour_spheroid import build_spec

    def pipelines(*_):
        raise AssertionError("a shader is translated")

    monkeypatch.setattr(card(), "pipelines", pipelines)
    model = build_model(build_spec("hex", (30, 30)), backend="gpu")
    model.advance(2)
    assert model._step == 2 and not model.backend.on_card and "reads from the state" in model.backend.refusal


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
            if solver == "steady" and "reactions" in terms:
                continue  # several solutions, see the tests below
            equation = {"field": "u", "diffusion": (0.4, 20.0)[number % 2], "solver": solver, "boundary": sides, **terms}
            slow, fast = (own._model([PDESpec(**equation, solver_options={**options, **more})], backend, geometry, boundary=cells,
                                     propagation=False, volume_exclusion=number % 3 > 0)
                          for backend, more in (("numpy", own.EXACT), ("gpu", {})))
            slow.advance(3)
            fast.advance(3)
            assert fast.backend.refusal is None and not fast.backend.lost
            largest = np.abs(own._field(slow)).max()
            np.testing.assert_allclose(own._field(fast), own._field(slow), rtol=0, atol=1e-5 * largest, err_msg=f"{name}, {solver}")


@reaction
def _eaten(state, c, v=0.5, k=0.3):
    return 0.0, v * state.density / (k + c)


@reaction
def _blood(state, c, rate=1e6):
    vessels = rate * (state.field("w") > 0)
    return vessels, vessels


@pytest.mark.parametrize("dims, share", [((600,), 0.08), ((40, 36), 0.01), ((12, 10, 11), 0.02)])
def test_steady_fields_that_only_cells_or_a_few_nodes_remove(dims, share):
    """How many iterations are enough depends on what is far from everything, and the card has to find out."""
    rng = np.random.default_rng(8)
    vessels = (rng.random(dims) < share).astype(float)
    vessels.flat[:2] = 1, 0
    fields = {"u": 1.0, "w": vessels}
    for terms in ({"cells": [{"uptake": 0.02, "saturation": 0.04}]}, {"production": 1e-4}, {"decay": 1e-7, "reactions": [{"name": "_eaten"}]}):
        terms = {**terms, "reactions": [{"name": "_blood"}, *terms.get("reactions", ())]}
        slow, fast = (own._model([PDESpec("u", diffusion=0.8, solver="steady", solver_options=options, **terms)], backend,
                                 {1: "lin", 2: "hex", 3: "cubic"}[len(dims)], dims, fields=fields, density=0.1)
                      for backend, options in (("numpy", own.EXACT), ("gpu", {})))
        for _ in range(3):
            slow.lgca.w = slow.lgca.w * (rng.random(slow.lgca.w.shape) < 0.7)  # fewer than before
            fast.lgca.nodes, fast.lgca.w = slow.lgca.nodes.copy(), slow.lgca.w.copy()
            slow.advance(1)
            fast.advance(1)
            assert fast.backend.refusal is None and not fast.backend.lost
            np.testing.assert_allclose(own._field(fast), own._field(slow), rtol=0, atol=1e-6 * own._field(slow).max())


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
    ({"solver": "steady", "decay": 0.1, "reactions": [{"name": "_switch"}]}, "several solutions"),
    ({"solver": "explicit", "decay": 0.1}, "explicit")])
def test_a_model_that_the_card_cannot_run_goes_on_in_the_core(terms, reason):
    slow, model = (own._model([PDESpec("u", diffusion=1.0, **terms, solver_options=options)], backend, propagation=False)
                   for backend, options in (("numpy", own.EXACT if terms.get("solver") != "explicit" else {}), ("gpu", {})))
    for each in (slow, model):
        each.advance(8)
    np.testing.assert_allclose(own._field(model), own._field(slow), rtol=1e-4)
    assert reason in model.backend.refusal
    assert model.metadata["provenance"]["backend"]["name"] == "gpu"
    assert type(model.backend.core).__name__ == "Core"


def test_a_step_with_several_solutions_is_left_to_numpy():
    """Growth so fast that 0 and the capacity both solve the equation of the first step."""
    slow, fast = (own._model([PDESpec("u", diffusion=1.0, reactions=[{"name": "_logistic", "r": 4.0}], solver_options=options)],
                             backend, propagation=False, fields={"u": 1e-3, "w": 0.0}) for backend, options in (("numpy", own.EXACT), ("gpu", {})))
    for model in (slow, fast):
        model.advance(8)
    np.testing.assert_allclose(own._field(fast), own._field(slow), rtol=1e-5)
    assert fast.backend.refusal is None and fast.backend.lost == [1]


# ------------------------------------------------------------------------------------- what Studio takes from the card

EXAMPLES = ["start:flocking", "start:slime_mould", "start:cell_sorting", "start:spirals", "start:tumour_3d", "start:evolution",
            "zoo:clonal_go_or_grow"]


def example(name):
    from lgca.studio import documents, gallery

    assets = documents.AssetStore()
    return gallery.document(name, assets), assets


@pytest.mark.parametrize("name", EXAMPLES)
def test_sums_and_pictures_of_the_card_are_those_of_the_state(name):
    """All steps of a batch, measured on the card, and the packed picture after it."""
    from lgca.studio.documents import spec_from_document
    from lgca.studio.frames import Look, measure

    spec, _ = spec_from_document(*example(name))
    batch, single = (build_model(spec, backend="gpu") for _ in range(2))
    batch.backend.watch()
    batch.backend.prepare(batch)
    batch._in_core(7, False)
    fields = list(spec.state.fields)
    traits = [trait for trait in batch.backend._traits() if trait != "family"]
    pieces, (cells, whole, values, means) = batch.backend.sums(), batch.backend.picture(fields, traits)
    channels = np.concatenate([piece[1] for piece in pieces])
    occupied = np.concatenate([piece[2] for piece in pieces])
    assert len(channels) == 7
    for step in range(7):
        single.step()
        look = Look(single.lgca)
        counts = look.counts.reshape(-1, *look.counts.shape[-2:])
        np.testing.assert_array_equal(channels[step], counts.sum(axis=0))
        assert occupied[step] == counts.any(axis=(1, 2)).sum()
    if spec.state.identity_based:
        found = measure(single.lgca, (), look)
        for trait, (mean, spread) in pieces[-1][4].items():
            if trait == "family":
                assert mean[-1] == found["families"]
            else:
                np.testing.assert_allclose((mean[-1], spread[-1]), (found[f"trait:{trait}"], found[f"trait_sd:{trait}"]), rtol=1e-5, atol=1e-9)
        for trait in traits:
            np.testing.assert_allclose(means[trait], look.mean_trait(trait), rtol=1e-5, atol=1e-6)
            np.testing.assert_allclose(np.sort(batch.backend.trait(trait)), np.sort(look.trait(trait)), rtol=1e-6)
    if whole:
        cells = (cells.ravel()[:, None].astype(np.uint32) >> np.arange(counts[0].size, dtype=np.uint32)) & 1
    np.testing.assert_array_equal(cells.reshape(counts.shape), counts)
    for field in values:
        np.testing.assert_array_equal(values[field], look.field(field).astype(np.float32))


@pytest.mark.parametrize("name", ["start:flocking", "start:cell_sorting", "start:evolution", "zoo:clonal_go_or_grow"])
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
            assert info["backend"]["gpu"] == {"wanted": True, "runs": True, "missing": None, "reason": None, "against": None}
            for n in sizes:
                page.ask("step", n=n)
        batches, single = pages
        assert batches.series() == single.series() == list(range(41))
        for key, values in single.session.history.values.items():
            np.testing.assert_allclose(batches.session.history.values[key], values, rtol=1e-6, equal_nan=True)
        frame = batches.frames[-1]
        species, channels = frame["channels"]
        now = batches.session._look().counts
        if (counts := frame["data"].get("counts")) is None:
            bits = frame["data"]["bits"].astype(np.uint32)
            counts = bits[..., None] >> np.arange(species * channels, dtype=np.uint32) & 1
        np.testing.assert_array_equal(counts.reshape(now.shape), now)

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
        assert batches.session.step_number == 51
        if not document["model"]["state"].get("identity_based"):  # nobody is born
            assert batches.session._look().counts.sum() == after.sum()
    finally:
        for page in pages:
            page.session.close()


def test_no_step_is_missing_in_studio_where_the_core_takes_over():
    from studio_test import Browser

    document, assets = example("example:tumour_spheroid")  # NumPy stirs its medium
    document["studio"] = {**document.get("studio", {}), "backend": "gpu"}
    page = Browser()
    try:
        page.session.assets = assets
        page.ask("sync", document=document)
        page.ask("step", n=6)
        assert page.session._backend() == "fast"
        assert list(page.session.history.steps) == page.series() == list(range(7))
    finally:
        page.session.close()


def test_studio_does_not_wait_long_for_the_driver(monkeypatch):
    from studio_test import Browser, make_spec

    monkeypatch.setattr(engine, "_PATIENCE", 0.2)
    monkeypatch.setattr(card(), "known", {})
    create = card().device.create_shader_module

    class Slow:
        def __getattr__(self, name):
            return getattr(device, name)

        def create_shader_module(self, code):
            time.sleep(0.15)
            return create(code=code)

    device = card().device
    monkeypatch.setattr(card(), "device", Slow())
    page = Browser(make_spec("nove", "hex"))
    try:
        page.document["studio"] = {**page.document.get("studio", {}), "backend": "gpu"}
        page.ask("sync", document=page.document)
        assert page.ask("step", n=3)["step"] == 3
        gpu = page.ask("sync", document=page.document)["info"]["backend"]["gpu"]
        assert not gpu["runs"] and "to translate the rules" in gpu["reason"]
    finally:
        page.session.close()


def test_studio_says_why_a_model_does_not_run_on_the_card():
    from studio_test import Browser, make_spec

    page = Browser(make_spec("ib", "moore"))
    try:
        page.document["studio"] = {**page.document.get("studio", {}), "backend": "gpu"}
        page.ask("sync", document=page.document)
        page.ask("step", n=2)
        gpu = page.ask("sync", document=page.document)["info"]["backend"]["gpu"]
        assert gpu["wanted"] and not gpu["runs"] and gpu["reason"]
        assert "counts" in page.frames[-1]["data"]
    finally:
        page.session.close()


@pytest.fixture
def breaks(monkeypatch):
    """``breaks(n)``: the card does not answer any more after ``n`` more questions; the next call brings it back."""
    own, left = card(), [math.inf]
    monkeypatch.setattr(card_module, "_CARDS", [own])
    monkeypatch.setattr(card_module, "_MISSING", [])
    read = own.read

    def answer(*place):
        left[0] -= 1
        if left[0] < 0:
            raise CardLostError(RuntimeError("Device lost"))
        return read(*place)

    def breaks(n):
        left[0] = n
        card_module._CARDS[:], card_module._MISSING[:] = [own], []

    monkeypatch.setattr(own, "read", answer)
    return breaks


@pytest.mark.parametrize("name", ["start:slime_mould", "start:evolution"])
def test_the_compiled_core_goes_on_where_the_card_breaks_off(name, breaks):
    """During the steps, and also while the last state comes back from the card, piece by piece."""
    from lgca.studio.documents import spec_from_document

    spec = spec_from_document(*example(name))[0]
    for answers in range(24):
        breaks(math.inf)
        model = build_model(spec, backend="gpu")
        model.advance(7)
        cells = LatticeState(model.lgca).counts.sum()
        breaks(answers)
        with warnings.catch_warnings(record=True) as said:
            warnings.simplefilter("always")
            for _ in range(5):  # in one go, a fast card is done before it breaks off
                model.step(export=False)
            model.advance(20)
        if model.backend.on_card:
            assert answers > 5
            break
        assert model._step == 32 and "stopped working" in model.backend.refusal
        assert any("goes on from step 7" in str(own.message) for own in said)
        assert "stopped working" in card_module.reason_not_to()
        state = LatticeState(model.lgca)
        assert name == "start:evolution" or state.counts.sum() == cells
        if name == "start:evolution":
            assert len(state.cells.label) == state.counts.sum() and state.cells.label.max() <= model.lgca.maxlabel
        model.advance(3)
    else:
        raise AssertionError("the card never got to the end")


def test_a_record_is_complete_where_the_card_breaks_off(breaks):
    from lgca.studio.documents import spec_from_document

    spec = spec_from_document(*example("start:slime_mould"))[0]
    spec = replace(spec, time=replace(spec.time, steps=6), analysis=AnalysisSpec(observers=[DensityRecorder()]))
    for answers in range(9):
        breaks(math.inf)
        model = build_model(spec, backend="gpu")
        cells = LatticeState(model.lgca).counts.sum()
        breaks(answers)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            lgca = model.run(showprogress=False).lgca
        assert (lgca.dens_t.reshape(7, -1).sum(axis=1) == cells).all()


@pytest.mark.parametrize("keeps", [True, False])
@pytest.mark.parametrize("asks", ["step", "picture", "restart", "slider"])
def test_studio_goes_on_where_the_card_breaks_off(keeps, asks, breaks):
    from studio_test import Browser

    document, assets = example("start:evolution")
    document["studio"] = {**document.get("studio", {}), "backend": "gpu"}
    page = Browser()
    try:
        page.session.assets = assets
        page.ask("sync", document=document, restart=True)
        page.ask("step", n=10)
        if keeps:
            page.ask("snapshot")
        page.ask("step", n=10)
        breaks(0)
        known = 10 if keeps else 0
        if asks == "step":
            assert page.ask("step", n=5)["step"] == known
        elif asks == "picture":
            page.session._show()
        elif asks == "slider":
            page.session._export()
        else:
            page.ask("sync", document=document, restart=True)
            assert page.ask("step", n=5)["step"] == (known := 0)
        assert page.session.step_number == known and page.session.history.steps[-1] == known
        assert any("stopped working" in one.get("message", "") for one in page.messages)
        assert page.ask("step", n=5)["step"] == known + 5
        assert page.session._backend() == "fast" and page.frames[-1]["step"] == known + 5
    finally:
        page.session.close()


def test_a_model_without_a_card_runs_in_the_core(monkeypatch):
    monkeypatch.setattr(card_module, "_MISSING", ["no graphics card answers"])
    model = build_model(many("classical", (20, 20)), backend="gpu")
    model.advance(3)
    assert model._step == 3 and model.backend.details() == {"refusal": "no graphics card answers"}


def test_a_card_without_room_leaves_the_model_to_the_core(monkeypatch):
    create = card().device.create_buffer
    monkeypatch.setattr(card_module, "_LARGE", 2 ** 10)

    class Full:
        def __getattr__(self, name):
            return getattr(device, name)

        def create_buffer(self, size, usage):
            if size > 2 ** 16:
                raise RuntimeError("Not enough memory left")
            return create(size=size, usage=usage)

    device = card().device
    monkeypatch.setattr(card(), "device", Full())
    model = build_model(many("classical", (100, 100)), backend="gpu")
    model.advance(3)
    assert "more than it has free" in model.backend.refusal and model._step == 3


def test_studio_takes_a_real_card_without_being_asked(monkeypatch):
    from lgca.studio.session import _wanted

    for emulated, automatic in ((True, "fast"), (False, "gpu")):
        monkeypatch.setattr(card(), "emulated", emulated)
        assert ("emulated" in (card_module.reason_not_to() or "")) == emulated
        assert [_wanted({"studio": {"backend": name}}) for name in (None, "gpu", "fast", "numpy")] == [automatic, "gpu", "fast", "numpy"]


# ------------------------------------------------------------------------------------- individual cells

def test_states_that_studio_keeps_change_nothing():
    """Neither the run nor the number of labels, which would fill the memory with the traits of dead cells."""
    from studio_test import Browser

    document, assets = example("zoo:clonal_go_or_grow")
    document["studio"] = {**document.get("studio", {}), "backend": "gpu"}
    pages = [Browser(), Browser()]
    try:
        for page, keeps in zip(pages, (True, False)):
            page.session.assets = assets
            page.ask("sync", document=document, restart=True)
            for _ in range(8):
                page.ask("step", n=10)
                if keeps:
                    kept = page.ask("snapshot")["snapshot"]
                    page.session._show()
        first, second = (page.session for page in pages)
        assert int(first.model.lgca.maxlabel) < 200  # those of the start
        states = [LatticeState(first.snapshots[kept]["copy"].lgca)]
        for own in (first, second):
            own._export()
            states.append(LatticeState(own.model.lgca))
        kept, one, other = states
        for state in (kept, one):
            np.testing.assert_array_equal(state.cells.index, other.cells.index)
            for name in ("r_b", "kappa", "family"):
                np.testing.assert_array_equal(state.cells[name], other.cells[name])
        assert first.model.lgca.maxlabel == len(np.unique(one.cells.label)) + sum(
            label not in one.cells.label for label in range(int(second.history.values["cells"][0]))) - 1
    finally:
        for page in pages:
            page.session.close()


def cells_of(spec, steps, seed=1, **options):
    """A model after some steps on the card, and its core."""
    model = build_model(replace(spec, time=replace(spec.time, seed=seed)), backend="gpu", **options)
    model.advance(steps)
    assert model.backend.refusal is None
    return model, getattr(model.backend, "core", None)


def many(family, dims=(40, 40), operators=None, **state):
    from studio_test import make_spec

    spec = make_spec(family, "hex", operators=operators, **state)
    return replace(spec, space=replace(spec.space, dims=dims))


MUTATION = {"r_b": {"distribution": "normal", "scale": 0.02, "bounds": [0, 1]}}
EVOLUTION = [{"name": "birth_death", "parameters": {"birth_rate": "r_b", "death_rate": 0.1, "mutation": MUTATION}}, {"name": "random_walk"}]


@pytest.mark.parametrize("family", ["ib", "nove_ib"])
def test_cells_keep_their_labels_and_traits(family):
    """In walks nothing about a cell changes but its place; numbers come back from the card as they were."""
    spec = many(family, operators=[{"name": "random_walk"}], traits={"r_b": 0.1, "kind": 3})
    model, _ = cells_of(spec, 0)
    traits, count = model.lgca.props, int(model.lgca.maxlabel) + 1
    traits["r_b"][:], traits["kind"][:] = np.arange(count) / 7, np.arange(count)
    state = LatticeState(model.lgca)
    before, places = np.sort(state.cells.label), state.cells.index.copy()
    model.advance(5)
    cells = LatticeState(model.lgca).cells
    np.testing.assert_array_equal(np.sort(cells.label), before)
    np.testing.assert_array_equal(cells["r_b"], cells.label / 7)
    np.testing.assert_array_equal(cells["kind"], cells.label)
    assert cells["kind"].dtype.kind == "i" and not np.array_equal(cells.index, places)
    assert model.backend.core.list.length and int(model.lgca.maxlabel) == count - 1


@pytest.mark.parametrize("family", ["ib", "nove_ib"])
def test_the_list_grows_with_the_cells(family, monkeypatch):
    """The same run whether the list has room from the start or grows again and again."""
    from lgca.gpu import cells

    grow = [{"name": "birth_death", "parameters": {"birth_rate": 0.4, "death_rate": 0.0}}, {"name": "random_walk"}]
    spec, runs, lengths = many(family, operators=grow, density=0.1, capacity=60), [], []
    for fewest in (256, 2 ** 18):
        monkeypatch.setattr(cells, "_FEWEST", fewest)
        model, core = cells_of(spec, 12)
        found = LatticeState(model.lgca).cells
        assert len(np.unique(found.label)) == len(found.label)
        runs.append((found.label, found.index, found.channel))
        lengths.append(core.list.length)
    assert lengths[0] < len(runs[0][0]) * 4 < lengths[1]
    for one, other in zip(*runs):
        np.testing.assert_array_equal(one, other)


@pytest.mark.parametrize("family", ["ib", "nove_ib"])
def test_batches_and_single_steps_give_the_same_cells(family):
    spec = many(family, operators=EVOLUTION, traits={"r_b": 0.3})
    batch, _ = cells_of(spec, 15)
    single, _ = cells_of(spec, 0)
    for _ in range(15):
        single.step()
    one, other = (LatticeState(model.lgca).cells for model in (batch, single))
    np.testing.assert_array_equal(one.index, other.index)
    np.testing.assert_array_equal(one["r_b"], other["r_b"])
    assert len(np.unique(one["r_b"])) > 100 and one["r_b"].min() >= 0


def test_a_large_lattice_loses_no_cell():
    """More nodes than two rounds of 256 add up, and a list that is shorter than the lattice and grows."""
    model, core = cells_of(many("nove_ib", (300, 300), EVOLUTION, traits={"r_b": 0.5}, density=0.5), 12)
    counts, cells = LatticeState(model.lgca).counts, LatticeState(model.lgca).cells
    np.testing.assert_array_equal(np.bincount(cells.index, minlength=300 * 300), counts.reshape(300 * 300, -1).sum(axis=1))
    assert len(np.unique(cells.label)) == len(cells.label) == core.list.read_head()[8] > 100_000


def test_families_and_their_ancestors(monkeypatch):
    """New families have numbers without gaps, and the tree knows from which they descend; also if the card cannot note
    all ancestors of a run at once."""
    from lgca.gpu import cells

    rules = [{"name": "birth_death", "parameters": {
        "birth_rate": "r_b", "death_rate": 0.1, "mutation": {"probability": 0.5, "traits": MUTATION}, "new_family": True}}, {"name": "random_walk"}]
    trees = []
    for room in (2 ** 20, 700):
        monkeypatch.setattr(cells, "_LOG", room)
        model, _ = cells_of(many("nove_ib", operators=rules, traits={"r_b": 0.3}), 10)
        tree, found = model.lgca.family_props, LatticeState(model.lgca).cells["family"]
        assert len(tree["ancestor"]) == model.lgca.maxfamily + 1 > 1500 and found.max() <= model.lgca.maxfamily
        assert all(0 <= parent < family for family, parent in enumerate(tree["ancestor"][2:], 2))
        trees.append((list(tree["ancestor"]), found))
    np.testing.assert_array_equal(trees[0][0], trees[1][0])
    np.testing.assert_array_equal(trees[0][1], trees[1][1])


@pytest.mark.parametrize("spread", [0.0, 1.0, 40.0])
@pytest.mark.parametrize(("size", "count"), [(4, 2), (4, 3), (4, 4), (9, 2)])
def test_cells_with_scores_of_their_own_share_the_channels(size, count, spread):
    """All arrangements of cells on different channels, with ``P ~ exp(sum of the scores)``."""
    nodes = 2 ** 15
    core = GpuCore(nodes, size, True, True)
    core.set_destinations(np.arange(size)[:, None], *np.zeros((2, size, 1), dtype=int), np.zeros(nodes, dtype=int))
    slots = (np.arange(nodes)[:, None] * size + np.arange(count)).ravel()
    core.set_table(slots, np.arange(1, len(slots) + 1), len(slots) + 1, 0)
    scores = spread * np.random.default_rng(1).normal(size=(count, size))
    selected, out, *own = (core.add_global(0) for _ in range(size + 2))
    registers = size * count
    constants = [*scores.ravel(), *range(count), 1.0]
    code = [6, 1, 1, registers + count + 1, 0, 2, 0, 2, selected, registers + count]  # the channel says which cell this is
    for k, place in enumerate(own):
        code += [62, 1, count + 1, registers + count + 2, registers + count + 1, *(c * size + k for c in range(count)), 2, 0, 2, place, registers + count + 2]
    stages = [([], np.array(code, dtype=np.int32), 1), ([(8, 1, [selected, *own], [out], [10.0], 1)], np.zeros(0, dtype=np.int32), 0)]
    program = core.add_program(stages, constants, registers + count + 3, [], [], None, (1, None, out, []))
    assert core.run_program(program, 1, 1, 1, False) == (1, -1)
    where, labels = core.table()
    channels = (where[np.argsort(labels)] % size).reshape(nodes, count)
    ways = list(itertools.permutations(range(size), count))
    weights = np.array([scores[range(count), way].sum() for way in ways])
    weights = np.exp(weights - weights.max())
    number = {way: k for k, way in enumerate(ways)}
    fits(np.array([number[tuple(own)] for own in channels.tolist()]), weights / weights.sum())
