"""What rules may do with arrays gives the same in the compiled core as in NumPy: types, views, indices, order of cells
and nodes (lgca/fast/record.py, state.py, cells.py)."""

import numpy as np
import pytest

from lgca import interaction
from lgca.lattice_state import LatticeState
from lgca.model import ModelSpec, SpaceSpec, StateSpec, TimeSpec, build_model
from lgca.pipeline import InteractionPipelineSpec

pytest.importorskip("lgca_core")

DIMS, MOST = (24, 18), 48
TABLE = np.arange(40.0) ** 2


def models(rule, kind="field", geometry="square", **state):
    """The same model with NumPy and with the core."""
    families = ("ib", "nove_ib") if state.get("identity_based") else ("classical", "nove")
    rule = interaction(kind=kind, families=families, name="check.rule", replace=True)(rule)
    spec = ModelSpec(space=SpaceSpec(geometry=geometry, dims=DIMS, boundary="reflect"),
                     state=StateSpec(**{"density": 1.5, "restchannels": 2, "capacity": 8, **state}),
                     dynamics=InteractionPipelineSpec(operators=[rule()]), time=TimeSpec(steps=5, seed=1))
    return [build_model(spec, backend=backend) for backend in ("numpy", "fast")]


def fields(**more):
    rng = np.random.default_rng(3)
    b = np.round(rng.random(DIMS) * 40) / 10 - 1.5
    return {"b": b, "n": rng.integers(-3, 4, DIMS).astype(float), "out": np.zeros((*DIMS, MOST)), **more}


def store(state, values):
    values = [np.nan_to_num(value * 1.0, nan=-77.0, posinf=88.0, neginf=-88.0) for value in values]
    out = np.zeros((*state.dims, MOST))
    for index, value in enumerate(values):
        out[..., index] = value
    state.set_field("out", out)


def arithmetic(state):
    density, b, n = state.density, state.field("b"), state.field("n").astype(int)
    counts = state.counts[..., 0, :]
    flags, missing = counts > 0, np.where(density > 1, b, np.nan)
    with np.errstate(all="ignore"):
        yield b // 0.1  # 9 for 1.0
        yield b % -0.3
        yield n // density
        yield np.arctan2(b % 1.0 * -1, -1.0)
        yield np.arctan2(-density, -1.0)  # whole numbers have no negative zero
        yield np.arctan2((0.1 * b).astype(int), -1.0)
        yield np.nan_to_num(1 / density, posinf=0.0)
        yield 1 / state.neighbor_sum(n) // 1  # the sum is a float: inf, not 0
    yield np.log2(2.0 ** density) + np.floor(np.log10(10.0 ** density))
    yield flags @ (np.arange(state.K) % 2 == 0)  # of booleans: whether one is true
    yield np.einsum("...i,...i->...", flags, counts > 1) + np.dot(flags, np.ones(state.K, dtype=bool))
    yield np.stack([b, missing, b + 1], axis=-1).argmax(axis=-1)
    yield np.fmax(missing, 0) + np.isnan(missing.max())
    yield np.where(np.isin(density, [1, 3]), np.digitize(b, [-1, 0, 0.5]), np.diff(flags, axis=-1).sum(axis=-1))
    yield np.round(b * 10, -1) + (state.counts.dtype == np.int8) + (b.max() == np.max(b)) * isinstance(b.max(), float)
    yield TABLE[density] + np.array([3.0, 1.0, 2.0, 0.5])[n % 4] + np.take(TABLE, np.clip(n, 0, 3))


def changes_in_place(state):
    density, b = state.density, state.field("b")
    counts, a = state.counts.astype(float), np.zeros(state.dims)
    channel = counts[..., 0, 0]  # a view
    channel += 5
    counts[..., 0, 1:3] *= 2
    np.moveaxis(counts, -1, -2)[..., -1, 0] = b
    yield counts.sum(axis=(-2, -1))
    b.clip(0, 1, out=a)
    a[density > 2] += 1
    a[0, :] = 7.0
    np.divide(b, density, out=a, where=density > 1)
    yield a
    old = counts[counts > 1]
    counts[counts > 1] = -1
    counts[counts < 0] *= 3
    yield counts.sum(axis=(-2, -1)) + (density.mean() if old is None else 0)
    most = total = density.max()
    total += 1  # another number, not a change of the first
    yield a * 0 + most + 10 * total
    x, y = np.nonzero(density > 1)
    x += 1  # not the coordinates any more
    yield density * 0 + (x.sum() + y.max())
    state.set_field("b", b + 1)
    yield state.field("b") - b


@pytest.mark.parametrize("volume_exclusion", [True, False])
@pytest.mark.parametrize("values", [arithmetic, changes_in_place])
def test_values_per_node(values, volume_exclusion):
    slow, fast = models(lambda state: store(state, values(state)), volume_exclusion=volume_exclusion, fields=fields())
    for _ in range(3):
        slow.step()
        fast.step()
        np.testing.assert_allclose(slow.lgca.out, fast.lgca.out, rtol=1e-9, atol=1e-10)
    assert fast.backend.report()[0]["compiled"], fast.backend.report()


@pytest.mark.parametrize("value, reason", [
    (lambda state: state.counts[..., 0, :] @ np.full(state.K, 100, dtype=np.int8), "too large"),
    (lambda state: np.exp(state.counts[..., 0, 0]), "float16"),
    (lambda state: state.field("b").astype(np.float32) == 0.1, "float32"),
    (lambda state: 10 ** (3 * state.density), "whole numbers to a power"),
    (lambda state: state.density + int(str(state.step)[-1] in "24"), "reads from the state"),
    (lambda state: state.density + hasattr(state.density, "sort"), "array.sort"),
    (lambda state: state.density * state.counts[..., 0, :].sum(axis=(0, 1)), "do not match"),
])
def test_what_would_differ_runs_in_numpy(value, reason):
    slow, fast = models(lambda state: store(state, [value(state)]), fields=fields())
    for _ in range(2):
        for own in (slow, fast):
            if reason == "do not match":
                with pytest.raises(ValueError, match="broadcast"):
                    own.step()
            else:
                own.step()
        np.testing.assert_allclose(slow.lgca.out, fast.lgca.out, rtol=1e-9)
    assert reason in fast.backend.report()[0]["reason"]


NODES = ["density", "b", "n", "counts[..., 0]", "(density > 1)", "counts.max(axis=-1)", "state.step", "b.max()", "0", "-2",
         "0.5", "counts[..., ::-1].argmax(axis=-1)", "state.neighbor_sum(density)"]
FORMS = [f"({{0}} {symbol} {{1}})" for symbol in ("+", "-", "*", "/", "//", "%", ">", "==", "<=", "&", "**")] + [
    "np.where({0} > 1, {1}, {0})", "np.maximum({0}, {1})", "np.arctan2({0}, {1})", "np.sign({0})", "np.floor({0})",
    "abs({0})", "-{0}", "np.clip({0}, None, 2)", "(counts * np.expand_dims({0}, -1)).sum(axis=-1)",
    "np.isfinite({0} / {1})", "np.square({0})"]


def expression(rng, depth):
    if not depth:
        return NODES[rng.integers(len(NODES))]
    return FORMS[rng.integers(len(FORMS))].format(expression(rng, depth - 1), expression(rng, rng.integers(depth)))


def computes(text):
    """A rule that stores the value of an expression."""
    value = eval(f"lambda state, density, b, n, counts: {text}")

    def rule(state):
        density = state.density
        values = value(state, density, state.field("b"), state.field("n"), state.counts[..., 0, :])
        store(state, [values + 0 * density])

    return rule


def test_expressions_made_by_chance():
    """Both backends give the same numbers or the same kind of error; most expressions run in the core."""
    done, rng = [], np.random.default_rng(5)
    for number in range(80):
        text, outcome = expression(rng, 3), []
        for own in models(computes(text), volume_exclusion=bool(number % 2), fields=fields()):
            try:
                with np.errstate(all="ignore"):
                    own.step()
                outcome.append(own.lgca.out)
            except (TypeError, ValueError, ZeroDivisionError) as error:
                outcome.append(type(error).__name__)
        if isinstance(outcome[0], str):
            assert outcome[0] == outcome[1], text
        else:
            np.testing.assert_allclose(*outcome, rtol=1e-9, atol=1e-10, err_msg=text)
            done.append(own.backend.report()[0]["compiled"])
    assert len(done) > 40 and np.mean(done) > 0.7


def test_fields_that_begin_as_integers_or_booleans():
    """The first value that a rule writes makes them floats, in NumPy, and so also in the core."""
    def halve(state):
        number, mask = state.field("number"), state.field("mask")
        state.set_field("number", np.floor(number) // 2 + number / 2)
        state.set_field("mask", np.where(mask + mask > 1, mask * 0.5, 1))
        store(state, [state.field("image") > 0, number, mask])

    x, y = np.indices(DIMS)
    slow, fast = models(halve, fields=fields(number=18 * x + y, mask=x > 5, image=y.astype(np.uint8)))
    for _ in range(4):
        slow.step()
        fast.step()
        for name in ("out", "number", "mask"):
            np.testing.assert_allclose(getattr(slow.lgca, name), getattr(fast.lgca, name), err_msg=name)
    assert fast.backend.report()[0]["compiled"]


def test_the_gradient_of_a_plateau_is_zero():
    def turn(state):
        gradient = state.gradient("b")
        size = np.linalg.norm(gradient, axis=-1)
        store(state, [size > 0, np.where(size > 0, np.arctan2(gradient[..., 1], gradient[..., 0]), 9)])

    x, y = np.indices(DIMS)
    slow, fast = models(turn, geometry="hex", fields=fields(b=np.where((x - 9) ** 2 + (y - 8) ** 2 < 30, 0.7, 0.3)))
    for own in (slow, fast):
        own.step()
    np.testing.assert_allclose(slow.lgca.out, fast.lgca.out, atol=1e-12)
    assert fast.backend.report()[0]["compiled"]


def traits(state):
    cells, density, first = state.cells, state.density, state.cells["i"]
    cells.set_trait(first > 2, "i", 0.5)  # floats from the first step on
    cells.set_trait(np.ones(len(cells), dtype=bool), "x0", first // 2 + 10 * cells["i"])
    cells.set_trait(cells["a"] > 0.3, "x1", 3)  # before a division
    if not state.volume_exclusion:
        chosen = cells["a"] < 0.1
        daughters = cells.divide(chosen, "same")
        cells.set_trait(daughters, "a", 0.9)
    cells.kill(cells["a"] > 0.95)
    profile = np.linspace(0, 1, state.dims[0])
    total = np.zeros(state.dims)
    np.add.at(total, cells.node, cells["b"] * 2 + cells["b"])
    values = profile[cells.node[0]] + np.eye(state.K)[0][cells.channel] + TABLE[np.clip(cells["i"], 0, 3).astype(int)]
    values = values + total[cells.node] + np.where(cells["b"], len(cells), density.max())
    cells.set_trait(np.ones(len(cells), dtype=bool), "x2", values)
    if state.volume_exclusion:
        cells.set_trait(cells["b"], "x3", (state.counts[(*cells.node, 0, cells.channel)] + cells["i"])[cells["b"]])


def changed_places(state):
    cells = state.cells
    (row, column), index, every = (own.copy() for own in cells.node), cells.index.copy(), np.ones(len(cells), dtype=bool)
    column[...] = 0
    index[...] = 1
    cells.set_trait(every, "x0", state.density[row, column])  # not the nodes of the cells
    cells.set_trait(every, "x1", state.density.ravel()[index])


@pytest.mark.parametrize("rule, volume_exclusion", [(traits, True), (traits, False), (changed_places, True)])
def test_values_per_cell(rule, volume_exclusion):
    pair = models(rule, "birth_death", volume_exclusion=volume_exclusion, identity_based=True, restchannels=1,
                  traits={"a": 0.5, "b": False, "i": 0, **{f"x{k}": 0.0 for k in range(4)}})
    for own in pair:
        rng, props = np.random.default_rng(4), own.lgca.props
        number = len(props["a"])
        props["a"][:], props["b"][:] = np.round(rng.random(number), 2), rng.random(number) < 0.4
        props["i"][:] = rng.integers(-1, 5, number)
    for _ in range(3):
        found = []
        for own in pair:
            own.step()
            cells = LatticeState(own.lgca).cells
            rows = np.stack([cells.index, cells.channel, *(cells[name].astype(float) for name in cells.traits)])
            found.append(rows[:, np.lexsort(rows)])  # daughters may get their labels in another order
        np.testing.assert_allclose(*found, rtol=1e-9)
    assert pair[1].backend.report()[0]["compiled"] == (rule is traits), pair[1].backend.report()
