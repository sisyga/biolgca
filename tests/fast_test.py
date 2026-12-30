"""The compiled core (rust/, lgca.fast) against the NumPy code, and rules written in Python inside a document."""

import numpy as np
import pytest

from lgca import interaction, reorientation_term
from lgca.model import ModelSpec, SpaceSpec, StateSpec, TimeSpec, build_model
from lgca.pipeline import InteractionPipelineSpec, ReorientationSpec

pytest.importorskip("lgca_core")

GEOMETRIES = {"lin": (150,), "square": (24, 18), "hex": (20, 16), "cubic": (7, 6, 5), "moore": (6, 5, 7)}


def model(geometry, operators, boundary="periodic", backend="numpy", seed=1, **state):
    dims = GEOMETRIES[geometry]
    return build_model(ModelSpec(space=SpaceSpec(geometry=geometry, dims=dims, boundary=boundary),
                                 state=StateSpec(**{"density": 1.5, "restchannels": 2, **state}),
                                 dynamics=InteractionPipelineSpec(operators=operators), time=TimeSpec(steps=5, seed=seed)),
                       backend=backend)


@pytest.mark.parametrize("volume_exclusion", [True, False])
@pytest.mark.parametrize("boundary", ["periodic", "reflect", "absorb"])
@pytest.mark.parametrize("geometry", GEOMETRIES)
def test_rules_without_chance_give_the_same_cells_and_fields(geometry, boundary, volume_exclusion):
    @interaction(kind="field", families=("classical", "nove"))
    def look_around(state):
        density = state.density
        state.set_field("a", state.neighbor_sum(density) + 0.25 * state.neighbor_values(density)[..., 1])
        state.set_field("v", state.gradient("b") + 2 * state.gradient(density))
        state.set_field("b", np.tanh(state.field("b")) + 0.01 * state.flux[..., 0])

    @interaction(kind="birth_death", families=("classical", "nove"))
    def rearrange(state):
        counts = state.counts.copy()
        if np.any(state.density > 5):  # the other branch is recorded when it is first needed
            counts[..., 0] = 0
        counts[..., 1] = np.where((state.density % 2 == 0)[..., None], counts[..., 1], counts[..., 2])
        state.counts = counts

    dims = GEOMETRIES[geometry]
    fields = {"a": np.zeros(dims), "b": np.random.default_rng(3).random(dims), "v": np.zeros((*dims, len(dims)))}
    slow, fast = (model(geometry, [look_around(), rearrange()], boundary, backend, volume_exclusion=volume_exclusion,
                        n_species=2, fields=fields) for backend in ("numpy", "fast"))
    for _ in range(4):
        slow.step()
    fast.step()
    fast.backend.advance(fast, 3)
    assert all(row["compiled"] for row in fast.backend.report())
    np.testing.assert_array_equal(slow.lgca.nodes, fast.lgca.nodes)
    for name in fields:
        np.testing.assert_allclose(getattr(slow.lgca, name), getattr(fast.lgca, name), atol=1e-11)


@pytest.mark.parametrize("volume_exclusion", [True, False])
@pytest.mark.parametrize("regions", [False, True])
def test_rules_with_chance_have_the_same_statistics(volume_exclusion, regions):
    """Cells, crowding and alignment after three steps: means over seeds agree within their standard errors.

    ``regions``: also where the lattice has empty and full regions, for which the core has shorter programs."""
    @reorientation_term(coupling="flux")
    def follow(state):
        return state.neighbor_sum(state.flux)

    operators = [ReorientationSpec(terms=[follow(beta=0.4)]), {"name": "birth_death", "parameters": {"birth_rate": 0.3, "death_rate": 0.1}}]
    state = {"volume_exclusion": volume_exclusion, "restchannels": 1, "capacity": 7}
    if regions:
        state |= {"density": None, "nodes": np.repeat([0, 1], [8, 8])[None, :, None] * np.ones((20, 1, 7), dtype=int)}
    results = []
    for backend in ("numpy", "fast"):
        rows = []
        for seed in range(80):
            compiled = model("hex", operators, backend=backend, seed=seed, **state)
            for _ in range(3):
                compiled.step()
            lgca = compiled.lgca
            nodes = lgca.nodes[lgca.nonborder].astype(float)
            density, flux = nodes.sum(-1), nodes[..., :6] @ np.asarray(lgca.c).T
            rows.append([density.sum(), (density ** 2).sum(), (flux ** 2).sum(), (flux * np.roll(flux, 1, 0)).sum()])
        results.append(np.array(rows))
    first, second = results
    error = np.sqrt((first.var(0, ddof=1) + second.var(0, ddof=1)) / 80)
    assert np.all(np.abs(first.mean(0) - second.mean(0)) < 4 * error)
    assert np.all(first.std(0) > 0)


def test_the_examples_run_in_the_core():
    """All but those with a rule that needs NumPy; also under ``use_backend``, which hands them back to NumPy."""
    from lgca.studio import gallery

    needs_numpy = {"example:tumour_spheroid": ["tumour_spheroid.stir"],
                   "example:evolutionary_go_or_grow": ["go_or_rest", "go_or_grow.growth", "random_walk"],  # 25 nodes
                   "zoo:mutational_meltdown": ["birth_death", "reorientation.boltzmann"]}  # 16 nodes
    left = {}
    for entry in gallery.gallery():
        compiled = build_model(gallery.load(entry["id"]), backend="fast")
        compiled.advance(2)
        names = [row["name"] for row in compiled.backend.report() if not row["compiled"]]
        if names:
            left[entry["id"]] = names
        compiled.use_backend("numpy")
        compiled.step()
    assert left == needs_numpy


def test_a_rule_written_in_python_inside_a_document(monkeypatch):
    from lgca.studio import documents, export, gallery, python_rules, python_templates
    from lgca.studio.patterns import DocumentError

    assets = documents.AssetStore()
    document = gallery.document("start:flocking", assets)
    source = python_templates.TEMPLATES[0]["source"]
    document["model"]["dynamics"]["operators"] = [
        {"name": python_rules.NAME, "_id": "mine",
         "parameters": {"title": "Growth", "source": source, "values": {"birth": 0.0, "death": 1.0}}}]
    monkeypatch.setitem(python_rules._state, "enabled", False)
    with pytest.raises(DocumentError):  # a document must not run code on the machine of whoever opens it
        documents.spec_from_document(document, assets)
    python_rules.enable()
    for template in python_templates.TEMPLATES:
        assert python_rules.check(template["source"])["ok"], template["title"]
    wrong = python_rules.check(source.replace("state.density /", "state.density //* "))
    assert (wrong["ok"], wrong["line"]) == (False, 1 + source[:source.index("state.density /")].count("\n"))
    compiled = build_model(documents.spec_from_document(document, assets)[0], backend="fast")
    compiled.step()
    assert compiled.backend.report()[0]["compiled"]
    assert compiled.lgca.nodes.sum() == 0  # everyone dies, nobody is born
    assert "def growth(state, birth=0.2, death=0.02):" in export.python_script(document, assets)[1].decode()
