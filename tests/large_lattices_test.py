"""What large lattices do differently to save memory gives what small ones do."""

import functools

import numpy as np
import pytest

from lgca import get_lgca
from lgca.cells import forget_the_dead
from lgca.fast import available
from lgca.lattice_state import LatticeState
from lgca.model import ModelSpec, SpaceSpec, StateSpec, TimeSpec, build_model
from lgca.pipeline import InteractionPipelineSpec, ReorientationSpec, ReorientationTermSpec
from lgca.regular import Regular, piece
from lgca.studio import documents, gallery

SIZES = {"lin": (331,), "square": (17, 14), "hex": (17, 14), "cubic": (13, 12, 14), "moore": (12, 13, 12)}
EXAMPLES = ["start:chemotaxis", "start:slime_mould", "start:evolution", "zoo:clonal_go_or_grow", "example:multispecies_birth_death"]


def example(name, dims=None):
    assets = documents.AssetStore()
    document = gallery.document(name, assets)
    if dims is not None:
        document["model"]["space"]["dims"] = dims
    return documents.spec_from_document(document, assets)[0]


def same(one, other):
    first, second = LatticeState(one.lgca), LatticeState(other.lgca)
    np.testing.assert_array_equal(first.counts, second.counts)
    for name in one.spec.state.fields:
        np.testing.assert_array_equal(first.field(name), second.field(name))
    if hasattr(one.lgca, "props"):
        for name in one.lgca.props:
            np.testing.assert_array_equal(np.sort(first.cells[name]), np.sort(second.cells[name]))


@pytest.mark.skipif(not available(), reason="needs the compiled core")
@pytest.mark.parametrize("boundary", ["periodic", "reflecting", "absorbing"])
@pytest.mark.parametrize("geometry", SIZES)
def test_a_few_nodes_tell_the_transport_of_all(geometry, boundary, monkeypatch):
    from lgca.fast import engine

    signal = np.random.default_rng(3).random(SIZES[geometry])
    spec = ModelSpec(space=SpaceSpec(geometry=geometry, dims=SIZES[geometry], boundary=boundary),
                     state=StateSpec(density=1.5, restchannels=1, fields={"signal": signal}), time=TimeSpec(seed=2),
                     dynamics=InteractionPipelineSpec(operators=[ReorientationSpec(terms=[
                         ReorientationTermSpec("polar_alignment", 1.0),
                         ReorientationTermSpec("chemotaxis", 3.0, {"field": "signal"})])]))
    models = []
    for whole in (False, True):  # asked of a small lattice, and of the lattice itself
        monkeypatch.setattr(engine, "Regular", functools.partial(Regular, whole=whole))
        models.append(build_model(spec, backend="fast"))
        models[-1].advance(20)
        assert models[-1].backend.unsupported is None and all(row["compiled"] for row in models[-1].backend.report())
    same(*models)


@pytest.mark.parametrize("name", EXAMPLES)
def test_changed_rules_are_tried_on_a_piece_of_a_large_lattice(name, monkeypatch):
    """The run is the same, and a rule that fails leaves the model as it was."""
    models = []
    for large in (0, 10 ** 9):
        monkeypatch.setattr("lgca.model.LARGE", large)
        model = build_model(example(name))
        model.advance(3)
        rules = [dict(rule) for rule in model.spec.dynamics.operators]
        with pytest.raises(ValueError):
            model.reconfigure({"dynamics.operators": [*rules, {"type": "interaction", "name": "birth_death", "parameters": {"r_b": "x"}}]})
        model.reconfigure({"dynamics.operators": rules})
        model.advance(3)
        models.append(model)
    same(*models)


@pytest.mark.parametrize("name", ["start:evolution", "zoo:clonal_go_or_grow"])
def test_the_dead_are_forgotten_without_a_trace(name):
    kept, forgot = build_model(example(name)), build_model(example(name))
    for _ in range(15):
        kept.step()
        forgot.step()
        forget_the_dead(forgot.lgca)
    assert forgot.lgca.maxlabel == LatticeState(forgot.lgca).counts.sum() < kept.lgca.maxlabel
    same(kept, forgot)


@pytest.mark.parametrize("name", EXAMPLES)
def test_a_piece_holds_what_the_lattice_holds_there(name):
    model = build_model(example(name))
    model.advance(5)
    lgca = model.lgca
    part, whole = LatticeState(piece(lgca)), LatticeState(lgca)
    assert 0 < part.counts.sum() <= whole.counts.sum() and max(part.counts.shape[:2]) <= 65
    if hasattr(lgca, "props"):
        assert set(lgca.props) == set(part._lgca.props)
        for trait in lgca.props:
            assert trait == "family" or np.isin(part.cells[trait], whole.cells[trait]).all()


@pytest.mark.parametrize("geometry", ["lin", "square", "hex", "cubic", "moore"])
@pytest.mark.parametrize("boundary", ["periodic", "reflecting", "absorbing"])
def test_cells_are_counted_without_lists_of_their_labels(geometry, boundary):
    lgca = get_lgca(geometry=geometry, dims=SIZES[geometry], bc=boundary, r_int=2, ve=False, ib=True, density=1.5, seed=1,
                    interaction="only_propagation")
    for _ in range(4):
        assert vars(lgca).get("_nodes_array") is None
        np.testing.assert_array_equal(lgca.channel_pop.sum(-1), lgca.cell_density)
        np.testing.assert_array_equal(lgca.length_checker(lgca.nodes), lgca.channel_pop)
        lgca.timestep()


@pytest.mark.parametrize("dims, fits", [([4000, 4000], True), ([4100, 4100], False)])
def test_the_largest_lattice_of_studio(dims, fits):
    model = {"space": {"geometry": "hex", "dims": dims}, "state": {}}
    if fits:
        assert documents.lattice_of(model, {}).dims == tuple(dims)
    else:
        with pytest.raises(documents.DocumentError, match="16,777,215 are possible"):
            documents.lattice_of(model, {})
