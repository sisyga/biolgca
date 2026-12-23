"""Decorated rules register, run in every declared family and are checked by check_interaction."""

import numpy as np
import pytest

from lgca import ContractWarning, interaction
from lgca.lattice_state import LatticeState
from lgca.model import (
    Description,
    ModelSpec,
    SpaceSpec,
    StateSpec,
    TimeSpec,
    build_model,
    model_spec_from_dict,
    model_spec_to_dict,
    run_model,
)
from lgca.pipeline import InteractionPipelineSpec
from lgca.plugins import describe_plugin
from lgca.testing import InteractionCheckError, check_interaction, strict_contracts


def _crowding_death():
    @interaction(kind="birth_death", families=("classical", "nove"), name="crowding_death")
    def crowding_death(state, r_d=0.1):
        """Each cell dies with probability r_d * density / capacity.

        Parameters
        ----------
        r_d : float
            Death probability of a cell in a
            full node.
        """
        state.remove_cells(np.minimum(r_d * state.density / state.capacity, 1))

    return crowding_death


def _constant_death():
    @interaction(kind="birth_death", families=("classical", "nove"), name="constant_death")
    def constant_death(state, p=0.2):
        """Each cell dies with probability p."""
        state.remove_cells(p)

    return constant_death


def _hpp():
    @interaction(kind="reorientation", families="classical", geometries="square", conserves="momentum",
                 name="hpp_collision")
    def hpp_collision(state):
        """Two cells meeting head-on leave at right angles (HPP rule)."""
        counts = state.counts.copy()
        velocity = counts[..., :4]
        horizontal = np.all(velocity == [1, 0, 1, 0], axis=-1)
        vertical = np.all(velocity == [0, 1, 0, 1], axis=-1)
        velocity[horizontal] = [0, 1, 0, 1]
        velocity[vertical] = [1, 0, 1, 0]
        state.counts = counts

    return hpp_collision


def _spec(operators, ve=True, n_species=1, geometry="square", density=2.0, steps=5):
    return ModelSpec(
        description=Description(title="decorated rule"),
        space=SpaceSpec(geometry=geometry, dims=(10, 8) if geometry != "lin" else 20),
        state=StateSpec(density=density, restchannels=1, volume_exclusion=ve, n_species=n_species),
        time=TimeSpec(steps=steps, seed=3),
        dynamics=InteractionPipelineSpec(operators=operators),
    )


def test_the_decorator_builds_metadata_from_signature_and_docstring():
    rule = _crowding_death()
    info = describe_plugin("crowding_death")

    assert info.operator_kind == "birth_death"
    assert info.description == "Each cell dies with probability r_d * density / capacity."
    assert info.parameter_specs["r_d"].default == 0.1
    assert info.parameter_specs["r_d"].description == "Death probability of a cell in a full node."
    assert "r_d (default 0.1)" in str(rule)


def test_calling_a_rule_gives_an_operator_entry_and_checks_parameter_names():
    rule = _crowding_death()

    assert rule(r_d=0.3) == {"name": "crowding_death", "parameters": {"r_d": 0.3}}
    with pytest.raises(ValueError, match="did you mean 'r_d'"):
        rule(r_dd=0.3)
    with pytest.raises(TypeError, match="by keyword"):
        rule(0.3)


def test_parameters_without_default_are_required():
    @interaction(kind="birth_death", families="classical", name="needs_rate")
    def needs_rate(state, rate):
        state.remove_cells(rate)

    with pytest.raises(ValueError, match="needs_rate.rate is required"):
        needs_rate()


@pytest.mark.parametrize("ve", [True, False])
@pytest.mark.parametrize("n_species", [1, 2])
def test_a_rule_runs_with_and_without_volume_exclusion_and_several_species(ve, n_species):
    # each cell dies with r_d n / capacity at a node with n cells, whatever its species: n^2 r_d / capacity
    # cells die there on average
    rule = _crowding_death()
    compiled = build_model(ModelSpec(
        space=SpaceSpec(geometry="square", dims=(100, 100)),
        state=StateSpec(density=2.0, restchannels=1, volume_exclusion=ve, n_species=n_species, capacity=8),
        time=TimeSpec(steps=1, seed=3),
        dynamics=InteractionPipelineSpec(operators=[rule(r_d=0.5)], propagation=False),
    ))
    lgca = compiled.lgca
    before = lgca.cell_density[lgca.nonborder].copy()

    compiled.step()

    died = before - lgca.cell_density[lgca.nonborder]
    for n in range(1, 5):
        at = before == n
        error = died[at].std() / np.sqrt(at.sum())
        assert abs(died[at].mean() - n * n * 0.5 / 8) < 4 * error, n


def test_defaults_are_applied_by_the_framework():
    seen = {}

    @interaction(kind="birth_death", families="classical", name="records_default")
    def records_default(state, rate=0.25):
        seen["rate"] = rate

    run_model(_spec([records_default()], steps=1), showprogress=False)

    assert seen == {"rate": 0.25}


def test_models_of_undeclared_families_and_geometries_are_rejected():
    rule = _hpp()

    with pytest.raises(ValueError, match="written for models with volume exclusion.*add 'nove'"):
        build_model(_spec([rule()], ve=False))
    with pytest.raises(ValueError, match="geometries square, not 'hex'"):
        build_model(_spec([rule()], geometry="hex"))


@pytest.mark.parametrize("ve", [True, False])
def test_rules_run_in_identity_based_models_they_declare(ve):
    @interaction(kind="reorientation", families=("ib", "nove_ib"), name="velocity_walk")
    def velocity_walk(state):
        """Moving cells pick new directions; resting cells stay."""
        state.shuffle_cells("velocity")

    spec = ModelSpec(space=SpaceSpec(geometry="square", dims=(6, 6)),
                     state=StateSpec(density=0.5 if ve else 2, restchannels=1, volume_exclusion=ve,
                                     identity_based=True),
                     time=TimeSpec(steps=5, seed=2),
                     dynamics=InteractionPipelineSpec(operators=[velocity_walk()]))
    lgca = run_model(spec, showprogress=False).lgca
    assert lgca.cell_density[lgca.nonborder].sum() > 0
    classical = _crowding_death()
    family = "identity-based with" if ve else "identity-based without"
    with pytest.raises(ValueError, match=f"this model is {family} volume exclusion"):
        build_model(ModelSpec(space=spec.space, state=spec.state, time=spec.time,
                              dynamics=InteractionPipelineSpec(operators=[classical()])))


def test_a_phenotype_switch_rule_needs_several_species():
    @interaction(kind="phenotype_switch", families=("classical", "nove"), name="swap_species")
    def swap_species(state, rate=0.1):
        state.switch_phenotype([[0, rate], [rate, 0]])

    with pytest.raises(ValueError, match="one species"):
        build_model(_spec([swap_species()]))
    check_interaction(swap_species, n_species=(2,))


def test_a_rule_that_breaks_its_kind_warns_once_and_runs_as_the_wider_kind():
    def leak(state):
        state.remove_cells(0.5)

    leaky_turn = interaction(kind="reorientation", families="classical", name="leaky_turn")(leak)
    leaky_death = interaction(kind="birth_death", families="classical", name="leaky_death")(leak)

    with strict_contracts(), pytest.raises(ContractWarning, match="leaky_turn: a reorientation rule may not "
                                                                  "remove cells.*kind='birth_death'"):
        run_model(_spec([leaky_turn()]), showprogress=False)
    with pytest.warns(ContractWarning) as caught:
        result = run_model(_spec([leaky_turn()], steps=20), showprogress=False)

    # once per operator, not in every step
    assert sum(issubclass(warning.category, ContractWarning) for warning in caught) == 1
    wide = run_model(_spec([leaky_death()], steps=20), showprogress=False)
    np.testing.assert_array_equal(result.lgca.nodes, wide.lgca.nodes)


def test_hpp_collisions_turn_head_on_pairs_and_keep_momentum():
    rule = _hpp()
    nodes = np.zeros((10, 8, 5), dtype=bool)
    nodes[2, 2, [0, 2]] = True
    nodes[5, 5, [1, 3]] = True
    nodes[7, 1, [0, 1]] = True
    spec = _spec([rule()], steps=1)
    spec = ModelSpec(description=spec.description, space=spec.space, time=spec.time,
                     state=StateSpec(nodes=nodes, restchannels=1),
                     dynamics=InteractionPipelineSpec(operators=[rule()], propagation=False))

    lgca = run_model(spec, showprogress=False).lgca
    interior = lgca.nodes[lgca.nonborder]

    assert interior[2, 2].tolist() == [False, True, False, True, False]
    assert interior[5, 5].tolist() == [True, False, True, False, False]
    assert interior[7, 1].tolist() == [True, True, False, False, False]
    check_interaction(rule)


def test_declared_momentum_conservation_is_enforced():
    @interaction(kind="reorientation", families="classical", conserves="momentum", name="bad_hpp")
    def bad_hpp(state):
        state.shuffle_cells()

    with pytest.raises(ValueError, match="conserves momentum"):
        run_model(_spec([bad_hpp()]), showprogress=False)


def test_rules_survive_a_round_trip_through_a_model_file():
    rule = _crowding_death()
    spec = _spec([rule(r_d=0.5)])

    loaded = model_spec_from_dict(model_spec_to_dict(spec))

    np.testing.assert_array_equal(run_model(loaded, showprogress=False).lgca.nodes,
                                  run_model(spec, showprogress=False).lgca.nodes)


def test_redefining_a_rule_in_the_same_module_replaces_it():
    first = _crowding_death()
    second = _crowding_death()

    assert describe_plugin("crowding_death") is second.info is not first.info


def test_a_rule_can_be_applied_to_a_state_directly():
    from lgca.lattice_state import LatticeState

    rule = _crowding_death()
    state = LatticeState(build_model(_spec([rule()], ve=False, density=8.0)).lgca)
    before_per_node = state.density.copy()
    before = before_per_node.sum()

    rule(state, r_d=1.0)

    # every cell of a node holding the capacity or more dies
    assert np.all(state.density[before_per_node >= state.capacity] == 0)
    assert state.density.sum() < before


def test_check_interaction_passes_a_correct_rule_and_measures_its_rate():
    assert check_interaction(_crowding_death(), parameters={"r_d": 0.5}).passed

    report = check_interaction(_constant_death(), parameters={"p": 0.3}, expected_growth=-0.3)

    assert report.passed
    assert len(report.rows) == 5 * 2 * 2 * 2  # geometries x families x species x boundaries
    assert "all passed" in str(report)


def test_check_interaction_reports_what_is_wrong():
    @interaction(kind="reorientation", families="classical", geometries="square", name="sloppy")
    def sloppy(state):
        state.remove_cells(np.random.random())

    with pytest.raises(InteractionCheckError) as error:
        check_interaction(sloppy)

    message = str(error.value)
    assert "square, classical, 1 species, periodic" in message
    assert "ContractWarning: sloppy: a reorientation rule may not remove cells" in message


def test_check_interaction_detects_unseeded_randomness():
    @interaction(kind="birth_death", families="nove", geometries="lin", name="unseeded")
    def unseeded(state):
        state.remove_cells(np.random.random())

    report = check_interaction(unseeded, raise_on_failure=False)

    assert not report.passed
    assert "state.rng" in str(report)


def test_check_interaction_detects_a_wrong_rate():
    report = check_interaction(_constant_death(), parameters={"p": 0.3}, families=("classical",),
                               geometries=("square",), expected_growth=-0.1, raise_on_failure=False)

    assert "measured -0.30" in str(report)


def test_check_interaction_accepts_registered_names():
    assert check_interaction("birth_death", parameters={"birth_rate": 0.2}).passed


def test_check_interaction_catches_ghost_nodes_that_leak_into_the_lattice():
    from lgca.plugins import BirthDeathOperator, PluginInfo, register_plugin

    class FillsGhosts(BirthDeathOperator):
        def apply(self, context, step):
            lgca = context.lgca
            interior = lgca.nodes[lgca.nonborder].copy()
            lgca.nodes[...] = True
            lgca.nodes[lgca.nonborder] = interior

    info = PluginInfo(name="fills_ghosts", operator_kind="birth_death", backend_families=("classical",))
    register_plugin(info, lambda parameters=None: FillsGhosts(info, parameters))

    report = check_interaction("fills_ghosts", raise_on_failure=False)

    failures = "\n".join(report.failures)
    assert "reflecting: step 1: changes to ghost nodes reach the lattice" in failures
    assert "periodic" not in failures


# ------------------------------------------------------------------ rules that change fields

def _field_model(operators, family, boundary="reflecting", fields=None):
    return build_model(ModelSpec(
        space=SpaceSpec(geometry="square", dims=(6, 5), boundary=boundary),
        state=StateSpec(density=1.0, restchannels=1, identity_based=family in ("ib", "nove_ib"),
                        volume_exclusion=family in ("classical", "ib"),
                        fields=fields or {"ecm": np.linspace(0.5, 1.5, 30).reshape(6, 5)}),
        time=TimeSpec(steps=1, seed=2),
        dynamics=InteractionPipelineSpec(operators=operators, propagation=False)))


@pytest.mark.parametrize("family", ["classical", "nove", "ib", "nove_ib"])
@pytest.mark.parametrize("boundary", ["reflecting", "periodic"])
def test_a_field_rule_changes_a_field_and_no_cells(family, boundary):
    @interaction(kind="field", families=("classical", "nove", "ib", "nove_ib"), name="decay_where_cells")
    def decay_where_cells(state, rate=0.5):
        state.set_field("ecm", state.field("ecm") * (1 - rate * state.density / state.capacity))

    model = _field_model([{"name": "decay_where_cells", "parameters": {"rate": 0.5}}], family, boundary)
    lattice = model.lgca
    before, nodes = np.array(lattice.ecm[lattice.nonborder]), np.array(lattice.nodes, copy=True)
    capacity = LatticeState(lattice).capacity
    model.step()
    density = lattice.cell_density[lattice.nonborder]
    expected = before * (1 - 0.5 * density / capacity)
    np.testing.assert_allclose(lattice.ecm[lattice.nonborder], expected)
    assert np.array_equal(lattice.nodes, nodes) if nodes.dtype != object else True
    # the ghost nodes follow the lattice, as when the model is built: around a periodic lattice they take
    # the values of the opposite edge, beyond a wall the values at the edge
    np.testing.assert_allclose(lattice.ecm[0, 1:-1], lattice.ecm[-2 if boundary == "periodic" else 1, 1:-1])
    assert describe_plugin("decay_where_cells").operator_kind == "field"


def test_a_field_rule_must_not_change_cells():
    @interaction(kind="field", families="classical", name="sneaky")
    def sneaky(state):
        state.remove_cells(1.0)

    model = _field_model([{"name": "sneaky"}], "classical")
    with strict_contracts(), pytest.raises(ContractWarning, match="sneaky: a field rule may not remove cells"):
        model.step()


@pytest.mark.parametrize("values, message", [(np.ones((2, 2)), "has shape"), (np.full((6, 5), np.nan), "finite")])
def test_set_field_checks_the_values(values, message):
    @interaction(kind="field", families="classical", name="bad_field")
    def bad_field(state):
        state.set_field("ecm", values)

    model = _field_model([{"name": "bad_field"}], "classical")
    with pytest.raises(ValueError, match=message):
        model.step()


def test_a_birth_death_rule_may_also_set_a_field():
    @interaction(kind="birth_death", families="classical", name="die_and_mark")
    def die_and_mark(state):
        state.set_field("ecm", state.field("ecm") + state.density)
        state.remove_cells(1.0)

    model = _field_model([{"name": "die_and_mark"}], "classical")
    lattice = model.lgca
    before = np.array(lattice.ecm[lattice.nonborder]) + lattice.cell_density[lattice.nonborder]
    model.step()
    np.testing.assert_allclose(lattice.ecm[lattice.nonborder], before)
    assert lattice.cell_density.sum() == 0


@pytest.mark.parametrize("capacity", [None, 12])
@pytest.mark.parametrize("volume_exclusion,identity_based", [(True, False), (False, False), (True, True),
                                                               (False, True)])
def test_every_kind_of_rule_sees_the_same_capacity(volume_exclusion, identity_based, capacity):
    """Rules, reorientation terms and field reactions get their LatticeState from different places;
    all must see StateSpec.capacity, also with volume exclusion, where it is optional."""
    from lgca import reorientation_term
    from lgca.fields import PDESpec, reaction
    from lgca.pipeline import ReorientationSpec, ReorientationTermSpec

    seen = {}

    @interaction(kind="birth_death", families=("classical", "nove", "ib", "nove_ib"), name="capacity_probe")
    def capacity_probe(state):
        """Records the capacity it sees."""
        seen["interaction"] = state.capacity, state.has_capacity

    @reorientation_term(coupling="rest", name="capacity_probe_term")
    def capacity_probe_term(state):
        """Records the capacity it sees."""
        seen["term"] = state.capacity, state.has_capacity
        return 0.0

    @reaction(name="capacity_probe_reaction")
    def capacity_probe_reaction(state, c):
        seen["reaction"] = state.capacity, state.has_capacity
        return 0.0, 0.0

    compiled = build_model(ModelSpec(
        space=SpaceSpec(geometry="square", dims=(4, 4)),
        state=StateSpec(density=0.5, restchannels=1, volume_exclusion=volume_exclusion,
                        identity_based=identity_based, capacity=capacity, fields={"u": 0.0}),
        time=TimeSpec(steps=1, seed=1),
        dynamics=InteractionPipelineSpec(operators=[
            {"name": "capacity_probe"},
            ReorientationSpec(terms=[ReorientationTermSpec("capacity_probe_term")]),
            PDESpec(field="u", reactions=[{"name": "capacity_probe_reaction"}])])))
    compiled.step()
    expected = (capacity, True) if capacity is not None else (5, False) if volume_exclusion else (compiled.lgca.K, True)
    assert seen == {"interaction": expected, "term": expected, "reaction": expected}
    assert compiled.metadata["capacity"] == expected[0]
    assert LatticeState(compiled.lgca).capacity == expected[0]
