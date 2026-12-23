"""Regression tests for the review of the December 2026 fixes: runs, rollback, reconfigure and changed lattices."""

import copy

import numpy as np
import pytest

from lgca import get_lgca

FAMILIES = {"classical": {}, "nove": {"ve": False}, "ib": {"ib": True}, "nove_ib": {"ve": False, "ib": True}}
GROWING = ["classical", "ib", "nove_ib"]  # the families with birthdeath


def _cells(lgca):
    return int(lgca.cell_density[lgca.nonborder].sum())


# ------------------------------------------------------- named interactions called from a function

def _growing(family, **kwargs):
    options = {**FAMILIES[family], "restchannels": 1 if family == "nove_ib" else 2}
    return get_lgca(geometry="square", dims=(12, 12), density=1.0, seed=1, **options,
                    **{"interaction": "birthdeath", "r_b": 0.9, "r_d": 0.0, **kwargs})


@pytest.mark.parametrize("other", [{"interaction": "random_walk"},
                                   {"interaction": "birthdeath", "r_b": 0.0, "r_d": 0.5}])
@pytest.mark.parametrize("family", GROWING)
def test_a_kept_interaction_runs_with_its_own_parameters(family, other):
    """It took those of the interaction that was set after it, or their defaults, without a warning."""
    lgca, expected = _growing(family), _growing(family)
    grow = lgca.interaction
    lgca.set_interaction(**other)
    lgca.set_interaction(interaction=lambda lattice: grow(lattice))
    if family != "classical":  # the second birthdeath set the trait of the living cells
        lgca.props["r_b"][:] = 0.9
    for _ in range(3):
        lgca.timestep()
        expected.timestep()
    assert _cells(expected) > 2 * 144
    np.testing.assert_array_equal(lgca.nodes, expected.nodes)


@pytest.mark.parametrize("family", GROWING)
def test_two_kept_interactions_can_be_combined(family):
    """The second one refused the parameters of the first."""
    lgca = _growing(family)
    grow = lgca.interaction
    lgca.set_interaction(interaction="random_walk")
    walk, calls = lgca.interaction, []

    def both(lattice):
        before = _cells(lattice)
        grow(lattice)
        grown = _cells(lattice)
        walk(lattice)
        calls.append((before, grown, _cells(lattice)))

    lgca.set_interaction(interaction=both)
    lgca.timestep()
    [(before, grown, walked)] = calls
    assert before < grown == walked


def test_a_function_around_a_named_interaction_has_parameters_of_its_own():
    """The named interaction refused them as unknown, and took one with the name of its own parameter."""
    lgca = _growing("classical", r_d=0.0)
    grow = lgca.interaction

    def treated(lattice):
        grow(lattice)
        lattice.nodes &= lattice.rng.random(lattice.nodes.shape) >= lattice.interaction_params["dose"]

    lgca.set_interaction(interaction=treated, dose=0.01, r_d=1.0)
    before = _cells(lgca)
    lgca.timestep()
    assert _cells(lgca) > before
    lgca.interaction_params["dose"] = 1.0  # the function reads the dictionary
    lgca.timestep()
    assert _cells(lgca) == 0


def test_a_named_interaction_that_is_set_follows_changed_parameters_when_it_is_called():
    lgca = _growing("classical")
    lgca.interaction_params.update(r_b=0.0, r_d=1.0)
    lgca.interaction(lgca)
    assert _cells(lgca) == 0


@pytest.mark.parametrize("family", FAMILIES)
def test_a_function_that_changes_the_cells_before_a_named_interaction_is_rolled_back(family):
    """The checkpoint of the named interaction overwrote the one of the step, so the change stayed."""
    lgca = get_lgca(geometry="square", dims=(6, 6), density=1.0, seed=1, interaction="random_walk",
                    **FAMILIES[family])
    walk = lgca.interaction

    def clear_and_walk(lattice):
        for index in np.ndindex(lattice.nodes.shape):
            lattice.nodes[index] = [] if family == "nove_ib" else 0  # in place
        walk(lattice)
        walk(lattice)
        raise RuntimeError("after the named interaction")

    before, density = copy.deepcopy(lgca.nodes), lgca.cell_density.copy()
    lgca.set_interaction(interaction=clear_and_walk)
    for _ in range(2):  # the second step uses the buffers of the first
        with pytest.raises(RuntimeError, match="after the named interaction"):
            lgca.timestep()
        assert before.astype(bool).any() and np.array_equal(lgca.nodes, before)
        np.testing.assert_array_equal(lgca.cell_density, density)
    lgca.set_interaction(interaction=walk)
    lgca.timestep()
    assert _cells(lgca) == density[lgca.nonborder].sum()
