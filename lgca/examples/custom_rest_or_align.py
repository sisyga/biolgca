"""Write an interaction of your own: cells align with their neighbours and rest next to resting cells.

A cell may leave its node in any direction or stay in a rest channel. Two cues
compete in this one decision: cells tend to move the way their neighbours move,
and they tend to rest where neighbouring cells rest. With ``J_nb`` the flux and
``R_nb`` the resting cells of the neighbouring nodes, the cells of a node take
the arrangement ``s'`` with probability ::

    P(s') ~ exp(beta * J_nb . J(s') + alpha * R_nb * (resting cells of s'))

The first cue is built in, as ``polar_alignment``. The second is not, and is all
that has to be written, as a function of the lattice state: :func:`rest_with_neighbors`.
:func:`rest_or_align` then puts the two cues under one name with its own
parameters, so that a model refers to the rule like to a built-in one.

Check a rule of your own on every kind of lattice and model with one line::

    from lgca.testing import check_interaction
    print(check_interaction(rest_with_neighbors))

The rule comes from the notebook ``BioLGCA.ipynb`` of earlier versions. The guide
"Custom interactions" in the documentation lists what a rule can use.
"""

from __future__ import annotations

from lgca import reorientation_term, stack
from lgca.examples._helpers import main, run_spec
from lgca.examples._types import ExampleInfo
from lgca.model import (
    AnalysisSpec,
    Description,
    ModelSpec,
    SpaceSpec,
    StateSpec,
    TimeSpec,
)
from lgca.pipeline import (
    InteractionPipelineSpec,
    ReorientationSpec,
    ReorientationTermSpec,
)
from lgca.simulation import DensityRecorder, NodeRecorder, PopulationRecorder

INFO = ExampleInfo(
    name="custom_rest_or_align",
    title="Custom rest-or-align example",
    category="custom dynamics",
    question="How do I write a cue of my own and combine it with a built-in one?",
    concepts=("custom interaction", "alignment", "rest channels"),
    source_path="lgca/examples/custom_rest_or_align.py",
    source="BioLGCA.ipynb custom interaction rule",
)


@reorientation_term(coupling="rest", name="custom_rest_or_align.rest_with_neighbors")
def rest_with_neighbors(state):
    """Cells rest next to resting cells: a cell at rest scores the number of resting cells around its node."""
    resting = state.counts[..., state.velocitychannels:]  # shape: dims + (species, rest channels)
    return state.neighbor_sum(resting.sum(axis=(-2, -1)))


@stack(kind="reorientation", families=("classical", "nove", "ib", "nove_ib"), name="custom.rest_or_align")
def rest_or_align(state, beta=2.0, alpha=2.0):
    """Cells align with their neighbours or rest next to resting cells.

    Parameters
    ----------
    beta : float
        Sensitivity to the direction in which the neighbours move.
    alpha : float
        Sensitivity to the resting cells of the neighbouring nodes; negative
        values make cells next to them move.
    """
    return [ReorientationSpec(terms=[
        ReorientationTermSpec("polar_alignment", beta=beta),
        rest_with_neighbors(beta=alpha),
    ])]


def build_spec() -> ModelSpec:
    """Build the model specification for this example."""

    return ModelSpec(
        description=Description(
            title=INFO.title,
            details="Built-in alignment combined with a cue written for this example.",
            tags=("example", "custom-interaction", "alignment"),
        ),
        space=SpaceSpec(geometry="hex", dims=(50, 50), boundary="periodic"),
        state=StateSpec(density=0.1, restchannels=1),
        time=TimeSpec(steps=100, seed=112),
        dynamics=InteractionPipelineSpec(
            operators=[rest_or_align(beta=2.0, alpha=2.0)],
        ),
        analysis=AnalysisSpec(
            observers=[NodeRecorder(), DensityRecorder(), PopulationRecorder()],
        ),
    )


def run(steps: int | None = None, showprogress: bool = False):
    """Run this example and return a :class:`lgca.model.ModelRunResult`."""

    return run_spec(build_spec, steps=steps, showprogress=showprogress)


if __name__ == "__main__":
    main(run)
