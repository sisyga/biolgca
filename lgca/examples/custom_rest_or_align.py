"""Custom rest-or-align interaction example.

This ports the custom interaction rule from ``BioLGCA.ipynb`` into a
``ModelSpec`` example. It combines alignment with a local preference for rest
channels, so students can see where custom Python dynamics still fit.
"""

from __future__ import annotations

import numpy as np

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
from lgca.pipeline import InteractionPipelineSpec, _draw_occupations, _enumerates
from lgca.plugins import PluginInfo, ReorientationOperator
from lgca.simulation import DensityRecorder, NodeRecorder, PopulationRecorder


INFO = ExampleInfo(
    name="custom_rest_or_align",
    title="Custom rest-or-align example",
    category="custom dynamics",
    question="How can a notebook interaction rule become a reusable model spec?",
    concepts=("custom interaction", "alignment", "rest channels"),
    source_path="lgca/examples/custom_rest_or_align.py",
    source="BioLGCA.ipynb custom interaction rule",
)


def rest_or_align(lgca) -> None:
    """Reorient particles using alignment and local resting-channel support."""

    beta = float(lgca.interaction_params.get("beta", 2.0))
    alpha = float(lgca.interaction_params.get("alpha", 2.0))
    _apply_rest_or_align(lgca, beta=beta, alpha=alpha)


class RestOrAlignOperator(ReorientationOperator):
    """Portable operator for the custom rest-or-align example."""

    def __init__(self, info: PluginInfo, parameters=None):
        super().__init__(info=info, parameters=parameters)
        self.beta = 2.0
        self.alpha = 2.0

    def validate(self, context) -> None:
        if not context.spec.state.volume_exclusion:
            raise ValueError(f"{self.name} requires state.volume_exclusion=True")
        if context.spec.state.identity_based:
            raise ValueError(f"{self.name} does not support identity-based states")
        if context.spec.state.n_species != 1:
            raise ValueError(f"{self.name} does not support multispecies states")
        self.beta = float(self.parameters.get("beta", 2.0))
        self.alpha = float(self.parameters.get("alpha", 2.0))

    def apply(self, context, step: int) -> None:
        _apply_rest_or_align(context.lgca, beta=self.beta, alpha=self.alpha)

    def dependencies(self) -> set[str]:
        return {"boundary_nodes"}


def _apply_rest_or_align(lgca, *, beta: float, alpha: float) -> None:
    newnodes = lgca.nodes.copy()
    resting = lgca.nodes[..., lgca.velocitychannels :].sum(-1)
    resting = lgca.nb_sum(resting)
    flux = lgca.nb_sum(lgca.calc_flux(lgca.nodes))
    relevant = (lgca.cell_density[lgca.nonborder] > 0) & (
        lgca.cell_density[lgca.nonborder] < lgca.K
    )
    coords = [axis[relevant] for axis in lgca.nonborder]
    for coord in zip(*coords):
        n_particles = int(lgca.cell_density[coord])
        if not _enumerates(lgca.K, n_particles):  # too many states to list: draw from the score per channel
            channel_scores = np.append(beta * flux[coord] @ lgca.c,
                                       np.full(lgca.K - lgca.velocitychannels, alpha * resting[coord]))
            newnodes[coord] = _draw_occupations(channel_scores[None], n_particles, lgca.rng.random(1), lgca.rng)[0]
            continue
        permutations = lgca.get_permutations(n_particles)
        permutation_flux = lgca.get_flux_permutations(n_particles)
        n_rest = permutations[:, lgca.velocitychannels :].sum(-1)
        scores = (
            beta * np.einsum("i,ij", flux[coord], permutation_flux)
            + alpha * n_rest * resting[coord]
        )
        weights = np.exp(scores - scores.max()).cumsum()  # large scores would overflow
        index = np.searchsorted(weights, lgca.rng.random() * weights[-1])
        newnodes[coord] = permutations[index]

    lgca.nodes = newnodes


def build_spec() -> ModelSpec:
    """Build the model specification for this example."""

    return ModelSpec(
        description=Description(
            title=INFO.title,
            details="Notebook custom dynamics wrapped as a ModelSpec interaction operator.",
            tags=("example", "custom-interaction", "alignment"),
        ),
        space=SpaceSpec(geometry="hex", dims=(50, 50), boundary="periodic"),
        state=StateSpec(density=0.1, restchannels=1),
        time=TimeSpec(steps=100, seed=112),
        dynamics=InteractionPipelineSpec(
            operators=[
                {
                    "name": "custom.rest_or_align",
                    "parameters": {"beta": 2.0, "alpha": 2.0},
                }
            ],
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
