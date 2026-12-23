"""Multispecies birth-death example.

Two species compete for the room of a node. Species 0 divides faster (birth
rate 0.05) than species 1 (0.02); both die at rate 0.01. The capacity of 5
cells per node (``StateSpec.capacity``, the number of channels) is shared:
cells divide with probability ``rate * (1 - n / 5)``, where ``n`` counts the
cells of both species. At first both grow, and after 100 steps the faster
species has most of the cells (about 1500 of 1800). It then fills the nodes,
where the slow one dies faster than it divides: after 1000 steps a few cells of
species 1 are left (1 to 20 in ten runs with different seeds), and after about
1100 to 2100 steps it is extinct (competitive exclusion).
Change the rates to explore this: with equal rates both species persist for a
long time. Without the capacity (``capacity=None``) the species do not compete,
since each is limited only by its own channels, and they coexist.
"""

from __future__ import annotations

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
from lgca.pipeline import BirthDeathSpec, InteractionPipelineSpec
from lgca.simulation import DensityRecorder, PopulationRecorder


INFO = ExampleInfo(
    name="multispecies_birth_death",
    title="Multispecies birth-death example",
    category="population dynamics",
    question="How do different birth and death rates change competing populations?",
    concepts=("multispecies", "birth", "death"),
    source_path="lgca/examples/multispecies_birth_death.py",
    source="BioLGCA.ipynb population examples extended to multispecies LGCA",
)


def build_spec() -> ModelSpec:
    """Build the model specification for this example."""

    return ModelSpec(
        description=Description(
            title=INFO.title,
            details="Two species with different birth rates compete for the capacity of the nodes.",
            tags=("example", "multispecies", "birth-death"),
        ),
        space=SpaceSpec(geometry="square", dims=(50, 50), boundary="periodic"),
        state=StateSpec(density=0.2, restchannels=1, n_species=2, capacity=5),
        time=TimeSpec(steps=100, seed=104),
        dynamics=InteractionPipelineSpec(
            operators=[
                BirthDeathSpec(
                    name="birth_death",
                    parameters={"birth_rate": [0.05, 0.02], "death_rate": [0.01, 0.01]},
                )
            ],
        ),
        analysis=AnalysisSpec(
            observers=[DensityRecorder(), PopulationRecorder()],
        ),
    )


def run(steps: int | None = None, showprogress: bool = False):
    """Run this example and return a :class:`lgca.model.ModelRunResult`."""

    return run_spec(build_spec, steps=steps, showprogress=showprogress)


if __name__ == "__main__":
    main(run)
