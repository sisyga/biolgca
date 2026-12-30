"""Repeats a run of biolgca Studio, cell by cell: what the Python scripts call that Studio writes."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np

from .._warnings import warn_user
from ..fast import available
from ..model import ModelRunResult, RunData, build_model
from ..simulation import SimulationRunner

__all__ = ["core_version", "engine", "replay"]


def core_version() -> str | None:
    """The version of the compiled core, or None where it is missing."""
    if not available():
        return None
    import lgca_core

    return lgca_core.__version__


def engine(backend: str, core: str | None) -> str:
    """What runs the rules, in words."""
    return {"fast": f"the compiled core (lgca_core {core})", "gpu": "the graphics card"}.get(backend, f"NumPy {np.__version__}")


def replay(spec, *, backend: str = "numpy", core: str | None = None,
           changes: Iterable[tuple[int, Mapping[str, Any]]] = (), showprogress: bool = True) -> ModelRunResult:
    """Run a model as it ran in Studio, with what was changed on the way.

    Parameters
    ----------
    spec : ModelSpec
        The model as it was at the start of the run, with its seed and the number of steps.
    backend : {"numpy", "fast", "gpu"}, default="numpy"
        What ran it: NumPy, the compiled core or the graphics card. Their random numbers differ, so a seed repeats a run
        only with the same one; another graphics card may round differently.
    core : str, optional
        The version of the compiled core that ran it; another one gives a warning.
    changes : iterable of (int, mapping), default=()
        ``(step, change)``: made after ``step`` steps, in this order. A change maps paths of the dynamics to new
        values, as :meth:`CompiledModel.reconfigure <lgca.model.CompiledModel.reconfigure>` takes them, or is
        ``{"paint": {...}}``, the arguments of :func:`lgca.studio.brush.paint`, or ``{"backend": name}``.
    showprogress : bool, default=True
        Show a progress bar.

    Returns
    -------
    ModelRunResult
        As from :func:`~lgca.model.run_model`.
    """
    waiting = deque((int(step), dict(change)) for step, change in changes)
    if backend == "fast" or any(change.get("backend") == "fast" for _, change in waiting):
        _check_core(core)
    model = build_model(spec, backend=backend)
    analysis, steps = model.spec.analysis, int(model.spec.time.steps)
    observers = list(analysis.observers) if analysis is not None else []
    schedules = [getattr(observer, "schedule", None) for observer in observers]

    def change_after(step):
        while waiting and waiting[0][0] <= step:
            _change(model, waiting.popleft()[1])

    def step_function(_lgca, step, _runner):
        change_after(step - 1)
        # the core hands its cells over only where somebody reads them
        model.step(export=step == steps or bool(waiting) and waiting[0][0] == step
                   or any(schedule is None or schedule.should_run(step) for schedule in schedules))

    SimulationRunner(model.lgca, timesteps=steps, observers=observers, showprogress=showprogress,
                     step_function=step_function, context=model).run()
    change_after(steps)
    return ModelRunResult(lgca=model.lgca, spec=model.spec, context=model.context, pipeline=model.pipeline,
                          metadata=model.metadata, data=RunData.from_run(model.lgca, observers))


def _check_core(wanted) -> None:
    here = core_version()
    if here is None:
        raise ImportError(f"This run was made with {engine('fast', wanted)}, which is not installed on this computer, and "
                          "only the core repeats it. pip install \"biolgca[fast]\" installs it; or write backend=\"numpy\" in the "
                          "call of replay: this gives another run of the same model, with other random numbers.")
    if wanted is not None and here != wanted:
        warn_user(f"This run was made with lgca_core {wanted}; version {here}, which is installed here, may give another "
                  "run of the same model")


def _change(model, change) -> None:
    if model.backend is not None:
        model.backend.export()
    if "backend" in change:
        model.use_backend(change["backend"])
    elif "paint" in change:
        from .brush import paint

        paint(model, **change["paint"])
    else:
        model.reconfigure(change)
