"""Plotting and animation observers for LGCA simulations."""

from __future__ import annotations

import threading
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from .list_utils import _copy_arr_of_lists, get_arr_of_empty_lists
from .plot_data import resolve_animation_history
from .simulation import Observer, Schedule, _delete_later_files, _recorded_density

__all__ = [
    "AnimationObserver",
    "MovieObserver",
    "PlotSnapshotObserver",
    "animate",
    "plot",
]


# pyplot keeps one current figure per process: runs in threads (a sweep) must not draw at the same time
_RENDER_LOCK = threading.RLock()

_PLOT_METHODS = {
    "density": "plot_density",
    "density_cubes": "plot_density_cubes",
    "config": "plot_config",
    "configuration": "plot_config",
    "flux": "plot_flux",
    "flow": "plot_flow",
    "scalarfield": "plot_scalarfield",
}

_ANIMATION_METHODS = {
    "density": ("animate_density", "density_t"),
    "density_cubes": ("animate_density_cubes", "density_t"),
    "config": ("animate_config", "nodes_t"),
    "configuration": ("animate_config", "nodes_t"),
    "flux": ("animate_flux", "nodes_t"),
    "flow": ("animate_flow", "nodes_t"),
    "scalarfield": ("animate_scalarfield", "field_t"),
}


def plot(lgca, kind: str = "density", **kwargs):
    """Create one plot for the current state using the model's renderer."""

    method = _model_method(lgca, kind, _resolve_kind(kind, _PLOT_METHODS))
    return method(**kwargs)


def animate(lgca, kind: str = "density", data=None, steps=None, **kwargs):
    """Animate frames with paired simulation ``steps`` (dense if unspecified)."""

    method_name, data_argument = _resolve_animation(kind)
    method = _model_method(lgca, kind, method_name)
    channels = kwargs.pop("channels", slice(None)) if data_argument == "density_t" else slice(None)
    data, times = resolve_animation_history(lgca, data_argument, data, steps, channels)
    return method(**{data_argument: data}, steps=times, **kwargs)


class PlotSnapshotObserver(Observer):
    """Create static plot snapshots during a simulation run.

    ``kind="scalarfield"`` draws a field of the model, named by ``field=``, e.g.
    ``PlotSnapshotObserver(kind="scalarfield", field="oxygen")``. 1D models have no
    snapshots: their plots are kymographs of the whole run, drawn after it from
    recordings (e.g. ``result.lgca.plot_density()`` after a ``DensityRecorder``).

    The default file names hold the kind and the step only. Observers of one kind, e.g.
    for two fields or two species, therefore need a ``filename`` or ``output_dir`` each;
    a run in which they would overwrite each other's files is refused.

    Snapshots of 3D (cubic and Moore) models are rendered with Mayavi. When they
    are closed after saving (the default with `output_dir`), they are rendered
    offscreen without opening windows.
    """

    def __init__(
        self,
        kind: str = "density",
        schedule: Schedule | None = None,
        output_dir=None,
        filename: str = "{kind}_{step:05d}.png",
        close: bool | None = None,
        retain_results: bool = False,
        **plot_kwargs,
    ):
        super().__init__(schedule=schedule)
        self.kind = kind
        self.output_dir = None if output_dir is None else Path(output_dir)
        self.filename = filename
        self.retain_results = retain_results
        self.close = (output_dir is not None or not retain_results) if close is None else close
        self.plot_kwargs = plot_kwargs
        self.results = []
        self.paths = []
        self._path_steps = []  # the step of every path

    def setup(self, lgca, runner) -> None:
        if len(lgca.dims) == 1:
            raise ValueError("PlotSnapshotObserver draws the lattice at a step, but 1D models are drawn as "
                             "kymographs of the whole run: record the run (DensityRecorder, NodeRecorder for "
                             "the flux, FieldRecorder for a field) and plot after it, e.g. "
                             "result.lgca.plot_density()")
        method_name = _resolve_kind(self.kind, _PLOT_METHODS)
        _model_method(lgca, self.kind, method_name)
        if method_name == "plot_scalarfield":
            field = self.plot_kwargs.get("field")
            if field is None:
                raise ValueError("PlotSnapshotObserver(kind='scalarfield') needs field=, the name of the field "
                                 "to draw, e.g. field='oxygen'")
            if isinstance(field, str):
                _field_values(lgca, field)
        self._check_files(runner)
        self.results = []
        self.paths = []
        self._path_steps = []  # the step of every path
        if self.output_dir is not None:
            self.output_dir.mkdir(parents=True, exist_ok=True)

    def _check_files(self, runner) -> None:
        """Raise if another snapshot observer of the run writes a file of this one."""
        others = [observer for observer in getattr(runner, "observers", ())
                  if isinstance(observer, PlotSnapshotObserver) and observer is not self]
        if self.output_dir is None or not others:
            return
        files = self._files(runner.timesteps)
        for observer in others:
            shared = files & observer._files(runner.timesteps)
            if shared:
                raise ValueError(f"two PlotSnapshotObservers write the same file {min(shared)}; give each its own "
                                 "names, e.g. filename='oxygen_{step:05d}.png', or its own output_dir=")

    def _files(self, timesteps: int) -> set[Path]:
        """The files that this observer writes in a run of ``timesteps`` steps."""
        if self.output_dir is None:
            return set()
        folder = self.output_dir.resolve()
        return {folder / self.filename.format(kind=self.kind, step=step) for step in range(timesteps + 1)
                if self.schedule.should_run(step)}

    def on_step(self, lgca, step: int) -> None:
        kwargs = dict(self.plot_kwargs)
        if isinstance(kwargs.get("field"), str):  # the field's values at this step
            kwargs.setdefault("cbarlabel", kwargs["field"])
            kwargs["field"] = _field_values(lgca, kwargs["field"])
        with _RENDER_LOCK, _render_context(lgca, offscreen=self.close):
            result = plot(lgca, kind=self.kind, **kwargs)
            fig = _figure_from_result(result)
            if self.retain_results:
                self.results.append((step, result))

            if self.output_dir is not None:
                path = self.output_dir / self.filename.format(kind=self.kind, step=step)
                self.paths.append(path)  # before it is written: truncate also deletes half a file
                self._path_steps.append(step)
                _save_figure(fig, path)

            if self.close:
                _close_figure(fig)

    def truncate(self, lgca, step: int) -> None:
        self.results = [(at, result) for at, result in self.results if at <= step]
        _delete_later_files(self, step)


class AnimationObserver(Observer):
    """Collect simulation frames and build an animation at the end.

    For 2D models, :attr:`animation` is a Matplotlib animation. For 3D (cubic
    and Moore) models, the frames are rendered with Mayavi without blocking the
    run: with `save_path`, every frame is rendered offscreen, the movie is
    written and :attr:`animation` is its path; otherwise :attr:`animation` is a
    Mayavi ``Animator`` that plays after :func:`mayavi.mlab.show` is called.
    ``kind="scalarfield"`` animates the field named by ``field=``.
    1D models have no animations: plot the recorded run as a kymograph.
    """

    def __init__(
        self,
        kind: str = "density",
        schedule: Schedule | None = None,
        save_path=None,
        save_kwargs: dict | None = None,
        close: bool = False,
        field: str | None = None,
        **animation_kwargs,
    ):
        super().__init__(schedule=schedule)
        self.kind = kind
        self.field = field
        self.save_path = None if save_path is None else Path(save_path)
        self.save_kwargs = dict(save_kwargs or {})
        self.close = close
        self.animation_kwargs = animation_kwargs
        self.frames = []
        self.frame_steps = []
        self.animation = None

    def setup(self, lgca, runner) -> None:
        method_name, data_argument = _resolve_animation(self.kind)
        _model_method(lgca, self.kind, method_name)
        if data_argument == "field_t":
            if self.field is None:
                raise ValueError("AnimationObserver(kind='scalarfield') needs field=, the name of the field to "
                                 "animate, e.g. field='oxygen'")
            _field_values(lgca, self.field)
        elif self.field is not None:
            raise ValueError(f"field= names the field of kind='scalarfield', not of kind={self.kind!r}")
        if self.schedule.steps is not None and not any(step <= runner.timesteps for step in self.schedule.steps):
            raise ValueError("Animation schedule selects no frames in this run; "
                             f"include a local step between 0 and {runner.timesteps}")
        self.frames = []
        self.frame_steps = []
        self.animation = None

    def on_step(self, lgca, step: int) -> None:
        self.frames.append(_capture_frame(lgca, self.kind, self.animation_kwargs.get("channels", slice(None)),
                                          field=self.field))
        self.frame_steps.append(step)

    def truncate(self, lgca, step: int) -> None:
        count = sum(at <= step for at in self.frame_steps)
        self.frames, self.frame_steps = self.frames[:count], self.frame_steps[:count]

    def finalize(self, lgca, runner) -> None:
        if not self.frames:  # the run failed before the first frame
            return
        with _RENDER_LOCK:
            self._render(lgca)

    def _render(self, lgca) -> None:
        data = _frames_to_array(self.frames)
        kwargs = dict(self.animation_kwargs)
        if _resolve_animation(self.kind)[1] == "density_t":
            kwargs.pop("channels", None)  # Frame capture already selected the channels.
        if self.field is not None:
            kwargs.setdefault("cbarlabel", self.field)
        if _uses_mayavi(lgca):
            self.frames = []
            kwargs.setdefault("show", False)
            if self.save_path is not None:
                self.save_path.parent.mkdir(parents=True, exist_ok=True)
                kwargs.update(save_path=self.save_path, save_kwargs=self.save_kwargs)
            self.animation = animate(lgca, kind=self.kind, data=data, steps=self.frame_steps, **kwargs)
            return
        self.animation = animate(lgca, kind=self.kind, data=data, steps=self.frame_steps,
                                 **kwargs)
        self.frames = []
        if self.save_path is not None:
            self.save_path.parent.mkdir(parents=True, exist_ok=True)
            self.animation.save(str(self.save_path), **self.save_kwargs)
        if self.close:
            fig = getattr(self.animation, "_fig", None)
            if fig is not None:
                _close_figure(fig)


MovieObserver = AnimationObserver


def _resolve_kind(kind: str, mapping: dict[str, str]) -> str:
    key = kind.replace("_", "").lower()
    aliases = {name.replace("_", "").lower(): value for name, value in mapping.items()}
    try:
        return aliases[key]
    except KeyError as exc:
        valid = ", ".join(sorted(mapping))
        raise ValueError(f"Unknown plot kind {kind!r}. Use one of: {valid}.") from exc


def _resolve_animation(kind: str) -> tuple[str, str]:
    key = kind.replace("_", "").lower()
    aliases = {name.replace("_", "").lower(): value for name, value in _ANIMATION_METHODS.items()}
    try:
        return aliases[key]
    except KeyError as exc:
        valid = ", ".join(sorted(_ANIMATION_METHODS))
        raise ValueError(f"Unknown animation kind {kind!r}. Use one of: {valid}.") from exc


def _figure_from_result(result):
    try:
        return result[0]
    except (TypeError, IndexError) as exc:
        raise TypeError("Plot functions used with PlotSnapshotObserver must return a figure as their first item.") from exc


def _model_method(lgca, kind: str, method_name: str):
    method = getattr(lgca, method_name, None)
    if method is None:
        raise ValueError(f"{type(lgca).__name__} does not provide {kind!r} plots (no method {method_name}).")
    return method


def _uses_mayavi(lgca) -> bool:
    return getattr(lgca, "geometry", None) in {"cubic", "moore"}


def _render_context(lgca, offscreen: bool):
    if not _uses_mayavi(lgca):
        return nullcontext()
    from .mayavi_style import offscreen as mayavi_offscreen

    return mayavi_offscreen(offscreen)


def _is_matplotlib_figure(fig) -> bool:
    from matplotlib.figure import Figure

    return isinstance(fig, Figure)


def _save_figure(fig, path) -> None:
    if _is_matplotlib_figure(fig):
        fig.savefig(path)
    else:
        from .mayavi_style import save_figure

        save_figure(fig, path)


def _close_figure(fig) -> None:
    if _is_matplotlib_figure(fig):
        from matplotlib import pyplot as plt

        plt.close(fig)
    else:
        from .mayavi_style import mlab

        mlab.close(fig)


def _field_values(lgca, name):
    """The values of the field ``name`` of the model (``StateSpec.fields``) at the interior nodes."""
    from .plot_data import select_scalar_field

    if not isinstance(name, str) or not hasattr(lgca, name):
        raise ValueError(f"the model has no field {name!r}; declare it in StateSpec.fields")
    try:
        return select_scalar_field(lgca, getattr(lgca, name))
    except (IndexError, ValueError) as exc:
        raise ValueError(f"{name!r} is not a field with one value per node") from exc


def _capture_frame(lgca, kind: str, channels=slice(None), field=None):
    method_name, data_argument = _resolve_animation(kind)
    if data_argument == "field_t":
        return np.array(_field_values(lgca, field), dtype=float, copy=True)
    if data_argument == "density_t":
        if channels != slice(None):
            nodes = lgca.nodes[lgca.nonborder][..., channels]
            if nodes.dtype == object:
                nodes = lgca.length_checker(nodes)
            elif hasattr(lgca, "occupied"):
                nodes = nodes > 0
            return np.array(nodes.sum(-1), copy=True)
        return np.array(_recorded_density(lgca), copy=True)
    if data_argument == "nodes_t":
        nodes = lgca.nodes[lgca.nonborder]
        if lgca.nodes.dtype == object:
            return _copy_arr_of_lists(nodes)
        return np.array(nodes, copy=True)
    raise ValueError(f"Unsupported animation data source for {method_name!r}.")


def _frames_to_array(frames):
    if not frames:
        raise RuntimeError("Cannot build an animation without recorded frames.")
    first = frames[0]
    if getattr(first, "dtype", None) == object:
        arr = get_arr_of_empty_lists((len(frames),) + first.shape)
        for i, frame in enumerate(frames):
            arr[i, ...] = frame
        return arr
    return np.asarray(frames)
