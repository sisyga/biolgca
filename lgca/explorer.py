"""Explore a model live in a notebook: sliders for its parameters and a view that updates as it runs.

:func:`explore` shows a model of a :class:`~lgca.model.ModelSpec` running in a Jupyter notebook
(JupyterLab, Colab, VS Code), with play/pause, a step button, the number of steps per frame and a
choice of view: the density, the flux, or a field. A panel beside it plots the population, or other
measures, over time. 3D lattices are drawn in perspective, turned with a slider, or cut by a plane
that a slider moves through the lattice::

    import lgca

    explorer = lgca.explore(spec, {"beta": (0, 10), "density": (0.05, 1)})
    explorer  # the last line of a cell shows the controls

Sliders are named like the paths of :func:`lgca.study.vary`: full paths, or short names such as
``"beta"`` when only one place of the model has that name. A change of a parameter of the dynamics
applies to the running lattice, which keeps its cells, so you can watch the transition from one
regime to another. A change of the lattice, the state or the time (``density``, ``dims``,
``restchannels``, ``seed``), or of a parameter that gives the first cells a trait, builds the model
again from a new initial state. ``explorer.spec`` is
the model with the current values, ready for :func:`~lgca.model.run_model` or
:func:`~lgca.study.sweep`.
"""

from __future__ import annotations

import asyncio
import io
import re
import sys
import threading
import time
import weakref
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from typing import Any

import numpy as np

from ._warnings import warn_user
from .rules import StackOperator

__all__ = ["Explorer", "explore"]

_PLAYING: weakref.WeakSet = weakref.WeakSet()  # explorers whose model is running
# Pyodide (JupyterLite, Python in the browser) starts no threads: there play runs as a task of the event loop
_THREADS = sys.platform not in ("emscripten", "wasi")


def explore(spec, controls: Mapping[str, Any] | None = None, *, view: str = "density",
            measure: str | Sequence[str] | Mapping[str, Any] | None = "population", steps_per_frame: int = 1,
            interval: float = 0.1, window: int = 100, figsize: tuple[float, float] | None = None,
            slice: str | tuple[str, int] | None = None, resource_base: str | Path | None = None,
            trusted_paths: bool = False, backend: str = "numpy") -> Explorer:
    """Run a model live in a notebook, with sliders for some of its parameters.

    Parameters
    ----------
    spec : ModelSpec
        The model. Its observers and ``time.steps`` are not used: the model runs until paused.
    controls : mapping, optional
        Path or short name (as in :func:`lgca.study.vary`) -> control:

        - ``(min, max)`` or ``(min, max, step)``: a slider, of integers if all three are integers;
        - a list of values: a dropdown, e.g. ``{"geometry": ["square", "hex"]}``;
        - an ipywidgets widget with a ``value``, e.g. ``ipywidgets.FloatLogSlider(min=-3, max=0)``.

        Each control starts at the model's value (the parameter's default if the model leaves it out). One that
        cannot show it starts at another value and warns. Parameters of the dynamics change the running model;
        other values build it again.
    view : str, default="density"
        What the lattice panel shows first: ``"density"``, ``"density: species i"`` (several
        species), ``"flux"``, the name of a scalar field, or, in identity-based models, ``"mean <trait>"``,
        the mean trait of the cells at each node. A dropdown changes it. 1D lattices show the last
        ``window`` steps as a kymograph, time running down.

        3D lattices are drawn in perspective: the nodes with cells, coloured by the density or
        the mean trait; the nodes where a field lies in the upper half of its range; or the flux
        as arrows. A slider turns the lattice.
    measure : str, list of str, mapping or None, default="population"
        Quantities plotted over time beside the lattice, evaluated after every step:
        ``"population"``, the name of a scalar field (its mean), a trait of an identity-based model (its
        mean over the cells), or a mapping of labels to functions of the LGCA object that return a
        number. ``None`` shows the lattice only.
    steps_per_frame : int, default=1
        Model steps between two frames; a slider changes it.
    interval : float, default=0.1
        Shortest time between two frames, in seconds. Drawing a frame takes about 0.06-0.1 s.
    window : int, default=100
        Steps shown by the kymograph of a 1D lattice.
    figsize : (float, float), optional
        Size of the figure in inches.
    slice : {"x", "y", "z"} or (str, int), optional
        3D lattices: show the plane through the lattice normal to this axis instead of the
        perspective view, drawn like a square lattice, e.g. ``"z"`` for the middle plane
        ``z = lz // 2`` or ``("z", 3)`` for ``z = 3``. The flux shows its components in the plane.
        A dropdown switches between the perspective view and the planes, a slider moves the plane.
    resource_base : str or Path, optional
        The directory of a model file, against which the files it reads are found, e.g. the start state
        of a ``from_npz`` initializer. Without it, files are found as :func:`numpy.load` finds them. As
        in :func:`~lgca.model.build_model`.
    trusted_paths : bool, default=False
        Allow files outside ``resource_base``.
    backend : {"numpy", "fast", "auto"}, default="numpy"
        What runs the time steps, as in :func:`~lgca.model.build_model`: with ``"fast"`` or ``"auto"``, the
        compiled core, large lattices and many ``steps_per_frame`` stay fluent.
        ``explorer.model.backend.report()`` names the rules that it cannot run.

    Returns
    -------
    Explorer
        Shows its controls when it is the last line of a notebook cell (or with ``display``).

    Examples
    --------
    >>> from lgca.model import ModelSpec, SpaceSpec, StateSpec, TimeSpec
    >>> from lgca.pipeline import InteractionPipelineSpec
    >>> spec = ModelSpec(space=SpaceSpec(geometry="hex", dims=(30, 30)),
    ...                  state=StateSpec(density=0.2, restchannels=1), time=TimeSpec(seed=1),
    ...                  dynamics=InteractionPipelineSpec(operators=[
    ...                      {"name": "polar_alignment", "parameters": {"beta": 2.0}}]))
    >>> explorer = explore(spec, {"beta": (0.0, 5.0), "density": (0.05, 1.0)})
    >>> explorer.set(beta=4.0)  # as if the slider moved: the model keeps its cells
    >>> explorer.advance(10)
    >>> explorer.step, explorer.spec.dynamics.operators[0]["parameters"]["beta"]
    (10, 4.0)
    >>> explorer.close()
    """
    return Explorer(spec, controls, view=view, measure=measure, steps_per_frame=steps_per_frame,
                    interval=interval, window=window, figsize=figsize, slice=slice, resource_base=resource_base,
                    trusted_paths=trusted_paths, backend=backend)


@dataclass
class _Control:
    name: str
    path: str
    widget: Any
    live: bool  # a parameter of the dynamics, applied to the running model; others build a new one


class Explorer:
    """A model running live in a notebook; made by :func:`explore`.

    A model without a seed (``TimeSpec(seed=None)``, the default) starts from a
    new random state every time it is built: when the explorer is made, at
    :meth:`reset`, and when a control builds it again. The seed drawn for the
    run shown is in ``explorer.model.spec.time.seed``.

    Attributes
    ----------
    spec : ModelSpec
        The model with the current values of the controls: the explorer's own
        copy of the spec it was given, which later changes of that spec do not
        reach. Its operator objects are templates; the operators that run are
        ``explorer.model.pipeline.operators``.
    model : CompiledModel
        The running model; ``explorer.model.lgca`` is its LGCA object and
        ``explorer.model.spec`` its spec, with the seed of the run shown.
    step : int
        Steps since the model was last built.
    widget : ipywidgets.VBox
        The controls and the view.
    last_error : Exception or None
        The last error of the model that the explorer showed in its status
        line, with its traceback, e.g. ``raise explorer.last_error`` in the
        next cell; ``None`` after :meth:`reset`.
    """

    def __init__(self, spec, controls=None, *, view="density", measure="population", steps_per_frame=1,
                 interval=0.1, window=100, figsize=None, slice=None, resource_base=None, trusted_paths=False,
                 backend="numpy"):
        import ipywidgets as widgets

        from .model import ModelSpec, _resolve_backend

        if not isinstance(spec, ModelSpec):
            raise TypeError(f"explore takes a ModelSpec, got {type(spec).__name__}; models of get_lgca are "
                            "explored by writing them as a ModelSpec (tutorial 3)")
        if int(steps_per_frame) < 1:
            raise ValueError(f"steps_per_frame must be a positive integer, got {steps_per_frame!r}")
        if not interval >= 0:
            raise ValueError(f"interval must be a non-negative number of seconds, got {interval!r}")
        if int(window) < 2:
            raise ValueError(f"window must be at least 2 steps, got {window!r}")
        self.interval = float(interval)
        self.window = int(window)
        self.figsize = figsize
        # the files of the model, found as when the explorer was made: it builds the model again later
        self._resources = ({"resource_base": Path.cwd(), "trusted_paths": True} if resource_base is None
                           else {"resource_base": Path(resource_base).resolve(), "trusted_paths": bool(trusted_paths)})
        self._backend = _resolve_backend(backend)
        self._measures = _measures(measure, spec)
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread = None  # what plays: a thread, or an asyncio task where there are no threads
        self._quiet = False  # set while the explorer itself moves a widget

        from .study import _column_names, _overlap

        self._controls = [_control(spec, name, value, self._resources) for name, value in (controls or {}).items()]
        paths = [control.path for control in self._controls]
        overlap = _overlap(spec, paths)
        if overlap is not None:
            first, second = (self._controls[index].name for index in overlap)
            raise ValueError(f"the controls {first!r} and {second!r} set the same place of the model, or one "
                             "sets a part of the other; give each place one control")
        labels = _column_names(paths)
        for control in self._controls:
            control.widget.description = labels[control.path]  # e.g. "chemotaxis.beta"
        values = {control.path: control.widget.value for control in self._controls}
        from .model import _owned_spec
        from .study import vary

        self.spec = _owned_spec(vary(spec, values))  # the caller's later changes do not reach it

        self._play = widgets.ToggleButton(value=False, description="Play", icon="play", tooltip="Run the model")
        self._next = widgets.Button(description="Step", icon="step-forward", tooltip="One frame")
        self._reset = widgets.Button(description="Reset", icon="undo", tooltip="Build the model again")
        self._speed = widgets.IntSlider(value=int(steps_per_frame), min=1, max=max(50, int(steps_per_frame)),
                                        description="steps/frame", continuous_update=False)
        self._label = widgets.Label()
        self._status = widgets.HTML()
        self._image = widgets.Image(format="png")
        self._view = widgets.Dropdown(description="view")
        # 3D lattices: the perspective view or a plane, its position, and the angle of the perspective view
        axis, position = _slice_option(slice)
        self._slice = widgets.Dropdown(options=["3D", "slice x", "slice y", "slice z"],
                                       value="3D" if axis is None else f"slice {axis}", description="show")
        self._position = widgets.IntSlider(min=0, max=0, description=axis or "z", continuous_update=False)
        self._plane_axis = None
        self._turn = widgets.IntSlider(value=-60, min=-180, max=180, step=5, description="turn",
                                       continuous_update=False)
        self._build()  # also fills the options of the view
        for control in self._controls:
            if control.live and _gives_initial_trait(self.model, control.path):
                control.live = False
                if control.widget.has_trait("continuous_update"):
                    control.widget.continuous_update = False
        if view not in self._view.options:
            raise ValueError(f"view {view!r} is not available for this model; choose one of "
                             f"{list(self._view.options)}")
        if axis is not None:
            if len(self.lgca.dims) != 3:
                raise ValueError(f"slice= cuts 3D lattices, not a {self.lgca.geometry!r} lattice")
            size = self.lgca.dims["xyz".index(axis)]
            if position is not None and not 0 <= position < size:
                raise ValueError(f"the {axis} = {position} plane lies outside the lattice (0 <= {axis} < {size})")
            self._position.value = size // 2 if position is None else position
        with self._lock:
            self._set_view(view)
        self._view.value = view

        self._play.observe(self._toggled, "value")
        self._next.on_click(lambda _: self._guarded(self.advance))
        self._reset.on_click(lambda _: self._guarded(self.reset))
        self._view.observe(lambda change: self._guarded(self._set_view, change["new"], draw=True), "value")
        self._slice.observe(lambda change: self._guarded(self._sliced), "value")
        self._position.observe(lambda change: self._guarded(self._redraw), "value")
        self._turn.observe(lambda change: self._guarded(self._redraw), "value")
        for control in self._controls:
            control.widget.observe(self._changed(control), "value")
        buttons = widgets.HBox([self._play, self._next, self._reset, self._speed, self._label])
        sliders = [control.widget for control in self._controls]
        views = widgets.HBox([self._view, self._slice, self._position, self._turn])
        self.widget = widgets.VBox([buttons, views, *sliders, self._image, self._status])
        self._draw()

    # ---------------------------------------------------------------- public

    @property
    def lgca(self):
        """The LGCA object of the running model."""
        return self.model.lgca

    def advance(self, steps: int | None = None) -> None:
        """Run ``steps`` model steps (default: the steps per frame) and draw the new frame."""
        steps = self._speed.value if steps is None else int(steps)
        try:
            with self._lock:
                for _ in range(steps):
                    self.model.step()  # a step that fails is rolled back: the model stays at self.step
                    self.step += 1
                    self._measure()
        except BaseException as exc:  # show the steps of the frame that were applied
            try:
                self._update_and_draw()
            except Exception as drawing:  # noqa: BLE001 - the error of the step is the one to see
                exc.add_note(f"Drawing the frame failed as well: {type(drawing).__name__}: {drawing}")
            raise
        self._update_and_draw()

    def _update_and_draw(self):
        with self._lock:
            self._update()
        self._draw()

    def set(self, **values) -> None:
        """Set controls by their names or labels, as if their sliders moved, e.g. ``explorer.set(beta=4.0)``.

        Names that are not Python identifiers go in a mapping: ``explorer.set(**{"chemotaxis.beta": 4.0})``.
        A value that a control cannot take, e.g. one outside the range of its slider, raises an error before
        any control moves. The values are then applied one after the other; one that the model rejects raises
        its error and leaves the values before it applied.
        """
        by_name = {control.name: control for control in self._controls}
        by_name.update({control.widget.description: control for control in self._controls})
        unknown = [name for name in values if name not in by_name]
        if unknown:
            raise KeyError(f"no control named {unknown}; the controls are {list(by_name)}")
        for name, value in values.items():
            if not self._takes(by_name[name].widget, value):
                raise ValueError(f"{name} = {value!r} lies outside its control")
        for name, value in values.items():
            self._error = None
            by_name[name].widget.value = value
            if self._error is not None:
                error, self._error = self._error, None
                raise error

    def _takes(self, widget, value) -> bool:
        """Whether ``widget`` can show ``value``: tried without the model, as sliders clamp and round values."""
        with self._lock:
            before, self._quiet = widget.value, True
            try:
                widget.value = value
                return _equal(widget.value, value)
            finally:
                widget.value = before
                self._quiet = False

    def play(self) -> None:
        """Run frames until :meth:`pause`; other explorers pause."""
        self._play.value = True

    def pause(self) -> None:
        """Stop after the current frame."""
        self._play.value = False

    def reset(self) -> None:
        """Build the model again from its initial state, with the current values.

        A model without a seed draws a new one, so it starts from another random state; build
        ``explorer.model.spec`` to repeat the run shown.
        """
        try:
            with self._lock:
                self._build()
        finally:  # also when a measure fails on the new model
            self._draw()

    def frame(self) -> bytes:
        """The current frame as PNG."""
        with self._lock:
            return self._render()

    def close(self) -> None:
        """Stop the model and close the widgets."""
        self.pause()
        self._join()
        self.widget.close()

    def _ipython_display_(self):
        from IPython.display import display

        display(self.widget)

    def __repr__(self):
        values = ", ".join(f"{control.widget.description}={control.widget.value!r}" for control in self._controls)
        return f"<Explorer at step {self.step}{': ' + values if values else ''}>"

    # ---------------------------------------------------------------- model

    def _build(self, model=None, measured=None):
        self.model = model if model is not None else _build_model(self.spec, self._resources)
        self.model.use_backend(self._backend)
        self.step = 0
        self._series = {label: [] for label in self._measures}
        self._scales = {}
        options = _views(self.model.lgca, self.spec)
        self._histories = ({view: np.full((self.window, self.model.lgca.dims[0]), np.nan) for view in options}
                           if len(self.model.lgca.dims) == 1 else {})
        self._steps = []
        self._changes = []
        self._error = self.last_error = None
        current = self._view.value if self._view.value in options else options[0]
        self._quiet, self._view.options, self._view.value, self._quiet = True, options, current, False
        self._fit_slice_controls()
        try:
            self._measure(measured)
        finally:  # a measure that fails leaves an explorer that shows the new model
            if hasattr(self, "_figure"):  # not while the explorer is made: the view is set afterwards
                self._set_view(current)

    def _apply(self, control, value):
        from .model import _normalize_and_validate_spec, _try_step
        from .study import vary

        spec = vary(self.spec, {control.path: value})  # the explorer's own: the parts not changed are shared
        with self._lock:
            if not control.live:
                model = _build_model(spec, self._resources)
                _try_step(model, model.spec)
                measured, error = self._evaluate(model.lgca)
                if error is not None:
                    raise error
                self.spec = spec
                self._build(model, measured)
                self._draw_locked()
                return
            # tried on a copy first: a rejected change leaves the running model as it was
            self.model.reconfigure({control.path: value})
            self.spec = _normalize_and_validate_spec(spec)
            self._changes.append(self.step)
            self._update()
            self._draw_locked()

    def _evaluate(self, lgca):
        """The values of the measures, NaN for one that raises, and the first error."""
        values, error = {}, None
        for label, function in self._measures.items():
            try:
                values[label] = float(function(lgca))
            except Exception as exc:  # noqa: BLE001 - raised once all lists have the entry of this step
                values[label], error = float("nan"), error or exc
        return values, error

    def _measure(self, measured=None):
        """Append the measures of the current state (``measured`` if known already) and its 1D views."""
        lgca = self.model.lgca
        values, error = self._evaluate(lgca) if measured is None else (measured, None)
        self._steps.append(self.step)
        for label, value in values.items():
            self._series[label].append(value)
        for view, history in self._histories.items():  # 1D: every view, so that switching keeps them
            history[:] = np.roll(history, -1, axis=0)
            history[-1] = _values(lgca, view)
        if error is not None:
            raise error

    # ---------------------------------------------------------------- widgets

    def _changed(self, control):
        def callback(change):
            if self._quiet:
                return
            try:
                self._apply(control, change["new"])
                self._status.value = ""
            except Exception as exc:  # noqa: BLE001 - any error of the model: show it and put the control back
                self._error = self.last_error = exc
                self._status.value = _message(exc)
                self._quiet = True
                try:
                    control.widget.value = change["old"]
                finally:
                    self._quiet = False
        return callback

    def _guarded(self, function, *args, **kwargs):
        if self._quiet:
            return
        try:
            function(*args, **kwargs)
            self._status.value = ""
        except Exception as exc:  # noqa: BLE001 - shown in the widget, and kept with its traceback
            self.last_error = exc
            self._status.value = _message(exc)
            self.pause()

    def _toggled(self, change):
        self._play.description, self._play.icon = ("Pause", "pause") if change["new"] else ("Play", "play")
        if not change["new"]:
            self._stop.set()
            _PLAYING.discard(self)
            return
        for other in list(_PLAYING):  # one model runs at a time, also after a cell ran again
            if other is not self:
                other.pause()
        _PLAYING.add(self)
        self._join()
        self._stop.clear()
        if _THREADS:
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
        else:
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:  # Pyodide's loop runs on the browser's, also outside a coroutine
                loop = asyncio.get_event_loop()
            self._thread = loop.create_task(self._run_async())

    def _join(self):
        """Wait for the thread that played to end; a task of the event loop ends at its next frame."""
        if isinstance(self._thread, threading.Thread):
            self._thread.join()
        elif self._thread is not None and not self._thread.done():
            self._thread.cancel()  # a cell cannot wait for the loop that runs it; the frame in progress ends

    def _frame(self) -> bool:
        """One frame of play; False when it failed, which pauses and shows the error."""
        try:
            self.advance()
        except Exception as exc:  # noqa: BLE001 - shown in the widget and kept; play ends
            self.last_error = exc
            self._status.value = _message(exc)
            self._stop.set()
            self._play.value = False
            return False
        return True

    def _run(self):
        while not self._stop.is_set():
            start = time.perf_counter()
            if not self._frame():
                return
            self._stop.wait(max(self.interval - (time.perf_counter() - start), 0.0))

    async def _run_async(self):
        while not self._stop.is_set():
            start = time.perf_counter()
            if not self._frame():
                return
            # also with interval 0, so that the browser draws the frame and widget events come in
            await asyncio.sleep(max(self.interval - (time.perf_counter() - start), 0.0))

    # ---------------------------------------------------------------- drawing

    def _set_view(self, view, draw=False):
        with self._lock:
            lgca = self.model.lgca
            figure = _figure(self.figsize or _figsize(lgca, bool(self._measures)))
            grid = figure.add_gridspec(1, 2 if self._measures else 1, width_ratios=[1.3, 1][:1 + bool(self._measures)],
                                       wspace=0.45)
            if len(lgca.dims) < 3:
                panel = _Kymograph if len(lgca.dims) == 1 else _Lattice
            else:
                panel = _Space if self._slice.value == "3D" else _Slice
            axes = figure.add_subplot(grid[0], projection="3d" if panel is _Space else None)
            try:
                panel = panel(lgca, view, axes, self)
            finally:  # a figure that fails must not stay the current one of pyplot
                _release(figure)
            self._figure, self._panel = figure, panel
            self._series_axes = figure.add_subplot(grid[1]) if self._measures else None
            self._lines = {}
            if self._series_axes is not None:
                for label in self._measures:
                    (self._lines[label],) = self._series_axes.plot([], [], label=label)
                self._series_axes.set_xlabel("Time step $k$")
                if len(self._measures) > 1:
                    self._series_axes.legend(loc="upper left", frameon=False)
                else:
                    self._series_axes.set_ylabel(next(iter(self._measures)))
            self._update()
        if draw:
            self._draw()

    def _update(self):
        if self._panel.update(self) is False:
            self._set_view(self._panel.view)
            return
        self._label.value = f"step {self.step}"
        axes = self._series_axes
        if axes is None:
            return
        for label, line in self._lines.items():
            line.set_data(self._steps, self._series[label])
        for line in list(axes.lines)[len(self._lines):]:
            line.remove()
        for step in self._changes:
            axes.axvline(step, color="0.6", linestyle=":", linewidth=1)
        axes.relim()
        axes.autoscale_view()
        axes.set_xlim(0, max(self.step, 1))

    def _redraw(self):
        """Draw the current state again, e.g. after the plane or the angle changed."""
        with self._lock:
            self._update()
            self._draw_locked()

    def _sliced(self):
        """Switch between the perspective view and a plane of a 3D lattice."""
        with self._lock:
            self._fit_slice_controls()
            self._set_view(self._view.value)
            self._draw_locked()

    def _fit_slice_controls(self):
        """Show the controls of 3D lattices for the current choice; the plane stays inside the lattice."""
        dims = self.model.lgca.dims
        three_d = len(dims) == 3
        sliced = three_d and self._slice.value != "3D"
        self._slice.layout.display = None if three_d else "none"
        self._position.layout.display = None if sliced else "none"
        self._turn.layout.display = None if three_d and not sliced else "none"
        if sliced:
            axis = self._slice.value[-1]
            size = dims["xyz".index(axis)]
            self._quiet = True
            try:
                self._position.max = size - 1  # moves the plane inside a smaller lattice
                if axis != self._plane_axis:  # a new axis starts in the middle
                    self._position.value = size // 2
                    self._position.description = axis
            finally:
                self._quiet = False
            self._plane_axis = axis

    def _render(self):
        buffer = io.BytesIO()
        self._figure.savefig(buffer, format="png", dpi=80)
        return buffer.getvalue()

    def _draw(self):
        with self._lock:
            self._draw_locked()

    def _draw_locked(self):
        self._image.value = self._render()


# -------------------------------------------------------------------- panels

class _Lattice:
    """The density, flux, a field or a mean trait on a square or hexagonal lattice."""

    def __init__(self, lgca, view, axes, explorer):
        self.view = view
        self.scales = explorer._scales  # tops of the density scales, kept when the figure is drawn again
        kind, index = _kind(view, lgca)
        plotter = self._plotter(lgca, explorer)
        if kind == "density":
            density = self._density(lgca, index)
            self.vmax = self.scales[view] = max(self.scales.get(view) or _density_scale(lgca, index),
                                                int(np.ceil(density.max())))
            label = "Cells $n$" if index is None else f"Cells of species {index}"
            _, self.artist, self.mappable = plotter.plot_density(density=density, ax=axes, vmax=self.vmax,
                                                                 tight_layout=False, cbarlabel=label)
        elif kind == "flux":
            _, self.artist, self.mappable = plotter.plot_flux(ax=axes, tight_layout=False)
        else:  # a field, or the mean trait of the cells at each node (clear where there are none)
            values = self._scalar(lgca, kind, index)
            label, cmap = (index, "cividis") if kind == "field" else (f"mean {index}", "viridis")
            _, self.artist, self.mappable = plotter.plot_scalarfield(values, ax=axes, tight_layout=False, cmap=cmap,
                                                                     cbarlabel=label, mask=np.isnan(values),
                                                                     **_limits(values))

    def update(self, explorer):
        """Show the current state; False if the figure must be drawn again."""
        lgca = explorer.model.lgca
        kind, index = _kind(self.view, lgca)
        if kind == "density":
            values = self._density(lgca, index)
            if values.max() > self.vmax:  # more cells than the colour scale has colours
                self.scales[self.view] = max(2 * self.vmax, int(np.ceil(values.max())))
                return False
            self._show(values)
        elif kind == "flux":
            self.artist.set(facecolor=_direction_colours(*self._flux(lgca), self.mappable))
        else:
            values = self._scalar(lgca, kind, index)
            self.mappable.set_clim(**_limits(values))
            self._show(values)

    def _show(self, values):
        if hasattr(self.artist, "set_data"):
            self.artist.set_data(values.T)
        else:
            self.artist.set(facecolor=self.mappable.to_rgba(values.ravel()))

    # What is drawn and with which lattice; a plane of a 3D lattice (_Slice) replaces them.

    def _plotter(self, lgca, explorer):
        return lgca

    def _density(self, lgca, index):
        return _density(lgca, index)

    def _scalar(self, lgca, kind, index):
        return _scalar(lgca, kind, index)

    def _flux(self, lgca):
        """The two components of the flux and the number of cells at each node."""
        counts = _channel_counts(lgca)
        jx, jy = np.moveaxis(lgca.calc_flux(counts), -1, 0)
        return jx, jy, counts.sum(-1)


class _Slice(_Lattice):
    """One plane of a 3D lattice, drawn like a square lattice; the flux shows its components in the plane."""

    def __init__(self, lgca, view, axes, explorer):
        self.axis = "xyz".index(explorer._slice.value[-1])
        self.position = explorer._position
        self.axes = axes
        super().__init__(lgca, view, axes, explorer)
        first, second = (name for i, name in enumerate("xyz") if i != self.axis)
        axes.set_xlabel(f"${first}$")
        axes.set_ylabel(f"${second}$")

    def update(self, explorer):
        self.axes.set_title(f"${'xyz'[self.axis]} = {self.position.value}$")
        return super().update(explorer)

    def _plane(self, values):
        return np.take(values, self.position.value, axis=self.axis)

    def _plotter(self, lgca, explorer):
        shape = tuple(size for i, size in enumerate(lgca.dims) if i != self.axis)
        planes = explorer.__dict__.setdefault("_planes", {})
        if shape not in planes:
            planes[shape] = _plane_lattice(shape)
        return planes[shape]

    def _density(self, lgca, index):
        return self._plane(_density(lgca, index))

    def _scalar(self, lgca, kind, index):
        return self._plane(_scalar(lgca, kind, index))

    def _flux(self, lgca):
        counts = _channel_counts(lgca)
        flux = self._plane(lgca.calc_flux(counts.astype(float)))
        first, second = (i for i in range(3) if i != self.axis)
        return flux[..., first], flux[..., second], self._plane(counts.sum(-1))


class _Space:
    """A 3D lattice in perspective: the nodes with cells, where a field is high, or the flux as arrows."""

    ELEVATION = 25

    def __init__(self, lgca, view, axes, explorer):
        from matplotlib import colors
        from matplotlib import pyplot as plt
        from matplotlib.ticker import MaxNLocator

        from .plots import count_norm

        self.view = view
        self.axes = axes
        self.scales = explorer._scales
        self.kind, self.index = _kind(view, lgca)
        self.artist = None
        dims = lgca.dims
        axes.set(xlim=(-0.5, dims[0] - 0.5), ylim=(-0.5, dims[1] - 0.5), zlim=(-0.5, dims[2] - 0.5),
                 xlabel="$x$", ylabel="$y$", zlabel="$z$")
        axes.set_box_aspect(dims, zoom=1.25)
        for axis in (axes.xaxis, axes.yaxis, axes.zaxis):
            axis.set_major_locator(MaxNLocator(4, integer=True))
        axes.tick_params(labelsize="small", pad=0)
        self.marker = (130 / max(dims)) ** 2  # markers of neighbouring nodes about touch
        self.mappable = None
        if self.kind == "density":
            density = _density(lgca, self.index)
            self.vmax = self.scales[view] = max(self.scales.get(view) or _density_scale(lgca, self.index),
                                                int(np.ceil(density.max())))
            # the colours of the square lattice: one per number of cells
            cmap = plt.get_cmap("viridis")
            self.mappable = plt.cm.ScalarMappable(norm=count_norm(self.vmax, cmap.N), cmap=cmap)
            colorbar = axes.figure.colorbar(self.mappable, ax=axes, shrink=0.7, pad=0.18)
            numbers = np.arange(1, self.vmax + 1, max(1, int(np.ceil(self.vmax / 8))))
            colorbar.set_ticks(numbers + 0.5 if self.vmax > 1 else numbers, labels=numbers)
            colorbar.set_label("Cells $n$" if self.index is None else f"Cells of species {self.index}")
        elif self.kind == "flux":
            # arrows keep their scale: the largest flux a node can have with volume exclusion, else the current one
            self.scale = 0.9 / lgca._max_node_flux() if _volume_exclusion(lgca) else None
        else:
            cmap = "cividis" if self.kind == "field" else "viridis"
            self.mappable = plt.cm.ScalarMappable(norm=colors.Normalize(), cmap=cmap)
            self.mappable.set_clim(**_limits(_scalar(lgca, self.kind, self.index)))
            colorbar = axes.figure.colorbar(self.mappable, ax=axes, shrink=0.7, pad=0.18)
            colorbar.set_label(self.index if self.kind == "field" else f"mean {self.index}")

    def update(self, explorer):
        """Show the current state; False if the figure must be drawn again."""
        lgca = explorer.model.lgca
        self.axes.view_init(elev=self.ELEVATION, azim=explorer._turn.value)
        if self.artist is not None:
            self.artist.remove()
            self.artist = None
        if self.kind == "flux":
            counts = _channel_counts(lgca).astype(float)
            flux = lgca.calc_flux(counts)
            moving = np.linalg.norm(flux, axis=-1) > 1e-9
            largest = float(np.linalg.norm(flux, axis=-1).max(initial=0))
            scale = self.scale or (0.9 / largest if largest > 0 else 1.0)
            if moving.any():
                self.artist = self.axes.quiver(*np.nonzero(moving), *np.moveaxis(scale * flux[moving], -1, 0),
                                               pivot="middle", color="0.2", linewidth=1.1, arrow_length_ratio=0.35)
            return None
        if self.kind == "density":
            values = _density(lgca, self.index)
            if values.max() > self.vmax:  # more cells than the colour scale has colours
                self.scales[self.view] = max(2 * self.vmax, int(np.ceil(values.max())))
                return False
            shown = values > 0
        else:
            values = _scalar(lgca, self.kind, self.index)
            limits = _limits(values)
            self.mappable.set_clim(**limits)
            if self.kind == "field":  # a field has a value everywhere: show where it is high
                low, high = float(np.nanmin(values)), float(np.nanmax(values))
                if high > low:
                    shown = values >= (low + high) / 2
                    self.axes.set_title(f"{self.index} in the upper half of its range", fontsize="medium")
                else:
                    shown = np.zeros(values.shape, dtype=bool)
                    self.axes.set_title(f"{self.index} = {low:.3g} everywhere", fontsize="medium")
            else:
                shown = np.isfinite(values)  # the nodes with cells
        if shown.any():
            self.artist = self.axes.scatter(*np.nonzero(shown), c=values[shown], s=self.marker,
                                            cmap=self.mappable.get_cmap(), norm=self.mappable.norm, linewidths=0)
        return None


class _Kymograph:
    """The last steps of a 1D lattice, time running down."""

    def __init__(self, lgca, view, axes, explorer):
        from .plots import colorbar_axes

        self.view = view
        self.axes = axes
        self.kind, index = _kind(view, lgca)
        self.history = explorer._histories[view]
        cmap = {"density": "hot_r", "flux": "RdBu_r", "trait": "viridis"}.get(self.kind, "cividis")
        self.image = axes.imshow(self.history, aspect="auto", interpolation="nearest", cmap=cmap)
        label = {"density": "Cells $n$" if index is None else f"Cells of species {index}",
                 "flux": "Flux $j_x$", "trait": f"mean {index}"}.get(self.kind, index)
        colorbar = axes.figure.colorbar(self.image, cax=colorbar_axes(axes))
        colorbar.set_label(label)
        axes.set_xlabel("$x$")
        axes.set_ylabel("Time step $k$")
        self.scale = _density_scale(lgca, index) if self.kind == "density" else None

    def update(self, explorer):
        rows, size = self.history.shape
        last = explorer.step
        top = last - rows + 1
        self.image.set_data(self.history)
        self.image.set_extent((-0.5, size - 0.5, last + 0.5, top - 0.5))
        self.axes.set_ylim(last + 0.5, max(top, 0) - 0.5)
        seen = self.history[max(rows - 1 - last, 0):]
        if self.kind == "density":
            self.scale = max(self.scale, float(np.nanmax(seen)))
            self.image.set_clim(0, self.scale)
        elif self.kind == "flux":
            largest = float(np.nanmax(np.abs(seen))) or 1.0
            self.image.set_clim(-largest, largest)
        else:
            self.image.set_clim(**_limits(seen))


# -------------------------------------------------------------------- helpers

def _control(spec, name, control, resources):
    import ipywidgets as widgets
    from traitlets import TraitError

    from .study import resolve_path

    path = resolve_path(spec, name)
    starts = _start_values(spec, path, resources)
    live = path.startswith("dynamics.")
    if isinstance(control, widgets.ValueWidget):
        widget = control
        for value in starts:
            if value is None:
                continue
            try:
                widget.value = value
            except (TraitError, TypeError, ValueError):  # e.g. not an option of a dropdown
                continue
            if _equal(widget.value, value):
                break
    elif isinstance(control, list):
        if not control:
            raise ValueError(f"the control of {name!r} lists no values")
        # (label, value) pairs: a tuple such as dims would otherwise be read as one
        widget = widgets.Dropdown(options=[(str(option), option) for option in control],
                                  value=next((option for option in control if _is_one_of(option, starts)), control[0]))
    elif isinstance(control, tuple) and len(control) in (2, 3) and all(
            isinstance(bound, Real) and not isinstance(bound, bool) for bound in control):
        low, high, *step = control
        if not low < high:
            raise ValueError(f"the range of {name!r} must have min < max, got {control!r}")
        if all(isinstance(bound, (int, np.integer)) for bound in control):
            widget = widgets.IntSlider(min=low, max=high, step=step[0] if step else 1)
        else:
            widget = widgets.FloatSlider(min=low, max=high, step=step[0] if step else (high - low) / 100,
                                         readout_format=".3g")
        for value in starts:
            if isinstance(value, Real) and not isinstance(value, bool):
                widget.value = value
    else:
        raise TypeError(f"the control of {name!r} must be (min, max), (min, max, step), a list of values or an "
                        f"ipywidgets widget, got {control!r}")
    # a model without a seed draws one for every run: any seed shows one of its runs
    if not _is_one_of(widget.value, starts) and not (path == "time.seed" and starts == [None]):
        warn_user(f"{name} = {starts[0]!r} lies outside its control; the explorer starts at {widget.value!r}")
    if widget.has_trait("continuous_update"):
        widget.continuous_update = live  # dragging a slider would build the model at every position
    if widget.has_trait("style") and hasattr(widget.style, "description_width"):
        widget.style.description_width = "initial"
    return _Control(name=name, path=path, widget=widget, live=live)


def _gives_initial_trait(model, path) -> bool:
    """Whether the parameter at ``path`` gives the first cells a trait, which the living cells would keep."""
    match = re.fullmatch(r"dynamics\.operators\[(\d+)\]\.parameters\.(\w+)", path)
    operator = model.pipeline.operators[int(match[1])] if match else None
    return (model.spec.state.identity_based and isinstance(operator, StackOperator)
            and match[2] in operator.initial_traits())


def _start_values(spec, path, resources) -> list:
    """The model's value at ``path``, followed by the other ways to write it: the aliases of a geometry or
    boundary, and ``dims`` as a tuple or, if all are equal, as a number."""
    from .base import normalize_dims
    from .model import _BOUNDARY_ALIASES, _GEOMETRY_ALIASES, build_model

    value = _value_at(spec, path)
    aliases = {"space.geometry": _GEOMETRY_ALIASES, "space.boundary": _BOUNDARY_ALIASES}.get(path)
    if aliases is not None and isinstance(value, str):
        return [value, *(name for name, meaning in aliases.items() if meaning == aliases.get(value.lower()))]
    if path == "space.dims" and value is not None:
        dimension = {"lin": 1, "square": 2, "hex": 2}.get(_GEOMETRY_ALIASES.get(str(spec.space.geometry).lower()), 3)
        sizes = tuple(normalize_dims(value, dimension))
        return [value, sizes] + ([sizes[0]] if len(set(sizes)) == 1 else [])
    if path == "state.capacity" and value is None and not spec.state.volume_exclusion:
        return [build_model(spec, **resources).lgca.capacity]  # its default, one cell per channel
    return [value]


def _equal(first, second) -> bool:
    if any(isinstance(value, (list, tuple, np.ndarray)) for value in (first, second)):
        return np.array_equal(first, second)
    return bool(first == second)


def _is_one_of(value, values) -> bool:
    return any(_equal(value, other) for other in values)


def _build_model(spec, resources):
    """The model of the explorer's own ``spec`` (a copy of the caller's), which the model keeps as it is: a
    second copy of large initial states would only take memory."""
    from .model import _build_owned_model, _normalize_and_validate_spec

    return _build_owned_model(_normalize_and_validate_spec(spec), **resources)


def _value_at(spec, path):
    from .study import _get, _tokens

    return _get(spec, _tokens(path))


def _measures(measure, spec) -> dict[str, Callable]:
    from .simulation import _total_population

    if measure is None:
        return {}
    if isinstance(measure, str):
        measure = [measure]
    if isinstance(measure, Mapping):
        for label, function in measure.items():
            if not callable(function):
                raise TypeError(f"measure {label!r} must be a function of the LGCA object, got {function!r}")
        return dict(measure)
    fields = spec.state.fields or {}
    functions = {}
    for name in measure:
        if name == "population":
            functions[name] = _total_population
        elif name in fields:
            functions[f"mean {name}"] = lambda lgca, name=name: _field_mean(lgca, name)
        elif spec.state.identity_based:  # a trait; an unknown one fails when the model is built
            functions[f"mean {name}"] = lambda lgca, name=name: _cells_mean(lgca, name)
        else:
            raise ValueError(f"unknown measure {name!r}; give 'population', a field "
                             f"({', '.join(map(repr, fields)) or 'the model has none'}), a trait of an "
                             "identity-based model, or a mapping of labels to functions of the LGCA object")
    return functions


def _field_mean(lgca, name):
    """Mean of a scalar field; a vector field fails at the first measurement, when the model is built."""
    if np.ndim(getattr(lgca, name)) != len(lgca.dims):
        raise ValueError(f"measure {name!r} is a vector field, which has no one mean; measure a scalar field "
                         "or give a function, e.g. {'mean speed': lambda lgca: ...}")
    return float(np.mean(_field(lgca, name)))


def _cells_mean(lgca, name):
    """Mean trait of all cells; NaN without cells."""
    from .lattice_state import LatticeState

    cells = LatticeState(lgca).cells
    if name not in cells.traits:
        raise KeyError(f"the cells have no trait {name!r}; their traits are {list(cells.traits)}")
    values = np.asarray(cells[name], dtype=float)
    return float(values.mean()) if len(values) else float("nan")


def _views(lgca, spec):
    views = ["density"]
    n_species = 1 if spec.state.identity_based else int(spec.state.n_species)
    if n_species > 1:
        views += [f"density: species {index}" for index in range(n_species)]
    views.append("flux")
    views += [name for name in (spec.state.fields or {})
              if np.ndim(getattr(lgca, name)) == len(lgca.dims)]
    if spec.state.identity_based:  # e.g. "mean kappa": the mean trait of the cells at each node
        from .lattice_state import LatticeState

        views += [f"mean {name}" for name in LatticeState(lgca).cells.traits if name != "family"]
    return views


def _kind(view, lgca):
    if view == "density" or view == "flux":
        return view, None
    if view.startswith("density: species "):
        return "density", int(view.rsplit(" ", 1)[1])
    if view.startswith("mean ") and view[5:] in getattr(lgca, "props", {}):
        return "trait", view[5:]
    return "field", view


def _values(lgca, view):
    """One value per node for a view of a 1D lattice."""
    kind, index = _kind(view, lgca)
    if kind == "density":
        return _density(lgca, index)
    if kind == "flux":
        return lgca.calc_flux(_channel_counts(lgca).astype(float))[..., 0]
    return _scalar(lgca, kind, index)


def _channel_counts(lgca):
    """Cells per channel of the interior nodes.

    Identity-based models without volume exclusion hold them without label lists; reading
    ``lgca.nodes`` would build the lists and change the order of the cells in later steps.
    """
    populations = getattr(lgca, "_channel_populations", None)
    nodes = populations() if populations is not None else lgca.nodes
    return lgca._channel_counts(nodes[lgca.nonborder])


def _density(lgca, species=None):
    if species is None:
        return np.asarray(lgca.cell_density[lgca.nonborder])
    return np.asarray(lgca.species_density[lgca.nonborder][..., species])


def _density_scale(lgca, species=None):
    """Top of the colour scale: the channels (volume exclusion) or the capacity, and the current density."""
    capacity = getattr(lgca, "capacity", None)
    if species is None and capacity is not None and not _volume_exclusion(lgca):
        scale = capacity
    elif species is None and hasattr(lgca, "species_density"):
        scale = lgca.K * lgca.species_density.shape[-1]
    else:
        scale = lgca.K
    return max(int(np.ceil(scale)), int(np.ceil(_density(lgca, species).max())), 1)


def _volume_exclusion(lgca):
    from .nove_base import NoVE_LGCA_base

    return not isinstance(lgca, NoVE_LGCA_base)


def _scalar(lgca, kind, name):
    """The values of a field, or the mean trait of the cells at each node (NaN where there are none)."""
    if kind == "trait":
        from .plot_data import mean_trait

        return mean_trait(lgca, name)
    return _field(lgca, name)


def _field(lgca, name):
    from .plot_data import select_scalar_field

    return np.asarray(select_scalar_field(lgca, getattr(lgca, name)), dtype=float)


def _limits(values):
    if not np.isfinite(values).any():  # e.g. a trait without cells
        return {"vmin": 0.0, "vmax": 1.0}
    low, high = float(np.nanmin(values)), float(np.nanmax(values))
    if not high > low:
        high = low + (abs(low) or 1.0) * 1e-3
    return {"vmin": low, "vmax": high}


def _direction_colours(jx, jy, density, mappable):
    """Colours of :meth:`plot_flux`: the direction of the flux, grey where it vanishes, clear where empty."""
    colours = mappable.to_rgba(np.angle(jx + 1j * jy, deg=True) % 360.)
    colours[..., -1] = np.sign(density)
    colours[(jx ** 2 + jy ** 2) < 1e-6, :3] = 0.5
    return colours.reshape(-1, 4)


def _slice_option(option):
    """The axis and position of ``slice=`` ("z" or ("z", 3)); (None, None) for the perspective view."""
    if option is None:
        return None, None
    axis, position = option, None
    if isinstance(option, (tuple, list)) and len(option) == 2:
        axis, position = option
    if axis not in ("x", "y", "z") or not (position is None or isinstance(position, (int, np.integer))):
        raise ValueError(f"slice must be 'x', 'y' or 'z', or an axis and a node such as ('z', 3), got {option!r}")
    return axis, None if position is None else int(position)


def _plane_lattice(shape):
    """A square lattice of the shape of a plane, which draws the planes of a 3D lattice."""
    from .lgca_square import LGCA_Square

    return LGCA_Square(dims=shape, density=0, restchannels=0)


def _figure(figsize):
    """A figure that is drawn into the widget, not shown by the notebook or in a window.

    The plots of 2D lattices make their axes current in pyplot. For a figure without a manager this fails
    (matplotlib < 3.11) or opens a window of the backend, e.g. of TkAgg, perhaps in the thread that plays the
    model. This manager has no window; :func:`_release` takes the figure out of pyplot again.
    """
    from matplotlib.backend_bases import FigureManagerBase
    from matplotlib.figure import Figure

    figure = Figure(figsize=figsize)
    FigureManagerBase(figure.canvas, -id(figure))  # a number that no figure of pyplot has
    return figure


def _release(figure):
    """Take ``figure`` out of pyplot, which the plots of 2D lattices put it in (they make their axes current)."""
    import matplotlib.pyplot as plt

    plt.close(figure)


def _figsize(lgca, series):
    if len(lgca.dims) == 1:
        return (9.5, 3.6) if series else (5.5, 3.6)
    return (10, 4.4) if series else (5.8, 4.4)


def _message(exc):
    from html import escape

    notes = "".join(f"<br>{escape(note)}" for note in getattr(exc, "__notes__", ()))  # e.g. it was rolled back
    return (f"<span style='color:#b00020'>{escape(type(exc).__name__)}: {escape(str(exc))}{notes}"
            "<br>(the explorer keeps it, with its traceback, in .last_error)</span>")
