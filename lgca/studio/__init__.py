"""biolgca Studio: build, run and explore models in a browser.

Start it with ``biolgca studio`` or from Python::

    from lgca.studio import launch

    launch(spec)  # a ModelSpec, a model file, or nothing for the first example

It needs tornado, which JupyterLab installs too: ``pip install "biolgca[gui]"``.
"""

from __future__ import annotations

from collections.abc import Sequence

__all__ = ["launch"]


def launch(model=None, *, port: int = 8765, host: str = "127.0.0.1", open_browser: bool = True, token: str | None = None,
           plugins: Sequence[str] = (), background: bool | None = None):
    """Start biolgca Studio, the graphical interface, and open it in the browser.

    Parameters
    ----------
    model : ModelSpec, str or Path, optional
        The model to open first: a specification, or a model or project file. Default: the first example.
    port : int, default=8765
        Where the server listens; if the port is taken, the next free one.
    host : str, default="127.0.0.1"
        The address of this computer that the server listens on. It answers only requests to
        ``localhost`` or ``127.0.0.1``; from another computer, use an SSH tunnel (the command is printed).
    open_browser : bool, default=True
        Open the page in the default browser, where there is one.
    token : str, optional
        The secret in the address. Default: the environment variable ``BIOLGCA_STUDIO_TOKEN``, else a new one.
    plugins : sequence of str, default=()
        Modules to import first, e.g. the module that registers your own rules (``"my_project.rules"``).
    background : bool, optional
        Whether to return at once and serve in a thread. Default: only where an event loop runs already, as
        in a notebook.

    Returns
    -------
    Running or None
        In the background, the running interface, with its address ``url`` and ``stop()``. Otherwise the
        function returns when the server is stopped with Ctrl+C.

    Examples
    --------
    >>> from lgca.studio import launch
    >>> studio = launch(background=True, open_browser=False)      # doctest: +SKIP
    >>> studio.url                                                # doctest: +SKIP
    'http://127.0.0.1:8765/?token=...'
    >>> studio.stop()                                             # doctest: +SKIP
    """
    import asyncio
    from importlib import import_module

    try:
        import tornado  # noqa: F401
    except ImportError as exc:
        raise ImportError('biolgca Studio needs tornado; install it with  pip install "biolgca[gui]"') from exc
    for module in plugins:
        import_module(module)
    from .server import Running, announce, has_display, serve

    if background is None:
        try:
            asyncio.get_running_loop()
            background = True
        except RuntimeError:
            background = False
    if not background:
        serve(model, port=port, host=host, open_browser=open_browser, token=token, plugins=plugins)
        return None
    running = Running(model, port=port, host=host, token=token, plugins=plugins).start()
    opened = open_browser and has_display()
    announce(running.url, running.port, opened)
    if opened:
        import webbrowser

        webbrowser.open(running.once())
    return running
