"""biolgca Studio: build, run and explore models in a browser.

Start it with ``biolgca studio`` or from Python::

    from lgca.studio import launch

    launch(spec)  # a ModelSpec, a model file, or nothing for the first example

It needs tornado, which JupyterLab installs too: ``pip install "biolgca[gui]"``.
"""

from __future__ import annotations

__all__ = ["launch"]


def launch(model=None, *, port: int = 8765, host: str = "127.0.0.1", open_browser: bool = True, token: str | None = None):
    """Start the interface and serve it until interrupted (Ctrl+C)."""
    from .server import serve

    serve(model, port=port, host=host, open_browser=open_browser, token=token)
