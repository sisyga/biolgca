"""Warnings that point at the user's code instead of library internals."""

from __future__ import annotations

import contextlib
import os
import sys
import sysconfig
import threading
import warnings

_PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))


def _absolute(path):
    """The absolute path, also of //lib/python3.14 (sysconfig in Pyodide), where abspath keeps both slashes."""
    path = os.path.abspath(path)
    return "/" + path.lstrip("/") if os.sep == "/" else path


# lgca, the standard library and installed packages: frames there are not the user's code
# (the folder of os: where the standard library really is, also a zip file as in Pyodide, /lib/python314.zip)
_LIBRARY_DIRS = tuple({_absolute(path) for path in (
    _PACKAGE_DIR, os.path.dirname(os.__file__),
    *(sysconfig.get_paths().get(key) for key in ("stdlib", "platstdlib", "purelib", "platlib")))
    if path})

# packages also lie outside the folder that sysconfig names: pip install --user, a virtual environment on top of
# another one (uv run --with), packages of Debian and Ubuntu
_PACKAGE_FOLDERS = frozenset({"site-packages", "dist-packages"})


def raised_in_user_code(exc) -> bool:
    """Whether ``exc``, or an exception it was raised from, was raised by the user's own code.

    That is the innermost frame of its traceback: the user's rule, or a module given with ``--plugins``;
    lgca, the standard library and installed packages do not count (a missing module or a broken JSON
    file is reported in one line). Exceptions of a worker process arrive without their frames: a sweep
    marks them there (``_in_user_code``).
    """
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if getattr(exc, "_in_user_code", False):
            return True
        tb = exc.__traceback__
        while tb is not None and tb.tb_next is not None:
            tb = tb.tb_next
        if tb is not None and is_user_code(tb.tb_frame.f_code.co_filename):
            return True
        exc = exc.__cause__ or exc.__context__
    return False


def is_user_code(filename) -> bool:
    """Whether ``filename`` (of a frame) is the user's code: not lgca, the standard library or a package."""
    if filename.startswith("<"):  # <frozen importlib._bootstrap>, <string>
        return False
    path = _absolute(filename)
    if _PACKAGE_FOLDERS.intersection(path.split(os.sep)):
        return False
    return not any(path == root or path.startswith(root + os.sep) for root in _LIBRARY_DIRS)


_silence = threading.local()  # not warnings.catch_warnings, which would silence the models of other threads too


@contextlib.contextmanager
def silent():
    """No warnings of the library in this thread: for trying what a rule would do in a case that may never come."""
    before, _silence.on = is_silent(), True
    try:
        yield
    finally:
        _silence.on = before


def is_silent() -> bool:
    """Whether this runs within :func:`silent`."""
    return getattr(_silence, "on", False)


def is_error(category) -> bool:
    """Whether the warning filters turn every warning of ``category`` into an error now."""
    for action, message, filtered, module, lineno in warnings.filters:
        if issubclass(category, filtered) and message is None and module is None and not lineno:
            return action == "error"
    return False


def warn_user(message, category=UserWarning):
    """Warn and point at the first caller outside the lgca package."""
    if is_silent():
        return
    if sys.version_info >= (3, 12):
        warnings.warn(message, category, skip_file_prefixes=(_PACKAGE_DIR + os.sep,))
        return
    # Python 3.11 has no skip_file_prefixes: count the frames up to the first one outside the package.
    frame, stacklevel = sys._getframe(1), 2
    while frame is not None and os.path.abspath(frame.f_code.co_filename).startswith(_PACKAGE_DIR + os.sep):
        frame, stacklevel = frame.f_back, stacklevel + 1
    warnings.warn(message, category, stacklevel=stacklevel)
