"""Runs tests/gpu_test.py without pytest, in the page of Studio, where a real graphics card is at hand (gpu_page.js)."""

import contextlib
import inspect
import itertools
import sys
import time
import traceback
import types
import unittest.mock


class _Mark:
    def __getattr__(self, name):
        return lambda *args, **kwargs: (lambda function: function)

    def parametrize(self, names, values, **_):
        def mark(function):
            function.__dict__.setdefault("rows", []).append((
                [name.strip() for name in (names.split(",") if isinstance(names, str) else names)], [getattr(value, "values", value) for value in values]))
            return function
        return mark


def _raises(kind, match=None):
    @contextlib.contextmanager
    def manager():
        try:
            yield
        except kind:
            return
        raise AssertionError(f"no {kind}")
    return manager()


sys.modules["pytest"] = types.SimpleNamespace(
    mark=_Mark(), raises=_raises, skip=print, fixture=lambda *a, **k: (a[0] if a and callable(a[0]) else lambda f: f),
    importorskip=lambda name: None, param=lambda *values, **k: types.SimpleNamespace(values=values if len(values) > 1 else values[0]),
    warns=lambda *a, **k: contextlib.nullcontext(), approx=lambda value, **k: value)


class _Patch:
    def __init__(self):
        self.before = []

    def setattr(self, thing, name, value):
        self.before.append((thing, name, getattr(thing, name)))
        setattr(thing, name, value)

    def undo(self):
        for change in reversed(self.before):
            setattr(*change)


for _name in ("matplotlib", "matplotlib.pyplot"):  # tests/studio_test.py imports them; nothing here draws
    sys.modules.setdefault(_name, unittest.mock.MagicMock())


def main(only=""):
    sys.path.insert(0, "tests")
    import gpu_test

    passed, failed, start = 0, 0, time.perf_counter()
    for name, function in list(vars(gpu_test).items()):
        if not name.startswith("test_") or only not in name:
            continue
        choices = [[dict(zip(names, value if len(names) > 1 else (value,))) for value in values]
                   for names, values in getattr(function, "rows", [])]
        for own in itertools.product(*choices):
            given = {key: value for part in own for key, value in part.items()}
            patch = _Patch()
            if "monkeypatch" in inspect.signature(function).parameters:
                given["monkeypatch"] = patch
            try:
                function(**given)
                passed += 1
            except Exception as error:  # noqa: BLE001 - the others go on
                failed += 1
                where = traceback.extract_tb(error.__traceback__)[-1]
                print(f"FAILED {name} {given}: {type(error).__name__} {str(error)[:300]} ({where.name}:{where.lineno})")
            finally:
                patch.undo()
    print(f"{passed} passed, {failed} failed in {time.perf_counter() - start:.0f} s")
