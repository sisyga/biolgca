"""What the functions of a rule use besides their arguments: globals, variables of enclosing functions, defaults.

A rule is recorded by calling it once, and the record is what runs in all steps. That is right only if the rule does
the same in every step: it must not count its calls, collect values in a list, or draw from a generator of its own.
:class:`Outside` finds what a function can reach outside its arguments. After the call, :meth:`Outside.changed` tells what the
function has changed there, and before later runs, whether somebody else has, e.g. a new value for a global constant
in a notebook. Code of this package, NumPy, SciPy and the standard library is taken to be right.
"""

from __future__ import annotations

import collections
import dis
import functools
import random
import sys
import types

import numpy as np

from .record import TraceError

__all__ = ["Outside"]

_TRUSTED = {"lgca", "numpy", "scipy", "lgca_core", *sys.stdlib_module_names} - {"__main__"}
_NOT_REPEATABLE = {"random", "secrets", "time", "datetime", "uuid"}
_NOT_RECORDED = {"print": "prints", "open": "reads or writes files", "input": "asks for input", "breakpoint": "stops",
                 "exec": "runs text as code", "eval": "runs text as code"}
_PLAIN = (int, float, complex, str, bytes, type(None), np.generic, range, slice, type(Ellipsis))
_DEPTH, _MOST = 4, 400


def _trusted(module) -> bool:
    name = str(module or "").split(".")[0]
    return name in _TRUSTED


class Outside:
    """What ``functions``, and the functions that they call, find outside their arguments, as it is now."""

    def __init__(self, functions):
        self.places, self.functions = [], []  # (name, how to read it, how to set it), and what it was
        seen, waiting = set(), [function for function in functions if function is not None]
        while waiting and len(seen) < _MOST:
            function = _unwrapped(waiting.pop())
            if not isinstance(function, types.FunctionType) or id(function) in seen or _trusted(function.__module__):
                continue
            seen.add(id(function))
            self.functions.append(function)
            for name, read, write in _reached(function):
                value = read()
                self.places.append((name, read, write, _Look(value)))
                waiting += _functions_of(value)

    def check(self) -> None:
        """Refuse functions that cannot do the same in every step, or whose effects a record does not have."""
        for function in self.functions:
            for instruction in _instructions(function.__code__):
                name = instruction.argval
                if instruction.opname in ("STORE_GLOBAL", "DELETE_GLOBAL"):
                    raise TraceError(f"the rule changes the global variable {name}")
                if instruction.opname == "STORE_DEREF" and name in function.__code__.co_freevars:
                    raise TraceError(f"the rule changes the variable {name} outside it")
                if instruction.opname not in ("LOAD_GLOBAL", "LOAD_NAME"):
                    continue
                if name not in function.__globals__:
                    if name in _NOT_RECORDED:
                        raise TraceError(f"the rule {_NOT_RECORDED[name]} ({name})")
                    continue
                value = function.__globals__[name]
                if isinstance(value, types.ModuleType) and value.__name__ in _NOT_REPEATABLE:
                    raise TraceError(f"the module {value.__name__}" + ("; use state.rng" if value is random else ""))
                if isinstance(getattr(value, "__self__", None), random.Random):
                    raise TraceError(f"the function {name} of the module random; use state.rng")

    def changed(self) -> str | None:
        """The name of something that is not as it was, or None."""
        return next((name for name, read, _, look in self.places if not look.same(read())), None)

    def restore(self) -> None:
        """Undo what the functions did."""
        for _, _, write, look in self.places:
            write(look.restored())


def _unwrapped(function):
    while isinstance(function, functools.partial):
        function = function.func
    function = getattr(function, "__func__", function)
    return getattr(function, "__wrapped__", function)


def _instructions(code):
    yield from dis.get_instructions(code)
    for constant in code.co_consts:  # functions and comprehensions within the function
        if isinstance(constant, types.CodeType):
            yield from _instructions(constant)


def _reached(function):
    """``(name, read, write)`` for the globals, enclosing variables and default values that a function uses."""
    names = {instruction.argval for instruction in _instructions(function.__code__)
             if instruction.opname in ("LOAD_GLOBAL", "LOAD_NAME", "STORE_GLOBAL")}
    space = function.__globals__
    for name in sorted(names & space.keys()):
        yield name, functools.partial(space.get, name), functools.partial(space.__setitem__, name)
    for name, cell in zip(function.__code__.co_freevars, function.__closure__ or ()):
        yield name, functools.partial(_contents, cell), functools.partial(_fill, cell)
    for index, value in enumerate(function.__defaults__ or ()):
        yield f"a default value of {function.__name__}", functools.partial(_default, function, index), _keep
        del value
    for name in function.__kwdefaults__ or ():
        yield f"the default value of {name}", functools.partial(function.__kwdefaults__.get, name), _keep


def _contents(cell):
    try:
        return cell.cell_contents
    except ValueError:  # empty
        return None


def _fill(cell, value):
    if value is not None:
        cell.cell_contents = value


def _default(function, index):
    return (function.__defaults__ or ())[index]


def _keep(value):
    pass


def _functions_of(value):
    """The functions that code reaches through a value."""
    value = _unwrapped(value)
    if isinstance(value, types.FunctionType):
        return [value]
    if isinstance(value, (list, tuple)):
        return [own for own in value if callable(own)]
    if isinstance(value, dict):
        return [own for own in value.values() if callable(own)]
    kind = value if isinstance(value, type) else type(value)
    if _trusted(kind.__module__):
        rule = getattr(value, "function", None)  # e.g. another rule or cue
        return [rule] if isinstance(rule, types.FunctionType) else []
    found = []
    for name, own in vars(kind).items():
        own = own.fget if isinstance(own, property) else getattr(own, "__func__", own)
        if isinstance(own, types.FunctionType) and name != "__init__":
            found.append(own)
    return found


class _Look:
    """A value at a certain time, with what it contained."""

    __slots__ = ("kind", "parts", "value")

    def __init__(self, value, depth=0, seen=()):
        self.value, self.kind, self.parts = value, None, None
        if isinstance(value, _PLAIN) or id(value) in seen or depth > _DEPTH:
            return
        seen = (*seen, id(value))

        def look(own):
            return _Look(own, depth + 1, seen)

        if isinstance(value, np.ndarray):
            self.kind, self.parts = "array", value.copy()
        elif isinstance(value, (list, tuple, collections.deque)):
            self.kind, self.parts = "sequence", [look(own) for own in value]
        elif isinstance(value, dict):
            self.kind, self.parts = "dict", {key: look(own) for key, own in value.items()}
        elif isinstance(value, set):
            self.kind, self.parts = "set", set(value)
        elif isinstance(value, np.random.Generator):
            self.kind, self.parts = "generator", value.bit_generator.state
        elif isinstance(value, np.random.RandomState):
            self.kind, self.parts = "state", value.get_state(legacy=False)
        elif isinstance(value, random.Random):
            self.kind, self.parts = "random", value.getstate()
        elif not callable(value) or isinstance(value, type) or not _trusted(type(value).__module__):
            kind = value if isinstance(value, type) else type(value)
            own = not _trusted(kind.__module__) or isinstance(value, types.SimpleNamespace)
            if own and hasattr(value, "__dict__") and not isinstance(value, types.ModuleType):
                self.kind = "object"
                self.parts = {name: look(own) for name, own in vars(value).items() if not callable(own) and name[:2] != "__"}

    def same(self, value) -> bool:
        if self.kind is None:
            return value is self.value or isinstance(self.value, _PLAIN) and type(value) is type(self.value) and (
                bool(value == self.value) or value != value and self.value != self.value)  # noqa: PLR0124 - nan
        if value is not self.value and (type(value) is not type(self.value) or self.kind == "object"):
            return False
        if self.kind == "array":
            return value.shape == self.parts.shape and value.dtype == self.parts.dtype and (
                value.tobytes() == self.parts.tobytes() if value.dtype != object else all(
                    a is b for a, b in zip(value.ravel(), self.parts.ravel())))
        if self.kind == "sequence":
            return len(value) == len(self.parts) and all(look.same(own) for look, own in zip(self.parts, value))
        if self.kind == "set":
            return value == self.parts
        now = {"dict": lambda: value, "object": lambda: {
            name: own for name, own in vars(value).items() if not callable(own) and name[:2] != "__"}}.get(self.kind)
        if now is not None:
            now = now()
            return now.keys() == self.parts.keys() and all(look.same(now[key]) for key, look in self.parts.items())
        return repr(_Look(value).parts) == repr(self.parts)

    def restored(self):
        """The value as it was."""
        value, parts = self.value, self.parts
        if self.kind == "array" and value.flags.writeable and value.shape == parts.shape:
            value[...] = parts
        elif self.kind == "sequence":
            own = [look.restored() for look in parts]
            if isinstance(value, list):
                value[:] = own
            elif isinstance(value, collections.deque):
                value.clear()
                value.extend(own)
        elif self.kind == "dict":
            own = {key: look.restored() for key, look in parts.items()}
            value.clear()
            value.update(own)
        elif self.kind == "set":
            value.clear()
            value.update(parts)
        elif self.kind == "generator":
            value.bit_generator.state = parts
        elif self.kind == "state":
            value.set_state(parts)
        elif self.kind == "random":
            value.setstate(parts)
        elif self.kind == "object":
            now = vars(value)
            for name in [name for name in now if name not in parts and not callable(now[name]) and name[:2] != "__"]:
                delattr(value, name)
            for name, look in parts.items():
                own = look.restored()
                if now.get(name) is not own:
                    setattr(value, name, own)
        return value
