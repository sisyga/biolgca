"""What the functions of a rule use besides the state: globals, variables of enclosing functions, defaults, parameters.

A rule is recorded by calling it once, and the record is what runs in all steps. That is right only if the rule does
the same in every step: it must not count its calls, collect values in a list, or draw from a generator of its own.
:class:`Outside` finds what a function can reach outside its arguments. After the call, :meth:`Outside.changed` tells what the
function has changed there, and before later runs, whether somebody else has, e.g. a new value for a global constant
in a notebook. Code of this package, NumPy, SciPy and the standard library is taken to be right.
"""

from __future__ import annotations

import collections.abc
import dis
import functools
import random
import sys
import types

import numpy as np

from .record import TraceError

__all__ = ["Outside"]

_TRUSTED = {"lgca", "numpy", "scipy", "lgca_core", *sys.stdlib_module_names} - {"__main__"}
_NOT_REPEATABLE = {"random", "secrets", "time", "datetime", "uuid", "logging", "warnings"}
_CHANCE = (random.Random, np.random.RandomState, np.random.Generator)
_NOT_RECORDED = {"print": "prints", "open": "reads or writes files", "input": "asks for input", "breakpoint": "stops",
                 "exec": "runs text as code", "eval": "runs text as code", "globals": "reads global variables by name"}
_PLAIN = (int, float, complex, str, bytes, type(None), np.generic, range, slice, type(Ellipsis))
_ATTRIBUTE = ("LOAD_ATTR", "LOAD_METHOD", "STORE_ATTR")
_DEPTH, _MOST = 4, 400


def _trusted(module) -> bool:
    name = str(module or "").split(".")[0]
    return name in _TRUSTED


class Outside:
    """What ``functions``, and the functions that they call, find outside their arguments, as it is now.

    ``parameters`` are dictionaries of parameters of the rule, which it could change, e.g. a list.
    """

    def __init__(self, functions, parameters=()):
        self.places, self.functions = [], []  # (name, how to read it, how to set it), and what it was
        seen, waiting = set(), [function for function in functions if function is not None]
        for own in parameters:
            for name in own:
                self._watch(f"the parameter {name}", functools.partial(own.get, name))
        while waiting and len(seen) < _MOST:
            function, held = _unwrapped(waiting.pop())
            for value in held:
                if id(value) not in seen:
                    seen.add(id(value))
                    waiting += self._watch(f"what {getattr(function, '__name__', 'the rule')} holds", functools.partial(_own, value))
            if not isinstance(function, types.FunctionType) or id(function) in seen or _trusted(function.__module__):
                continue
            seen.add(id(function))
            self.functions.append(function)
            for name, read, write in _reached(function):
                waiting += self._watch(name, read, write)

    def _watch(self, name, read, write=None):
        """Note a value; returns the functions that code reaches through it."""
        value = read()
        self.places.append((name, read, write, _Look(value)))
        return _functions_of(value)

    def check(self) -> None:
        """Refuse functions that cannot do the same in every step, or whose effects a record does not have."""
        for name, read, _, _ in self.places:
            _refuse_chance(name, read())
        for function in self.functions:
            _check_code(function)

    def changed(self) -> str | None:
        """The name of something that is not as it was, or None."""
        return next((name for name, read, _, look in self.places if not look.same(read())), None)

    def restore(self) -> None:
        """Undo what the functions did."""
        for _, _, write, look in self.places:
            value = look.restored()
            if write is not None:
                write(value)


def _refuse_chance(name, value):
    """Refuse modules and functions that give something else at every call, or that write messages."""
    if not isinstance(value, types.ModuleType) and not callable(value) and type(value).__module__ != "logging":
        return
    home = value.__name__ if isinstance(value, types.ModuleType) else str(getattr(value, "__module__", None))
    kind = home.split(".")[0]
    if isinstance(getattr(value, "__self__", None), _CHANCE) or home.startswith("numpy.random") or kind == "random":
        raise TraceError(f"{name} of the module random; use state.rng" if name != kind else
                         f"the module {home}; use state.rng")
    if kind in _NOT_REPEATABLE:
        raise TraceError(f"the module {kind}")


def _check_code(function):
    code, before = function.__code__, None
    instructions = list(_instructions(code))
    imports = {instruction.argval for instruction in instructions if instruction.opname == "IMPORT_NAME"}
    for instruction in instructions:
        name, operation = instruction.argval, instruction.opname
        if operation in ("STORE_GLOBAL", "DELETE_GLOBAL"):
            raise TraceError(f"the rule changes the global variable {name}")
        if operation == "STORE_DEREF" and name in code.co_freevars:
            raise TraceError(f"the rule changes the variable {name} outside it")
        if operation in ("LOAD_GLOBAL", "LOAD_NAME") and name not in function.__globals__ and name in _NOT_RECORDED:
            raise TraceError(f"the rule {_NOT_RECORDED[name]} ({name})")
        if operation == "IMPORT_NAME" and (
                not _trusted(name) or name.split(".")[0] in _NOT_REPEATABLE or name.startswith("numpy.random")):
            raise TraceError(f"the module {name}, which the rule imports")
        if name == "random" and "numpy" in imports and (operation == "IMPORT_FROM" or operation in _ATTRIBUTE and before != "rng"):
            raise TraceError("numpy.random; use state.rng")
        if name == "rvs" and operation in _ATTRIBUTE:
            raise TraceError("random numbers of scipy.stats; use state.rng")
        before = name


def _unwrapped(function):
    """The function itself, and what a method or ``functools.partial`` brings along."""
    held = []
    while True:
        if isinstance(function, functools.partial):
            held.append((function.args, function.keywords))
            function = function.func
        elif isinstance(function, types.MethodType):
            held.append(function.__self__)
            function = function.__func__
        elif hasattr(function, "__wrapped__"):
            function = function.__wrapped__
        else:
            return function, held


def _instructions(code):
    yield from dis.get_instructions(code)
    for constant in code.co_consts:  # functions and comprehensions within the function
        if isinstance(constant, types.CodeType):
            yield from _instructions(constant)


def _reached(function):
    """``(name, read, write)`` for the globals, enclosing variables and default values that a function uses."""
    names, attributes = set(), set()
    for instruction in _instructions(function.__code__):
        if instruction.opname in ("LOAD_GLOBAL", "LOAD_NAME", "STORE_GLOBAL"):
            names.add(instruction.argval)
        elif instruction.opname in _ATTRIBUTE:
            attributes.add(instruction.argval)
    yield from _in_module(function.__globals__, names, attributes, "")
    for name, cell in zip(function.__code__.co_freevars, function.__closure__ or ()):
        yield name, functools.partial(_contents, cell), functools.partial(_fill, cell)
    if vars(function):
        yield f"an attribute of {function.__name__}", functools.partial(_own, function), None
    for index in range(len(function.__defaults__ or ())):
        yield f"a default value of {function.__name__}", functools.partial(_default, function, index), None
    for name in function.__kwdefaults__ or ():
        yield f"the default value of {name}", functools.partial(function.__kwdefaults__.get, name), None


def _in_module(space, names, attributes, prefix, depth=0):
    """The ``names`` in the namespace of a module, and the ``attributes`` of modules of the user among them."""
    for name in sorted(names & space.keys()):
        yield prefix + name, functools.partial(space.get, name), functools.partial(space.__setitem__, name)
        value = space[name]
        if isinstance(value, types.ModuleType) and not _trusted(value.__name__) and depth < _DEPTH:
            yield from _in_module(vars(value), attributes, attributes, f"{prefix}{name}.", depth + 1)


def _own(value):
    return value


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


def _functions_of(value):
    """The functions that code reaches through a value."""
    if isinstance(value, (types.FunctionType, types.MethodType, functools.partial)) or hasattr(value, "__wrapped__"):
        return [value]
    if isinstance(value, (list, tuple)):
        return [own for own in value if callable(own)]
    if isinstance(value, dict):
        return [own for own in value.values() if callable(own)]
    kind = value if isinstance(value, type) else type(value)
    if _trusted(kind.__module__):
        rule = getattr(value, "function", None)  # e.g. another rule or cue
        return [rule] if isinstance(rule, types.FunctionType) else []
    found = [own for own in _all_attributes(value).values() if callable(own)]
    for name, own in vars(kind).items():
        own = own.fget if isinstance(own, property) else getattr(own, "__func__", own)
        if isinstance(own, types.FunctionType) and name != "__init__":
            found.append(own)
    return found


def _all_attributes(value) -> dict:
    found = dict(vars(value)) if hasattr(value, "__dict__") else {}
    for kind in type(value).__mro__:
        slots = vars(kind).get("__slots__", ())
        for name in (slots,) if isinstance(slots, str) else slots:
            if name[:2] != "__" and hasattr(value, name):
                found[name] = getattr(value, name)
    return found


def _attributes(value) -> dict:
    """The attributes of an object that hold values."""
    return {name: own for name, own in _all_attributes(value).items() if not callable(own) and name[:2] != "__"}


def _belongs_to_user(value) -> bool:
    """Whether a rule may keep something in the attributes of an object."""
    if isinstance(value, types.ModuleType):
        return False
    if isinstance(value, (type, types.FunctionType)):
        return not _trusted(value.__module__)
    if isinstance(getattr(value, "function", None), types.FunctionType):  # a rule
        return not _trusted(value.function.__module__)
    return isinstance(value, types.SimpleNamespace) or not _trusted(type(value).__module__)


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
        elif isinstance(value, collections.abc.Iterator):
            raise TraceError(f"an iterator ({type(value).__name__}), which gives another value every time")
        elif isinstance(value, (list, tuple, collections.deque, bytearray)):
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
        elif _belongs_to_user(value):
            self.kind, self.parts = "object", {name: look(own) for name, own in _attributes(value).items()}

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
        if self.kind in ("dict", "object"):
            now = value if self.kind == "dict" else _attributes(value)
            return now.keys() == self.parts.keys() and all(look.same(now[key]) for key, look in self.parts.items())
        return repr(_Look(value).parts) == repr(self.parts)

    def restored(self):
        """The value as it was."""
        value, parts = self.value, self.parts
        if self.kind == "array" and value.flags.writeable and value.shape == parts.shape:
            value[...] = parts
        elif self.kind == "sequence":
            own = [look.restored() for look in parts]
            if isinstance(value, (list, bytearray)):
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
            now = _attributes(value)
            for name in now.keys() - parts.keys():
                delattr(value, name)
            for name, look in parts.items():
                own = look.restored()
                if now.get(name) is not own:
                    setattr(value, name, own)
        return value
