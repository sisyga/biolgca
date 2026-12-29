"""Rules that a user writes in Python inside the interface: the operator ``python.rule``.

Its source is a parameter, so that it travels with the document like the program of a rule made of blocks. A
document can come from anybody, and opening one must not run code on the user's machine: the operator is there
only after :func:`enable`, which the browser version calls. There, Python runs in a worker of the page, without
access to files or to the machine.
"""

from __future__ import annotations

import ast
import functools
import inspect
import time
import traceback
from collections.abc import Mapping
from hashlib import sha256

import numpy as np

from ..operator_base import PluginInfo
from ..pipeline import register_reorientation_term
from ..plugins import _law_for_kind, default_registry, describe_plugin, register_plugin
from ..rules import (
    FunctionInteractionOperator,
    Interaction,
    ReorientationCue,
    register_single_cue,
)
from .patterns import DocumentError

__all__ = ["NAME", "PythonRuleError", "check", "enable", "enabled", "load"]

NAME = "python.rule"
MARK = "#"  # in the names under which cues are registered; the catalogue leaves them out
FILE = "<rule>"  # the name of the source in tracebacks
LONGEST_LOOP = 10.0  # seconds; a loop without end would stop the whole page

_state = {"enabled": False}


class PythonRuleError(ValueError):
    """A mistake in the source of a rule; ``line`` counts from 1, or is None."""

    def __init__(self, message, line=None):
        super().__init__(f"Line {line}: {message}" if line else message)
        self.line, self.text = line, message


def enabled() -> bool:
    return _state["enabled"]


def enable() -> None:
    """Allow documents to hold rules written in Python: only where they cannot do any harm."""
    if _state["enabled"]:
        return
    info = PluginInfo(name=NAME, operator_kind="birth_death",
                      backend_families=("classical", "nove", "ib", "nove_ib", "multispecies"),
                      parameters={"title": {"default": "", "type_label": "string", "description": "Name of the rule."},
                                  "source": {"default": "", "type_label": "string", "description": "The Python code."},
                                  "values": {"default": None, "description": "Values of the function's parameters."}},
                      conservation_law=_law_for_kind("birth_death"), port_status="native",
                      description="A rule written in Python inside the document.")
    register_plugin(info, _operator)
    _state["enabled"] = True


def refuse_if_disabled(operators) -> None:
    """Explain what a document with such a rule needs, instead of calling its operator unknown."""
    if not enabled() and any(operator.get("name") == NAME for operator in operators):
        raise DocumentError("This model has a rule written in Python inside the browser version of biolgca Studio. For your "
                            "safety, only the browser version runs such rules. Open the model there, and save it as a "
                            "Python script to use it elsewhere.", "dynamics.operators")


# ------------------------------------------------------------------ from the source to a rule

@functools.lru_cache(maxsize=128)
def load(source: str) -> Interaction | ReorientationCue:
    """Run ``source`` and return the rule or cue that it defines (the last one, if there are several)."""
    from .. import interaction, reorientation_term

    try:
        tree = ast.parse(source, FILE)
        namespace = {"__name__": "python_rule", "np": np, "_turns": _turns,
                     "interaction": functools.partial(interaction, register=False),
                     "reorientation_term": functools.partial(reorientation_term, register=False)}
        exec(compile(_Bounded().visit(tree), FILE, "exec"), namespace)  # noqa: S102 - see enable()
    except SyntaxError as error:
        raise PythonRuleError(f"{error.msg}.", error.lineno) from None
    except Exception as error:  # noqa: BLE001 - whatever the user's code raises
        raise PythonRuleError(_words(error), line_of(error)) from None
    found = [value for value in namespace.values() if isinstance(value, (Interaction, ReorientationCue))
             and value.function.__code__.co_filename == FILE]
    if not found:
        raise PythonRuleError("The code defines no rule. Write a function of the state with @interaction(...) or "
                              "@reorientation_term(...) above it.")
    rule, function = found[-1], found[-1].function
    if isinstance(rule, Interaction):
        return Interaction(function, kind=rule.kind, families=rule.families, geometries=rule.geometries,
                           conserves=rule.conserves, n_species=rule.n_species, name=function.__name__)
    # a model finds a cue by its name: one for every version of the code
    cue = ReorientationCue(function, coupling=rule.coupling,
                           name=f"{function.__name__}{MARK}{sha256(source.encode()).hexdigest()[:10]}")
    register_reorientation_term(cue)
    register_single_cue(cue)
    return cue


class _Bounded(ast.NodeTransformer):
    """Ends loops that would run for ever."""

    def _loop(self, node):
        self.generic_visit(node)
        name = f"_turns_{node.lineno}_{node.col_offset}"
        start = ast.parse(f"{name} = _turns({node.lineno})").body[0]
        turn = ast.parse(f"next({name})").body[0]
        for made in (start, turn):
            for part in ast.walk(made):
                ast.copy_location(part, node)
        node.body.insert(0, turn)
        return [start, node]

    visit_While = visit_For = _loop


def _turns(line):
    end = time.monotonic() + LONGEST_LOOP
    while time.monotonic() < end:
        yield
    raise RuntimeError(f"the loop in line {line} was stopped after {LONGEST_LOOP:.0f} seconds")


def line_of(error) -> int | None:
    """The line of the rule in which ``error``, or the one that caused it, was raised; None if it was elsewhere."""
    while error is not None:
        lines = [frame.lineno for frame in traceback.extract_tb(error.__traceback__) if frame.filename == FILE]
        if lines:
            return lines[-1]
        error = error.__cause__
    return None


def _words(error) -> str:
    text = str(error.args[0]) if isinstance(error, KeyError) and error.args else str(error)
    return text if isinstance(error, (ValueError, RuntimeError)) else f"{type(error).__name__}: {text}"


# ------------------------------------------------------------------ the operator

def _operator(parameters=None):
    parameters = dict(parameters or {})
    rule, title = load(str(parameters.get("source") or "")), str(parameters.get("title") or "")
    # a parameter that was renamed or removed in the code leaves its old value behind
    values = {name: value for name, value in (parameters.get("values") or {}).items() if name in _info(rule).parameter_specs}
    operator = (FunctionInteractionOperator(rule, values) if isinstance(rule, Interaction)
                else default_registry.resolve(rule.name)(values))
    operator.title = title or _name(rule)
    return operator


_operator.__module__ = __name__


def _info(rule) -> PluginInfo:
    """A cue has more parameters as a rule of its own: its strength, and the cells that it moves."""
    return rule.info if isinstance(rule, Interaction) else describe_plugin(rule.name)


def _name(rule) -> str:
    return rule.name.partition(MARK)[0]


# ------------------------------------------------------------------ what the interface shows

def check(source: str) -> dict:
    """``{ok, error, line}``, and of a rule that is right its name, sentence, kind and parameters as in the catalogue."""
    from .catalogue import _inferred, _plain

    try:
        rule = load(str(source))
    except PythonRuleError as error:
        return {"ok": False, "error": error.text, "line": error.line}
    info = _info(rule)
    entry = _inferred(info, False)
    parameters = [{"name": name, "advanced": False, "required": bool(info.parameter_specs[name].required), "log": False,
                   **described, "default": _plain(info.parameter_specs[name].default)}
                  for name, described in entry["parameters"].items()]
    return {"ok": True, "error": None, "line": None, "name": _name(rule), "kind": info.operator_kind, "parameters": parameters,
            "families": [family for family in info.backend_families if family != "multispecies"],
            "summary": " ".join(inspect.cleandoc(rule.function.__doc__ or "").split("\n\n")[0].split())}


def sentence(parameters: Mapping) -> str:
    """The first paragraph of the function's docstring."""
    found = check(parameters.get("source") or "")
    return found["summary"] or "A rule written in Python." if found["ok"] else "This code does not run yet."
