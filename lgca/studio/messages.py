"""What lgca says about a model, as the interface shows it: which rule is meant, and plain words.

Errors and warnings of lgca are written for people who write Python; they name places of a ``ModelSpec``
such as ``dynamics.operators[1].parameters.beta``. The interface shows them at the rule, without the path.
"""

from __future__ import annotations

import re
import sys
import threading
import warnings

from .python_rules import line_of

_PLACE = re.compile(r"(?:model\.)?dynamics\.operators\[(\d+)\]((?:\.\w+|\[[^\]\s]*\])*)")
_STATE_PLACE = re.compile(r"\bmodel\.((?:state|space|time)\.\w+(?:\.\w+)?)")
_LEAD = re.compile(r"^(?:model\.)?dynamics\.operators\[\d+\](?:\.parameters\b)?[.:]?\s*")
# (pattern, replacement) for texts that tell what to write in Python; the interface has a place for it
_WORDS = (
    (r"unknown plugin parameter\(s\): ([\w.]+(?:, [\w.]+)*); (\S+) takes: none",
     lambda match: f"this rule has no settings, but the file gives it {_names(match[1])}; remove that from the file"),
    (r"unknown plugin parameter\(s\): ([\w.]+(?:, [\w.]+)*); (\S+) takes: (.*)",
     lambda match: f"this rule has no setting {_names(match[1])}, only {_names(match[3])}; correct the name in the file"),
    (r"unknown operator '([^']+)'",
     r"there is no rule '\1'; if it is a rule of your own, start Studio with --plugins and the name of its module"),
    (r"model\.state\.(field|trait)s\.(\w+) collides with simulator state or methods",
     r"a \1 cannot be called '\2', because the model uses this name itself; rename it in Setup, for example to '\2_1'"),
    (r"model\.state\.density must be a finite non-negative scalar, got (.*)",
     r"the starting density must be a number of at least 0, not \1; change it under Starting cells in Setup"),
    (r"density must not exceed the available channel count \((\d+)\)\.?",
     (r"so many cells do not fit: a node has \1 channels, and each holds one cell; lower the density in Setup, or let "
     r"channels hold several cells")),
    (r"nodes must have shape dims.*",
     "the starting cells were made for another lattice or number of cell types; choose a new start in Setup"),
    (r"\bterms\[(\d+)\](?: parameters\b)?:? ufunc .*",
     lambda match: f"cue {int(match[1]) + 1}: a setting is empty or no number; give it a value"),
    (r"^ufunc 'isfinite'.*", "a setting is empty or no number; give it a value"),
    (r"\bterms\[(\d+)\](?: parameters\b)?:?", lambda match: f"cue {int(match[1]) + 1}:"),
    (r"\bspecies (\d+) does not exist; the model has (\d+) \(.*?\)",
     lambda match: f"cell type {int(match[1]) + 1} does not exist, the model has {match[2]}; choose another one, or add a "
                   "cell type in Setup"),
    (r"^(cue \d+: )\w+: (?=this rule)", r"\1"),
    (r"\bpde\.(\w+)", r"\1"),
    (r"a finite numeric scalar", "a number"), (r"a finite non-negative scalar", "a number of at least 0"),
    (r"a non-negative number", "a number of at least 0"), (r"a positive integer", "a whole number of at least 1"),
    (r"a non-negative integer", "a whole number of at least 0"),
    (r"state\.fields\.(\w+) does not exist; declare the field in StateSpec\.fields",
     r"this rule reads the field '\1', which the model does not have; add it under Fields in Setup"),
    (r"the cells have no trait '(\w+)' \(traits: ([^)]*)\); declare it with StateSpec\(.*?\)$",
     r"the cells have no trait '\1' (they have: \2); add it under Traits in Setup"),
    (r"model\.state\.nodes, model\.state\.density, and model\.state\.initializer are mutually exclusive",
     "give the starting cells in one way only: a density, a drawn pattern or an initial state"),
    (r"\bmodel\.space\.dims\b", "the lattice size"),
    (r"\bmodel\.state\.density\b", "the starting density"),
    (r"\bmodel\.state\.traits needs an identity-based model.*",
     "traits need cells with an identity; switch it on under Cells in Setup"),
    (r"\bmodel\.(?:state|time|space|dynamics)\.(?:parameters\.|fields\.|traits\.)?(\w+)", r"\1"),
    (r"\b(?:model\.)?dynamics\.operators\[(\d+)\]", lambda match: f"rule {int(match[1]) + 1}"),
    (r"\bparameters\.(\w+)", r"\1"),
    (r"; rebuild the model to go on.*$", "; go back to the start (R) to run it again"),
    (r"\bStateSpec\.(\w+)\b", r"the model's \1"),
    (r"go-or-grow keeps migrating cells \(species 0\).*",
     ("this rule keeps the cells of the first type in moving channels and those of the second in rest channels, but some "
      "cells are elsewhere; a rule that lets cells divide into any channel, for example, puts them there")),
    (r"\bwith several species\b", "with several cell types"), (r"\bbetween species\b", "between cell types"),
    (r"\b(two|\d\d+|[02-9]) species\b", r"\1 cell types"),
    (r"\b(per|each|one|every) species\b", r"\1 cell type"),
)


def _names(text: str) -> str:
    """``"chemotaxis.a, chemotaxis.b"`` as ``"'a' and 'b'"``."""
    names = [f"'{name.rpartition('.')[2]}'" for name in text.split(", ")]
    return " and ".join([", ".join(names[:-1]), names[-1]] if len(names) > 1 else names)


def plain(text: str) -> str:
    """``text`` of lgca without the paths of a ``ModelSpec``."""
    text = _LEAD.sub("", str(text).strip())
    for pattern, replacement in _WORDS:
        text = re.sub(pattern, replacement, text)
    return text


def _sentence(text: str) -> str:
    """``text`` with a capital letter, unless it begins with a name: that of a parameter or a file stays as it is."""
    first = text.partition(" ")[0].rstrip(",:;")
    return text[:1].upper() + text[1:] if re.fullmatch(r"[a-z][a-z'-]*", first) else text


def _operator_index(exc) -> int | None:
    """The index of the running rule in which ``exc`` was raised, from the frames of its traceback.

    lgca names the rule in the errors of a wrong model, but not in those a rule raises itself while it is
    set up or runs. The outermost frame of the pipeline knows its operators and the one it was at; inner
    frames may belong to a stack of rules within a rule.
    """
    from ..pipeline import CompiledPipeline, _apply_operators, _attach_fields

    entrances = {CompiledPipeline.setup.__code__, _apply_operators.__code__, _attach_fields.__code__}
    operators, tb = None, exc.__traceback__
    while tb is not None:
        frame = tb.tb_frame
        local = frame.f_locals
        if operators is None and frame.f_code in entrances:
            operators = local["self"].operators if frame.f_code is CompiledPipeline.setup.__code__ else local["operators"]
        if operators is not None:
            for name in ("operator", "self"):
                for index, operator in enumerate(operators):
                    if local.get(name) is operator:
                        return index
            if "group" in local and len(local["group"]) and frame.f_code is _attach_fields.__code__ and tb.tb_next is None:
                return operators.index(local["group"][0])
        tb = tb.tb_next
    return None


_FULL = "The memory is full. Choose a smaller lattice" + (
    "; a page in the browser can use 4 GB, Studio on your computer has no such limit" if sys.platform == "emscripten" else "")


def explain(exc: BaseException, ids=()) -> dict:
    """``{"message", "operator", "path"}`` of an error; ``ids`` are the ids of the rules that run, in order.

    ``operator`` is None if the error belongs to no rule, ``path`` the parameter within the rule, e.g.
    ``"parameters.beta"``, if the error names one.
    """
    text = str(exc.args[0]) if isinstance(exc, KeyError) and exc.args else str(exc)
    found = _PLACE.search(text)
    index = int(found[1]) if found else _operator_index(exc)
    path = (found[2].lstrip(".") or None) if found else getattr(exc, "path", None)
    if path is None and "density must not exceed" in text:
        path = "state.density"
    state = None if found else _STATE_PLACE.search(text)
    if state and path is None:
        path = state[1]
    message = plain(text)
    if isinstance(exc, MemoryError):
        path, message = path or "space.dims", _FULL
    elif not isinstance(exc, (ValueError, KeyError, RuntimeError, NotImplementedError, OSError)) or not message:
        message = f"{type(exc).__name__}: {message}".rstrip(": ")  # a bug, perhaps in a rule of the user
    line = line_of(exc)
    if line is not None:  # in a rule that the user wrote in Python
        message = f"Line {line}: {message}"
    operator = getattr(exc, "operator", None)  # an error raised for the interface may name its rule itself
    if operator is None and index is not None and index < len(ids):
        operator = ids[index]
    return {"message": _sentence(message), "operator": operator, "path": path}


# ------------------------------------------------------------------- warnings

_local = threading.local()
_original = None
# Python shows a warning once per place in the code, whatever model it is about. Here every model shows its
# own: the warnings of lgca, which are attributed to the module that started the thread where no code of the
# user is below them, and those about the rules of the user. Others, e.g. of a notebook, stay as they are.
_MODULES = r"threading|concurrent\.futures"


def _show_always() -> None:
    from ..lattice_state import ContractWarning

    for category, module in ((UserWarning, _MODULES), (ContractWarning, "")):
        if ("always", None, category, re.compile(module) if module else None, 0) not in warnings.filters:
            warnings.filterwarnings("always", category=category, module=module)


def _dispatch(message, category, filename, lineno, file=None, line=None):
    found = getattr(_local, "found", None)
    if found is not None and issubclass(category, UserWarning):
        found.append(message)
    elif _original is not None:
        _original(message, category, filename, lineno, file, line)


class collect_warnings:
    """Collect the warnings of this thread: ``with collect_warnings() as found: ...``.

    ``warnings.catch_warnings`` changes the state of the whole process and is not safe while other threads
    run (other models, the notebook the interface was started from). Here one function receives the
    warnings of all threads and passes on those of threads that do not collect.
    """

    def __enter__(self) -> list:
        global _original
        if warnings.showwarning is not _dispatch:
            _original, warnings.showwarning = warnings.showwarning, _dispatch
        _show_always()
        self.outer = getattr(_local, "found", None)
        _local.found = found = []
        return found

    def __exit__(self, *exc):
        _local.found = self.outer


def explain_warnings(found, ids=(), names=()) -> list[dict]:
    """Collected warnings as ``{"level", "message", "operator"}``, each once; ``names`` of the rules in order."""
    entries = {}
    for warning in found:
        text = str(warning)
        place = _PLACE.search(text)
        index = int(place[1]) if place else None
        if index is None:  # e.g. "birth_death: a reorientation rule may not ..."
            index = next((i for i, name in enumerate(names) if name and text.startswith(f"{name}:")
                          and list(names).count(name) == 1), None)
        message = plain(text)
        operator = ids[index] if index is not None and index < len(ids) else None
        entries[message, operator] = {"level": "warning", "message": _sentence(message), "operator": operator}
    return list(entries.values())
