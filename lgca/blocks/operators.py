"""The registered operators that run programs of blocks: ``blocks.birth_death`` and its narrower kin.

An operator holds its program as data, so that a model file with rules of blocks needs no Python code. It
compiles the program when the model is built (:mod:`lgca.blocks.compiler`) and then runs like a rule written
with ``@interaction``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from ..lattice_state import LatticeState
from ..operator_base import InteractionOperator, PluginInfo
from ..plugins import _law_for_kind, register_plugin
from ..rules import CellWeights, reorientation_term
from .catalogue import FAMILIES, LABELLED
from .check import _WIDTH, ProgramError
from .compiler import CompiledProgram, compile_program
from .words import place_in_words

__all__ = ["BlocksOperator", "cue"]

_PARAMETERS = {
    "title": {"default": "", "type_label": "string", "description": "Name of the rule."},
    "program": {"default": (), "description": "The statements, a list of blocks (lgca.blocks.catalogue())."},
    "values": {"default": None, "description": "The parameters of the rule and their values, e.g. {'r_b': 0.2}."},
    "ranges": {"default": None, "description": "The limits of the parameters' sliders, e.g. {'r_b': [0, 1]}."},
}
_DESCRIPTIONS = {
    "field": "A rule built from blocks that changes fields only.",
    "reorientation": "A rule built from blocks that also moves cells between the channels of their node.",
    "phenotype_switch": "A rule built from blocks that also changes the species or the traits of cells.",
    "birth_death": "A rule built from blocks that may do everything: cells are born, die, change and move.",
}


class BlocksOperator(InteractionOperator):
    """Runs a program of blocks on the :class:`~lgca.lattice_state.LatticeState`."""

    def __init__(self, info: PluginInfo, parameters: Mapping[str, Any] | None = None):
        super().__init__(info, parameters)
        self.compiled: CompiledProgram | None = None
        self._capacity = None  # StateSpec.capacity, None if the model sets none

    @property
    def title(self) -> str:
        """How messages call the rule."""
        return str(self.parameters.get("title") or "").strip() or self.name

    def validate(self, context) -> None:
        self._capacity = context.spec.state.capacity
        fields = dict(context.spec.state.fields)
        self.compiled = _compile_for(context.lgca, self.parameters, "rule", self.title, fields)
        kind = self.compiled.analysis.kind
        if _WIDTH[kind] > _WIDTH[self.operator_kind]:
            raise ValueError(f"'{self.title}' contains blocks that {_DOES[kind]}, so its operator must be "
                             f"'blocks.{kind}', not {self.name!r} (lgca.blocks.operator_name(program))")

    def setup(self, context) -> None:
        self._contract_breaches = set()  # as for rules in Python; the check of the program keeps the contract

    def apply(self, context, step: int) -> None:
        state = LatticeState(context.lgca, step=step, capacity=self._capacity, kind=self.operator_kind)
        state._owner = self
        with _explained(self.compiled, self.parameters, self.title):
            self.compiled.function(state, **_plain_values(self.parameters))
            for name in self.compiled.analysis.traits_written:
                if not np.all(np.isfinite(state.cells[name])):
                    raise ValueError(f"the new values of the trait {name!r} are not finite numbers")
        state.commit()

    def dependencies(self) -> set[str]:
        return set() if self.compiled is None else set(self.compiled.analysis.fields_read)

    def outputs(self) -> set[str]:
        if self.compiled is None:
            return super().outputs()
        analysis = self.compiled.analysis
        return set(analysis.fields_written) | ({"nodes"} if analysis.kind != "field" else set())


_DOES = {"reorientation": "move cells", "phenotype_switch": "change the species or traits of cells",
         "birth_death": "let cells divide, die or appear"}


def _plain_values(parameters) -> dict[str, Any]:
    """The values as numbers of Python: sweeps and arrays bring those of NumPy."""
    return {name: value.item() if isinstance(value, np.generic) else value
            for name, value in (parameters.get("values") or {}).items()}


def _compile_for(lgca, parameters, kind, title, fields=None) -> CompiledProgram:
    """The program in ``parameters``, compiled and checked against the running model."""
    program, values = parameters.get("program") or [], parameters.get("values")
    try:
        values = _plain_values(parameters)
        compiled = compile_program(program, values, parameters.get("title") or "", kind)
        # the program alone is right; its fields, traits and species must also be those of the model
        return compile_program(program, values, parameters.get("title") or "", kind,
                               _running_context(lgca, compiled.analysis, fields))
    except ProgramError as error:
        issues = [issue for issue in error.issues if issue["level"] == "error"]
        lines = [f"{issue['message']}{_at(program, issue['path'])}" for issue in issues[:3]]
        more = f" ({len(issues) - 3} more problems)" if len(issues) > 3 else ""
        raise ProgramError(f"The {'cue' if kind == 'cue' else 'rule'} '{title}' cannot run. {' '.join(lines)}{more}",
                           error.issues) from None
    except AttributeError:
        raise ValueError(f"The values of '{title}' must map the names of the parameters to numbers") from None


def _at(program, path) -> str:
    place = place_in_words(program, path)
    return f" (In {place}.)" if place else ""


def _running_context(lgca, analysis, fields=None) -> dict[str, Any]:
    """What :func:`lgca.blocks.model_context` returns, read from a model that has been built."""
    from ..ib_base import IBLGCA_base
    from ..nove_ib_base import NoVE_IBLGCA_base

    dimensions = len(lgca.dims)
    if isinstance(lgca, IBLGCA_base):
        family = "nove_ib" if isinstance(lgca, NoVE_IBLGCA_base) else "ib"
    else:
        family = "classical" if lgca.nodes.dtype == bool else "nove"
    found = {name: getattr(lgca, name, None) for name in sorted({*(fields or ()), *analysis.fields_read,
                                                                 *analysis.fields_written})}
    return {"family": family, "n_species": 1 if family in LABELLED or lgca.nodes.ndim == dimensions + 1
            else lgca.nodes.shape[-2],
            "fields": {name: "vector" if np.ndim(value) > dimensions else "scalar" for name, value in found.items()
                       if isinstance(value, np.ndarray)},
            "traits": sorted(str(name) for name in lgca.props) if family in LABELLED else [],
            "restchannels": int(lgca.restchannels), "dimensions": dimensions}


_NOT_A_NUMBER = ("a probability is not a number, e.g. after the logarithm or the root of a negative number; put the "
                 "block into an 'if' that leaves out the nodes where this happens")
_WRONG_LIMITS = "the lower limit of a random number is above the upper one, or a limit is not a finite number"
_NUMPY_SAYS = {  # messages that name nothing a student has seen -> what to look for
    "contains NaNs": _NOT_A_NUMBER, "a probability is not a number": _NOT_A_NUMBER,
    "not NaN or infinity": _NOT_A_NUMBER,
    "scale < 0": "the spread of a random number must not be negative",
    "high - low": _WRONG_LIMITS, "Range exceeds valid bounds": _WRONG_LIMITS,
    "lam < 0": "the number of new cells is not a number",
    "n must contain non-negative integers": "the number of new cells is not a number",
    "lam value too large": "the number of new cells is too large",
    "modulo": "the number of steps after which a schedule starts again must be above 0",
    "out of range": "a power became too large to calculate with",
    "int too large": "a power became too large to calculate with",
}


class _explained:
    """Name the rule and the block in the errors of a running program; its warnings about 1/0 are no news."""

    def __init__(self, compiled, parameters, title):
        self.compiled, self.parameters, self.title = compiled, parameters, title
        self.errstate = np.errstate(divide="ignore", invalid="ignore", over="ignore")

    def __enter__(self):
        self.errstate.__enter__()

    def __exit__(self, kind, error, traceback):
        self.errstate.__exit__(kind, error, traceback)
        if isinstance(error, (ValueError, ArithmeticError)):
            path = self.compiled.path_of(error)
            place = _at(self.parameters.get("program") or [], path) if path else ""
            text = next((words for part, words in _NUMPY_SAYS.items() if part in str(error)), str(error).rstrip("."))
            raise ValueError(f"The rule '{self.title}' failed: {text}.{place}") from error  # noqa: TRY004 - names the block
        return False


def _register(kind):
    info = PluginInfo(name=f"blocks.{kind}", operator_kind=kind, backend_families=(*FAMILIES, "multispecies"),
                      parameters=_PARAMETERS, conservation_law=_law_for_kind(kind), port_status="native",
                      description=_DESCRIPTIONS[kind])

    def factory(parameters=None):
        return BlocksOperator(info, parameters)

    factory.__module__ = __name__  # the module that may register the name again
    register_plugin(info, factory)


for _kind in _DESCRIPTIONS:
    _register(_kind)


@reorientation_term(coupling="channels", name="blocks.cue")
def cue(state, title="", program=(), values=None, ranges=None):
    """A cue built from blocks: every block adds a score to the channels of a node.

    Parameters
    ----------
    title : str
        Name of the cue.
    program : list
        The cues, a list of blocks (lgca.blocks.catalogue()).
    values : dict
        The parameters of the cue and their values.
    ranges : dict
        The limits of the parameters' sliders.
    """
    parameters = {"title": title, "program": program, "values": values}
    name = str(title or "").strip() or "blocks.cue"
    if getattr(state, "_sensing_only", False):
        raise ValueError(f"The cue '{name}' chooses in its blocks which species it senses; leave out sensed_species")
    compiled = _compile_for(state._lgca, parameters, "cue", name)
    state.fields_read |= compiled.analysis.fields_read
    with _explained(compiled, parameters, name):
        scores = compiled.function(state, **_plain_values(parameters))
        if not np.all(np.isfinite(scores.values if isinstance(scores, CellWeights) else scores)):
            raise ValueError("a strength or a direction is not a finite number, e.g. after a logarithm, a root or a "
                             "power; put the cue into an 'if' that leaves out the nodes where this happens")
        return scores
