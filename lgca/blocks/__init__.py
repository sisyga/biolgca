"""Interactions built from blocks: programs as data that biolgca checks, explains, writes as Python and runs.

A program is a list of statements, each a mapping ``{"block": type, argument: value, ...}``;
:func:`catalogue` lists the blocks. In a model it is the parameter of an operator::

    from lgca.blocks import operator_name

    program = [{"block": "divide", "p": {"block": "parameter", "name": "r_b"}, "into": "all"}]
    operator = {"name": operator_name(program),  # "blocks.birth_death"
                "parameters": {"title": "Growth", "program": program, "values": {"r_b": 0.2}}}

``biolgca studio`` builds such programs with the mouse. :func:`to_python` shows the rule as the Python code
that runs, as a start for rules that need more than blocks. The functions that this code uses besides the
operations of the lattice state (:mod:`lgca.blocks.operations`) are for rules written by hand as well.
"""

from __future__ import annotations

from .catalogue import catalogue
from .check import ProgramError, analyse, kind_of, model_context, operator_name
from .compiler import CompiledProgram, compile_program, to_python
from .operations import (
    away_from_centre,
    axis_scores,
    centre_distance,
    chance,
    direction_match,
    divide_and_die,
    divide_in_pairs,
    hill,
    mean_trait,
    move_cells,
    neighbor_mean,
    nematic_scores,
    node_positions,
    polar_order,
    ramp,
    ratio,
    relative_positions,
    reorient,
    rest_or_move,
    rotate,
    switch_cells,
    unit_vectors,
)
from .operators import BlocksOperator
from .words import describe, place_in_words

__all__ = [
    "BlocksOperator",
    "CompiledProgram",
    "ProgramError",
    "analyse",
    "away_from_centre",
    "axis_scores",
    "catalogue",
    "centre_distance",
    "chance",
    "check",
    "compile_program",
    "describe",
    "direction_match",
    "divide_and_die",
    "divide_in_pairs",
    "fields_read",
    "hill",
    "kind_of",
    "mean_trait",
    "model_context",
    "move_cells",
    "neighbor_mean",
    "nematic_scores",
    "node_positions",
    "operator_name",
    "place_in_words",
    "polar_order",
    "ramp",
    "ratio",
    "relative_positions",
    "reorient",
    "rest_or_move",
    "rotate",
    "switch_cells",
    "to_python",
    "unit_vectors",
]


def check(program, kind: str = "rule", values=None, context=None, title: str = "", ranges=None) -> dict:
    """Check a program and say what it does. Never raises for a malformed program.

    Parameters
    ----------
    program : list
        The statements, see :func:`catalogue`.
    kind : {"rule", "cue"}
        ``"cue"`` for a term of a :class:`~lgca.pipeline.ReorientationSpec`.
    values : mapping, optional
        The parameters of the rule, name -> number.
    context : mapping, optional
        The model (:func:`model_context`): whether it has the fields, traits, species and rest channels that the
        program uses. Without it the program is checked alone.
    title : str
        Name of the rule, for the Python code.
    ranges : mapping, optional
        Limits of the parameters' sliders, name -> ``[low, high]``.

    Returns
    -------
    dict
        ``ok``; ``operator`` and ``kind`` of the rule; ``issues``, a list of ``{"level": "error" or "warning",
        "message", "path"}`` whose path leads to the block (``["program", 0, "p"]``) or parameter
        (``["values", "r_b"]``) in question; ``families``, the model families in which the program works;
        ``text``, the program in words; ``sentences``, the part of the text about each statement of a rule without
        errors; ``python``, its source, or None if there are errors.

    Examples
    --------
    >>> from lgca.blocks import check
    >>> answer = check([{"block": "die", "p": {"block": "parameter", "name": "r_d"}}])
    >>> answer["ok"], answer["issues"][0]["message"]
    (False, "The parameter 'r_d' has no value yet. Give it one in the list of parameters.")
    """
    title = title if isinstance(title, str) else ""
    analysis = analyse(program, kind, values, context)
    issues = [*analysis.issues, *_range_issues(ranges, values)]
    ok = not any(issue["level"] == "error" for issue in issues)
    operator = "cue" if analysis.kind == "cue" else analysis.kind
    return {"ok": ok, "operator": f"blocks.{operator}", "kind": operator, "issues": issues,
            "families": list(analysis.families), "text": describe(program, values, context, kind),
            "sentences": [describe([block], values, context) for block in program]
            if kind != "cue" and ok and isinstance(program, (list, tuple)) else [],
            "python": to_python(program, values, title=title, kind=kind, context=context) if ok else None}


def fields_read(program) -> set[str]:
    """Names of the fields that a program reads or changes, e.g. for a graph of the model. Never raises."""
    analysis = analyse(program, "cue" if kind_of(program) == "cue" else "rule")
    return analysis.fields_read | analysis.fields_written


def _range_issues(ranges, values):
    from collections.abc import Mapping

    from .check import _number, _shown

    issues = []
    if ranges is None:
        return issues
    if not isinstance(ranges, Mapping):
        return [{"level": "error", "message": "The ranges must map the names of the parameters to [low, high].",
                 "path": ["ranges"]}]
    for name, limits in ranges.items():
        pair = [_number(limit) for limit in limits] if isinstance(limits, (list, tuple)) else []
        if len(pair) != 2 or None in pair or pair[0] >= pair[1]:
            issues.append({"level": "warning", "path": ["ranges", str(name)], "message": (
                f"The range of '{_shown(name)}' needs two numbers, the smaller one first.")})
    return issues
