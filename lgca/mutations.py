"""Mutations of cell traits when identity-based cells divide.

A mutation is an event: a daughter mutates with some probability and then
its traits change by random effects. Growth rules such as ``birth_death`` and
``go_or_grow.growth`` take a ``mutation`` parameter::

    "mutation": {
        "probability": 0.01,                               # per daughter, default 1
        "traits": {
            "r_b": {"value": 1.1, "operation": "multiply"},  # a fixed effect
            "kappa": {"distribution": "normal", "scale": 0.2},  # added by default
        },
    }

With ``new_family=True`` every daughter that mutates founds a new family.
The probability may respond to cues of the cell's surroundings, e.g. the
local density, or be given as a weight ``w`` in the Boltzmann form, for the
probability ``w / (1 + w)`` (see :mod:`lgca.switching`), and ``"when": {"alignment": 0}``
(or a range, ``[low, high]``) limits an event to the cells whose trait has
that value. ``trait_switch`` applies the same events to living cells.
A list of such blocks gives independent kinds of mutation, each with its own
probability, applied in the listed order (e.g. driver and passenger
mutations). A dict of traits without ``"traits"`` is short for one block with
probability 1, e.g. ``{"kappa": 0.2}``; a number as an effect is the standard
deviation of a normal change.

An effect is one of

``{"distribution": name, **parameters}``
    a draw from ``numpy.random.Generator.<name>``, e.g. ``"normal"`` with
    ``loc`` and ``scale``, ``"exponential"`` with ``scale``, ``"gamma"``,
    ``"lognormal"``, ``"uniform"`` or ``"choice"`` with ``a`` (and ``p``);
``{"value": v}``
    the same effect ``v`` for every mutating daughter;
``{"function": name, **parameters}``
    a function registered with :func:`mutation_effect`, called as
    ``function(rng, size, **parameters)``; in Python the function itself may
    be passed instead of the dict.

and may add ``"operation"`` (``"add"``, the default, ``"subtract"``,
``"multiply"`` or ``"set"``, which replaces the trait by the effect: how the
effect changes the trait) and ``"bounds"``
(``[low, high]``, either may be ``None``) with ``"at_bounds"``: ``"clip"``
(default) sets values beyond a bound to it, ``"redraw"`` draws the effect
again, which truncates the distribution (a normal change then follows a
truncated normal).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from .operator_base import array_defaults, read_only
from .operator_registry import register_function, reserved_parameters
from .provenance import source_hash
from .switching import Probability, parse_probability

__all__ = ["mutation_effect"]

_EFFECTS: dict[str, Callable] = {}
_DISTRIBUTIONS = frozenset({
    "beta", "binomial", "chisquare", "choice", "exponential", "f", "gamma", "geometric", "gumbel",
    "hypergeometric", "laplace", "logistic", "lognormal", "logseries", "negative_binomial",
    "noncentral_chisquare", "noncentral_f", "normal", "pareto", "poisson", "power", "rayleigh",
    "standard_cauchy", "standard_exponential", "standard_gamma", "standard_normal", "standard_t",
    "triangular", "uniform", "vonmises", "wald", "weibull", "zipf",
})
_EFFECT_KEYS = ("distribution", "value", "function", "operation", "bounds", "at_bounds")
_OPERATIONS = ("add", "subtract", "multiply", "set")
_REDRAWS = 100


def mutation_effect(function: Callable | None = None, *, name: str | None = None, replace: bool = False):
    """Register ``function(rng, size, **parameters)`` as a distribution of mutation effects.

    The function returns ``size`` effects, an array of shape ``(size,)``, which
    change a trait like the draws of a NumPy distribution (see
    :mod:`lgca.mutations`); any other shape raises. Model files refer to
    it by name, ``{"function": "driver_effect", "scale": 0.1}``. A name that
    another module registered is refused unless ``replace=True``. The keys of
    an effect (``operation``, ``bounds``, ``at_bounds``, ``function``,
    ``distribution``, ``value``) cannot be parameters of the function.

    Examples
    --------
    >>> import numpy as np
    >>> from lgca import mutation_effect
    >>> @mutation_effect
    ... def mostly_small(rng, size, scale=0.01, large=0.1, p_large=0.05):
    ...     '''Small effects, and now and then a large one.'''
    ...     return np.where(rng.random(size) < p_large, large, rng.exponential(scale, size))
    """
    def register(function):
        reserved = reserved_parameters(function, _EFFECT_KEYS, 2)
        if reserved:
            raise TypeError(f"{name or function.__name__}: {', '.join(reserved)} are keys of the effect and never "
                            "reach the function; rename the parameter")
        source_hash(function)  # for the provenance of runs, while the file holds the code that is defined
        register_function(_EFFECTS, name or function.__name__, function, replace, "mutation effect")
        return function

    return register(function) if function is not None else register


@dataclass(frozen=True)
class _Effect:
    draw: Callable  # draw(rng, size) -> effects
    operation: str
    low: float
    high: float
    redraw: bool

    def apply(self, rng, values):
        def changed(values, size):
            return self._changed(values, self.draw(rng, size))

        if self.redraw:
            return _finite(_redrawn(rng, values, changed, self.low, self.high))
        return _finite(np.clip(changed(values, len(values)), self.low, self.high))

    def _changed(self, values, effects):
        effects = np.asarray(effects, dtype=float)
        if effects.shape != values.shape:  # one number would give all daughters of the step the same effect
            raise ValueError(f"a mutation effect must give one value per daughter, shape {values.shape}, got shape "
                             f"{effects.shape}; pass size to the random draw, e.g. rng.normal(0, scale, size), or "
                             "write {'value': v} for the same effect in all")
        if not np.all(np.isfinite(effects)):
            raise ValueError("mutation effects must contain finite values")
        with np.errstate(over="ignore"):  # apply clips a result beyond the float range or rejects it
            if self.operation == "add":
                return values + effects
            if self.operation == "subtract":
                return values - effects
            if self.operation == "set":
                return effects.copy()
            return values * effects


def _redrawn(rng, values, changed, low, high):
    """``changed(values, size)``, drawn again for every value that falls outside the bounds."""
    new = changed(values, len(values))
    for _ in range(_REDRAWS):
        outside = (new < low) | (new > high)
        if not outside.any():
            return new
        new[outside] = changed(values[outside], int(outside.sum()))
    raise ValueError(f"mutation effects keep falling outside the bounds [{low}, {high}] "
                     f"after {_REDRAWS} draws; use 'at_bounds': 'clip'")


def _finite(traits):
    """Mutated traits; finite effects can still overflow them, e.g. a factor applied again and again."""
    if not np.all(np.isfinite(traits)):
        raise ValueError("mutated traits must stay finite; limit the trait with 'bounds' or use "
                         "smaller effects")
    return traits


@dataclass(frozen=True)
class _Mutation:
    probability: Probability
    traits: dict[str, _Effect]
    when: dict[str, tuple[float, float]]  # trait -> the range of values of the cells it applies to


def parse_mutation(mutation, name: str = "mutation") -> list[_Mutation]:
    """The kinds of mutation in a ``mutation`` parameter (see the module docstring).

    ``name`` is the parameter's name in error messages, e.g. ``"switch"``.
    """
    if mutation is None:
        return []
    blocks = [mutation] if isinstance(mutation, Mapping) else list(mutation)
    parsed = []
    for index, block in enumerate(blocks):
        where = name if isinstance(mutation, Mapping) else f"{name}[{index}]"
        if not isinstance(block, Mapping):
            raise TypeError(f"{where} must be a dict with 'traits' (and 'probability'), got {block!r}")
        if "traits" not in block and {"probability", "when"} & set(block):
            raise ValueError(f"{where} has {sorted({'probability', 'when'} & set(block))} but no 'traits'; write e.g. "
                             "{'probability': 0.1, 'traits': {'r_b': 0.01}}")
        if "traits" not in block:  # a dict of traits: one kind of mutation, always
            block = {"traits": block}
        unknown = set(block) - {"probability", "traits", "when"}
        if unknown:
            raise ValueError(f"{where} has unknown keys {sorted(unknown)}; an event has "
                             f"'probability', 'traits' and 'when'")
        probability = parse_probability(block.get("probability", 1.0), f"{where}['probability']")
        traits = block["traits"] or {}
        if not isinstance(traits, Mapping):
            raise TypeError(f"{where}['traits'] must map trait names to effects, got {traits!r}")
        parsed.append(_Mutation(probability, {name: _effect(effect, f"{where}[{name!r}]")
                                              for name, effect in traits.items()},
                                _when(block.get("when") or {}, f"{where}['when']")))
    return parsed


def _when(conditions, where):
    """Trait -> (low, high): a value means that value, a list [low, high] a range (None: open)."""
    if not isinstance(conditions, Mapping):
        raise TypeError(f"{where} must map trait names to values or ranges, e.g. {{'alignment': 0}}")
    ranges = {}
    for name, condition in conditions.items():
        if isinstance(condition, (list, tuple)) or np.ndim(condition):
            if len(condition) != 2:
                raise ValueError(f"{where}[{name!r}] must be a value or a range [low, high]")
            low, high = (-np.inf if condition[0] is None else float(condition[0]),
                         np.inf if condition[1] is None else float(condition[1]))
        else:
            low = high = float(condition)
            if not np.isfinite(low):
                raise ValueError(f"{where}[{name!r}] must be a finite value or a range [low, high], "
                                 f"got {condition!r}")
        if not low <= high:
            raise ValueError(f"{where}[{name!r}] must give a value or a range [low, high] with low <= high")
        ranges[name] = (low, high)
    return ranges


def apply_mutations(state, daughters, mutations) -> np.ndarray:
    """Mutate the daughters (positions in ``state.cells``); returns the mask of daughters that mutated.

    Also changes the traits of any other cells, e.g. all living cells for a switch of traits.
    """
    cells, rng = state.cells, state.rng
    for mutation in mutations:  # every trait the events name or read, before the first one changes
        for name in (*mutation.when, *mutation.traits, *mutation.probability.traits):
            _require_trait(state, name)
    mutated = np.zeros(len(daughters), dtype=bool)
    for mutation in mutations:
        events = rng.random(len(daughters)) < mutation.probability.cells(state, daughters)
        for name, (low, high) in mutation.when.items():
            values = np.asarray(cells[name][daughters], dtype=float)
            events &= (values >= low) & (values <= high)
        mutated |= events
        which = daughters[events]
        # all effects of the event before any is written: a rejected effect leaves every trait as it was
        changed = {}
        for name, effect in mutation.traits.items():
            try:
                changed[name] = effect.apply(rng, np.asarray(cells[name][which], dtype=float))
            except ValueError as exc:
                raise ValueError(f"trait {name!r}: {exc}") from None
        for name, values in changed.items():
            cells.set_trait(which, name, values)
    return mutated


def _require_trait(state, name):
    if name not in state._lgca.props:
        raise ValueError(f"the cells have no trait {name!r}; declare it with StateSpec(traits={{{name!r}: ...}})")


def _effect(spec, where) -> _Effect:
    if callable(spec):
        return _Effect(_draw("function", spec, {}, where), "add", -np.inf, np.inf, False)
    if isinstance(spec, (int, float, np.integer, np.floating)) and not isinstance(spec, bool):
        spec = {"distribution": "normal", "scale": spec}
    if not isinstance(spec, Mapping):
        raise TypeError(f"{where} must be a number (standard deviation of a normal change), a dict "
                         f"or a function, got {spec!r}")
    spec = dict(spec)
    operation = spec.pop("operation", "add")
    if operation not in _OPERATIONS:
        raise ValueError(f"{where}['operation'] must be one of {_OPERATIONS}, got {operation!r}")
    bounds = spec.pop("bounds", None)
    low, high = (None, None) if bounds is None or np.size(bounds) == 0 else bounds
    low, high = -np.inf if low is None else float(low), np.inf if high is None else float(high)
    if not low <= high:
        raise ValueError(f"{where}['bounds'] must be [low, high] with low <= high")
    at_bounds = spec.pop("at_bounds", "clip")
    if at_bounds not in ("clip", "redraw"):
        raise ValueError(f"{where}['at_bounds'] must be 'clip' or 'redraw', got {at_bounds!r}")
    kinds = [key for key in ("distribution", "value", "function") if key in spec]
    if len(kinds) != 1:
        raise ValueError(f"{where} needs exactly one of 'distribution', 'value' or 'function', got {spec!r}")
    kind, source = kinds[0], spec.pop(kinds[0])
    draw = _draw(kind, source, spec, where)
    return _Effect(draw, operation, low, high, at_bounds == "redraw")


def _draw(kind, source, parameters: dict[str, Any], where) -> Callable:
    if kind == "value":
        if parameters:
            raise ValueError(f"{where}: a fixed 'value' takes no parameters, got {sorted(parameters)}")
        value = float(source)
        if not np.isfinite(value):
            raise ValueError(f"{where}['value'] must be finite")
        return lambda rng, size: np.full(size, value)
    if kind == "distribution":
        if source not in _DISTRIBUTIONS:
            raise ValueError(f"{where}['distribution'] must name a distribution of numpy.random.Generator, "
                             f"e.g. 'normal' or 'exponential', got {source!r}")
        return lambda rng, size: getattr(rng, source)(size=size, **parameters)
    function = source if callable(source) else _EFFECTS.get(source)
    if function is None:
        raise ValueError(f"{where}['function'] {source!r} is not registered; decorate it with "
                         f"lgca.mutation_effect (registered: {sorted(_EFFECTS) or 'none'})")
    parameters = read_only({**array_defaults(function), **parameters})
    return lambda rng, size: function(rng, size, **parameters)

