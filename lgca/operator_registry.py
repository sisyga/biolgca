"""Focused registry mechanics for interaction operators."""

from __future__ import annotations

import dataclasses
import inspect
from typing import Callable, Mapping, Any

from .operator_base import InteractionOperator, PluginInfo


PluginFactory = Callable[[Mapping[str, Any] | None], InteractionOperator]


class UnknownPluginError(KeyError):
    """No plugin is registered under the name.

    A subclass of ``KeyError``, so that callers can tell an unknown name from a
    ``KeyError`` raised while a registered operator is built or validated.
    """


def register_function(registry: dict[str, Callable], name: str, function: Callable, replace: bool, kind: str) -> None:
    """Register a ``kind`` of function (a switch cue, a reaction, a mutation effect) under ``name``.

    As for plugins, the module that registered a name may register it again
    (re-running a notebook cell), another one needs ``replace=True``.
    """
    previous = registry.get(name)
    if previous is not None and not replace:
        module = getattr(previous, "__module__", None)
        if module != getattr(function, "__module__", None):
            raise ValueError(f"The {kind} {name!r} is already registered by module {module!r}. "
                             "Choose another name or pass replace=True.")
    registry[name] = function


def reserved_parameters(function: Callable, reserved, arguments: int) -> list[str]:
    """The parameters of ``function``, after its first ``arguments`` arguments, whose names are ``reserved``."""
    try:
        parameters = list(inspect.signature(function).parameters)[arguments:]
    except ValueError:  # a compiled function without a signature
        return []
    return [name for name in parameters if name in reserved]


class PluginRegistry:
    """Collision-safe registry for explicitly imported simulation plugins."""

    def __init__(self):
        self._plugins: dict[str, tuple[PluginInfo, PluginFactory]] = {}
        self._aliases: dict[str, str] = {}

    def register(self, info: PluginInfo, factory: PluginFactory, replace: bool = False) -> None:
        """Register ``factory`` under ``info.name`` and its aliases.

        Registering a name again from the module that registered it first
        replaces the entry, so re-running a notebook cell works. Replacing a
        plugin from another module, such as a built-in, requires
        ``replace=True``, and so does a name that is an alias of another
        plugin, which loses the alias. A rejected registration changes nothing.
        """
        previous = self._plugins.get(info.name)
        if previous is not None and not replace:
            previous_module = getattr(previous[1], "__module__", None)
            if previous_module != getattr(factory, "__module__", None):
                raise ValueError(
                    f"Plugin name {info.name!r} is already registered by module "
                    f"{previous_module!r}. Choose another name or pass replace=True."
                )
        own_aliases = {alias for alias, name in self._aliases.items() if name == info.name}
        occupied = (set(self._plugins) - {info.name}) | (set(self._aliases) - own_aliases)
        owner = self._aliases.get(info.name)
        if owner is not None and not replace:
            raise ValueError(f"Plugin name {info.name!r} is already registered as an alias of {owner!r}. "
                             "Choose another name or pass replace=True.")
        aliases = tuple(info.aliases)
        if len(set(aliases)) != len(aliases):
            raise ValueError(f"Plugin {info.name!r} declares duplicate aliases.")
        for alias in aliases:
            if alias == info.name or alias in occupied:
                raise ValueError(
                    f"Plugin alias {alias!r} is already registered as a name or alias."
                )
        for alias in own_aliases:
            del self._aliases[alias]
        if owner is not None:
            del self._aliases[info.name]
            owner_info, owner_factory = self._plugins[owner]
            kept = tuple(alias for alias in owner_info.aliases if alias != info.name)
            self._plugins[owner] = (dataclasses.replace(owner_info, aliases=kept), owner_factory)
        self._plugins[info.name] = (info, factory)
        for alias in aliases:
            self._aliases[alias] = info.name

    def resolve(self, name: str) -> PluginFactory:
        canonical = self._aliases.get(name, name)
        try:
            return self._plugins[canonical][1]
        except KeyError as exc:
            raise UnknownPluginError(f"Unknown plugin {name!r}.") from exc

    def describe(self, name: str) -> PluginInfo:
        canonical = self._aliases.get(name, name)
        try:
            return self._plugins[canonical][0]
        except KeyError as exc:
            raise UnknownPluginError(f"Unknown plugin {name!r}.") from exc

    def list(self, kind: str | None = None) -> list[PluginInfo]:
        plugins = [entry[0] for entry in self._plugins.values()]
        if kind is None or kind == "interaction":
            return sorted(plugins, key=lambda plugin: plugin.name)
        return sorted(
            [plugin for plugin in plugins if plugin.operator_kind == kind],
            key=lambda plugin: plugin.name,
        )
