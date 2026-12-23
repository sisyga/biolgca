"""What the interface shows about rules, cues and lattices (docs/development/studio.md, "Catalogue")."""

from __future__ import annotations


def catalogue() -> dict:
    from ..plugins import list_plugins

    return {"version": "", "geometries": [], "groups": [], "switch_cues": [], "blocks": {"categories": [], "blocks": [], "templates": []},
            "rules": [{"name": info.name, "title": info.name, "kind": info.operator_kind, "summary": info.description,
                       "families": list(info.backend_families), "parameters": []} for info in list_plugins()]}
