"""The guided lessons: files ``lessons/<id>.json`` that the page walks a student through (js/lessons).

A lesson holds a start document and steps with their conditions (docs/development/studio.md, "Lessons"). The
server only reads the files; the page checks the steps and applies "Do it for me".
"""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path

from . import documents

__all__ = ["lesson", "lessons"]

FOLDER = Path(__file__).with_name("lessons")
IN_LIST = ("title", "minutes", "level", "summary", "learn", "picture")


@cache
def _files() -> dict[str, dict]:
    found = {path.stem: json.loads(path.read_text(encoding="utf-8")) for path in FOLDER.glob("*.json")}
    return dict(sorted(found.items(), key=lambda item: item[1]["order"]))


def lessons() -> list[dict]:
    """What the list of lessons shows, in the order in which they build on each other."""
    return [{"id": name, "steps": len(entry["steps"]), **{key: entry[key] for key in IN_LIST if key in entry}}
            for name, entry in _files().items()]


def lesson(identifier: str) -> dict:
    """One lesson with its document and its steps; a ``DocumentError`` if there is none of that name."""
    try:
        return {"id": identifier, **_files()[identifier]}
    except KeyError:
        raise documents.DocumentError(f"There is no lesson “{identifier}”. Open the list of lessons to see all.") from None
