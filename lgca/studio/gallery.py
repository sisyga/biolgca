"""The examples of the gallery."""

from __future__ import annotations


def gallery() -> list[dict]:
    from ..examples import example_gallery

    return [{"id": f"example:{info.name}", "title": info.title, "group": info.category, "question": info.question,
             "summary": info.question, "tags": list(info.concepts)} for info in example_gallery()]


def load(identifier: str):
    from ..examples import get_example_spec

    return get_example_spec(identifier.partition(":")[2])
