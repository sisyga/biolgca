"""The designs of biolgca Studio: every one has all colours, and text can be read on all grounds (WCAG AA)."""

import re
from pathlib import Path

import pytest

STATIC = Path(__file__).parents[1] / "lgca" / "studio" / "static"
CSS = "".join((STATIC / "css" / name).read_text(encoding="utf-8") for name in ("tokens.css", "themes.css", "painted.css"))
LISTED = re.findall(r"\{ name: '([\w-]+)'(.*?)\},?\n", (STATIC / "js" / "app" / "themes.js").read_text(encoding="utf-8"))
NAMES = [name for name, _ in LISTED]


def tokens(name):
    """The colours of a design; those that it does not set come from the light one, as in the page."""
    found = {}
    for selector, body in re.findall(r"([^{}]+)\{([^{}]*)\}", re.sub(r"/\*.*?\*/", "", CSS, flags=re.DOTALL)):
        if any(part.strip() in (":root", f'[data-theme="{name}"]') for part in selector.split(",")):
            found.update(re.findall(r"--([\w-]+):\s*(#[0-9a-f]{6})\b", body))
    return found


def luminance(colour):
    parts = [int(colour[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    r, g, b = (v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in parts)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(first, second):
    low, high = sorted((luminance(first), luminance(second)))
    return (high + 0.05) / (low + 0.05)


def test_the_designs_are_listed():
    assert len(NAMES) >= 10 and len(set(NAMES)) == len(NAMES)
    for name, rest in LISTED:
        centre = re.search(r"centre: '([\w-]+)'", rest)
        assert f'[data-theme="{name}"]' in CSS
        assert centre is None or centre[1] in NAMES


@pytest.mark.parametrize("name", NAMES)
def test_text_can_be_read(name):
    c = tokens(name)
    pairs = [(ink, ground) for ink in ("ink", "ink-2", "ink-3") for ground in ("bg", "panel", "panel-2")]
    pairs += [("ink", "panel-3"), ("ink-2", "panel-3"), ("accent", "panel"), ("accent", "panel-2"), ("accent", "accent-soft"),
              ("accent-ink", "accent"), ("ok", "panel"), ("tip-ink", "tip")]
    pairs += [(state, ground) for state in ("danger", "warn", "info") for ground in ("panel", f"{state}-soft")]
    pairs += [(group, "panel") for group in ("movement", "growth", "switching", "fields", "custom", "evolution", "sensing",
                                             "logic", "maths", "directions")]
    faint = {f"{ink} on {ground}": round(contrast(c[ink], c[ground]), 2) for ink, ground in pairs
             if contrast(c[ink], c[ground]) < 4.5}
    assert not faint


@pytest.mark.parametrize("name, rest", LISTED)
def test_the_lattice_view(name, rest):
    """WebGL takes the colour of the field from themes.js, the page around it from the style sheet."""
    centre = re.search(r"centre: '([\w-]+)'", rest)
    c = tokens(centre[1] if centre else name)
    assert all(contrast(c[ink], c[ground]) >= 4.5 for ink in ("st-on", "st-on-2", "st-on-3") for ground in ("st-field", "st-bar"))
    if "paper: true" not in rest:
        assert re.search(r"field: '(#\w+)'", rest)[1] == c["st-field"]
