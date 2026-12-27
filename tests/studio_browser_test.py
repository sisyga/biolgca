"""biolgca Studio in a real browser: the way from the first page to a rule of one's own and back to a file.

Needs Playwright and its Chromium, which are not dependencies of the project; skipped without them::

    uv run --with playwright playwright install chromium
    uv run --with playwright python -m pytest tests/studio_browser_test.py

``STUDIO_BROWSER=firefox`` takes another browser of Playwright; Firefox needs a display, or one that Xvfb makes.
``STUDIO_BROWSER=msedge`` or ``chrome`` takes the browser that is installed on the computer.
"""

import csv
import json
import os

import numpy as np
import pytest
from scipy import stats

pytest.importorskip("tornado")
sync_api = pytest.importorskip("playwright.sync_api")

from lgca.studio.server import Running

pytestmark = pytest.mark.needs_threads
STORE = "const s = await import('/static/js/store.js');"


@pytest.fixture(scope="module")
def studio():
    running = Running(None, port=0, token="browser-test").start()
    yield running
    running.stop()


@pytest.fixture(scope="module")
def browser():
    name = os.environ.get("STUDIO_BROWSER", "chromium")
    options = {"headless": not os.environ.get("DISPLAY")} if name == "firefox" else {}
    if name in ("chromium", "chrome", "msedge"):
        options["args"] = ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"]
    if name in ("chrome", "msedge"):
        name, options["channel"] = "chromium", name
    with sync_api.sync_playwright() as playwright:
        try:
            browser = getattr(playwright, name).launch(**options)
        except sync_api.Error as exc:
            pytest.skip(f"no browser: {exc}")
        yield browser
        browser.close()


@pytest.fixture
def page(studio, browser):
    """A window of its own on the first example; an error of the page fails the test."""
    context = browser.new_context(viewport={"width": 1440, "height": 900}, accept_downloads=True)
    page, errors = context.new_page(), []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.set_default_timeout(20_000)
    page.goto(studio.url)
    until(page, "!!s.doc.value && !!s.info.value && !!s.frame.value")
    yield page
    context.close()
    assert not errors


def state(page, expression):
    """The value of a JavaScript expression in which ``s`` is the store of the page."""
    return page.evaluate(f"async () => {{ {STORE} return {expression}; }}")


def until(page, expression):
    """Wait until the expression is true; ``wait_for_function`` takes the promise of an async function for true."""
    for _ in range(400):
        if state(page, expression):
            return
        page.wait_for_timeout(50)
    raise AssertionError(f"still not true: {expression}")


def test_play_change_a_parameter_and_go_on(page):
    page.click('[data-tour="play"]')
    until(page, "s.status.value.step > 3")
    run = state(page, "s.info.value.run")
    slider = page.locator("#panel-rules input[type=range]").first
    slider.focus()
    slider.press("ArrowRight")
    until(page, "s.canUndo.value")
    step = state(page, "s.status.value.step")
    until(page, f"s.status.value.step > {step} + 2")
    assert state(page, "s.info.value.run") == run  # the cells stay
    page.click('[data-tour="play"]')
    until(page, "!s.status.value.playing")


def test_every_example_of_the_first_group_opens(page):
    names = page.evaluate("async () => (await (await fetch('/api/gallery')).json()).map(({id}) => id).filter((id) => id.startsWith('start:'))")
    assert len(names) >= 10
    for name in names:
        page.evaluate(f"""async () => {{ {STORE} const c = await import('/static/js/connection.js');
            s.openDocument(await c.api('gallery/{name}')); }}""")
        title = state(page, "s.doc.value.model.description.title")
        until(page, "s.info.value && s.status.value.step === 0 && !s.status.value.busy")
        assert state(page, "s.problems.value.filter(({level}) => level === 'error').length") == 0, title


def test_a_rule_from_a_template_runs_and_is_saved(page, tmp_path):
    page.click('[data-tour="add-rule"]')
    page.click("text=Contact inhibition")
    until(page, "s.ui.value.screen === 'builder'")
    page.wait_for_selector(".blocklyBlockCanvas .blocklyDraggable")
    page.wait_for_selector("text=In the model")
    page.click("text=Done")
    until(page, "s.ui.value.screen === 'model'")
    page.keyboard.press(".")
    until(page, "s.status.value.step >= 1")
    page.click('[data-tour="save"]')
    with page.expect_download() as download:
        page.click("[role=menu] >> text=/model file/i")
    download.value.save_as(tmp_path / "model.json")
    operators = json.loads((tmp_path / "model.json").read_text(encoding="utf-8"))["model"]["dynamics"]["operators"]
    assert any(operator.get("name", "").startswith("blocks.") for operator in operators)

    from lgca.model import load_model_spec, run_model

    assert run_model(load_model_spec(tmp_path / "model.json"), showprogress=False).lgca.cell_density.sum() > 0


CELLS = "s.frame.value.counts.reduce((sum, n) => sum + n, 0)"


def test_a_comparison_shows_what_its_table_says(page, tmp_path):
    """The mean and the 95% interval on the screen, calculated again from the file."""
    page.click("text=Compare parameter values")
    page.fill(".sweep-axis input >> nth=2", "3")
    page.press(".sweep-axis input >> nth=2", "Tab")
    page.click("text=/Run \\d+ simulations/")
    page.wait_for_selector("text=15 of 15 runs", timeout=60_000)
    box = page.locator(".sweep-figure svg").bounding_box()
    page.mouse.click(box["x"] + 0.98 * box["width"], box["y"] + 0.5 * box["height"])  # the highest value
    shown = page.locator(".sweep-foot .num").inner_text()
    assert "Band: 95% interval of the mean." in page.locator(".sweep-figure").inner_text()
    with page.expect_download() as download:
        page.click("text=Table")
    download.value.save_as(tmp_path / "runs.csv")
    with open(tmp_path / "runs.csv", newline="") as file:
        rows = list(csv.DictReader(file))
    parameter = next(iter(rows[0]))
    values = [float(row["alignment"]) for row in rows if float(row[parameter]) == max(float(row[parameter]) for row in rows)]
    mean, half = np.mean(values), stats.t.ppf(0.975, 4) * stats.sem(values)
    found = [float(number) for number in shown.partition(": ")[2].split(" ± ")]
    assert len(values) == 5 and found == [pytest.approx(mean, rel=1e-3), pytest.approx(half, rel=0.05)]


def stroke(page, *points):
    """Draw with the mouse through points given as parts of the width and height of the lattice view."""
    box = page.locator("canvas.lattice").bounding_box()
    places = [(box["x"] + x * box["width"], box["y"] + y * box["height"]) for x, y in points]
    page.mouse.move(*places[0])
    page.mouse.down()
    for place in places[1:]:
        page.mouse.move(*place, steps=6)
    page.mouse.up()


def test_a_drawing_is_the_start_of_the_model(page):
    page.get_by_role("tab", name="Setup").click()
    page.get_by_role("button", name="Draw", exact=True).last.click()
    page.get_by_role("region", name="Drawing the start").wait_for()
    until(page, f"s.status.value.step === 0 && {CELLS} === 0")
    stroke(page, (0.4, 0.4), (0.6, 0.6))
    until(page, "s.past.value.length === 2")
    first = state(page, CELLS)
    stroke(page, (0.6, 0.4), (0.4, 0.6))
    until(page, f"s.past.value.length === 3 && {CELLS} > {first}")
    page.keyboard.press("Control+z")  # stroke by stroke
    until(page, f"{CELLS} === {first}")
    page.click('[data-tour="play"]')  # the run begins: the brush is put away
    until(page, "s.status.value.step > 3 && !s.ui.value.drawing")
    page.click('[data-tour="play"]')
    page.click('[data-tour="transport"] .transport-main button:first-child')
    until(page, f"s.status.value.step === 0 && {CELLS} === {first}")
    page.wait_for_timeout(700)  # the browser keeps the model
    page.reload()
    until(page, f"!!s.frame.value && {CELLS} === {first}")


OUTSIDE = """() => [...document.querySelectorAll('button, input, select, a, [role=dialog]')].filter((item) => {
  const box = item.getBoundingClientRect();
  return box.width && getComputedStyle(item).visibility !== 'hidden' && (box.left < -1 || box.right > innerWidth + 1)
    && !item.closest('.blocklySvg, .py-code');
}).map((item) => item.ariaLabel || item.textContent)"""


def test_a_phone_reaches_every_button(page):
    """The way to a rule of one's own and a comparison in an upright phone; panels over the lattice get out of the way."""
    page.set_viewport_size({"width": 390, "height": 844})
    assert page.evaluate(OUTSIDE) == []
    page.get_by_role("button", name="Rules and setup").click()
    page.click('[data-tour="add-rule"]')
    page.wait_for_selector("text=Contact inhibition")
    assert page.evaluate(OUTSIDE) == []
    page.click("text=Contact inhibition")
    page.wait_for_selector(".blocklyBlockCanvas .blocklyDraggable")
    assert not state(page, "s.ui.value.drawer")
    assert page.evaluate(OUTSIDE) == []
    page.click("text=Done")
    page.get_by_role("button", name="Show measurements").or_(page.get_by_role("button", name="Hide measurements")).click()
    page.click("text=Compare parameter values")
    page.wait_for_selector("text=/Run \\d+ simulations/")
    assert page.evaluate(OUTSIDE) == []
