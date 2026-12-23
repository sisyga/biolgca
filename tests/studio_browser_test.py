"""biolgca Studio in a real browser: the way from the first page to a rule of one's own and back to a file.

Needs Playwright and its Chromium, which are not dependencies of the project; skipped without them::

    uv run --with playwright playwright install chromium
    uv run --with playwright python -m pytest tests/studio_browser_test.py

``STUDIO_BROWSER=firefox`` takes another browser of Playwright; Firefox needs a display, or one that Xvfb makes.
``STUDIO_BROWSER=msedge`` or ``chrome`` takes the browser that is installed on the computer.
"""

import json
import os

import pytest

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


def test_the_knob_of_the_time_line_can_be_grabbed_at_its_edge(page):
    page.click('[data-tour="play"]')
    until(page, "s.status.value.step > 12")
    page.click('[data-tour="play"]')
    until(page, "!s.status.value.playing")
    box = page.locator(".history-bar .track").bounding_box()
    y = box["y"] + box["height"] / 2
    page.mouse.move(box["x"] + box["width"] + 4, y)  # the right half of the knob lies beyond the track
    page.mouse.down()
    page.mouse.move(box["x"] + box["width"] / 3, y, steps=6)
    page.mouse.up()
    page.wait_for_selector("text=Continue from here")


def test_the_measurements_follow_the_time_line(page):
    page.click('[data-tour="play"]')
    until(page, "s.status.value.step > 12")
    page.click('[data-tour="play"]')
    until(page, "!s.status.value.playing")
    page.locator(".history-bar .track").focus()
    page.keyboard.press("Home")
    page.get_by_text("at step 0", exact=True).first.wait_for()
    chart = page.locator(".plot[aria-label=Alignment]")
    assert float(chart.locator(".now").inner_text()) == pytest.approx(state(page, "s.series.values.alignment[0]"), abs=1e-3)
    page.keyboard.press("End")
    page.wait_for_function("document.querySelector('.plot[aria-label=Alignment] .plot-at').textContent === ''")
    assert float(chart.locator(".now").inner_text()) == pytest.approx(state(page, "s.series.values.alignment.at(-1)"), abs=1e-3)


def test_a_pressed_suggestion_names_its_change(page):
    page.get_by_role("button", name="Strength β = 0.2").click()
    page.get_by_role("button", name="Undo: Set").wait_for()
    page.locator(".history-bar .change[aria-label*='= 0.2, step']").wait_for(state="attached")
    page.click('[data-tour="play"]')


def test_a_design_reaches_every_part_of_the_page_and_stays(page):
    ground = "getComputedStyle(document.querySelector('.topbar')).backgroundColor"
    before = state(page, ground)
    page.get_by_role("button", name="Design", exact=True).click()
    page.get_by_role("radio", name="Darcula").click()
    page.get_by_role("radio", name="Darcula", checked=True).wait_for()
    assert state(page, ground) == "rgb(49, 51, 53)" != before
    page.keyboard.press("ArrowRight")  # the arrow keys try the next one
    page.get_by_role("radio", name="VS Code dark", checked=True).wait_for()
    page.get_by_role("radio", name="VS Code light").click()
    page.keyboard.press("Escape")
    assert state(page, "document.documentElement.dataset.theme") == "vscode-light"
    assert page.locator(".centre").get_attribute("data-theme") == "vscode-dark"  # the lattice stays on dark ground
    page.reload()
    until(page, "!!s.frame.value")
    assert state(page, "document.documentElement.dataset.theme") == "vscode-light"
    page.keyboard.press("t")
    assert state(page, "document.documentElement.dataset.theme") == "vscode-dark"


@pytest.mark.parametrize("theme", ["dark", "light", "atelier"])
def test_a_number_can_be_read_while_it_is_typed_into_a_block(page, theme):
    page.evaluate(f"async () => {{ {STORE} s.setUi({{ theme: '{theme}' }}); }}")
    page.click('[data-tour="add-rule"]')
    page.click("text=Logistic growth")
    page.wait_for_selector("text=In the model")
    page.locator(".blocklyBlockCanvas .blocklyEditableField", has_text="1").last.click()
    field = page.locator(".blocklyWidgetDiv input")
    field.fill("max share")
    ink, wanted = field.evaluate("(e) => { const probe = document.createElement('i'); probe.style.color = 'var(--ink)'; e.parentElement.append(probe); return [getComputedStyle(e).color, getComputedStyle(probe).color]; }")
    assert ink == wanted
    page.keyboard.press("Escape")


def test_a_slider_keeps_its_scale_while_it_is_dragged_back(page):
    row = page.locator("#panel-rules .slider-field").first
    number, slider = row.locator("input.number"), row.locator("input[type=range]")
    number.fill("24")  # far beyond the end of the slider: the scale widens
    number.press("Enter")
    page.wait_for_function("document.querySelector('#panel-rules .slider-field input[type=range]').max === '24'")
    box = slider.bounding_box()
    y = box["y"] + box["height"] / 2
    page.mouse.move(box["x"] + box["width"] - 7, y)
    page.mouse.down()
    for share in (0.9, 0.8, 0.7, 0.6, 0.5):
        page.mouse.move(box["x"] + share * box["width"], y)
        page.wait_for_timeout(80)
    page.mouse.up()
    assert 10 < float(number.input_value()) < 14


def test_a_finished_lesson_stays_finished(page):
    lessons = "const l = await import('/static/js/lessons/state.js');"
    page.evaluate(f"async () => {{ {lessons} await l.startLesson('first_model'); }}")
    page.wait_for_selector(".lesson")
    page.evaluate(f"async () => {{ {lessons} l.goTo(l.lesson.value.steps.length - 1); }}")
    page.click(".lesson-nav >> text=Finish")
    page.reload()
    assert page.evaluate(f"async () => {{ {lessons} return l.finished.value.first_model > 0; }}")


def test_a_name_with_a_space_becomes_a_name_for_python(page):
    page.evaluate(f"""async () => {{ {STORE} s.edit('Add a field', (draft) => {{ draft.model.state.fields = {{ signal: 1 }}; }}); s.setUi({{ tab: 'setup' }}); }}""")
    if not page.get_by_label("Name of the field").is_visible():
        page.click(".su-item-head >> text=signal")
    name = page.get_by_label("Name of the field")
    name.fill("growth factor")
    name.press("Enter")
    until(page, "'growth_factor' in s.doc.value.model.state.fields")


@pytest.mark.parametrize("name", ["birth_death", "polar_alignment"])
def test_a_rule_added_to_go_or_grow_keeps_the_places_of_the_types(page, name):
    """The switch between moving and resting type stops the run at the first cell in a channel of the other type."""
    page.evaluate("""async (name) => {
        const s = await import('/static/js/store.js'), c = await import('/static/js/connection.js');
        s.openDocument(await c.api('gallery/start:go_or_grow'));
        (await import('/static/js/rules/actions.js')).addRule(name);
    }""", name)
    until(page, "s.info.value?.operators?.length === 4 || s.doc.value.model.dynamics.operators.length === 4")
    added = state(page, "s.doc.value.model.dynamics.operators.at(-1)")
    assert added["parameters"]["channels"] == ("rest" if name == "birth_death" else "velocity")
    assert page.get_by_text("go to any channel here").count() == 0
    page.evaluate("""async () => { const s = await import('/static/js/store.js');
        s.edit('All channels', (draft) => { delete draft.model.dynamics.operators.at(-1).parameters.channels; }); }""")
    page.get_by_text("go to any channel here").wait_for()
    page.get_by_role("button", name="Only cells in").click()
    page.get_by_text("go to any channel here").wait_for(state="detached")
    page.keyboard.press("Space")
    until(page, "s.status.value.step > 70")
    assert state(page, "s.problems.value.length") == 0
