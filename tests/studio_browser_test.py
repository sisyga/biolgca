"""biolgca Studio in a real browser: the way from the first page to a rule of one's own and back to a file.

Needs Playwright and its Chromium, which are not dependencies of the project; skipped without them::

    uv run --with playwright playwright install chromium
    uv run --with playwright python -m pytest tests/studio_browser_test.py
"""

import json

import pytest

pytest.importorskip("tornado")
sync_api = pytest.importorskip("playwright.sync_api")

from lgca.studio.server import Running  # noqa: E402

pytestmark = pytest.mark.needs_threads
STORE = "const s = await import('/static/js/store.js');"


@pytest.fixture(scope="module")
def studio():
    running = Running(None, port=0, token="browser-test").start()
    yield running
    running.stop()


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as playwright:
        try:
            browser = playwright.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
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
    page.wait_for_function(f"async () => {{ {STORE} return !!s.info.value && !!s.frame.value; }}")
    yield page
    context.close()
    assert not errors


def state(page, expression):
    """The value of a JavaScript expression in which ``s`` is the store of the page."""
    return page.evaluate(f"async () => {{ {STORE} return {expression}; }}")


def until(page, expression):
    page.wait_for_function(f"async () => {{ {STORE} return {expression}; }}")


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
    page.wait_for_selector("text=Running")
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
