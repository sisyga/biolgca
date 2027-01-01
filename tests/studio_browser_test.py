"""biolgca Studio in a real browser: the way from the first page to a rule of one's own and back to a file.

Needs Playwright and its Chromium, which are not dependencies of the project; skipped without them::

    uv run --with playwright playwright install chromium
    uv run --with playwright python -m pytest tests/studio_browser_test.py

``STUDIO_BROWSER=firefox`` takes another browser of Playwright; Firefox needs a display, or one that Xvfb makes.
``STUDIO_BROWSER=msedge`` or ``chrome`` takes the browser that is installed on the computer.
"""

import json
import os

import numpy as np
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


MOVE = """async ([id, geometries]) => {
    const s = await import('/static/js/store.js'), c = await import('/static/js/connection.js'), l = await import('/static/js/setup/lattice.js');
    const copy = () => structuredClone(s.doc.value), base = await c.api('gallery/' + id), direct = {}, chain = {};
    s.openDocument(structuredClone(base));
    const first = copy();
    for (const geometry of geometries) { s.openDocument(structuredClone(base)); if (geometry !== first.model.space.geometry) l.setGeometry(geometry); direct[geometry] = copy(); }
    s.openDocument(structuredClone(base));
    for (const geometry of geometries) { l.setGeometry(geometry); chain[geometry] = copy(); }
    l.setGeometry(first.model.space.geometry);
    return { first, direct, chain, last: copy() };
}"""


def test_every_example_starts_as_it_should_on_every_lattice(studio, page):
    names = page.evaluate("async () => (await (await fetch('/api/gallery')).json()).map(({id}) => id)")
    for name in names:
        moved = page.evaluate(MOVE, [name, ["lin", "cubic", "square", "moore", "hex"]])
        assert moved["last"]["model"] == moved["first"]["model"], name  # there and back
        first = start_of(moved["first"], studio)
        for geometry, document in moved["direct"].items():
            where, now = f"{name} on {geometry}", start_of(document, studio)
            assert moved["chain"][geometry]["model"] == document["model"], where  # the lattices in between leave no trace
            assert now["cells"] > 0, where
            if first["nodes"] == 1:
                assert now["nodes"] == 1 or first["edge"], where  # a seed stays a seed; at the edge it is a front
            elif first["width"] < 0.5:
                assert now["width"] < 0.7 and now["nodes"] >= 5, where  # a colony neither fills the lattice nor vanishes
            if now["cells"] > 200 and first["share"] > 0.6 and document["model"]["state"]["volume_exclusion"]:
                assert now["fill"] == pytest.approx(first["fill"], rel=0.25), where


def start_of(document, studio):
    """Cells and occupied nodes at the start, their share and width of the lattice, and how full
    its channels are."""
    from lgca.model import build_model
    from lgca.studio.documents import spec_from_document

    model = document["model"]
    lgca = build_model(spec_from_document(document, studio.studio.assets)[0]).lgca
    cells = np.asarray(lgca.cell_density[lgca.nonborder]).reshape(*model["space"]["dims"], -1).sum(-1)
    occupied = np.argwhere(cells > 0)
    return {"cells": int(cells.sum()), "nodes": len(occupied), "share": len(occupied) / cells.size, "edge": occupied[:, 0].min() == 0,
            "width": (np.ptp(occupied, axis=0) / model["space"]["dims"]).max(),
            "fill": cells.mean() / lgca.K}


def test_a_drawing_goes_with_the_model_to_other_lattices(page):
    page.click("text=Setup")
    page.evaluate(f"""async () => {{ {STORE} const c = await import('/static/js/connection.js'), k = await import('/static/js/setup/stage-start.js');
        s.edit('Layer', (d) => {{ d.model.state.density = null; d.model.state.nodes = {{ $pattern: 'cells', regions: [{{ shape: 'rectangle', species: 0, density: 1, channels: 'all', from: [0, 0], to: [0.1, 1] }}, {{ shape: 'disc', species: 0, density: 5, channels: 'all', center: [0.6, 0.5], radius: 0.1 }}] }}; }});
        await k.keepAsStart('Drawn'); }}""")
    assert "$array" in state(page, "s.doc.value.model.state.nodes")
    page.evaluate("async () => (await import('/static/js/setup/lattice.js')).setGeometry('cubic')")
    regions = state(page, "s.doc.value.model.state.nodes.regions")
    disc = next(region for region in regions if region["shape"] == "disc")
    assert len(disc["center"]) == 3 and disc["center"] == pytest.approx([0.6, 0.5, 0.5], abs=0.03)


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
    page.get_by_role("button", name="β = 0.2").click()
    page.get_by_role("button", name="Undo: Set").wait_for()
    page.locator(".history-bar .change[aria-label*='= 0.2, step']").wait_for(state="attached")
    page.click('[data-tour="play"]')


def test_suggestions_about_uptake_and_mutations_can_be_pressed(page):
    """They name a number that "Compare parameter values" offers, too; the sizes of mutations were missing there."""
    for name, label, value in (("start:spheroid", "Oxygen > uptake per cell = 0.05", 0.05),
                               ("zoo:evolving_front", "Mutation of daughters > typical size = 0", 0)):
        page.evaluate(f"""async () => {{ {STORE} const c = await import('/static/js/connection.js');
            s.openDocument(await c.api('gallery/{name}')); }}""")
        found = page.evaluate("""async ([label]) => { const a = (await import('/static/js/app/attempts.js')).attempt(label + ': text');
            return a && { value: a.value, path: a.variable.path, old: a.variable.value }; }""", [label])
        assert found and found["value"] == value and found["old"] > value, label
    page.get_by_role("button", name=label).click()
    until(page, "s.doc.value.model.dynamics.operators[0].parameters.mutation.traits.r_b.scale === 0")
    until(page, "s.status.value.step > 1")
    page.click('[data-tour="play"]')


CELLS = "s.frame.value.counts.reduce((sum, n) => sum + n, 0)"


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


def draw_in(page, mode, tool="Draw"):
    """Take a view and a tool for it; the model stands at its start."""
    page.get_by_role("button", name=mode, exact=True).first.click()
    page.locator(".tool-bar").get_by_role("button", name=tool).click()
    page.wait_for_timeout(300)  # the strip of the brush takes its place above the lattice


def test_every_view_can_be_drawn_in(page):
    """The stroke means what the view shows: a number, a direction, the way of the stroke, a channel."""
    page.evaluate("async () => { const a = await import('/static/js/app/actions.js'); await a.openExample('start:flocking', {start: false}); }")
    until(page, "s.info.value.dims?.length === 2 && s.status.value.step === 0 && !s.status.value.busy")
    def per_node():  # the frame lists the channels of one node after the other
        counts = state(page, "[...s.frame.value.counts]")
        return [sum(counts[i:i + 6]) for i in range(0, len(counts), 6)]

    draw_in(page, "Density")
    before = per_node()
    stroke(page, (0.4, 0.5), (0.6, 0.5))
    until(page, f"{CELLS} !== {sum(before)}")
    page.wait_for_timeout(400)
    changed = [n for n, old in zip(per_node(), before) if n != old]
    assert len(changed) > 50 and set(changed) == {3}  # every node of the stroke holds the number of the brush

    draw_in(page, "Density", "Erase")
    before = state(page, CELLS)
    stroke(page, (0.4, 0.5), (0.6, 0.5))
    until(page, f"{CELLS} <= {before} - 200")

    for mode in ("Flux", "Flow"):
        draw_in(page, mode)
        before = state(page, CELLS)
        stroke(page, (0.4, 0.5), (0.6, 0.5))
        until(page, f"{CELLS} > {before} + 100")
        draw_in(page, mode, "Erase")
        stroke(page, (0.4, 0.5), (0.6, 0.5))
        until(page, f"{CELLS} < {before} + 100")
    assert state(page, "s.problems.value.length") == 0


def test_a_click_in_the_configuration_fills_or_empties_one_channel(page):
    page.evaluate("async () => { const a = await import('/static/js/app/actions.js'); await a.openExample('start:traffic_jam', {start: false}); }")
    until(page, "s.info.value.dims?.length === 1 && s.status.value.step === 0 && !s.status.value.busy")
    draw_in(page, "Configuration")
    before = state(page, CELLS)
    box = page.locator("canvas.lattice").bounding_box()
    x, y = box["x"] + 0.5 * box["width"], None
    for y in (box["y"] + 0.02 * box["height"] * k for k in range(1, 20)):  # the lanes of the channels
        page.mouse.click(x, y)
        page.wait_for_timeout(250)
        if state(page, CELLS) != before:
            break
    after = state(page, CELLS)
    assert abs(after - before) == 1
    page.mouse.click(x, y)
    until(page, f"{CELLS} === {before}")


def test_a_field_can_be_drawn(page):
    page.evaluate("async () => { const a = await import('/static/js/app/actions.js'); await a.openExample('start:chemotaxis'); }")
    until(page, "!!s.doc.value.model.state.fields.signal && s.info.value.fields.length === 1")
    page.get_by_role("tab", name="Setup").click()
    page.locator(".su-item-head").click()
    page.get_by_role("button", name="Draw it").click()
    page.get_by_role("button", name="Clear", exact=True).click()
    until(page, "!!s.doc.value.model.state.fields.signal.$array && s.frame.value.fields.signal?.max === 0")
    stroke(page, (0.45, 0.5), (0.55, 0.5))
    until(page, "s.past.value.length === 2 && s.frame.value.fields.signal.max > 0")
    assert "$pattern" in state(page, "s.doc.value.model.state.nodes")  # the cells stay as they were
    page.get_by_role("button", name="Done").click()
    until(page, "!s.ui.value.drawing")


def test_the_network_shows_what_cell_types_do_to_each_other(page):
    page.evaluate("async () => { const a = await import('/static/js/app/actions.js'); await a.openExample('start:epidemic'); }")
    until(page, "s.info.value.n_species === 3")
    page.get_by_role("button", name="Network", exact=True).click()
    page.get_by_role("button", name="infected trigger the change from susceptible into infected: show the rule").wait_for()
    assert page.locator(".net-node").count() == 3 and page.locator(".net-link").count() == 4
    forgetting = page.get_by_role("button", name="recovered become susceptible: show the rule")
    assert "off" in forgetting.get_attribute("class")  # its probability is 0
    boxes = [one.bounding_box() for one in page.locator(".net-disc, .net-label").all()]
    for i, a in enumerate(boxes):  # nothing lies on anything else
        for b in boxes[i + 1:]:
            assert (a["x"] + a["width"] <= b["x"] or b["x"] + b["width"] <= a["x"]
                    or a["y"] + a["height"] <= b["y"] or b["y"] + b["height"] <= a["y"])
    page.locator("#panel-rules .slider-field", has_text="forgetting").locator("input:not([type=range])").click()
    page.keyboard.type("0.01", delay=30)  # the field is selected
    page.keyboard.press("Enter")
    until(page, "s.doc.value.model.dynamics.operators[0].parameters.values.forgetting === 0.01")
    page.wait_for_function("() => !document.querySelector('.net-link.off')")
    infected = page.locator(".net-node", has=page.locator("strong", has_text="infected")).locator(".num")
    before = infected.inner_text()
    page.get_by_label("infected: show it on the lattice").focus()
    page.locator('[data-tour="play"]').click()  # the model runs on, and the numbers with it
    page.wait_for_function("(old) => [...document.querySelectorAll('.net-disc .num')].at(1).innerText !== old", arg=before)
    page.locator('[data-tour="play"]').click()
    box = page.locator(".net-disc").nth(1).bounding_box()
    x, y = box["x"] + 34, box["y"] + 34
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x - 60, y + 20, steps=4)
    page.mouse.up()
    assert abs(page.locator(".net-disc").nth(1).bounding_box()["x"] + 34 - (x - 60)) < 2
    page.get_by_role("button", name="Arrange again").click()
    forgetting.click()  # shows the rule
    page.locator(".rule.flash").wait_for()
    page.get_by_label("recovered: show it on the lattice").click()
    until(page, "!s.ui.value.network && s.view.value.mode === 'density' && s.view.value.species === 2")
    assert page.locator(".network").count() == 0
    page.keyboard.press("n")
    page.locator(".network").wait_for()
    page.get_by_role("button", name="Configuration", exact=True).first.click()
    until(page, "!s.ui.value.network && s.view.value.mode === 'cells'")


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
