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


def test_arrows_in_three_dimensions_say_where_cells_move(page):
    until(page, "s.status.value.step === 0 && !s.status.value.busy")
    page.evaluate(f"async () => {{ {STORE} const c = await import('/static/js/connection.js'); s.openDocument(await c.api('gallery/start:tumour_3d')); }}")
    until(page, "s.frame.value && s.info.value.dims?.length === 3 && !s.status.value.busy")
    page.evaluate("async () => { const c = await import('/static/js/connection.js'); await c.send('step', { n: 5 }); }")
    until(page, "s.frame.value.step >= 5")
    # the same cells and the same net movement, whether nodes share an arrow or the lattice is cut
    for look in ("{ cut: null }", "{ cut: { axis: 'y', at: 13 } }"):
        page.evaluate(f"async () => {{ {STORE} s.setView({{ mode: 'flux', rotate: false, ...{look} }}); }}")
        page.wait_for_timeout(300)  # drawn, or the fixture has an error of the page
        found = page.evaluate("""async () => {
            const { inside } = await import('/static/js/view/stage.js'), { density, flux, movesInSpace } = await import('/static/js/view/renderer/derive.js');
            const { layout, frame, look } = inside().renderer, { lx, ly, N } = layout, cut = look.cut && { axis: 1, at: look.cut.at, side: 1 };
            const vector = new Float32Array(4 * N), cells = new Float32Array(N), light = new Uint8Array(N).fill(255);
            flux(frame.counts, layout, null, vector, 4); density(frame.counts, layout, null, cells);
            const wanted = [0, 0, 0, 0]; let nodes = 0;
            for (let i = 0; i < N; i += 1) if (cells[i] && !(cut && Math.floor(i / layout.lz) % ly > cut.at)) { nodes += 1; wanted[3] += cells[i]; for (let k = 0; k < 3; k += 1) wanted[k] += vector[4 * i + k]; }
            const { data, moving, still } = movesInSpace(vector, cells, light, layout, 1, cut), sum = [0, 0, 0, 0];
            for (let i = 0; i < moving + still; i += 1) for (let k = 0; k < 4; k += 1) sum[k] += data[8 * i + 4 + k];
            const straight = Array.from({ length: still }, (_, i) => Math.hypot(...data.subarray(8 * (moving + i) + 4, 8 * (moving + i) + 7)));
            const shared = movesInSpace(vector, cells, light, layout, 2, null), pairs = [0, 0, 0, 0];     // 26 nodes along each axis: no block is cut short
            for (let i = 0; i < shared.moving + shared.still; i += 1) for (let k = 0; k < 4; k += 1) pairs[k] += 8 * shared.data[8 * i + 4 + k];
            return { nodes, listed: moving + still, moving, wanted, sum, still: Math.max(0, ...straight), pairs };
        }""")
        assert found["listed"] == found["nodes"] > found["moving"] > 0
        assert found["sum"] == pytest.approx(found["wanted"], abs=1e-3) and found["still"] < 1e-6
        if "null" in look:
            assert found["pairs"] == pytest.approx(found["wanted"], abs=1e-2)
    page.evaluate(f"async () => {{ {STORE} s.setView({{ mode: 'cells', colouring: 'direction' }}); }}")
    page.wait_for_timeout(300)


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


@pytest.mark.parametrize("species, channels", [(1, 6), (2, 7), (2, 9)])
def test_packed_frames_show_the_same(page, species, channels):
    """One number per node, as the graphics card sends the cells, gives what the channels one by one give."""
    answer = page.evaluate("""async ([S, K]) => {
        const packed = await import('/static/js/view/renderer/packed.js'), derive = await import('/static/js/view/renderer/derive.js');
        const N = 500, V = Math.min(K, 6), size = S * K, Bits = size <= 8 ? Uint8Array : size <= 16 ? Uint16Array : Uint32Array;
        const angle = (k) => k * Math.PI / 3, c = Array.from({ length: V }, (_, k) => [Math.cos(angle(k)), Math.sin(angle(k))]);
        const bits = Bits.from({ length: N }, () => Math.floor(Math.random() * 2 ** size) & Math.floor(Math.random() * 2 ** size));
        const frame = packed.withCounts({ bits, channels: [S, K] }), layout = { N, S, K, V, c, d: 2 }, differ = [];
        const counts = new Uint8Array(N * size); for (let n = 0; n < N; n += 1) for (let k = 0; k < size; k += 1) counts[n * size + k] = Math.floor(bits[n] / 2 ** k) % 2;
        const same = (name, make, ...calls) => { const [one, other] = calls.map((call) => { const out = make(); return [call(out), ...out]; }); if (one.some((v, i) => Math.abs((v ?? 0) - (other[i] ?? 0)) > 1e-6)) differ.push(name); };
        if (counts.some((v, i) => v !== frame.counts[i])) differ.push('counts');
        if (packed.channelsIn(frame) !== counts.length || packed.channelsAt(frame, 7, size).some((v, i) => v !== counts[7 * size + i])) differ.push('channels');
        const palette = [[255, 100, 0], [0, 100, 255]];
        for (const own of [null, S - 1]) {
          same(`density ${own}`, () => new Float32Array(N), (out) => packed.density(frame, layout, own, out), (out) => derive.density(counts, layout, own, out));
          same(`flux ${own}`, () => new Float32Array(2 * N), (out) => packed.flux(frame, layout, own, out), (out) => derive.flux(counts, layout, own, out));
          same(`occupied ${own}`, () => new Float32Array(2 * N * size), (out) => packed.occupied(frame, layout, out, own), (out) => derive.occupied(counts, layout, out, own));
          const whole = { i0: 0, i1: 20, j0: 0, j1: 25 }, part = { i0: 3, i1: 17, j0: 5, j1: 20 }, lattice = { ...layout, ly: 25, lz: 1 }, all = new Uint32Array(2 * N * size), n = derive.occupied(counts, layout, all, own);
          for (const one of [frame, { counts }]) for (const [here, every] of [[whole, 1], [whole, 3], [part, 1]]) {   // as large lattices list their cells
            const wanted = Array.from({ length: n }, (_, i) => [all[2 * i], all[2 * i + 1]]).filter(([slot], i) => { const node = Math.floor(slot / size), x = Math.floor(node / lattice.ly), y = node % lattice.ly; return x >= here.i0 && x < here.i1 && y >= here.j0 && y < here.j1 && (here === part || i % every === 0); });
            const out = new Uint32Array(2 * wanted.length), found = packed.within(one, lattice, own, here, out, every);
            if (found !== wanted.length || String(out) !== String(wanted.flat()) || packed.within(one, lattice, own, here) !== (every === 1 ? found : n)) differ.push(`within ${own} ${every}`);
          }
        }
        same('colours', () => new Uint8Array(4 * N), (out) => packed.speciesColours(frame, layout, palette, 4, out), (out) => derive.speciesColours(counts, layout, palette, 4, out));
        return differ;
    }""", [species, channels])
    assert answer == []


def test_the_engine_is_a_choice_of_three(page):
    """NumPy, the compiled core and the graphics card, as far as this computer has them; the run goes on from its step."""
    page.keyboard.press("Escape")  # the welcome
    page.locator("[data-tour=speed] button").last.click()
    engines = page.get_by_role("group", name="Rules run on", exact=True)
    backend = state(page, "s.info.value.backend")
    if not backend["available"]:
        assert engines.count() == 0
        return
    expect = {"NumPy": "NumPy", "Compiled": "compiled"} | ({} if backend["gpu"]["missing"] else {"GPU": "GPU"})
    assert engines.get_by_role("button", name="GPU").is_disabled() == ("GPU" not in expect)
    for steps, (choice, shown) in enumerate(expect.items(), 1):
        engines.get_by_role("button", name=choice).click()
        until(page, f"!s.status.value.busy && s.info.value.backend.gpu.wanted === {json.dumps(choice == 'GPU')}"
                    f" && s.info.value.backend.fast === {json.dumps(choice != 'NumPy')}")
        page.evaluate("async () => { const c = await import('/static/js/connection.js'); await c.step(1); }")
        until(page, f"s.frame.value.step === {steps}")
        assert shown in page.locator("[data-tour=speed]").inner_text()
        assert state(page, "!!s.frame.value.bits") == (choice == "GPU" and backend["gpu"]["reason"] is None)
