import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

REPOSITORY = Path(__file__).parents[1]


def _load_docs_build_module():
    script = Path(__file__).parents[1] / "docs" / "build.py"
    spec = importlib.util.spec_from_file_location("biolgca_docs_build", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_clean_generated_removes_stale_autosummary_and_html(tmp_path):
    source_dir = tmp_path / "source"
    output_dir = tmp_path / "_build" / "html"
    autosummary_dir = source_dir / "_autosummary"
    reference_autosummary_dir = source_dir / "reference" / "_autosummary"
    autosummary_dir.mkdir(parents=True)
    reference_autosummary_dir.mkdir(parents=True)
    output_dir.mkdir(parents=True)
    notebook_cache_dir = output_dir.parent / ".jupyter_cache"
    notebook_cache_dir.mkdir()
    (autosummary_dir / "removed_api.rst").write_text("stale", encoding="utf-8")
    (reference_autosummary_dir / "removed_api.rst").write_text(
        "stale", encoding="utf-8"
    )
    (output_dir / "index.html").write_text("stale", encoding="utf-8")
    (notebook_cache_dir / "cache.db").write_text("stale", encoding="utf-8")

    build = _load_docs_build_module()
    build.clean_generated(source_dir, output_dir)

    assert not autosummary_dir.exists()
    assert not reference_autosummary_dir.exists()
    assert not output_dir.parent.exists()


def _load_lite_module():
    pytest.importorskip("sphinx")
    spec = importlib.util.spec_from_file_location("biolgca_docs_lite", REPOSITORY / "docs" / "lite.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_browser_gets_every_notebook_without_outputs(tmp_path):
    lite = _load_lite_module()
    source = REPOSITORY / "docs" / "source"

    copied = lite.copy_notebooks(source, tmp_path)

    assert {path.as_posix() for path in copied} == {
        path.relative_to(source).as_posix() for path in source.rglob("*.ipynb") if "_build" not in path.parts}
    for path in copied:
        notebook = json.loads((tmp_path / path).read_text(encoding="utf-8"))
        assert notebook["metadata"]["kernelspec"]["name"] == "python"  # the Pyodide kernel
        assert all(cell["outputs"] == [] and cell["execution_count"] is None
                   for cell in notebook["cells"] if cell["cell_type"] == "code")


def test_every_notebook_page_can_show_the_button_and_installs_biolgca():
    source = REPOSITORY / "docs" / "source"
    for folder in ("tutorials", "zoo", "examples"):
        for path in (source / folder).glob("*.ipynb"):
            cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
            assert "](https://colab.research.google.com/" in "".join(cells[0]["source"]), path
            assert "%pip install biolgca" in "".join(cells[1]["source"]), path


def test_button_links_from_the_notebook_page_to_its_copy(monkeypatch):
    lite = _load_lite_module()
    from docutils import nodes
    from docutils.utils import new_document

    def page(*children):
        document = new_document("page")
        document += nodes.paragraph("", "", *children)
        return document

    colab = "https://colab.research.google.com/github/sisyga/biolgca"

    builder = SimpleNamespace(format="html", get_relative_uri=lambda from_, to: "../index.html")
    app = SimpleNamespace(builder=builder)
    doctree = page(nodes.reference(refuri=colab))
    lite.add_button(app, doctree, "zoo/jamming")
    button, badge = doctree[0].children
    assert 'href="../lite/notebooks/index.html?path=zoo/jamming.ipynb"' in button.astext()
    assert isinstance(badge, nodes.reference)

    for docname, output in (("zoo/index", "html"), ("getting_started", "html"), ("zoo/jamming", "latex")):
        doctree = page(nodes.reference(refuri=colab))
        builder.format = output
        lite.add_button(app, doctree, docname)
        assert len(doctree[0].children) == 1, (docname, output)

    warnings = []
    monkeypatch.setattr(lite.logger, "warning", lambda *args, **kwargs: warnings.append(args))
    builder.format = "html"
    lite.add_button(app, page(nodes.Text("no badge")), "zoo/jamming")
    assert warnings  # an error in the strict build
