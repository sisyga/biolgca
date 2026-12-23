"""Sphinx extension: run the notebooks of the documentation in the browser with JupyterLite.

The build puts a JupyterLite site into ``lite/`` of the HTML output, with a copy of every tutorial, zoo and
example notebook and a wheel of this version of biolgca, and adds a "Try it in your browser" button to the
page of each notebook, before its Colab badge. The Python in the browser is Pyodide, which the reader's
browser downloads from the jsDelivr CDN; ``%pip install biolgca`` in the first cell takes the wheel of the
site, so that the notebooks of every version of the documentation run with their own version of the package.
"""

import os
import shutil
import subprocess
import sys
import tempfile
from html import escape
from pathlib import Path
from urllib.parse import quote

import nbformat
from docutils import nodes
from sphinx.errors import ExtensionError
from sphinx.util import logging

REPOSITORY = Path(__file__).resolve().parents[1]
FOLDERS = ("tutorials", "zoo", "examples")
COLAB = "https://colab.research.google.com/"
LABEL = "Try it in your browser"
HINT = ("Opens this notebook in JupyterLite. Python runs in your browser: nothing to install, no account. "
        "The first start downloads about 50 MB.")

logger = logging.getLogger(__name__)


def in_browser(docname: str) -> bool:
    """Whether the page is a notebook that the JupyterLite site holds."""
    return docname.split("/")[0] in FOLDERS and not docname.endswith("/index")


def copy_notebooks(source_dir: Path, target_dir: Path) -> list[Path]:
    """Copy the notebooks without their outputs, for the Pyodide kernel; return their relative paths."""
    copied = []
    for path in sorted(path for folder in FOLDERS for path in (source_dir / folder).glob("*.ipynb")):
        notebook = nbformat.read(path, as_version=4)
        for cell in notebook.cells:
            if cell.cell_type == "code":
                cell.outputs, cell.execution_count = [], None
        notebook.metadata = {"kernelspec": {"name": "python", "display_name": "Python (Pyodide)",
                                            "language": "python"},
                             "language_info": {"name": "python"}}
        relative = path.relative_to(source_dir)
        (target_dir / relative).parent.mkdir(parents=True, exist_ok=True)
        nbformat.write(notebook, target_dir / relative)
        copied.append(relative)
    return copied


def build_wheel(target_dir: Path) -> Path:
    """Build a wheel of the repository; by way of an sdist, so that no old ``build/`` folder gets into it."""
    uv = os.environ.get("UV") or shutil.which("uv")
    if uv is None:
        raise ExtensionError("The JupyterLite site needs uv to build the biolgca wheel, and uv is not on the PATH.")
    _run([uv, "build", "--out-dir", str(target_dir), str(REPOSITORY)], cwd=REPOSITORY)
    return next(target_dir.glob("*.whl"))


def build_site(source_dir: Path, output_dir: Path) -> None:
    """Build the JupyterLite site with the notebooks of ``source_dir`` into ``output_dir``."""
    shutil.rmtree(output_dir, ignore_errors=True)
    with tempfile.TemporaryDirectory(prefix="biolgca-lite-") as scratch:
        # JupyterLite writes its state (.jupyterlite.doit.db) into the working directory
        lite_dir = Path(scratch).resolve()
        copy_notebooks(source_dir, lite_dir / "notebooks")
        wheel = build_wheel(lite_dir / "dist")
        _run([sys.executable, "-m", "jupyterlite_core", "build", "--lite-dir", str(lite_dir),
              "--contents", str(lite_dir / "notebooks"), "--piplite-wheels", str(wheel),
              "--output-dir", str(output_dir), "--no-sourcemaps"], cwd=lite_dir)


def _run(command: list[str], cwd: Path) -> None:
    result = subprocess.run(command, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            encoding="utf-8", errors="replace", check=False)
    if result.returncode:
        raise ExtensionError(f"{' '.join(command)} failed:\n{result.stdout}")


def add_button(app, doctree, docname) -> None:
    """Put the button in front of the Colab badge of a notebook page."""
    if app.builder.format != "html" or not in_browser(docname):
        return
    badge = next((node for node in doctree.findall(nodes.reference)
                  if node.get("refuri", "").startswith(COLAB)), None)
    if badge is None:
        logger.warning("no Colab badge, so no place for the button '%s'", LABEL, location=docname)
        return
    page = app.builder.get_relative_uri(docname, "index").removesuffix("index.html")
    url = f"{page}lite/notebooks/index.html?path={quote(docname)}.ipynb"
    button = (f'<a class="try-it" href="{escape(url)}" title="{escape(HINT)}" target="_blank" '
              f'rel="noopener">{LABEL}</a> ')
    badge.parent.insert(badge.parent.index(badge), nodes.raw("", button, format="html"))


def build_finished(app, exception) -> None:
    if exception is None and app.builder.format == "html":
        logger.info("building the JupyterLite site ...")
        build_site(Path(app.srcdir), Path(app.outdir) / "lite")


def setup(app):
    app.connect("doctree-resolved", add_button)
    app.connect("build-finished", build_finished)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
