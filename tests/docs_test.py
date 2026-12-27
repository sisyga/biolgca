"""The code in the README and on the documentation pages runs as written."""

import json
import re
import textwrap
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import pytest

README = Path(__file__).resolve().parents[1] / "README.md"


@pytest.fixture
def readme_namespace():
    matplotlib.use("Agg")
    printed = []
    namespace = {"print": printed.append}
    blocks = re.findall(r"```python\n(.*?)```", README.read_text(encoding="utf-8"), re.DOTALL)
    for block in blocks:  # the rules it registers are removed after the test (conftest.py)
        exec(compile(textwrap.dedent(block), str(README), "exec"), namespace)  # noqa: S102
        plt.close("all")
    return namespace, printed


def test_readme_code_runs_and_crowding_death_reduces_population(readme_namespace):
    _, printed = readme_namespace
    populations = [int(re.search(r": (\d+) cells", line).group(1)) for line in printed]
    assert len(populations) == 3
    assert populations[0] > populations[1] > populations[2]


def test_readme_images_are_committed():
    import shutil
    import subprocess

    root = README.parent
    if shutil.which("git") is None or not (root / ".git").exists():
        pytest.skip("needs a git checkout")
    images = set(re.findall(r'src="([^"]+)"', README.read_text(encoding="utf-8")))
    images |= set(re.findall(r"!\[[^\]]*\]\(([^)\s]+)\)", README.read_text(encoding="utf-8")))
    # Images are linked on GitHub's raw host so that they also show on PyPI.
    raw = "https://raw.githubusercontent.com/sisyga/biolgca/master/"
    local = sorted(path.removeprefix(raw) for path in images
                   if path.startswith(raw) or not path.startswith("http"))
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", *local], cwd=root,
                             capture_output=True, text=True, check=False)

    assert local and tracked.returncode == 0, tracked.stderr


DOCS = Path(__file__).resolve().parents[1] / "docs" / "source"


def _python_blocks(path):
    """Code of the ``.. code-block:: python`` directives of an rst page, after any option lines."""
    blocks = re.findall(r"\.\. code-block:: python\n(?:[ ]{3}:.*\n)*\n((?:(?:[ ]{3}.*)?\n)+)",
                        path.read_text(encoding="utf-8"))
    return [textwrap.dedent(block) for block in blocks]


@pytest.mark.parametrize("page, blocks", [("how_to/custom_interactions.rst", 7), ("how_to/research_models.rst", 5),
                                        ("how_to/fields.rst", 6), ("how_to/exploring.rst", 4),
                                        ("how_to/running_faster.rst", 6)])
def test_page_code_runs(page, blocks):
    if page == "how_to/running_faster.rst":
        pytest.importorskip("lgca_core")
    matplotlib.use("Agg")
    namespace = {"print": lambda *args, **kwargs: None}
    code = _python_blocks(DOCS / page)
    # every directive is run (none skipped by the pattern), and adding a block means updating this test
    assert len(code) == (DOCS / page).read_text(encoding="utf-8").count(".. code-block:: python") == blocks
    for block in code:
        exec(compile(block, str(DOCS / page), "exec"), namespace)  # noqa: S102

    assert namespace["result"].lgca.cell_density.sum() > 0


@pytest.mark.parametrize("notebook", sorted(path.relative_to(DOCS).as_posix() for folder in ("tutorials", "zoo", "examples")
                                            for path in (DOCS / folder).glob("*.ipynb")))
def test_every_notebook_installs_biolgca_where_it_is_not(notebook):
    """In Colab and in the browser, which the build of the documentation links from the page of the notebook."""
    cells = json.loads((DOCS / notebook).read_text(encoding="utf-8"))["cells"]
    assert "](https://colab.research.google.com/" in "".join(cells[0]["source"])
    assert "%pip install biolgca" in "".join(cells[1]["source"])
